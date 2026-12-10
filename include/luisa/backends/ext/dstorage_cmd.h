#pragma once

#include <array>
#include <atomic>
#include <limits>

#include <luisa/runtime/rhi/command.h>
#include <luisa/runtime/rhi/pixel.h>
#include <luisa/backends/ext/registry.h>
#include <luisa/backends/ext/dstorage_ext_interface.h>

namespace luisa::compute {

/// Shared frontend state of one direct-storage file handle.
///
/// Defined in `dstorage_ext.hpp` (it owns the committed/reserved/growth state a
/// write destination must retain).  Only a forward declaration is needed here:
/// a write destination stores a `luisa::shared_ptr` to it, so a command keeps the
/// control block alive after the last `DStorageFile` wrapper is destroyed.
class DStorageFileControl;

/// Checked `size_t` multiplication for external byte layouts.
///
/// Returns false when `a * b` does not fit in `size_t` and leaves `out`
/// untouched.  The write path derives destination sizes from tile/mip products,
/// so an overflowing product must be rejected instead of wrapping into a small,
/// believable byte count.
[[nodiscard]] constexpr bool dstorage_checked_mul(size_t a, size_t b,
                                                 size_t &out) noexcept {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

// ---------------------------------------------------------------------------
// Direct-storage source layout contract
// ---------------------------------------------------------------------------
// A `DStorageReadCommand` moves bytes from `source()` into `request()`.
//
// Source size
//   `Source::size_bytes` is the number of bytes owned by the source.  For a
//   `DStorageFileView` this is the view's `size_bytes()`; for a
//   `DStorageFile` (pinned host memory) it is the pinned range size.
//
// Buffer / Memory destinations
//   Source bytes are contiguous, starting at `Source::offset_bytes`.  The
//   transfer size is `effective_transfer_size()`, i.e.
//   `min(Source::size_bytes, destination size in bytes)`.  Requests built
//   through `DStorageFileView::copy_to` are clamped at construction, so a
//   short file view never over-reads: only `effective_transfer_size()` bytes
//   are moved.
//
// Texture destinations
//   The addressed region is `TextureRequest::offset` / `size` (in texels) at
//   mip `level`.  Source rows are padded to a 256-byte pitch
//   (`D3D12_TEXTURE_DATA_PITCH_ALIGNMENT`), i.e. the required source size is
//   `dstorage_texture_source_size(storage, size)` =
//   `dstorage_texture_row_pitch(storage, size.x) *
//    dstorage_texture_row_count(storage, size.y) * size.z`.
//   Rows inside a plane are stored back-to-back, planes are stored
//   back-to-back, and the padded region starts at `Source::offset_bytes`.
//
//   Block-compressed formats (BC / ASTC) store one *block* per
//   `dstorage_texture_block_size(storage)` texels, so a region of `size.y`
//   texels only occupies `dstorage_texture_row_count(storage, size.y)` block
//   rows (e.g. 4 texel rows per row for BC1..BC7 and ASTC_4x4, 12 for
//   ASTC_12x12).  The pitch is likewise computed per block row.
//   `TextureRequest::storage` makes the request self-describing so a backend
//   can derive the pitch without querying the native texture, and so writers
//   and tests can produce a file that every backend accepts.
//
//   The VK fallback repacks the 256-byte-pitch source into the tightly packed
//   rows its upload path expects; the CUDA/Metal paths use the same padded
//   layout (see `dstorage_texture_row_pitch`).
// ---------------------------------------------------------------------------

/// Row pitch (in bytes) of a direct-storage texture source for `width` texels
/// of `storage`.  Rows are aligned up to `D3D12_TEXTURE_DATA_PITCH_ALIGNMENT`
/// (256 bytes).  For a block-compressed `storage` this is the pitch of one
/// *block row* (i.e. it already accounts for the 4x4 / NxN block size).
[[nodiscard]] constexpr size_t dstorage_texture_row_pitch(
    PixelStorage storage, uint width) noexcept {
    auto tight = pixel_storage_size(storage, uint3{width, 1u, 1u});
    return (tight + 255u) & ~size_t{255u};
}

/// Block size of `storage` in texels: `{1, 1}` for uncompressed formats,
/// `{4, 4}` for BC1..BC7 and ASTC_4x4, and the block dimensions for the
/// remaining ASTC formats.
///
/// NOTE: this must be an explicit `switch`.  `PixelStorage` is *not* ordered by
/// block size -- `BYTE4_SRGB` sits numerically between `BC7_SRGB` and
/// `ASTC_4x4` -- so a numeric range check would misclassify it (and everything
/// after it) as a BC/ASTC format.
[[nodiscard]] constexpr uint2 dstorage_texture_block_size(PixelStorage storage) noexcept {
    switch (storage) {
        case PixelStorage::BC1:
        case PixelStorage::BC2:
        case PixelStorage::BC3:
        case PixelStorage::BC4:
        case PixelStorage::BC5:
        case PixelStorage::BC6:
        case PixelStorage::BC7:
        case PixelStorage::BC7_SRGB:
        case PixelStorage::ASTC_4x4:
        case PixelStorage::ASTC_4x4_SRGB:
            return uint2{4u, 4u};
        case PixelStorage::ASTC_5x5:
        case PixelStorage::ASTC_5x5_SRGB:
            return uint2{5u, 5u};
        case PixelStorage::ASTC_6x6:
        case PixelStorage::ASTC_6x6_SRGB:
            return uint2{6u, 6u};
        case PixelStorage::ASTC_8x8:
        case PixelStorage::ASTC_8x8_SRGB:
            return uint2{8u, 8u};
        case PixelStorage::ASTC_10x10:
        case PixelStorage::ASTC_10x10_SRGB:
            return uint2{10u, 10u};
        case PixelStorage::ASTC_12x12:
        case PixelStorage::ASTC_12x12_SRGB:
            return uint2{12u, 12u};
        default:
            return uint2{1u, 1u};
    }
}

/// Number of *source* rows a direct-storage texture source needs for a region
/// `height` texels tall: one row per texel for uncompressed formats, one row
/// per block row for BC / ASTC (rounded up, so a partial block still needs a
/// full row).
[[nodiscard]] constexpr size_t dstorage_texture_row_count(
    PixelStorage storage, uint height) noexcept {
    auto bh = dstorage_texture_block_size(storage).y;
    return static_cast<size_t>(height / bh) +
           static_cast<size_t>(height % bh != 0u);
}

/// Total bytes a direct-storage texture source must provide for a region of
/// `size` texels
/// (`dstorage_texture_row_pitch(storage, size.x) *
///   dstorage_texture_row_count(storage, size.y) * size.z`).
[[nodiscard]] constexpr size_t dstorage_texture_source_size(
    PixelStorage storage, uint3 size) noexcept {
    return dstorage_texture_row_pitch(storage, size.x) *
           dstorage_texture_row_count(storage, size.y) * size.z;
}

// ---------------------------------------------------------------------------
// Explicit texture source layout
// ---------------------------------------------------------------------------
// A texture source may be laid out in one of three ways.  The default
// (`RowPitchAligned256`) preserves the historical D3D12-compatible layout, so
// every existing caller/asset keeps working unchanged.
//
//   * `RowPitchAligned256`: every row (block row for BC/ASTC) starts at a
//     256-byte aligned offset, i.e. `dstorage_texture_row_pitch(storage, width)`.
//     Slices are the contiguous product of block rows.  This is the only layout
//     DirectStorage's `DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION` accepts
//     without host-side repacking, hence the zero-copy DX fast path.
//   * `Tight`: rows are packed back to back with no padding at all
//     (`pixel_storage_size(storage, {width, 1, 1})` per row); the source size is
//     exactly `pixel_storage_size(storage, size)`.
//   * `Custom`: the caller supplies explicit row/slice pitches through
//     `TextureRequest::row_pitch_bytes` / `slice_pitch_bytes`; a zero pitch means
//     "fall back to the tight value" (`tight row` / `row_pitch * block_rows`).
// ---------------------------------------------------------------------------
enum class DStorageTextureLayout : uint8_t {
    /// 256-byte aligned row pitch (D3D12 `TEXTURE_DATA_PITCH_ALIGNMENT`).
    RowPitchAligned256 = 0u,
    /// No row padding at all.
    Tight = 1u,
    /// Caller-specified row/slice pitches (0 = tight).
    Custom = 2u,
};

/// Granularity of a sparse (tiled) texture resource: 64 KiB.  DirectStorage's
/// `DSTORAGE_REQUEST_DESTINATION_TILES` and every hardware sparse-tile table use
/// this tile size.
inline constexpr size_t dstorage_sparse_tile_size = 64u * 1024u;

/// Tight (unpadded) row pitch of one source row of `width` texels, i.e. the
  /// pitch of a block row for BC/ASTC storage.
  [[nodiscard]] constexpr size_t dstorage_texture_tight_row_pitch(
      PixelStorage storage, uint width) noexcept {
      return pixel_storage_size(storage, uint3{width, 1u, 1u});
  }

  /// Pure predicate: is one image-to-buffer copy region legal under a queue
  /// family's `VkQueueFamilyProperties::minImageTransferGranularity`?
  ///
  /// Vulkan requires the transfer granularity of the *queue family that executes
  /// the copy* to divide the region offset on every axis, and to divide the region
  /// extent on every axis unless the region reaches the edge of the mip level on
  /// that axis (the mip-edge exception); a violation is an invalid copy
  /// (VUID-VkBufferImageCopy2-imageOffset-07738) with undefined results.  The
  /// granularity is expressed in texels for an uncompressed format and in texel
  /// *blocks* for a block-compressed one, which is why `block_size` (see
  /// `dstorage_texture_block_size`) is part of the check.
  ///
  /// `granularity` of `{1, 1, 1}` accepts everything.  A granularity component of
  /// `0` (an unusable/unknown value) accepts nothing on that axis: the caller has
  /// to treat the route as unproven rather than issuing an invalid copy.
  [[nodiscard]] constexpr bool dstorage_image_transfer_granularity_is_legal(
      uint3 granularity, uint3 block_size,
      uint3 region_offset, uint3 region_size, uint3 mip_size) noexcept {
      auto const g = std::array<uint32_t, 3u>{granularity.x, granularity.y, granularity.z};
      auto const b = std::array<uint32_t, 3u>{block_size.x == 0u ? 1u : block_size.x,
                                             block_size.y == 0u ? 1u : block_size.y,
                                             1u};
      auto const o = std::array<uint64_t, 3u>{region_offset.x, region_offset.y, region_offset.z};
      auto const s = std::array<uint64_t, 3u>{region_size.x, region_size.y, region_size.z};
      auto const m = std::array<uint64_t, 3u>{mip_size.x, mip_size.y, mip_size.z};
      for (auto axis = 0u; axis < 3u; axis++) {
          if (g[axis] == 1u) { continue; }
          if (g[axis] == 0u) { return false; }
          auto const unit = static_cast<uint64_t>(b[axis]);
          if ((o[axis] / unit) % g[axis] != 0u) { return false; }
          if ((s[axis] / unit) % g[axis] != 0u && o[axis] + s[axis] != m[axis]) {
              return false;
          }
      }
      return true;
  }

/// Row pitch (in bytes) of a texture source for `width` texels under `layout`.
/// `custom_row_pitch` is only consulted for `DStorageTextureLayout::Custom`
/// (and, when zero, falls back to the tight pitch).
[[nodiscard]] constexpr size_t dstorage_texture_effective_row_pitch(
    PixelStorage storage, uint width, DStorageTextureLayout layout,
    uint32_t custom_row_pitch = 0u) noexcept {
    switch (layout) {
        case DStorageTextureLayout::Tight:
            return dstorage_texture_tight_row_pitch(storage, width);
        case DStorageTextureLayout::Custom:
            return custom_row_pitch == 0u
                       ? dstorage_texture_tight_row_pitch(storage, width)
                       : static_cast<size_t>(custom_row_pitch);
        case DStorageTextureLayout::RowPitchAligned256:
        default:
            return dstorage_texture_row_pitch(storage, width);
    }
}

/// Pitch (in bytes) between two consecutive slices (z) of a `size`-texel
/// region under `layout`.  A zero `custom_slice_pitch` means
/// `effective_row_pitch * block_rows`.
[[nodiscard]] constexpr size_t dstorage_texture_effective_slice_pitch(
    PixelStorage storage, uint2 size, DStorageTextureLayout layout,
    uint32_t custom_row_pitch = 0u, uint32_t custom_slice_pitch = 0u) noexcept {
    if (layout == DStorageTextureLayout::Custom && custom_slice_pitch != 0u) {
        return static_cast<size_t>(custom_slice_pitch);
    }
    return dstorage_texture_effective_row_pitch(storage, size.x, layout, custom_row_pitch) *
           dstorage_texture_row_count(storage, size.y);
}

/// Source bytes a texture request of `size` texels consumes under `layout`.
[[nodiscard]] constexpr size_t dstorage_texture_source_size(
    PixelStorage storage, uint3 size, DStorageTextureLayout layout,
    uint32_t custom_row_pitch = 0u, uint32_t custom_slice_pitch = 0u) noexcept {
    if (size.z == 0u) { return 0u; }
    auto slice = dstorage_texture_effective_slice_pitch(
        storage, uint2{size.x, size.y}, layout, custom_row_pitch, custom_slice_pitch);
    // Slices after the first are separated by `slice_pitch` (the last slice only
    // needs its own packed bytes, so the total is pitch times the slice count for
    // a pitch that already covers the packed slice).
    return slice * static_cast<size_t>(size.z);
}

/// Source bytes a multi-subresource (mip chain) request consumes: the sum of
/// every mip's `dstorage_texture_source_size()`, with mips packed back to back.
[[nodiscard]] constexpr size_t dstorage_multi_subresource_source_size(
    PixelStorage storage, uint3 base_size, uint32_t first_level,
    uint32_t level_count,
    DStorageTextureLayout layout = DStorageTextureLayout::RowPitchAligned256) noexcept {
    size_t total = 0u;
    for (auto level = first_level; level < first_level + level_count; level++) {
        auto shift = level;
        auto width = shift >= 32u ? 1u : base_size.x >> shift;
        auto height = shift >= 32u ? 1u : base_size.y >> shift;
        auto depth = shift >= 32u ? 1u : base_size.z >> shift;
        total += dstorage_texture_source_size(
            storage, uint3{width == 0u ? 1u : width,
                           height == 0u ? 1u : height,
                           depth == 0u ? 1u : depth},
            layout);
    }
    return total;
}

class DStorageReadCommand : public CustomCommand {

public:
    struct FileSource {
        uint64_t handle;
        size_t offset_bytes;
        size_t size_bytes;
    };

    struct MemorySource {
        uint64_t handle;
        size_t offset_bytes;
        size_t size_bytes;
    };

    using Source = luisa::variant<
        FileSource,
        MemorySource>;

    struct BufferRequest {
        uint64_t handle;
        size_t offset_bytes;
        size_t size_bytes;
    };

    struct TextureRequest {
        uint64_t handle;
        uint32_t level;
        PixelStorage storage;
        uint32_t offset[3u];
        uint32_t size[3u];
        /// Source layout of the texture data (defaults to the historical
        /// 256-byte aligned row pitch, so existing code is unaffected).
        DStorageTextureLayout layout{DStorageTextureLayout::RowPitchAligned256};
        /// Only used when `layout == Custom` (0 => tight row).
        uint32_t row_pitch_bytes{0u};
        /// Only used when `layout == Custom` (0 => `row_pitch * block_rows`).
        uint32_t slice_pitch_bytes{0u};
    };

    struct MemoryRequest {
        void *data;
        size_t size_bytes;
    };

    /// Load `level_count` consecutive mip levels of one texture in a single
    /// request.  The source packs the mips back to back in level order, each one
    /// laid out according to `layout` (see
    /// `dstorage_multi_subresource_source_size()`).
    struct MultiSubresourceTextureRequest {
        uint64_t handle;
        PixelStorage storage;
        uint32_t first_level;
        uint32_t level_count;
        /// Mip 0 dimensions (each level is `max(base_size >> level, 1)`).
        uint32_t base_size[3u];
        DStorageTextureLayout layout{DStorageTextureLayout::RowPitchAligned256};
    };

    /// Populate a range of 64 KiB sparse tiles of `handle` (level `level`) from
    /// a tightly packed run of tiles.  `tile_offset` / `tile_count` are in
    /// 64 KiB sparse tiles, i.e. the hardware tiled-resource granularity.
    struct SparseTileRequest {
        uint64_t handle;
        uint32_t level;
        PixelStorage storage;
        uint32_t tile_offset[3u];
        /// Tile count in 64 KiB sparse tiles (per axis).
        uint32_t tile_count[3u];
    };

    using Request = luisa::variant<
        BufferRequest,
        TextureRequest,
        MemoryRequest,
        MultiSubresourceTextureRequest,
        SparseTileRequest>;

    using Compression = DStorageCompression;

private:
    Source _source;
    Request _request;
    Compression _compression;
    /// Opaque caller tag attached to the native request (DX:
    /// `DSTORAGE_REQUEST::CancellationTag`), so a caller can correlate a
    /// cancellation (`DStorageExt::cancel_requests`) with the submission it
    /// came from.  Defaulted, so every existing construction site is unaffected.
    uint64_t _cancellation_tag{0u};

public:
    DStorageReadCommand(Source source,
                        Request request,
                        Compression compression,
                        uint64_t cancellation_tag = 0u) noexcept
        : _source{source},
          _request{request},
          _compression{compression},
          _cancellation_tag{cancellation_tag} {}
    [[nodiscard]] const auto &source() const noexcept { return _source; }
    [[nodiscard]] const auto &request() const noexcept { return _request; }
    [[nodiscard]] auto compression() const noexcept { return _compression; }
    [[nodiscard]] bool is_compressed() const noexcept { return _compression != Compression::None; }
    /// Same contract as `DStorageReadBatchCommand::cancellation_tag()`.
    [[nodiscard]] auto cancellation_tag() const noexcept { return _cancellation_tag; }
    void set_cancellation_tag(uint64_t tag) noexcept { _cancellation_tag = tag; }

    /// Number of bytes the source owns (the clamped/clamp-able upper bound of
    /// the transfer).
    [[nodiscard]] size_t source_size_bytes() const noexcept {
        return luisa::visit(
            [](auto const &s) noexcept { return s.size_bytes; },
            _source);
    }

    /// Destination capacity in bytes.  For a texture destination this is the
    /// tightly packed GPU footprint `pixel_storage_size(storage, size)`.
    [[nodiscard]] size_t destination_size_bytes() const noexcept {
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

    /// Source bytes this request consumes when fully satisfied.
    ///   * Buffer / Memory destination: the destination size in bytes.
    ///   * Texture destination: the source layout size for the request's layout,
    ///     `dstorage_texture_source_size(storage, size, layout, ...)`.
    ///   * Multi-subresource destination: the sum over the mip range, see
    ///     `dstorage_multi_subresource_source_size()`.
    ///   * Sparse tile destination: `64 KiB * tile_count`.
    [[nodiscard]] size_t required_source_size_bytes() const noexcept {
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

    /// Bytes actually moved from the source, clamped by both the source size
    /// and what the request needs.  This is the size every backend must
    /// transfer.
    [[nodiscard]] size_t effective_transfer_size() const noexcept {
        auto s = source_size_bytes();
        auto r = required_source_size_bytes();
        return s < r ? s : r;
    }

    [[nodiscard]] uint64_t custom_cmd_uuid() const noexcept override { return to_underlying(CustomCommandUUID::DSTORAGE_READ); }
    LUISA_MAKE_COMMAND_COMMON(StreamTag::CUSTOM)
};

// ---------------------------------------------------------------------------
// Batched / unordered reads
// ---------------------------------------------------------------------------

/// One entry of a `DStorageReadBatchCommand`: exactly the triple a
/// `DStorageReadCommand` carries, as a plain value so that a batch of thousands
/// of fragments costs one contiguous allocation and no virtual dispatch.
struct DStorageReadDesc {
    DStorageReadCommand::Source source;
    DStorageReadCommand::Request request;
    DStorageCompression compression{DStorageCompression::None};

    [[nodiscard]] bool is_compressed() const noexcept {
        return compression != DStorageCompression::None;
    }

    /// Bytes owned by the source (same contract as
    /// `DStorageReadCommand::source_size_bytes()`).
    [[nodiscard]] size_t source_size_bytes() const noexcept;
    /// Destination capacity in bytes (tightly packed footprint for a texture).
    [[nodiscard]] size_t destination_size_bytes() const noexcept;
    /// Source bytes consumed when the request is fully satisfied.
    [[nodiscard]] size_t required_source_size_bytes() const noexcept;
    /// Bytes this entry actually moves (clamped by source and destination).
    [[nodiscard]] size_t effective_transfer_size() const noexcept;
    /// `source` as a file source, or null when it is a memory source.
    [[nodiscard]] DStorageReadCommand::FileSource const *file_source() const noexcept;
    /// `request` as a buffer destination, or null.
    [[nodiscard]] DStorageReadCommand::BufferRequest const *buffer_request() const noexcept;
    /// `request` as a texture destination, or null.
    [[nodiscard]] DStorageReadCommand::TextureRequest const *texture_request() const noexcept;
    /// `request` as a raw-memory destination, or null.
    [[nodiscard]] DStorageReadCommand::MemoryRequest const *memory_request() const noexcept;
    /// `request` as a multi-subresource (mip chain) texture destination, or null.
    [[nodiscard]] DStorageReadCommand::MultiSubresourceTextureRequest const *
    multi_subresource_request() const noexcept;
    /// `request` as a sparse-tile destination, or null.
    [[nodiscard]] DStorageReadCommand::SparseTileRequest const *sparse_tile_request() const noexcept;
};

/// Semantic guarantees a caller makes about a batch.
enum class DStorageBatchFlags : uint32_t {
    None = 0u,
    /// The destination ranges inside the batch are pairwise disjoint, so a
    /// backend may reorder, coalesce or submit them in one unordered batch.
    /// The validation layer still checks that they really are disjoint (an
    /// overlapping write is reported as an error instead of producing
    /// non-deterministic output).
    UnorderedDestinations = 1u << 0u,
};

/// A batch of direct-storage reads submitted as a single command.
///
/// Behaviour is exactly the union of the individual `DStorageReadCommand`s it
/// replaces (a backend may keep them in submission order), so a stream sees one
/// command instead of thousands: no per-fragment heap allocation, no per-fragment
/// virtual dispatch, and (with `UnorderedDestinations`) one native submission
/// instead of order-preserving per-fragment ones.
class DStorageReadBatchCommand final : public CustomCommand {

private:
    luisa::vector<DStorageReadDesc> _requests;
    DStorageBatchFlags _flags{DStorageBatchFlags::None};
    uint64_t _cancellation_tag{0u};

public:
    DStorageReadBatchCommand(luisa::vector<DStorageReadDesc> requests,
                             DStorageBatchFlags flags = DStorageBatchFlags::None,
                             uint64_t cancellation_tag = 0u) noexcept
        : _requests{std::move(requests)},
          _flags{flags},
          _cancellation_tag{cancellation_tag} {}

    [[nodiscard]] auto requests() const noexcept {
        return luisa::span<const DStorageReadDesc>{_requests.data(), _requests.size()};
    }
    [[nodiscard]] auto flags() const noexcept { return _flags; }
    [[nodiscard]] bool unordered_destinations() const noexcept {
        // Deliberately no free `operator&` on `DStorageBatchFlags`: a
        // namespace-scope bitwise operator in `luisa::compute` would break the
        // DSL's ADL-only operator lookup for `Expr<T>`.
        return (to_underlying(_flags) &
                to_underlying(DStorageBatchFlags::UnorderedDestinations)) != 0u;
    }
    /// Opaque caller tag attached to every native request of the batch (DX:
    /// `DSTORAGE_REQUEST::CancellationTag`), so a caller can correlate a
    /// cancellation with the submission it came from.
    [[nodiscard]] auto cancellation_tag() const noexcept { return _cancellation_tag; }
    [[nodiscard]] auto size() const noexcept { return _requests.size(); }
    [[nodiscard]] bool empty() const noexcept { return _requests.empty(); }

    [[nodiscard]] uint64_t custom_cmd_uuid() const noexcept override {
        return to_underlying(CustomCommandUUID::DSTORAGE_READ_BATCH);
    }
    LUISA_MAKE_COMMAND_COMMON(StreamTag::CUSTOM)
};

// ---------------------------------------------------------------------------
// DStorageReadDesc accessors (defined after `DStorageReadCommand`)
// ---------------------------------------------------------------------------

inline size_t DStorageReadDesc::source_size_bytes() const noexcept {
    return luisa::visit(
        [](auto const &s) noexcept { return s.size_bytes; },
        source);
}

inline size_t DStorageReadDesc::destination_size_bytes() const noexcept {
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

inline size_t DStorageReadDesc::required_source_size_bytes() const noexcept {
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

inline size_t DStorageReadDesc::effective_transfer_size() const noexcept {
    auto s = source_size_bytes();
    auto r = required_source_size_bytes();
    return s < r ? s : r;
}

inline DStorageReadCommand::FileSource const *
DStorageReadDesc::file_source() const noexcept {
    return luisa::get_if<DStorageReadCommand::FileSource>(&source);
}

inline DStorageReadCommand::BufferRequest const *
DStorageReadDesc::buffer_request() const noexcept {
    return luisa::get_if<DStorageReadCommand::BufferRequest>(&request);
}

inline DStorageReadCommand::TextureRequest const *
DStorageReadDesc::texture_request() const noexcept {
    return luisa::get_if<DStorageReadCommand::TextureRequest>(&request);
}

inline DStorageReadCommand::MemoryRequest const *
DStorageReadDesc::memory_request() const noexcept {
    return luisa::get_if<DStorageReadCommand::MemoryRequest>(&request);
}

inline DStorageReadCommand::MultiSubresourceTextureRequest const *
DStorageReadDesc::multi_subresource_request() const noexcept {
    return luisa::get_if<DStorageReadCommand::MultiSubresourceTextureRequest>(&request);
}

inline DStorageReadCommand::SparseTileRequest const *
DStorageReadDesc::sparse_tile_request() const noexcept {
    return luisa::get_if<DStorageReadCommand::SparseTileRequest>(&request);
}

// ---------------------------------------------------------------------------
// Writes: device -> file / host destination
// ---------------------------------------------------------------------------
// A `DStorageWriteCommand` is the mirror image of `DStorageReadCommand`: the
// *source* is a device range (buffer, texture region, mip chain or sparse tile
// box) and the *destination* is a file, a pinned/owned host range or raw host
// memory.  Submission is still `stream << command`; the command itself only
// describes the request, so it owns no GPU resource and never submits.
//
// Phase note: the command/descriptor surface below is public API and is what the
// backend download engines (and their validation) are written against; see
// `dstorage_write_plan.h` for the checked, pre-reservation planning shared by
// both.  A stream carries one direction only: validation registers
// `DSTORAGE_WRITE` / `DSTORAGE_WRITE_BATCH` for a `Download` stream only, and no
// backend implements a download engine yet, so a write is rejected loudly (by the
// direction check or by the backend's custom-command path) instead of pretending
// to write.

/// How a texture download is served.
enum class DStorageTextureDownloadMode : uint8_t {
    Auto = 0,        ///< backend picks (readback unless it proves otherwise)
    GpuReadback = 1, ///< GPU copy into host-visible/readback memory
    HostImageCopy = 2///< `VK_EXT_host_image_copy`; errors where unavailable
};

[[nodiscard]] constexpr luisa::string_view dstorage_texture_download_mode_name(
    DStorageTextureDownloadMode mode) noexcept {
    switch (mode) {
        case DStorageTextureDownloadMode::Auto: return "Auto";
        case DStorageTextureDownloadMode::GpuReadback: return "GpuReadback";
        case DStorageTextureDownloadMode::HostImageCopy: return "HostImageCopy";
    }
    return "Unknown";
}

/// Per-command write flags.  Independent of every read flag enum: read bit
/// values never change.
enum class DStorageWriteFlags : uint32_t {
    None = 0u,
    /// Flush the destination file (`fsync` / `FlushFileBuffers`, including the
    /// logical-size metadata) before the completion event/receipt publishes.
    /// Explicit durability only; there is never an implicit flush.
    FlushOnCompletion = 1u << 0u,
};

/// Per-batch write flags.  Deliberately a separate enum from
/// `DStorageBatchFlags` (the read batch flags), so neither direction's bit
/// values are reinterpreted by the other.
enum class DStorageWriteBatchFlags : uint32_t {
    None = 0u,
    /// Every resolved destination range of the batch is pairwise disjoint, so a
    /// backend may reorder, coalesce or submit them as one native batch.  Source
    /// (device) ranges may overlap freely: they are reads.  Validation still
    /// rejects an actual destination overlap.
    UnorderedDestinations = 1u << 0u,
    /// Flush every file destination before the batch completion publishes.
    FlushOnCompletion = 1u << 1u,
};

/// Explicit layout metadata of a sparse-tile download.
///
/// `DStorageDeviceView::tiles()` addresses a box of the resource's *logical tile
/// grid* (the same grid as `SparseImage::map_tile` / `SparseVolume::map_tile`),
/// not a texel region.  The raw output has no header, so a caller must keep this
/// record next to the bytes: it is the only description of the packed order and
/// stride, and it is not a universal cross-backend file format.
///
/// Intra-tile layout (canonical, backend independent): a tile is stored at the
/// *native* tile-shape pitch, i.e. row `r` of slice `s` starts at
/// `(s * tile_shape.y + r) * dstorage_texture_tight_row_pitch(storage,
/// tile_shape.x)` bytes inside the tile's `tile_size_bytes` slot.  An edge tile
/// only *fills* the texels inside the mip level; every texel outside the clipped
/// extent - the row remainder, the rest of the tile rows and every byte up to
/// `tile_size_bytes` - is zero, so a consumer that knows only `tile_shape` and
/// `tile_size_bytes` can decode the whole box without knowing the mip size.
struct DStorageSparseTileLayout {
    /// Pixel storage of the source resource.
    PixelStorage storage{PixelStorage::BYTE1};
    uint32_t mip_level{0u};
    /// Actual native texel/block extent of one tile (not the tile-grid extent).
    uint3 tile_shape{uint3{0u}};
    /// Output stride of one tile: the resource's own tile size in bytes (64 KiB
    /// on DX, the driver-reported sparse block size on Vulkan).  Never assume
    /// 64 KiB across backends.
    size_t tile_size_bytes{0u};
    /// First addressed tile of the grid.
    uint3 tile_offset{uint3{0u}};
    /// Addressed tile count per axis.
    uint3 tile_count{uint3{0u}};

    [[nodiscard]] bool empty() const noexcept {
        return tile_count.x == 0u || tile_count.y == 0u || tile_count.z == 0u;
    }
    /// Checked variant: writes the packed output size to `out` and returns false
    /// when `product(tile_count) * tile_size_bytes` does not fit in `size_t`.
    [[nodiscard]] bool checked_output_size_bytes(size_t &out) const noexcept {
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
    /// Total packed output bytes (`product(tile_count) * tile_size_bytes`).
    ///
    /// Returns 0 when the product overflows `size_t`; use
    /// `output_size_overflow()` to tell that apart from an empty layout, and
    /// reject an overflowing layout instead of using the zero.
    [[nodiscard]] size_t output_size_bytes() const noexcept {
        size_t total = 0u;
        return checked_output_size_bytes(total) ? total : 0u;
    }
    /// True when the packed output size does not fit in `size_t`.
    [[nodiscard]] bool output_size_overflow() const noexcept {
        size_t total = 0u;
        return !checked_output_size_bytes(total);
    }
};

/// Completion/status handle of one append request.
///
/// Append is a command *mode*, not a mutable global file pointer read on the
/// submitting thread: the backend reserves `[offset, offset + size_bytes)` from
/// the file's shared reservation frontier in submission/encode order and records
/// the assigned offset here.  The receipt is shared (`luisa::shared_ptr`), so
/// destroying the command never invalidates the caller's status.
class DStorageAppendReceipt {

public:
    enum class State : uint8_t {
        /// manufactured, not yet submitted to a stream
        Pending = 0,
        /// the backend atomically allocated the range
        Reserved = 1,
        /// data (and the growth commit) finished
        Complete = 2,
        /// the growing/append operation failed
        Failed = 3
    };

private:
    std::atomic<State> _state{State::Pending};
    std::atomic<size_t> _offset_bytes{0u};
    std::atomic<size_t> _committed_size{0u};
    std::atomic<bool> _offset_assigned{false};
    size_t _size_bytes{0u};
    /// Guards every state transition together with the payload it publishes.
    ///
    /// Publication order is *payload first, state second*: a thread that
    /// observes `Reserved` / `Complete` must also observe the offset / committed
    /// size that belongs to that transition, so the state store is the release
    /// operation and nothing may be written after it.  The transitions are cold
    /// (one reservation and one terminal state per request), so a spin flag is
    /// enough and keeps the receipt small.
    std::atomic_flag _transition_lock = ATOMIC_FLAG_INIT;

private:
    struct TransitionGuard {
        std::atomic_flag &lock;
        explicit TransitionGuard(std::atomic_flag &l) noexcept : lock{l} {
            while (lock.test_and_set(std::memory_order_acquire)) {}
        }
        TransitionGuard(TransitionGuard const &) = delete;
        TransitionGuard &operator=(TransitionGuard const &) = delete;
        ~TransitionGuard() noexcept { lock.clear(std::memory_order_release); }
    };

public:
    explicit DStorageAppendReceipt(size_t size_bytes) noexcept
        : _size_bytes{size_bytes} {}
    DStorageAppendReceipt(DStorageAppendReceipt const &) = delete;
    DStorageAppendReceipt &operator=(DStorageAppendReceipt const &) = delete;

    /// Source size of the append, known at construction time.
    [[nodiscard]] size_t size_bytes() const noexcept { return _size_bytes; }
    [[nodiscard]] State state() const noexcept {
        return _state.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool pending() const noexcept { return state() == State::Pending; }
    [[nodiscard]] bool reserved() const noexcept {
        auto s = state();
        return s == State::Reserved || s == State::Complete;
    }
    [[nodiscard]] bool complete() const noexcept { return state() == State::Complete; }
    [[nodiscard]] bool failed() const noexcept { return state() == State::Failed; }

    /// Whether a reservation offset has been published.  Diagnostic only: it
    /// can never be true for a receipt that failed before its reservation (the
    /// offset is published under the same guard as the `Reserved` transition).
    [[nodiscard]] bool offset_assigned() const noexcept {
        return _offset_assigned.load(std::memory_order_acquire);
    }
    /// Offset the backend reserved.  Readable once the reservation happened
    /// (also after a later failure, so a caller can see what was reserved); the
    /// *bytes* at that offset are only valid after `Complete`.
    [[nodiscard]] size_t offset_bytes() const noexcept {
        LUISA_ASSERT(_offset_assigned.load(std::memory_order_acquire),
                     "DStorageAppendReceipt::offset_bytes() needs a reservation; "
                     "the value is only known after submission.");
        return _offset_bytes.load(std::memory_order_relaxed);
    }
    /// Committed logical file size after this append, valid once `complete()`.
    [[nodiscard]] size_t committed_size() const noexcept {
        LUISA_ASSERT(complete(),
                     "DStorageAppendReceipt::committed_size() is only valid after "
                     "the append completed (observe the ordered event or "
                     "synchronize() first).");
        return _committed_size.load(std::memory_order_acquire);
    }

    // ---- backend-facing transitions ---------------------------------------
    // A receipt is reserved at most once and reaches exactly one terminal state.
    // The ordering guarantee a caller relies on is the stream event /
    // `synchronize()`, not the receipt's own atomics, so a caller must not read
    // `committed_size()` from another thread while the operation is in flight.
    // What the atomics do guarantee is that a thread which *does* observe a
    // terminal state also observes the payload published with it.

    /// `Pending -> Reserved`, publishing the assigned offset.  Returns false when
    /// the receipt was already reserved (or failed), and in that case the offset
    /// is not readable: the offset is stored before the state transition under
    /// the same guard, so a failed transition never publishes a reservation.
    bool set_reserved(size_t offset_bytes) noexcept {
        TransitionGuard guard{_transition_lock};
        if (_state.load(std::memory_order_relaxed) != State::Pending) {
            return false;
        }
        _offset_bytes.store(offset_bytes, std::memory_order_relaxed);
        _offset_assigned.store(true, std::memory_order_release);
        _state.store(State::Reserved, std::memory_order_release);
        return true;
    }
    /// `Reserved -> Complete`, publishing the committed logical size.  Returns
    /// false when the receipt was not reserved or already finished.
    ///
    /// The size is stored *before* `Complete` becomes visible, so a thread that
    /// observes `Complete` can never read a stale committed size.
    bool set_completed(size_t committed_size) noexcept {
        TransitionGuard guard{_transition_lock};
        if (_state.load(std::memory_order_relaxed) != State::Reserved) {
            return false;
        }
        _committed_size.store(committed_size, std::memory_order_relaxed);
        _state.store(State::Complete, std::memory_order_release);
        return true;
    }
    /// `Pending|Reserved -> Failed`.  Returns false when the receipt already
    /// reached a terminal state.
    bool set_failed() noexcept {
        TransitionGuard guard{_transition_lock};
        auto s = _state.load(std::memory_order_relaxed);
        if (s == State::Pending || s == State::Reserved) {
            _state.store(State::Failed, std::memory_order_release);
            return true;
        }
        return false;
    }
};

/// One device-to-file/host write request.
///
/// `required_destination_size_bytes()` is what the device source provides; a
/// short *fixed* destination is an error (never a truncated transfer), a larger
/// one leaves its tail unchanged.  Growing/append destinations reserve their
/// range at submission time (see `DStorageAppendReceipt`), not at construction.
///
/// A file destination carries a `luisa::shared_ptr` to the handle's
/// `DStorageFileControl`, so the command (and every descriptor/batch copy of it)
/// keeps the frontend access/growth state alive through backend completion even
/// if every `DStorageFile` wrapper is destroyed right after dispatch.  A
/// manually built file destination without that control block is fail-closed for
/// later validation (`has_file_control()`).
class DStorageWriteCommand : public CustomCommand {

public:
    using BufferSource = DStorageReadCommand::BufferRequest;
    using TextureSource = DStorageReadCommand::TextureRequest;
    using MultiSubresourceTextureSource =
        DStorageReadCommand::MultiSubresourceTextureRequest;

    /// A sparse tile box as a *source*, plus the shape/stride metadata the read
    /// request cannot describe.
    struct SparseTileSource {
        DStorageReadCommand::SparseTileRequest request;
        /// Native texel/block extent of one tile of the resource.
        uint32_t tile_shape[3u]{1u, 1u, 1u};
        /// Output stride of one tile (DX = 64 KiB, Vulkan = resource value).
        size_t tile_size_bytes{0u};
    };

    using Source = luisa::variant<
        BufferSource,
        TextureSource,
        MultiSubresourceTextureSource,
        SparseTileSource>;

    enum class FileWriteMode : uint8_t {
        /// write inside an existing committed range; never grows
        Fixed = 0,
        /// may extend EOF and zero-fill the reserved gap
        Grow = 1
    };

    /// File destination.  `size_bytes` is the *capacity* for `Fixed` and the
    /// required source size for `Grow`.
    struct FileDestination {
        uint64_t handle;
        size_t offset_bytes;
        size_t size_bytes;
        FileWriteMode mode{FileWriteMode::Fixed};
        /// Shared frontend state of `handle` (access, committed/reserved size,
        /// growth failure).
        ///
        /// The factories in `dstorage_ext.hpp` always populate it, so a command
        /// keeps the control block - and therefore the growth state a backend
        /// commit updates - alive even after every `DStorageFile` wrapper of the
        /// handle has been destroyed.  A manually built destination may leave it
        /// null; later validation rejects such a destination as fail-closed
        /// (`DStorageWriteCommand::has_file_control()`), because it cannot verify
        /// the write's growth/access contract.
        luisa::shared_ptr<DStorageFileControl> control;
    };

    /// Append destination: the backend assigns `offset_bytes` at submission.
    struct AppendFileDestination {
        uint64_t handle;
        size_t size_bytes;///< required source bytes
        luisa::shared_ptr<DStorageAppendReceipt> receipt;
        /// Same retained frontend control block as `FileDestination::control`.
        luisa::shared_ptr<DStorageFileControl> control;
    };

    /// Pinned/backend-owned host range (a `MemoryDestination`).
    struct MemoryDestination {
        uint64_t handle;
        size_t offset_bytes;
        size_t size_bytes;
    };

    /// Raw caller memory (no registered handle).
    struct RawMemoryDestination {
        void *data;
        size_t size_bytes;
    };

    using Destination = luisa::variant<
        FileDestination,
        AppendFileDestination,
        MemoryDestination,
        RawMemoryDestination>;

    using TextureDownloadMode = DStorageTextureDownloadMode;

private:
    Source _source;
    Destination _destination;
    TextureDownloadMode _texture_download_mode{TextureDownloadMode::Auto};
    DStorageWriteFlags _flags{DStorageWriteFlags::None};
    uint64_t _cancellation_tag{0u};

public:
    DStorageWriteCommand(Source source, Destination destination,
                         TextureDownloadMode texture_download_mode = TextureDownloadMode::Auto,
                         DStorageWriteFlags flags = DStorageWriteFlags::None,
                         uint64_t cancellation_tag = 0u) noexcept
        : _source{std::move(source)},
          _destination{std::move(destination)},
          _texture_download_mode{texture_download_mode},
          _flags{flags},
          _cancellation_tag{cancellation_tag} {}

    [[nodiscard]] auto const &source() const noexcept { return _source; }
    [[nodiscard]] auto const &destination() const noexcept { return _destination; }
    [[nodiscard]] auto texture_download_mode() const noexcept { return _texture_download_mode; }
    [[nodiscard]] auto flags() const noexcept { return _flags; }
    [[nodiscard]] bool flush_on_completion() const noexcept {
        // Deliberately no free `operator&` on the flags enum: a namespace-scope
        // bitwise operator in `luisa::compute` would break the DSL's ADL-only
        // operator lookup for `Expr<T>`.
        return (to_underlying(_flags) &
                to_underlying(DStorageWriteFlags::FlushOnCompletion)) != 0u;
    }
    [[nodiscard]] auto cancellation_tag() const noexcept { return _cancellation_tag; }
    void set_cancellation_tag(uint64_t tag) noexcept { _cancellation_tag = tag; }

    /// Bytes the device source provides, i.e. the destination bytes this write
    /// requires when it is fully satisfied.
    ///
    /// A sparse-tile product is computed with checked arithmetic; an overflow
    /// yields 0 here and is reported by `source_size_overflow()`, which every
    /// dispatch check must treat as a rejection (`destination_too_small()`
    /// already does).
    [[nodiscard]] static size_t required_source_size_bytes(Source const &source) noexcept {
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

    /// Checked byte size of a sparse-tile source:
    /// `tile_size_bytes * tile_count.x * tile_count.y * tile_count.z`, using the
    /// existing 64 KiB contract when the source carries stride 0.  Returns false
    /// when the product does not fit in `size_t`.
    [[nodiscard]] static bool checked_sparse_source_size(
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

    /// True when `required_source_size_bytes(source)` overflowed `size_t`; such a
    /// request is invalid and must be rejected before any backend work.
    [[nodiscard]] static bool source_size_overflow(Source const &source) noexcept {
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

    /// Capacity of the destination, i.e. the largest range it can hold.
    /// Growing/append destinations are unbounded (`SIZE_MAX`).
    [[nodiscard]] static size_t destination_capacity_bytes(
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

    [[nodiscard]] size_t required_destination_size_bytes() const noexcept {
        return required_source_size_bytes(_source);
    }
    /// True when `required_destination_size_bytes()` overflowed (see
    /// `source_size_overflow(Source const &)`).
    [[nodiscard]] bool source_size_overflow() const noexcept {
        return source_size_overflow(_source);
    }
    [[nodiscard]] size_t destination_capacity() const noexcept {
        return destination_capacity_bytes(_destination);
    }
    /// True when this write must be rejected before dispatch: the destination
    /// cannot hold the whole request (a short *fixed* destination is an error,
    /// never a truncated transfer) or the source size overflowed.
    [[nodiscard]] bool destination_too_small() const noexcept {
        return source_size_overflow() ||
               required_destination_size_bytes() > destination_capacity();
    }
    /// Bytes this write actually moves: the whole source for a fixed destination
    /// that is large enough, otherwise the (invalid) clamped value that a
    /// diagnostic reports (0 for an overflowing source size).  A backend must
    /// reject the command when `destination_too_small()` is true instead of
    /// performing this clamped transfer.
    [[nodiscard]] size_t effective_transfer_size() const noexcept {
        auto required = required_destination_size_bytes();
        auto capacity = destination_capacity();
        return required < capacity ? required : capacity;
    }

    [[nodiscard]] bool is_file_destination() const noexcept {
        return luisa::holds_alternative<FileDestination>(_destination) ||
               luisa::holds_alternative<AppendFileDestination>(_destination);
    }
    [[nodiscard]] bool is_append() const noexcept {
        return luisa::holds_alternative<AppendFileDestination>(_destination);
    }
    [[nodiscard]] bool is_growing() const noexcept {
        if (auto f = luisa::get_if<FileDestination>(&_destination)) {
            return f->mode == FileWriteMode::Grow;
        }
        return is_append();
    }
    [[nodiscard]] bool is_fixed() const noexcept {
        if (auto f = luisa::get_if<FileDestination>(&_destination)) {
            return f->mode == FileWriteMode::Fixed;
        }
        return false;
    }
    [[nodiscard]] bool is_memory_destination() const noexcept {
        return luisa::holds_alternative<MemoryDestination>(_destination);
    }
    [[nodiscard]] bool is_raw_memory_destination() const noexcept {
        return luisa::holds_alternative<RawMemoryDestination>(_destination);
    }

    [[nodiscard]] FileDestination const *file_destination() const noexcept {
        return luisa::get_if<FileDestination>(&_destination);
    }
    [[nodiscard]] AppendFileDestination const *append_destination() const noexcept {
        return luisa::get_if<AppendFileDestination>(&_destination);
    }
    [[nodiscard]] MemoryDestination const *memory_destination() const noexcept {
        return luisa::get_if<MemoryDestination>(&_destination);
    }
    [[nodiscard]] RawMemoryDestination const *raw_memory_destination() const noexcept {
        return luisa::get_if<RawMemoryDestination>(&_destination);
    }

    /// True when this command carries the frontend control block of its file
    /// destination (`FileDestination::control` / `AppendFileDestination::control`)
    /// and that block belongs to the same handle.
    ///
    /// The factories of `dstorage_ext.hpp` always populate it, so a command keeps
    /// the growth state alive after the last wrapper is destroyed.  A manually
    /// built file destination may leave the control block null; validation and
    /// dispatch must reject such a command (fail closed) instead of trusting an
    /// unverifiable growth/access state.  Defined in `dstorage_ext.hpp`, where the
    /// complete control block type is available.
    [[nodiscard]] bool has_file_control() const noexcept;

    [[nodiscard]] uint64_t custom_cmd_uuid() const noexcept override {
        return to_underlying(CustomCommandUUID::DSTORAGE_WRITE);
    }
    LUISA_MAKE_COMMAND_COMMON(StreamTag::CUSTOM)
};

/// Result of `DStorageFile::append_from()`: the command to submit plus the
/// receipt that reports the reserved offset and the committed size.
struct DStorageAppendRequest {
    luisa::unique_ptr<DStorageWriteCommand> command;
    luisa::shared_ptr<DStorageAppendReceipt> receipt;
};

/// One entry of a `DStorageWriteBatchCommand`, i.e. exactly the four values a
/// `DStorageWriteCommand` carries, as a plain value so a batch of thousands of
/// fragments costs one contiguous allocation and no virtual dispatch.
struct DStorageWriteDesc {
    DStorageWriteCommand::Source source;
    DStorageWriteCommand::Destination destination;
    DStorageTextureDownloadMode texture_download_mode{DStorageTextureDownloadMode::Auto};
    DStorageWriteFlags flags{DStorageWriteFlags::None};

    /// Source bytes this entry moves (same contract as the single command).
    [[nodiscard]] size_t required_destination_size_bytes() const noexcept;
    /// True when the source size overflowed `size_t` (see
    /// `DStorageWriteCommand::source_size_overflow`).
    [[nodiscard]] bool source_size_overflow() const noexcept;
    [[nodiscard]] size_t destination_capacity_bytes() const noexcept;
    [[nodiscard]] size_t effective_transfer_size() const noexcept;
    /// True when the entry must be rejected before dispatch (short fixed
    /// destination or overflowing source size).
    [[nodiscard]] bool destination_too_small() const noexcept;
    /// True when the file destination carries the shared frontend control block
    /// of the same handle (see `DStorageWriteCommand::has_file_control`).
    [[nodiscard]] bool has_file_control() const noexcept;
    [[nodiscard]] bool flush_on_completion() const noexcept;
    [[nodiscard]] DStorageWriteCommand::FileDestination const *file_destination() const noexcept;
    [[nodiscard]] DStorageWriteCommand::AppendFileDestination const *append_destination() const noexcept;
    [[nodiscard]] DStorageWriteCommand::MemoryDestination const *memory_destination() const noexcept;
    [[nodiscard]] DStorageWriteCommand::RawMemoryDestination const *raw_memory_destination() const noexcept;
};

/// A batch of direct-storage writes submitted as a single command.
///
/// Ordering: by default overlapping destinations retain descriptor order;
/// independent ranges may overlap in execution where the backend proves there is
/// no hazard.  `UnorderedDestinations` promises that every resolved destination
/// range is disjoint (validation still checks it) which enables native batches,
/// parallel staged writes and copy coalescing.
///
/// Every file destination descriptor retains its handle's shared
/// `DStorageFileControl`, so the batch keeps the growth state alive exactly like
/// the single-write command does.
class DStorageWriteBatchCommand final : public CustomCommand {

private:
    luisa::vector<DStorageWriteDesc> _requests;
    DStorageWriteBatchFlags _flags{DStorageWriteBatchFlags::None};
    uint64_t _cancellation_tag{0u};

public:
    DStorageWriteBatchCommand(luisa::vector<DStorageWriteDesc> requests,
                              DStorageWriteBatchFlags flags = DStorageWriteBatchFlags::None,
                              uint64_t cancellation_tag = 0u) noexcept
        : _requests{std::move(requests)},
          _flags{flags},
          _cancellation_tag{cancellation_tag} {}

    [[nodiscard]] auto requests() const noexcept {
        return luisa::span<const DStorageWriteDesc>{_requests.data(), _requests.size()};
    }
    [[nodiscard]] auto flags() const noexcept { return _flags; }
    [[nodiscard]] bool unordered_destinations() const noexcept {
        return (to_underlying(_flags) &
                to_underlying(DStorageWriteBatchFlags::UnorderedDestinations)) != 0u;
    }
    [[nodiscard]] bool flush_on_completion() const noexcept {
        return (to_underlying(_flags) &
                to_underlying(DStorageWriteBatchFlags::FlushOnCompletion)) != 0u;
    }
    [[nodiscard]] auto cancellation_tag() const noexcept { return _cancellation_tag; }
    [[nodiscard]] auto size() const noexcept { return _requests.size(); }
    [[nodiscard]] bool empty() const noexcept { return _requests.empty(); }

    [[nodiscard]] uint64_t custom_cmd_uuid() const noexcept override {
        return to_underlying(CustomCommandUUID::DSTORAGE_WRITE_BATCH);
    }
    LUISA_MAKE_COMMAND_COMMON(StreamTag::CUSTOM)
};

// ---------------------------------------------------------------------------
// DStorageWriteDesc accessors (defined after `DStorageWriteCommand`)
// ---------------------------------------------------------------------------

inline size_t DStorageWriteDesc::required_destination_size_bytes() const noexcept {
    return DStorageWriteCommand::required_source_size_bytes(source);
}

inline bool DStorageWriteDesc::source_size_overflow() const noexcept {
    return DStorageWriteCommand::source_size_overflow(source);
}

inline size_t DStorageWriteDesc::destination_capacity_bytes() const noexcept {
    return DStorageWriteCommand::destination_capacity_bytes(destination);
}

inline size_t DStorageWriteDesc::effective_transfer_size() const noexcept {
    auto required = required_destination_size_bytes();
    auto capacity = destination_capacity_bytes();
    return required < capacity ? required : capacity;
}

inline bool DStorageWriteDesc::destination_too_small() const noexcept {
    return source_size_overflow() ||
           required_destination_size_bytes() > destination_capacity_bytes();
}

inline bool DStorageWriteDesc::flush_on_completion() const noexcept {
    return (to_underlying(flags) &
            to_underlying(DStorageWriteFlags::FlushOnCompletion)) != 0u;
}

inline DStorageWriteCommand::FileDestination const *
DStorageWriteDesc::file_destination() const noexcept {
    return luisa::get_if<DStorageWriteCommand::FileDestination>(&destination);
}

inline DStorageWriteCommand::AppendFileDestination const *
DStorageWriteDesc::append_destination() const noexcept {
    return luisa::get_if<DStorageWriteCommand::AppendFileDestination>(&destination);
}

inline DStorageWriteCommand::MemoryDestination const *
DStorageWriteDesc::memory_destination() const noexcept {
    return luisa::get_if<DStorageWriteCommand::MemoryDestination>(&destination);
}

inline DStorageWriteCommand::RawMemoryDestination const *
DStorageWriteDesc::raw_memory_destination() const noexcept {
    return luisa::get_if<DStorageWriteCommand::RawMemoryDestination>(&destination);
}

}// namespace luisa::compute
