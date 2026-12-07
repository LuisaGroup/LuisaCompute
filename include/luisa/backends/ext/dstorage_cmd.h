#pragma once

#include <luisa/runtime/rhi/command.h>
#include <luisa/runtime/rhi/pixel.h>
#include <luisa/backends/ext/registry.h>
#include <luisa/backends/ext/dstorage_ext_interface.h>

namespace luisa::compute {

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

}// namespace luisa::compute
