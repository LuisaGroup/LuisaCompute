#pragma once

#include <cstdint>
#include <luisa/runtime/rhi/dstorage_command.h>

namespace luisa::compute {

// ---------------------------------------------------------------------------
// Shared, checked write planning (validation + backend dispatch)
// ---------------------------------------------------------------------------
// Everything in this header is a pure frontend computation: it resolves the
// byte geometry of one `DStorageWriteCommand` / `DStorageWriteDesc` and reports
// why the request is not executable.  It never touches a GPU, an OS file or the
// reservation frontier, so the same checks are reused by
// * `lc::validation::Stream` (before forwarding a command) and
// * every backend download engine (before it reserves or emits work).
//
// A plan is *pre-reservation*: `zero_fill_*` describes the gap the backend would
// expose for a growing request and `frontier_after_bytes` the frontier it would
// publish, but nothing is reserved, zeroed or committed here.  Only the backend's
// `DStorageFileControl::reserve_*` performs a reservation.

// ---------------------------------------------------------------------------
// Checked external layouts
// ---------------------------------------------------------------------------
// The read path's `dstorage_texture_source_size()` /
// `dstorage_multi_subresource_source_size()` are plain multiplies because a read
// request is clamped by its source view anyway.  A write must reject an
// overflowing layout *before* any backend work, because a wrapped size would
// become a small, believable byte count.

/// Checked `a + b`; returns false (and leaves `out` untouched) on overflow.
[[nodiscard]] constexpr bool dstorage_checked_add(size_t a, size_t b,
                                                  size_t &out) noexcept {
    if (b > std::numeric_limits<size_t>::max() - a) { return false; }
    out = a + b;
    return true;
}

/// Checked end address of the raw host interval `[data, data + size_bytes)`.
///
/// Returns false when the interval wraps the address space: such a range cannot be
/// described (or compared) as bytes, so a caller must reject it instead of
/// wrapping into a plausible, tiny interval.
[[nodiscard]] inline bool dstorage_checked_address_end(
    void *data, size_t size_bytes, uintptr_t &out) noexcept {
    auto base = reinterpret_cast<uintptr_t>(data);
    if (base > std::numeric_limits<uintptr_t>::max() - size_bytes) {
        return false;
    }
    out = base + size_bytes;
    return true;
}

/// Checked counterpart of
/// `dstorage_texture_source_size(storage, size, layout, row_pitch, slice_pitch)`.
///
/// Returns false when a pitch product does not fit in `size_t`.  A zero extent
/// yields 0 (validity is a separate layout question, see
/// `dstorage_check_texture_write_layout()`).
[[nodiscard]] constexpr bool dstorage_checked_texture_source_size(
    PixelStorage storage, uint3 size, DStorageTextureLayout layout,
    uint32_t custom_row_pitch, uint32_t custom_slice_pitch,
    size_t &out) noexcept {
    auto row_pitch = dstorage_texture_effective_row_pitch(
        storage, size.x, layout, custom_row_pitch);
    size_t slice_pitch = 0u;
    if (layout == DStorageTextureLayout::Custom && custom_slice_pitch != 0u) {
        slice_pitch = static_cast<size_t>(custom_slice_pitch);
    } else if (!dstorage_checked_mul(
                   row_pitch, dstorage_texture_row_count(storage, size.y),
                   slice_pitch)) {
        return false;
    }
    return dstorage_checked_mul(slice_pitch, static_cast<size_t>(size.z), out);
}

/// Checked counterpart of `dstorage_multi_subresource_source_size()`.
///
/// A mip chain cannot use `DStorageTextureLayout::Custom` (the request carries no
/// per-level pitch fields), so that layout returns false instead of guessing.
/// Levels are packed back to back in ascending level order.
///
/// `level_count` is caller-controlled: the loop is safe (each level only shifts),
/// but a caller that iterates levels itself must validate `first_level` /
/// `level_count` first (see `dstorage_check_multi_subresource_write_layout()`).
[[nodiscard]] constexpr bool dstorage_checked_multi_subresource_source_size(
    PixelStorage storage, uint3 base_size, uint32_t first_level,
    uint32_t level_count, DStorageTextureLayout layout,
    size_t &out) noexcept {
    if (layout == DStorageTextureLayout::Custom ||
        first_level >= 32u || level_count > 32u - first_level) {
        return false;
    }
    size_t total = 0u;
    for (uint32_t i = 0u; i < level_count; i++) {
        auto level = static_cast<uint64_t>(first_level) + i;
        auto shift = level >= 32u ? 32u : static_cast<uint32_t>(level);
        auto width = shift >= 32u ? 1u : base_size.x >> shift;
        auto height = shift >= 32u ? 1u : base_size.y >> shift;
        auto depth = shift >= 32u ? 1u : base_size.z >> shift;
        size_t level_bytes = 0u;
        if (!dstorage_checked_texture_source_size(
                storage,
                uint3{width == 0u ? 1u : width,
                      height == 0u ? 1u : height,
                      depth == 0u ? 1u : depth},
                layout, 0u, 0u, level_bytes) ||
            !dstorage_checked_add(total, level_bytes, total)) {
            return false;
        }
    }
    out = total;
    return true;
}

// ---------------------------------------------------------------------------
// Rejection reasons
// ---------------------------------------------------------------------------

/// Why a write request is not executable.  `None` is the only success value: an
/// unsupported or self-contradictory variant is always rejected, never
/// reinterpreted as another kind of request.
enum class DStorageWriteReject : uint8_t {
    None = 0,
    /// A texture / mip-chain / sparse-tile source with a zero extent or tile
    /// count.  A zero-extent device request is never a no-op (only a zero-byte
    /// buffer source is).
    ZeroExtentSource,
    /// A checked size computation overflowed `size_t`.
    SourceSizeOverflow,
    /// `DStorageTextureLayout::Custom` combined with a mip chain, which has no
    /// per-level pitch fields.
    CustomLayoutMipChain,
    /// A texture layout that cannot describe the external bytes: an explicit
    /// pitch outside `Custom`, a custom row pitch below the tight row, a custom
    /// slice pitch below `row_pitch * block_rows`, or an unknown layout value.
    ///
    /// A pitch that is not integral in block bytes (`row_pitch % block_bytes`)
    /// or a slice pitch that is not a whole number of rows is **not** rejected
    /// here: those are native Vulkan copy constraints, and a backend that cannot
    /// express them uses a tight GPU copy plus one host re-pitch.
    InvalidTextureLayout,
    /// Sparse-tile metadata that cannot describe a tile: a zero `tile_shape`, a
    /// tight full-tile footprint above the advertised `tile_size_bytes`, or a
    /// wrapped footprint.
    InvalidSparseLayout,
    /// `tile_offset + tile_count` exceeds the mip's tile grid.
    SparseTileOutOfRange,
    /// The destination cannot hold the whole request (a short fixed destination
    /// is an error, never a truncated transfer).
    DestinationTooSmall,
    /// `destination offset + required bytes` overflows `size_t`.
    DestinationOffsetOverflow,
    /// A file destination without the shared `DStorageFileControl` of the same
    /// handle: access and growth state cannot be verified, so the request is
    /// fail-closed.
    MissingFileControl,
    /// The destination handle was not granted write access (`DStorageFileAccess`
    /// / `DStorageHostMemoryUsage`).
    DestinationNotWritable,
    /// A *fixed* file write would extend EOF, which only `Grow`/`Append` may do.
    FixedBeyondCommitted,
    /// A previous growth/append of this handle failed; growth is poisoned.
    GrowthFailed,
    /// An append destination without a receipt to publish the reservation to.
    MissingAppendReceipt,
    /// A growing/append destination whose recorded size differs from the source
    /// size (only the source size may be reserved).
    DestinationSizeMismatch,
    /// A raw host destination that is null although the request moves bytes.
    NullRawDestination,
    /// A file/append/host destination that names `invalid_resource_handle`, or a
    /// known host state that belongs to another handle.  Neither can be trusted.
    InvalidDestinationHandle,
    /// An append receipt that is not `Pending` any more: a reservation is published
    /// at most once, so an already reserved (or finished) receipt cannot describe a
    /// new request.
    AppendReceiptNotPending,
    /// `data + size_bytes` of a raw host destination wraps the address space, so the
    /// interval it covers cannot be described (or validated) as bytes.
    RawAddressOverflow,
    /// A positioned file destination carries an unknown FileWriteMode value.
    InvalidFileWriteMode,
};

/// Printable name of `reject` (diagnostics only; `None` maps to `"None"`).
[[nodiscard]] constexpr luisa::string_view dstorage_write_reject_name(
    DStorageWriteReject reject) noexcept {
    switch (reject) {
        case DStorageWriteReject::None: return "None";
        case DStorageWriteReject::ZeroExtentSource: return "ZeroExtentSource";
        case DStorageWriteReject::SourceSizeOverflow: return "SourceSizeOverflow";
        case DStorageWriteReject::CustomLayoutMipChain: return "CustomLayoutMipChain";
        case DStorageWriteReject::InvalidTextureLayout: return "InvalidTextureLayout";
        case DStorageWriteReject::InvalidSparseLayout: return "InvalidSparseLayout";
        case DStorageWriteReject::SparseTileOutOfRange: return "SparseTileOutOfRange";
        case DStorageWriteReject::DestinationTooSmall: return "DestinationTooSmall";
        case DStorageWriteReject::DestinationOffsetOverflow: return "DestinationOffsetOverflow";
        case DStorageWriteReject::MissingFileControl: return "MissingFileControl";
        case DStorageWriteReject::DestinationNotWritable: return "DestinationNotWritable";
        case DStorageWriteReject::FixedBeyondCommitted: return "FixedBeyondCommitted";
        case DStorageWriteReject::GrowthFailed: return "GrowthFailed";
        case DStorageWriteReject::MissingAppendReceipt: return "MissingAppendReceipt";
        case DStorageWriteReject::DestinationSizeMismatch: return "DestinationSizeMismatch";
        case DStorageWriteReject::NullRawDestination: return "NullRawDestination";
        case DStorageWriteReject::InvalidDestinationHandle: return "InvalidDestinationHandle";
        case DStorageWriteReject::AppendReceiptNotPending: return "AppendReceiptNotPending";
        case DStorageWriteReject::RawAddressOverflow: return "RawAddressOverflow";
        case DStorageWriteReject::InvalidFileWriteMode: return "InvalidFileWriteMode";
    }
    return "Unknown";
}

// ---------------------------------------------------------------------------
// Layout checks (no resource lookups)
// ---------------------------------------------------------------------------

/// Checked external contract of one texture-region source.
///
/// This is the *plan* contract, i.e. what the bytes described by the request must
/// look like regardless of backend:
/// * `RowPitchAligned256` / `Tight` carry no explicit pitches (an explicit pitch
///   there would describe different bytes than the caller asked for);
/// * `Custom` requires a row pitch of at least the tight row pitch and a slice
///   pitch of at least `row_pitch * block_rows` (checked arithmetic).  A zero
///   pitch falls back to the tight value, as documented on the request.
///
/// What is deliberately *not* required: `row_pitch % block_bytes == 0` and
/// `slice_pitch % row_pitch == 0`.  Both are native Vulkan
/// `VkBufferImageCopy2` constraints (`bufferRowLength` / `bufferImageHeight` are
/// texel units), not properties of the external bytes; a backend that cannot
/// express a legal custom layout issues a tight GPU copy and re-pitches on the
/// host instead of rejecting the request.
[[nodiscard]] constexpr DStorageWriteReject dstorage_check_texture_write_layout(
    DStorageReadCommand::TextureRequest const &request) noexcept {
    auto const &size = request.size;
    if (size[0] == 0u || size[1] == 0u || size[2] == 0u) {
        return DStorageWriteReject::ZeroExtentSource;
    }
    switch (request.layout) {
        case DStorageTextureLayout::Tight:
        case DStorageTextureLayout::RowPitchAligned256:
            // Explicit pitches are only meaningful for `Custom`; silently
            // ignoring them would describe different bytes than the caller asked
            // for.
            return request.row_pitch_bytes == 0u && request.slice_pitch_bytes == 0u ? DStorageWriteReject::None : DStorageWriteReject::InvalidTextureLayout;
        case DStorageTextureLayout::Custom: break;
        default: return DStorageWriteReject::InvalidTextureLayout;
    }
    auto tight_row = dstorage_texture_tight_row_pitch(request.storage, size[0]);
    auto rows = dstorage_texture_row_count(request.storage, size[1]);
    auto row_pitch = request.row_pitch_bytes == 0u ? tight_row : static_cast<size_t>(request.row_pitch_bytes);
    if (row_pitch < tight_row) {
        return DStorageWriteReject::InvalidTextureLayout;
    }
    size_t packed_slice = 0u;
    if (!dstorage_checked_mul(row_pitch, rows, packed_slice)) {
        return DStorageWriteReject::SourceSizeOverflow;
    }
    auto slice_pitch = request.slice_pitch_bytes == 0u ? packed_slice : static_cast<size_t>(request.slice_pitch_bytes);
    if (slice_pitch < packed_slice) {
        return DStorageWriteReject::InvalidTextureLayout;
    }
    return DStorageWriteReject::None;
}

/// Checked external contract of one mip-chain source: no `Custom` layout, at
/// least one level, no zero base extent and no level beyond the 32 levels a
/// `uint32` extent can describe.
[[nodiscard]] constexpr DStorageWriteReject dstorage_check_multi_subresource_write_layout(
    DStorageReadCommand::MultiSubresourceTextureRequest const &request) noexcept {
    if (request.base_size[0] == 0u || request.base_size[1] == 0u ||
        request.base_size[2] == 0u || request.level_count == 0u) {
        return DStorageWriteReject::ZeroExtentSource;
    }
    if (request.layout == DStorageTextureLayout::Custom) {
        return DStorageWriteReject::CustomLayoutMipChain;
    }
    if (request.layout != DStorageTextureLayout::Tight &&
        request.layout != DStorageTextureLayout::RowPitchAligned256) {
        return DStorageWriteReject::InvalidTextureLayout;
    }
    if (request.first_level >= 32u ||
        request.level_count > 32u - request.first_level) {
        return DStorageWriteReject::InvalidTextureLayout;
    }
    size_t total = 0u;
    return dstorage_checked_multi_subresource_source_size(
               request.storage,
               uint3{request.base_size[0], request.base_size[1], request.base_size[2]},
               request.first_level, request.level_count, request.layout, total) ?
               DStorageWriteReject::None :
               DStorageWriteReject::SourceSizeOverflow;
}

/// Checked metadata of one sparse-tile source.
///
/// The stride zero of `DStorageWriteCommand::SparseTileSource` means "the
/// existing 64 KiB sparse contract".  A tight full tile of `tile_shape` must fit
/// the advertised stride, otherwise the shape and the tile-grid dimensions have
/// been confused (or the format cannot be represented) and the request is
/// rejected instead of writing implausible bytes.
[[nodiscard]] constexpr DStorageWriteReject dstorage_check_sparse_tile_write_layout(
    DStorageWriteCommand::SparseTileSource const &source) noexcept {
    auto const &request = source.request;
    if (request.tile_count[0] == 0u || request.tile_count[1] == 0u ||
        request.tile_count[2] == 0u) {
        return DStorageWriteReject::ZeroExtentSource;
    }
    if (source.tile_shape[0] == 0u || source.tile_shape[1] == 0u ||
        source.tile_shape[2] == 0u) {
        return DStorageWriteReject::InvalidSparseLayout;
    }
    auto stride = source.tile_size_bytes != 0u ? source.tile_size_bytes : dstorage_sparse_tile_size;
    auto footprint = checked_pixel_storage_size(
        request.storage,
        uint3{source.tile_shape[0], source.tile_shape[1], source.tile_shape[2]});
    if (!footprint) { return DStorageWriteReject::InvalidSparseLayout; }
    if (footprint.size > stride) { return DStorageWriteReject::InvalidSparseLayout; }
    return DStorageWriteReject::None;
}

/// `tile_offset + tile_count` against the tile grid of `mip_level`, i.e.
/// `ceil(max(base_extent >> level, 1) / tile_shape)` per axis.
///
/// Mirrors `luisa::compute::detail::plan_sparse_texture_tile_region()` (the
/// helper `SparseImage::map_tile` / `SparseVolume::map_tile` use), so a
/// DStorage tile box addresses exactly the same grid.  Mip-tail regions that the
/// standard grid contract cannot describe are rejected.
[[nodiscard]] constexpr DStorageWriteReject dstorage_check_sparse_tile_grid(
    uint3 base_extent, uint3 tile_shape, uint32_t mip_levels,
    uint32_t mip_level, uint3 tile_offset, uint3 tile_count) noexcept {
    if (mip_level >= mip_levels) { return DStorageWriteReject::SparseTileOutOfRange; }
    if (tile_count.x == 0u || tile_count.y == 0u || tile_count.z == 0u) {
        return DStorageWriteReject::ZeroExtentSource;
    }
    if (tile_shape.x == 0u || tile_shape.y == 0u || tile_shape.z == 0u) {
        return DStorageWriteReject::InvalidSparseLayout;
    }
    auto check_axis = [mip_level](uint32_t base_extent, uint32_t tile_shape,
                                  uint32_t tile_offset, uint32_t tile_count) noexcept {
        auto shifted = mip_level < 32u ? base_extent >> mip_level : 0u;
        auto mip_extent = shifted == 0u ? 1u : shifted;
        auto tile_grid = mip_extent / tile_shape +
                         static_cast<uint32_t>(mip_extent % tile_shape != 0u);
        if (tile_count > std::numeric_limits<uint32_t>::max() - tile_offset) {
            return DStorageWriteReject::SparseTileOutOfRange;
        }
        return tile_offset + tile_count > tile_grid ? DStorageWriteReject::SparseTileOutOfRange : DStorageWriteReject::None;
    };
    if (auto reject = check_axis(base_extent.x, tile_shape.x,
                                 tile_offset.x, tile_count.x);
        reject != DStorageWriteReject::None) {
        return reject;
    }
    if (auto reject = check_axis(base_extent.y, tile_shape.y,
                                 tile_offset.y, tile_count.y);
        reject != DStorageWriteReject::None) {
        return reject;
    }
    return check_axis(base_extent.z, tile_shape.z,
                      tile_offset.z, tile_count.z);
}

// ---------------------------------------------------------------------------
// Destination state and resolved plan
// ---------------------------------------------------------------------------

/// Snapshot of the frontend/validation state of a destination handle.
///
/// For a file destination it is the handle's shared `DStorageFileControl`
/// (access, committed EOF, reservation frontier, growth failure); for a pinned
/// host range it is the recorded usage/access and size.  `known == false` means
/// the caller could not resolve it, which makes a file destination fail closed.
struct DStorageWriteDestinationState {
    bool known{false};
    DStorageFileAccess access{DStorageFileAccess::ReadOnly};
    /// Committed logical size of a file / capacity of a host range.
    size_t committed_size_bytes{0u};
    /// Reservation frontier (files only; equals `committed_size_bytes` for host
    /// ranges).
    size_t reserved_size_bytes{0u};
    bool growth_failed{false};
    /// Handle this state was read from.  A file/append plan requires
    /// `state.handle == destination.handle` (and a destination handle that is not
    /// `invalid_resource_handle`), so a destination that keeps another handle's
    /// control block - or none at all - is never trusted.  `invalid_resource_handle`
    /// is *not* a wildcard here: an unrecorded state cannot describe a handle.
    uint64_t handle{invalid_resource_handle};
};

/// Resolved, checked geometry of one write request.
///
/// Every range is a *pre-reservation* value: an `Append` destination's
/// `data_offset_bytes` is the frontier observed while planning, and it is the
/// backend's reservation that decides the final offset.
struct DStorageWritePlan {
    DStorageWriteReject reject{DStorageWriteReject::None};
    /// True for a zero-byte request: nothing is transferred, reserved or
    /// zero-filled, even in `Grow`/`Append` mode.  The *structural* destination
    /// checks (control-block identity, receipt presence, granted access) still
    /// run first, so an unverifiable destination stays fail-closed.
    bool no_op{false};
    /// True when the request is a positioned grow or an append, i.e. when it may
    /// extend EOF.
    bool grows{false};
    /// Destination offset of the actual data.
    size_t data_offset_bytes{0u};
    /// Bytes of actual data (the source size).
    size_t data_size_bytes{0u};
    /// Frontier the request would publish (growing requests only; 0 otherwise).
    size_t frontier_after_bytes{0u};
    /// Newly exposed zero-fill gap (`[zero_fill_offset, +zero_fill_size)`); empty
    /// when the frontier does not advance or the data starts at the frontier.
    size_t zero_fill_offset_bytes{0u};
    size_t zero_fill_size_bytes{0u};

    [[nodiscard]] bool ok() const noexcept {
        return reject == DStorageWriteReject::None;
    }
    /// End of the actual data range.  Only meaningful for an `ok()` plan.
    [[nodiscard]] size_t data_end_bytes() const noexcept {
        return data_offset_bytes + data_size_bytes;
    }
    [[nodiscard]] bool zero_fills() const noexcept {
        return zero_fill_size_bytes != 0u;
    }
};

// ---------------------------------------------------------------------------
// Planning
// ---------------------------------------------------------------------------

/// Checked external byte size *and* layout contract of one write source.
///
/// Returns the first layout/overflow rejection of `source` (see
/// `dstorage_check_texture_write_layout()`,
/// `dstorage_check_multi_subresource_write_layout()` and
/// `dstorage_check_sparse_tile_write_layout()`), or `None` with the exact number
/// of external bytes written to `out`.  A zero-byte buffer source is `None`/0.
///
/// Both planning and the construction-time `DStorageDeviceView` factories use it,
/// so an overflowing or self-contradictory layout can never be turned into a
/// small, believable `_required_bytes` before validation sees it.
[[nodiscard]] inline DStorageWriteReject dstorage_check_write_source(
    DStorageWriteCommand::Source const &source, size_t &out) noexcept {
    auto reject = DStorageWriteReject::None;
    size_t required = 0u;
    luisa::visit(
        [&]<typename T>(T const &s) noexcept {
            if constexpr (std::is_same_v<T, DStorageWriteCommand::BufferSource>) {
                required = s.size_bytes;
            } else if constexpr (std::is_same_v<T, DStorageWriteCommand::TextureSource>) {
                reject = dstorage_check_texture_write_layout(s);
                if (reject != DStorageWriteReject::None) { return; }
                if (!dstorage_checked_texture_source_size(
                        s.storage, uint3{s.size[0], s.size[1], s.size[2]},
                        s.layout, s.row_pitch_bytes, s.slice_pitch_bytes,
                        required)) {
                    reject = DStorageWriteReject::SourceSizeOverflow;
                }
            } else if constexpr (std::is_same_v<T, DStorageWriteCommand::MultiSubresourceTextureSource>) {
                reject = dstorage_check_multi_subresource_write_layout(s);
                if (reject != DStorageWriteReject::None) { return; }
                if (!dstorage_checked_multi_subresource_source_size(
                        s.storage,
                        uint3{s.base_size[0], s.base_size[1], s.base_size[2]},
                        s.first_level, s.level_count, s.layout, required)) {
                    reject = DStorageWriteReject::SourceSizeOverflow;
                }
            } else if constexpr (std::is_same_v<T, DStorageWriteCommand::SparseTileSource>) {
                reject = dstorage_check_sparse_tile_write_layout(s);
                if (reject != DStorageWriteReject::None) { return; }
                if (!DStorageWriteCommand::checked_sparse_source_size(s, required)) {
                    reject = DStorageWriteReject::SourceSizeOverflow;
                }
            } else {
                static_assert(!std::is_same_v<T, T>, "unhandled DStorage write source");
            }
        },
        source);
    if (reject != DStorageWriteReject::None) { return reject; }
    out = required;
    return DStorageWriteReject::None;
}

/// Resolve and check one write request without reserving, zeroing or submitting
/// anything.
///
/// The returned value is `plan.reject`; `plan` is overwritten in every case, so
/// an invalid request never leaves a half-filled plan behind.
///
/// This is the *pure* single-request form: `state` is the caller's pre-reservation
/// snapshot.  A stream that plans several commands in record order must feed the
/// tentative frontier of an earlier growing/append plan back in; use
/// `DStorageWriteReservationCursor` for that instead of mutating a real
/// `DStorageFileControl`.
[[nodiscard]] inline DStorageWriteReject dstorage_plan_write(
    DStorageWriteCommand::Source const &source,
    DStorageWriteCommand::Destination const &destination,
    DStorageWriteDestinationState const &state,
    DStorageWritePlan &plan) noexcept {
    plan = DStorageWritePlan{};

    // ---- 1. source layout and checked size --------------------------------
    size_t required = 0u;
    if (auto reject = dstorage_check_write_source(source, required);
        reject != DStorageWriteReject::None) {
        plan.reject = reject;
        return reject;
    }

    // ---- 2. destination structure (fail closed) ----------------------------
    // A file/append destination must carry the handle's shared control block:
    // without it neither access nor growth state can be verified, so a manually
    // built destination is rejected instead of being trusted.  The recorded handle
    // must be the destination's own handle - `invalid_resource_handle` is not a
    // wildcard, and a destination that names an invalid handle is rejected too.
    auto state_matches_destination = [&state](uint64_t handle) noexcept {
        return handle != invalid_resource_handle && state.handle == handle;
    };
    if (auto file = luisa::get_if<DStorageWriteCommand::FileDestination>(&destination)) {
        if (file->handle == invalid_resource_handle) {
            plan.reject = DStorageWriteReject::InvalidDestinationHandle;
            return plan.reject;
        }
        if (!state.known || !state_matches_destination(file->handle)) {
            plan.reject = DStorageWriteReject::MissingFileControl;
            return plan.reject;
        }
        if (!dstorage_file_access_writable(state.access)) {
            plan.reject = DStorageWriteReject::DestinationNotWritable;
            return plan.reject;
        }
        if (file->mode != DStorageWriteCommand::FileWriteMode::Fixed &&
            file->mode != DStorageWriteCommand::FileWriteMode::Grow) {
            plan.reject = DStorageWriteReject::InvalidFileWriteMode;
            return plan.reject;
        }
        if (file->mode == DStorageWriteCommand::FileWriteMode::Grow) {
            if (state.growth_failed) {
                plan.reject = DStorageWriteReject::GrowthFailed;
                return plan.reject;
            }
            if (file->size_bytes != required) {
                plan.reject = DStorageWriteReject::DestinationSizeMismatch;
                return plan.reject;
            }
        }
    } else if (auto append = luisa::get_if<DStorageWriteCommand::AppendFileDestination>(&destination)) {
        if (append->handle == invalid_resource_handle) {
            plan.reject = DStorageWriteReject::InvalidDestinationHandle;
            return plan.reject;
        }
        if (!state.known || !state_matches_destination(append->handle)) {
            plan.reject = DStorageWriteReject::MissingFileControl;
            return plan.reject;
        }
        if (!dstorage_file_access_writable(state.access)) {
            plan.reject = DStorageWriteReject::DestinationNotWritable;
            return plan.reject;
        }
        if (state.growth_failed) {
            plan.reject = DStorageWriteReject::GrowthFailed;
            return plan.reject;
        }
        if (append->receipt == nullptr) {
            plan.reject = DStorageWriteReject::MissingAppendReceipt;
            return plan.reject;
        }
        if (append->size_bytes != required) {
            plan.reject = DStorageWriteReject::DestinationSizeMismatch;
            return plan.reject;
        }
        // The receipt is the *only* place the reservation is published, and it
        // publishes one reservation for one source size; a receipt of another size,
        // or one that is no longer pending, cannot describe this request.
        if (append->receipt->size_bytes() != append->size_bytes) {
            plan.reject = DStorageWriteReject::DestinationSizeMismatch;
            return plan.reject;
        }
        if (!append->receipt->pending()) {
            plan.reject = DStorageWriteReject::AppendReceiptNotPending;
            return plan.reject;
        }
    } else if (auto memory = luisa::get_if<DStorageWriteCommand::MemoryDestination>(&destination)) {
        if (memory->handle == invalid_resource_handle ||
            (state.known && state.handle != memory->handle)) {
            plan.reject = DStorageWriteReject::InvalidDestinationHandle;
            return plan.reject;
        }
        if (state.known && !dstorage_file_access_writable(state.access)) {
            plan.reject = DStorageWriteReject::DestinationNotWritable;
            return plan.reject;
        }
    } else {
        auto raw = luisa::get_if<DStorageWriteCommand::RawMemoryDestination>(&destination);
        if (raw == nullptr || (raw->data == nullptr && required != 0u)) {
            plan.reject = DStorageWriteReject::NullRawDestination;
            return plan.reject;
        }
        // The destination is described by an *address interval*, so a base + size
        // that wraps the address space describes nothing that can be validated.
        uintptr_t address_end = 0u;
        if (!dstorage_checked_address_end(raw->data, required, address_end)) {
            plan.reject = DStorageWriteReject::RawAddressOverflow;
            return plan.reject;
        }
    }

    // ---- 3. a zero-byte buffer request is a no-op --------------------------
    if (required == 0u) {
        plan.no_op = true;
        return plan.reject;
    }
    plan.data_size_bytes = required;

    // ---- 4. resolve the destination range ---------------------------------
    auto resolve = [&](size_t offset_bytes, size_t capacity_bytes,
                       size_t committed_bound_bytes, bool growing) noexcept {
        size_t end = 0u;
        if (!dstorage_checked_add(offset_bytes, required, end)) {
            plan.reject = DStorageWriteReject::DestinationOffsetOverflow;
            return false;
        }
        if (required > capacity_bytes) {
            plan.reject = DStorageWriteReject::DestinationTooSmall;
            return false;
        }
        if (!growing && end > committed_bound_bytes) {
            // Only Grow/Append may extend EOF; a fixed overwrite past the
            // committed bound would expose bytes that were never committed.
            plan.reject = DStorageWriteReject::FixedBeyondCommitted;
            return false;
        }
        plan.data_offset_bytes = offset_bytes;
        if (growing) {
            plan.grows = true;
            auto frontier = state.reserved_size_bytes > end ? state.reserved_size_bytes : end;
            plan.frontier_after_bytes = frontier;
            if (frontier > state.reserved_size_bytes) {
                // `[old_reserved, frontier)` minus the data range.  The data ends
                // at `frontier` whenever the frontier advances, so the gap is the
                // single leading interval `[old_reserved, min(offset, frontier))`
                // and it never includes bytes below the previous frontier.
                auto gap_end = offset_bytes < frontier ? offset_bytes : frontier;
                if (gap_end > state.reserved_size_bytes) {
                    plan.zero_fill_offset_bytes = state.reserved_size_bytes;
                    plan.zero_fill_size_bytes =
                        gap_end - state.reserved_size_bytes;
                }
            }
        }
        return true;
    };
    if (auto file = luisa::get_if<DStorageWriteCommand::FileDestination>(&destination)) {
        auto growing = file->mode == DStorageWriteCommand::FileWriteMode::Grow;
        // A growing destination has no capacity limit of its own (`size_bytes`
        // is the required source size, checked above).
        auto capacity = growing ? std::numeric_limits<size_t>::max() : file->size_bytes;
        if (!resolve(file->offset_bytes, capacity,
                     state.committed_size_bytes, growing)) {
            return plan.reject;
        }
    } else if (luisa::holds_alternative<DStorageWriteCommand::AppendFileDestination>(destination)) {
        // An append writes at the current frontier; the backend's reservation is
        // what actually assigns the offset.
        if (!resolve(state.reserved_size_bytes,
                     std::numeric_limits<size_t>::max(),
                     state.committed_size_bytes, true)) {
            return plan.reject;
        }
    } else if (auto memory = luisa::get_if<DStorageWriteCommand::MemoryDestination>(&destination)) {
        // A host range never grows.  The recorded resource size bounds it when it
        // is known, but never widens the destination record's own capacity.
        auto committed = memory->size_bytes;
        if (state.known && state.committed_size_bytes < committed) {
            committed = state.committed_size_bytes;
        }
        if (!resolve(memory->offset_bytes, memory->size_bytes, committed, false)) {
            return plan.reject;
        }
    } else {
        auto raw = luisa::get_if<DStorageWriteCommand::RawMemoryDestination>(&destination);
        if (!resolve(0u, raw->size_bytes, raw->size_bytes, false)) {
            return plan.reject;
        }
    }
    return plan.reject;
}

// ---------------------------------------------------------------------------
// Destination overlap
// ---------------------------------------------------------------------------
// The checked overlap key of a registered destination is its identity plus one
// resolved byte range, i.e. `(file control-block handle, offset, size)` for every
// zero-fill ranges; wrapper copies of one handle share the key.  A raw
// host destination participates with its absolute address interval
// `[p, p + size)`, so two different pointers that cover the same bytes are compared.
// A registered host destination whose CPU base is known carries both handle and
// address identities, catching raw/registered and differently handled aliases too.
//
// Aliasing between two independently opened handles of one OS file remains an
// explicit caller obligation: validation does not probe OS file identity.  A
// registered host range with an unknown CPU base is checked by handle only.
//
// `UnorderedDestinations` is a promise *within one batch command*, not across the
// commands of a dispatch: an unordered command's own resolved destination ranges
// must be pairwise disjoint, while two separate commands (ordered or not, in either
// order) may write the same bytes and are serialized by stream record order.  The
// range set is therefore command-scoped and its policy is fixed at construction.

/// One resolved destination byte range of a write, data or zero-fill.
struct DStorageWriteRange {
    /// Destination identity for a *registered* destination: the file control-block
    /// handle or the pinned host handle.  A registered host range may additionally
    /// carry its absolute address, in which case both identities participate.
    uint64_t key{0u};
    size_t offset_bytes{0u};
    size_t size_bytes{0u};
    /// True for a newly reserved zero-fill gap rather than actual data.
    bool zero_fill{false};
    /// Absolute address of the first byte of a host destination, i.e. the interval
    /// `[address, address + size_bytes)`.  Raw ranges have only this identity;
    /// registered host ranges may carry both this and `key`.
    uint64_t address{0u};
    bool has_address{false};
};

/// Half-open intersection test of two absolute address intervals.
///
/// A wrapping interval cannot be proven disjoint from anything, so it is reported
/// as colliding (the caller has already rejected it in the plan).
[[nodiscard]] constexpr bool dstorage_write_addresses_collide(
    uint64_t a_address, size_t a_size_bytes,
    uint64_t b_address, size_t b_size_bytes) noexcept {
    if (a_size_bytes == 0u || b_size_bytes == 0u) { return false; }
    constexpr auto max_address = std::numeric_limits<uint64_t>::max();
    if (a_address > max_address - a_size_bytes ||
        b_address > max_address - b_size_bytes) {
        return true;
    }
    return a_address < b_address + b_size_bytes &&
           b_address < a_address + a_size_bytes;
}

/// Half-open intersection test of two destination ranges.
///
/// Both ranges come from a checked plan, so `offset + size` cannot have overflowed;
/// an address interval that wraps is treated as colliding.
[[nodiscard]] constexpr bool dstorage_write_ranges_collide(
    DStorageWriteRange const &a, DStorageWriteRange const &b) noexcept {
    if (a.size_bytes == 0u || b.size_bytes == 0u) { return false; }
    // Registered host memory and a raw pointer may name the same allocation, so
    // compare absolute intervals whenever both are known, even if their handles
    // differ.  A raw range has key 0 and therefore no handle identity.
    if (a.has_address && b.has_address &&
        dstorage_write_addresses_collide(
            a.address, a.size_bytes, b.address, b.size_bytes)) {
        return true;
    }
    auto a_has_handle = a.key != 0u || !a.has_address;
    auto b_has_handle = b.key != 0u || !b.has_address;
    if (!a_has_handle || !b_has_handle || a.key != b.key) { return false; }
    return a.offset_bytes < b.offset_bytes ? (a.offset_bytes + a.size_bytes > b.offset_bytes) : (b.offset_bytes + b.size_bytes > a.offset_bytes);
}

/// Resolved range of a *raw* host destination: no registered handle, an absolute
/// address interval `[data + offset_bytes, + size_bytes)`.
///
/// Returns false when the address arithmetic overflows; such a request is rejected,
/// never truncated to a plausible interval.
[[nodiscard]] inline bool dstorage_write_raw_range(
    void *data, size_t offset_bytes, size_t size_bytes, bool zero_fill,
    DStorageWriteRange &out) noexcept {
    auto base = reinterpret_cast<uintptr_t>(data);
    if (base > std::numeric_limits<uintptr_t>::max() - offset_bytes) {
        return false;
    }
    auto start = base + offset_bytes;
    if (start > std::numeric_limits<uintptr_t>::max() - size_bytes) {
        return false;
    }
    out = DStorageWriteRange{};
    out.offset_bytes = offset_bytes;
    out.size_bytes = size_bytes;
    out.zero_fill = zero_fill;
    out.address = static_cast<uint64_t>(start);
    out.has_address = true;
    return true;
}

/// Destination ranges recorded while validating **one** command.
///
/// The policy is fixed at construction (`unordered`), so a set can never mix an
/// ordered and an unordered record:
/// * unordered: any overlap between the recorded data/zero-fill ranges is an error
///   (the command promised pairwise disjoint destinations);
/// * ordered: an overlap is legal, because later records legitimately rewrite
///   earlier bytes.
///
/// A separate command gets its own set.  The returned pointer stays valid until the
/// next `add()`.
class DStorageWriteRangeSet {

private:
    luisa::vector<DStorageWriteRange> _entries;
    bool _unordered{false};

public:
    explicit DStorageWriteRangeSet(bool unordered = false) noexcept
        : _unordered{unordered} {}

    /// Record `range` and report an illegal collision, or `nullptr` when the
    /// command's policy allows it (always allowed for an ordered set) or there is
    /// none.
    [[nodiscard]] DStorageWriteRange const *add(DStorageWriteRange range) noexcept {
        if (_unordered && range.size_bytes != 0u) {
            for (auto const &entry : _entries) {
                if (dstorage_write_ranges_collide(entry, range)) {
                    return &entry;
                }
            }
        }
        _entries.emplace_back(range);
        return nullptr;
    }
    void clear() noexcept { _entries.clear(); }
    [[nodiscard]] bool empty() const noexcept { return _entries.empty(); }
    [[nodiscard]] size_t size() const noexcept { return _entries.size(); }
    /// Whether this set belongs to an `UnorderedDestinations` command.
    [[nodiscard]] bool unordered() const noexcept { return _unordered; }
    [[nodiscard]] DStorageWriteRange const &operator[](size_t index) const noexcept {
        return _entries[index];
    }
};

// ---------------------------------------------------------------------------
// Reservation frontier simulation
// ---------------------------------------------------------------------------
// An append/grow plan's `data_offset_bytes` is the frontier observed while
// planning, and a *later* growing/append request of the same file must plan from the
// frontier the earlier one would publish.  A real `DStorageFileControl` is not
// mutated by validation (nothing is reserved, zeroed or committed there), so the
// record-order simulation keeps its own tentative frontiers.

/// Handle of a file/append destination (the only destinations with a reservation
/// frontier), or `nullptr` for a host/raw destination.
[[nodiscard]] inline uint64_t const *dstorage_growing_destination_handle(
    DStorageWriteCommand::Destination const &destination) noexcept {
    if (auto file = luisa::get_if<DStorageWriteCommand::FileDestination>(&destination)) {
        return &file->handle;
    }
    if (auto append = luisa::get_if<DStorageWriteCommand::AppendFileDestination>(&destination)) {
        return &append->handle;
    }
    return nullptr;
}

/// Tentative per-file reservation frontiers of one *dispatch*, in stream record
/// order.
///
/// Each file is seeded from the pre-reservation state the caller supplies on first
/// use; after every successful growing/append plan only the cursor itself advances
/// (to `plan.frontier_after_bytes`).  No `DStorageFileControl` is touched, so a
/// validation-only or host-only run can simulate a whole command list - including
/// several appends to one file - and still see disjoint, monotonically advancing
/// ranges.  Same-stream reservation order spans commands, so the caller owns one
/// cursor per dispatch and clears it at the start of each dispatch.
class DStorageWriteReservationCursor {

private:
    struct Frontier {
        uint64_t handle;
        size_t frontier_after_bytes;
    };
    luisa::vector<Frontier> _frontiers;

private:
    [[nodiscard]] Frontier *find(uint64_t handle) noexcept {
        for (auto &f : _frontiers) {
            if (f.handle == handle) { return &f; }
        }
        return nullptr;
    }

public:
    /// Frontier the next plan of `handle` must start from, given the frontier the
    /// caller observed: the tentative frontier this dispatch planned so far when the
    /// handle was already planned (it seeds itself from the observed state on first
    /// use), otherwise `observed_frontier_bytes` unchanged.
    [[nodiscard]] size_t frontier(uint64_t handle,
                                  size_t observed_frontier_bytes) const noexcept {
        for (auto const &f : _frontiers) {
            if (f.handle != handle) { continue; }
            return f.frontier_after_bytes > observed_frontier_bytes ?
                       f.frontier_after_bytes :
                       observed_frontier_bytes;
        }
        return observed_frontier_bytes;
    }

    /// The state a plan of `handle` must be checked against: `state` with its
    /// tentative frontier substituted for a handle this dispatch already planned.
    [[nodiscard]] DStorageWriteDestinationState resolve(
        uint64_t handle, DStorageWriteDestinationState state) const noexcept {
        state.reserved_size_bytes = frontier(handle, state.reserved_size_bytes);
        return state;
    }

    /// Same as above for a destination; a host/raw destination leaves the state
    /// untouched.
    [[nodiscard]] DStorageWriteDestinationState resolve(
        DStorageWriteCommand::Destination const &destination,
        DStorageWriteDestinationState state) const noexcept {
        if (auto handle = dstorage_growing_destination_handle(destination)) {
            return resolve(*handle, state);
        }
        return state;
    }

    /// Record that a growing/append plan of `handle` would publish
    /// `frontier_after_bytes`; the next plan of that handle starts there.
    void advance(uint64_t handle, size_t frontier_after_bytes) noexcept {
        if (auto *f = find(handle)) {
            f->frontier_after_bytes = frontier_after_bytes;
            return;
        }
        _frontiers.emplace_back(Frontier{handle, frontier_after_bytes});
    }

    /// Plan one request against the tentative frontier of its file destination, and
    /// advance the cursor when the plan grows.
    ///
    /// The single-request `dstorage_plan_write()` stays pure; this wrapper only feeds
    /// the tentative frontier back in, so two appends of one file plan at disjoint
    /// offsets and a grow followed by an append starts at the grow's frontier.
    [[nodiscard]] DStorageWriteReject plan_write(
        DStorageWriteCommand::Source const &source,
        DStorageWriteCommand::Destination const &destination,
        DStorageWriteDestinationState const &state,
        DStorageWritePlan &plan) noexcept {
        auto handle = dstorage_growing_destination_handle(destination);
        auto resolved = handle == nullptr ? state : resolve(*handle, state);
        auto reject = dstorage_plan_write(source, destination, resolved, plan);
        if (reject == DStorageWriteReject::None && plan.grows && handle != nullptr) {
            advance(*handle, plan.frontier_after_bytes);
        }
        return reject;
    }

    void clear() noexcept { _frontiers.clear(); }
    [[nodiscard]] bool empty() const noexcept { return _frontiers.empty(); }
    [[nodiscard]] size_t size() const noexcept { return _frontiers.size(); }
};

}// namespace luisa::compute
