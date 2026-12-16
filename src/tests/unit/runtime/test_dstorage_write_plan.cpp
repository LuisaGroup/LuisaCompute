// Test for the DStorage write command contract and its checked planning.
//
// This test covers the phase-02 *frontend* contract that the validation layer and
// the later backend download engines are both written against:
// - the closed command variant `DStorageCommand` (the list container type) holds
//   exactly the four request values, each a movable value; the runtime
//   command-list/stream layer consumes that variant instead of a generic
//   `CommandList`;
// - the checked size/layout planning shared by validation and backend dispatch
//   (buffer, `RowPitchAligned256`/`Tight`/`Custom` texture, mip chain, sparse
//   tiles, offset/pitch/tile overflow);
// - zero-byte buffer no-op versus zero-extent texture/mip/sparse rejection;
// - fixed/grow/append destination semantics (capacity, committed EOF, frontier,
//   zero-fill gap geometry);
// - fail-closed destination state (missing, foreign or unrecorded control block,
//   granted access, poisoned growth, a receipt that is missing, of the wrong size
//   or already reserved, null/overflowing raw destination);
// - the command-scoped ordered/unordered destination overlap policy, including
//   data/fill ranges and raw host address intervals;
// - the record-order reservation frontier simulation
//   (`DStorageWriteReservationCursor`): appends of one file plan at disjoint
//   offsets, grow-then-append starts at the grow's frontier, and no real
//   `DStorageFileControl` is mutated;
// - the batch builder's flags/cancellation tag and the per-entry plan of a batch.
//
// Nothing here needs a GPU, a driver, a backend or an OS file.

#include "ut/ut.hpp"
#include <cstddef>
#include <cstdint>
#include <limits>

#include <luisa/runtime/dstorage.h>
#include <luisa/runtime/dstorage_command_list.h>
#include <luisa/runtime/rhi/dstorage_command.h>
#include <luisa/runtime/rhi/dstorage_write_plan.h>

using namespace boost::ut;
using namespace boost::ut::literals;
using namespace luisa;
using namespace luisa::compute;

namespace {

// --- the closed command variant -------------------------------------------
// The four request values are the only members of the list variant, they are
// plain movable values, and they carry no stream tag and no UUID.
static_assert(std::is_same_v<DStorageCommand,
                             luisa::variant<DStorageReadCommand,
                                            DStorageReadBatchCommand,
                                            DStorageWriteCommand,
                                            DStorageWriteBatchCommand>>);
static_assert(std::is_move_constructible_v<DStorageReadCommand>);
static_assert(std::is_move_constructible_v<DStorageReadBatchCommand>);
static_assert(std::is_move_constructible_v<DStorageWriteCommand>);
static_assert(std::is_move_constructible_v<DStorageWriteBatchCommand>);
// They are plain values: no `Command`, no `CustomCommand`, no stream tag and no
// UUID.
static_assert(!std::is_base_of_v<Command, DStorageReadCommand>);
static_assert(!std::is_base_of_v<Command, DStorageWriteBatchCommand>);

// --- helpers -------------------------------------------------------------

[[nodiscard]] DStorageWriteCommand::Source buffer_source(
    uint64_t handle, size_t offset_bytes, size_t size_bytes) noexcept {
    return DStorageWriteCommand::Source{
        DStorageWriteCommand::BufferSource{
            .handle = handle,
            .offset_bytes = offset_bytes,
            .size_bytes = size_bytes}};
}

[[nodiscard]] DStorageWriteCommand::Destination fixed_file_destination(
    uint64_t handle, size_t offset_bytes, size_t size_bytes,
    luisa::shared_ptr<DStorageFileControl> control = nullptr) noexcept {
    return DStorageWriteCommand::Destination{
        DStorageWriteCommand::FileDestination{
            .handle = handle,
            .offset_bytes = offset_bytes,
            .size_bytes = size_bytes,
            .mode = DStorageWriteCommand::FileWriteMode::Fixed,
            .control = std::move(control)}};
}

[[nodiscard]] DStorageWriteCommand::Destination grow_file_destination(
    uint64_t handle, size_t offset_bytes, size_t size_bytes,
    luisa::shared_ptr<DStorageFileControl> control = nullptr) noexcept {
    return DStorageWriteCommand::Destination{
        DStorageWriteCommand::FileDestination{
            .handle = handle,
            .offset_bytes = offset_bytes,
            .size_bytes = size_bytes,
            .mode = DStorageWriteCommand::FileWriteMode::Grow,
            .control = std::move(control)}};
}

[[nodiscard]] DStorageWriteCommand::Destination append_file_destination(
    uint64_t handle, size_t size_bytes,
    luisa::shared_ptr<DStorageAppendReceipt> receipt,
    luisa::shared_ptr<DStorageFileControl> control = nullptr) noexcept {
    return DStorageWriteCommand::Destination{
        DStorageWriteCommand::AppendFileDestination{
            .handle = handle,
            .size_bytes = size_bytes,
            .receipt = std::move(receipt),
            .control = std::move(control)}};
}

// The recorded handle is not a wildcard: it must be the destination's own handle,
// so the helper records the handle the file destinations below use.
[[nodiscard]] DStorageWriteDestinationState writable_state(
    size_t committed_size_bytes, size_t reserved_size_bytes,
    bool growth_failed = false, uint64_t handle = 7u) noexcept {
    return DStorageWriteDestinationState{
        .known = true,
        .access = DStorageFileAccess::WriteOnly,
        .committed_size_bytes = committed_size_bytes,
        .reserved_size_bytes = reserved_size_bytes,
        .growth_failed = growth_failed,
        .handle = handle};
}

[[nodiscard]] DStorageWritePlan plan_of(
    DStorageWriteCommand::Source const &source,
    DStorageWriteCommand::Destination const &destination,
    DStorageWriteDestinationState const &state = {}) noexcept {
    DStorageWritePlan plan{};
    dstorage_plan_write(source, destination, state, plan);
    return plan;
}

[[nodiscard]] DStorageWriteCommand::Source texture_source(
    PixelStorage storage, uint32_t width, uint32_t height, uint32_t depth,
    DStorageTextureLayout layout = DStorageTextureLayout::RowPitchAligned256,
    uint32_t row_pitch_bytes = 0u, uint32_t slice_pitch_bytes = 0u) noexcept {
    return DStorageWriteCommand::Source{
        DStorageWriteCommand::TextureSource{
            .handle = 3u,
            .level = 0u,
            .storage = storage,
            .offset = {0u, 0u, 0u},
            .size = {width, height, depth},
            .layout = layout,
            .row_pitch_bytes = row_pitch_bytes,
            .slice_pitch_bytes = slice_pitch_bytes}};
}

[[nodiscard]] DStorageWriteCommand::Source mip_source(
    PixelStorage storage, uint32_t width, uint32_t height, uint32_t depth,
    uint32_t first_level, uint32_t level_count,
    DStorageTextureLayout layout = DStorageTextureLayout::RowPitchAligned256) noexcept {
    return DStorageWriteCommand::Source{
        DStorageWriteCommand::MultiSubresourceTextureSource{
            .handle = 4u,
            .storage = storage,
            .first_level = first_level,
            .level_count = level_count,
            .base_size = {width, height, depth},
            .layout = layout}};
}

[[nodiscard]] DStorageWriteCommand::Source sparse_source(
    PixelStorage storage, uint32_t tile_x, uint32_t tile_y, uint32_t tile_z,
    uint32_t count_x, uint32_t count_y, uint32_t count_z,
    size_t tile_size_bytes = dstorage_sparse_tile_size) noexcept {
    return DStorageWriteCommand::Source{
        DStorageWriteCommand::SparseTileSource{
            .request = DStorageReadCommand::SparseTileRequest{
                .handle = 5u,
                .level = 0u,
                .storage = storage,
                .tile_offset = {0u, 0u, 0u},
                .tile_count = {count_x, count_y, count_z}},
            .tile_shape = {tile_x, tile_y, tile_z},
            .tile_size_bytes = tile_size_bytes}};
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
}

// ---------------------------------------------------------------------------
// A command value carries a type, not a UUID
// ---------------------------------------------------------------------------
static auto test_dstorage_write_command_type = [] {
    "dstorage_write_command_is_variant_member"_test = [] {
        DStorageWriteCommand::Source source =
            DStorageWriteCommand::BufferSource{1u, 0u, 16u};
        DStorageWriteCommand::Destination destination =
            DStorageWriteCommand::RawMemoryDestination{nullptr, 0u};
        auto command = luisa::make_unique<DStorageWriteCommand>(
            std::move(source), std::move(destination),
            DStorageWriteCommand::TextureDownloadMode::Auto,
            DStorageWriteFlags::None);
        expect(command != nullptr);
        DStorageCommand as_variant = std::move(*command);
        expect(luisa::holds_alternative<DStorageWriteCommand>(as_variant));
        expect(!luisa::holds_alternative<DStorageReadCommand>(as_variant));
    };
    return 0;
}();

// ---------------------------------------------------------------------------
// Checked sizes and layouts
// ---------------------------------------------------------------------------

static auto test_dstorage_write_checked_sizes = [] {
    "dstorage_write_checked_texture_sizes"_test = [] {
        // The checked helpers must agree with the read-path helpers whenever the
        // latter do not overflow.
        auto const size = uint3{37u, 19u, 3u};
        for (auto storage : {PixelStorage::BYTE1, PixelStorage::BYTE4,
                             PixelStorage::FLOAT4, PixelStorage::BC1,
                             PixelStorage::BC7, PixelStorage::ASTC_4x4,
                             PixelStorage::ASTC_12x12}) {
            for (auto layout : {DStorageTextureLayout::RowPitchAligned256,
                                DStorageTextureLayout::Tight}) {
                size_t checked = 0u;
                expect(dstorage_checked_texture_source_size(
                    storage, size, layout, 0u, 0u, checked));
                expect(eq(checked, dstorage_texture_source_size(storage, size, layout)))
                    << "checked and unchecked texture sizes must agree";
            }
        }
        // Custom pitches: the checked helper uses exactly the documented fallback
        // (0 => tight) and never mixes a custom row pitch with a tight slice.
        size_t custom = 0u;
        expect(dstorage_checked_texture_source_size(
            PixelStorage::BYTE4, uint3{16u, 8u, 2u},
            DStorageTextureLayout::Custom, 128u, 0u, custom));
        expect(eq(custom, 128u * 8u * 2u));
        expect(eq(custom, dstorage_texture_source_size(
                              PixelStorage::BYTE4, uint3{16u, 8u, 2u},
                              DStorageTextureLayout::Custom, 128u, 0u)));
        expect(dstorage_checked_texture_source_size(
            PixelStorage::BYTE4, uint3{16u, 8u, 2u},
            DStorageTextureLayout::Custom, 128u, 2048u, custom));
        expect(eq(custom, 2048u * 2u));
        // Pitches that are legal for the plan but not integral in blocks/rows still
        // produce a plain, checked byte count.
        expect(dstorage_checked_texture_source_size(
            PixelStorage::BC1, uint3{16u, 8u, 1u},
            DStorageTextureLayout::Custom, 34u, 0u, custom));
        expect(eq(custom, 34u * 2u));
        expect(dstorage_checked_texture_source_size(
            PixelStorage::BYTE4, uint3{16u, 8u, 2u},
            DStorageTextureLayout::Custom, 64u, 600u, custom));
        expect(eq(custom, 600u * 2u));
        // A zero extent contributes no bytes (it is a layout question, not an
        // arithmetic one).
        expect(dstorage_checked_texture_source_size(
            PixelStorage::BYTE4, uint3{16u, 0u, 1u},
            DStorageTextureLayout::Tight, 0u, 0u, custom));
        expect(eq(custom, 0u));
        // Overflow is reported, never wrapped.
        expect(!dstorage_checked_texture_source_size(
            PixelStorage::BYTE4,
            uint3{std::numeric_limits<uint32_t>::max(),
                  std::numeric_limits<uint32_t>::max(),
                  std::numeric_limits<uint32_t>::max()},
            DStorageTextureLayout::RowPitchAligned256, 0u, 0u, custom));
    };
    "dstorage_write_checked_size_arithmetic"_test = [] {
        size_t out = 0u;
        expect(dstorage_checked_add(1u, 2u, out));
        expect(eq(out, 3u));
        expect(!dstorage_checked_add(std::numeric_limits<size_t>::max(), 1u, out));
        expect(dstorage_checked_mul(3u, 4u, out));
        expect(eq(out, 12u));
        expect(!dstorage_checked_mul(std::numeric_limits<size_t>::max(), 2u, out));
    };
    "dstorage_write_checked_mip_sizes"_test = [] {
        size_t checked = 0u;
        expect(dstorage_checked_multi_subresource_source_size(
            PixelStorage::BYTE4, uint3{64u, 64u, 1u}, 0u, 4u,
            DStorageTextureLayout::RowPitchAligned256, checked));
        expect(eq(checked, dstorage_multi_subresource_source_size(
                               PixelStorage::BYTE4, uint3{64u, 64u, 1u}, 0u, 4u)));
        // A mip chain cannot describe custom pitches, so the checked helper
        // refuses instead of guessing.
        expect(!dstorage_checked_multi_subresource_source_size(
            PixelStorage::BYTE4, uint3{64u, 64u, 1u}, 0u, 4u,
            DStorageTextureLayout::Custom, checked));
        // The checked helper itself bounds the caller-controlled level range;
        // unlike the legacy read helper it never iterates/wraps past 32 levels.
        expect(!dstorage_checked_multi_subresource_source_size(
            PixelStorage::BYTE4, uint3{4u, 4u, 1u}, 30u, 3u,
            DStorageTextureLayout::Tight, checked));
        expect(!dstorage_checked_multi_subresource_source_size(
            PixelStorage::BYTE4, uint3{4u, 4u, 1u}, 0u,
            std::numeric_limits<uint32_t>::max(),
            DStorageTextureLayout::Tight, checked));
        expect(dstorage_checked_multi_subresource_source_size(
            PixelStorage::BYTE4, uint3{4u, 4u, 1u}, 1u, 0u,
            DStorageTextureLayout::Tight, checked));
        expect(eq(checked, 0u));
    };
    return 0;
}();

static auto test_dstorage_write_layout_rejects = [] {
    "dstorage_write_texture_layout_rejects"_test = [] {
        auto check = [](DStorageReadCommand::TextureRequest request) {
            return dstorage_check_texture_write_layout(request);
        };
        auto request = [](PixelStorage storage, uint32_t w, uint32_t h, uint32_t d,
                          DStorageTextureLayout layout, uint32_t row_pitch,
                          uint32_t slice_pitch) {
            return DStorageReadCommand::TextureRequest{
                .handle = 9u,
                .level = 0u,
                .storage = storage,
                .offset = {0u, 0u, 0u},
                .size = {w, h, d},
                .layout = layout,
                .row_pitch_bytes = row_pitch,
                .slice_pitch_bytes = slice_pitch};
        };
        // Zero-extent device requests are rejected, never silently dropped.
        expect(check(request(PixelStorage::BYTE4, 0u, 8u, 1u,
                             DStorageTextureLayout::Tight, 0u, 0u)) ==
               DStorageWriteReject::ZeroExtentSource);
        expect(check(request(PixelStorage::BYTE4, 16u, 8u, 0u,
                             DStorageTextureLayout::Tight, 0u, 0u)) ==
               DStorageWriteReject::ZeroExtentSource);
        // The tight/aligned layouts carry no explicit pitch.
        expect(check(request(PixelStorage::BYTE4, 16u, 8u, 1u,
                             DStorageTextureLayout::Tight, 0u, 0u)) ==
               DStorageWriteReject::None);
        expect(check(request(PixelStorage::BYTE4, 16u, 8u, 1u,
                             DStorageTextureLayout::RowPitchAligned256, 0u, 0u)) ==
               DStorageWriteReject::None);
        expect(check(request(PixelStorage::BYTE4, 16u, 8u, 1u,
                             DStorageTextureLayout::Tight, 256u, 0u)) ==
               DStorageWriteReject::InvalidTextureLayout);
        // The plan contract of a custom layout is: a row pitch of at least the
        // tight row, and a slice pitch of at least `row_pitch * block_rows`.  Being
        // *integral* in block bytes / rows is a native Vulkan copy constraint, not a
        // property of the external bytes, so it is not required here.
        //
        // Custom: a row pitch below the tight row cannot hold the row.
        expect(check(request(PixelStorage::BYTE4, 16u, 8u, 1u,
                             DStorageTextureLayout::Custom, 32u, 0u)) ==
               DStorageWriteReject::InvalidTextureLayout);
        // BC1 16 texels = 4 blocks = 32 tight bytes, so 10 bytes cannot hold a row.
        expect(check(request(PixelStorage::BC1, 16u, 8u, 1u,
                             DStorageTextureLayout::Custom, 10u, 0u)) ==
               DStorageWriteReject::InvalidTextureLayout);
        // A valid compressed custom pitch: BC1 blocks are 8 bytes wide, so 32 is the
        // tight block-row pitch of a 16-texel (4 block) row.
        expect(check(request(PixelStorage::BC1, 16u, 8u, 1u,
                             DStorageTextureLayout::Custom, 32u, 0u)) ==
               DStorageWriteReject::None);
        // ... and a pitch that is *not* a whole number of blocks is legal too: the
        // backend re-pitches on the host when Vulkan cannot express it.
        expect(check(request(PixelStorage::BC1, 16u, 8u, 1u,
                             DStorageTextureLayout::Custom, 34u, 0u)) ==
               DStorageWriteReject::None);
        // BYTE4 16x8x2: tight row 64, packed slice 64 * 8 = 512, so a 100-byte slice
        // pitch is below the packed slice (and a 600-byte one is not a multiple of
        // the row pitch, yet still legal).
        expect(check(request(PixelStorage::BYTE4, 16u, 8u, 2u,
                             DStorageTextureLayout::Custom, 64u, 100u)) ==
               DStorageWriteReject::InvalidTextureLayout);
        expect(check(request(PixelStorage::BYTE4, 16u, 8u, 2u,
                             DStorageTextureLayout::Custom, 64u, 600u)) ==
               DStorageWriteReject::None);
        expect(check(request(PixelStorage::BYTE4, 16u, 8u, 2u,
                             DStorageTextureLayout::Custom, 64u, 1024u)) ==
               DStorageWriteReject::None);
        // A slice pitch below the packed slice is rejected.
        expect(check(request(PixelStorage::BYTE4, 16u, 8u, 2u,
                             DStorageTextureLayout::Custom, 64u, 256u)) ==
               DStorageWriteReject::InvalidTextureLayout);
        // An unknown layout value is fail-closed, never treated as the default.
        expect(check(request(PixelStorage::BYTE4, 16u, 8u, 1u,
                             static_cast<DStorageTextureLayout>(0x7fu), 0u, 0u)) ==
               DStorageWriteReject::InvalidTextureLayout);
    };
    "dstorage_write_mip_layout_rejects"_test = [] {
        auto request = [](uint32_t w, uint32_t h, uint32_t d,
                          uint32_t first_level, uint32_t level_count,
                          DStorageTextureLayout layout) {
            return DStorageReadCommand::MultiSubresourceTextureRequest{
                .handle = 9u,
                .storage = PixelStorage::BYTE4,
                .first_level = first_level,
                .level_count = level_count,
                .base_size = {w, h, d},
                .layout = layout};
        };
        expect(dstorage_check_multi_subresource_write_layout(
                   request(64u, 64u, 1u, 0u, 4u,
                           DStorageTextureLayout::Tight)) ==
               DStorageWriteReject::None);
        // A custom pitch cannot describe a whole mip chain.
        expect(dstorage_check_multi_subresource_write_layout(
                   request(64u, 64u, 1u, 0u, 4u,
                           DStorageTextureLayout::Custom)) ==
               DStorageWriteReject::CustomLayoutMipChain);
        expect(dstorage_check_multi_subresource_write_layout(
                   request(64u, 64u, 1u, 0u, 0u,
                           DStorageTextureLayout::Tight)) ==
               DStorageWriteReject::ZeroExtentSource);
        expect(dstorage_check_multi_subresource_write_layout(
                   request(0u, 64u, 1u, 0u, 4u,
                           DStorageTextureLayout::Tight)) ==
               DStorageWriteReject::ZeroExtentSource);
        expect(dstorage_check_multi_subresource_write_layout(
                   request(64u, 64u, 1u, 32u, 1u,
                           DStorageTextureLayout::Tight)) ==
               DStorageWriteReject::InvalidTextureLayout);
        expect(dstorage_check_multi_subresource_write_layout(
                   request(64u, 64u, 1u, 30u, 3u,
                           DStorageTextureLayout::Tight)) ==
               DStorageWriteReject::InvalidTextureLayout);
        expect(dstorage_check_multi_subresource_write_layout(
                   request(64u, 64u, 1u, 28u, 4u,
                           DStorageTextureLayout::Tight)) ==
               DStorageWriteReject::None);
        expect(dstorage_check_multi_subresource_write_layout(
                   request(64u, 64u, 1u, 0u, 4u,
                           static_cast<DStorageTextureLayout>(0x7fu))) ==
               DStorageWriteReject::InvalidTextureLayout);
    };
    "dstorage_write_sparse_layout_rejects"_test = [] {
        auto sparse = [](PixelStorage storage, uint32_t shape_x, uint32_t shape_y,
                         uint32_t shape_z, uint32_t count_x, uint32_t count_y,
                         uint32_t count_z, size_t stride) {
            return DStorageWriteCommand::SparseTileSource{
                .request = DStorageReadCommand::SparseTileRequest{
                    .handle = 9u,
                    .level = 0u,
                    .storage = storage,
                    .tile_offset = {0u, 0u, 0u},
                    .tile_count = {count_x, count_y, count_z}},
                .tile_shape = {shape_x, shape_y, shape_z},
                .tile_size_bytes = stride};
        };
        // 64x64 BYTE1 rows are 4 KiB, so one tile fits the 64 KiB sparse stride.
        expect(dstorage_check_sparse_tile_write_layout(
                   sparse(PixelStorage::BYTE1, 64u, 64u, 1u, 1u, 1u, 1u,
                          dstorage_sparse_tile_size)) ==
               DStorageWriteReject::None);
        // A zero tile stride selects the documented 64 KiB contract.
        expect(dstorage_check_sparse_tile_write_layout(
                   sparse(PixelStorage::BYTE1, 64u, 64u, 1u, 1u, 1u, 1u, 0u)) ==
               DStorageWriteReject::None);
        // Zero tile counts are zero-extent requests.
        expect(dstorage_check_sparse_tile_write_layout(
                   sparse(PixelStorage::BYTE1, 64u, 64u, 1u, 0u, 1u, 1u,
                          dstorage_sparse_tile_size)) ==
               DStorageWriteReject::ZeroExtentSource);
        // A zero tile shape cannot describe a tile.
        expect(dstorage_check_sparse_tile_write_layout(
                   sparse(PixelStorage::BYTE1, 0u, 64u, 1u, 1u, 1u, 1u,
                          dstorage_sparse_tile_size)) ==
               DStorageWriteReject::InvalidSparseLayout);
        // A tight full tile above the advertised stride means the tile shape and
        // the tile grid have been confused.
        expect(dstorage_check_sparse_tile_write_layout(
                   sparse(PixelStorage::BYTE1, 512u, 512u, 1u, 1u, 1u, 1u,
                          dstorage_sparse_tile_size)) ==
               DStorageWriteReject::InvalidSparseLayout);
        // The adapter-reported stride (e.g. Vulkan) is honoured as given.
        expect(dstorage_check_sparse_tile_write_layout(
                   sparse(PixelStorage::BYTE1, 512u, 512u, 1u, 1u, 1u, 1u,
                          512u * 512u)) ==
               DStorageWriteReject::None);
    };
    "dstorage_write_sparse_tile_grid"_test = [] {
        auto const base = uint3{1024u, 512u, 1u};
        auto const shape = uint3{64u, 64u, 1u};
        expect(dstorage_check_sparse_tile_grid(
                   base, shape, 1u, 0u, uint3{0u, 0u, 0u}, uint3{16u, 8u, 1u}) ==
               DStorageWriteReject::None);
        expect(dstorage_check_sparse_tile_grid(
                   base, shape, 1u, 0u, uint3{15u, 7u, 0u}, uint3{1u, 1u, 1u}) ==
               DStorageWriteReject::None);
        expect(dstorage_check_sparse_tile_grid(
                   base, shape, 1u, 0u, uint3{16u, 0u, 0u}, uint3{1u, 1u, 1u}) ==
               DStorageWriteReject::SparseTileOutOfRange);
        expect(dstorage_check_sparse_tile_grid(
                   base, shape, 1u, 0u, uint3{0u, 0u, 0u}, uint3{17u, 1u, 1u}) ==
               DStorageWriteReject::SparseTileOutOfRange);
        // Beyond the mip count is rejected, not clamped.
        expect(dstorage_check_sparse_tile_grid(
                   base, shape, 1u, 1u, uint3{0u, 0u, 0u}, uint3{1u, 1u, 1u}) ==
               DStorageWriteReject::SparseTileOutOfRange);
        // Zero tile count / shape are reported, not treated as an empty box.
        expect(dstorage_check_sparse_tile_grid(
                   base, shape, 1u, 0u, uint3{0u, 0u, 0u}, uint3{0u, 1u, 1u}) ==
               DStorageWriteReject::ZeroExtentSource);
        expect(dstorage_check_sparse_tile_grid(
                   base, uint3{64u, 0u, 1u}, 1u, 0u, uint3{0u, 0u, 0u},
                   uint3{1u, 1u, 1u}) ==
               DStorageWriteReject::InvalidSparseLayout);
    };
    return 0;
}();

// ---------------------------------------------------------------------------
// Destination planning
// ---------------------------------------------------------------------------

static auto test_dstorage_write_plan_destinations = [] {
    "dstorage_write_plan_fixed_file"_test = [] {
        auto plan = plan_of(buffer_source(1u, 0u, 512u),
                            fixed_file_destination(7u, 1024u, 4096u),
                            writable_state(4096u, 4096u));
        expect(plan.ok());
        expect(!plan.no_op);
        expect(!plan.grows);
        expect(eq(plan.data_offset_bytes, 1024u));
        expect(eq(plan.data_size_bytes, 512u));
        expect(eq(plan.data_end_bytes(), 1536u));
        expect(eq(plan.frontier_after_bytes, 0u));
        expect(!plan.zero_fills());
        // A larger fixed destination leaves its tail alone: the plan covers the
        // source bytes only.
        expect(eq(plan.data_size_bytes, 512u));
    };
    "dstorage_write_plan_fixed_file_rejects"_test = [] {
        // Short fixed destination: an error, never a truncated transfer.
        auto short_plan = plan_of(buffer_source(1u, 0u, 512u),
                                  fixed_file_destination(7u, 0u, 256u),
                                  writable_state(4096u, 4096u));
        expect(short_plan.reject == DStorageWriteReject::DestinationTooSmall);
        // A fixed write may not extend EOF; only Grow/Append may.
        auto beyond = plan_of(buffer_source(1u, 0u, 512u),
                              fixed_file_destination(7u, 4000u, 512u),
                              writable_state(4096u, 4096u));
        expect(beyond.reject == DStorageWriteReject::FixedBeyondCommitted);
        // A manually built destination without the handle's control block cannot
        // be verified, so it is fail-closed.
        auto missing = plan_of(buffer_source(1u, 0u, 512u),
                               fixed_file_destination(7u, 0u, 512u));
        expect(missing.reject == DStorageWriteReject::MissingFileControl);
        // Read-only destinations reject every write.
        auto read_only = plan_of(buffer_source(1u, 0u, 512u),
                                 fixed_file_destination(7u, 0u, 512u),
                                 DStorageWriteDestinationState{
                                     .known = true,
                                     .access = DStorageFileAccess::ReadOnly,
                                     .committed_size_bytes = 4096u,
                                     .reserved_size_bytes = 4096u,
                                     .handle = 7u});
        expect(read_only.reject == DStorageWriteReject::DestinationNotWritable);
        auto invalid_mode_destination = fixed_file_destination(7u, 0u, 512u);
        luisa::get<DStorageWriteCommand::FileDestination>(invalid_mode_destination).mode =
            static_cast<DStorageWriteCommand::FileWriteMode>(0xffu);
        expect(plan_of(buffer_source(1u, 0u, 512u), invalid_mode_destination,
                       writable_state(4096u, 4096u))
                   .reject == DStorageWriteReject::InvalidFileWriteMode);
        // offset + size overflow is reported, not wrapped.
        auto overflow = plan_of(
            buffer_source(1u, 0u, 512u),
            fixed_file_destination(7u, std::numeric_limits<size_t>::max() - 16u,
                                   512u),
            writable_state(std::numeric_limits<size_t>::max(),
                           std::numeric_limits<size_t>::max()));
        expect(overflow.reject == DStorageWriteReject::DestinationOffsetOverflow);
    };
    "dstorage_write_plan_grow_file"_test = [] {
        // A grow beyond the reserved frontier reserves the gap and zero-fills it.
        auto gap = plan_of(buffer_source(1u, 0u, 100u),
                           grow_file_destination(7u, 100u, 100u),
                           writable_state(64u, 64u));
        expect(gap.ok());
        expect(gap.grows);
        expect(eq(gap.data_offset_bytes, 100u));
        expect(eq(gap.data_end_bytes(), 200u));
        expect(eq(gap.frontier_after_bytes, 200u));
        expect(gap.zero_fills());
        expect(eq(gap.zero_fill_offset_bytes, 64u));
        expect(eq(gap.zero_fill_size_bytes, 36u));
        // A grow that stays inside the existing frontier has no gap to fill and
        // still publishes the unchanged frontier.
        auto inside = plan_of(buffer_source(1u, 0u, 100u),
                              grow_file_destination(7u, 0u, 100u),
                              writable_state(4096u, 4096u));
        expect(inside.ok());
        expect(inside.grows);
        expect(eq(inside.frontier_after_bytes, 4096u));
        expect(!inside.zero_fills());
        // A grow that starts at the frontier has a zero-length gap (the data
        // begins exactly at the frontier).
        auto at_frontier = plan_of(buffer_source(1u, 0u, 100u),
                                   grow_file_destination(7u, 4096u, 100u),
                                   writable_state(4096u, 4096u));
        expect(at_frontier.ok());
        expect(eq(at_frontier.frontier_after_bytes, 4196u));
        expect(!at_frontier.zero_fills());
        // A positioned gap *below* the data start is committed: the frontier is
        // `offset + size`, not just the first data byte.
        auto positioned_gap = plan_of(buffer_source(1u, 0u, 16u),
                                      grow_file_destination(7u, 1024u, 16u),
                                      writable_state(0u, 0u));
        expect(positioned_gap.ok());
        expect(eq(positioned_gap.frontier_after_bytes, 1040u));
        expect(eq(positioned_gap.zero_fill_offset_bytes, 0u));
        expect(eq(positioned_gap.zero_fill_size_bytes, 1024u));
        // Grow rejects a poisoned handle, a read-only handle and a mismatched
        // recorded size.
        expect(plan_of(buffer_source(1u, 0u, 16u),
                       grow_file_destination(7u, 0u, 16u),
                       writable_state(0u, 0u, true))
                   .reject == DStorageWriteReject::GrowthFailed);
        expect(plan_of(buffer_source(1u, 0u, 16u),
                       grow_file_destination(7u, 0u, 16u),
                       DStorageWriteDestinationState{
                           .known = true,
                           .access = DStorageFileAccess::ReadOnly,
                           .handle = 7u})
                   .reject == DStorageWriteReject::DestinationNotWritable);
        expect(plan_of(buffer_source(1u, 0u, 16u),
                       grow_file_destination(7u, 0u, 32u),
                       writable_state(0u, 0u))
                   .reject == DStorageWriteReject::DestinationSizeMismatch);
    };
    "dstorage_write_plan_append_file"_test = [] {
        auto receipt = luisa::make_shared<DStorageAppendReceipt>(256u);
        auto plan = plan_of(buffer_source(1u, 0u, 256u),
                            append_file_destination(7u, 256u, receipt),
                            writable_state(1024u, 1024u));
        expect(plan.ok());
        expect(plan.grows);
        // The append offset is the frontier the plan observed; the backend's
        // reservation is what finally assigns it.
        expect(eq(plan.data_offset_bytes, 1024u));
        expect(eq(plan.frontier_after_bytes, 1280u));
        // Append entries have empty fill ranges by construction.
        expect(!plan.zero_fills());
        // A receipt-less append has nowhere to publish its reservation.
        expect(plan_of(buffer_source(1u, 0u, 256u),
                       append_file_destination(7u, 256u, nullptr),
                       writable_state(1024u, 1024u))
                   .reject == DStorageWriteReject::MissingAppendReceipt);
        // A receipt of the wrong size cannot describe this request.
        auto small_receipt = luisa::make_shared<DStorageAppendReceipt>(16u);
        expect(plan_of(buffer_source(1u, 0u, 256u),
                       append_file_destination(7u, 16u, small_receipt),
                       writable_state(1024u, 1024u))
                   .reject == DStorageWriteReject::DestinationSizeMismatch);
        // Append growth is poisoned after a failure.
        expect(plan_of(buffer_source(1u, 0u, 256u),
                       append_file_destination(7u, 256u, receipt),
                       writable_state(1024u, 1024u, true))
                   .reject == DStorageWriteReject::GrowthFailed);
    };
    "dstorage_write_plan_append_receipts"_test = [] {
        // A receipt records exactly one reservation of exactly one size, so it must
        // be pending and agree with the append size - and the destination record
        // must agree with the source size.
        auto pending = luisa::make_shared<DStorageAppendReceipt>(256u);
        expect(pending->pending());
        expect(plan_of(buffer_source(1u, 0u, 256u),
                       append_file_destination(7u, 256u, pending),
                       writable_state(1024u, 1024u))
                   .ok());
        // The destination and the source disagree (this case is reported even
        // though the receipt matches the destination).
        expect(plan_of(buffer_source(1u, 0u, 256u),
                       append_file_destination(7u, 128u,
                                               luisa::make_shared<DStorageAppendReceipt>(128u)),
                       writable_state(1024u, 1024u))
                   .reject == DStorageWriteReject::DestinationSizeMismatch);
        // Destination and source agree, but the receipt describes another size.
        expect(plan_of(buffer_source(1u, 0u, 256u),
                       append_file_destination(7u, 256u,
                                               luisa::make_shared<DStorageAppendReceipt>(128u)),
                       writable_state(1024u, 1024u))
                   .reject == DStorageWriteReject::DestinationSizeMismatch);
        // An already reserved receipt cannot publish a second reservation.
        auto reserved = luisa::make_shared<DStorageAppendReceipt>(256u);
        expect(reserved->set_reserved(1024u));
        expect(!reserved->pending());
        expect(plan_of(buffer_source(1u, 0u, 256u),
                       append_file_destination(7u, 256u, reserved),
                       writable_state(1024u, 1024u))
                   .reject == DStorageWriteReject::AppendReceiptNotPending);
        // ... and neither can one that already completed or failed.
        auto completed = luisa::make_shared<DStorageAppendReceipt>(256u);
        expect(completed->set_reserved(1024u));
        expect(completed->set_completed(1280u));
        expect(plan_of(buffer_source(1u, 0u, 256u),
                       append_file_destination(7u, 256u, completed),
                       writable_state(1024u, 1024u))
                   .reject == DStorageWriteReject::AppendReceiptNotPending);
        auto failed = luisa::make_shared<DStorageAppendReceipt>(256u);
        expect(failed->set_failed());
        expect(plan_of(buffer_source(1u, 0u, 256u),
                       append_file_destination(7u, 256u, failed),
                       writable_state(1024u, 1024u))
                   .reject == DStorageWriteReject::AppendReceiptNotPending);
        // The names are stable diagnostics.
        expect(dstorage_write_reject_name(
                   DStorageWriteReject::AppendReceiptNotPending) ==
               "AppendReceiptNotPending");
        expect(dstorage_write_reject_name(
                   DStorageWriteReject::InvalidDestinationHandle) ==
               "InvalidDestinationHandle");
        expect(dstorage_write_reject_name(
                   DStorageWriteReject::RawAddressOverflow) ==
               "RawAddressOverflow");
    };
    "dstorage_write_plan_fail_closed_handles"_test = [] {
        // A state that does not record a handle is *not* a wildcard: the
        // destination cannot be verified, so it is rejected.
        auto unrecorded = DStorageWriteDestinationState{
            .known = true,
            .access = DStorageFileAccess::WriteOnly,
            .committed_size_bytes = 4096u,
            .reserved_size_bytes = 4096u};
        expect(unrecorded.handle == invalid_resource_handle);
        expect(plan_of(buffer_source(1u, 0u, 512u),
                       fixed_file_destination(7u, 0u, 512u), unrecorded)
                   .reject == DStorageWriteReject::MissingFileControl);
        expect(plan_of(buffer_source(1u, 0u, 512u),
                       grow_file_destination(7u, 0u, 512u), unrecorded)
                   .reject == DStorageWriteReject::MissingFileControl);
        expect(plan_of(buffer_source(1u, 0u, 512u),
                       append_file_destination(
                           7u, 512u, luisa::make_shared<DStorageAppendReceipt>(512u)),
                       unrecorded)
                   .reject == DStorageWriteReject::MissingFileControl);
        // A state that belongs to another handle is just as unusable.
        expect(plan_of(buffer_source(1u, 0u, 512u),
                       fixed_file_destination(7u, 0u, 512u),
                       writable_state(4096u, 4096u, false, 8u))
                   .reject == DStorageWriteReject::MissingFileControl);
        // A destination that names the invalid handle fails on its own.
        expect(plan_of(buffer_source(1u, 0u, 512u),
                       fixed_file_destination(invalid_resource_handle, 0u, 512u),
                       writable_state(4096u, 4096u))
                   .reject == DStorageWriteReject::InvalidDestinationHandle);
        expect(plan_of(buffer_source(1u, 0u, 512u),
                       grow_file_destination(invalid_resource_handle, 0u, 512u),
                       writable_state(4096u, 4096u))
                   .reject == DStorageWriteReject::InvalidDestinationHandle);
        expect(plan_of(buffer_source(1u, 0u, 512u),
                       append_file_destination(
                           invalid_resource_handle, 512u,
                           luisa::make_shared<DStorageAppendReceipt>(512u)),
                       writable_state(4096u, 4096u))
                   .reject == DStorageWriteReject::InvalidDestinationHandle);
        expect(plan_of(buffer_source(1u, 0u, 512u),
                       DStorageWriteCommand::Destination{
                           DStorageWriteCommand::MemoryDestination{
                               .handle = invalid_resource_handle,
                               .offset_bytes = 0u,
                               .size_bytes = 4096u}},
                       writable_state(4096u, 4096u))
                   .reject == DStorageWriteReject::InvalidDestinationHandle);
    };
    "dstorage_write_plan_memory_and_raw"_test = [] {
        auto memory = DStorageWriteCommand::Destination{
            DStorageWriteCommand::MemoryDestination{
                .handle = 11u, .offset_bytes = 0u, .size_bytes = 4096u}};
        auto plan = plan_of(buffer_source(1u, 0u, 512u), memory,
                            DStorageWriteDestinationState{
                                .known = true,
                                .access = DStorageFileAccess::WriteOnly,
                                .committed_size_bytes = 4096u,
                                .reserved_size_bytes = 4096u,
                                .handle = 11u});
        expect(plan.ok());
        expect(!plan.grows);
        expect(eq(plan.data_offset_bytes, 0u));
        expect(eq(plan.data_size_bytes, 512u));
        auto foreign_state = DStorageWriteDestinationState{
            .known = true,
            .access = DStorageFileAccess::WriteOnly,
            .committed_size_bytes = 4096u,
            .reserved_size_bytes = 4096u,
            .handle = 12u};
        expect(plan_of(buffer_source(1u, 0u, 512u), memory, foreign_state)
                   .reject == DStorageWriteReject::InvalidDestinationHandle);
        // A host range never grows.
        expect(plan_of(buffer_source(1u, 0u, 4097u), memory).reject ==
               DStorageWriteReject::DestinationTooSmall);
        // A const/upload-only range is not a download destination.
        expect(plan_of(buffer_source(1u, 0u, 16u), memory,
                       DStorageWriteDestinationState{
                           .known = true,
                           .access = DStorageFileAccess::ReadOnly,
                           .handle = 11u})
                   .reject == DStorageWriteReject::DestinationNotWritable);
        // The recorded host size bounds the range even when the destination
        // record claims more.
        expect(plan_of(buffer_source(1u, 0u, 1024u), memory,
                       DStorageWriteDestinationState{
                           .known = true,
                           .access = DStorageFileAccess::WriteOnly,
                           .committed_size_bytes = 512u,
                           .reserved_size_bytes = 512u,
                           .handle = 11u})
                   .reject == DStorageWriteReject::FixedBeyondCommitted);
        // Raw destinations: null with a nonzero request is invalid; a short raw
        // range is too small; a valid one is planned like a host range.
        std::byte storage[1024u];
        auto raw = [](void *data, size_t size) {
            return DStorageWriteCommand::Destination{
                DStorageWriteCommand::RawMemoryDestination{data, size}};
        };
        expect(plan_of(buffer_source(1u, 0u, 16u), raw(nullptr, 16u)).reject ==
               DStorageWriteReject::NullRawDestination);
        expect(plan_of(buffer_source(1u, 0u, 16u), raw(storage, 8u)).reject ==
               DStorageWriteReject::DestinationTooSmall);
        auto raw_plan = plan_of(buffer_source(1u, 0u, 16u), raw(storage, 1024u));
        expect(raw_plan.ok());
        expect(eq(raw_plan.data_offset_bytes, 0u));
        expect(eq(raw_plan.data_size_bytes, 16u));
        // A raw interval that wraps the address space describes nothing, so it is
        // rejected instead of wrapping into a tiny range.
        auto *high = reinterpret_cast<void *>(
            std::numeric_limits<uintptr_t>::max() - 8u);
        expect(plan_of(buffer_source(1u, 0u, 16u), raw(high, 16u)).reject ==
               DStorageWriteReject::RawAddressOverflow);
        // A zero-byte request against a wrapped address is still a no-op.
        auto zero_wrapped = plan_of(buffer_source(1u, 0u, 0u), raw(high, 16u));
        expect(zero_wrapped.ok());
        expect(zero_wrapped.no_op);
    };
    "dstorage_write_plan_zero_byte_noop"_test = [] {
        // A zero-byte buffer request is a no-op: it transfers, reserves and
        // zero-fills nothing, whatever the destination mode is.
        auto control = luisa::make_shared<DStorageFileControl>(
            7u, DStorageFileAccess::WriteOnly, 4096u);
        auto zero_grow = plan_of(buffer_source(1u, 0u, 0u),
                                 grow_file_destination(7u, 8192u, 0u, control),
                                 writable_state(4096u, 4096u));
        expect(zero_grow.ok());
        expect(zero_grow.no_op);
        expect(!zero_grow.grows);
        expect(!zero_grow.zero_fills());
        expect(eq(zero_grow.frontier_after_bytes, 0u));
        expect(eq(zero_grow.data_size_bytes, 0u));
        auto zero_fixed = plan_of(buffer_source(1u, 0u, 0u),
                                  fixed_file_destination(7u, 0u, 0u, control),
                                  writable_state(4096u, 4096u));
        expect(zero_fixed.ok());
        expect(zero_fixed.no_op);
        auto zero_append = plan_of(
            buffer_source(1u, 0u, 0u),
            append_file_destination(7u, 0u,
                                    luisa::make_shared<DStorageAppendReceipt>(0u),
                                    control),
            writable_state(4096u, 4096u));
        expect(zero_append.ok());
        expect(zero_append.no_op);
        // The *structural* checks still run, so a destination that cannot be
        // verified stays fail-closed even for a zero-byte request.
        expect(plan_of(buffer_source(1u, 0u, 0u),
                       grow_file_destination(7u, 0u, 0u))
                   .reject == DStorageWriteReject::MissingFileControl);
        expect(plan_of(buffer_source(1u, 0u, 0u),
                       fixed_file_destination(7u, 0u, 0u),
                       DStorageWriteDestinationState{
                           .known = true,
                           .access = DStorageFileAccess::ReadOnly,
                           .handle = 7u})
                   .reject == DStorageWriteReject::DestinationNotWritable);
        // A zero-extent *texture* is not a no-op: it is rejected.
        expect(plan_of(texture_source(PixelStorage::BYTE4, 0u, 8u, 1u),
                       fixed_file_destination(7u, 0u, 4096u),
                       writable_state(4096u, 4096u))
                   .reject == DStorageWriteReject::ZeroExtentSource);
        // A zero-tile sparse request is rejected too.
        expect(plan_of(sparse_source(PixelStorage::BYTE1, 64u, 64u, 1u,
                                     0u, 1u, 1u),
                       fixed_file_destination(7u, 0u, 4096u),
                       writable_state(4096u, 4096u))
                   .reject == DStorageWriteReject::ZeroExtentSource);
    };
    "dstorage_write_plan_texture_and_mip_sources"_test = [] {
        // 16x8 BYTE4 rows are 64 bytes, so a 256-byte aligned source needs
        // 256 * 8 = 2048 bytes; the tight layout needs 512.
        auto aligned = plan_of(texture_source(PixelStorage::BYTE4, 16u, 8u, 1u),
                               fixed_file_destination(7u, 0u, 2048u),
                               writable_state(2048u, 2048u));
        expect(aligned.ok());
        expect(eq(aligned.data_size_bytes, 2048u));
        auto tight = plan_of(
            texture_source(PixelStorage::BYTE4, 16u, 8u, 1u,
                           DStorageTextureLayout::Tight),
            fixed_file_destination(7u, 0u, 512u),
            writable_state(512u, 512u));
        expect(tight.ok());
        expect(eq(tight.data_size_bytes, 512u));
        // An aligned source that does not fit the fixed destination is rejected.
        expect(plan_of(texture_source(PixelStorage::BYTE4, 16u, 8u, 1u),
                       fixed_file_destination(7u, 0u, 512u),
                       writable_state(512u, 512u))
                   .reject == DStorageWriteReject::DestinationTooSmall);
        // A mip chain packs every level back to back.
        auto mip = plan_of(mip_source(PixelStorage::BYTE4, 64u, 64u, 1u, 0u, 4u),
                           fixed_file_destination(7u, 0u, 1u << 20u),
                           writable_state(1u << 20u, 1u << 20u));
        expect(mip.ok());
        expect(eq(mip.data_size_bytes,
                  dstorage_multi_subresource_source_size(
                      PixelStorage::BYTE4, uint3{64u, 64u, 1u}, 0u, 4u)));
        // A custom mip chain is rejected by the shared plan, not by a backend.
        expect(plan_of(mip_source(PixelStorage::BYTE4, 64u, 64u, 1u, 0u, 4u,
                                  DStorageTextureLayout::Custom),
                       fixed_file_destination(7u, 0u, 1u << 20u),
                       writable_state(1u << 20u, 1u << 20u))
                   .reject == DStorageWriteReject::CustomLayoutMipChain);
        // A sparse-tile source moves one stride per tile.
        auto sparse = plan_of(sparse_source(PixelStorage::BYTE1, 64u, 64u, 1u,
                                            2u, 3u, 1u),
                              fixed_file_destination(7u, 0u, 1u << 20u),
                              writable_state(1u << 20u, 1u << 20u));
        expect(sparse.ok());
        expect(eq(sparse.data_size_bytes, 6u * dstorage_sparse_tile_size));
        // An overflowing tile product is reported, never wrapped.
        expect(plan_of(sparse_source(PixelStorage::BYTE1, 64u, 64u, 1u,
                                     0x1000000u, 0x1000000u, 0x1000000u),
                       fixed_file_destination(7u, 0u, 1u << 20u),
                       writable_state(1u << 20u, 1u << 20u))
                   .reject == DStorageWriteReject::SourceSizeOverflow);
    };
    return 0;
}();

// ---------------------------------------------------------------------------
// Command-level planning and retention
// ---------------------------------------------------------------------------

static auto test_dstorage_write_command_plan = [] {
    "dstorage_write_command_plan_uses_control"_test = [] {
        auto control = luisa::make_shared<DStorageFileControl>(
            7u, DStorageFileAccess::ReadWrite, 4096u);
        auto grow = luisa::make_unique<DStorageWriteCommand>(
            buffer_source(1u, 0u, 512u),
            grow_file_destination(7u, 4096u, 512u, control));
        expect(grow->has_file_control());
        auto plan = dstorage_plan_write(*grow);
        expect(plan.ok());
        expect(plan.grows);
        expect(eq(plan.data_offset_bytes, 4096u));
        expect(eq(plan.frontier_after_bytes, 4608u));
        expect(!plan.zero_fills());
        // The command keeps the control block alive and the plan observes the
        // frontier the *backend* would reserve from.
        auto reservation = control->reserve_positioned(4096u, 512u);
        expect(reservation.ok());
        expect(eq(reservation.frontier_after, 4608u));
        expect(eq(control->reserved_size(), 4608u));
        expect(eq(control->committed_size(), 4096u));
        // A second grow at the new frontier has no gap.
        auto second = luisa::make_unique<DStorageWriteCommand>(
            buffer_source(1u, 0u, 16u),
            grow_file_destination(7u, 4608u, 16u, control));
        auto second_plan = dstorage_plan_write(*second);
        expect(second_plan.ok());
        expect(eq(second_plan.frontier_after_bytes, 4624u));
        expect(!second_plan.zero_fills());
        // A destination naming a different handle keeps a control block that does
        // not belong to it: fail closed instead of trusting it.
        auto foreign = luisa::make_unique<DStorageWriteCommand>(
            buffer_source(1u, 0u, 16u),
            fixed_file_destination(8u, 0u, 16u, control));
        expect(!foreign->has_file_control());
        expect(dstorage_plan_write(*foreign).reject ==
               DStorageWriteReject::MissingFileControl);
        // And a destination without any control block is fail-closed as well.
        auto manual = luisa::make_unique<DStorageWriteCommand>(
            buffer_source(1u, 0u, 16u),
            fixed_file_destination(7u, 0u, 16u));
        expect(!manual->has_file_control());
        expect(dstorage_plan_write(*manual).reject ==
               DStorageWriteReject::MissingFileControl);
    };
    return 0;
}();

// ---------------------------------------------------------------------------
// Reservation frontier simulation
// ---------------------------------------------------------------------------

static auto test_dstorage_write_reservation_cursor = [] {
    "dstorage_write_reservation_cursor_appends"_test = [] {
        auto control = luisa::make_shared<DStorageFileControl>(
            7u, DStorageFileAccess::WriteOnly, 1024u);
        auto state = dstorage_write_destination_state(*control);
        expect(state.known);
        expect(eq(state.handle, 7u));
        DStorageWriteReservationCursor cursor;
        expect(cursor.empty());
        expect(eq(cursor.size(), 0u));
        // Two 256-byte appends of one file from reserved = 1024 plan at 1024 and
        // 1280 (frontiers 1280 and 1536), even though the real control block is
        // never reserved.
        auto first = DStorageWritePlan{};
        expect(cursor.plan_write(
                   buffer_source(1u, 0u, 256u),
                   append_file_destination(
                       7u, 256u, luisa::make_shared<DStorageAppendReceipt>(256u)),
                   state, first) == DStorageWriteReject::None);
        expect(first.grows);
        expect(eq(first.data_offset_bytes, 1024u));
        expect(eq(first.frontier_after_bytes, 1280u));
        expect(!first.zero_fills());
        expect(eq(cursor.size(), 1u));
        expect(eq(cursor.frontier(7u, state.reserved_size_bytes), 1280u));
        auto second = DStorageWritePlan{};
        expect(cursor.plan_write(
                   buffer_source(2u, 0u, 256u),
                   append_file_destination(
                       7u, 256u, luisa::make_shared<DStorageAppendReceipt>(256u)),
                   state, second) == DStorageWriteReject::None);
        expect(eq(second.data_offset_bytes, 1280u));
        expect(eq(second.frontier_after_bytes, 1536u));
        expect(!second.zero_fills());
        // The control block is untouched: the simulation reserves nothing.
        expect(eq(control->reserved_size(), 1024u));
        expect(eq(control->committed_size(), 1024u));
        // Another file keeps its own frontier (seeded from its own state).
        auto other_state = writable_state(4096u, 4096u, false, 8u);
        auto other = DStorageWritePlan{};
        expect(cursor.plan_write(
                   buffer_source(3u, 0u, 16u),
                   append_file_destination(
                       8u, 16u, luisa::make_shared<DStorageAppendReceipt>(16u)),
                   other_state, other) == DStorageWriteReject::None);
        expect(eq(other.data_offset_bytes, 4096u));
        expect(eq(cursor.size(), 2u));
        // Clearing forgets the tentative frontiers (start of the next dispatch).
        cursor.clear();
        expect(cursor.empty());
        expect(eq(cursor.frontier(7u, state.reserved_size_bytes), 1024u));
    };
    "dstorage_write_reservation_cursor_grow_then_append"_test = [] {
        // A grow plans from a *pre-reservation* file, then an append of the same file
        // must start at the frontier the grow would publish - not at the observed
        // reserved size (0), which would overlap the grow's data and gap.
        auto state = writable_state(0u, 0u);
        DStorageWriteReservationCursor cursor;
        auto grow = DStorageWritePlan{};
        expect(cursor.plan_write(buffer_source(1u, 0u, 256u),
                                 grow_file_destination(7u, 1024u, 256u),
                                 state, grow) == DStorageWriteReject::None);
        expect(grow.grows);
        expect(eq(grow.data_offset_bytes, 1024u));
        expect(eq(grow.frontier_after_bytes, 1280u));
        expect(grow.zero_fills());
        expect(eq(grow.zero_fill_offset_bytes, 0u));
        expect(eq(grow.zero_fill_size_bytes, 1024u));
        auto append = DStorageWritePlan{};
        expect(cursor.plan_write(
                   buffer_source(2u, 0u, 128u),
                   append_file_destination(
                       7u, 128u, luisa::make_shared<DStorageAppendReceipt>(128u)),
                   state, append) == DStorageWriteReject::None);
        expect(eq(append.data_offset_bytes, 1280u));
        expect(eq(append.frontier_after_bytes, 1408u));
        expect(!append.zero_fills());
        // The grow's fill+data ranges and the append's data range are disjoint, so an
        // unordered command could legally contain them.
        DStorageWriteRangeSet ranges{/* unordered */ true};
        expect(ranges.add(DStorageWriteRange{7u, grow.zero_fill_offset_bytes,
                                             grow.zero_fill_size_bytes, true}) ==
               nullptr);
        expect(ranges.add(DStorageWriteRange{7u, grow.data_offset_bytes,
                                             grow.data_size_bytes, false}) ==
               nullptr);
        expect(ranges.add(DStorageWriteRange{7u, append.data_offset_bytes,
                                             append.data_size_bytes, false}) ==
               nullptr);
        expect(eq(ranges.size(), 3u));
    };
    "dstorage_write_reservation_cursor_fixed"_test = [] {
        // A fixed overwrite never grows, so it neither moves the cursor nor starts at
        // a tentative frontier.
        auto state = writable_state(512u, 512u);
        DStorageWriteReservationCursor cursor;
        auto first = DStorageWritePlan{};
        expect(cursor.plan_write(buffer_source(1u, 0u, 256u),
                                 fixed_file_destination(7u, 0u, 256u),
                                 state, first) == DStorageWriteReject::None);
        expect(!first.grows);
        expect(eq(first.data_offset_bytes, 0u));
        expect(cursor.empty());
        // A *rejected* plan never advances the cursor either.
        auto control = luisa::make_shared<DStorageFileControl>(
            9u, DStorageFileAccess::WriteOnly, 0u);
        state = dstorage_write_destination_state(*control);
        auto rejected = DStorageWritePlan{};
        expect(cursor.plan_write(
                   buffer_source(1u, 0u, 16u),
                   append_file_destination(
                       9u, 16u, luisa::make_shared<DStorageAppendReceipt>(16u),
                       control),
                   state, rejected) == DStorageWriteReject::None);
        expect(eq(rejected.frontier_after_bytes, 16u));
        // Poisoned growth is rejected and leaves the frontier where it was.
        control->report_growth_failure();
        auto poisoned = DStorageWritePlan{};
        expect(cursor.plan_write(
                   buffer_source(1u, 0u, 16u),
                   append_file_destination(
                       9u, 16u, luisa::make_shared<DStorageAppendReceipt>(16u),
                       control),
                   dstorage_write_destination_state(*control), poisoned) ==
               DStorageWriteReject::GrowthFailed);
        expect(eq(cursor.frontier(9u, 0u), 16u));
    };
    return 0;
}();

// ---------------------------------------------------------------------------
// Overlap policy
// ---------------------------------------------------------------------------

static auto test_dstorage_write_overlap = [] {
    "dstorage_write_overlap_policy"_test = [] {
        // An ordered set records every range and never reports a collision: later
        // records legitimately rewrite earlier bytes.
        DStorageWriteRangeSet ordered{/* unordered */ false};
        expect(!ordered.unordered());
        expect(ordered.empty());
        expect(ordered.add(DStorageWriteRange{7u, 0u, 512u, false}) == nullptr);
        expect(ordered.add(DStorageWriteRange{7u, 256u, 512u, false}) == nullptr);
        expect(eq(ordered.size(), 2u));
        // A newly reserved zero-fill gap participates exactly like data.
        expect(ordered.add(DStorageWriteRange{7u, 4096u, 1024u, true}) == nullptr);
        expect(ordered.add(DStorageWriteRange{7u, 4608u, 16u, false}) == nullptr);
        // Different identities never collide, and zero-length ranges are inert.
        expect(ordered.add(DStorageWriteRange{8u, 0u, 512u, false}) == nullptr);
        expect(ordered.add(DStorageWriteRange{7u, 0u, 0u, false}) == nullptr);
        expect(eq(ordered.size(), 6u));
        ordered.clear();
        expect(ordered.empty());

        // An unordered set promises pairwise disjoint destinations, so the same
        // overlap is an error.
        DStorageWriteRangeSet unordered{/* unordered */ true};
        expect(unordered.unordered());
        expect(unordered.add(DStorageWriteRange{7u, 0u, 512u, false}) == nullptr);
        auto *conflict = unordered.add(DStorageWriteRange{7u, 256u, 512u, false});
        expect(conflict != nullptr);
        if (conflict != nullptr) {
            expect(eq(conflict->key, 7u));
            expect(eq(conflict->offset_bytes, 0u));
            expect(eq(conflict->size_bytes, 512u));
            expect(!conflict->has_address);
        }
        // Touching (half-open) ranges do not overlap.
        expect(unordered.add(DStorageWriteRange{7u, 512u, 512u, false}) == nullptr);
        // A zero-fill gap collides with data exactly like data does.
        auto *fill_conflict = unordered.add(
            DStorageWriteRange{7u, 400u, 1024u, true});
        expect(fill_conflict != nullptr);
        if (fill_conflict != nullptr) {
            expect(fill_conflict->zero_fill == false) << "the earlier range is data";
        }
        DStorageWriteRangeSet fill_set{/* unordered */ true};
        expect(fill_set.add(DStorageWriteRange{7u, 4096u, 1024u, true}) == nullptr);
        auto *inside_fill = fill_set.add(DStorageWriteRange{7u, 4608u, 16u, false});
        expect(inside_fill != nullptr);
        if (inside_fill != nullptr) { expect(inside_fill->zero_fill); }
        // Different handles never collide.
        expect(fill_set.add(DStorageWriteRange{8u, 4608u, 16u, false}) == nullptr);
        // Zero-length ranges are recorded but never collide.
        expect(fill_set.add(DStorageWriteRange{7u, 4096u, 0u, false}) == nullptr);
    };
    "dstorage_write_overlap_is_command_scoped"_test = [] {
        // `UnorderedDestinations` is a promise *inside one command*: two separate
        // commands - each unordered - may write the same ranges, and stream record
        // order then decides which write lands last.  Each command owns its set.
        auto first = DStorageWriteRangeSet{/* unordered */ true};
        auto second = DStorageWriteRangeSet{/* unordered */ true};
        expect(first.add(DStorageWriteRange{7u, 0u, 512u, false}) == nullptr);
        expect(second.add(DStorageWriteRange{7u, 0u, 512u, false}) == nullptr);
        expect(first.add(DStorageWriteRange{7u, 512u, 512u, false}) == nullptr);
        expect(second.add(DStorageWriteRange{7u, 1024u, 512u, false}) == nullptr);
        // A single write command owns exactly one destination, so its set is ordered
        // and accepts whatever it is given.
        auto single = DStorageWriteRangeSet{/* unordered */ false};
        expect(single.add(DStorageWriteRange{7u, 0u, 512u, false}) == nullptr);
        expect(single.add(DStorageWriteRange{7u, 0u, 512u, false}) == nullptr);
    };
    "dstorage_write_raw_address_ranges"_test = [] {
        // A raw host destination has no handle, so it participates with its absolute
        // address interval: two *different* pointers that cover the same bytes are
        // still an illegal overlap in an unordered command.
        std::byte storage[256u];
        auto *p0 = storage;
        auto *p1 = storage + 32u;
        auto *p2 = storage + 128u;
        DStorageWriteRange first{};
        expect(dstorage_write_raw_range(p0, 0u, 64u, false, first));
        expect(first.has_address);
        expect(eq(first.address,
                  static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p0))));
        expect(eq(first.offset_bytes, 0u));
        expect(eq(first.size_bytes, 64u));
        DStorageWriteRange second{};
        expect(dstorage_write_raw_range(p1, 0u, 64u, false, second));
        expect(second.address != first.address);

        DStorageWriteRangeSet unordered{/* unordered */ true};
        expect(unordered.add(first) == nullptr);
        auto *conflict = unordered.add(second);
        expect(conflict != nullptr);
        if (conflict != nullptr) {
            expect(conflict->has_address);
            expect(eq(conflict->address, first.address));
            expect(eq(conflict->size_bytes, 64u));
        }
        // A disjoint interval is accepted.
        DStorageWriteRange third{};
        expect(dstorage_write_raw_range(p2, 0u, 64u, false, third));
        expect(unordered.add(third) == nullptr);

        // The same two intervals are legal in an ordered command.
        DStorageWriteRangeSet ordered{/* unordered */ false};
        expect(ordered.add(first) == nullptr);
        expect(ordered.add(second) == nullptr);
        expect(ordered.add(third) == nullptr);

        // A raw interval never collides with a file/handle-only range, but a
        // registered host range carries both handle and address identities when
        // the validation layer knows its base pointer.  It therefore collides
        // with a raw view of the same allocation even through another handle.
        DStorageWriteRangeSet mixed{/* unordered */ true};
        expect(mixed.add(DStorageWriteRange{7u, 0u, 64u, false}) == nullptr);
        expect(mixed.add(first) == nullptr);
        auto registered = first;
        registered.key = 7u;
        DStorageWriteRangeSet registered_and_raw{/* unordered */ true};
        expect(registered_and_raw.add(registered) == nullptr);
        expect(registered_and_raw.add(second) != nullptr);
        auto other_handle = registered;
        other_handle.key = 8u;
        DStorageWriteRangeSet aliased_handles{/* unordered */ true};
        expect(aliased_handles.add(registered) == nullptr);
        expect(aliased_handles.add(other_handle) != nullptr);

        // A wrapping interval cannot be described as bytes: the builder refuses it
        // and the collider treats it as colliding (fail closed).
        auto *high = reinterpret_cast<void *>(
            std::numeric_limits<uintptr_t>::max() - 8u);
        DStorageWriteRange wrapped{};
        expect(!dstorage_write_raw_range(high, 0u, 64u, false, wrapped));
        auto wrapped_range = DStorageWriteRange{};
        wrapped_range.has_address = true;
        wrapped_range.address = std::numeric_limits<uint64_t>::max() - 8u;
        wrapped_range.size_bytes = 64u;
        expect(dstorage_write_addresses_collide(
            wrapped_range.address, wrapped_range.size_bytes,
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p0)), 64u));
    };
    "dstorage_write_ranges_collide"_test = [] {
        auto range = [](uint64_t key, size_t offset, size_t size) {
            return DStorageWriteRange{key, offset, size, false};
        };
        expect(dstorage_write_ranges_collide(range(1u, 0u, 16u), range(1u, 8u, 16u)));
        expect(!dstorage_write_ranges_collide(range(1u, 0u, 16u), range(1u, 16u, 16u)));
        expect(!dstorage_write_ranges_collide(range(1u, 0u, 16u), range(2u, 0u, 16u)));
        expect(!dstorage_write_ranges_collide(range(1u, 0u, 0u), range(1u, 0u, 16u)));
        expect(dstorage_write_ranges_collide(range(1u, 0u, 16u), range(1u, 0u, 1u)));
        expect(dstorage_write_addresses_collide(0x1000u, 64u, 0x1020u, 64u));
        expect(!dstorage_write_addresses_collide(0x1000u, 64u, 0x1040u, 64u));
        expect(!dstorage_write_addresses_collide(0x1000u, 0u, 0x1000u, 64u));
    };
    return 0;
}();

// ---------------------------------------------------------------------------
// Batch representation
// ---------------------------------------------------------------------------

static auto test_dstorage_write_batch = [] {
    "dstorage_write_batch_builder_flags"_test = [] {
        DStorageWriteBatchBuilder builder;
        expect(builder.empty());
        expect(eq(builder.size(), 0u));
        builder.reserve(8u);
        builder.set_tag(0xfeedu);
        builder.set_unordered();
        builder.set_flush_on_completion();
        expect(eq(builder.tag(), 0xfeedu));
        expect((static_cast<uint32_t>(builder.flags()) &
                static_cast<uint32_t>(DStorageWriteBatchFlags::UnorderedDestinations)) != 0u);
        expect((static_cast<uint32_t>(builder.flags()) &
                static_cast<uint32_t>(DStorageWriteBatchFlags::FlushOnCompletion)) != 0u);
        // Zero-byte views are the only device source a host test can build; the
        // builder must still carry the destination and the flags through.
        DStorageDeviceView empty_view;
        std::byte host[64u];
        builder.add_raw(empty_view, host, sizeof(host));
        expect(eq(builder.size(), 1u));
        auto command = builder.build();
        expect(command != nullptr);
        expect(empty_view.required_destination_size_bytes() == 0u);
        // The builder is reusable after `build()`.
        expect(builder.empty());
        expect(command->unordered_destinations());
        expect(command->flush_on_completion());
        expect(eq(command->cancellation_tag(), 0xfeedu));
        expect(eq(command->size(), 1u));
        expect(std::is_same_v<std::remove_cvref_t<decltype(*command)>, DStorageWriteBatchCommand>);
        auto requests = command->requests();
        expect(eq(requests.size(), size_t{1u}));
        if (!requests.empty()) {
            expect(requests[0].raw_memory_destination() != nullptr);
            if (auto raw = requests[0].raw_memory_destination()) {
                expect(raw->data == static_cast<void *>(host));
                expect(eq(raw->size_bytes, sizeof(host)));
            }
        }
        // Clearing drops entries but keeps the configured flags/tag.
        builder.set_unordered(false);
        builder.set_flush_on_completion(false);
        builder.add_raw(empty_view, host, sizeof(host));
        builder.clear();
        expect(builder.empty());
        expect((static_cast<uint32_t>(builder.flags()) &
                static_cast<uint32_t>(DStorageWriteBatchFlags::UnorderedDestinations)) == 0u);
        expect((static_cast<uint32_t>(builder.flags()) &
                static_cast<uint32_t>(DStorageWriteBatchFlags::FlushOnCompletion)) == 0u);
    };
    "dstorage_write_batch_entries_plan"_test = [] {
        auto control = luisa::make_shared<DStorageFileControl>(
            7u, DStorageFileAccess::WriteOnly, 1024u);
        auto receipt = luisa::make_shared<DStorageAppendReceipt>(128u);
        luisa::vector<DStorageWriteDesc> descs;
        descs.emplace_back(DStorageWriteDesc{
            buffer_source(1u, 0u, 256u),
            grow_file_destination(7u, 1024u, 256u, control),
            DStorageTextureDownloadMode::Auto,
            DStorageWriteFlags::FlushOnCompletion});
        descs.emplace_back(DStorageWriteDesc{
            buffer_source(2u, 0u, 128u),
            append_file_destination(7u, 128u, receipt, control),
            DStorageTextureDownloadMode::GpuReadback,
            DStorageWriteFlags::None});
        auto command = luisa::make_unique<DStorageWriteBatchCommand>(
            std::move(descs), DStorageWriteBatchFlags::FlushOnCompletion, 0x42u);
        expect(eq(command->size(), 2u));
        expect(eq(command->cancellation_tag(), 0x42u));
        expect(command->flush_on_completion());
        expect(!command->unordered_destinations());
        auto requests = command->requests();
        // Entries are planned against the *pre-reservation* state in record order: the
        // grow publishes 1280 and the append that follows starts there, not at the
        // stale observed frontier 1024.
        auto state = dstorage_write_destination_state(*control);
        DStorageWriteReservationCursor cursor;
        auto first = DStorageWritePlan{};
        expect(cursor.plan_write(requests[0].source, requests[0].destination,
                                 state, first) == DStorageWriteReject::None);
        expect(eq(first.data_offset_bytes, 1024u));
        expect(eq(first.frontier_after_bytes, 1280u));
        expect(requests[0].flush_on_completion());
        auto second = DStorageWritePlan{};
        expect(cursor.plan_write(requests[1].source, requests[1].destination,
                                 state, second) == DStorageWriteReject::None);
        expect(eq(second.data_offset_bytes, 1280u));
        expect(eq(second.frontier_after_bytes, 1408u));
        expect(!second.zero_fills());
        // The pure single-request form still sees the unreserved frontier; the cursor
        // is what carries record order.
        expect(eq(dstorage_plan_write(requests[1]).data_offset_bytes, 1024u));
        // The batch keeps both retained objects alive.
        expect(control.use_count() >= 2);
        expect(receipt.use_count() >= 2);
    };
    "dstorage_write_batch_unordered_appends_are_disjoint"_test = [] {
        // Two appends of one file in an *unordered* batch: the cursor plans them at
        // disjoint offsets, so the command-scoped range set accepts both.  Without
        // the cursor both would plan at the same frontier and the batch would be
        // rejected (or, worse, silently alias).
        auto control = luisa::make_shared<DStorageFileControl>(
            7u, DStorageFileAccess::WriteOnly, 1024u);
        auto state = dstorage_write_destination_state(*control);
        DStorageWriteReservationCursor cursor;
        DStorageWriteRangeSet ranges{/* unordered */ true};
        luisa::vector<DStorageWriteDesc> descs;
        descs.emplace_back(DStorageWriteDesc{
            buffer_source(1u, 0u, 256u),
            append_file_destination(
                7u, 256u, luisa::make_shared<DStorageAppendReceipt>(256u), control),
            DStorageTextureDownloadMode::Auto,
            DStorageWriteFlags::None});
        descs.emplace_back(DStorageWriteDesc{
            buffer_source(2u, 0u, 256u),
            append_file_destination(
                7u, 256u, luisa::make_shared<DStorageAppendReceipt>(256u), control),
            DStorageTextureDownloadMode::Auto,
            DStorageWriteFlags::None});
        auto command = luisa::make_unique<DStorageWriteBatchCommand>(
            std::move(descs), DStorageWriteBatchFlags::UnorderedDestinations, 0u);
        expect(command->unordered_destinations());
        auto expected_offset = size_t{1024u};
        for (auto &&desc : command->requests()) {
            auto plan = DStorageWritePlan{};
            expect(cursor.plan_write(desc.source, desc.destination, state, plan) ==
                   DStorageWriteReject::None);
            expect(eq(plan.data_offset_bytes, expected_offset));
            expect(eq(plan.data_size_bytes, 256u));
            expect(!plan.zero_fills());
            expect(ranges.add(DStorageWriteRange{7u, plan.data_offset_bytes,
                                                 plan.data_size_bytes, false}) ==
                   nullptr);
            expected_offset += plan.data_size_bytes;
        }
        expect(eq(expected_offset, 1536u));
        expect(eq(ranges.size(), 2u));
        // The stale single-request plan of both entries would overlap, which is what
        // the cursor prevents.
        auto stale_first = dstorage_plan_write(command->requests()[0]);
        auto stale_second = dstorage_plan_write(command->requests()[1]);
        expect(eq(stale_first.data_offset_bytes, stale_second.data_offset_bytes));
        expect(dstorage_write_ranges_collide(
            DStorageWriteRange{7u, stale_first.data_offset_bytes,
                               stale_first.data_size_bytes, false},
            DStorageWriteRange{7u, stale_second.data_offset_bytes,
                               stale_second.data_size_bytes, false}));
    };
    return 0;
}();