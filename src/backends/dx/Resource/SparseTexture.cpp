#include <Resource/SparseTexture.h>
#include <Resource/DescriptorHeap.h>
#include <luisa/core/logging.h>
#include "SparseHeap.h"
#include <DXRuntime/UpdateTileTracker.h>
#include <algorithm>
#include <chrono>
#include <limits>
#include <memory>

namespace lc::dx {

namespace {

/// Bits per texel of an uncompressed `format`, or bits per *block* of a
/// block-compressed one.  Returns 0 for a format the sparse planner cannot
/// describe.
[[nodiscard]] uint32_t dx_sparse_format_bits(GFXFormat format) noexcept {
    switch (format) {
        case GFXFormat_R8_SInt:
        case GFXFormat_R8_UInt:
        case GFXFormat_R8_UNorm:
            return 8u;
        case GFXFormat_R8G8_SInt:
        case GFXFormat_R8G8_UInt:
        case GFXFormat_R8G8_UNorm:
        case GFXFormat_R16_SInt:
        case GFXFormat_R16_UInt:
        case GFXFormat_R16_UNorm:
        case GFXFormat_R16_Float:
            return 16u;
        case GFXFormat_R8G8B8A8_SInt:
        case GFXFormat_R8G8B8A8_UInt:
        case GFXFormat_R8G8B8A8_UNorm:
        case GFXFormat_R8G8B8A8_UNorm_SRGB:
        case GFXFormat_R16G16_SInt:
        case GFXFormat_R16G16_UInt:
        case GFXFormat_R16G16_UNorm:
        case GFXFormat_R16G16_Float:
        case GFXFormat_R32_SInt:
        case GFXFormat_R32_UInt:
        case GFXFormat_R32_Float:
        case GFXFormat_R10G10B10A2_UNorm:
        case GFXFormat_R10G10B10A2_UInt:
        case GFXFormat_R11G11B10_Float:
            return 32u;
        case GFXFormat_R16G16B16A16_SInt:
        case GFXFormat_R16G16B16A16_UInt:
        case GFXFormat_R16G16B16A16_UNorm:
        case GFXFormat_R16G16B16A16_Float:
        case GFXFormat_R32G32_SInt:
        case GFXFormat_R32G32_UInt:
        case GFXFormat_R32G32_Float:
        case GFXFormat_BC1_UNorm:
        case GFXFormat_BC1_UNorm_SRGB:
        case GFXFormat_BC4_UNorm:
            return 64u;
        case GFXFormat_R32G32B32A32_SInt:
        case GFXFormat_R32G32B32A32_UInt:
        case GFXFormat_R32G32B32A32_Float:
        case GFXFormat_BC2_UNorm:
        case GFXFormat_BC2_UNorm_SRGB:
        case GFXFormat_BC3_UNorm:
        case GFXFormat_BC3_UNorm_SRGB:
        case GFXFormat_BC5_UNorm:
        case GFXFormat_BC6H_UF16:
        case GFXFormat_BC7_UNorm:
        case GFXFormat_BC7_UNorm_SRGB:
            return 128u;
        case GFXFormat_D32_Float:
        case GFXFormat_D24_UNorm_S8_UInt:
            return 32u;
        default:
            return 0u;
    }
}

[[nodiscard]] bool dx_sparse_is_block_compressed(GFXFormat format) noexcept {
    switch (format) {
        case GFXFormat_BC1_UNorm:
        case GFXFormat_BC1_UNorm_SRGB:
        case GFXFormat_BC2_UNorm:
        case GFXFormat_BC2_UNorm_SRGB:
        case GFXFormat_BC3_UNorm:
        case GFXFormat_BC3_UNorm_SRGB:
        case GFXFormat_BC4_UNorm:
        case GFXFormat_BC5_UNorm:
        case GFXFormat_BC6H_UF16:
        case GFXFormat_BC7_UNorm:
        case GFXFormat_BC7_UNorm_SRGB:
            return true;
        default:
            return false;
    }
}

[[nodiscard]] uint32_t dx_sparse_block_extent(GFXFormat format) noexcept {
    return dx_sparse_is_block_compressed(format) ? 4u : 1u;
}

}// namespace

bool dx_sparse_texture_tile_shape(
    TextureDimension dimension, GFXFormat format, uint3 &shape) noexcept {
    auto bits = dx_sparse_format_bits(format);
    if (bits == 0u) { return false; }
    // Standard D3D12 (= D3D11.2 tiled-resource) tile shapes: one tile is always
    // 64 KiB.  Block-compressed formats use the shape of their bits-per-block
    // expressed in 4x4 blocks.
    auto block = dx_sparse_block_extent(format);
    // The documented standard D3D12 tile shapes (`Texture2D`/`Texture3D`
    // subresource tiling): both tables are expressed *in blocks* for a
    // block-compressed format, and every entry is exactly one 64 KiB tile.
    //   bits/texel  | 2D (blocks)  | 3D (blocks)
    //   8           | 256 x 256    | 64 x 32 x 32
    //   16          | 256 x 128    | 32 x 32 x 32
    //   32          | 128 x 128    | 32 x 32 x 16
    //   64          | 128 x 64     | 32 x 16 x 16
    //   128         | 64 x 64      | 16 x 16 x 16
    // (8 bpp 3D: 64*32*32 = 65536 bytes, 16 bpp: 32*32*32*2 = 65536, 64 bpp:
    //  32*16*16*8 = 65536, 128 bpp: 16*16*16*16 = 65536.)
    auto shape_for_bits = [bits](uint3 &two_d, uint3 &three_d) noexcept {
        if (bits <= 8u) {
            two_d = uint3{256u, 256u, 1u};
            three_d = uint3{64u, 32u, 32u};
        } else if (bits <= 16u) {
            two_d = uint3{256u, 128u, 1u};
            three_d = uint3{32u, 32u, 32u};
        } else if (bits <= 32u) {
            two_d = uint3{128u, 128u, 1u};
            three_d = uint3{32u, 32u, 16u};
        } else if (bits <= 64u) {
            two_d = uint3{128u, 64u, 1u};
            three_d = uint3{32u, 16u, 16u};
        } else {
            two_d = uint3{64u, 64u, 1u};
            three_d = uint3{16u, 16u, 16u};
        }
    };
    uint3 two_d{};
    uint3 three_d{};
    shape_for_bits(two_d, three_d);
    switch (dimension) {
        case TextureDimension::Tex1D:
            // A 1D tile is one row of `64 KiB / element bytes` texels.
            shape = uint3{65536u / (bits / 8u), 1u, 1u};
            return true;
        case TextureDimension::Tex2D:
        case TextureDimension::Tex2DArray:
        case TextureDimension::Cubemap:
            // `two_d` is expressed in blocks for BC formats; `D3D12_TILE_SHAPE`
            // (and therefore the public tile shape) is expressed in texels, so
            // the planner converts use the block extent here.
            shape = uint3{two_d.x * block, two_d.y * block, two_d.z};
            return true;
        case TextureDimension::Tex3D:
            // See `Tex2D`: the table is a *block* table for BC formats, so the
            // texel shape applies the 4x4 block extent here as well (a BC1 volume
            // tile is 128x64x16 texels = 32x16x16 blocks = 64 KiB).
            shape = uint3{three_d.x * block, three_d.y * block, three_d.z};
            return true;
        default:
            return false;
    }
}

SparseTexture::SparseTexture(
    Device *device,
    uint width,
    uint height,
    GFXFormat format,
    TextureDimension dimension,
    uint depth,
    uint mip,
    bool allowUAV,
    bool allowSimul)
    : TextureBase(device, width, height, format, dimension, depth, mip, GetInitState(), allowUAV) {
    // The proof state is shared with every download proof of this resource: a proof
    // has to survive the destruction of this wrapper (see the header).
    _proof_state = std::make_shared<SparseResidencyProofState>();
    if (format == GFXFormat_BC7_UNorm_SRGB || format == GFXFormat_R8G8B8A8_UNorm_SRGB) {
        this->allowUAV = false;
    }
    auto texDesc = GetResourceDescBase(allowUAV, allowSimul, false, true);
    ThrowIfFailed(device->device->CreateReservedResource(
        &texDesc,
        GetInitState(),
        nullptr,
        IID_PPV_ARGS(resource.GetAddressOf())));
    // Number of subresources: mips x array slices (1 for 3D/1D).
    uint slices = 1u;
    switch (dimension) {
        case TextureDimension::Tex2DArray:
        case TextureDimension::Cubemap: slices = depth; break;
        default: break;
    }
    auto subresource_count = mip * slices;
    if (subresource_count == 0u) { subresource_count = 1u; }
    D3D12_PACKED_MIP_INFO packed_info{};
    D3D12_TILE_SHAPE reported_shape{};
    uint num_tiles = 0u;
    luisa::vector<D3D12_SUBRESOURCE_TILING> tilings(subresource_count);
    auto count = subresource_count;
    device->device->GetResourceTiling(
        resource.Get(),
        &num_tiles,
        &packed_info,
        &reported_shape,
        &count,
        0,
        tilings.data());
    // The standard shape is authoritative from the driver, but it must describe
    // exactly one 64 KiB tile (standard, uncompressed tiling) and it must agree
    // with the documented planner; anything else is an unproven layout.
    auto bits = dx_sparse_format_bits(format);
    if (bits == 0u) [[unlikely]] {
        LUISA_ERROR("Sparse texture format {} has no standard D3D12 tile shape; "
                    "sparse resources of this format are not supported.",
                    static_cast<uint32_t>(format));
    }
    uint3 planned_shape{};
    if (!dx_sparse_texture_tile_shape(dimension, format, planned_shape)) [[unlikely]] {
        LUISA_ERROR("Sparse texture dimension {} has no standard D3D12 tile shape.",
                    static_cast<uint32_t>(dimension));
    }
    auto block = dx_sparse_block_extent(format);
    uint3 api_shape{reported_shape.WidthInTexels,
                    reported_shape.HeightInTexels,
                    reported_shape.DepthInTexels};
    if (api_shape.x == 0u || api_shape.y == 0u || api_shape.z == 0u) [[unlikely]] {
        LUISA_ERROR("GetResourceTiling reported an empty tile shape.");
    }
    // Volume check: a standard tile holds exactly 64 KiB of texel/block data.
    auto blocks_x = api_shape.x / block;
    auto blocks_y = api_shape.y / block;
    uint64_t tile_bytes = static_cast<uint64_t>(blocks_x) *
                          static_cast<uint64_t>(blocks_y) *
                          static_cast<uint64_t>(api_shape.z) * (bits / 8u);
    if (tile_bytes != D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES ||
        api_shape.x % block != 0u || api_shape.y % block != 0u) [[unlikely]] {
        LUISA_ERROR("Sparse texture tile shape ({}, {}, {}) describes {} byte(s) "
                    "instead of the standard {} byte tile.",
                    api_shape.x, api_shape.y, api_shape.z, tile_bytes,
                    uint64_t{D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES});
    }
    if (api_shape.x != planned_shape.x || api_shape.y != planned_shape.y ||
        api_shape.z != planned_shape.z) [[unlikely]] {
        LUISA_ERROR("Sparse texture tile shape ({}, {}, {}) differs from the "
                    "documented standard shape ({}, {}, {}); the resource uses an "
                    "unproven tiling and is rejected.",
                    api_shape.x, api_shape.y, api_shape.z,
                    planned_shape.x, planned_shape.y, planned_shape.z);
    }
    _tile_shape = api_shape;
    tileSize = api_shape;
    _packed_mips = packed_info.NumPackedMips != 0u;
    if (_packed_mips) [[unlikely]] {
        LUISA_ERROR("Sparse texture uses packed mip tails; sparse mappings and "
                    "sparse downloads cannot describe them.");
    }
    _tile_grid.reserve(mip);
    _mapped_words_per_mip = 0u;
    for (uint32_t level = 0u; level < mip; ++level) {
        auto tiling = tilings[level];// slice 0 has the same grid as every slice
        auto grid = uint3{tiling.WidthInTiles, tiling.HeightInTiles, tiling.DepthInTiles};
        if (grid.x == 0u || grid.y == 0u || grid.z == 0u) [[unlikely]] {
            LUISA_ERROR("Sparse texture mip {} reports an empty tile grid "
                        "({}, {}, {}).",
                        level, grid.x, grid.y, grid.z);
        }
        // Cross-check the grid against the reported texel shape (the grid is a
        // count, never a texel shape).  `GetResourceTiling` describes one
        // subresource, so a 2D array/cubemap slice is always one tile deep: the
        // z extent is the mip depth only for a volume texture.
        auto shift = level >= 32u ? 32u : level;
        auto extent = uint3{std::max(1u, width >> shift),
                            std::max(1u, height >> shift),
                            dimension == TextureDimension::Tex3D
                                ? std::max(1u, depth >> shift)
                                : 1u};
        auto expected = uint3{(extent.x + api_shape.x - 1u) / api_shape.x,
                              (extent.y + api_shape.y - 1u) / api_shape.y,
                              (extent.z + api_shape.z - 1u) / api_shape.z};
        if (grid.x != expected.x || grid.y != expected.y ||
            grid.z != expected.z) [[unlikely]] {
            LUISA_ERROR("Sparse texture mip {} tile grid ({}, {}, {}) does not match "
                        "the texel shape ({}, {}, {}) of extent ({}, {}, {}).",
                        level, grid.x, grid.y, grid.z,
                        api_shape.x, api_shape.y, api_shape.z,
                        extent.x, extent.y, extent.z);
        }
        _tile_grid.push_back(grid);
        auto tiles = static_cast<uint64_t>(grid.x) * grid.y * grid.z;
        auto words = (tiles + 63u) / 64u;
        _mapped_words_per_mip = std::max<uint64_t>(_mapped_words_per_mip, words);
    }
    _mapped.assign(_mapped_words_per_mip * _tile_grid.size(), 0u);
}

uint3 SparseTexture::TilingSize() const {
    return _tile_grid.empty() ? uint3{0u} : _tile_grid[0];
}

uint32_t SparseTexture::subresource(uint32_t mip_level, uint32_t slice) const noexcept {
    return mip_level + slice * Mip();
}

size_t SparseTexture::_mip_bit_offset(uint32_t mip) const noexcept {
    return static_cast<size_t>(mip) * _mapped_words_per_mip;
}

bool SparseTexture::_tiles_resident_locked(uint3 tile_offset, uint3 tile_count,
                                           uint32_t mip) const noexcept {
    if (mip >= _tile_grid.size()) { return false; }
    auto grid = _tile_grid[mip];
    if (tile_count.x == 0u || tile_count.y == 0u || tile_count.z == 0u) { return false; }
    if (tile_offset.x >= grid.x || tile_offset.y >= grid.y || tile_offset.z >= grid.z) {
        return false;
    }
    if (tile_count.x > grid.x - tile_offset.x ||
        tile_count.y > grid.y - tile_offset.y ||
        tile_count.z > grid.z - tile_offset.z) {
        return false;
    }
    auto base = _mip_bit_offset(mip);
    for (uint32_t z = 0u; z < tile_count.z; ++z) {
        for (uint32_t y = 0u; y < tile_count.y; ++y) {
            auto row = (static_cast<uint64_t>(tile_offset.z + z) * grid.y +
                        (tile_offset.y + y)) *
                       grid.x;
            for (uint32_t x = 0u; x < tile_count.x; ++x) {
                auto bit = row + tile_offset.x + x;
                auto word = base + static_cast<size_t>(bit >> 6u);
                auto mask = uint64_t{1u} << (bit & 63u);
                if ((_mapped[word] & mask) == 0u) { return false; }
            }
        }
    }
    return true;
}

bool SparseTexture::tiles_resident(uint3 tile_offset, uint3 tile_count,
                                   uint32_t mip) const noexcept {
    std::lock_guard lck{_residency_mtx};
    return _tiles_resident_locked(tile_offset, tile_count, mip);
}

bool SparseTexture::try_acquire_download_proof(uint3 tile_offset,
                                               uint3 tile_count,
                                               uint32_t mip,
                                               std::shared_ptr<SparseResidencyProofState> &state) noexcept {
    std::lock_guard lck{_residency_mtx};
    state.reset();
    if (!_tiles_resident_locked(tile_offset, tile_count, mip)) { return false; }
    if (_proof_state == nullptr) { return false; }
    _proof_state->acquire();
    state = _proof_state;
    return true;
}

void SparseTexture::release_download_proof() noexcept {
    if (_proof_state != nullptr) { _proof_state->release(); }
}

bool SparseTexture::drain_download_proofs_locked(uint32_t timeout_ms) const noexcept {
    if (_proof_state == nullptr) { return true; }
    return _proof_state->drain(timeout_ms);
}

void SparseResidencyProofState::release() const noexcept {
    {
        // The count is updated *under* `mtx`, the mutex the drain waits on: a
        // notification that lands between the drain's predicate re-check and its
        // block is otherwise lost, and the residency update would sleep the whole
        // timeout (and then abort) even though every proof already retired.
        std::lock_guard lck{mtx};
        proofs.fetch_sub(1u, std::memory_order_acq_rel);
    }
    cv.notify_all();
}

bool SparseResidencyProofState::drain(uint32_t timeout_ms) const noexcept {
    if (proofs.load(std::memory_order_acquire) == 0u) { return true; }
    std::unique_lock proof_lck{mtx};
    return cv.wait_for(proof_lck, std::chrono::milliseconds{timeout_ms},
                       [this] {
                           return proofs.load(std::memory_order_acquire) == 0u;
                       });
}

void SparseTexture::begin_mapping_submission() const noexcept {
    _mapping_in_progress.fetch_add(1u, std::memory_order_acq_rel);
}

void SparseTexture::abort_mapping_submission() const noexcept {
    if (_mapping_in_progress.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
        std::lock_guard lck{_mapping_mtx};
    }
    _mapping_cv.notify_all();
}

void SparseTexture::record_mapping_submission(ID3D12Fence *fence,
                                              uint64_t value) const noexcept {
    {
        std::lock_guard lck{_mapping_mtx};
        if (fence != nullptr) {
            // Drop the tokens a fence really completed (a completed value is
            // reachable, so waiting it is a no-op anyway).  The removal sentinel is
            // *not* a completion: such a token stays in the list and is reported as
            // `DeviceRemoved` by `pending_mapping_tokens` instead of being read as
            // "ready".
            auto completed_token = [](SparseMappingToken const &token) noexcept {
                if (token.fence == nullptr) { return true; }
                auto completed = token.fence->GetCompletedValue();
                return completed != std::numeric_limits<uint64_t>::max() &&
                       completed >= token.value;
            };
            _mapping_tokens.erase(
                std::remove_if(_mapping_tokens.begin(), _mapping_tokens.end(),
                               completed_token),
                _mapping_tokens.end());
            // Coalesce only *same-fence* values: the largest value of a fence
            // subsumes every earlier one, so a stream that mapped this resource N
            // times keeps one token.  A token of another fence is an independent
            // counter and must never be merged with this one.
            auto same_fence = [fence](SparseMappingToken const &token) noexcept {
                return token.fence.Get() == fence;
            };
            auto it = std::find_if(_mapping_tokens.begin(), _mapping_tokens.end(),
                                   same_fence);
            if (it != _mapping_tokens.end()) {
                it->value = std::max(it->value, value);
            } else {
                _mapping_tokens.emplace_back(SparseMappingToken{fence, value});
            }
        }
        // The token is visible *before* the in-progress count drops, so a reader
        // that observed "in progress" and waited can never see a mapped bitmap
        // without the token of the submission that mapped it.
        _mapping_in_progress.fetch_sub(1u, std::memory_order_acq_rel);
    }
    _mapping_cv.notify_all();
}

SparseMappingTokenResult SparseTexture::pending_mapping_tokens(
    luisa::vector<SparseMappingToken> &tokens,
    uint32_t timeout_ms) const noexcept {
    tokens.clear();
    std::unique_lock lck{_mapping_mtx};
    // A mapping transaction of this resource is being recorded right now (its
    // bitmap bits are already set, but the token of the submission that applies it
    // does not exist yet).  Waiting here closes that window: the reader either sees
    // the token or fails closed instead of copying a tile whose mapping was never
    // ordered.
    auto drained = _mapping_cv.wait_for(
        lck, std::chrono::milliseconds{timeout_ms}, [this] {
            return _mapping_in_progress.load(std::memory_order_acquire) == 0u;
        });
    if (!drained) { return SparseMappingTokenResult::Timeout; }
    // Snapshot under the lock: the entries are `ComPtr`s, so the fences of the
    // snapshot stay alive for the whole wait even if the submitting stream is
    // destroyed in between.
    for (auto const &token : _mapping_tokens) {
        if (token.fence == nullptr) { continue; }
        if (token.fence->GetCompletedValue() == std::numeric_limits<uint64_t>::max()) {
            return SparseMappingTokenResult::DeviceRemoved;
        }
        tokens.emplace_back(token);
    }
    return SparseMappingTokenResult::Ok;
}

SparseTexture::~SparseTexture() {
    auto &global_heap = *device->global_heap.get();
    for (auto &&i : uavIdcs) {
        global_heap.ReturnIndex(i.second);
    }
    for (auto &&i : srvIdcs) {
        global_heap.ReturnIndex(i.second);
    }
}

D3D12_SHADER_RESOURCE_VIEW_DESC SparseTexture::GetColorSrvDesc(uint mipOffset) const {
    return GetColorSrvDescBase(mipOffset);
}
D3D12_UNORDERED_ACCESS_VIEW_DESC SparseTexture::GetColorUavDesc(uint targetMipLevel) const {
    return GetColorUavDescBase(targetMipLevel);
}
D3D12_RENDER_TARGET_VIEW_DESC SparseTexture::GetRenderTargetDesc(uint mipOffset) const {
    return GetRenderTargetDescBase(mipOffset);
}

uint SparseTexture::GetGlobalSRVIndex(uint mipOffset) const {
    return GetGlobalSRVIndexBase(mipOffset, allocMtx, srvIdcs);
}

uint SparseTexture::GetGlobalUAVIndex(uint mipLevel) const {
    return GetGlobalUAVIndexBase(mipLevel, allocMtx, uavIdcs);
}

void SparseTexture::AllocateTile(uint3 coord, uint3 size, uint mipLevel, uint64 alloc, UpdateTileTracker *tile_tracker) const {

    auto heap = reinterpret_cast<SparseHeap const *>(alloc);
    if (heap->size_bytes < (size.x * size.y * size.z) * D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES) [[unlikely]] {
        LUISA_ERROR("Map size out of range. Required size: {}, heap size: {}", (size.x * size.y * size.z) * D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES, heap->size_bytes);
    }
    if (mipLevel >= _tile_grid.size()) [[unlikely]] {
        LUISA_ERROR("Sparse texture map of mip {} is out of range ({} mip(s)).",
                    mipLevel, _tile_grid.size());
    }
    auto grid = _tile_grid[mipLevel];
    if (coord.x >= grid.x || coord.y >= grid.y || coord.z >= grid.z ||
        size.x == 0u || size.y == 0u || size.z == 0u ||
        size.x > grid.x - coord.x || size.y > grid.y - coord.y ||
        size.z > grid.z - coord.z) [[unlikely]] {
        LUISA_ERROR("Sparse texture map box ({}, {}, {}) + ({}, {}, {}) is out of the "
                    "mip {} tile grid ({}, {}, {}).",
                    coord.x, coord.y, coord.z, size.x, size.y, size.z,
                    mipLevel, grid.x, grid.y, grid.z);
    }
    {
        std::unique_lock lck{_residency_mtx};
        // A residency update of a *disjoint* box is legal while a download of the
        // resource is in flight.  The proof is released only after the GPU
        // consumed the copied tiles, so waiting for the drain here orders this
        // update after the copy instead of aborting the process (and it keeps
        // `_residency_mtx` held, so `try_acquire_download_proof` cannot start a
        // new copy across the update).
        if (!drain_download_proofs_locked(5000u)) [[unlikely]] {
            LUISA_ERROR("Sparse texture residency update on mip {} waited 5s for "
                        "an in-flight sparse download to drain; the download stream "
                        "was never synchronized.",
                        mipLevel);
        }
        auto base = _mip_bit_offset(mipLevel);
        for (uint32_t z = 0u; z < size.z; ++z) {
            for (uint32_t y = 0u; y < size.y; ++y) {
                auto row = (static_cast<uint64_t>(coord.z + z) * grid.y +
                            (coord.y + y)) *
                           grid.x;
                for (uint32_t x = 0u; x < size.x; ++x) {
                    auto bit = row + coord.x + x;
                    _mapped[base + static_cast<size_t>(bit >> 6u)] |=
                        uint64_t{1u} << (bit & 63u);
                }
            }
        }
    }
    _residency_generation.fetch_add(1u, std::memory_order_release);
    D3D12_TILED_RESOURCE_COORDINATE tileCoord{
        .X = coord.x,
        .Y = coord.y,
        .Z = coord.z,
        .Subresource = mipLevel};
    D3D12_TILE_REGION_SIZE tileSize{
        .NumTiles = size.x * size.y * size.z,
        .UseBox = true,
        .Width = size.x,
        .Height = static_cast<uint16_t>(size.y),
        .Depth = static_cast<uint16_t>(size.z)};
    uint rangeTileCount = tileSize.NumTiles;
    uint offsetTile = heap->offset / D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES;
    tile_tracker->record(heap->heap, resource.Get(), tileCoord, tileSize, D3D12_TILE_RANGE_FLAG_NONE, offsetTile, rangeTileCount);
}

void SparseTexture::DeAllocateTile(uint3 coord, uint3 size, uint mipLevel, UpdateTileTracker *tile_tracker) const {

    if (mipLevel >= _tile_grid.size()) [[unlikely]] {
        LUISA_ERROR("Sparse texture unmap of mip {} is out of range ({} mip(s)).",
                    mipLevel, _tile_grid.size());
    }
    auto grid = _tile_grid[mipLevel];
    if (coord.x >= grid.x || coord.y >= grid.y || coord.z >= grid.z ||
        size.x == 0u || size.y == 0u || size.z == 0u ||
        size.x > grid.x - coord.x || size.y > grid.y - coord.y ||
        size.z > grid.z - coord.z) [[unlikely]] {
        LUISA_ERROR("Sparse texture unmap box ({}, {}, {}) + ({}, {}, {}) is out of "
                    "the mip {} tile grid ({}, {}, {}).",
                    coord.x, coord.y, coord.z, size.x, size.y, size.z,
                    mipLevel, grid.x, grid.y, grid.z);
    }
    {
        std::unique_lock lck{_residency_mtx};
        // See `AllocateTile`: a disjoint residency update waits for the in-flight
        // sparse download of this resource to drain instead of aborting.
        if (!drain_download_proofs_locked(5000u)) [[unlikely]] {
            LUISA_ERROR("Sparse texture residency update on mip {} waited 5s for "
                        "an in-flight sparse download to drain; the download stream "
                        "was never synchronized.",
                        mipLevel);
        }
        auto base = _mip_bit_offset(mipLevel);
        for (uint32_t z = 0u; z < size.z; ++z) {
            for (uint32_t y = 0u; y < size.y; ++y) {
                auto row = (static_cast<uint64_t>(coord.z + z) * grid.y +
                            (coord.y + y)) *
                           grid.x;
                for (uint32_t x = 0u; x < size.x; ++x) {
                    auto bit = row + coord.x + x;
                    _mapped[base + static_cast<size_t>(bit >> 6u)] &=
                        ~(uint64_t{1u} << (bit & 63u));
                }
            }
        }
    }
    _residency_generation.fetch_add(1u, std::memory_order_release);
    D3D12_TILED_RESOURCE_COORDINATE tileCoord{
        .X = coord.x,
        .Y = coord.y,
        .Z = coord.z,
        .Subresource = mipLevel};
    D3D12_TILE_REGION_SIZE tileSize{
        .NumTiles = size.x * size.y * size.z,
        .UseBox = true,
        .Width = size.x,
        .Height = static_cast<uint16_t>(size.y),
        .Depth = static_cast<uint16_t>(size.z)};
    tile_tracker->deallocate(resource.Get(), tileCoord, tileSize);
}

}// namespace lc::dx