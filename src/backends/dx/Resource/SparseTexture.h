#pragma once
#include <Resource/TextureBase.h>
#include <luisa/core/stl/vector.h>
#include <atomic>
#include <condition_variable>
#include <mutex>
namespace lc::dx {

class UpdateTileTracker;

/// Shared residency-proof state of one sparse texture.
///
/// A download proof is taken when the COPY queue starts reading the mapped tiles and
/// released when the GPU consumed the copy.  The state is therefore needed *after*
/// the submission, while the frontend is free to destroy the `SparseImage` (and with
/// it the backend `SparseTexture` wrapper) right after dispatching -- the native
/// `ID3D12Resource` is retained by the publication, but the wrapper is not.  The
/// counter/mutex/condvar hence live in a block owned jointly by the wrapper and by
/// every live proof (`std::shared_ptr`), and a proof never dereferences the wrapper.
struct SparseResidencyProofState {
    mutable std::atomic_uint32_t proofs{0u};
    /// Wakes a residency update that is waiting for the proofs to drain.  The wait
    /// holds the *residency* mutex of the wrapper (which is what makes the drain and
    /// the bitmap update atomic with respect to `try_acquire_download_proof`);
    /// `release` updates the count *under this mutex* before it notifies, so a
    /// notification that lands between the drain's predicate re-check and its block
    /// can never be lost.
    mutable std::mutex mtx;
    mutable std::condition_variable cv;
    void acquire() const noexcept { proofs.fetch_add(1u, std::memory_order_acq_rel); }
    /// Drop one proof and wake a waiting residency update.
    void release() const noexcept;
    [[nodiscard]] uint32_t count() const noexcept {
        return proofs.load(std::memory_order_acquire);
    }
    /// Wait until every proof retired; false when they did not drain in time.
    [[nodiscard]] bool drain(uint32_t timeout_ms) const noexcept;
};

/// One `(fence, value)` pair a submitted `UpdateTileMappings` transaction of a sparse
/// texture is ordered by (see `SparseTexture::record_mapping_submission`).
struct SparseMappingToken {
    ComPtr<ID3D12Fence> fence;
    uint64_t value{0u};
};

/// Result of `SparseTexture::pending_mapping_tokens`.
enum class SparseMappingTokenResult : uint8_t {
    /// `out` holds the tokens every live mapping transaction published (possibly
    /// empty when no mapping of the resource was ever submitted).
    Ok = 0u,
    /// The in-progress window did not close in time: a transaction recorded the
    /// bitmap but never published its token (fail closed).
    Timeout = 1u,
    /// A token reported the D3D12 device-removal sentinel (`UINT64_MAX`); the value
    /// is never a readiness proof.
    DeviceRemoved = 2u,
};

/// PLANNED standard tile shape (in texels, the unit `D3D12_TILE_SHAPE` uses) of
/// the standard D3D12 sparse tiling of `format` for `dimension`.
///
/// This is the one documented planner the sparse download path uses; it never
/// guesses from `D3D12_SUBRESOURCE_TILING::WidthInTiles` (that is a grid count,
/// not a texel shape), and it converts the per-block table of block-compressed
/// formats with the 4x4 block extent.  Returns false for a format/dimension the
/// planner cannot describe; such a resource is not usable for sparse downloads.
[[nodiscard]] bool dx_sparse_texture_tile_shape(
    TextureDimension dimension, GFXFormat format, uint3 &shape) noexcept;

class SparseTexture final : public TextureBase {
private:
    ComPtr<ID3D12Resource> resource;
    mutable vstd::unordered_map<uint, uint> uavIdcs;
    mutable vstd::unordered_map<uint, uint> srvIdcs;
    mutable std::mutex allocMtx;
    uint3 tileSize;
    bool allowUAV;
    /// Standard texel/block shape of one 64 KiB tile, as reported by
    /// `GetResourceTiling` and cross-checked against `dx_sparse_texture_tile_shape`.
    uint3 _tile_shape{uint3{0u}};
    /// Per-mip tile grid (mip level -> tile counts per axis).
    luisa::vector<uint3> _tile_grid;
    /// Per-mip mapped-tile bitmap (one bit per tile, `_mapped_words` words per
    /// mip).  Updated by `AllocateTile` / `DeAllocateTile`, i.e. exactly when the
    /// mapping transaction is recorded, and queried by the download engine before
    /// it encodes a `CopyTiles`.
    mutable luisa::vector<uint64_t> _mapped;
    size_t _mapped_words_per_mip{0u};
    /// True when `GetResourceTiling` reported packed mips: the public tile grid
    /// cannot describe them, so sparse downloads (and the existing sparse paths)
    /// are rejected instead of reading an opaque tail.
    bool _packed_mips{false};
    /// Guards `_mapped` / `_tile_grid` bookkeeping.
    mutable std::mutex _residency_mtx;
    /// Active download proofs: a `CopyTiles` has been encoded but its GPU copy
    /// has not retired.  A residency update waits for them to drain (instead of
    /// aborting the process), and the proof is always acquired *under*
    /// `_residency_mtx` together with the bitmap test, so a checked-and-copied
    /// tile set can never be unmapped underneath the copy.  The state itself is
    /// shared with the proofs, which outlive this wrapper (see
    /// `SparseResidencyProofState`).
    std::shared_ptr<SparseResidencyProofState> _proof_state;
    /// Fence/value tokens of the `UpdateTileMappings` submissions that touched this
    /// resource (recorded at the actual queue submission, see
    /// `LCDevice::update_sparse_resources`).  The download COPY queue waits every
    /// live token before `CopyTiles`, so a map recorded through a stream that the
    /// caller did not synchronize can never be read before the driver applied it.
    /// @details A token is a *pair*, never a value shared by two fences: two streams
    /// have independent counters, so `(fenceB, valueOfA)` names a value fence B only
    /// reaches after many further submissions (i.e. never, for an idle stream).
    /// Values of the same fence are coalesced (the largest one subsumes the earlier
    /// ones), completed values are pruned, and the list is therefore bounded by the
    /// number of streams that mapped this resource and have not reached their token
    /// yet.
    mutable std::mutex _mapping_mtx;
    mutable std::condition_variable _mapping_cv;
    mutable luisa::vector<SparseMappingToken> _mapping_tokens;
    /// Number of mapping transactions of this resource whose residency bits are
    /// already flipped but whose submission token was not recorded yet.  A reader
    /// (sparse download) waits this to reach zero, so it can never observe "mapped"
    /// without the token of the transaction that mapped it.
    mutable std::atomic_uint32_t _mapping_in_progress{0u};
    /// Monotone generation of the residency map (diagnostics/tests).
    mutable std::atomic_uint64_t _residency_generation{0u};

private:
    [[nodiscard]] size_t _mip_bit_offset(uint32_t mip) const noexcept;
    /// Bitmap test; the caller holds `_residency_mtx`.
    [[nodiscard]] bool _tiles_resident_locked(uint3 tile_offset, uint3 tile_count,
                                              uint32_t mip) const noexcept;

public:
    /// Legacy accessor: tile grid of mip 0 (kept for the existing call sites).
    uint3 TilingSize() const;
    [[nodiscard]] uint3 TileShape() const noexcept { return _tile_shape; }
    [[nodiscard]] bool PackedMips() const noexcept { return _packed_mips; }
    [[nodiscard]] uint3 MipTileGrid(uint32_t mip) const noexcept {
        return mip < _tile_grid.size() ? _tile_grid[mip] : uint3{0u};
    }
    /// Whether every tile of the box is currently mapped.  Checked arithmetic;
    /// an out-of-grid box is reported as not resident.
    [[nodiscard]] bool tiles_resident(uint3 tile_offset, uint3 tile_count,
                                      uint32_t mip) const noexcept;
    /// Atomically test the mapped-tile bitmap and, when every tile is resident,
    /// take one download proof.  The bitmap test and the proof acquisition
    /// happen under `_residency_mtx`, so a concurrent residency update either
    /// waits for the proof or is already visible to this test.  `state` receives the
    /// shared proof state the caller has to keep until the GPU consumed the copy
    /// (it is valid even after this wrapper is destroyed).
    [[nodiscard]] bool try_acquire_download_proof(
        uint3 tile_offset, uint3 tile_count, uint32_t mip,
        std::shared_ptr<SparseResidencyProofState> &state) noexcept;
    /// The state a download proof has to retain (never a `SparseTexture *`).
    [[nodiscard]] std::shared_ptr<SparseResidencyProofState> proof_state() const noexcept {
        return _proof_state;
    }
    /// Take/release one download proof (see `_proof_state`).
    void acquire_download_proof() noexcept {
        if (_proof_state != nullptr) { _proof_state->acquire(); }
    }
    void release_download_proof() noexcept;
    [[nodiscard]] uint32_t download_proofs() const noexcept {
        return _proof_state != nullptr ? _proof_state->count() : 0u;
    }
    /// Wait until every download proof retired.  Called by map/unmap *while
    /// holding* `_residency_mtx`; a disjoint residency update is therefore
    /// ordered after the in-flight `CopyTiles` instead of aborting the process.
    /// Returns false when the proofs did not drain within `timeout_ms`.
    [[nodiscard]] bool drain_download_proofs_locked(uint32_t timeout_ms) const noexcept;
    /// Announce that a mapping transaction of this resource is being recorded (its
    /// residency bits are about to flip) but its submission token does not exist
    /// yet.  Balanced by `record_mapping_submission` / `abort_mapping_submission`.
    void begin_mapping_submission() const noexcept;
    /// Drop an announced transaction that was never submitted (error path).
    void abort_mapping_submission() const noexcept;
    /// Record the fence/value of the `UpdateTileMappings` submission that
    /// applied the change just recorded on this resource (and close the
    /// in-progress window).  Values of the *same* fence coalesce; a token of a
    /// different fence is kept as its own pair.
    void record_mapping_submission(ID3D12Fence *fence, uint64_t value) const noexcept;
    [[nodiscard]] bool mapping_in_progress() const noexcept {
        return _mapping_in_progress.load(std::memory_order_acquire) != 0u;
    }
    /// Snapshot every live `(fence, value)` token the download COPY queue has to
    /// wait before reading this resource.  Waits (bounded) until a mapping
    /// transaction that is currently being recorded published its token.  Pruning
    /// only drops tokens a fence really completed (never the removal sentinel, which
    /// is reported as `DeviceRemoved`).
    [[nodiscard]] SparseMappingTokenResult pending_mapping_tokens(
        luisa::vector<SparseMappingToken> &tokens,
        uint32_t timeout_ms = 5000u) const noexcept;
    [[nodiscard]] uint64_t residency_generation() const noexcept {
        return _residency_generation.load(std::memory_order_acquire);
    }
    /// Exact subresource index of (`mip_level`, array `slice`) — D3D12 orders
    /// subresources mip-major.
    [[nodiscard]] uint32_t subresource(uint32_t mip_level, uint32_t slice = 0u) const noexcept;
    SparseTexture(
        Device *device,
        uint width,
        uint height,
        GFXFormat format,
        TextureDimension dimension,
        uint depth,
        uint mip,
        bool allowUav,
        bool allowSimul);
    ~SparseTexture();
    ID3D12Resource *GetResource() const override {
        return resource.Get();
    }
    D3D12_RESOURCE_STATES GetInitState() const override {
        return D3D12_RESOURCE_STATE_COMMON;
    }
    Tag get_tag() const override { return Tag::SparseTexture; }
    D3D12_UNORDERED_ACCESS_VIEW_DESC GetColorUavDesc(uint targetMipLevel) const override;
    D3D12_RENDER_TARGET_VIEW_DESC GetRenderTargetDesc(uint mipOffset) const override;
    uint GetGlobalSRVIndex(uint mipOffset = 0) const override;
    D3D12_SHADER_RESOURCE_VIEW_DESC GetColorSrvDesc(uint mipOffset = 0) const override;
    uint GetGlobalUAVIndex(uint mipLevel) const override;
    void AllocateTile(uint3 coord, uint3 size, uint mipLevel, uint64 alloc, UpdateTileTracker *tile_tracker) const;
    void DeAllocateTile(uint3 coord, uint3 size, uint mipLevel, UpdateTileTracker *tile_tracker) const;
    bool AllowSimulAccess() const override { return true; }
};
}// namespace lc::dx