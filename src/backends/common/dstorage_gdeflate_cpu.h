#pragma once

// ---------------------------------------------------------------------------
// Standard Microsoft DirectStorage GDeflate 1.0 CPU codec
// ---------------------------------------------------------------------------
// Bit-exact, two-way interoperable with the Microsoft DirectStorage codec
// (`DSTORAGE_COMPRESSION_FORMAT_GDEFLATE`, i.e. `IDStorageCompressionCodec`):
//
//   * gdeflate_decompress() accepts anything `IDStorageCompressionCodec::
//     CompressBuffer()` produces and reproduces the original bytes exactly.
//   * gdeflate_compress() produces a stream that `IDStorageCompressionCodec::
//     DecompressBuffer()` *and* the DirectStorage GPU decompressor accept, again
//     reproducing the original bytes exactly.
//
// Wire format (see "GDEFLATE bitstream specification",
// draft-uralsky-gdeflate-00, plus the empirical layout of the DirectStorage
// container):
//
//   container header (8 bytes, little endian)
//     uint8  id            == 4
//     uint8  magic         == 0xfb
//     uint16 num_tiles
//     uint32 bitfield      bits 0..1   tile size selector (1 == 64 KiB, the only
//                                      value DirectStorage emits),
//                          bits 2..19  size of the LAST tile (0 == 65536),
//                          bits 20..31 reserved (0)
//   tile offset table (num_tiles * uint32)
//     [0]              == compressed size of the LAST tile
//     [i] (i >= 1)     == byte offset of tile i, relative to the start of
//                         tile 0's data (i.e. relative to the end of the table)
//   tile data (num_tiles tiles, back to back)
//     each tile is an independent, self-contained GDeflate page of at most
//     64 KiB of uncompressed data.
//
// A GDeflate page is a DEFLATE-compatible bit stream whose variable length codes
// are permuted into 32 parallel sub-streams (one per SIMD lane) and packed into
// 32-bit words.  Word k of the page belongs to whichever lane pulled it during
// the k-th refill of the shared decoder state machine, which is a deterministic
// function of the code sequence (see the .cpp for the exact rules).  The format
// additionally uses the DEFLATE64 extensions: length code 285 carries 16 extra
// bits and encodes a copy of 3..65538 bytes, while distance codes 30 and 31
// carry 14 extra bits and reach 32768..65536 bytes.
// ---------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

#include <luisa/runtime/rhi/dstorage.h>

namespace lc::dstorage_gdeflate {

/// Uncompressed bytes in one GDeflate page.
inline constexpr size_t tile_size = 64u * 1024u;
/// Parallel sub-streams (SIMD lanes) of a GDeflate page.
inline constexpr uint32_t num_lanes = 32u;
/// Smallest valid page: every lane refills once before the first code is decoded.
inline constexpr size_t min_page_bytes = 4u * static_cast<size_t>(num_lanes);

/// Signature of an optional tile-parallel fan-out.  `tile_count` tiles must be
/// processed; calling `body(i)` processes tile `i`.  The backend passes its
/// `CopyWorkerPool` here so a multi-tile page set decompresses on all worker
/// threads with no intermediate copies.
using GDeflateParallelFor =
    std::function<void(uint32_t tile_count, const std::function<void(uint32_t)> &body)>;

/// Upper bound of the compressed size of `uncompressed_size` bytes, including
/// the container header and the tile offset table.
[[nodiscard]] size_t gdeflate_compress_bound(size_t uncompressed_size) noexcept;

/// Parse the container header of `[src, src + src_bytes)`.
/// On success reports the total uncompressed size and the tile count.
/// Returns `false` (never crashes) for a truncated or malformed header.
[[nodiscard]] bool gdeflate_inspect(const void *src, size_t src_bytes,
                                    size_t &uncompressed_size,
                                    uint32_t &num_tiles) noexcept;

/// Compress `[src, src + src_bytes)` into `[dst, dst + dst_capacity)`.
/// `out_size` receives the number of compressed bytes written.
/// Returns `false` (writing nothing meaningful) when `dst_capacity` is too small
/// or an argument is invalid.
///
/// The produced stream uses fixed-Huffman DEFLATE64 blocks (or non-compressed
/// blocks where those are smaller) rather than dynamic Huffman blocks: it is
/// format-complete and interoperable, but the small header savings of a dynamic
/// tree are left on the table.  `quality` selects the LZ77 search effort;
/// `num_threads` is accepted for API symmetry (the codec itself is single
/// threaded - backends parallelise across tiles / across compressors).
[[nodiscard]] bool gdeflate_compress(const void *src, size_t src_bytes,
                                     void *dst, size_t dst_capacity,
                                     size_t &out_size,
                                     luisa::compute::DStorageCompressionQuality quality,
                                     uint32_t num_threads = 0u) noexcept;

/// Decompress `[src, src + src_bytes)` into `[dst, dst + dst_capacity)`.
/// `out_size` receives the number of uncompressed bytes written.
/// Returns `false` for a truncated/corrupted stream or a destination that is too
/// small; never reads or writes out of bounds.
///
/// `parallel_for` may be non-null to fan the per-tile decoding out over worker
/// threads (tiles are fully independent).
[[nodiscard]] bool gdeflate_decompress(const void *src, size_t src_bytes,
                                       void *dst, size_t dst_capacity,
                                       size_t &out_size,
                                       const GDeflateParallelFor *parallel_for = nullptr) noexcept;

/// Reusable LZ77/page-encoder scratch of one compressor.
///
/// `gdeflate_compress()` allocates its token, hash-chain, page-word and page-size
/// scratch on every call.  A backend compressor that claims "repeated
/// `compress()` calls do not allocate" therefore cannot be a thin wrapper around
/// it: this type owns that scratch instead, so once `prepare()` (or a first
/// `compress()`) sized it for the largest input, every later call only clears and
/// re-fills the vectors it already has.
///
/// The instance is exclusively owned and holds no lock: one thread at a time, the
/// caller's destination buffer receives the stream directly (no result vector).
class GDeflateEncoder {
public:
    GDeflateEncoder() noexcept;
    ~GDeflateEncoder() noexcept;
    GDeflateEncoder(GDeflateEncoder const &) = delete;
    GDeflateEncoder &operator=(GDeflateEncoder const &) = delete;
    GDeflateEncoder(GDeflateEncoder &&) = delete;
    GDeflateEncoder &operator=(GDeflateEncoder &&) = delete;

    /// Size the scratch for an input of `input_size` bytes (idempotent, and the
    /// same sizing a `compress_bound(input_size)` caller expects).
    /// Returns false only when `input_size` cannot be represented by the
    /// container (more than `0xFFFF` tiles); nothing is allocated in that case.
    [[nodiscard]] bool prepare(size_t input_size) noexcept;

    /// Compress `[src, src + src_bytes)` into `[dst, dst + dst_capacity)`.
    /// Same contract as `gdeflate_compress()`, but the scratch is the encoder's
    /// own: after a `prepare(src_bytes)` (or a first successful call) no
    /// allocation happens.  `quality` selects the LZ77 search effort.
    [[nodiscard]] bool compress(const void *src, size_t src_bytes,
                                void *dst, size_t dst_capacity,
                                size_t &out_size,
                                luisa::compute::DStorageCompressionQuality quality) noexcept;

    /// Total capacity (in bytes) of the temporary vectors this encoder holds.
    /// Repeated `compress()` calls must not increase it; the host-side codec test
    /// asserts exactly that.
    [[nodiscard]] size_t scratch_capacity_bytes() const noexcept;

    /// Scratch owner (defined in the translation unit).
    struct Impl;
    std::unique_ptr<Impl> _impl;
};

}// namespace lc::dstorage_gdeflate
