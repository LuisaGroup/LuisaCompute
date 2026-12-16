// Host-only unit test for the shared CPU GDeflate 1.0 codec
// (`src/backends/common/dstorage_gdeflate_cpu.{h,cpp}`).
//
// Verifies:
//  - checked tile-count / bound / offset arithmetic (overflow fails closed);
//  - round-trip compression, header inspection and decompression across edge
//    sizes (1 B .. multi-tile), compressible/incompressible payloads, all
//    quality levels, unaligned input pointers and tile-parallel fan-out;
//  - `GDeflateEncoder` reusable workspace: after `prepare(max_bytes)`, repeated
//    `compress()` calls across worst-case incompressible and compressible
//    payloads never grow `scratch_capacity_bytes()`;
//  - fail-closed rejection of truncated, malformed and corrupt streams.
//
// No GPU, no driver, no backend module and no OS file are required.

#include "ut/ut.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "dstorage_gdeflate_cpu.h"

using namespace boost::ut;
using namespace boost::ut::literals;
using namespace lc::dstorage_gdeflate;
using luisa::compute::DStorageCompressionQuality;

namespace {

[[nodiscard]] std::vector<uint8_t> make_incompressible(size_t n, uint32_t seed = 0x12345678u) {
    std::vector<uint8_t> out(n);
    uint64_t state = seed | 1ull;
    for (size_t i = 0u; i < n; i++) {
        // xorshift64* produces high-entropy bytes that force the stored fallback.
        state ^= state >> 12u;
        state ^= state << 25u;
        state ^= state >> 27u;
        out[i] = static_cast<uint8_t>((state * 0x2545F4914F6CDD1Dull) >> 56u);
    }
    return out;
}

[[nodiscard]] std::vector<uint8_t> make_compressible(size_t n) {
    std::vector<uint8_t> out(n);
    for (size_t i = 0u; i < n; i++) {
        out[i] = static_cast<uint8_t>((i / 7u) % 29u + ((i & 0x3fu) < 16u ? 0u : 128u));
    }
    return out;
}

void check_roundtrip(const std::vector<uint8_t> &input,
                     DStorageCompressionQuality quality,
                     bool unaligned_compressed = false,
                     bool use_parallel_for = false) {
    auto bound = gdeflate_compress_bound(input.size());
    expect(bound >= input.size());
    std::vector<uint8_t> compressed(bound + 8u, 0xCCu);
    size_t comp_size = 0u;
    expect(gdeflate_compress(input.data(), input.size(),
                             compressed.data(), bound, comp_size, quality));
    expect(comp_size > 0u && comp_size <= bound);

    // Optional unaligned offset (+1 byte) to exercise the unaligned page path.
    size_t const shift = unaligned_compressed ? 1u : 0u;
    if (shift != 0u) {
        std::memmove(compressed.data() + shift, compressed.data(), comp_size);
    }
    const uint8_t *comp_ptr = compressed.data() + shift;

    size_t inspected_size = 0u;
    uint32_t inspected_tiles = 0u;
    expect(gdeflate_inspect(comp_ptr, comp_size, inspected_size, inspected_tiles));
    expect(inspected_size == input.size());
    auto expected_tiles = static_cast<uint32_t>(1u + (input.size() - 1u) / tile_size);
    expect(inspected_tiles == expected_tiles);

    std::vector<uint8_t> decoded(input.size(), 0x5Au);
    size_t dec_size = 0u;
    GDeflateParallelFor pf = [](uint32_t count, const std::function<void(uint32_t)> &body) {
        // Reverse order proves tile independence.
        for (uint32_t i = count; i-- > 0u;) { body(i); }
    };
    expect(gdeflate_decompress(comp_ptr, comp_size, decoded.data(), decoded.size(),
                               dec_size, use_parallel_for ? &pf : nullptr));
    expect(dec_size == input.size());
    expect(std::memcmp(decoded.data(), input.data(), input.size()) == 0);
}

}// namespace

int main() {
    "compress_bound_checked_arithmetic"_test = [] {
        expect(gdeflate_compress_bound(0u) == 12u);
        expect(gdeflate_compress_bound(1u) > 1u);
        expect(gdeflate_compress_bound(tile_size) > tile_size);
        expect(gdeflate_compress_bound(tile_size + 1u) > tile_size + 1u);
        // Max valid container: 0xFFFF tiles of 64 KiB each.
        constexpr size_t max_valid = tile_size * 0xFFFFull;
        expect(gdeflate_compress_bound(max_valid) > max_valid);
        // Exceeding 0xFFFF tiles or SIZE_MAX must fail closed with 0 (never wrap).
        expect(gdeflate_compress_bound(max_valid + 1u) == 0u);
        expect(gdeflate_compress_bound(std::numeric_limits<size_t>::max()) == 0u);
        expect(gdeflate_compress_bound(std::numeric_limits<size_t>::max() - 10u) == 0u);
    };

    "roundtrip_sizes_and_qualities"_test = [] {
        const size_t sizes[] = {
            1u, 17u, 4096u, tile_size - 1u, tile_size, tile_size + 1u,
            tile_size * 3u, tile_size * 4u + 137u};
        const DStorageCompressionQuality qualities[] = {
            DStorageCompressionQuality::Fastest,
            DStorageCompressionQuality::Default,
            DStorageCompressionQuality::Best};
        for (auto sz : sizes) {
            auto comp_data = make_compressible(sz);
            auto rand_data = make_incompressible(sz, static_cast<uint32_t>(sz * 31u + 7u));
            for (auto q : qualities) {
                check_roundtrip(comp_data, q, false, sz > tile_size);
                check_roundtrip(rand_data, q, sz == tile_size + 1u, sz > tile_size);
            }
        }
        // All-zero input exercises long RLE matches and DEFLATE64 length 285.
        std::vector<uint8_t> zeros(tile_size * 2u + 33u, 0u);
        check_roundtrip(zeros, DStorageCompressionQuality::Best, true, true);
    };

    "reusable_encoder_zero_scratch_growth"_test = [] {
        GDeflateEncoder encoder;
        expect(!encoder.prepare(0u));
        expect(!encoder.prepare(tile_size * 0x10000ull));
        expect(!encoder.prepare(std::numeric_limits<size_t>::max()));

        constexpr size_t kMaxInput = tile_size * 4u;
        expect(encoder.prepare(kMaxInput));
        auto const cap_after_prepare = encoder.scratch_capacity_bytes();
        expect(cap_after_prepare > 0u);

        auto bound = gdeflate_compress_bound(kMaxInput);
        std::vector<uint8_t> dst(bound);
        std::vector<uint8_t> decoded(kMaxInput);

        const std::vector<std::vector<uint8_t>> inputs = {
            make_incompressible(kMaxInput, 0x1111u),
            make_compressible(kMaxInput),
            make_incompressible(tile_size, 0x2222u),
            std::vector<uint8_t>(tile_size * 3u + 19u, 0xABu),
            make_incompressible(1u, 0x3333u),
            make_incompressible(kMaxInput, 0x4444u)};
        const DStorageCompressionQuality qualities[] = {
            DStorageCompressionQuality::Fastest,
            DStorageCompressionQuality::Default,
            DStorageCompressionQuality::Best};

        for (auto const &in : inputs) {
            for (auto q : qualities) {
                size_t out_size = 0u;
                expect(encoder.compress(in.data(), in.size(), dst.data(), dst.size(), out_size, q));
                expect(out_size > 0u && out_size <= dst.size());
                // Scratch capacity must stay completely unchanged after prepare().
                expect(encoder.scratch_capacity_bytes() == cap_after_prepare);

                size_t dec_size = 0u;
                expect(gdeflate_decompress(dst.data(), out_size, decoded.data(), in.size(), dec_size));
                expect(dec_size == in.size());
                expect(std::memcmp(decoded.data(), in.data(), in.size()) == 0);
            }
        }
    };

    "malformed_and_boundary_rejections"_test = [] {
        uint8_t dummy[64]{};
        size_t out_size = 999u;
        uint32_t tiles = 999u;

        // Invalid compress arguments.
        expect(!gdeflate_compress(nullptr, 16u, dummy, sizeof(dummy), out_size,
                                  DStorageCompressionQuality::Default));
        expect(!gdeflate_compress(dummy, 0u, dummy, sizeof(dummy), out_size,
                                  DStorageCompressionQuality::Default));
        expect(!gdeflate_compress(dummy, 16u, nullptr, sizeof(dummy), out_size,
                                  DStorageCompressionQuality::Default));
        expect(!gdeflate_compress(dummy, 16u, dummy, 4u, out_size,
                                  DStorageCompressionQuality::Default));

        // Truncated / malformed container headers.
        for (size_t len = 0u; len < 12u; len++) {
            expect(!gdeflate_inspect(dummy, len, out_size, tiles));
            expect(!gdeflate_decompress(dummy, len, dummy, sizeof(dummy), out_size));
        }

        // Valid compressed stream, then systematically corrupted.
        auto payload = make_compressible(tile_size + 512u);
        auto bound = gdeflate_compress_bound(payload.size());
        std::vector<uint8_t> comp(bound);
        size_t comp_size = 0u;
        expect(gdeflate_compress(payload.data(), payload.size(), comp.data(), comp.size(),
                                 comp_size, DStorageCompressionQuality::Default));

        // Output buffer too small.
        std::vector<uint8_t> small_out(payload.size() - 1u);
        expect(!gdeflate_decompress(comp.data(), comp_size, small_out.data(), small_out.size(),
                                    out_size));

        // Truncated stream.
        std::vector<uint8_t> full_out(payload.size());
        expect(!gdeflate_decompress(comp.data(), comp_size - 4u, full_out.data(), full_out.size(),
                                    out_size));

        // Wrong container magic.
        auto bad_magic = comp;
        bad_magic[0] ^= 0xFFu;
        expect(!gdeflate_inspect(bad_magic.data(), comp_size, out_size, tiles));
        expect(!gdeflate_decompress(bad_magic.data(), comp_size, full_out.data(), full_out.size(),
                                    out_size));

        // Zero tiles.
        auto zero_tiles = comp;
        zero_tiles[2] = 0u;
        zero_tiles[3] = 0u;
        expect(!gdeflate_inspect(zero_tiles.data(), comp_size, out_size, tiles));

        // Corrupt tile offset pointing past end of stream.
        auto bad_offset = comp;
        bad_offset[12] = 0xFFu;
        bad_offset[13] = 0xFFu;
        bad_offset[14] = 0xFFu;
        bad_offset[15] = 0x7Fu;
        expect(!gdeflate_decompress(bad_offset.data(), comp_size, full_out.data(), full_out.size(),
                                    out_size));
    };

    return 0;
}
