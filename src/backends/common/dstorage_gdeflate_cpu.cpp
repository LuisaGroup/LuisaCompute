#include "dstorage_gdeflate_cpu.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <vector>

#include <luisa/runtime/rhi/dstorage_command.h>
#include <luisa/runtime/rhi/dstorage_write_plan.h>

namespace lc::dstorage_gdeflate {

namespace {

// ---------------------------------------------------------------------------
// Wire-format constants
// ---------------------------------------------------------------------------

constexpr uint8_t container_id = 4u;
constexpr uint8_t container_magic = 0xfb;
constexpr size_t container_header_bytes = 8u;
/// `bitfield` bits 0..1 select the page size.  DirectStorage only ever emits 1,
/// which is the 64 KiB page size (empirically: even a 1-byte payload uses it).
constexpr uint32_t tile_size_idx_64k = 1u;
constexpr uint32_t bitfield_tile_size_mask = 0x3u;
constexpr uint32_t bitfield_last_tile_shift = 2u;
constexpr uint32_t bitfield_last_tile_mask = 0x3FFFFu;

constexpr uint32_t max_code_bits = 15u;
constexpr uint32_t end_of_block = 256u;
/// A non-compressed block header carries a 16-bit length.
constexpr uint32_t stored_block_max = 65535u;

constexpr uint32_t lane_count = num_lanes;
constexpr uint32_t lane_bits = 32u;// width of a lane's refill word
static_assert(lane_count == 32u);
static_assert(tile_size == 64u * 1024u);

/// DEFLATE64 length table, indexed by `symbol - 256`.  Code 285 (index 29) is
/// repurposed by GDeflate to mean "3..65538 bytes, 16 explicit extra bits",
/// and index 0 (the end-of-block symbol) carries no extra bits.
constexpr uint32_t base_length[31] = {
    0u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u,
    13u, 15u, 17u, 19u, 23u, 27u, 31u, 35u, 43u, 51u,
    59u, 67u, 83u, 99u, 115u, 131u, 163u, 195u, 227u, 3u, 0u};
constexpr uint32_t extra_length[31] = {
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u,
    1u, 1u, 1u, 2u, 2u, 2u, 2u, 3u, 3u, 3u,
    3u, 4u, 4u, 4u, 4u, 5u, 5u, 5u, 5u, 16u, 0u};

/// DEFLATE64 distance table, indexed by symbol.  Symbols 30 and 31 are the
/// GDeflate extensions (32769..49152 / 49153..65536).
constexpr uint32_t base_distance[32] = {
    1u, 2u, 3u, 4u, 5u, 7u, 9u, 13u, 17u, 25u,
    33u, 49u, 65u, 97u, 129u, 193u, 257u, 385u, 513u, 769u,
    1025u, 1537u, 2049u, 3073u, 4097u, 6145u, 8193u, 12289u, 16385u, 24577u,
    32769u, 49153u};
constexpr uint32_t extra_distance[32] = {
    0u, 0u, 0u, 0u, 1u, 1u, 2u, 2u, 3u, 3u,
    4u, 4u, 5u, 5u, 6u, 6u, 7u, 7u, 8u, 8u,
    9u, 9u, 10u, 10u, 11u, 11u, 12u, 12u, 13u, 13u,
    14u, 14u};

/// Code-length alphabet transmission order (RFC 1951 3.2.7).
constexpr uint8_t code_length_order[19] = {
    16u, 17u, 18u, 0u, 8u, 7u, 9u, 6u, 10u, 5u,
    11u, 4u, 12u, 3u, 13u, 2u, 14u, 1u, 15u};

/// Repeat counts of the code-length alphabet: `symbol -> {base, extra bits}`.
constexpr uint32_t code_length_repeat_base[4] = {1u, 3u, 3u, 11u};
constexpr uint32_t code_length_repeat_extra[4] = {0u, 2u, 3u, 7u};

[[nodiscard]] constexpr uint32_t bit_mask(uint32_t n) noexcept {
    return n >= 32u ? 0xFFFFFFFFu : ((1u << n) - 1u);
}

// ---------------------------------------------------------------------------
// Canonical Huffman decoding table
// ---------------------------------------------------------------------------

struct Huffman {
    uint16_t count[max_code_bits + 1u]{};
    uint16_t symbol[288]{};
};

[[nodiscard]] bool huffman_build(Huffman &h, const uint8_t *lengths, uint32_t n) noexcept {
    for (auto i = 0u; i <= max_code_bits; i++) { h.count[i] = 0u; }
    for (auto i = 0u; i < n; i++) {
        if (lengths[i] > max_code_bits) { return false; }
        h.count[lengths[i]]++;
    }
    if (h.count[0] == n) { return true; }// unused tree
    auto left = 1;
    for (auto len = 1u; len <= max_code_bits; len++) {
        left <<= 1;
        left -= static_cast<int>(h.count[len]);
        if (left < 0) { return false; }// over-subscribed
    }
    uint16_t offsets[max_code_bits + 1u]{};
    for (auto len = 1u; len < max_code_bits; len++) {
        offsets[len + 1u] = static_cast<uint16_t>(offsets[len] + h.count[len]);
    }
    for (auto s = 0u; s < n; s++) {
        if (lengths[s] != 0u) {
            h.symbol[offsets[lengths[s]]++] = static_cast<uint16_t>(s);
        }
    }
    return true;
}

[[nodiscard]] bool huffman_build_fixed(Huffman &literal_length, Huffman &distance) noexcept {
    uint8_t lengths[288];
    for (auto i = 0u; i < 144u; i++) { lengths[i] = 8u; }
    for (auto i = 144u; i < 256u; i++) { lengths[i] = 9u; }
    for (auto i = 256u; i < 280u; i++) { lengths[i] = 7u; }
    for (auto i = 280u; i < 288u; i++) { lengths[i] = 8u; }
    if (!huffman_build(literal_length, lengths, 288u)) { return false; }
    uint8_t dist_lengths[32];
    for (auto i = 0u; i < 32u; i++) { dist_lengths[i] = 5u; }
    return huffman_build(distance, dist_lengths, 32u);
}

// ---------------------------------------------------------------------------
// Page decoder
// ---------------------------------------------------------------------------
//
// The page is decoded by 32 "lanes" that advance in lock step.  Every decode
// step is a *round*: each lane inspects (and then consumes) a variable number of
// bits from its own 32-bit look-ahead buffer, and the lanes that dropped below
// 32 bits afterwards refill from the shared word stream, in ascending lane
// order.  That refill order is the only thing that defines where a lane's
// sub-stream lives inside the page, so it must be reproduced exactly (see
// GDeflate.hlsl, `BitReader::refill`).

class PageDecoder {

private:
    const uint32_t *_words{nullptr};
    size_t _word_count{0u};
    size_t _next_word{0u};
    uint64_t _buf[lane_count]{};
    uint32_t _cnt[lane_count]{};
    uint8_t *_out{nullptr};
    size_t _out_capacity{0u};
    size_t _out_pos{0u};
    bool _error{false};
    // Per-round bookkeeping.
    uint32_t _eat_bits[lane_count]{};
    bool _active[lane_count]{};

private:
    [[nodiscard]] bool _check(bool ok) noexcept {
        if (!ok) { _error = true; }
        return ok && !_error;
    }

    /// Consume `bits` bits from `lane` at the end of the current round.
    void _eat(uint32_t lane, uint32_t bits) noexcept {
        _active[lane] = true;
        _eat_bits[lane] += bits;
    }

    /// Apply the round: every participating lane shifts out what it consumed and
    /// then refills once if its look-ahead dropped below one full word.  A lane
    /// that is past the end of the block (or past the end of the page) never
    /// participates, which is why idle lanes keep their buffer untouched.
    void _end_round() noexcept {
        for (auto l = 0u; l < lane_count; l++) {
            if (_active[l] && _eat_bits[l] != 0u) {
                if (_cnt[l] < _eat_bits[l]) {// corrupt page
                    _error = true;
                    _eat_bits[l] = _cnt[l];
                }
                _buf[l] >>= (_eat_bits[l] & 63u);
                _cnt[l] -= _eat_bits[l];
            }
        }
        for (auto l = 0u; l < lane_count; l++) {
            if (_active[l] && _cnt[l] < lane_bits) {
                // A refill past the end of the page yields zero bits; the
                // reference decoder reads whatever follows the page and simply
                // never consumes those bits.
                auto word = _next_word < _word_count ? _words[_next_word] : 0u;
                _next_word++;
                _buf[l] |= static_cast<uint64_t>(word) << _cnt[l];
                _cnt[l] += lane_bits;
            }
            _eat_bits[l] = 0u;
            _active[l] = false;
        }
    }

    /// Canonical Huffman decode from `lane`'s look-ahead, without consuming.
    [[nodiscard]] uint32_t _decode(const Huffman &h, uint32_t lane, uint32_t &len) noexcept {
        auto bits = _buf[lane];
        int code = 0;
        int first = 0;
        int index = 0;
        for (auto l = 1u; l <= max_code_bits; l++) {
            code |= static_cast<int>(bits & 1ull);
            bits >>= 1u;
            auto count = static_cast<int>(h.count[l]);
            if (code - first < count) {
                len = l;
                return h.symbol[index + (code - first)];
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        // No code matched.  The reference decoder simply reads garbage here (the
        // lanes that hit this are always past the end-of-block marker or read
        // from an unused tree, so their symbols are never consumed); consume the
        // maximum code width so a malformed page still terminates.
        len = max_code_bits;
        return 0u;
    }

    /// Extra bits that follow a `len`-bit code in `lane`'s look-ahead.
    [[nodiscard]] uint32_t _extra(uint32_t lane, uint32_t len, uint32_t bits) const noexcept {
        if (bits == 0u) { return 0u; }
        return static_cast<uint32_t>((_buf[lane] >> len) & bit_mask(bits));
    }

    struct Translated {
        uint32_t value;
        uint32_t bits;
    };

    /// Translate a decoded symbol into its value (GDeflate.hlsl `TranslateSymbol`).
    [[nodiscard]] Translated _translate(uint32_t lane, uint32_t symbol,
                                        uint32_t len, bool is_distance) const noexcept {
        auto base = 0u;
        auto extra = 0u;
        if (is_distance) {
            if (symbol < 32u) {
                base = base_distance[symbol];
                extra = extra_distance[symbol];
            }
        } else if (symbol >= end_of_block) {
            auto index = symbol - end_of_block;
            if (index < 31u) {
                base = base_length[index];
                extra = extra_length[index];
            }
        } else {
            base = 1u;// literals carry no extra bits
        }
        return Translated{base + _extra(lane, len, extra), len + extra};
    }

    [[nodiscard]] bool _write_output(size_t begin, const uint32_t *offset,
                                     const uint32_t *dist, const uint32_t *length,
                                     const uint32_t *byte, const bool *iscopy) noexcept {
        auto total = static_cast<size_t>(offset[lane_count - 1u]) +
                     static_cast<size_t>(length[lane_count - 1u]);
        if (begin > _out_capacity || total > _out_capacity - begin) {
            _error = true;
            return false;
        }
        // Literals first, exactly like the reference: every lane writes its byte
        // at `dst + offset[lane]`.
        for (auto l = 0u; l < lane_count; l++) {
            if (!iscopy[l] && length[l] != 0u) {
                _out[begin + offset[l]] = static_cast<uint8_t>(byte[l]);
            }
        }
        // Then the copies, in ascending lane order: a later copy may consume
        // bytes produced by an earlier one, so the order is part of the format.
        for (auto l = 0u; l < lane_count; l++) {
            if (!iscopy[l]) { continue; }
            auto len = length[l];
            if (len == 0u) { continue; }
            auto out = begin + static_cast<size_t>(offset[l]);
            auto distance = static_cast<size_t>(dist[l]);
            if (distance == 0u || distance > out || out + len > _out_capacity) {
                _error = true;
                return false;
            }
            auto src = _out + (out - distance);
            auto dst = _out + out;
            if (distance >= len) {
                std::memcpy(dst, src, len);
            } else {// overlapping copy repeats the `distance`-byte pattern
                for (auto i = 0u; i < len; i++) { dst[i] = src[i % distance]; }
            }
        }
        return true;
    }

    [[nodiscard]] bool _decode_stored_block() noexcept {
        auto length = static_cast<uint32_t>(_buf[0] & 0xFFFFu);
        _eat(0u, 16u);
        _end_round();
        if (_error) { return false; }
        auto full_rounds = length / lane_count;
        auto remainder = length % lane_count;
        uint8_t bytes[lane_count];
        for (auto r = 0u; r < full_rounds; r++) {
            for (auto l = 0u; l < lane_count; l++) {
                bytes[l] = static_cast<uint8_t>(_buf[l] & 0xFFu);
                _eat(l, 8u);
            }
            _end_round();
            if (_error) { return false; }
            for (auto l = 0u; l < lane_count; l++) {
                if (_out_pos >= _out_capacity) { return _check(false); }
                _out[_out_pos++] = bytes[l];
            }
        }
        if (remainder != 0u) {
            for (auto l = 0u; l < remainder; l++) {
                bytes[l] = static_cast<uint8_t>(_buf[l] & 0xFFu);
                _eat(l, 8u);
            }
            _end_round();
            if (_error) { return false; }
            for (auto l = 0u; l < remainder; l++) {
                if (_out_pos >= _out_capacity) { return _check(false); }
                _out[_out_pos++] = bytes[l];
            }
        }
        return true;
    }

    /// Expand the code-length alphabet into `lengths[0 .. hlit + hdist)`
    /// (GDeflate.hlsl `UnpackCodeLengths`).
    [[nodiscard]] bool _unpack_code_lengths(uint32_t hlit, uint32_t hdist,
                                            uint32_t hclen, uint8_t *lengths) noexcept {
        uint8_t raw[19]{};
        for (auto l = 0u; l < hclen; l++) {
            raw[l] = static_cast<uint8_t>(_extra(l, 0u, 3u));
            _eat(l, 3u);
        }
        _end_round();
        if (_error) { return false; }
        uint8_t code_length_lengths[19]{};
        for (auto l = 0u; l < 19u; l++) {
            code_length_lengths[code_length_order[l]] = raw[l];
        }
        Huffman code_length;
        if (!huffman_build(code_length, code_length_lengths, 19u)) { return _check(false); }
        if (code_length.count[0] == 19u) { return _check(false); }// no code-length codes

        auto count = hlit + hdist;
        auto base_offset = 0u;
        auto last_length = 0u;
        auto have_last = false;
        do {
            uint32_t symbol[lane_count];
            uint32_t len[lane_count];
            uint32_t repeat[lane_count];
            for (auto l = 0u; l < lane_count; l++) {
                symbol[l] = _decode(code_length, l, len[l]);
                if (_error) { return false; }
            }
            uint32_t consume[lane_count];
            for (auto l = 0u; l < lane_count; l++) {
                auto s = symbol[l];
                auto index = s <= 15u ? 0u : (s - 15u);
                if (index > 3u) { return _check(false); }
                repeat[l] = code_length_repeat_base[index] +
                            _extra(l, len[l], code_length_repeat_extra[index]);
                consume[l] = len[l] + code_length_repeat_extra[index];
            }
            // `symbol == 16` repeats the length of the nearest lower lane that
            // emitted anything else; zeros come from `17`/`18` by the same rule.
            uint32_t value[lane_count];
            for (auto l = 0u; l < lane_count; l++) {
                value[l] = symbol[l] > 16u ? 0u : symbol[l];
            }
            for (auto l = 0u; l < lane_count; l++) {
                if (symbol[l] == 16u) {
                    auto found = false;
                    for (auto k = l; k-- > 0u;) {
                        if (symbol[k] != 16u) {
                            value[l] = value[k];
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        if (!have_last) { return _check(false); }
                        value[l] = last_length;
                    }
                }
            }
            uint32_t start[lane_count];
            auto total = 0u;
            for (auto l = 0u; l < lane_count; l++) {
                start[l] = total;
                total += repeat[l];
            }
            for (auto l = 0u; l < lane_count; l++) {
                auto from = base_offset + start[l];
                if (from < count && value[l] != 0u) {
                    if (value[l] > max_code_bits) { return _check(false); }
                    auto end = std::min(from + repeat[l], count);
                    for (auto i = from; i < end; i++) { lengths[i] = static_cast<uint8_t>(value[l]); }
                }
            }
            for (auto l = 0u; l < lane_count; l++) {
                if (base_offset + start[l] < count) { _eat(l, consume[l]); }
            }
            base_offset += total;
            last_length = value[lane_count - 1u];
            have_last = true;
            _end_round();
            if (_error) { return false; }
        } while (base_offset < count);
        return true;
    }

    [[nodiscard]] bool _decode_compressed_block(const Huffman &literal_length,
                                                const Huffman &distance) noexcept {
        uint32_t symbol[lane_count];
        uint32_t len[lane_count];
        uint32_t value[lane_count];
        uint32_t length[lane_count];
        uint32_t offset[lane_count];
        uint32_t byte[lane_count];
        bool iscopy[lane_count];
        bool oob[lane_count];
        uint32_t eob = 0u;
        auto dst = _out_pos;

        // Round 0: every lane decodes one literal/length symbol.
        for (auto l = 0u; l < lane_count; l++) {
            symbol[l] = _decode(literal_length, l, len[l]);
            if (_error) { return false; }
        }
        for (auto l = 0u; l < lane_count; l++) {
            if (symbol[l] == end_of_block) { eob |= 1u << l; }
        }
        for (auto l = 0u; l < lane_count; l++) {
            oob[l] = (eob & ((1u << l) - 1u)) != 0u;
        }
        for (auto l = 0u; l < lane_count; l++) {
            auto translated = _translate(l, symbol[l], len[l], false);
            value[l] = translated.value;
            if (!oob[l]) { _eat(l, translated.bits); }
        }
        _end_round();
        if (_error) { return false; }
        for (auto l = 0u; l < lane_count; l++) {
            length[l] = oob[l] ? 0u : value[l];
        }
        {
            auto sum = 0u;
            for (auto l = 0u; l < lane_count; l++) {
                offset[l] = sum;
                sum += length[l];
            }
        }
        for (auto l = 0u; l < lane_count; l++) {
            iscopy[l] = symbol[l] > end_of_block;
            byte[l] = symbol[l];
        }

        while (eob == 0u) {
            for (auto l = 0u; l < lane_count; l++) {
                symbol[l] = _decode(iscopy[l] ? distance : literal_length, l, len[l]);
                if (_error) { return false; }
            }
            eob = 0u;
            for (auto l = 0u; l < lane_count; l++) {
                if (!iscopy[l] && symbol[l] == end_of_block) { eob |= 1u << l; }
            }
            for (auto l = 0u; l < lane_count; l++) {
                oob[l] = (eob & ((1u << l) - 1u)) != 0u;
            }
            for (auto l = 0u; l < lane_count; l++) {
                auto translated = _translate(l, symbol[l], len[l], iscopy[l]);
                value[l] = translated.value;
                // A pending copy always consumes its distance, even past the
                // end-of-block marker.
                if (iscopy[l] || !oob[l]) { _eat(l, translated.bits); }
            }
            _end_round();
            if (_error) { return false; }
            if (!_write_output(dst, offset, value, length, byte, iscopy)) { return false; }
            dst += static_cast<size_t>(offset[lane_count - 1u]) + length[lane_count - 1u];
            for (auto l = 0u; l < lane_count; l++) {
                length[l] = (iscopy[l] || oob[l]) ? 0u : value[l];
            }
            {
                auto sum = 0u;
                for (auto l = 0u; l < lane_count; l++) {
                    offset[l] = sum;
                    sum += length[l];
                }
            }
            for (auto l = 0u; l < lane_count; l++) {
                iscopy[l] = !iscopy[l] && symbol[l] > end_of_block;
                byte[l] = symbol[l];
            }
        }
        if (dst > _out_capacity) { return _check(false); }

        // One last round of copy processing.
        for (auto l = 0u; l < lane_count; l++) {
            symbol[l] = _decode(distance, l, len[l]);
            if (_error) { return false; }
        }
        for (auto l = 0u; l < lane_count; l++) {
            iscopy[l] = iscopy[l] && !oob[l];
        }
        for (auto l = 0u; l < lane_count; l++) {
            auto translated = _translate(l, symbol[l], len[l], iscopy[l]);
            value[l] = translated.value;
            if (iscopy[l]) { _eat(l, translated.bits); }
        }
        _end_round();
        if (_error) { return false; }
        if (!_write_output(dst, offset, value, length, byte, iscopy)) { return false; }
        dst += static_cast<size_t>(offset[lane_count - 1u]) + length[lane_count - 1u];
        if (dst > _out_capacity) { return _check(false); }
        _out_pos = dst;
        return true;
    }

public:
    PageDecoder(const uint32_t *words, size_t word_count,
                uint8_t *out, size_t out_capacity) noexcept
        : _words{words}, _word_count{word_count},
          _out{out}, _out_capacity{out_capacity} {}

    /// Decode one page.  `expected_bytes` is the page's uncompressed size.
    [[nodiscard]] bool run(size_t expected_bytes, size_t &produced) noexcept {
        produced = 0u;
        if (expected_bytes > _out_capacity) { return false; }
        if (_word_count < lane_count) { return false; }
        // Init: lane `l` starts with word `l` and a full 32-bit look-ahead.
        for (auto l = 0u; l < lane_count; l++) {
            _buf[l] = _words[l];
            _cnt[l] = lane_bits;
        }
        _next_word = lane_count;
        std::memset(_out, 0, expected_bytes);
        Huffman fixed_literal_length;
        Huffman fixed_distance;
        auto fixed_ready = false;
        auto finished = false;
        while (!finished) {
            auto header = static_cast<uint32_t>(_buf[0]);
            finished = (header & 1u) != 0u;
            auto btype = (header >> 1u) & 3u;
            auto hlit = ((header >> 3u) & 31u) + 257u;
            auto hdist = ((header >> 8u) & 31u) + 1u;
            auto hclen = ((header >> 13u) & 15u) + 4u;
            _eat(0u, 3u);
            _end_round();
            if (_error) { return false; }
            if (btype == 0u) {
                if (!_decode_stored_block()) { return false; }
            } else if (btype == 1u || btype == 2u) {
                if (btype == 1u) {
                    if (!fixed_ready) {
                        if (!huffman_build_fixed(fixed_literal_length, fixed_distance)) { return false; }
                        fixed_ready = true;
                    }
                } else {
                    // The three code-counts live in the header word itself, but
                    // still have to be consumed from lane 0's stream.
                    _eat(0u, 14u);
                    _end_round();
                    if (_error) { return false; }
                    uint8_t lengths[288u + 32u]{};
                    if (hlit > 288u || hdist > 32u) { return false; }
                    if (!_unpack_code_lengths(hlit, hdist, hclen, lengths)) { return false; }
                    if (!huffman_build(fixed_literal_length, lengths, hlit)) { return false; }
                    if (!huffman_build(fixed_distance, lengths + hlit, hdist)) { return false; }
                }
                if (!_decode_compressed_block(fixed_literal_length, fixed_distance)) { return false; }
            } else {
                return false;
            }
            if (_error) { return false; }
        }
        produced = _out_pos;
        return _out_pos == expected_bytes;
    }
};

// ---------------------------------------------------------------------------
// Container helpers
// ---------------------------------------------------------------------------

[[nodiscard]] uint32_t load_u32(const uint8_t *p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

void store_u32(uint8_t *p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8u);
    p[2] = static_cast<uint8_t>(v >> 16u);
    p[3] = static_cast<uint8_t>(v >> 24u);
}

struct ContainerInfo {
    uint32_t num_tiles{0u};
    size_t last_tile_size{0u};
    size_t total_size{0u};
    size_t table_offset{0u};
    size_t data_offset{0u};
    size_t body_bytes{0u};
};

[[nodiscard]] bool parse_container(const void *src, size_t src_bytes,
                                   ContainerInfo &info) noexcept {
    if (src == nullptr || src_bytes < container_header_bytes) { return false; }
    auto bytes = static_cast<const uint8_t *>(src);
    if (bytes[0] != container_id || bytes[1] != container_magic) { return false; }
    auto num_tiles = static_cast<uint32_t>(bytes[2]) |
                     (static_cast<uint32_t>(bytes[3]) << 8u);
    if (num_tiles == 0u) { return false; }
    auto bitfield = load_u32(bytes + 4u);
    if ((bitfield & bitfield_tile_size_mask) != tile_size_idx_64k) { return false; }
    auto last_tile_field = (bitfield >> bitfield_last_tile_shift) & bitfield_last_tile_mask;
    auto last_tile_size = last_tile_field == 0u ? tile_size
                                                : static_cast<size_t>(last_tile_field);
    if (last_tile_size == 0u || last_tile_size > tile_size) { return false; }
    auto table_bytes = static_cast<size_t>(num_tiles) * 4u;
    if (src_bytes < container_header_bytes + table_bytes) { return false; }
    info.num_tiles = num_tiles;
    info.last_tile_size = last_tile_size;
    info.total_size = static_cast<size_t>(num_tiles - 1u) * tile_size + last_tile_size;
    info.table_offset = container_header_bytes;
    info.data_offset = container_header_bytes + table_bytes;
    info.body_bytes = src_bytes - info.data_offset;
    // Every tile must start inside the body and tiles must be ordered.
    auto table = bytes + info.table_offset;
    size_t previous = 0u;
    for (auto i = 1u; i < num_tiles; i++) {
        auto offset = static_cast<size_t>(load_u32(table + i * 4u));
        if (offset < previous || offset > info.body_bytes) { return false; }
        previous = offset;
    }
    return true;
}

/// Byte range of tile `index` inside the container body.
[[nodiscard]] bool tile_range(const ContainerInfo &info, const uint8_t *table,
                              uint32_t index, size_t &offset, size_t &size) noexcept {
    if (index >= info.num_tiles) { return false; }
    auto last_size = static_cast<size_t>(load_u32(table));
    if (info.num_tiles == 1u) {
        offset = 0u;
        size = last_size;
        return size != 0u && size <= info.body_bytes;
    }
    if (index == 0u) {
        offset = 0u;
        size = static_cast<size_t>(load_u32(table + 4u));
    } else {
        auto start = static_cast<size_t>(load_u32(table + index * 4u));
        auto end = index + 1u < info.num_tiles
                       ? static_cast<size_t>(load_u32(table + (index + 1u) * 4u))
                       : start + last_size;
        if (end < start) { return false; }
        offset = start;
        size = end - start;
    }
    return offset <= info.body_bytes && size <= info.body_bytes - offset;
}

// ---------------------------------------------------------------------------
// LZ77 tokenisation
// ---------------------------------------------------------------------------

struct Token {
    uint32_t value;   ///< literal byte, or match length
    uint32_t distance;///< 0 for a literal
};

constexpr uint32_t hash_bits = 15u;
constexpr uint32_t hash_size = 1u << hash_bits;
constexpr uint32_t min_match = 3u;
constexpr uint32_t max_match = 65538u;
constexpr uint32_t max_distance = 65536u;

[[nodiscard]] uint32_t hash4(const uint8_t *p) noexcept {
    auto v = static_cast<uint32_t>(p[0]) |
             (static_cast<uint32_t>(p[1]) << 8u) |
             (static_cast<uint32_t>(p[2]) << 16u) |
             (static_cast<uint32_t>(p[3]) << 24u);
    return (v * 2654435761u) >> (32u - hash_bits);
}

void lz77(const uint8_t *data, size_t size, uint32_t chain_limit,
            std::vector<Token> &tokens,
            std::vector<int32_t> &head, std::vector<int32_t> &prev) noexcept {
      tokens.clear();
      if (size == 0u) { return; }
      head.assign(hash_size, -1);
      prev.assign(size, -1);
    size_t pos = 0u;
    while (pos < size) {
        auto best_length = size_t{0u};
        auto best_distance = size_t{0u};
        if (pos + 4u <= size) {
            auto h = hash4(data + pos);
            auto candidate = head[h];
            prev[pos] = candidate;
            head[h] = static_cast<int32_t>(pos);
            auto remaining = size - pos;
            auto limit = remaining > max_match ? static_cast<size_t>(max_match) : remaining;
            auto tries = 0u;
            while (candidate >= 0 && tries < chain_limit) {
                auto other = static_cast<size_t>(candidate);
                if (other >= pos) { break; }
                auto distance = pos - other;
                if (distance == 0u || distance > max_distance) { break; }
                if (best_length < limit &&
                    data[other + best_length] == data[pos + best_length]) {
                    size_t length = 0u;
                    while (length < limit && data[other + length] == data[pos + length]) {
                        length++;
                    }
                    if (length > best_length) {
                        best_length = length;
                        best_distance = distance;
                        if (length >= limit) { break; }
                    }
                }
                candidate = prev[other];
                tries++;
            }
        }
        if (best_length >= min_match) {
            tokens.push_back(Token{static_cast<uint32_t>(best_length),
                                   static_cast<uint32_t>(best_distance)});
            auto end = pos + best_length;
            for (auto p = pos + 1u; p < end && p + 4u <= size; p++) {
                auto h = hash4(data + p);
                prev[p] = head[h];
                head[h] = static_cast<int32_t>(p);
            }
            pos = end;
        } else {
            tokens.push_back(Token{static_cast<uint32_t>(data[pos]), 0u});
            pos++;
        }
    }
}

// ---------------------------------------------------------------------------
// Fixed-Huffman code tables (encoder side, bit reversed for LSB-first output)
// ---------------------------------------------------------------------------

struct Code {
    uint32_t bits;
    uint32_t length;
};

[[nodiscard]] constexpr uint32_t reverse_bits(uint32_t value, uint32_t n) noexcept {
    uint32_t result = 0u;
    for (auto i = 0u; i < n; i++) {
        result |= ((value >> i) & 1u) << (n - 1u - i);
    }
    return result;
}

[[nodiscard]] constexpr Code fixed_literal_code(uint32_t symbol) noexcept {
    if (symbol < 144u) {
        return Code{reverse_bits(0x30u + symbol, 8u), 8u};
    }
    if (symbol < 256u) {
        return Code{reverse_bits(0x190u + (symbol - 144u), 9u), 9u};
    }
    if (symbol < 280u) {
        return Code{reverse_bits(symbol - 256u, 7u), 7u};
    }
    return Code{reverse_bits(0xC0u + (symbol - 280u), 8u), 8u};
}

[[nodiscard]] constexpr Code fixed_distance_code(uint32_t symbol) noexcept {
    return Code{reverse_bits(symbol, 5u), 5u};
}

/// Length code index (0..27 -> symbols 257..284) of a match shorter than 258.
[[nodiscard]] uint32_t length_symbol_index(uint32_t length) noexcept {
    for (auto i = 28u; i-- > 0u;) {
        if (length >= base_length[i + 1u]) { return i; }
    }
    return 0u;
}

/// Distance code of `distance`, using the DEFLATE64 extensions above 32768.
[[nodiscard]] uint32_t distance_symbol(uint32_t distance) noexcept {
    for (auto i = 32u; i-- > 0u;) {
        if (distance >= base_distance[i]) { return i; }
    }
    return 0u;
}

// ---------------------------------------------------------------------------
// Page encoder
// ---------------------------------------------------------------------------
//
// The encoder keeps one bit stream per lane, and reproduces the decoder's refill
// schedule while writing: a lane consumes bits in exactly the same rounds the
// decoder does, so the sequence of word slots handed out by `_end_round()` is
// the sequence the decoder will read.  Whenever a lane accumulates 32 bits they
// are written into the next slot it owns, which yields the interleaved word
// stream of the page without any post-processing.

class PageEncoder {

private:
    std::vector<uint32_t> _words;
    uint64_t _pending[lane_count]{};
    uint32_t _pending_bits[lane_count]{};
    uint32_t _reader_bits[lane_count]{};
    std::vector<uint32_t> _slots[lane_count];
    size_t _slot_head[lane_count]{};
    uint32_t _eat_bits[lane_count]{};
    bool _active[lane_count]{};

private:
    void _emit(uint32_t lane, uint32_t value, uint32_t bits) noexcept {
        if (bits == 0u) { return; }
        _pending[lane] |= static_cast<uint64_t>(value & bit_mask(bits)) << _pending_bits[lane];
        _pending_bits[lane] += bits;
        _active[lane] = true;
        _eat_bits[lane] += bits;
        while (_pending_bits[lane] >= lane_bits) {
            auto slot = _slots[lane][_slot_head[lane]++];
            _words[slot] = static_cast<uint32_t>(_pending[lane]);
            _pending[lane] >>= lane_bits;
            _pending_bits[lane] -= lane_bits;
        }
    }

    void _end_round() noexcept {
        for (auto l = 0u; l < lane_count; l++) {
            if (_active[l]) { _reader_bits[l] -= _eat_bits[l]; }
        }
        for (auto l = 0u; l < lane_count; l++) {
            if (_active[l] && _reader_bits[l] < lane_bits) {
                _slots[l].push_back(static_cast<uint32_t>(_words.size()));
                _words.push_back(0u);
                _reader_bits[l] += lane_bits;
            }
            _eat_bits[l] = 0u;
            _active[l] = false;
        }
    }

    void _flush_partial_words() noexcept {
        for (auto l = 0u; l < lane_count; l++) {
            if (_pending_bits[l] != 0u && _slot_head[l] < _slots[l].size()) {
                _words[_slots[l][_slot_head[l]]] = static_cast<uint32_t>(_pending[l]);
                _slot_head[l]++;
                _pending[l] = 0u;
                _pending_bits[l] = 0u;
            }
        }
    }

    void _emit_symbol(uint32_t lane, uint32_t symbol) noexcept {
        auto code = fixed_literal_code(symbol);
        _emit(lane, code.bits, code.length);
    }

    void _emit_length(uint32_t lane, uint32_t length) noexcept {
        if (length >= 258u) {
            _emit_symbol(lane, 285u);
            _emit(lane, length - 3u, 16u);
            return;
        }
        auto index = length_symbol_index(length);
        _emit_symbol(lane, 257u + index);
        _emit(lane, length - base_length[index + 1u], extra_length[index + 1u]);
    }

    void _emit_distance(uint32_t lane, uint32_t distance) noexcept {
        auto symbol = distance_symbol(distance);
        auto code = fixed_distance_code(symbol);
        _emit(lane, code.bits, code.length);
        _emit(lane, distance - base_distance[symbol], extra_distance[symbol]);
    }

    void _emit_stored_block(const uint8_t *data, uint32_t length, bool final) {
        _emit(0u, final ? 1u : 0u, 3u);// BFINAL, BTYPE = 00
        _end_round();
        _emit(0u, length, 16u);
        _end_round();
        auto pos = 0u;
        while (pos < length) {
            auto count = std::min(lane_count, length - pos);
            for (auto l = 0u; l < count; l++) {
                _emit(l, data[pos + l], 8u);
            }
            _end_round();
            pos += count;
        }
    }

    void _emit_fixed_block(const std::vector<Token> &tokens) {
        _emit(0u, 0x3u, 3u);// BFINAL, BTYPE = 01
        _end_round();
        bool pending[lane_count]{};
        uint32_t pending_distance[lane_count]{};
        auto next_token = size_t{0u};
        auto emitted_eob = false;
        while (!emitted_eob) {
            for (auto l = 0u; l < lane_count; l++) {
                if (pending[l]) {
                    // A length code emitted in the previous round is always
                    // followed by its distance on the same lane, even past the
                    // end-of-block marker.
                    _emit_distance(l, pending_distance[l]);
                    pending[l] = false;
                } else if (emitted_eob) {
                    continue;
                } else if (next_token < tokens.size()) {
                    auto &token = tokens[next_token++];
                    if (token.distance == 0u) {
                        _emit_symbol(l, token.value);
                    } else {
                        _emit_length(l, token.value);
                        pending[l] = true;
                        pending_distance[l] = token.distance;
                    }
                } else {
                    _emit_symbol(l, end_of_block);
                    emitted_eob = true;
                }
            }
            _end_round();
        }
        // The final round the decoder performs: distance codes of whatever is
        // still pending (normally nothing).
        for (auto l = 0u; l < lane_count; l++) {
            if (pending[l]) { _emit_distance(l, pending_distance[l]); }
        }
        _end_round();
    }

public:
    /// Pre-size the per-page output and lane-slot vectors so `encode_page()` never
    /// reallocates during repeated `GDeflateEncoder::compress()` calls.
    void reserve(size_t max_page_bytes) {
        // Worst-case 64 KiB fixed-Huffman page is ~65536 * 9 / 32 = 18432 words
        // plus block headers and end-of-block padding; stored fallback is ~16384
        // words.  `max_page_bytes / 4 + 4096` (20480 words for 64 KiB) strictly
        // dominates both, and `max_words / lane_count + 128` dominates per-lane
        // refill slots.
        auto const max_words = (max_page_bytes + 3u) / 4u + 4096u;
        auto const max_lane_slots = (max_words / lane_count) + 256u;
        _words.reserve(max_words);
        for (auto l = 0u; l < lane_count; l++) {
            _slots[l].reserve(max_lane_slots);
        }
    }

    void reset() noexcept {
        _words.assign(lane_count, 0u);
        for (auto l = 0u; l < lane_count; l++) {
            _pending[l] = 0u;
            _pending_bits[l] = 0u;
            _reader_bits[l] = lane_bits;
            _slots[l].clear();
            _slots[l].push_back(l);
            _slot_head[l] = 0u;
            _eat_bits[l] = 0u;
            _active[l] = false;
        }
    }

    /// Encode one page, picking whichever of the stored and fixed-Huffman
    /// representations is smaller.  `out` receives the interleaved words.
    void encode_page(const std::vector<Token> &tokens, const uint8_t *data,
                     size_t size, std::vector<uint32_t> &out) {
        // Stored fallback.
        reset();
        auto pos = size_t{0u};
        do {
            auto count = static_cast<uint32_t>(std::min<size_t>(stored_block_max, size - pos));
            auto final = pos + count >= size;
            _emit_stored_block(data + pos, count, final);
            pos += count;
        } while (pos < size);
        _flush_partial_words();
        std::swap(out, _words);

        // Fixed Huffman, if it is smaller.
        if (!tokens.empty()) {
            reset();
            _emit_fixed_block(tokens);
            _flush_partial_words();
            if (_words.size() < out.size()) { std::swap(out, _words); }
        }
    }
    /// Capacity (in bytes) of the temporary words this encoder holds.  Stable
    /// across repeated `encode_page()` calls once the vectors grew to their peak.
    [[nodiscard]] size_t scratch_capacity_bytes() const noexcept {
        size_t total = _words.capacity() * sizeof(uint32_t);
        for (auto l = 0u; l < lane_count; l++) {
            total += _slots[l].capacity() * sizeof(uint32_t);
        }
        return total;
    }
};

} // namespace

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

namespace {
/// Tile count of a container holding `uncompressed_size` bytes.  `1 + (n - 1) / tile_size`
/// instead of `(n + tile_size - 1) / tile_size`, so a hostile `SIZE_MAX` request
/// cannot wrap into a small tile count.
[[nodiscard]] size_t container_tile_count(size_t uncompressed_size) noexcept {
    if (uncompressed_size == 0u) { return 1u; }
    return 1u + (uncompressed_size - 1u) / tile_size;
}
/// Checked bound of the container header + tile offset table.
[[nodiscard]] bool container_prefix_bytes(size_t num_tiles, size_t &out) noexcept {
    out = 0u;
    if (num_tiles == 0u || num_tiles > 0xFFFFu) { return false; }
    size_t table = 0u;
    if (!luisa::compute::dstorage_checked_mul(num_tiles, 4u, table)) { return false; }
    return luisa::compute::dstorage_checked_add(container_header_bytes, table, out);
}
[[nodiscard]] uint32_t chain_limit_of(
    luisa::compute::DStorageCompressionQuality quality) noexcept {
    return quality == luisa::compute::DStorageCompressionQuality::Fastest
               ? 8u
               : (quality == luisa::compute::DStorageCompressionQuality::Best ? 128u : 32u);
}
}// namespace
size_t gdeflate_compress_bound(size_t uncompressed_size) noexcept {
    if (uncompressed_size == 0u) { return container_header_bytes + 4u; }
    auto num_tiles = container_tile_count(uncompressed_size);
    if (num_tiles > 0xFFFFu) { return 0u; }
    size_t bound = 0u;
    if (!container_prefix_bytes(num_tiles, bound)) { return 0u; }
    for (size_t tile = 0u; tile < num_tiles; tile++) {
        auto offset = tile * tile_size;
        auto coverage = std::min(tile_size, uncompressed_size - offset);
        // A non-compressed page costs one word per 32 input bytes (a lane pulls
        // one word every four rounds) plus the per-block headers and the final
        // partial words; 4 KiB of slack covers every page layout.
        size_t page_bound = 0u;
        if (!luisa::compute::dstorage_checked_add(coverage, 4096u, page_bound) ||
            !luisa::compute::dstorage_checked_add(bound, page_bound, bound)) {
            return 0u;
        }
    }
    return bound;
}
bool gdeflate_inspect(const void *src, size_t src_bytes,
                      size_t &uncompressed_size, uint32_t &num_tiles) noexcept {
    ContainerInfo info;
    if (!parse_container(src, src_bytes, info)) { return false; }
    uncompressed_size = info.total_size;
    num_tiles = info.num_tiles;
    return true;
}
// ---------------------------------------------------------------------------
// Reusable encoder scratch (see the header).  The free `gdeflate_compress()`
// below owns one of these on the stack, so both entry points share exactly one
// implementation and one wire format.
// ---------------------------------------------------------------------------
struct GDeflateEncoder::Impl {
    std::vector<Token> tokens;
    std::vector<int32_t> head;
    std::vector<int32_t> prev;
    std::vector<uint32_t> tile_words;
    std::vector<uint32_t> tile_sizes;
    PageEncoder encoder;
    /// Largest input this scratch is prepared for (0 = nothing prepared yet).
    size_t prepared_bytes{0u};
};
namespace {
/// Compress with an explicit scratch owner.  `impl` must already be prepared for
/// `src_bytes` (see `prepare_encoder`), so this only clears/reuses its vectors.
[[nodiscard]] bool compress_with_encoder(
    GDeflateEncoder::Impl &impl,
    const void *src, size_t src_bytes,
    void *dst, size_t dst_capacity, size_t &out_size,
    luisa::compute::DStorageCompressionQuality quality) noexcept {
    out_size = 0u;
    if (dst == nullptr || src == nullptr || src_bytes == 0u) { return false; }
    auto input = static_cast<const uint8_t *>(src);
    auto output = static_cast<uint8_t *>(dst);
    auto num_tiles = container_tile_count(src_bytes);
    auto last_tile_size = src_bytes - (num_tiles - 1u) * tile_size;
    size_t table_bytes = 0u;
    size_t write_pos = 0u;
    if (!luisa::compute::dstorage_checked_mul(num_tiles, 4u, table_bytes) ||
        !luisa::compute::dstorage_checked_add(container_header_bytes, table_bytes, write_pos)) {
        return false;
    }
    if (dst_capacity < write_pos) { return false; }
    auto chain_limit = chain_limit_of(quality);
    // The tile offset table stores 32-bit sizes/offsets relative to the start of
    // tile 0, so the whole body must stay addressable by a uint32 running offset.
    if (src_bytes > std::numeric_limits<uint32_t>::max()) { return false; }
    impl.tile_sizes.assign(num_tiles, 0u);
    for (auto tile = 0u; tile < num_tiles; tile++) {
        auto offset = static_cast<size_t>(tile) * tile_size;
        auto size = tile + 1u == num_tiles ? last_tile_size : tile_size;
        auto page = input + offset;
        lz77(page, size, chain_limit, impl.tokens, impl.head, impl.prev);
        impl.encoder.encode_page(impl.tokens, page, size, impl.tile_words);
        auto bytes = impl.tile_words.size() * 4u;
        if (bytes > dst_capacity - write_pos) { return false; }
        std::memcpy(output + write_pos, impl.tile_words.data(), bytes);
        impl.tile_sizes[tile] = static_cast<uint32_t>(bytes);
        write_pos += bytes;
    }
    // Container header.
    output[0] = container_id;
    output[1] = container_magic;
    output[2] = static_cast<uint8_t>(num_tiles);
    output[3] = static_cast<uint8_t>(num_tiles >> 8u);
    auto last_field = last_tile_size == tile_size ? 0u : static_cast<uint32_t>(last_tile_size);
    store_u32(output + 4u,
              tile_size_idx_64k | (last_field << bitfield_last_tile_shift));
    // Tile offset table: [0] is the size of the LAST tile, [i >= 1] is the byte
    // offset of tile i relative to the start of tile 0.
    store_u32(output + container_header_bytes, impl.tile_sizes.back());
    auto running = 0u;
    for (auto tile = 1u; tile < num_tiles; tile++) {
        auto next = static_cast<uint64_t>(running) + impl.tile_sizes[tile - 1u];
        if (next > std::numeric_limits<uint32_t>::max()) { return false; }
        running = static_cast<uint32_t>(next);
        store_u32(output + container_header_bytes + tile * 4u, running);
    }
    out_size = write_pos;
    return true;
}
/// Size the scratch of `impl` for an input of `input_size` bytes.
[[nodiscard]] bool prepare_encoder(GDeflateEncoder::Impl &impl, size_t input_size) noexcept {
    if (input_size == 0u) { return false; }
    auto num_tiles = container_tile_count(input_size);
    if (num_tiles > 0xFFFFu) { return false; }
    if (impl.prepared_bytes >= input_size) { return true; }
    // `tile_words` and `encoder._words` hold ONE encoded tile at a time (and are
    // swapped in `PageEncoder::encode_page`).  A 64 KiB page needs at most ~18432
    // 32-bit words (fixed Huffman of 64 KiB 9-bit literals) or ~16384 words
    // (stored block), so `tile_size / 4 + 4096` (20480 words = 80 KiB) strictly
    // covers every page layout without allocating per tile count.
    constexpr size_t max_page_words = (tile_size / 4u) + 4096u;
    impl.tokens.reserve(static_cast<size_t>(tile_size) + 1u);
    impl.head.resize(hash_size);
    impl.prev.reserve(tile_size);
    impl.tile_words.reserve(max_page_words);
    impl.tile_sizes.reserve(num_tiles);
    impl.encoder.reserve(tile_size);
    impl.prepared_bytes = input_size;
    return true;
}
}// namespace
GDeflateEncoder::GDeflateEncoder() noexcept
    : _impl{std::make_unique<Impl>()} {}
GDeflateEncoder::~GDeflateEncoder() noexcept = default;
bool GDeflateEncoder::prepare(size_t input_size) noexcept {
    return prepare_encoder(*_impl, input_size);
}
bool GDeflateEncoder::compress(const void *src, size_t src_bytes,
                               void *dst, size_t dst_capacity,
                               size_t &out_size,
                               luisa::compute::DStorageCompressionQuality quality) noexcept {
    out_size = 0u;
    if (!prepare_encoder(*_impl, src_bytes)) { return false; }
    return compress_with_encoder(*_impl, src, src_bytes, dst, dst_capacity, out_size, quality);
}
size_t GDeflateEncoder::scratch_capacity_bytes() const noexcept {
    auto &impl = *_impl;
    size_t total = 0u;
    total += impl.tokens.capacity() * sizeof(Token);
    total += impl.head.capacity() * sizeof(int32_t);
    total += impl.prev.capacity() * sizeof(int32_t);
    total += impl.tile_words.capacity() * sizeof(uint32_t);
    total += impl.tile_sizes.capacity() * sizeof(uint32_t);
    total += impl.encoder.scratch_capacity_bytes();
    return total;
}
bool gdeflate_compress(const void *src, size_t src_bytes,
                       void *dst, size_t dst_capacity,
                       size_t &out_size,
                       luisa::compute::DStorageCompressionQuality quality,
                       uint32_t num_threads) noexcept {
    (void)num_threads;
    out_size = 0u;
    // The free entry point keeps its historical contract (allocate, compress, drop
    // the scratch): the reusable path is `GDeflateEncoder`.
    GDeflateEncoder encoder;
    if (!encoder.prepare(src_bytes)) { return false; }
    return encoder.compress(src, src_bytes, dst, dst_capacity, out_size, quality);
}
bool gdeflate_decompress(const void *src, size_t src_bytes,
                         void *dst, size_t dst_capacity,
                         size_t &out_size,
                         const GDeflateParallelFor *parallel_for) noexcept {
    out_size = 0u;
    if (dst == nullptr) { return false; }
    ContainerInfo info;
    if (!parse_container(src, src_bytes, info)) { return false; }
    if (info.total_size > dst_capacity) { return false; }
    auto bytes = static_cast<const uint8_t *>(src);
    auto table = bytes + info.table_offset;
    auto body = bytes + info.data_offset;
    auto output = static_cast<uint8_t *>(dst);

    std::vector<uint32_t> failures(info.num_tiles, 0u);
    auto decode_tile = [&](uint32_t tile) noexcept {
        size_t offset = 0u;
        size_t size = 0u;
        if (!tile_range(info, table, tile, offset, size)) {
            failures[tile] = 1u;
            return;
        }
        if (size == 0u || (size % 4u) != 0u || size < min_page_bytes) {
            failures[tile] = 1u;
            return;
        }
        auto word_count = size / 4u;
        auto tile_out_bytes = tile + 1u == info.num_tiles ? info.last_tile_size : tile_size;
        auto tile_out = output + static_cast<size_t>(tile) * tile_size;
        auto page = reinterpret_cast<const uint32_t *>(body + offset);
        std::vector<uint32_t> staging;
        const uint32_t *words = page;
        // Unaligned reads are not guaranteed on every host, so copy the page into
        // an aligned staging buffer when the source is not 4-byte aligned.
        if ((reinterpret_cast<uintptr_t>(page) & 3u) != 0u) {
            staging.resize(word_count);
            std::memcpy(staging.data(), body + offset, size);
            words = staging.data();
        }
        PageDecoder decoder{words, word_count, tile_out, tile_out_bytes};
        size_t produced = 0u;
        if (!decoder.run(tile_out_bytes, produced)) {
            failures[tile] = 1u;
        }
    };

    if (parallel_for != nullptr && info.num_tiles > 1u) {
        (*parallel_for)(info.num_tiles, [&](uint32_t tile) noexcept { decode_tile(tile); });
    } else {
        for (auto tile = 0u; tile < info.num_tiles; tile++) { decode_tile(tile); }
    }
    for (auto failure : failures) {
        if (failure != 0u) { return false; }
    }
    out_size = info.total_size;
    return true;
}

}// namespace lc::dstorage_gdeflate
