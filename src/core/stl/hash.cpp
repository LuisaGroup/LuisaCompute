#ifndef XXH_INLINE_ALL
#define XXH_INLINE_ALL
#endif
#include <algorithm>
#include <cstring>
#include <xxhash.h>

#include <luisa/core/stl/hash.h>

namespace luisa {

LUISA_CORE_API uint64_t hash64(const void *ptr, size_t size, uint64_t seed) noexcept {
    return XXH3_64bits_withSeed(ptr, size, seed);
}

LUISA_CORE_API Hash128 hash128(const void *ptr, size_t size, uint64_t seed) noexcept {
    static_assert(sizeof(Hash128) == sizeof(XXH128_hash_t));
    auto result = XXH3_128bits_withSeed(ptr, size, seed);
    return reinterpret_cast<Hash128 &>(result);
}

LUISA_CORE_API Hash128 hash128_and_copy(void *dst, const void *src, size_t size, uint64_t seed) noexcept {
    static_assert(sizeof(Hash128) == sizeof(XXH128_hash_t));
    if (size == 0u || dst == nullptr || src == nullptr) {
        auto result = XXH3_128bits_withSeed(src, size, seed);
        return reinterpret_cast<Hash128 &>(result);
    }
    // XXH3_64bits_reset_withSeed() reads state.seed and state.extSecret before
    // initializing them; zero-initialize (XXH3_INITSTATE) so a dirty stack cannot
    // skip custom-secret generation or point the digest at garbage memory.
    XXH3_state_t state{};
    XXH3_128bits_reset_withSeed(&state, seed);
    const auto *in = static_cast<const std::byte *>(src);
    auto *out = static_cast<std::byte *>(dst);
    constexpr size_t kChunk = 256ull * 1024ull;
    size_t offset = 0u;
    while (offset < size) {
        const size_t n = std::min(kChunk, size - offset);
        XXH3_128bits_update(&state, in + offset, n);
        std::memcpy(out + offset, in + offset, n);
        offset += n;
    }
    auto result = XXH3_128bits_digest(&state);
    return reinterpret_cast<Hash128 &>(result);
}

luisa::string Hash128::to_string() const noexcept {
    constexpr const char *hex = "0123456789abcdef";
    std::array<char, 32u> s{};
    for (auto i = 0u; i < 16u; ++i) {
        s[i * 2u + 0u] = hex[(_data[i] >> 4u) & 0x0fu];
        s[i * 2u + 1u] = hex[_data[i] & 0xfu];
    }
    return {s.data(), s.size()};
}

Hash128::Hash128(luisa::span<std::uint8_t> data) noexcept {
    assert(data.size() == 16u);
    std::memcpy(_data.data(), data.data(), 16u);
}

Hash128::Hash128(luisa::string_view s) noexcept {
    assert(s.size() == 32u);
    constexpr auto hex_digit = [](char c) noexcept {
        assert(c >= '0' && c <= '9' ||
               c >= 'a' && c <= 'f' ||
               c >= 'A' && c <= 'F');
        return c >= '0' && c <= '9' ? c - '0' :
               c >= 'a' && c <= 'f' ? c - 'a' + 10u :
                                      c - 'A' + 10u;
    };
    for (auto i = 0u; i < 16u; i++) {
        auto hi = hex_digit(s[i * 2u + 0u]);
        auto lo = hex_digit(s[i * 2u + 1u]);
        _data[i] = static_cast<uint8_t>(hi << 4u | lo);
    }
}

}// namespace luisa
