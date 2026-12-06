// Test for luisa::Blob / luisa::BlobArena (include/luisa/core/blob.h, src/core/blob.cpp).
//
// Coverage:
//  - Default mode (Blob<> / DefaultBlob<Alignment>):
//      empty & sized construction, alignment guarantees (16/32/64/256/4096) across
//      initial allocation, reserve(), growth and shrink_to_fit(), growth WITHOUT
//      zero-initialization, element access / iterators / span views, append/assign
//      including self-aliasing, copy & move semantics, shrink_to_fit() and reset().
//  - Arena mode (Blob<BlobAllocatorType::Arena> / ArenaBlob<Alignment> + BlobArena):
//      lazy construction, fragment carving with runtime alignments, non-overlap,
//      in-place expansion of the tip fragment, fresh fragments for non-tip blobs,
//      multi-block growth, oversized one-off allocations, reset() / release(),
//      arena move semantics, unbound blobs + bind_arena(), copy/move, self-aliasing
//      append/assign and the no-zero-initialization contract.
//  - Fixed mode (Blob<BlobAllocatorType::Fixed, N, Alignment> / FixedBlob<N, Alignment>):
//      inline storage, alignment, the whole container surface, copy/move and the
//      no-zero-initialization contract.
//  - Cross-mode equality (Default vs Arena vs Fixed).
//
// Notes:
//  * Exception-free by construction (_HAS_EXCEPTIONS=0): only Boost.UT's expect()
//    is used, no operation that could throw is exercised.
//  * Preconditions guarded by LUISA_ASSERT (e.g. resizing a fixed blob beyond its
//    capacity) are never violated, because they abort in every build flavour.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include <luisa/core/blob.h>
#include <luisa/core/logging.h>

#include "ut/ut.hpp"

using namespace luisa;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

constexpr auto kSentinel = std::byte{0xA5};
constexpr auto kAlt = std::byte{0x5A};

[[nodiscard]] inline bool is_aligned(const void *ptr, size_t alignment) noexcept {
    return alignment != 0u && reinterpret_cast<uintptr_t>(ptr) % alignment == 0u;
}

/// A byte pattern that depends on the position, so that a shifted/duplicated copy
/// can never be mistaken for an untouched buffer.
[[nodiscard]] inline std::byte pattern_byte(std::byte base, size_t index) noexcept {
    return static_cast<std::byte>((std::to_integer<size_t>(base) + index * 37u) & 0xFFu);
}

template<typename Blob>
void write_pattern(Blob &blob, std::byte base) {
    for (auto i = 0u; i < blob.size(); i++) { blob[i] = pattern_byte(base, i); }
}

template<typename Blob>
[[nodiscard]] bool verify_pattern(const Blob &blob, std::byte base, size_t count) {
    if (count > blob.size()) { return false; }
    for (auto i = 0u; i < count; i++) {
        if (blob[i] != pattern_byte(base, i)) { return false; }
    }
    return true;
}

template<typename Blob>
[[nodiscard]] bool verify_pattern(const Blob &blob, std::byte base) {
    return verify_pattern(blob, base, blob.size());
}

template<typename Blob>
[[nodiscard]] bool all_equal(const Blob &blob, std::byte value, size_t begin, size_t end) {
    if (begin > end || end > blob.size()) { return false; }
    for (auto i = begin; i < end; i++) {
        if (blob[i] != value) { return false; }
    }
    return true;
}

template<typename Blob>
[[nodiscard]] bool all_equal(const Blob &blob, std::byte value) {
    return all_equal(blob, value, 0u, blob.size());
}

[[nodiscard]] bool all_bytes_equal(const void *ptr, size_t size, int value) {
    auto *bytes = static_cast<const std::byte *>(ptr);
    for (auto i = 0u; i < size; i++) {
        if (std::to_integer<int>(bytes[i]) != value) { return false; }
    }
    return true;
}

template<size_t N>
[[nodiscard]] std::array<std::byte, N> make_pattern(std::byte base) {
    std::array<std::byte, N> bytes{};
    for (auto i = 0u; i < N; i++) { bytes[i] = pattern_byte(base, i); }
    return bytes;
}

struct Fragment {
    const std::byte *data{nullptr};
    size_t size{0u};
};

[[nodiscard]] bool overlaps(const Fragment &a, const Fragment &b) noexcept {
    auto a_begin = reinterpret_cast<uintptr_t>(a.data);
    auto b_begin = reinterpret_cast<uintptr_t>(b.data);
    return a_begin < b_begin + b.size && b_begin < a_begin + a.size;
}

[[nodiscard]] bool is_inside(const Fragment &outer, const void *ptr) noexcept {
    auto begin = reinterpret_cast<uintptr_t>(outer.data);
    auto p = reinterpret_cast<uintptr_t>(ptr);
    return p >= begin && p < begin + outer.size;
}

// ---------------------------------------------------------------------------
// Default allocator mode
// ---------------------------------------------------------------------------

void test_default_empty_and_sized_construction() {
    LUISA_INFO("Testing DefaultBlob construction...");

    DefaultBlob<> empty;
    expect(static_cast<bool>(empty.data() == nullptr)) << "a default blob must not allocate";
    expect(static_cast<bool>(empty.size() == 0u));
    expect(static_cast<bool>(empty.capacity() == 0u));
    expect(static_cast<bool>(empty.empty()));
    expect(static_cast<bool>(empty.alignment() == 16u));
    expect(static_cast<bool>(empty.begin() == empty.end()));
    expect(static_cast<bool>(empty.span().size() == 0u)) << "the span of an empty blob must be empty";

    DefaultBlob<> zero_size{size_t{0u}};
    expect(static_cast<bool>(zero_size.data() == nullptr)) << "a zero-sized blob must not allocate";
    expect(static_cast<bool>(zero_size.size() == 0u));
    expect(static_cast<bool>(zero_size.capacity() == 0u));

    // Sized construction: uninitialized bytes, capacity rounded up to the alignment.
    DefaultBlob<> sized{100u};
    expect(static_cast<bool>(sized.size() == 100u));
    expect(static_cast<bool>(sized.capacity() == 112u)) << "capacity must round up to a multiple of 16";
    expect(static_cast<bool>(!sized.empty()));
    expect(static_cast<bool>(sized.data() != nullptr));
    expect(is_aligned(sized.data(), 16u)) << "the default alignment is 16 bytes";

    // reserve() rounds up as well and does not change the size.
    DefaultBlob<> reserved;
    reserved.reserve(100u);
    expect(static_cast<bool>(reserved.size() == 0u));
    expect(static_cast<bool>(reserved.capacity() == 112u));
    expect(static_cast<bool>(reserved.empty()));
    expect(static_cast<bool>(reserved.data() != nullptr));

    // Custom alignment changes the capacity granularity.
    DefaultBlob<64> aligned_64{100u};
    expect(static_cast<bool>(aligned_64.alignment() == 64u));
    expect(static_cast<bool>(aligned_64.capacity() == 128u));
    expect(is_aligned(aligned_64.data(), 64u));

    // Copy-from-memory construction.
    const auto source = make_pattern<8>(kSentinel);
    DefaultBlob<> from_memory{source.data(), source.size()};
    expect(static_cast<bool>(from_memory.size() == source.size()));
    expect(static_cast<bool>(std::memcmp(from_memory.data(), source.data(), source.size()) == 0))
        << "the (pointer, size) constructor must copy the source bytes";

    // Copy-from-span construction.
    DefaultBlob<> from_span{luisa::span<const std::byte>{source.data(), source.size()}};
    expect(static_cast<bool>(from_span == from_memory));
    expect(static_cast<bool>(from_span.data() != from_memory.data()));

    LUISA_INFO("DefaultBlob construction test passed.");
}

void test_default_no_zero_initialization() {
    LUISA_INFO("Testing DefaultBlob growth without zero-initialization...");

    constexpr auto size = size_t{256u};
    DefaultBlob<> blob{size};
    expect(static_cast<bool>(blob.capacity() >= size));

    // Poison the whole buffer, then shrink and grow back within the capacity.
    blob.fill(kSentinel);
    auto capacity = blob.capacity();

    blob.clear();
    expect(static_cast<bool>(blob.empty()));
    expect(static_cast<bool>(blob.capacity() == capacity)) << "clear() must not release the buffer";

    blob.resize(size);
    expect(static_cast<bool>(blob.size() == size));
    expect(all_equal(blob, kSentinel))
        << "growing back within the capacity must NOT zero-initialize the buffer";

    // Shrinking and growing several times must keep the poisoned bytes as well.
    blob.resize(32u);
    blob.resize(size);
    expect(all_equal(blob, kSentinel)) << "resize() zero-initialized the buffer";

    // enlarge_by() hands back the first new byte and leaves the prefix alone.
    blob.resize(128u);
    auto *tail = blob.enlarge_by(64u);
    expect(static_cast<bool>(blob.size() == 192u));
    expect(static_cast<bool>(tail == blob.data() + 128u)) << "enlarge_by() must return the first new byte";
    expect(all_equal(blob, kSentinel, 0u, 128u)) << "enlarge_by() modified the existing prefix";
    *tail = kAlt;
    expect(static_cast<bool>(blob[128u] == kAlt));

    // A fresh sized construction is never zero-initialized either: write a pattern,
    // resize up (reallocating) and check that the copied prefix survived.
    DefaultBlob<> grown{64u};
    write_pattern(grown, kAlt);
    grown.resize(4096u);
    expect(static_cast<bool>(grown.size() == 4096u));
    expect(verify_pattern(grown, kAlt, 64u)) << "growth must preserve the existing bytes";

    LUISA_INFO("DefaultBlob no-zero-initialization test passed.");
}

void test_default_resize_fill_zero() {
    LUISA_INFO("Testing DefaultBlob resize(size, fill), zero() and fill()...");

    DefaultBlob<> blob{64u};
    blob.fill(kSentinel);

    // Growing with a fill value only fills the NEW bytes.
    blob.resize(128u, kAlt);
    expect(static_cast<bool>(blob.size() == 128u));
    expect(all_equal(blob, kSentinel, 0u, 64u)) << "resize(n, v) modified the existing bytes";
    expect(all_equal(blob, kAlt, 64u, 128u)) << "resize(n, v) must fill the new bytes";

    // Shrinking with a fill value does not touch the kept prefix.
    blob.fill(kSentinel);
    blob.resize(32u, kAlt);
    expect(static_cast<bool>(blob.size() == 32u));
    expect(all_equal(blob, kSentinel)) << "a shrinking resize(n, v) must not write anything";

    // zero() clears exactly [0, size()).
    blob.resize(64u);
    blob.zero();
    expect(all_equal(blob, std::byte{0x00})) << "zero() must clear the logical range only";

    // fill() writes the whole logical range.
    blob.fill(kAlt);
    expect(all_equal(blob, kAlt));
    expect(static_cast<bool>(blob.size() == 64u));

    // zero()/fill() on an empty blob are no-ops.
    DefaultBlob<> empty;
    empty.zero();
    empty.fill(kAlt);
    expect(empty.empty());

    LUISA_INFO("DefaultBlob resize/fill/zero test passed.");
}

template<size_t Alignment>
void check_default_blob_alignment() {
    using BlobT = DefaultBlob<Alignment>;
    BlobT blob{Alignment * 2u + 1u};
    expect(static_cast<bool>(blob.alignment() == Alignment));
    expect(is_aligned(blob.data(), Alignment)) << "the initial allocation is misaligned";
    expect(static_cast<bool>(blob.capacity() == Alignment * 3u))
        << "the capacity must be rounded up to a multiple of the alignment";

    write_pattern(blob, kSentinel);
    auto size = blob.size();

    // reserve() reallocates, keeps the payload and the alignment.
    blob.reserve(Alignment * 16u);
    expect(is_aligned(blob.data(), Alignment)) << "reserve() broke the alignment";
    expect(static_cast<bool>(blob.capacity() == Alignment * 16u));
    expect(static_cast<bool>(blob.size() == size));
    expect(verify_pattern(blob, kSentinel)) << "reserve() must preserve the payload";

    // A reserve() that does not need to grow is a no-op.
    auto *data_after_reserve = blob.data();
    auto capacity_after_reserve = blob.capacity();
    blob.reserve(capacity_after_reserve / 2u);
    expect(static_cast<bool>(blob.data() == data_after_reserve));
    expect(static_cast<bool>(blob.capacity() == capacity_after_reserve));

    // Growth past the capacity reallocates and keeps the alignment.
    blob.resize(capacity_after_reserve + 1u);
    expect(is_aligned(blob.data(), Alignment)) << "growth broke the alignment";
    expect(static_cast<bool>(blob.capacity() >= blob.size()));
    expect(verify_pattern(blob, kSentinel, size)) << "growth must preserve the payload";
    expect(static_cast<bool>(blob.capacity() % Alignment == 0u));

    // shrink_to_fit() reallocates down to the size rounded up to the alignment.
    blob.resize(Alignment + 1u);
    blob.shrink_to_fit();
    expect(static_cast<bool>(blob.size() == Alignment + 1u));
    expect(static_cast<bool>(blob.capacity() == Alignment * 2u)) << "shrink_to_fit() must round up to the alignment";
    expect(is_aligned(blob.data(), Alignment)) << "shrink_to_fit() broke the alignment";
    expect(verify_pattern(blob, kSentinel, Alignment + 1u)) << "shrink_to_fit() must preserve the payload";

    // reset() releases the buffer, and the blob is reusable afterwards.
    blob.reset();
    expect(static_cast<bool>(blob.data() == nullptr));
    expect(static_cast<bool>(blob.capacity() == 0u));
    blob.resize(Alignment * 4u + 1u);
    expect(is_aligned(blob.data(), Alignment)) << "re-allocation after reset() is misaligned";
    expect(static_cast<bool>(blob.size() == Alignment * 4u + 1u));
    expect(static_cast<bool>(blob.capacity() == Alignment * 5u));
}

void test_default_alignment() {
    LUISA_INFO("Testing DefaultBlob alignment guarantees...");
    check_default_blob_alignment<16u>();
    check_default_blob_alignment<32u>();
    check_default_blob_alignment<64u>();
    check_default_blob_alignment<256u>();
    check_default_blob_alignment<4096u>();
    LUISA_INFO("DefaultBlob alignment test passed.");
}

void test_default_element_access() {
    LUISA_INFO("Testing DefaultBlob element access and iterators...");

    DefaultBlob<> blob;
    for (auto i = 0u; i < 5u; i++) {
        blob.push_back(static_cast<std::byte>(i));
    }
    expect(static_cast<bool>(blob.size() == 5u));
    expect(static_cast<bool>(blob.capacity() >= 5u));
    expect(static_cast<bool>(!blob.empty()));
    expect(static_cast<bool>(blob.front() == std::byte{0x00}));
    expect(static_cast<bool>(blob.back() == std::byte{0x04}));
    expect(static_cast<bool>(blob[2u] == std::byte{0x02}));

    blob[2u] = kAlt;
    blob.front() = kSentinel;
    expect(static_cast<bool>(blob[2u] == kAlt));
    expect(static_cast<bool>(blob.front() == kSentinel));

    // Mutating through the iterators.
    for (auto &byte : blob) { byte = kAlt; }
    expect(all_equal(blob, kAlt));

    // Iteration order and distance.
    blob.clear();
    for (auto i = 0u; i < 6u; i++) { blob.push_back(static_cast<std::byte>(i)); }
    auto expected = size_t{0u};
    for (auto byte : blob) {
        expect(static_cast<bool>(byte == static_cast<std::byte>(expected)));
        expected++;
    }
    expect(static_cast<bool>(expected == blob.size()));
    expect(static_cast<bool>(std::distance(blob.begin(), blob.end()) == static_cast<ptrdiff_t>(blob.size())));
    expect(static_cast<bool>(blob.end() == blob.begin() + blob.size()));

    // The const overloads see the same storage.
    const auto &const_blob = blob;
    expect(static_cast<bool>(const_blob.front() == std::byte{0x00}));
    expect(static_cast<bool>(const_blob.back() == std::byte{0x05}));
    expect(static_cast<bool>(const_blob[1u] == std::byte{0x01}));
    expect(static_cast<bool>(std::distance(const_blob.cbegin(), const_blob.cend()) == 6));

    // pop_back() drops the last byte only.
    blob.pop_back();
    expect(static_cast<bool>(blob.size() == 5u));
    expect(static_cast<bool>(blob.back() == std::byte{0x04}));
    blob.clear();
    expect(static_cast<bool>(blob.empty()));
    expect(static_cast<bool>(blob.size() == 0u));
    expect(static_cast<bool>(blob.begin() == blob.end()));

    LUISA_INFO("DefaultBlob element access test passed.");
}

void test_default_span_views() {
    LUISA_INFO("Testing DefaultBlob span views...");

    DefaultBlob<> blob{16u};
    write_pattern(blob, kSentinel);

    auto span = blob.span();
    expect(static_cast<bool>(span.size() == 16u));
    expect(static_cast<bool>(span.data() == blob.data()));

    auto rest = blob.subspan(4u);
    expect(static_cast<bool>(rest.size() == 12u));
    expect(static_cast<bool>(rest.data() == blob.data() + 4u));

    auto slice = blob.subspan(4u, 8u);
    expect(static_cast<bool>(slice.size() == 8u));
    expect(static_cast<bool>(slice.data() == blob.data() + 4u));
    expect(static_cast<bool>(slice[0u] == blob[4u]));

    // A subspan at the very end is legal and empty.
    auto tail = blob.subspan(16u);
    expect(static_cast<bool>(tail.empty()));

    // Explicit conversions to span.
    auto explicit_span = static_cast<luisa::span<std::byte>>(blob);
    expect(static_cast<bool>(explicit_span.size() == blob.size()));
    expect(static_cast<bool>(explicit_span.data() == blob.data()));

    const auto &const_blob = blob;
    auto const_span = static_cast<luisa::span<const std::byte>>(const_blob);
    expect(static_cast<bool>(const_span.size() == blob.size()));
    auto const_sub = const_blob.subspan(2u, 4u);
    expect(static_cast<bool>(const_sub.size() == 4u));
    expect(static_cast<bool>(const_sub.data() == blob.data() + 2u));

    // Reinterpreting the bytes as words.
    auto words_32 = blob.as_span<uint32_t>();
    expect(static_cast<bool>(words_32.size() == 4u));
    expect(static_cast<bool>(reinterpret_cast<const void *>(words_32.data()) == static_cast<const void *>(blob.data())));
    for (auto i = 0u; i < words_32.size(); i++) {
        words_32[i] = 0x01020304u * (i + 1u);
    }
    expect(static_cast<bool>(words_32[0u] == 0x01020304u));
    expect(static_cast<bool>(words_32[3u] == 0x04080C10u));
    expect(static_cast<bool>(std::memcmp(blob.data(), words_32.data(), 16u) == 0))
        << "as_span<uint32_t>() must view the very same bytes";

    const auto &const_words = blob;
    auto words_64 = const_words.as_span<uint64_t>();
    expect(static_cast<bool>(words_64.size() == 2u));
    expect(static_cast<bool>(std::memcmp(words_64.data(), blob.data(), 16u) == 0))
        << "as_span<uint64_t>() must view the very same bytes";

    // The const as_span<T>() sees what the mutable view wrote.
    auto const_words_32 = const_words.as_span<uint32_t>();
    expect(static_cast<bool>(const_words_32[1u] == 0x02040608u));

    // Empty blobs can be reinterpreted as well (no alignment requirement).
    DefaultBlob<> empty;
    expect(static_cast<bool>(empty.as_span<uint32_t>().empty()));
    expect(static_cast<bool>(empty.span().empty()));
    expect(static_cast<bool>(empty.subspan(0u).empty()));

    LUISA_INFO("DefaultBlob span view test passed.");
}

void test_default_append_assign() {
    LUISA_INFO("Testing DefaultBlob append()/assign()...");

    const auto source = make_pattern<8>(kAlt);

    DefaultBlob<> blob;
    blob.append(source.data(), source.size());
    expect(static_cast<bool>(blob.size() == 8u));
    expect(static_cast<bool>(std::memcmp(blob.data(), source.data(), 8u) == 0));

    // The span overload appends at the end.
    blob.append(luisa::span<const std::byte>{source.data(), source.size()});
    expect(static_cast<bool>(blob.size() == 16u));
    expect(static_cast<bool>(std::memcmp(blob.data() + 8u, source.data(), 8u) == 0));

    // Appending nothing is a no-op.
    auto size_before = blob.size();
    blob.append(static_cast<const void *>(nullptr), 0u);
    blob.append(luisa::span<const std::byte>{});
    expect(static_cast<bool>(blob.size() == size_before));

    // --- self-aliasing append WITHOUT reallocation -------------------------
    DefaultBlob<> self{16u};
    write_pattern(self, kSentinel);
    auto *self_data = self.data();
    self.resize(8u);            // spare capacity, so the append cannot reallocate
    auto capacity = self.capacity();
    self.append(self.data(), 8u);
    expect(static_cast<bool>(self.size() == 16u));
    expect(static_cast<bool>(self.data() == self_data)) << "a non-reallocating append must not move the buffer";
    expect(static_cast<bool>(self.capacity() == capacity));
    expect(verify_pattern(self, kSentinel, 8u)) << "a self-aliasing append corrupted the source bytes";
    expect(static_cast<bool>(self[8u] == self[0u]));
    expect(static_cast<bool>(self[15u] == self[7u]));

    // --- self-aliasing append WITH reallocation ---------------------------
    DefaultBlob<> growing{16u};
    write_pattern(growing, kSentinel);
    auto *growing_data = growing.data();
    growing.append(growing.data() + 4u, 8u);   // 16 + 8 bytes -> must reallocate
    expect(static_cast<bool>(growing.size() == 24u));
    expect(static_cast<bool>(growing.data() != growing_data)) << "the append should have reallocated";
    expect(verify_pattern(growing, kSentinel, 16u)) << "a reallocating self-aliasing append corrupted the source";
    for (auto i = 0u; i < 8u; i++) {
        expect(static_cast<bool>(growing[16u + i] == growing[4u + i]));
    }

    // --- assign -----------------------------------------------------------
    DefaultBlob<> assigned{4u};
    assigned.assign(source.data(), source.size());
    expect(static_cast<bool>(assigned.size() == 8u));
    expect(static_cast<bool>(std::memcmp(assigned.data(), source.data(), 8u) == 0));

    assigned.assign(source.data(), 3u);   // shrinking assign
    expect(static_cast<bool>(assigned.size() == 3u));
    expect(static_cast<bool>(std::memcmp(assigned.data(), source.data(), 3u) == 0));

    assigned.assign(nullptr, 0u);         // clears, the buffer is retained
    expect(static_cast<bool>(assigned.empty()));
    expect(static_cast<bool>(assigned.capacity() >= 8u));

    assigned.assign(luisa::span<const std::byte>{source.data(), source.size()});
    expect(static_cast<bool>(assigned.size() == 8u));
    expect(static_cast<bool>(std::memcmp(assigned.data(), source.data(), 8u) == 0));

    // --- self-aliasing assign --------------------------------------------
    DefaultBlob<> self_assign{16u};
    write_pattern(self_assign, kSentinel);
    auto *self_assign_data = self_assign.data();
    self_assign.assign(self_assign.data() + 8u, 8u);
    expect(static_cast<bool>(self_assign.size() == 8u));
    expect(static_cast<bool>(self_assign.data() == self_assign_data)) << "a shrinking self-assign must not reallocate";
    expect(static_cast<bool>(self_assign[0u] == pattern_byte(kSentinel, 8u)));
    expect(static_cast<bool>(self_assign[7u] == pattern_byte(kSentinel, 15u)));

    LUISA_INFO("DefaultBlob append/assign test passed.");
}

void test_default_copy_move() {
    LUISA_INFO("Testing DefaultBlob copy/move semantics...");

    DefaultBlob<> source{64u};
    write_pattern(source, kSentinel);
    auto *source_data = source.data();

    // Deep copy construction.
    DefaultBlob<> copy{source};
    expect(static_cast<bool>(copy.size() == source.size()));
    expect(static_cast<bool>(copy.capacity() >= copy.size()));
    expect(static_cast<bool>(copy.data() != source_data)) << "the copy ctor must deep-copy the buffer";
    expect(static_cast<bool>(copy == source));
    expect(verify_pattern(copy, kSentinel));
    copy[0u] = kAlt;
    expect(static_cast<bool>(source[0u] == pattern_byte(kSentinel, 0u))) << "the copy and the source must be independent";
    copy[0u] = pattern_byte(kSentinel, 0u);

    // Copy assignment into an empty blob.
    DefaultBlob<> assigned;
    assigned = source;
    expect(static_cast<bool>(assigned == source));
    expect(static_cast<bool>(assigned.data() != source_data));

    // Copy assignment into a bigger buffer keeps the capacity and replaces the content.
    DefaultBlob<> big{1024u};
    auto big_capacity = big.capacity();
    big = source;
    expect(static_cast<bool>(big.size() == source.size()));
    expect(static_cast<bool>(big.capacity() == big_capacity)) << "the copy assignment must reuse the buffer";
    expect(verify_pattern(big, kSentinel));

    // Self assignment is a no-op.
    auto *big_data = big.data();
    const auto &big_alias = big;
    big = big_alias;
    expect(static_cast<bool>(big.data() == big_data));
    expect(static_cast<bool>(big.capacity() == big_capacity));
    expect(static_cast<bool>(big.size() == source.size()));
    expect(verify_pattern(big, kSentinel));

    // Copying an empty blob produces an empty blob.
    DefaultBlob<> empty;
    DefaultBlob<> empty_copy{empty};
    expect(static_cast<bool>(empty_copy.empty()));
    expect(static_cast<bool>(empty_copy.data() == nullptr));

    // Move construction is O(1) and leaves the source empty.
    DefaultBlob<> movable{32u};
    write_pattern(movable, kAlt);
    auto *movable_data = movable.data();
    auto movable_size = movable.size();
    DefaultBlob<> moved{std::move(movable)};
    expect(static_cast<bool>(moved.data() == movable_data)) << "move construction must steal the buffer";
    expect(static_cast<bool>(moved.size() == movable_size));
    expect(static_cast<bool>(moved.capacity() == movable_size)) << "move construction must steal the capacity";
    expect(verify_pattern(moved, kAlt));
    expect(static_cast<bool>(movable.data() == nullptr));
    expect(static_cast<bool>(movable.size() == 0u));
    expect(static_cast<bool>(movable.capacity() == 0u));
    expect(static_cast<bool>(movable.empty()));
    movable.resize(8u);   // the moved-from blob is reusable
    expect(static_cast<bool>(movable.size() == 8u));
    expect(static_cast<bool>(movable.data() != nullptr));

    // Move assignment steals the buffer and drops the previous one.
    DefaultBlob<> stolen{16u};
    write_pattern(stolen, kSentinel);
    auto *stolen_data = stolen.data();
    DefaultBlob<> target{256u};
    target = std::move(stolen);
    expect(static_cast<bool>(target.data() == stolen_data)) << "move assignment must steal the buffer";
    expect(static_cast<bool>(target.size() == 16u));
    expect(verify_pattern(target, kSentinel));
    expect(static_cast<bool>(stolen.empty()));
    expect(static_cast<bool>(stolen.data() == nullptr));
    expect(static_cast<bool>(stolen.capacity() == 0u));

    // Self move assignment is guarded (no pointer laundering, no self-destroy).
    auto &&target_alias = target;
    target = std::move(target_alias);
    expect(static_cast<bool>(target.data() == stolen_data));
    expect(static_cast<bool>(target.size() == 16u));
    expect(verify_pattern(target, kSentinel));

    LUISA_INFO("DefaultBlob copy/move test passed.");
}

void test_default_shrink_to_fit_and_reset() {
    LUISA_INFO("Testing DefaultBlob shrink_to_fit()/reset()...");

    DefaultBlob<> blob{1024u};
    write_pattern(blob, kSentinel);
    expect(static_cast<bool>(blob.capacity() == 1024u));

    blob.resize(100u);
    expect(static_cast<bool>(blob.size() == 100u));
    blob.shrink_to_fit();
    expect(static_cast<bool>(blob.size() == 100u));
    expect(static_cast<bool>(blob.capacity() == 112u)) << "shrink_to_fit() must round the capacity up to 16";
    expect(verify_pattern(blob, kSentinel, 100u)) << "shrink_to_fit() must preserve the payload";

    // shrink_to_fit() on an already exact blob is a no-op.
    auto *data = blob.data();
    blob.shrink_to_fit();
    expect(static_cast<bool>(blob.data() == data));
    expect(static_cast<bool>(blob.capacity() == 112u));

    // An empty blob frees its buffer.
    DefaultBlob<> empty_buffer{64u};
    expect(static_cast<bool>(empty_buffer.capacity() == 64u));
    empty_buffer.clear();
    empty_buffer.shrink_to_fit();
    expect(static_cast<bool>(empty_buffer.data() == nullptr)) << "shrink_to_fit() must free the buffer of an empty blob";
    expect(static_cast<bool>(empty_buffer.capacity() == 0u));

    // reset() drops everything and the blob stays usable.
    DefaultBlob<> reset_blob{128u};
    write_pattern(reset_blob, kAlt);
    reset_blob.reset();
    expect(static_cast<bool>(reset_blob.data() == nullptr));
    expect(static_cast<bool>(reset_blob.size() == 0u));
    expect(static_cast<bool>(reset_blob.capacity() == 0u));
    expect(static_cast<bool>(reset_blob.empty()));
    reset_blob.resize(16u);
    write_pattern(reset_blob, kAlt);
    expect(static_cast<bool>(reset_blob.size() == 16u));
    expect(verify_pattern(reset_blob, kAlt));

    LUISA_INFO("DefaultBlob shrink_to_fit()/reset() test passed.");
}

// ---------------------------------------------------------------------------
// Arena mode
// ---------------------------------------------------------------------------

void test_arena_lazy_construction() {
    LUISA_INFO("Testing BlobArena lazy construction...");

    BlobArena arena;
    expect(static_cast<bool>(arena.capacity_bytes() == 0u)) << "the arena must be lazy";
    expect(static_cast<bool>(arena.block_count() == 0u));
    expect(static_cast<bool>(arena.used_bytes() == 0u));

    // Zero-sized requests never open a slab.
    expect(static_cast<bool>(arena.allocate(0u) == nullptr));
    expect(static_cast<bool>(arena.allocate(0u, 64u) == nullptr));
    expect(static_cast<bool>(arena.block_count() == 0u));
    expect(static_cast<bool>(arena.capacity_bytes() == 0u));
    expect(static_cast<bool>(arena.used_bytes() == 0u));

    // An initial block size of 0 falls back to the default.
    BlobArena fallback{0u};
    expect(static_cast<bool>(fallback.block_count() == 0u));
    auto *ptr = fallback.allocate(1u);
    expect(static_cast<bool>(ptr != nullptr));
    expect(static_cast<bool>(fallback.block_count() == 1u));
    expect(static_cast<bool>(fallback.capacity_bytes() == BlobArena::kDefaultBlockSize));
    expect(static_cast<bool>(fallback.used_bytes() == 1u));
    expect(is_aligned(ptr, BlobArena::kDefaultAlignment));

    LUISA_INFO("BlobArena lazy construction test passed.");
}

void test_arena_fragment_alignment() {
    LUISA_INFO("Testing BlobArena fragment carving and alignment...");

    BlobArena arena;
    constexpr std::array<size_t, 5u> alignments{8u, 32u, 64u, 256u, 4096u};
    constexpr auto fragment_size = size_t{48u};
    std::vector<Fragment> fragments;
    fragments.reserve(alignments.size());

    for (auto alignment : alignments) {
        auto *ptr = arena.allocate(fragment_size, alignment);
        expect(static_cast<bool>(ptr != nullptr));
        expect(is_aligned(ptr, alignment)) << "an arena fragment is misaligned";
        std::memset(ptr, static_cast<int>(alignment & 0xFFu), fragment_size);
        fragments.push_back(Fragment{ptr, fragment_size});
    }

    // Distinct, non-overlapping fragments.
    for (auto i = 0u; i < fragments.size(); i++) {
        for (auto j = i + 1u; j < fragments.size(); j++) {
            expect(!overlaps(fragments[i], fragments[j])) << "BlobArena handed out overlapping fragments";
        }
    }

    expect(static_cast<bool>(arena.block_count() == 1u)) << "all the small fragments must live in one slab";
    expect(static_cast<bool>(arena.used_bytes() == alignments.size() * fragment_size))
        << "used_bytes() must count the requested bytes";
    expect(static_cast<bool>(arena.capacity_bytes() >= arena.used_bytes()));

    // The payloads are independent.
    for (auto i = 0u; i < fragments.size(); i++) {
        expect(all_bytes_equal(fragments[i].data, fragment_size, static_cast<int>(alignments[i] & 0xFFu)))
            << "a fragment was overwritten by a neighbouring allocation";
    }

    LUISA_INFO("BlobArena fragment alignment test passed.");
}

void test_arena_blob_basic() {
    LUISA_INFO("Testing ArenaBlob basic operations...");

    BlobArena arena;

    ArenaBlob<> empty{arena};
    expect(static_cast<bool>(empty.arena() == &arena));
    expect(static_cast<bool>(empty.data() == nullptr));
    expect(static_cast<bool>(empty.size() == 0u));
    expect(static_cast<bool>(empty.capacity() == 0u));
    expect(static_cast<bool>(empty.empty()));
    expect(static_cast<bool>(empty.alignment() == 16u));
    expect(static_cast<bool>(arena.block_count() == 0u)) << "an empty arena blob must not allocate";

    ArenaBlob<> blob{arena, 32u};
    expect(static_cast<bool>(blob.size() == 32u));
    expect(static_cast<bool>(blob.capacity() >= blob.size()));
    expect(static_cast<bool>(blob.data() != nullptr));
    expect(is_aligned(blob.data(), 16u));
    expect(static_cast<bool>(arena.block_count() == 1u));
    expect(static_cast<bool>(arena.used_bytes() == 32u));
    write_pattern(blob, kSentinel);
    expect(verify_pattern(blob, kSentinel));

    // A custom runtime alignment is honoured per blob.
    ArenaBlob<> aligned_256{arena, 16u, 256u};
    expect(static_cast<bool>(aligned_256.alignment() == 256u));
    expect(is_aligned(aligned_256.data(), 256u)) << "the per-blob alignment was ignored";
    expect(static_cast<bool>(arena.used_bytes() == 48u));

    // Several blobs carved from the same arena stay independent and disjoint.
    ArenaBlob<> second{arena, 64u};
    expect(!overlaps(Fragment{blob.data(), blob.size()}, Fragment{second.data(), second.size()}));
    expect(!overlaps(Fragment{aligned_256.data(), aligned_256.size()}, Fragment{second.data(), second.size()}));
    second.fill(kAlt);
    expect(all_equal(second, kAlt));
    expect(verify_pattern(blob, kSentinel)) << "writing to one blob corrupted another one";

    // push/pop/front/back work on arena fragments as well.
    ArenaBlob<> stack{arena, 8u};
    stack.fill(kSentinel);
    stack.resize(4u);
    stack.push_back(kAlt);
    expect(static_cast<bool>(stack.size() == 5u));
    expect(static_cast<bool>(stack.back() == kAlt));
    expect(static_cast<bool>(stack.front() == kSentinel));
    stack.pop_back();
    expect(static_cast<bool>(stack.size() == 4u));
    expect(all_equal(stack, kSentinel, 0u, 4u));

    LUISA_INFO("ArenaBlob basic test passed.");
}

void test_arena_blob_in_place_expansion() {
    LUISA_INFO("Testing ArenaBlob in-place expansion...");

    BlobArena arena;

    // Growing the tip fragment keeps the address: no copy, no new fragment.
    ArenaBlob<> tip{arena, 16u};
    auto *tip_data = tip.data();
    auto used_before = arena.used_bytes();
    tip.fill(kSentinel);
    tip.resize(64u);
    expect(static_cast<bool>(tip.data() == tip_data)) << "the tip fragment must grow in place";
    expect(static_cast<bool>(tip.size() == 64u));
    expect(static_cast<bool>(tip.capacity() == 64u)) << "an in-place expansion grows the capacity exactly";
    expect(static_cast<bool>(arena.used_bytes() == used_before + 48u));
    expect(all_equal(tip, kSentinel, 0u, 16u)) << "the in-place expansion corrupted the payload";

    // Growing a non-tip fragment allocates a fresh fragment and preserves the bytes.
    BlobArena second_arena;
    ArenaBlob<> first{second_arena, 16u};
    first.fill(kSentinel);
    auto *first_data = first.data();
    ArenaBlob<> blocker{second_arena, 16u};   // `first` is no longer the tip
    first.resize(64u);
    expect(static_cast<bool>(first.data() != first_data)) << "a non-tip fragment must be re-allocated";
    expect(static_cast<bool>(first.size() == 64u));
    expect(static_cast<bool>(first.capacity() >= 64u));
    expect(all_equal(first, kSentinel, 0u, 16u)) << "the relocation must copy the payload";
    expect(static_cast<bool>(second_arena.used_bytes() == 16u + 16u + first.capacity()));
    expect(!overlaps(Fragment{first.data(), first.size()}, Fragment{blocker.data(), blocker.size()}));

    // enlarge_by() keeps the old bytes and returns the first new one.
    BlobArena third_arena;
    ArenaBlob<> enlarged{third_arena, 32u};
    enlarged.fill(kSentinel);
    auto *tail = enlarged.enlarge_by(32u);
    expect(static_cast<bool>(enlarged.size() == 64u));
    expect(static_cast<bool>(tail == enlarged.data() + 32u));
    expect(all_equal(enlarged, kSentinel, 0u, 32u));

    LUISA_INFO("ArenaBlob in-place expansion test passed.");
}

void test_arena_multi_block_and_oversized() {
    LUISA_INFO("Testing BlobArena multi-block growth and oversized allocations...");

    BlobArena arena{1024u};   // 1 KiB slabs
    auto *first = arena.allocate(512u);
    expect(static_cast<bool>(first != nullptr));
    expect(static_cast<bool>(arena.block_count() == 1u));
    expect(static_cast<bool>(arena.capacity_bytes() == 1024u));
    expect(static_cast<bool>(arena.used_bytes() == 512u));

    auto *second = arena.allocate(512u);
    expect(static_cast<bool>(second != nullptr));
    expect(static_cast<bool>(second != first));
    expect(static_cast<bool>(arena.block_count() == 1u)) << "the second half must fit in the first slab";
    expect(static_cast<bool>(arena.used_bytes() == 1024u));

    // The first slab is exhausted: a third fragment opens a second slab.
    auto *third = arena.allocate(256u);
    expect(static_cast<bool>(third != nullptr));
    expect(static_cast<bool>(arena.block_count() == 2u));
    expect(static_cast<bool>(arena.capacity_bytes() == 3072u));
    expect(static_cast<bool>(arena.used_bytes() == 1280u));
    expect(!overlaps(Fragment{first, 512u}, Fragment{third, 256u}));
    expect(!overlaps(Fragment{second, 512u}, Fragment{third, 256u}));

    std::memset(first, 0x11, 512u);
    std::memset(second, 0x22, 512u);
    std::memset(third, 0x33, 256u);
    expect(all_bytes_equal(first, 512u, 0x11));
    expect(all_bytes_equal(second, 512u, 0x22));
    expect(all_bytes_equal(third, 256u, 0x33));

    // --- oversized one-off allocation --------------------------------------
    auto blocks_before = arena.block_count();
    auto capacity_before = arena.capacity_bytes();
    constexpr auto big_size = size_t{64u * 1024u};
    auto *big = arena.allocate(big_size);
    expect(static_cast<bool>(big != nullptr));
    expect(static_cast<bool>(arena.block_count() == blocks_before + 1u));
    expect(static_cast<bool>(arena.capacity_bytes() == capacity_before + big_size));
    expect(is_aligned(big, 16u));
    std::memset(big, 0x7E, big_size);
    expect(!overlaps(Fragment{big, big_size}, Fragment{third, 256u}));

    // A subsequent small allocation must reuse the free space of an existing
    // block instead of opening yet another slab, and must not touch the big one.
    auto used_before_small = arena.used_bytes();
    auto *small = arena.allocate(128u);
    expect(static_cast<bool>(small != nullptr));
    expect(static_cast<bool>(arena.block_count() == blocks_before + 1u))
        << "the arena opened a new slab instead of reusing the free space of an existing one";
    expect(static_cast<bool>(arena.used_bytes() == used_before_small + 128u));
    expect(is_aligned(small, 16u));
    expect(!is_inside(Fragment{big, big_size}, small)) << "the small allocation was carved out of the oversized slab";
    expect(!overlaps(Fragment{small, 128u}, Fragment{big, big_size}));
    expect(!overlaps(Fragment{small, 128u}, Fragment{third, 256u}));

    std::memset(small, 0x2B, 128u);
    expect(all_bytes_equal(small, 128u, 0x2B));
    expect(all_bytes_equal(big, big_size, 0x7E)) << "the oversized fragment was corrupted";
    expect(all_bytes_equal(first, 512u, 0x11));
    expect(all_bytes_equal(second, 512u, 0x22));
    expect(all_bytes_equal(third, 256u, 0x33));

    LUISA_INFO("BlobArena multi-block/oversized test passed.");
}

void test_arena_reset_and_release() {
    LUISA_INFO("Testing BlobArena reset() and release()...");

    BlobArena arena{1024u};
    constexpr std::array<size_t, 3u> sizes{512u, 512u, 256u};
    std::array<std::byte *, 3u> first_pass{};
    for (auto i = 0u; i < sizes.size(); i++) {
        first_pass[i] = arena.allocate(sizes[i]);
        expect(static_cast<bool>(first_pass[i] != nullptr));
        std::memset(first_pass[i], static_cast<int>(0x40u + i), sizes[i]);
    }
    auto block_count = arena.block_count();
    auto capacity = arena.capacity_bytes();
    expect(static_cast<bool>(block_count == 2u));

    arena.reset();
    expect(static_cast<bool>(arena.used_bytes() == 0u)) << "reset() must rewind the bump offsets";
    expect(static_cast<bool>(arena.capacity_bytes() == capacity)) << "reset() must keep the slabs alive";
    expect(static_cast<bool>(arena.block_count() == block_count));

    // The second pass must reuse the very same slabs: no new heap allocation at all.
    std::array<std::byte *, 3u> second_pass{};
    for (auto i = 0u; i < sizes.size(); i++) {
        second_pass[i] = arena.allocate(sizes[i]);
        expect(static_cast<bool>(second_pass[i] != nullptr));
        expect(static_cast<bool>(second_pass[i] == first_pass[i])) << "reset() must rewind the bump offsets";
    }
    expect(static_cast<bool>(arena.block_count() == block_count)) << "reset() did not reuse the existing slabs";
    expect(static_cast<bool>(arena.capacity_bytes() == capacity));
    expect(static_cast<bool>(arena.used_bytes() == 1280u));

    // The reused memory is fully usable.
    for (auto i = 0u; i < sizes.size(); i++) {
        std::memset(second_pass[i], static_cast<int>(0x50u + i), sizes[i]);
    }
    for (auto i = 0u; i < sizes.size(); i++) {
        expect(all_bytes_equal(second_pass[i], sizes[i], static_cast<int>(0x50u + i)));
    }

    // release() returns every slab to the allocator.
    arena.release();
    expect(static_cast<bool>(arena.capacity_bytes() == 0u));
    expect(static_cast<bool>(arena.block_count() == 0u));
    expect(static_cast<bool>(arena.used_bytes() == 0u));

    // ... and the arena is still usable afterwards.
    auto *reused = arena.allocate(64u, 64u);
    expect(static_cast<bool>(reused != nullptr));
    expect(is_aligned(reused, 64u));
    expect(static_cast<bool>(arena.block_count() == 1u));
    expect(static_cast<bool>(arena.used_bytes() == 64u));
    expect(static_cast<bool>(arena.capacity_bytes() >= 64u));
    std::memset(reused, 0x66, 64u);
    expect(all_bytes_equal(reused, 64u, 0x66));

    LUISA_INFO("BlobArena reset()/release() test passed.");
}

void test_arena_move() {
    LUISA_INFO("Testing BlobArena move semantics...");

    // Move construction steals the slabs, the fragments stay valid.
    BlobArena arena{2048u};
    auto *fragment = arena.allocate(64u, 32u);
    expect(static_cast<bool>(fragment != nullptr));
    std::memset(fragment, 0x3A, 64u);
    auto capacity = arena.capacity_bytes();
    auto used = arena.used_bytes();
    expect(static_cast<bool>(capacity == 2048u));

    BlobArena moved{std::move(arena)};
    expect(static_cast<bool>(moved.block_count() == 1u));
    expect(static_cast<bool>(moved.capacity_bytes() == capacity));
    expect(static_cast<bool>(moved.used_bytes() == used));
    expect(all_bytes_equal(fragment, 64u, 0x3A)) << "moving the arena must not move its slabs";

    expect(static_cast<bool>(arena.block_count() == 0u)) << "the moved-from arena must be empty";
    expect(static_cast<bool>(arena.capacity_bytes() == 0u));
    expect(static_cast<bool>(arena.used_bytes() == 0u));

    // The moved-from arena is reusable.
    auto *reused = arena.allocate(32u);
    expect(static_cast<bool>(reused != nullptr));
    expect(static_cast<bool>(arena.block_count() == 1u));
    expect(static_cast<bool>(arena.used_bytes() == 32u));

    // Move assignment releases the destination slabs first.
    BlobArena target{4096u};
    auto *dropped = target.allocate(128u);
    expect(static_cast<bool>(dropped != nullptr));
    expect(static_cast<bool>(target.capacity_bytes() == 4096u));

    target = std::move(moved);
    expect(static_cast<bool>(target.block_count() == 1u));
    expect(static_cast<bool>(target.capacity_bytes() == capacity));
    expect(static_cast<bool>(target.used_bytes() == used));
    expect(all_bytes_equal(fragment, 64u, 0x3A));
    expect(static_cast<bool>(moved.block_count() == 0u));
    expect(static_cast<bool>(moved.capacity_bytes() == 0u));
    expect(static_cast<bool>(moved.used_bytes() == 0u));

    // The moved-into arena keeps working (and keeps growing into new slabs).
    auto *grown = target.allocate(8192u);
    expect(static_cast<bool>(grown != nullptr));
    expect(static_cast<bool>(target.block_count() == 2u));
    expect(all_bytes_equal(fragment, 64u, 0x3A));

    LUISA_INFO("BlobArena move semantics test passed.");
}

void test_arena_blob_unbound_bind_copy_move() {
    LUISA_INFO("Testing unbound ArenaBlob, bind_arena() and copy/move...");

    ArenaBlob<> unbound;
    expect(static_cast<bool>(unbound.arena() == nullptr));
    expect(static_cast<bool>(unbound.data() == nullptr));
    expect(static_cast<bool>(unbound.size() == 0u));
    expect(static_cast<bool>(unbound.capacity() == 0u));
    expect(static_cast<bool>(unbound.empty()));
    expect(static_cast<bool>(unbound.alignment() == 16u));

    BlobArena arena;
    unbound.bind_arena(arena);
    expect(static_cast<bool>(unbound.arena() == &arena));
    expect(static_cast<bool>(unbound.data() == nullptr));
    expect(static_cast<bool>(unbound.empty()));

    unbound.resize(32u);
    expect(static_cast<bool>(unbound.size() == 32u));
    expect(static_cast<bool>(unbound.data() != nullptr));
    write_pattern(unbound, kSentinel);
    expect(static_cast<bool>(arena.used_bytes() == 32u));

    // bind_arena() drops the previously viewed fragment.
    ArenaBlob<> rebound;
    rebound.bind_arena(arena, 64u);
    expect(static_cast<bool>(rebound.arena() == &arena));
    expect(static_cast<bool>(rebound.alignment() == 64u));
    rebound.resize(16u);
    expect(is_aligned(rebound.data(), 64u));
    rebound.bind_arena(arena);
    expect(static_cast<bool>(rebound.alignment() == 16u));
    expect(static_cast<bool>(rebound.data() == nullptr));
    expect(static_cast<bool>(rebound.size() == 0u));
    expect(static_cast<bool>(rebound.capacity() == 0u));

    // Copy construction allocates a fresh fragment in the same arena.
    ArenaBlob<> copy{unbound};
    expect(static_cast<bool>(copy.arena() == &arena));
    expect(static_cast<bool>(copy.size() == unbound.size()));
    expect(static_cast<bool>(copy.data() != unbound.data())) << "the copy ctor must carve a new fragment";
    expect(static_cast<bool>(copy == unbound));
    expect(verify_pattern(copy, kSentinel));
    copy[0u] = kAlt;
    expect(static_cast<bool>(unbound[0u] == pattern_byte(kSentinel, 0u))) << "the copies must be independent";
    copy[0u] = pattern_byte(kSentinel, 0u);   // restore, the move section below compares with `unbound`

    // Copy assignment into an unbound blob adopts the source arena.
    ArenaBlob<> assigned;
    assigned = unbound;
    expect(static_cast<bool>(assigned.arena() == &arena));
    expect(static_cast<bool>(assigned == unbound));
    expect(verify_pattern(assigned, kSentinel));

    // Copy assignment into a bound blob keeps its own arena.
    ArenaBlob<> bound{arena, 8u};
    bound = unbound;
    expect(static_cast<bool>(bound.arena() == &arena));
    expect(static_cast<bool>(bound.size() == unbound.size()));
    expect(verify_pattern(bound, kSentinel));

    // Move construction keeps the fragment address and empties the source.
    auto *copy_data = copy.data();
    ArenaBlob<> moved{std::move(copy)};
    expect(static_cast<bool>(moved.data() == copy_data)) << "moving an arena blob must not copy the fragment";
    expect(static_cast<bool>(moved.size() == unbound.size()));
    expect(static_cast<bool>(copy.data() == nullptr));
    expect(static_cast<bool>(copy.size() == 0u));
    expect(static_cast<bool>(copy.capacity() == 0u));
    expect(static_cast<bool>(copy.empty()));

    // Move assignment.
    auto *moved_data = moved.data();
    ArenaBlob<> move_assigned;
    move_assigned = std::move(moved);
    expect(static_cast<bool>(move_assigned.data() == moved_data));
    expect(static_cast<bool>(move_assigned.arena() == &arena));
    expect(static_cast<bool>(move_assigned == unbound));
    expect(static_cast<bool>(moved.data() == nullptr));
    expect(static_cast<bool>(moved.empty()));

    // reset() only drops the view, the arena keeps the memory.
    auto used_before_reset = arena.used_bytes();
    move_assigned.reset();
    expect(static_cast<bool>(move_assigned.data() == nullptr));
    expect(static_cast<bool>(move_assigned.size() == 0u));
    expect(static_cast<bool>(move_assigned.capacity() == 0u));
    expect(static_cast<bool>(move_assigned.arena() == &arena));
    expect(static_cast<bool>(arena.used_bytes() == used_before_reset)) << "reset() must not free arena memory";

    // shrink_to_fit() is documented as a no-op for arena fragments.
    ArenaBlob<> no_shrink{arena, 16u};
    auto *no_shrink_data = no_shrink.data();
    no_shrink.shrink_to_fit();
    expect(static_cast<bool>(no_shrink.data() == no_shrink_data));

    LUISA_INFO("Unbound ArenaBlob / bind_arena() / copy-move test passed.");
}

void test_arena_blob_self_aliasing() {
    LUISA_INFO("Testing ArenaBlob self-aliasing append()/assign()...");

    BlobArena arena;

    // Append a slice of itself while spare capacity remains: no relocation.
    ArenaBlob<> spare{arena, 32u};
    write_pattern(spare, kSentinel);
    spare.resize(8u);
    auto *spare_data = spare.data();
    auto spare_capacity = spare.capacity();
    spare.append(spare.data(), 8u);
    expect(static_cast<bool>(spare.size() == 16u));
    expect(static_cast<bool>(spare.data() == spare_data)) << "a non-relocating append must not move the fragment";
    expect(static_cast<bool>(spare.capacity() == spare_capacity));
    expect(verify_pattern(spare, kSentinel, 8u));
    for (auto i = 0u; i < 8u; i++) {
        expect(static_cast<bool>(spare[8u + i] == spare[i]));
    }

    // Append a slice of itself when a relocation is required: the tail is
    // duplicated from the copy of the payload made by the relocation.
    BlobArena relocating_arena;
    ArenaBlob<> relocating{relocating_arena, 16u};
    write_pattern(relocating, kSentinel);
    auto *relocating_data = relocating.data();
    ArenaBlob<> blocker{relocating_arena, 16u};   // forces a fresh fragment
    relocating.append(relocating.data() + 4u, 8u);
    expect(static_cast<bool>(relocating.size() == 24u));
    expect(static_cast<bool>(relocating.data() != relocating_data)) << "the append should have relocated";
    expect(verify_pattern(relocating, kSentinel, 16u)) << "the relocation corrupted the payload";
    for (auto i = 0u; i < 8u; i++) {
        expect(static_cast<bool>(relocating[16u + i] == relocating[4u + i]));
    }

    // The span overload of append() works for arena blobs too.
    const auto source = make_pattern<4>(kAlt);
    ArenaBlob<> from_span{arena, 4u};
    from_span.append(luisa::span<const std::byte>{source.data(), source.size()});
    expect(static_cast<bool>(from_span.size() == 8u));
    expect(static_cast<bool>(std::memcmp(from_span.data() + 4u, source.data(), 4u) == 0));

    // Self-aliasing assign.
    ArenaBlob<> self_assign{arena, 16u};
    write_pattern(self_assign, kSentinel);
    auto *self_assign_data = self_assign.data();
    self_assign.assign(self_assign.data() + 8u, 8u);
    expect(static_cast<bool>(self_assign.size() == 8u));
    expect(static_cast<bool>(self_assign.data() == self_assign_data));
    expect(static_cast<bool>(self_assign[0u] == pattern_byte(kSentinel, 8u)));
    expect(static_cast<bool>(self_assign[7u] == pattern_byte(kSentinel, 15u)));

    LUISA_INFO("ArenaBlob self-aliasing test passed.");
}

void test_arena_blob_no_zero_initialization() {
    LUISA_INFO("Testing ArenaBlob growth without zero-initialization...");

    BlobArena arena;
    ArenaBlob<> blob{arena, 64u};
    blob.fill(kSentinel);

    blob.clear();
    expect(static_cast<bool>(blob.empty()));
    blob.resize(64u);
    expect(all_equal(blob, kSentinel)) << "resize() must not zero-initialize an arena fragment";

    blob.resize(16u);
    blob.resize(64u);
    expect(all_equal(blob, kSentinel)) << "resize() zero-initialized the arena fragment";

    // resize(size, fill) only fills the new tail; the grown prefix is untouched.
    blob.resize(96u, kAlt);
    expect(all_equal(blob, kSentinel, 0u, 64u)) << "resize(n, v) modified the existing bytes";
    expect(all_equal(blob, kAlt, 64u, 96u)) << "resize(n, v) must fill the new bytes";

    // zero()/fill() act on the logical range only.
    blob.zero();
    expect(all_equal(blob, std::byte{0x00}));
    blob.fill(kAlt);
    expect(all_equal(blob, kAlt));

    // A relocated blob keeps the payload but does not zero the new fragment.
    BlobArena second_arena;
    ArenaBlob<> first{second_arena, 16u};
    first.fill(kSentinel);
    ArenaBlob<> blocker{second_arena, 16u};
    first.resize(48u);
    expect(all_equal(first, kSentinel, 0u, 16u)) << "the relocation must copy the payload";
    expect(static_cast<bool>(first.size() == 48u));

    LUISA_INFO("ArenaBlob no-zero-initialization test passed.");
}

// ---------------------------------------------------------------------------
// Fixed allocator mode
// ---------------------------------------------------------------------------

template<size_t Capacity, size_t Alignment>
void check_fixed_blob_layout() {
    FixedBlob<Capacity, Alignment> blob;
    expect(static_cast<bool>(blob.capacity() == Capacity)) << "the fixed capacity must be the template parameter";
    expect(static_cast<bool>(blob.alignment() == Alignment));
    expect(static_cast<bool>(blob.size() == 0u));
    expect(static_cast<bool>(blob.empty()));
    expect(static_cast<bool>(blob.data() != nullptr));
    expect(is_aligned(blob.data(), Alignment)) << "the inline storage is misaligned";

    // The storage has to live inside the blob object itself.
    auto object_begin = reinterpret_cast<uintptr_t>(&blob);
    auto object_end = object_begin + sizeof(blob);
    auto storage = reinterpret_cast<uintptr_t>(blob.data());
    expect(storage >= object_begin && storage < object_end)
        << "FixedBlob must keep its storage inline";
    expect(storage + Capacity <= object_end) << "the inline storage must not escape the object";

    // The blob works after being moved around: the storage moves with it.
    blob.resize(Capacity);
    expect(static_cast<bool>(blob.size() == Capacity));
    auto after_begin = reinterpret_cast<uintptr_t>(&blob);
    expect(static_cast<bool>(reinterpret_cast<uintptr_t>(blob.data()) >= after_begin));
    expect(static_cast<bool>(reinterpret_cast<uintptr_t>(blob.data()) < after_begin + sizeof(blob)));
}

void test_fixed_blob_layout() {
    LUISA_INFO("Testing FixedBlob layout and alignment...");
    check_fixed_blob_layout<64u, 16u>();
    check_fixed_blob_layout<64u, 64u>();
    check_fixed_blob_layout<256u, 256u>();
    LUISA_INFO("FixedBlob layout test passed.");
}

void test_fixed_blob_operations() {
    LUISA_INFO("Testing FixedBlob container operations...");

    // Sized construction.
    FixedBlob<64> blob{16u};
    expect(static_cast<bool>(blob.size() == 16u));
    expect(static_cast<bool>(blob.capacity() == 64u));
    expect(static_cast<bool>(!blob.empty()));

    // resize()/enlarge_by() inside the inline storage.
    blob.fill(kSentinel);
    blob.resize(32u);
    blob.fill(kSentinel);   // poison the newly visible bytes as well
    auto *tail = blob.enlarge_by(16u);
    expect(static_cast<bool>(blob.size() == 48u));
    expect(static_cast<bool>(tail == blob.data() + 32u)) << "enlarge_by() must return the first new byte";
    expect(all_equal(blob, kSentinel, 0u, 32u)) << "enlarge_by() modified the existing prefix";

    // reserve() cannot exceed the fixed capacity but is accepted for the exact size.
    blob.reserve(64u);
    expect(static_cast<bool>(blob.capacity() == 64u));

    // push_back()/pop_back()/front()/back()/operator[].
    blob.clear();
    for (auto i = 0u; i < 8u; i++) { blob.push_back(static_cast<std::byte>(i)); }
    expect(static_cast<bool>(blob.size() == 8u));
    expect(static_cast<bool>(blob.front() == std::byte{0x00}));
    expect(static_cast<bool>(blob.back() == std::byte{0x07}));
    expect(static_cast<bool>(blob[3u] == std::byte{0x03}));
    blob[3u] = kAlt;
    expect(static_cast<bool>(blob[3u] == kAlt));
    blob[3u] = static_cast<std::byte>(3);   // restore for the iterator walk below
    blob.pop_back();
    expect(static_cast<bool>(blob.size() == 7u));
    expect(static_cast<bool>(blob.back() == std::byte{0x06}));

    // Iterators.
    auto expected = size_t{0u};
    for (auto byte : blob) {
        expect(static_cast<bool>(byte == static_cast<std::byte>(expected)));
        expected++;
    }
    expect(static_cast<bool>(expected == blob.size()));
    expect(static_cast<bool>(std::distance(blob.cbegin(), blob.cend()) == 7));

    // append()/assign(), including self-aliasing.
    const auto source = make_pattern<4>(kSentinel);
    blob.clear();
    blob.append(source.data(), source.size());
    expect(static_cast<bool>(blob.size() == 4u));
    blob.append(luisa::span<const std::byte>{source.data(), source.size()});
    expect(static_cast<bool>(blob.size() == 8u));
    expect(static_cast<bool>(std::memcmp(blob.data(), source.data(), 4u) == 0));
    expect(static_cast<bool>(std::memcmp(blob.data() + 4u, source.data(), 4u) == 0));

    auto *data = blob.data();
    blob.append(blob.data(), 8u);   // self-aliasing, no relocation is possible
    expect(static_cast<bool>(blob.size() == 16u));
    expect(static_cast<bool>(blob.data() == data)) << "the inline storage must never move";
    for (auto i = 0u; i < 8u; i++) {
        expect(static_cast<bool>(blob[8u + i] == blob[i]));
    }

    blob.assign(source.data(), 4u);
    expect(static_cast<bool>(blob.size() == 4u));
    expect(static_cast<bool>(std::memcmp(blob.data(), source.data(), 4u) == 0));

    // Self-aliasing assign (the slice has to live inside [data(), data() + size())).
    blob.clear();
    blob.resize(16u);
    write_pattern(blob, kAlt);
    auto *inline_storage = blob.data();
    blob.assign(blob.data() + 8u, 8u);
    expect(static_cast<bool>(blob.size() == 8u));
    expect(static_cast<bool>(blob.data() == inline_storage));
    expect(static_cast<bool>(blob[0u] == pattern_byte(kAlt, 8u)));
    expect(static_cast<bool>(blob[7u] == pattern_byte(kAlt, 15u)));

    blob.assign(static_cast<const void *>(nullptr), 0u);
    expect(static_cast<bool>(blob.empty()));
    expect(static_cast<bool>(blob.capacity() == 64u));

    // Span views.
    blob.assign(source.data(), source.size());
    auto span = blob.span();
    expect(static_cast<bool>(span.size() == 4u));
    expect(static_cast<bool>(span.data() == blob.data()));
    auto rest = blob.subspan(1u);
    expect(static_cast<bool>(rest.size() == 3u));
    expect(static_cast<bool>(rest.data() == blob.data() + 1u));
    auto slice = blob.subspan(1u, 2u);
    expect(static_cast<bool>(slice.size() == 2u));
    expect(static_cast<bool>(slice[0u] == blob[1u]));
    expect(static_cast<bool>(blob.subspan(4u).empty()));
    auto explicit_span = static_cast<luisa::span<std::byte>>(blob);
    expect(static_cast<bool>(explicit_span.size() == blob.size()));
    const auto &const_blob = blob;
    expect(static_cast<bool>(static_cast<luisa::span<const std::byte>>(const_blob).size() == blob.size()));

    // as_span<T>() over the inline storage.
    FixedBlob<64> words{8u};
    auto words_32 = words.as_span<uint32_t>();
    expect(static_cast<bool>(words_32.size() == 2u));
    words_32[0u] = 0x11223344u;
    words_32[1u] = 0x55667788u;
    expect(static_cast<bool>(words_32[0u] == 0x11223344u));
    expect(static_cast<bool>(words_32[1u] == 0x55667788u));
    auto words_64 = words.as_span<uint64_t>();
    expect(static_cast<bool>(words_64.size() == 1u));
    expect(static_cast<bool>(std::memcmp(words_64.data(), words.data(), 8u) == 0))
        << "as_span<uint64_t>() must view the very same bytes";

    // clear()/reset() keep the inline storage.
    auto *storage = blob.data();
    blob.clear();
    expect(static_cast<bool>(blob.empty()));
    expect(static_cast<bool>(blob.capacity() == 64u));
    expect(static_cast<bool>(blob.data() == storage));
    blob.resize(4u);
    blob.reset();
    expect(static_cast<bool>(blob.empty()));
    expect(static_cast<bool>(blob.size() == 0u));
    expect(static_cast<bool>(blob.capacity() == 64u)) << "reset() must retain the inline storage";
    expect(static_cast<bool>(blob.data() == storage));

    // shrink_to_fit() is a no-op for the inline storage.
    blob.shrink_to_fit();
    expect(static_cast<bool>(blob.capacity() == 64u));

    // Copy-from-memory / copy-from-span construction.
    FixedBlob<64> from_memory{source.data(), source.size()};
    expect(static_cast<bool>(from_memory.size() == source.size()));
    expect(static_cast<bool>(std::memcmp(from_memory.data(), source.data(), source.size()) == 0));
    FixedBlob<64> from_span{luisa::span<const std::byte>{source.data(), source.size()}};
    expect(static_cast<bool>(from_span == from_memory));

    LUISA_INFO("FixedBlob operations test passed.");
}

void test_fixed_blob_copy_move() {
    LUISA_INFO("Testing FixedBlob copy/move semantics...");

    FixedBlob<64> source{16u};
    write_pattern(source, kSentinel);

    FixedBlob<64> copy{source};
    expect(static_cast<bool>(copy.size() == source.size()));
    expect(static_cast<bool>(copy.capacity() == 64u));
    expect(static_cast<bool>(copy == source));
    expect(static_cast<bool>(copy.data() != source.data())) << "the inline storages must be distinct";
    expect(verify_pattern(copy, kSentinel));
    copy[0u] = kAlt;
    expect(static_cast<bool>(source[0u] == pattern_byte(kSentinel, 0u))) << "copy and source must be independent";
    copy[0u] = pattern_byte(kSentinel, 0u);

    // Copy assignment.
    FixedBlob<64> assigned;
    assigned = source;
    expect(static_cast<bool>(assigned == source));
    expect(verify_pattern(assigned, kSentinel));
    const auto &assigned_alias = assigned;
    assigned = assigned_alias;   // self assignment
    expect(static_cast<bool>(assigned == source));
    expect(verify_pattern(assigned, kSentinel));

    // Copying an empty blob produces an empty blob.
    FixedBlob<64> empty;
    FixedBlob<64> empty_copy{empty};
    expect(static_cast<bool>(empty_copy.empty()));
    expect(static_cast<bool>(empty_copy.capacity() == 64u));

    // Move construction/assignment of an inline blob behaves like a copy and
    // leaves both objects valid (documented by the implementation).
    FixedBlob<64> moved{std::move(source)};
    expect(static_cast<bool>(moved.size() == 16u));
    expect(static_cast<bool>(moved.capacity() == 64u));
    expect(verify_pattern(moved, kSentinel));

    FixedBlob<64> move_assigned;
    move_assigned = std::move(moved);
    expect(static_cast<bool>(move_assigned.size() == 16u));
    expect(static_cast<bool>(move_assigned.capacity() == 64u));
    expect(verify_pattern(move_assigned, kSentinel));

    // Both blobs remain usable afterwards.
    moved.clear();
    moved.push_back(kAlt);
    expect(static_cast<bool>(moved.size() == 1u));
    expect(static_cast<bool>(moved[0u] == kAlt));
    expect(verify_pattern(move_assigned, kSentinel));

    LUISA_INFO("FixedBlob copy/move test passed.");
}

void test_fixed_blob_no_zero_initialization() {
    LUISA_INFO("Testing FixedBlob growth without zero-initialization...");

    FixedBlob<64> blob{64u};
    blob.fill(kSentinel);

    blob.clear();
    expect(static_cast<bool>(blob.empty()));
    blob.resize(64u);
    expect(all_equal(blob, kSentinel)) << "resize() must not zero-initialize the inline storage";

    blob.resize(8u);
    blob.resize(64u);
    expect(all_equal(blob, kSentinel)) << "resize() zero-initialized the inline storage";

    // reset() must not zero either.
    blob.reset();
    blob.resize(64u);
    expect(all_equal(blob, kSentinel)) << "reset() zero-initialized the inline storage";

    // resize(size, fill) only fills the new tail.
    blob.resize(16u);
    blob.resize(32u, kAlt);
    expect(all_equal(blob, kSentinel, 0u, 16u)) << "resize(n, v) modified the existing bytes";
    expect(all_equal(blob, kAlt, 16u, 32u)) << "resize(n, v) must fill the new bytes";

    // enlarge_by() leaves the prefix untouched.
    blob.resize(48u);
    auto *tail = blob.enlarge_by(16u);
    expect(static_cast<bool>(blob.size() == 64u));
    expect(static_cast<bool>(tail == blob.data() + 48u));
    expect(all_equal(blob, kSentinel, 0u, 16u));

    LUISA_INFO("FixedBlob no-zero-initialization test passed.");
}

// ---------------------------------------------------------------------------
// Cross-mode equality
// ---------------------------------------------------------------------------

void test_cross_mode_equality() {
    LUISA_INFO("Testing cross-mode equality...");

    BlobArena arena;
    const auto pattern = make_pattern<8>(kSentinel);

    DefaultBlob<> default_blob{pattern.data(), pattern.size()};
    ArenaBlob<> arena_blob{arena, pattern.data(), pattern.size()};
    FixedBlob<64> fixed_blob{pattern.data(), pattern.size()};

    expect(static_cast<bool>(default_blob == arena_blob)) << "equal contents must compare equal across modes";
    expect(static_cast<bool>(arena_blob == default_blob));
    expect(static_cast<bool>(default_blob == fixed_blob));
    expect(static_cast<bool>(fixed_blob == default_blob));
    expect(static_cast<bool>(arena_blob == fixed_blob));
    expect(static_cast<bool>(fixed_blob == arena_blob));
    expect(static_cast<bool>(!(default_blob != fixed_blob)));
    expect(static_cast<bool>(!(arena_blob != default_blob)));

    // Different contents.
    FixedBlob<64> other{pattern.data(), pattern.size()};
    other[0u] = kAlt;
    expect(static_cast<bool>(default_blob != other)) << "different contents must compare unequal";
    expect(static_cast<bool>(other != default_blob));
    expect(static_cast<bool>(arena_blob != other));
    expect(static_cast<bool>(!(default_blob == other)));

    // Different lengths.
    FixedBlob<64> shorter{pattern.data(), 4u};
    expect(static_cast<bool>(default_blob != shorter)) << "different lengths must compare unequal";
    expect(static_cast<bool>(shorter != default_blob));
    expect(static_cast<bool>(arena_blob != shorter));
    expect(static_cast<bool>(shorter != arena_blob));

    // Empty blobs of every mode compare equal, and never equal a non-empty one.
    DefaultBlob<> empty_default;
    ArenaBlob<> empty_arena{arena};
    FixedBlob<64> empty_fixed;
    expect(static_cast<bool>(empty_default == empty_arena));
    expect(static_cast<bool>(empty_arena == empty_default));
    expect(static_cast<bool>(empty_default == empty_fixed));
    expect(static_cast<bool>(empty_fixed == empty_arena));
    expect(static_cast<bool>(!(empty_default != empty_fixed)));
    expect(static_cast<bool>(empty_default != default_blob));
    expect(static_cast<bool>(empty_arena != fixed_blob));
    expect(static_cast<bool>(empty_fixed != arena_blob));

    // Blobs with the same length but different alignments still compare by content.
    DefaultBlob<64> aligned_default{pattern.data(), pattern.size()};
    FixedBlob<64, 256> aligned_fixed{pattern.data(), pattern.size()};
    expect(static_cast<bool>(aligned_default == aligned_fixed));

    LUISA_INFO("Cross-mode equality test passed.");
}

}// namespace

static auto test_blob_registration = [] {
    "default_empty_and_sized_construction"_test = [] {
        log_level_verbose();
        LUISA_INFO("Starting Blob tests...");
        test_default_empty_and_sized_construction();
    };
    "default_no_zero_initialization"_test = [] { test_default_no_zero_initialization(); };
    "default_resize_fill_zero"_test = [] { test_default_resize_fill_zero(); };
    "default_alignment"_test = [] { test_default_alignment(); };
    "default_element_access"_test = [] { test_default_element_access(); };
    "default_span_views"_test = [] { test_default_span_views(); };
    "default_append_assign"_test = [] { test_default_append_assign(); };
    "default_copy_move"_test = [] { test_default_copy_move(); };
    "default_shrink_to_fit_and_reset"_test = [] { test_default_shrink_to_fit_and_reset(); };
    "arena_lazy_construction"_test = [] { test_arena_lazy_construction(); };
    "arena_fragment_alignment"_test = [] { test_arena_fragment_alignment(); };
    "arena_blob_basic"_test = [] { test_arena_blob_basic(); };
    "arena_blob_in_place_expansion"_test = [] { test_arena_blob_in_place_expansion(); };
    "arena_multi_block_and_oversized"_test = [] { test_arena_multi_block_and_oversized(); };
    "arena_reset_and_release"_test = [] { test_arena_reset_and_release(); };
    "arena_move"_test = [] { test_arena_move(); };
    "arena_blob_unbound_bind_copy_move"_test = [] { test_arena_blob_unbound_bind_copy_move(); };
    "arena_blob_self_aliasing"_test = [] { test_arena_blob_self_aliasing(); };
    "arena_blob_no_zero_initialization"_test = [] { test_arena_blob_no_zero_initialization(); };
    "fixed_blob_layout"_test = [] { test_fixed_blob_layout(); };
    "fixed_blob_operations"_test = [] { test_fixed_blob_operations(); };
    "fixed_blob_copy_move"_test = [] { test_fixed_blob_copy_move(); };
    "fixed_blob_no_zero_initialization"_test = [] { test_fixed_blob_no_zero_initialization(); };
    "cross_mode_equality"_test = [] {
        test_cross_mode_equality();
        LUISA_INFO("All Blob tests passed!");
    };
    return 0;
}();

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
}