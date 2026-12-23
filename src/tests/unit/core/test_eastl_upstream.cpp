// Test for the upstream EASTL 3.27 features ported into the bundled EASTL fork.
// This test covers:
// - bit.h: popcount / countl_zero / bit_width / bit_floor / bit_ceil
// - expected.h: value/error access, copy/move/assignment, emplace, comparison
// - bonus/flags.h: bitflags / maskflags construction, operators, mask_of
// - atomic_raw.h: raw store/load/exchange/fetch_add/compare_exchange
// - in_place_t.h: in_place / in_place_type<T> / in_place_index<I>
// - optional.h: monadic and_then / transform / or_else
// - variant.h: in_place_type / in_place_index construction, visit, get_as
// - bitset.h: to_xxx_assert_convertible / to_xxx_no_assert_convertible /
//   as_uint / as_uint32 / as_uint64 and find_prev/find_next bounds clamping
// - numeric_limits.h: constexpr members
// - numeric.h: overflow-safe midpoint, isnan, is_constant_evaluated, lerp
// - span.h: fixed-extent storage (EBO)
// - segmented_vector.h: copy/move/swap/compare/reserve/shrink_to_fit
// - vector.h: free-function erase_unsorted / erase_unsorted_if

// The tests below only make sense with the bundled EASTL (they are compiled out
// when LUISA_USE_SYSTEM_STL selects the system STL).
#ifndef LUISA_USE_SYSTEM_STL

#include "ut/ut.hpp"

#include <cstdint>
#include <EASTL/any.h>
#include <EASTL/atomic_raw.h>
#include <EASTL/bit.h>
#include <EASTL/bitset.h>
#include <EASTL/bonus/flags.h>
#include <EASTL/expected.h>
#include <EASTL/numeric.h>
#include <EASTL/numeric_limits.h>
#include <EASTL/optional.h>
#include <EASTL/segmented_vector.h>
#include <EASTL/span.h>
#include <EASTL/variant.h>
#include <EASTL/vector.h>

using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

// bitflags: the enumerator values are bit *positions*.
EASTL_DECLARE_BITFLAGS_ENUM_CLASS_SIZED(uint32_t, WidgetFlagSet, WidgetFlags) {
    Visible,
    Movable,
    Focusable
};

// maskflags: the enumerator values are already shifted into their bit masks.
EASTL_DECLARE_MASKFLAGS_ENUM_CLASS_SIZED(uint32_t, WidgetMaskSet, WidgetMaskBits) {
    Visible = 1u << 0,
    Movable = 1u << 1,
    Focusable = 1u << 2
};

struct MoveObserved {
    int value = -1;
    MoveObserved() = default;
    explicit MoveObserved(int v) : value{v} {}
    MoveObserved(const MoveObserved &) = default;
    MoveObserved(MoveObserved &&other) noexcept : value{other.value} { other.value = -1; }
    MoveObserved &operator=(const MoveObserved &) = default;
    MoveObserved &operator=(MoveObserved &&other) noexcept {
        value = other.value;
        other.value = -1;
        return *this;
    }
};

void reg_eastl_bit_ops() {
    "eastl_bit_popcount_and_countl_zero"_test = [] {
        expect(eastl::popcount(uint32_t{0b101101u}) == 4) << "popcount(0b101101)";
        expect(eastl::popcount(uint64_t{0xFFFFFFFFFFFFFFFFull}) == 64) << "popcount(64 ones)";
        expect(eastl::popcount(uint32_t{0u}) == 0) << "popcount(0)";
        expect(eastl::countl_zero(uint32_t{0u}) == 32) << "countl_zero(0)";
        expect(eastl::countl_zero(uint32_t{1u}) == 31) << "countl_zero(1)";
        expect(eastl::countl_zero(uint64_t{1ull}) == 63) << "countl_zero(1ull)";
        expect(eastl::countl_zero(uint32_t{0x80000000u}) == 0) << "countl_zero(msb)";
    };

    "eastl_bit_width_and_powers_of_two"_test = [] {
        expect(eastl::bit_width(uint32_t{0u}) == 0) << "bit_width(0)";
        expect(eastl::bit_width(uint32_t{1u}) == 1) << "bit_width(1)";
        expect(eastl::bit_width(uint32_t{17u}) == 5) << "bit_width(17)";
        expect(eastl::has_single_bit(uint32_t{16u})) << "has_single_bit(16)";
        expect(!eastl::has_single_bit(uint32_t{17u})) << "has_single_bit(17)";
        expect(eastl::bit_floor(uint32_t{17u}) == 16u) << "bit_floor(17)";
        expect(eastl::bit_ceil(uint32_t{17u}) == 32u) << "bit_ceil(17)";
    };
}

void reg_eastl_expected() {
    "eastl_expected_value_and_error"_test = [] {
        eastl::expected<int, int> value{eastl::in_place, 42};
        expect(value.has_value()) << "expected constructed with a value";
        expect(value.value() == 42) << "expected value";

        eastl::expected<int, int> error{eastl::unexpect, 7};
        expect(!error.has_value()) << "expected constructed with an error";
        expect(error.error() == 7) << "expected error";

        auto copied = value;
        expect(copied.has_value() && copied.value() == 42) << "copy keeps the value";
        auto moved = eastl::move(copied);
        expect(moved.has_value() && moved.value() == 42) << "move keeps the value";

        eastl::expected<int, int> assigned{eastl::unexpect, 1};
        assigned = value;
        expect(assigned.has_value() && assigned.value() == 42) << "copy assignment";
        assigned = error;
        expect(!assigned.has_value() && assigned.error() == 7) << "assignment from an error";

        expect(value == value) << "expected equality";
        expect(value != error) << "expected inequality";
    };

    "eastl_expected_unexpected_and_emplace"_test = [] {
        eastl::unexpected<int> err{5};
        eastl::expected<int, int> e{err};
        expect(!e.has_value() && e.error() == 5) << "construct from unexpected";

        e.emplace(11);
        expect(e.has_value() && e.value() == 11) << "emplace constructs the value";

        eastl::expected<MoveObserved, int> move_only{eastl::in_place, 9};
        expect(move_only->value == 9) << "operator-> on expected";
        eastl::expected<MoveObserved, int> moved_into{eastl::move(move_only)};
        expect(moved_into.has_value() && moved_into->value == 9) << "move ctor on expected";
    };
}

void reg_eastl_flags() {
    "eastl_bitflags_and_maskflags"_test = [] {
        WidgetFlagSet flags{WidgetFlags::Visible};
        expect(static_cast<bool>(flags & WidgetFlags::Visible)) << "flag set";
        expect(!(flags & WidgetFlags::Movable)) << "flag not set";

        flags |= WidgetFlags::Movable;
        expect(eastl::mask_of(flags) == (1u | 2u)) << "mask_of after |=";

        flags.set(WidgetFlags::Focusable);
        expect(eastl::mask_of(flags) == 7u) << "set() adds the bit";
        flags.unset(WidgetFlags::Visible);
        expect(eastl::mask_of(flags) == 6u) << "unset() removes the bit";
        flags.toggle(WidgetFlags::Visible);
        expect(eastl::mask_of(flags) == 7u) << "toggle() flips the bit";

        WidgetFlagSet from_list{WidgetFlags::Visible, WidgetFlags::Focusable};
        expect(eastl::mask_of(from_list) == (1u | 4u)) << "initializer_list ctor";
        auto combined = from_list | WidgetFlags::Movable;
        expect(eastl::mask_of(combined) == 7u) << "operator| with a flag";
        auto intersected = combined & WidgetFlags::Focusable;
        expect(eastl::mask_of(intersected) == 4u) << "operator& with a flag";

        // maskflags are post-shifted enum values
        WidgetMaskSet masked{WidgetMaskBits::Visible};
        expect(eastl::mask_of(masked) == 1u) << "maskflags first bit";
        masked |= WidgetMaskBits::Focusable;
        expect(eastl::mask_of(masked) == (1u | 4u)) << "maskflags |= adds a bit";
    };
}

void reg_eastl_atomic_raw() {
    "eastl_atomic_raw_int_operations"_test = [] {
        int value = 0;
        eastl::atomic_raw_store(&value, 5, eastl::memory_order_relaxed);
        expect(eastl::atomic_raw_load(&value, eastl::memory_order_relaxed) == 5) << "raw load/store";

        auto previous = eastl::atomic_raw_exchange(&value, 9, eastl::memory_order_acq_rel);
        expect(previous == 5) << "raw exchange returns the old value";
        expect(eastl::atomic_raw_load(&value, eastl::memory_order_acquire) == 9) << "raw exchange stored";

        auto added = eastl::atomic_raw_fetch_add(&value, 3, eastl::memory_order_seq_cst);
        expect(added == 9) << "raw fetch_add returns the old value";
        expect(value == 12) << "raw fetch_add updates the object";

        int expected = 12;
        expect(eastl::atomic_raw_compare_exchange_strong(&value, expected, 20, eastl::memory_order_acq_rel, eastl::memory_order_acquire))
            << "raw compare_exchange succeeds";
        expect(value == 20) << "raw compare_exchange stores the desired value";

        expected = 21;
        expect(!eastl::atomic_raw_compare_exchange_strong(&value, expected, 30, eastl::memory_order_acq_rel, eastl::memory_order_acquire))
            << "raw compare_exchange fails on a mismatch";
        expect(expected == 20) << "failed compare_exchange reports the current value";
    };
}

void reg_eastl_in_place() {
    "eastl_in_place_helpers"_test = [] {
        eastl::optional<int> o{eastl::in_place, 5};
        expect(o.has_value() && *o == 5) << "in_place constructs optional";

        eastl::variant<int, float> v{eastl::in_place_index<1>, 2.5f};
        expect(v.index() == 1u) << "in_place_index selects the alternative";
        expect(eastl::get<1>(v) == 2.5f) << "in_place_index value";

        eastl::any a{eastl::in_place_type<int>, 3};
        expect(eastl::any_cast<int>(a) == 3) << "in_place_type constructs any";
    };
}

void reg_eastl_optional_monadic() {
    "eastl_optional_and_then_transform_or_else"_test = [] {
        auto doubled = eastl::optional<int>{21}.and_then([](int x) { return eastl::optional<int>{x * 2}; });
        expect(doubled.has_value() && *doubled == 42) << "and_then on an engaged optional";

        auto empty_chain = eastl::optional<int>{}.and_then([](int x) { return eastl::optional<int>{x * 2}; });
        expect(!empty_chain.has_value()) << "and_then on an empty optional";

        auto transformed = eastl::optional<int>{20}.transform([](int x) { return x + 1; });
        expect(transformed.has_value() && *transformed == 21) << "transform on an engaged optional";

        auto recovered = eastl::optional<int>{}.or_else([] { return eastl::optional<int>{7}; });
        expect(recovered.has_value() && *recovered == 7) << "or_else recovers an empty optional";

        auto kept = eastl::optional<int>{3}.or_else([] { return eastl::optional<int>{9}; });
        expect(kept.has_value() && *kept == 3) << "or_else keeps an engaged optional";
    };
}

void reg_eastl_variant() {
    "eastl_variant_construction_and_visit"_test = [] {
        eastl::variant<int, float> v{eastl::in_place_type<float>, 1.5f};
        expect(v.index() == 1u) << "in_place_type selects the alternative";
        float observed = 0.0f;
        eastl::visit([&observed](auto x) { if constexpr (eastl::is_same_v<decltype(x), float>) { observed = x; } }, v);
        expect(observed == 1.5f) << "visit sees the active alternative";

        v.emplace<0>(7);
        expect(v.index() == 0u) << "emplace changes the active alternative";
        expect(eastl::get<0>(v) == 7) << "emplace value";
        expect(eastl::get_if<float>(&v) == nullptr) << "get_if on the inactive alternative";
        auto *as_int = v.get_as<int *>();
        expect(as_int != nullptr && *as_int == 7) << "variant::get_as remains available";

        eastl::variant<int, float> copy{v};
        expect(copy == v) << "variant comparison";
    };
}

void reg_eastl_bitset_conversions() {
    "eastl_bitset_conversions"_test = [] {
        eastl::bitset<32> b32;
        b32.set(3).set(30);
        const auto expected32 = (uint32_t{1u} << 3) | (uint32_t{1u} << 30);
        expect(b32.to_uint32_assert_convertible() == expected32) << "to_uint32_assert_convertible";
        expect(b32.to_uint64_assert_convertible() == static_cast<uint64_t>(expected32)) << "to_uint64_assert_convertible";
        expect(b32.to_ulong_assert_convertible() == static_cast<unsigned long>(expected32)) << "to_ulong_assert_convertible";
        expect(b32.as_uint32() == expected32) << "as_uint32";
        expect(b32.as_uint64() == static_cast<uint64_t>(expected32)) << "as_uint64";
        expect(b32.as_uint<uint32_t>() == expected32) << "as_uint";

        eastl::bitset<65> b65;
        b65.set(0).set(40);
        const auto expected64 = (uint64_t{1u} << 40) | uint64_t{1u};
        expect(b65.to_uint64_no_assert_convertible() == expected64) << "to_uint64_no_assert_convertible";
        expect(b65.to_uint32_no_assert_convertible() == 1u) << "to_uint32_no_assert_convertible truncates";
        expect(b65.count() == 2u) << "popcount of a 65 bit bitset";
    };

    "eastl_bitset_find_bounds_clamping"_test = [] {
        eastl::bitset<65> b;
        b.set(0).set(63).set(64);
        expect(b.find_first() == 0u) << "find_first";
        expect(b.find_next(0) == 63u) << "find_next within the bitset";
        expect(b.find_next(64) == 65u) << "find_next past the last bit returns the bit count";
        expect(b.find_last() == 64u) << "find_last";
        expect(b.find_prev(64) == 63u) << "find_prev within the bitset";
        expect(b.find_prev(65) == 64u) << "find_prev from the bit count";
        expect(b.find_prev(0) == 65u) << "find_prev(0) finds nothing";

        eastl::bitset<64> empty;
        expect(empty.find_prev(64) == 64u) << "find_prev on an empty bitset returns its size";
        expect(empty.find_prev(0) == 64u) << "find_prev(0) on an empty bitset returns its size";
        expect(empty.count() == 0u) << "empty bitset count";
    };
}

void reg_eastl_numeric_limits() {
    "eastl_numeric_limits_constexpr"_test = [] {
        constexpr auto int_digits = eastl::numeric_limits<int>::digits;
        constexpr auto uint_max = eastl::numeric_limits<unsigned>::max();
        constexpr auto int_min = eastl::numeric_limits<int>::min();
        constexpr auto float_digits = eastl::numeric_limits<float>::digits;
        constexpr auto double_max = eastl::numeric_limits<double>::max();
        constexpr auto is_modulo = eastl::numeric_limits<unsigned>::is_modulo;
        expect(int_digits == 31) << "int digits";
        expect(uint_max == 0xFFFFFFFFu) << "unsigned max";
        expect(int_min == (-0x7FFFFFFF - 1)) << "int min";
        expect(float_digits == 24) << "float digits";
        expect(double_max > 1.0) << "double max";
        expect(is_modulo) << "unsigned is modulo";
    };
}

void reg_eastl_numeric_midpoint() {
    "eastl_numeric_midpoint_and_helpers"_test = [] {
        constexpr auto mid = eastl::midpoint(0, 10);
        constexpr auto mid_negative = eastl::midpoint(-9, 10);
        expect(mid == 5) << "midpoint of 0 and 10";
        expect(mid_negative == 0) << "midpoint rounds toward lhs";

        // overflow-safe: (a + b) would overflow
        expect(eastl::midpoint(0x7FFFFFFF, 0x7FFFFFFF) == 0x7FFFFFFF) << "midpoint must not overflow";
        expect(eastl::midpoint(0, 0x7FFFFFFF) == 0x3FFFFFFF) << "midpoint of the full int range";
        expect(eastl::midpoint(0u, 0xFFFFFFFFu) == 0x7FFFFFFFu) << "midpoint of the full unsigned range";
        expect(eastl::midpoint(-0x7FFFFFFF - 1, 0x7FFFFFFF) == -1) << "midpoint across zero";
        expect(eastl::midpoint(1e308, 1e308) == 1e308) << "midpoint must not overflow for doubles";

        int data[10] = {};
        expect(eastl::midpoint(data, data + 10) == data + 5) << "midpoint of pointers";
        expect(eastl::midpoint(data + 10, data) == data + 5) << "midpoint of reversed pointers";

        expect(eastl::isnan(eastl::numeric_limits<double>::quiet_NaN())) << "isnan";
        expect(!eastl::isnan(1.0)) << "isnan of a number";
        expect(eastl::is_constant_evaluated() == false) << "is_constant_evaluated at runtime";
        expect(eastl::lerp(0.0f, 10.0f, 0.25f) == 2.5f) << "lerp";
    };
}

void reg_eastl_span_ebo() {
    "eastl_span_fixed_extent_storage"_test = [] {
        static_assert(sizeof(eastl::span<int, 4>) == sizeof(void *),
                      "a fixed extent span must not store its size");
        static_assert(sizeof(eastl::span<int>) == sizeof(void *) + sizeof(eastl::span<int>::index_type),
                      "a dynamic extent span stores its size");
        int data[6] = {0, 1, 2, 3, 4, 5};
        eastl::span<int, 6> fixed{data};
        expect(fixed.size() == 6u) << "fixed extent span size";
        expect(fixed.data() == data) << "fixed extent span data";
        expect(fixed.back() == 5) << "fixed extent span back";
        eastl::span<int> dynamic{data, 6};
        expect(dynamic.size() == 6u) << "dynamic extent span size";
        eastl::span<int, 0> empty_span;
        expect(empty_span.empty()) << "empty fixed extent span";
    };
}

void reg_eastl_segmented_vector_upstream() {
    "eastl_segmented_vector_copy_move_compare"_test = [] {
        eastl::segmented_vector<int, 4> a;
        a.reserve(12);
        for (int i = 0; i < 11; i++) { a.push_back(i); }
        expect(a.capacity() >= 11u) << "reserve grows the capacity";

        auto copy = a;
        expect(copy == a) << "copy construction";
        eastl::segmented_vector<int, 4> assigned;
        assigned = a;
        expect(assigned == a) << "copy assignment";

        auto moved = eastl::move(copy);
        expect(moved == a) << "move construction";
        expect(copy.empty()) << "moved-from container is empty";

        assigned.push_back(11);
        expect(a < assigned) << "lexicographical comparison";

        eastl::segmented_vector<int, 4> swapped;
        swapped.swap(a);
        expect(swapped.size() == 11u) << "swap takes the other container's contents";
        expect(a.empty()) << "swap leaves the other container empty";

        swapped.shrink_to_fit();
        expect(swapped.size() == 11u) << "shrink_to_fit preserves the elements";
        swapped.clear();
        expect(swapped.empty() && swapped.capacity() >= 11u) << "clear keeps the capacity";
    };

    "eastl_segmented_vector_moveless_push_back"_test = [] {
        eastl::segmented_vector<MoveObserved, 3> sv;
        sv.push_back().value = 1;
        sv.emplace_back(2);
        sv.push_back(MoveObserved{3});
        expect(sv.size() == 3u) << "push_back overloads";
        expect(sv.front().value == 1) << "default constructed push_back";
        expect(sv.back().value == 3) << "push_back(T&&)";

        auto copy = sv;
        expect(copy.size() == 3u && copy.back().value == 3) << "copy of a move-aware type";
        auto moved = eastl::move(copy);
        expect(moved.size() == 3u && moved.front().value == 1) << "move of a move-aware type";
    };
}

void reg_eastl_vector_erase_unsorted() {
    "eastl_vector_free_erase_unsorted"_test = [] {
        eastl::vector<int> v{1, 2, 3, 2, 4, 2, 5};
        auto removed = eastl::erase_unsorted(v, 2);
        expect(removed == 3u) << "erase_unsorted removes every match";
        expect(v.size() == 4u) << "erase_unsorted shrinks the vector";
        expect(eastl::find(v.begin(), v.end(), 2) == v.end()) << "no element equal to 2 remains";
        int sum = 0;
        for (auto x : v) { sum += x; }
        expect(sum == 1 + 3 + 4 + 5) << "erase_unsorted keeps the other elements";

        eastl::vector<int> w{1, 2, 3, 4, 5, 6};
        auto removed_if = eastl::erase_unsorted_if(w, [](int x) { return (x % 2) == 0; });
        expect(removed_if == 3u) << "erase_unsorted_if removes every match";
        expect(w.size() == 3u) << "erase_unsorted_if shrinks the vector";
        for (auto x : w) { expect((x % 2) != 0) << "erase_unsorted_if leaves only odd values"; }

        eastl::vector<int> none{1, 3, 5};
        expect(eastl::erase_unsorted(none, 7) == 0u) << "erase_unsorted with no match";
        expect(none.size() == 3u) << "erase_unsorted with no match keeps the size";
    };
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    reg_eastl_bit_ops();
    reg_eastl_expected();
    reg_eastl_flags();
    reg_eastl_atomic_raw();
    reg_eastl_in_place();
    reg_eastl_optional_monadic();
    reg_eastl_variant();
    reg_eastl_bitset_conversions();
    reg_eastl_numeric_limits();
    reg_eastl_numeric_midpoint();
    reg_eastl_span_ebo();
    reg_eastl_segmented_vector_upstream();
    reg_eastl_vector_erase_unsorted();
    return 0;
}

#else

int main() { return 0; }

#endif
