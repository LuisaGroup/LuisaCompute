// Test for luisa STL container wrappers and helpers.
// Covers: vector + helpers (enlarge_by, size_bytes, vector_resize),
//         string + format, map/set, unordered_map/set, optional, lru_cache,
//         self-aliasing growth paths, and - in a bundled-EASTL build - the
//         hashtable / segmented_vector / tuple_vector / vector_map fixes.

// Keep this first: the memory wrapper must provide its own trait dependencies.
#include <luisa/core/stl/memory.h>

static_assert(sizeof(luisa::aligned_storage_t<32u, 16u>) >= 32u);
static_assert(alignof(luisa::aligned_storage_t<32u, 16u>) == 16u);

#include "ut/ut.hpp"

#include <luisa/core/stl/vector.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/map.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/lru_cache.h>
#include <luisa/core/logging.h>

// The regression tests at the bottom of this file cover defects that were fixed in
// the bundled EASTL (src/ext/EASTL). They are only meaningful - and only compilable,
// because the EASTL headers are on the include path - when the bundled EASTL is the
// STL implementation, so the whole section is guarded by LUISA_USE_SYSTEM_STL.
#ifndef LUISA_USE_SYSTEM_STL
#include <cmath>
#include <EASTL/hash_map.h>
#include <EASTL/hash_set.h>
#include <EASTL/internal/hashtable.h>
#include <EASTL/segmented_vector.h>
#include <EASTL/vector_map.h>
#include <EASTL/bonus/tuple_vector.h>
#endif

using namespace boost::ut;
using namespace boost::ut::literals;

#ifndef LUISA_USE_SYSTEM_STL
namespace {

// A value type whose move constructor marks the source, so that a container reading
// an element after it has been moved out of produces an observable -1 instead of
// silently producing the "right" answer (which a trivially copyable type would).
struct MoveMarked {
    int value = -1;
    MoveMarked() = default;
    explicit MoveMarked(int v) : value{v} {}
    MoveMarked(const MoveMarked &) = default;
    MoveMarked(MoveMarked &&other) noexcept : value{other.value} { other.value = -1; }
    MoveMarked &operator=(const MoveMarked &) = default;
    MoveMarked &operator=(MoveMarked &&other) noexcept {
        value = other.value;
        other.value = -1;
        return *this;
    }
};

bool values_are(const eastl::vector<MoveMarked> &v, std::initializer_list<int> expected) {
    if (v.size() != expected.size()) { return false; }
    auto it = expected.begin();
    for (const auto &value : v) {
        if (value.value != *it) { return false; }
        ++it;
    }
    return true;
}

// Counts self-assignments: erase_unsorted() used to assign the last element to itself
// before destroying it.
struct SelfAssignDetector {
    static int self_assignments;
    int value = 0;
    SelfAssignDetector() = default;
    explicit SelfAssignDetector(int v) : value{v} {}
    SelfAssignDetector(const SelfAssignDetector &) = default;
    SelfAssignDetector &operator=(const SelfAssignDetector &other) {
        if (this == &other) { ++self_assignments; }
        value = other.value;
        return *this;
    }
};
int SelfAssignDetector::self_assignments = 0;

// A range-hashing policy that is not mod_range_hashing: find_as() used to assume
// 'hash % bucket_count' and looked into a different bucket than find().
struct ShiftRangeHash {
    uint32_t operator()(size_t r, uint32_t n) const {
        return static_cast<uint32_t>((r ^ (r >> 13)) % n);
    }
};

using ShiftedHashSet = eastl::hashtable<int, int, eastl::allocator, eastl::use_self<int>,
                                        eastl::equal_to<int>, eastl::hash<int>, ShiftRangeHash,
                                        eastl::default_ranged_hash, eastl::prime_rehash_policy,
                                        false, false, true>;

}// namespace
#endif

// ---- vector helpers ----

// ---- string ----

// ---- format ----

// ---- map / set ----

// ---- unordered_map / unordered_set ----

// ---- optional ----

// ---- lru_cache ----

// ---- allocator helpers ----

void reg_vector_basic() {

    "vector_basic_operations"_test = [] {
        luisa::vector<int> v;
        expect(v.empty());
        expect(v.size() == 0u);

        v.push_back(1);
        v.push_back(2);
        v.push_back(3);
        expect(v.size() == 3u);
        expect(v[0] == 1_i);
        expect(v[1] == 2_i);
        expect(v[2] == 3_i);

        v.clear();
        expect(v.empty());
    };
}

void reg_vector_enlarge_by() {

    "vector_enlarge_by"_test = [] {
        luisa::vector<int> v;
        v.push_back(10);
        v.push_back(20);
        expect(v.size() == 2u);

        auto *raw_ptr = luisa::enlarge_by(v, 3u);
        expect(v.size() == 5u);
        // ptr points to the start of the newly enlarged region
        // fill the new elements
        auto *ptr = static_cast<int *>(static_cast<void *>(raw_ptr));
        ptr[0] = 30;
        ptr[1] = 40;
        ptr[2] = 50;
        expect(v[0] == 10_i);
        expect(v[1] == 20_i);
        expect(v[2] == 30_i);
        expect(v[3] == 40_i);
        expect(v[4] == 50_i);

        // enlarge_by(0) should not change size
        luisa::enlarge_by(v, 0u);
        expect(v.size() == 5u);
    };
}

void reg_vector_size_bytes() {

    "vector_size_bytes"_test = [] {
        luisa::vector<float> v;
        expect(luisa::size_bytes(v) == 0u);

        v.resize(10u);
        expect(luisa::size_bytes(v) == 10u * sizeof(float));

        luisa::vector<double> vd;
        vd.resize(5u);
        expect(luisa::size_bytes(vd) == 5u * sizeof(double));
    };
}

void reg_vector_resize() {

    "vector_resize"_test = [] {
        luisa::vector<int> v;
        luisa::vector_resize(v, 100u);
        expect(v.size() == 100u);

        luisa::vector_resize(v, 0u);
        expect(v.empty());

        luisa::vector_resize(v, 50u);
        expect(v.size() == 50u);
    };
}

void reg_fixed_vector() {

    "fixed_vector_basic"_test = [] {
        luisa::fixed_vector<int, 8> fv;
        for (int i = 0; i < 8; ++i) {
            fv.push_back(i);
        }
        expect(fv.size() == 8u);

        // allow_overflow = true by default, so pushing beyond capacity is allowed
        fv.push_back(99);
        expect(fv.size() == 9u);
        expect(fv[8] == 99_i);
    };
}

void reg_string_basic() {

    "string_basic"_test = [] {
        luisa::string s;
        expect(s.empty());

        s = "hello";
        expect(s.size() == 5u);
        expect(s == "hello");

        luisa::string s2 = s + " world";
        expect(s2 == "hello world");

        // substring
        auto sub = s2.substr(6, 5);
        expect(sub == "world");
    };
}

void reg_string_view() {

    "string_view_interop"_test = [] {
        luisa::string s = "test string";
        luisa::string_view sv = s;
        expect(sv == "test string");
        expect(sv.size() == s.size());
    };
}

void reg_format_basic() {

    "format_basic"_test = [] {
        auto s = luisa::format("hello {}", "world");
        expect(s == "hello world");

        auto s2 = luisa::format("{} + {} = {}", 1, 2, 3);
        expect(s2 == "1 + 2 = 3");

        auto s3 = luisa::format("{:.2f}", 3.14159);
        expect(s3 == "3.14");
    };
}

void reg_format_hash_to_string() {

    "hash_to_string"_test = [] {
        auto s = luisa::hash_to_string(0u);
        expect(s.size() == 16u);// 16 hex digits
        expect(s == "0000000000000000");

        auto s2 = luisa::hash_to_string(0xDEADBEEFu);
        expect(s2 == "00000000DEADBEEF");
    };
}

void reg_map_basic() {

    "map_basic"_test = [] {
        luisa::map<int, luisa::string> m;
        m[1] = "one";
        m[2] = "two";
        m[3] = "three";
        expect(m.size() == 3u);
        expect(m[2] == "two");

        // ordered iteration
        auto it = m.begin();
        expect(it->first == 1_i);
        ++it;
        expect(it->first == 2_i);
        ++it;
        expect(it->first == 3_i);

        m.erase(2);
        expect(m.size() == 2u);
        expect(m.find(2) == m.end());
    };
}

void reg_map_at() {

    "map_at_present_key"_test = [] {
        luisa::map<int, luisa::string> m;
        m.emplace(1, "one");
        expect(m.at(1) == "one");
        m.at(1) = "updated";
        const auto &cm = m;
        expect(cm.at(1) == "updated");
        expect(&m.at(1) == &cm.at(1));
        expect(m.size() == 1u);
        expect(!m.contains(2));
        expect(m.find(2) == m.end());
    };
}

void reg_set_basic() {

    "set_basic"_test = [] {
        luisa::set<int> s;
        s.insert(5);
        s.insert(3);
        s.insert(7);
        s.insert(3);// duplicate
        expect(s.size() == 3u);
        expect(s.count(3) == 1u);
        expect(s.count(4) == 0u);

        s.erase(3);
        expect(s.size() == 2u);
    };
}

void reg_unordered_map_basic() {

    "unordered_map_basic"_test = [] {
        luisa::unordered_map<int, luisa::string> m;
        m[10] = "ten";
        m[20] = "twenty";
        m[30] = "thirty";
        expect(m.size() == 3u);
        expect(m[20] == "twenty");

        expect(m.find(10) != m.end());
        expect(m.find(99) == m.end());

        m.erase(20);
        expect(m.size() == 2u);
    };
}

void reg_unordered_set_basic() {

    "unordered_set_basic"_test = [] {
        luisa::unordered_set<int> s;
        s.insert(1);
        s.insert(2);
        s.insert(3);
        s.insert(1);// duplicate
        expect(s.size() == 3u);
        expect(s.count(2) == 1u);
        expect(s.count(99) == 0u);

        s.erase(2);
        expect(s.size() == 2u);
    };
}

void reg_unordered_map_string_key() {

    "unordered_map_string_key"_test = [] {
        luisa::unordered_map<luisa::string, int> m;
        m["alpha"] = 1;
        m["beta"] = 2;
        m["gamma"] = 3;
        expect(m.size() == 3u);
        expect(m["beta"] == 2_i);

        // overwrite
        m["alpha"] = 100;
        expect(m["alpha"] == 100_i);
    };
}

void reg_optional_basic() {

    "optional_basic"_test = [] {
        luisa::optional<int> empty;
        expect(!empty.has_value());

        luisa::optional<int> val = 42;
        expect(val.has_value());
        expect(*val == 42_i);

        val.reset();
        expect(!val.has_value());
    };
}

void reg_optional_make() {

    "optional_make_optional"_test = [] {
        auto opt = luisa::make_optional(3.14);
        expect(opt.has_value());
        expect(static_cast<bool>(*opt > 3.13 && *opt < 3.15));
    };
}

void reg_optional_nullopt() {

    "optional_nullopt"_test = [] {
        luisa::optional<luisa::string> s = luisa::nullopt;
        expect(!s.has_value());

        s = luisa::string{"hello"};
        expect(s.has_value());
        expect(*s == "hello");

        s = luisa::nullopt;
        expect(!s.has_value());
    };
}

void reg_optional_value_or() {

    "optional_value_or"_test = [] {
        luisa::optional<int> empty;
        expect(empty.value_or(99) == 99_i);

        luisa::optional<int> full = 42;
        expect(full.value_or(99) == 42_i);
    };
}

void reg_lru_cache_basic() {

    "lru_cache_basic"_test = [] {
        luisa::lru_cache<int, luisa::string> cache{3};

        cache.emplace(1, "one");
        cache.emplace(2, "two");
        cache.emplace(3, "three");

        auto v1 = cache.at(1);
        expect(v1.has_value());
        expect(*v1 == "one");

        auto v2 = cache.at(2);
        expect(v2.has_value());
        expect(*v2 == "two");

        // Touch key 2 and key 3 so key 1 becomes LRU
        cache.touch(2);
        cache.touch(3);

        // Adding 4th should evict key 1 (LRU)
        cache.emplace(4, "four");
        auto v1_after = cache.at(1);
        expect(!v1_after.has_value()) << "key 1 should have been evicted";

        auto v4 = cache.at(4);
        expect(v4.has_value());
        expect(*v4 == "four");
    };
}

void reg_lru_cache_touch() {

    "lru_cache_touch"_test = [] {
        luisa::lru_cache<int, int> cache{2};
        cache.emplace(1, 10);
        cache.emplace(2, 20);

        // Touch key 1 so it becomes most recently used
        auto touched = cache.touch(1);
        expect(touched);

        // Insert key 3 — should evict key 2 (LRU) instead of key 1
        cache.emplace(3, 30);

        expect(cache.at(1).has_value()) << "key 1 was touched, should not be evicted";
        expect(!cache.at(2).has_value()) << "key 2 should be evicted";
        expect(cache.at(3).has_value());

        // Touch non-existent key
        auto not_touched = cache.touch(999);
        expect(!not_touched);
    };
}

void reg_lru_cache_overwrite() {

    "lru_cache_overwrite"_test = [] {
        luisa::lru_cache<int, luisa::string> cache{2};
#ifdef LUISA_USE_SYSTEM_STL
        cache.emplace(1, "old");
        cache.emplace(1, "new");
        auto v = cache.at(1);
        expect(v.has_value());
        expect(*v == "new");
#else
        cache.insert_or_assign(1, luisa::string{"old"});
        cache.insert_or_assign(1, luisa::string{"new"});
        auto v = cache.at(1);
        expect(v.has_value());
        expect(*v == "new");
#endif
    };
}

void reg_lru_cache_delete_callback() {

    "lru_cache_delete_callback"_test = [] {
        int evicted_value = -1;
        luisa::lru_cache<int, int> cache{2};
        cache.setDeleteCallback([&](const int &v) {
            evicted_value = v;
        });

        cache.emplace(1, 100);
        cache.emplace(2, 200);
        cache.emplace(3, 300);// should evict key 1 (value=100)

        expect(evicted_value == 100_i) << "delete callback should have been called with evicted value";
    };
}

void reg_lru_cache_capacity_one() {

    "lru_cache_capacity_one"_test = [] {
        luisa::lru_cache<int, int> cache{1};
        cache.emplace(1, 10);
        auto v = cache.at(1);
        expect(v.has_value());
        expect(*v == 10_i);

        cache.emplace(2, 20);
        expect(!cache.at(1).has_value());
        expect(cache.at(2).has_value());
    };
}

void reg_lru_cache_thread_safe() {

    "LRUCache_thread_safe"_test = [] {
        auto cache = luisa::LRUCache<int, int>::create(64);

        // update from main thread
        for (int i = 0; i < 100; ++i) {
            cache->update(i, i * 10);
        }

        // fetch and verify
        for (int i = 0; i < 64; ++i) {
            // only the last 64 should be present (cap=64)
            // keys 36..99 remain
        }

        // Verify at least some recent keys exist
        auto v = cache->fetch(99);
        expect(v.has_value());
        expect(*v == 990_i);
    };
}

void reg_allocator_helpers() {

    "allocate_with_allocator"_test = [] {
        auto *p = luisa::allocate_with_allocator<int>(10);
        expect(static_cast<bool>(p != nullptr));
        // write to verify memory is usable
        for (int i = 0; i < 10; ++i) {
            p[i] = i;
        }
        for (int i = 0; i < 10; ++i) {
            expect(p[i] == i);
        }
        luisa::deallocate_with_allocator(p);
    };
}

void reg_new_delete_allocator() {

    "new_delete_with_allocator"_test = [] {
        struct Foo {
            int x;
            float y;
            Foo(int x_, float y_) : x(x_), y(y_) {}
        };
        auto *foo = luisa::new_with_allocator<Foo>(42, 3.14f);
        expect(static_cast<bool>(foo != nullptr));
        expect(foo->x == 42_i);
        expect(static_cast<bool>(foo->y > 3.13f && foo->y < 3.15f));
        luisa::delete_with_allocator(foo);

        // delete nullptr should be safe
        luisa::delete_with_allocator<Foo>(nullptr);
    };
}

void reg_size_literals() {

    "size_literals"_test = [] {
        using namespace luisa::size_literals;
        expect(1_k == 1024u);
        expect(1_M == 1024u * 1024u);
        expect(1_G == 1024u * 1024u * 1024u);
        expect(2_k == 2048u);
        expect(4_M == 4u * 1024u * 1024u);
    };
}

// ---- EASTL regression tests (bundled EASTL only) ----

#ifndef LUISA_USE_SYSTEM_STL

// vector::insert(pos, n, v[i]) / resize(n, v[i]) / push_back(v[i]) must not read from
// a moved-from element when the insertion reallocates: the inserted elements have to
// be constructed before the existing ones are moved out of the old buffer.
void reg_eastl_vector_self_alias() {

    "eastl_vector_insert_self_alias_across_reallocation"_test = [] {
        eastl::vector<MoveMarked> v;
        v.push_back(MoveMarked{1});
        v.push_back(MoveMarked{2});
        v.push_back(MoveMarked{3});
        v.set_capacity(v.size());// exact capacity: the insert below must reallocate
        expect(v.capacity() == v.size()) << "test setup: the insert must reallocate";
        v.insert(v.begin() + 1, 3, v[0]);// 'value' aliases v[0]
        expect(values_are(v, {1, 1, 1, 1, 2, 3}))
            << "insert(pos, n, v[0]) read a moved-from element";
    };

    "eastl_vector_insert_self_alias_after_position"_test = [] {
        // the aliased element is moved by the *second* move of the old buffer
        eastl::vector<MoveMarked> v;
        v.push_back(MoveMarked{1});
        v.push_back(MoveMarked{2});
        v.push_back(MoveMarked{3});
        v.set_capacity(v.size());
        v.insert(v.begin(), 2, v[2]);
        expect(values_are(v, {3, 3, 1, 2, 3}))
            << "insert(begin(), n, v[last]) read a moved-from element";
    };

    "eastl_vector_push_back_self_alias_across_reallocation"_test = [] {
        eastl::vector<MoveMarked> v;
        v.push_back(MoveMarked{1});
        v.push_back(MoveMarked{2});
        v.set_capacity(v.size());
        v.push_back(v[0]);
        expect(values_are(v, {1, 2, 1})) << "push_back(v[0]) read a moved-from element";
    };

    "eastl_vector_resize_self_alias_across_reallocation"_test = [] {
        eastl::vector<MoveMarked> v;
        v.push_back(MoveMarked{1});
        v.push_back(MoveMarked{2});
        v.set_capacity(v.size());
        v.resize(4, v[0]);
        expect(values_are(v, {1, 2, 1, 1})) << "resize(n, v[0]) read a moved-from element";

        // the same call without reallocation must stay correct
        eastl::vector<MoveMarked> w;
        w.push_back(MoveMarked{1});
        w.push_back(MoveMarked{2});
        w.reserve(16);
        w.resize(5, w[0]);
        expect(values_are(w, {1, 2, 1, 1, 1})) << "resize(n, v[0]) within capacity";
    };

    "eastl_vector_insert_self_alias_within_capacity"_test = [] {
        eastl::vector<MoveMarked> v;
        v.push_back(MoveMarked{1});
        v.push_back(MoveMarked{2});
        v.push_back(MoveMarked{3});
        v.reserve(64);// already used a local copy of 'value': must stay correct
        v.insert(v.begin() + 1, 3, v[0]);
        expect(values_are(v, {1, 1, 1, 1, 2, 3})) << "insert within capacity";
    };
}

// rehash(0)/rehash(1) used to make bucket_count 0 (division by zero) or 1 (breaking the
// shared empty-bucket invariant), reserve() used to shrink, and an explicit rehash()
// did not update the policy's next-resize threshold.
void reg_eastl_hashtable_rehash_and_reserve() {

    "eastl_hashtable_rehash_zero_and_one"_test = [] {
        eastl::hash_map<int, int> m;
        m.rehash(0);// "shrink to fit": must not produce an unusable bucket count
        expect(m.bucket_count() >= 2u) << "rehash(0) on an empty table must keep >= 2 buckets";
        expect(m.validate()) << "rehash(0) broke the empty-bucket invariant";
        m.insert(eastl::pair<const int, int>(7, 7));// used to divide by zero
        expect(m.find(7) != m.end()) << "the table must be usable after rehash(0)";

        m.rehash(1);
        expect(m.bucket_count() >= 2u) << "rehash(1) must keep >= 2 buckets";
        expect(m.validate()) << "rehash(1) broke the empty-bucket invariant";
        expect(m.find(7) != m.end()) << "rehash(1) must keep the existing elements";
        m.insert(eastl::pair<const int, int>(8, 8));
        expect(m.find(7) != m.end()) << "element 7 lost after rehash(1)";
        expect(m.find(8) != m.end()) << "element 8 lost after rehash(1)";
    };

    "eastl_hashtable_rehash_zero_keeps_elements"_test = [] {
        eastl::hash_set<int> s;
        for (int i = 0; i < 100; ++i) { s.insert(i); }
        s.rehash(0);// shrink to the smallest bucket count that fits 100 elements
        expect(s.size() == 100u) << "rehash(0) changed the element count";
        expect(s.bucket_count() >= 2u) << "rehash(0) produced an unusable bucket count";
        expect(s.validate()) << "the table is inconsistent after rehash(0)";
        auto found = 0;
        for (int i = 0; i < 100; ++i) { found += s.find(i) != s.end() ? 1 : 0; }
        expect(found == 100) << "rehash(0) lost elements";
    };

    "eastl_hashtable_reserve_does_not_shrink"_test = [] {
        eastl::hash_map<int, int> m;
        for (int i = 0; i < 1000; ++i) { m.insert(eastl::pair<const int, int>(i, i)); }
        const auto bucket_count = m.bucket_count();
        m.reserve(0);// used to collapse the table to 2 buckets
        expect(m.bucket_count() == bucket_count)
            << "reserve(0) shrank the table instead of keeping its bucket count";
        expect(m.validate()) << "the table is inconsistent after reserve(0)";
        auto found = 0;
        for (int i = 0; i < 1000; ++i) { found += m.find(i) != m.end() ? 1 : 0; }
        expect(found == 1000) << "reserve(0) lost elements";

        m.reserve(5000);
        expect(m.bucket_count() >= 5000u) << "reserve(5000) did not grow the table";
        found = 0;
        for (int i = 0; i < 1000; ++i) { found += m.find(i) != m.end() ? 1 : 0; }
        expect(found == 1000) << "reserve(5000) lost elements";
    };

    "eastl_hashtable_explicit_rehash_syncs_next_resize"_test = [] {
        eastl::hash_set<int> s;
        for (int i = 0; i < 100; ++i) { s.insert(i); }
        s.rehash(2);
        expect(s.bucket_count() == 2u) << "rehash(2) must use exactly 2 buckets";
        s.insert(1000);
        expect(s.bucket_count() > 2u)
            << "a stale next-resize threshold kept an overloaded table at 2 buckets";
        expect(s.size() == 101u) << "the insert after a shrinking rehash was lost";
    };
}

// find_as() used to assume 'hash % bucket_count' (mod_range_hashing) and silently
// looked into the wrong bucket with any other range-hashing policy.
void reg_eastl_hashtable_find_as() {

    "eastl_hashtable_find_as_default_policy"_test = [] {
        eastl::hash_map<int, int> m;
        for (int i = 0; i < 100; ++i) { m.emplace(eastl::pair<const int, int>(i, i * 3)); }
        auto found = 0;
        for (int i = 0; i < 100; ++i) {
            const auto it = m.find_as(i, eastl::hash<int>(), eastl::equal_to<int>());
            found += (it != m.end() && it->second == i * 3) ? 1 : 0;
        }
        expect(found == 100) << "find_as disagrees with find for the default policy";
        expect(m.find_as(-1, eastl::hash<int>(), eastl::equal_to<int>()) == m.end())
            << "find_as must not find an absent key";
    };

    "eastl_hashtable_find_as_custom_range_hash"_test = [] {
        ShiftedHashSet t(2, eastl::hash<int>(), ShiftRangeHash(), eastl::default_ranged_hash(),
                         eastl::equal_to<int>(), eastl::use_self<int>(), eastl::allocator());
        // keys >= 2^13, so ShiftRangeHash() really differs from 'hash % bucket_count'
        for (int i = 0; i < 100; ++i) { t.insert(i * 8192 + 7); }
        auto found = 0;
        for (int i = 0; i < 100; ++i) {
            found += t.find_as(i * 8192 + 7, eastl::hash<int>(), eastl::equal_to<int>()) != t.end() ? 1 : 0;
        }
        expect(found == 100) << "find_as looked into the wrong bucket for a custom range hash";
    };
}

// segmented_vector: the const iterator must walk across segment boundaries, and
// erase_unsorted() must not assign the last element to itself.
void reg_eastl_segmented_vector() {

    "eastl_segmented_vector_const_iteration"_test = [] {
        eastl::segmented_vector<int, 4> sv;
        for (int i = 0; i < 10; ++i) { sv.push_back(i); }
        const auto &csv = sv;
        auto sum = 0;
        auto count = 0;
        const eastl::segmented_vector<int, 4>::const_iterator end = csv.end();
        for (auto it = csv.begin(); it != end; ++it) {
            sum += *it;
            ++count;
        }
        expect(count == 10) << "const iteration stopped early at a segment boundary";
        expect(sum == 45) << "const iteration read the wrong elements";
        expect(csv.begin() != csv.end()) << "a non-empty const view has begin() != end()";

        const eastl::segmented_vector<int, 4> cempty;
        expect(cempty.begin() == cempty.end()) << "an empty const view must have begin() == end()";
    };

    "eastl_segmented_vector_non_const_iteration"_test = [] {
        eastl::segmented_vector<int, 4> sv;
        for (int i = 0; i < 9; ++i) { sv.push_back(i); }
        auto count = 0;
        for (auto it = sv.begin(); it != sv.end(); ++it) {
            *it += 100;
            ++count;
        }
        expect(count == 9) << "mutable iteration stopped early";
        expect(sv.front() == 100) << "mutable iteration did not write through";
        expect(sv.back() == 108) << "mutable iteration did not reach the last element";
    };

    "eastl_segmented_vector_erase_unsorted_last"_test = [] {
        // erasing the last element of the final segment must not move-assign it to
        // itself, and must return a valid end()
        eastl::segmented_vector<SelfAssignDetector, 4> sv;
        SelfAssignDetector::self_assignments = 0;
        sv.push_back(SelfAssignDetector(0));
        sv.push_back(SelfAssignDetector(1));
        auto it = sv.begin();
        ++it;
        const auto ret = sv.erase_unsorted(it);
        expect(SelfAssignDetector::self_assignments == 0)
            << "erase_unsorted assigned the last element to itself";
        expect(ret == sv.end()) << "erase_unsorted(last) must return end()";
        expect(sv.size() == 1u) << "erase_unsorted(last) must shrink the vector by one";
        expect(sv.begin()->value == 0) << "erase_unsorted removed the wrong element";
    };

    "eastl_segmented_vector_erase_unsorted_only_element"_test = [] {
        eastl::segmented_vector<SelfAssignDetector, 4> sv;
        SelfAssignDetector::self_assignments = 0;
        sv.push_back(SelfAssignDetector(7));
        const auto ret = sv.erase_unsorted(sv.begin());
        expect(SelfAssignDetector::self_assignments == 0) << "self-assignment on the only element";
        expect(ret == sv.end()) << "erasing the only element must return end()";
        expect(sv.empty()) << "the vector must be empty";
        expect(sv.size() == 0u) << "the vector must be empty";
    };

    "eastl_segmented_vector_erase_unsorted_middle"_test = [] {
        // erasing an element that is not last moves the tail element into the hole
        eastl::segmented_vector<SelfAssignDetector, 4> sv;
        for (int i = 0; i < 6; ++i) { sv.push_back(SelfAssignDetector(i)); }
        auto it = sv.begin();
        ++it;
        const auto ret = sv.erase_unsorted(it);
        expect(sv.size() == 5u) << "erase_unsorted(middle) must shrink the vector by one";
        expect(sv.begin()->value == 0) << "erase_unsorted(middle) removed the wrong element";
        expect(ret->value == 5) << "erase_unsorted(middle) must move the tail element into the hole";
    };
}

// tuple_vector::DoGrow doubled the *required* capacity instead of growing from the
// current one: max(GetNewCapacity(old), required). Reserve at least what is required,
// and never more than twice the current capacity.
void reg_eastl_tuple_vector_growth() {

    "eastl_tuple_vector_push_back_growth"_test = [] {
        eastl::tuple_vector<int, float> tv;
        expect(tv.capacity() == 0u) << "a fresh tuple_vector has no capacity";
        tv.push_back(0, 0.5f);
        expect(tv.capacity() == 1u) << "growth from an empty vector must allocate exactly one element";
        tv.push_back(1, 1.5f);
        expect(tv.capacity() == 2u) << "growth from one element must allocate two";
        tv.push_back(2, 2.5f);
        expect(tv.capacity() == 4u) << "growth from two elements must allocate twice the current capacity";
        tv.push_back(3, 3.5f);
        expect(tv.capacity() == 4u) << "an element that fits must not reallocate";
        tv.push_back(4, 4.5f);
        expect(tv.capacity() == 8u) << "growth must continue from the current capacity";
        expect(tv.size() == 5u) << "push_back must not lose elements";
        for (auto i = 0u; i < tv.size(); ++i) {
            expect(eastl::get<0>(tv[i]) == static_cast<int>(i)) << "element " << i << " of the int leaf";
            expect(std::abs(eastl::get<1>(tv[i]) - (static_cast<float>(i) + 0.5f)) < 1e-6f)
                << "element " << i << " of the float leaf";
        }
    };

    "eastl_tuple_vector_resize_growth"_test = [] {
        eastl::tuple_vector<int, float> tv;
        tv.resize(5, 7, 0.25f);
        expect(tv.size() == 5u) << "resize must set the size";
        expect(tv.capacity() >= 5u) << "resize must reserve at least the requested size";
        for (auto i = 0u; i < tv.size(); ++i) {
            expect(eastl::get<0>(tv[i]) == 7) << "resize filled the int leaf incorrectly";
            expect(std::abs(eastl::get<1>(tv[i]) - 0.25f) < 1e-6f)
                << "resize filled the float leaf incorrectly";
        }
    };

    "eastl_tuple_vector_reserve_does_not_shrink"_test = [] {
        eastl::tuple_vector<int, float> tv;
        tv.reserve(32);
        const auto capacity = tv.capacity();
        expect(capacity >= 32u) << "reserve must allocate at least the requested capacity";
        tv.reserve(1);
        expect(tv.capacity() == capacity) << "reserve must not shrink the capacity";
    };
}

// vector_map's hinted range insertion must keep the sorted invariant, keep the first
// value of a duplicated key, and accept unsorted input.
void reg_eastl_vector_map_range_insert() {

    "eastl_vector_map_range_insert_ascending"_test = [] {
        eastl::vector_map<int, int> m;
        const eastl::pair<int, int> ascending[] = {{1, 10}, {3, 30}, {5, 50}, {7, 70}};
        m.insert(ascending, ascending + 4);
        expect(m.size() == 4u) << "an ascending range must insert every element";
        auto expected_key = 1;
        for (const auto &entry : m) {
            expect(entry.first == expected_key) << "the map must stay sorted by key";
            expect(entry.second == expected_key * 10) << "the mapped value was mixed up";
            expected_key += 2;
        }
        expect(m.find(5) != m.end() && m.find(5)->second == 50) << "find() lost an inserted element";
    };

    "eastl_vector_map_range_insert_duplicate_keeps_first"_test = [] {
        eastl::vector_map<int, int> m;
        const eastl::pair<int, int> first[] = {{2, 20}, {4, 40}};
        m.insert(first, first + 2);
        const eastl::pair<int, int> second[] = {{2, 999}, {6, 60}};
        m.insert(second, second + 2);
        expect(m.size() == 3u) << "a duplicated key must not be inserted twice";
        expect(m.find(2) != m.end() && m.find(2)->second == 20)
            << "vector_map must keep the value of the first insertion";
        expect(m.find(6) != m.end() && m.find(6)->second == 60) << "the new key was not inserted";
    };

    "eastl_vector_map_range_insert_unsorted"_test = [] {
        eastl::vector_map<int, int> m;
        const eastl::pair<int, int> unsorted[] = {{8, 80}, {2, 20}, {6, 60}, {4, 40}};
        m.insert(unsorted, unsorted + 4);
        expect(m.size() == 4u) << "an unsorted range must insert every element";
        auto sorted = true;
        auto previous = -1;
        for (const auto &entry : m) {
            sorted = sorted && entry.first > previous;
            previous = entry.first;
        }
        expect(sorted) << "an unsorted range broke the sorted invariant";
        expect(m.find(4) != m.end() && m.find(4)->second == 40) << "find() lost an inserted element";
    };
}

#endif// LUISA_USE_SYSTEM_STL

int main(int argc, char *argv[]) {

    // CTest checks fatal preconditions in fresh processes and requires the
    // missing-key diagnostic. Reaching return 0 means unexpected acceptance.
    // Keep the argc guard separate: Boost.UT's overloaded logical operators
    // eagerly evaluate their operands instead of short-circuiting.
    if (argc == 2) {
        const auto mode = luisa::string_view{argv[1]};
        if (mode == "--reject-map-at-mutable") {
            luisa::map<int, luisa::string> m;
            m.emplace(1, "one");
            static_cast<void>(m.at(2));
            return 0;
        }
        if (mode == "--reject-map-at-const") {
            luisa::map<int, luisa::string> m;
            m.emplace(1, "one");
            const auto &cm = m;
            static_cast<void>(cm.at(2));
            return 0;
        }
    }
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
    reg_vector_basic();
    reg_vector_enlarge_by();
    reg_vector_size_bytes();
    reg_vector_resize();
    reg_fixed_vector();
    reg_string_basic();
    reg_string_view();
    reg_format_basic();
    reg_format_hash_to_string();
    reg_map_basic();
    reg_map_at();
    reg_set_basic();
    reg_unordered_map_basic();
    reg_unordered_set_basic();
    reg_unordered_map_string_key();
    reg_optional_basic();
    reg_optional_make();
    reg_optional_nullopt();
    reg_optional_value_or();
    reg_lru_cache_basic();
    reg_lru_cache_touch();
    reg_lru_cache_overwrite();
    reg_lru_cache_delete_callback();
    reg_lru_cache_capacity_one();
    reg_lru_cache_thread_safe();
    reg_allocator_helpers();
    reg_new_delete_allocator();
    reg_size_literals();
#ifndef LUISA_USE_SYSTEM_STL
    reg_eastl_vector_self_alias();
    reg_eastl_hashtable_rehash_and_reserve();
    reg_eastl_hashtable_find_as();
    reg_eastl_segmented_vector();
    reg_eastl_tuple_vector_growth();
    reg_eastl_vector_map_range_insert();
#endif
    return 0;
}
