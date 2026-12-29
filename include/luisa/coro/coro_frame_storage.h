#pragma once

#include <luisa/core/logging.h>
#include <luisa/core/stl/algorithm.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/vector.h>
#include <luisa/coro/coro_graph.h>
#include <luisa/dsl/coro_frame.h>
#include <luisa/dsl/expr_traits.h>
#include <luisa/dsl/resource.h>
#include <luisa/dsl/shared.h>
#include <luisa/dsl/stmt.h>
#include <luisa/runtime/byte_buffer.h>

#include <array>
#include <limits>

namespace luisa::compute::coro {

inline constexpr luisa::string_view coro_frame_raw_access_comment =
    "luisa.coro.frame.raw";

struct CoroFrameStorageLayout {
    struct PackedChunk {
        size_t capacity_stride{0u};
        uint8_t width{0u};
        std::array<uint32_t, 4u> fields{0u, 0u, 0u, 0u};
    };

    luisa::vector<size_t> field_offsets;
    luisa::vector<size_t> field_strides;
    // For a runtime-capacity SoA layout, field i starts at
    //   field_offsets[i] + capacity * field_capacity_strides[i] + frame_index * field_strides[i].
    // Static SoA and AoS layouts leave this vector empty. Keeping the pool
    // capacity out of the constant term makes shader structure (and therefore
    // its cache identity) independent of the allocation size.
    luisa::vector<size_t> field_capacity_strides;
    luisa::vector<PackedChunk> packed_chunks;
    luisa::vector<uint8_t> omitted_fields;
    size_t frame_stride{0u};
    size_t size_bytes{0u};

    [[nodiscard]] auto is_field_omitted(size_t field_index) const noexcept {
        return field_index < omitted_fields.size() &&
               omitted_fields[field_index] != 0u;
    }

    [[nodiscard]] auto has_compact_token_byte() const noexcept {
        return field_strides.size() > 6u && field_strides[6u] == 1u;
    }

    [[nodiscard]] auto has_runtime_capacity() const noexcept {
        return !field_capacity_strides.empty();
    }

    [[nodiscard]] static auto is_packable_dword_field_type(const Type *type) noexcept {
        return type != nullptr &&
               type->size() == 4u &&
               type->alignment() <= 4u &&
               (type->is_scalar() || type->is_vector()) &&
               !type->is_bool_or_bool_vector();
    }

    [[nodiscard]] static auto make_aos(
        const CoroFrameDesc &desc, size_t capacity,
        luisa::span<const size_t> omitted_fields = {}) noexcept {
        CoroFrameStorageLayout layout;
        auto field_count = desc.frame_field_count();
        layout.omitted_fields.assign(field_count, 0u);
        for (auto f : omitted_fields) {
            if (f < field_count) { layout.omitted_fields[f] = 1u; }
        }
        auto *frame_type = desc.frame_type();
        if (omitted_fields.empty()) {
            layout.frame_stride = frame_type->size();
            layout.size_bytes = layout.frame_stride * capacity;
            layout.field_offsets.reserve(field_count);
            size_t offset = 0u;
            for (auto i = 0u; i < field_count; i++) {
                auto *type = desc.frame_field_type(i);
                auto alignment = type->alignment();
                offset = (offset + alignment - 1u) / alignment * alignment;
                layout.field_offsets.emplace_back(offset);
                layout.field_strides.emplace_back(0u);
                offset += type->size();
            }
        } else {
            layout.field_offsets.resize(field_count, 0u);
            layout.field_strides.resize(field_count, 0u);
            size_t offset = 0u;
            size_t max_align = 4u;
            for (auto i = 0u; i < field_count; i++) {
                if (layout.omitted_fields[i] != 0u) { continue; }
                auto *type = desc.frame_field_type(i);
                auto alignment = type->alignment();
                max_align = std::max(max_align, alignment);
                offset = (offset + alignment - 1u) / alignment * alignment;
                layout.field_offsets[i] = offset;
                offset += type->size();
            }
            layout.frame_stride = (offset + max_align - 1u) / max_align * max_align;
            layout.size_bytes = (layout.frame_stride * capacity + 3u) / 4u * 4u;
        }
        return layout;
    }

    [[nodiscard]] static auto make_soa(
        const CoroFrameDesc &desc, size_t capacity,
        luisa::span<const size_t> omitted_fields = {}) noexcept {
        CoroFrameStorageLayout layout;
        auto field_count = desc.frame_field_count();
        layout.omitted_fields.assign(field_count, 0u);
        for (auto f : omitted_fields) {
            if (f < field_count) { layout.omitted_fields[f] = 1u; }
        }
        layout.field_offsets.resize(field_count, 0u);
        layout.field_strides.resize(field_count, 0u);
        size_t size_bytes = 0u;
        for (auto i = 0u; i < field_count; i++) {
            if (layout.omitted_fields[i] != 0u) { continue; }
            auto *type = desc.frame_field_type(i);
            auto alignment = std::max<size_t>(type->alignment(), 4u);
            auto stride = (type->size() + alignment - 1u) / alignment * alignment;
            size_bytes = (size_bytes + alignment - 1u) / alignment * alignment;
            layout.field_offsets[i] = size_bytes;
            layout.field_strides[i] = stride;
            size_bytes += stride * capacity;
        }
        layout.size_bytes = (size_bytes + 3u) / 4u * 4u;
        return layout;
    }

    /// Build an SoA layout whose device-side address expressions accept the
    /// frame-pool capacity as a shader argument. Fields are placed in
    /// non-increasing alignment order. Since DSL alignments are powers of two,
    /// every preceding field stride is then a multiple of the current field's
    /// alignment, so each base has the linear form `prefix_stride * capacity`
    /// for every positive capacity; no capacity-dependent padding constant is
    /// required.
    [[nodiscard]] static auto make_runtime_soa(
        const CoroFrameDesc &desc, size_t capacity,
        luisa::span<const size_t> omitted_fields = {}) noexcept {
        LUISA_ASSERT(capacity != 0u,
                     "A runtime-capacity coroutine SoA must contain at least one frame.");
        CoroFrameStorageLayout layout;
        auto field_count = desc.frame_field_count();
        layout.omitted_fields.assign(field_count, 0u);
        for (auto f : omitted_fields) {
            if (f < field_count) { layout.omitted_fields[f] = 1u; }
        }
        layout.field_offsets.resize(field_count, 0u);
        layout.field_strides.resize(field_count, 0u);
        layout.field_capacity_strides.resize(field_count, 0u);

        luisa::vector<size_t> storage_order;
        storage_order.reserve(field_count);
        for (auto i = 0u; i < field_count; i++) {
            if (layout.omitted_fields[i] == 0u) {
                storage_order.emplace_back(i);
            }
        }
        luisa::sort(
            storage_order.begin(), storage_order.end(),
            [&desc](auto lhs, auto rhs) noexcept {
                auto lhs_alignment =
                    std::max<size_t>(desc.frame_field_type(lhs)->alignment(), 4u);
                auto rhs_alignment =
                    std::max<size_t>(desc.frame_field_type(rhs)->alignment(), 4u);
                return lhs_alignment != rhs_alignment ?
                           lhs_alignment > rhs_alignment :
                           lhs < rhs;
            });

        size_t prefix_stride = 0u;
        for (auto field_index : storage_order) {
            auto *type = desc.frame_field_type(field_index);
            auto alignment = std::max<size_t>(type->alignment(), 4u);
            LUISA_ASSERT((alignment & (alignment - 1u)) == 0u,
                         "Coroutine frame field alignment {} is not a power of two.",
                         alignment);
            auto stride =
                (type->size() + alignment - 1u) / alignment * alignment;
            LUISA_ASSERT(prefix_stride % alignment == 0u,
                         "Runtime coroutine SoA ordering failed to preserve field alignment.");
            LUISA_ASSERT(
                prefix_stride <= std::numeric_limits<size_t>::max() - stride,
                "Coroutine SoA per-frame stride overflows size_t.");
            layout.field_capacity_strides[field_index] = prefix_stride;
            layout.field_strides[field_index] = stride;
            prefix_stride += stride;
        }
        LUISA_ASSERT(
            prefix_stride == 0u ||
                capacity <= std::numeric_limits<size_t>::max() / prefix_stride,
            "Coroutine SoA allocation size overflows size_t (capacity={}, stride={}).",
            capacity, prefix_stride);
        layout.frame_stride = prefix_stride;
        layout.size_bytes = (prefix_stride * capacity + 3u) / 4u * 4u;
        LUISA_ASSERT(
            layout.size_bytes <= std::numeric_limits<uint>::max(),
            "Coroutine SoA byte offsets exceed the current 32-bit byte-buffer ABI "
            "(capacity={}, stride={}, bytes={}).",
            capacity, prefix_stride, layout.size_bytes);
        return layout;
    }

    /// Build a runtime-capacity SoA layout that packs 4-byte scalar/vector
    /// fields into wide 16-byte (`uint4`) and 8-byte (`uint2`) chunks by exact
    /// co-access equivalence class first and greedy co-access overlap second,
    /// omits unreferenced fields (such as unused reserved identity slots), and
    /// optionally stores `target_token` (field 6) as a 1-byte `ubyte` array.
    [[nodiscard]] static auto make_packed_runtime_soa(
        const CoroFrameDesc &desc, size_t capacity,
        luisa::span<const luisa::vector<size_t>> active_field_sets,
        luisa::span<const size_t> standalone_fields = {},
        bool compact_token_byte = false,
        uint32_t min_jaccard_pct = 100u,
        luisa::span<const size_t> omitted_fields = {}) noexcept {
        LUISA_ASSERT(capacity != 0u,
                     "A runtime-capacity coroutine SoA must contain at least one frame.");
        if (active_field_sets.empty()) {
            return make_runtime_soa(desc, capacity, omitted_fields);
        }
        auto field_count = desc.frame_field_count();
        luisa::vector<uint8_t> omitted(field_count, 0u);
        for (auto f : omitted_fields) {
            if (f < field_count) { omitted[f] = 1u; }
        }
        luisa::vector<uint8_t> referenced(field_count, 0u);
        luisa::vector<uint8_t> standalone(field_count, 0u);
        for (size_t f = 0u;
             f < std::min<size_t>(field_count, CoroFrameDesc::reserved_field_count);
             ++f) {
            standalone[f] = 1u;
        }
        for (auto f : standalone_fields) {
            if (f < field_count && omitted[f] == 0u) {
                standalone[f] = 1u;
                referenced[f] = 1u;
            }
        }
        for (const auto &set : active_field_sets) {
            for (auto f : set) {
                if (f < field_count && omitted[f] == 0u) { referenced[f] = 1u; }
            }
        }
        for (size_t f = 0u; f < field_count; ++f) {
            if (omitted[f] != 0u) { referenced[f] = 0u; }
            if (!is_packable_dword_field_type(desc.frame_field_type(f))) {
                standalone[f] = 1u;
            }
        }

        auto word_count = (active_field_sets.size() + 63u) / 64u;
        luisa::vector<luisa::vector<uint64_t>> signatures(
            field_count, luisa::vector<uint64_t>(word_count, 0ull));
        for (size_t s = 0u; s < active_field_sets.size(); ++s) {
            auto word = s >> 6u;
            auto bit = uint64_t{1ull} << (s & 63u);
            for (auto f : active_field_sets[s]) {
                if (f < field_count && standalone[f] == 0u) {
                    signatures[f][word] |= bit;
                }
            }
        }

        struct StorageGroup {
            size_t alignment{4u};
            size_t stride{4u};
            uint8_t width{1u};
            std::array<uint32_t, 4u> fields{0u, 0u, 0u, 0u};
        };
        luisa::vector<StorageGroup> groups;
        groups.reserve(field_count);

        struct LeftoverPair {
            std::array<uint32_t, 2u> fields{0u, 0u};
            luisa::vector<uint64_t> sig;
            uint8_t used{0u};
        };
        struct LeftoverSingle {
            uint32_t field{0u};
            luisa::vector<uint64_t> sig;
            uint8_t used{0u};
        };
        luisa::vector<LeftoverPair> leftover_pairs;
        luisa::vector<LeftoverSingle> leftover_singles;

        auto popcount64 = [](uint64_t v) noexcept -> uint32_t {
            uint32_t c = 0u;
            while (v != 0ull) {
                v &= (v - 1ull);
                ++c;
            }
            return c;
        };
        auto sig_score = [&](const luisa::vector<uint64_t> &a,
                             const luisa::vector<uint64_t> &b) noexcept -> uint64_t {
            uint32_t inter = 0u;
            uint32_t uni = 0u;
            for (size_t w = 0u; w < a.size(); ++w) {
                inter += popcount64(a[w] & b[w]);
                uni += popcount64(a[w] | b[w]);
            }
            if (uni == 0u) { return 0ull; }
            return (static_cast<uint64_t>(inter) << 16u) |
                   static_cast<uint64_t>((inter * 1024u) / uni);
        };

        const bool use_compact_token =
            compact_token_byte && field_count > 6u && referenced[6u] != 0u;

        luisa::vector<uint8_t> placed(field_count, 0u);
        for (size_t f = 0u; f < field_count; ++f) {
            if (placed[f] != 0u) { continue; }
            if (referenced[f] == 0u) {
                placed[f] = 1u;
                continue;
            }
            auto non_zero = std::any_of(
                signatures[f].begin(), signatures[f].end(),
                [](uint64_t w) noexcept { return w != 0ull; });
            if (standalone[f] != 0u || !non_zero) {
                placed[f] = 1u;
                if (f == 6u && use_compact_token) {
                    groups.emplace_back(StorageGroup{
                        .alignment = 1u,
                        .stride = 1u,
                        .width = 1u,
                        .fields = {6u, 0u, 0u, 0u}});
                    continue;
                }
                auto *type = desc.frame_field_type(f);
                auto alignment = std::max<size_t>(type->alignment(), 4u);
                LUISA_ASSERT((alignment & (alignment - 1u)) == 0u,
                             "Coroutine frame field alignment {} is not a power of two.",
                             alignment);
                auto stride = (type->size() + alignment - 1u) / alignment * alignment;
                groups.emplace_back(StorageGroup{
                    .alignment = alignment,
                    .stride = stride,
                    .width = 1u,
                    .fields = {static_cast<uint32_t>(f), 0u, 0u, 0u}});
                continue;
            }
            luisa::vector<uint32_t> equiv;
            equiv.emplace_back(static_cast<uint32_t>(f));
            placed[f] = 1u;
            for (size_t g = f + 1u; g < field_count; ++g) {
                if (placed[g] == 0u && standalone[g] == 0u &&
                    referenced[g] != 0u &&
                    signatures[g] == signatures[f]) {
                    equiv.emplace_back(static_cast<uint32_t>(g));
                    placed[g] = 1u;
                }
            }
            size_t cursor = 0u;
            while (cursor + 4u <= equiv.size()) {
                groups.emplace_back(StorageGroup{
                    .alignment = 16u,
                    .stride = 16u,
                    .width = 4u,
                    .fields = {equiv[cursor], equiv[cursor + 1u],
                               equiv[cursor + 2u], equiv[cursor + 3u]}});
                cursor += 4u;
            }
            if (cursor + 2u <= equiv.size()) {
                leftover_pairs.emplace_back(LeftoverPair{
                    .fields = {equiv[cursor], equiv[cursor + 1u]},
                    .sig = signatures[f],
                    .used = 0u});
                cursor += 2u;
            }
            while (cursor < equiv.size()) {
                leftover_singles.emplace_back(LeftoverSingle{
                    .field = equiv[cursor],
                    .sig = signatures[f],
                    .used = 0u});
                ++cursor;
            }
        }

        auto sig_jaccard_pct = [&](const luisa::vector<uint64_t> &a,
                                   const luisa::vector<uint64_t> &b) noexcept -> uint32_t {
            uint32_t inter = 0u;
            uint32_t uni = 0u;
            for (size_t w = 0u; w < a.size(); ++w) {
                inter += popcount64(a[w] & b[w]);
                uni += popcount64(a[w] | b[w]);
            }
            if (uni == 0u || inter == 0u) { return 0u; }
            return (inter * 100u) / uni;
        };

        // Stage 2A: greedily merge leftover exact-signature pairs into uint4 chunks
        // ONLY when their co-access Jaccard similarity >= min_jaccard_pct
        // (preserving 8B-aligned (0,1) and (2,3) halves for partial uint2 stores
        // without mixing frequently and rarely accessed fields).
        if (min_jaccard_pct < 100u) {
            for (size_t i = 0u; i < leftover_pairs.size(); ++i) {
                if (leftover_pairs[i].used != 0u) { continue; }
                size_t best_j = leftover_pairs.size();
                uint64_t best_score = 0ull;
                for (size_t j = i + 1u; j < leftover_pairs.size(); ++j) {
                    if (leftover_pairs[j].used != 0u) { continue; }
                    if (sig_jaccard_pct(leftover_pairs[i].sig, leftover_pairs[j].sig) < min_jaccard_pct) {
                        continue;
                    }
                    auto sc = sig_score(leftover_pairs[i].sig, leftover_pairs[j].sig);
                    if (best_j == leftover_pairs.size() || sc > best_score) {
                        best_j = j;
                        best_score = sc;
                    }
                }
                if (best_j < leftover_pairs.size()) {
                    leftover_pairs[i].used = 1u;
                    leftover_pairs[best_j].used = 1u;
                    groups.emplace_back(StorageGroup{
                        .alignment = 16u,
                        .stride = 16u,
                        .width = 4u,
                        .fields = {leftover_pairs[i].fields[0],
                                   leftover_pairs[i].fields[1],
                                   leftover_pairs[best_j].fields[0],
                                   leftover_pairs[best_j].fields[1]}});
                }
            }
        }

        // Stage 2B: if an unpaired exact-signature pair remains and >= 2 matching singles exist,
        // combine them into a uint4 chunk (keeping the exact pair in lanes 0..1).
        for (size_t i = 0u; i < leftover_pairs.size(); ++i) {
            if (leftover_pairs[i].used != 0u) { continue; }
            auto pick_best_single = [&](const luisa::vector<uint64_t> &ref_sig,
                                        size_t exclude_k) noexcept {
                size_t best_k = leftover_singles.size();
                uint64_t best_sc = 0ull;
                if (min_jaccard_pct >= 100u) { return best_k; }
                for (size_t k = 0u; k < leftover_singles.size(); ++k) {
                    if (k == exclude_k || leftover_singles[k].used != 0u) { continue; }
                    if (sig_jaccard_pct(ref_sig, leftover_singles[k].sig) < min_jaccard_pct) {
                        continue;
                    }
                    auto sc = sig_score(ref_sig, leftover_singles[k].sig);
                    if (best_k == leftover_singles.size() || sc > best_sc) {
                        best_k = k;
                        best_sc = sc;
                    }
                }
                return best_k;
            };
            auto k0 = pick_best_single(leftover_pairs[i].sig, leftover_singles.size());
            auto k1 = (k0 < leftover_singles.size()) ?
                          pick_best_single(leftover_pairs[i].sig, k0) :
                          leftover_singles.size();
            if (k0 < leftover_singles.size() && k1 < leftover_singles.size()) {
                leftover_singles[k0].used = 1u;
                leftover_singles[k1].used = 1u;
                leftover_pairs[i].used = 1u;
                groups.emplace_back(StorageGroup{
                    .alignment = 16u,
                    .stride = 16u,
                    .width = 4u,
                    .fields = {leftover_pairs[i].fields[0],
                               leftover_pairs[i].fields[1],
                               leftover_singles[k0].field,
                               leftover_singles[k1].field}});
            } else {
                leftover_pairs[i].used = 1u;
                groups.emplace_back(StorageGroup{
                    .alignment = 8u,
                    .stride = 8u,
                    .width = 2u,
                    .fields = {leftover_pairs[i].fields[0],
                               leftover_pairs[i].fields[1], 0u, 0u}});
            }
        }

        // Stage 2C: greedily pack remaining singles into uint4/uint2 chunks ONLY when
        // every member has >= min_jaccard_pct overlap with the seed signature.
        if (min_jaccard_pct < 100u) {
            for (size_t seed = 0u; seed < leftover_singles.size(); ++seed) {
                if (leftover_singles[seed].used != 0u) { continue; }
                std::array<size_t, 4u> picked{seed, 0u, 0u, 0u};
                uint8_t picked_count = 1u;
                const auto &seed_sig = leftover_singles[seed].sig;
                for (uint8_t lane = 1u; lane < 4u; ++lane) {
                    size_t best_k = leftover_singles.size();
                    uint64_t best_sc = 0ull;
                    for (size_t k = seed + 1u; k < leftover_singles.size(); ++k) {
                        if (leftover_singles[k].used != 0u) { continue; }
                        bool already = false;
                        for (uint8_t p = 0u; p < picked_count; ++p) {
                            if (picked[p] == k) { already = true; break; }
                        }
                        if (already) { continue; }
                        if (sig_jaccard_pct(seed_sig, leftover_singles[k].sig) < min_jaccard_pct) {
                            continue;
                        }
                        auto sc = sig_score(seed_sig, leftover_singles[k].sig);
                        if (best_k == leftover_singles.size() || sc > best_sc) {
                            best_k = k;
                            best_sc = sc;
                        }
                    }
                    if (best_k == leftover_singles.size()) { break; }
                    picked[picked_count++] = best_k;
                }
                if (picked_count == 4u) {
                    for (uint8_t p = 0u; p < 4u; ++p) { leftover_singles[picked[p]].used = 1u; }
                    groups.emplace_back(StorageGroup{
                        .alignment = 16u,
                        .stride = 16u,
                        .width = 4u,
                        .fields = {leftover_singles[picked[0]].field,
                                   leftover_singles[picked[1]].field,
                                   leftover_singles[picked[2]].field,
                                   leftover_singles[picked[3]].field}});
                } else if (picked_count >= 2u) {
                    leftover_singles[picked[0]].used = 1u;
                    leftover_singles[picked[1]].used = 1u;
                    groups.emplace_back(StorageGroup{
                        .alignment = 8u,
                        .stride = 8u,
                        .width = 2u,
                        .fields = {leftover_singles[picked[0]].field,
                                   leftover_singles[picked[1]].field, 0u, 0u}});
                }
            }
        }

        // Stage 2D: emit remaining unmatched singles as standalone 4B fields.
        for (const auto &s : leftover_singles) {
            if (s.used == 0u) {
                groups.emplace_back(StorageGroup{
                    .alignment = 4u,
                    .stride = 4u,
                    .width = 1u,
                    .fields = {s.field, 0u, 0u, 0u}});
            }
        }

        luisa::sort(groups.begin(), groups.end(),
                    [](const StorageGroup &lhs, const StorageGroup &rhs) noexcept {
                        return lhs.alignment != rhs.alignment ?
                                   lhs.alignment > rhs.alignment :
                                   lhs.fields[0] < rhs.fields[0];
                    });

        CoroFrameStorageLayout layout;
        layout.omitted_fields = std::move(omitted);
        layout.field_offsets.resize(field_count, 0u);
        layout.field_strides.resize(field_count, 0u);
        layout.field_capacity_strides.resize(field_count, 0u);
        size_t prefix_stride = 0u;
        for (const auto &group : groups) {
            LUISA_ASSERT(prefix_stride % group.alignment == 0u,
                         "Packed runtime coroutine SoA ordering failed to preserve alignment.");
            LUISA_ASSERT(
                prefix_stride <= std::numeric_limits<size_t>::max() - group.stride,
                "Coroutine SoA per-frame stride overflows size_t.");
            if (group.width == 4u || group.width == 2u) {
                layout.packed_chunks.emplace_back(PackedChunk{
                    .capacity_stride = prefix_stride,
                    .width = group.width,
                    .fields = group.fields});
                for (uint8_t lane = 0u; lane < group.width; ++lane) {
                    auto field_index = group.fields[lane];
                    layout.field_capacity_strides[field_index] = prefix_stride;
                    layout.field_strides[field_index] = group.stride;
                    layout.field_offsets[field_index] = static_cast<size_t>(lane) * 4u;
                }
            } else {
                auto field_index = group.fields[0];
                layout.field_capacity_strides[field_index] = prefix_stride;
                layout.field_strides[field_index] = group.stride;
                layout.field_offsets[field_index] = 0u;
            }
            prefix_stride += group.stride;
        }
        LUISA_ASSERT(
            prefix_stride == 0u ||
                capacity <= std::numeric_limits<size_t>::max() / prefix_stride,
            "Coroutine SoA allocation size overflows size_t (capacity={}, stride={}).",
            capacity, prefix_stride);
        layout.frame_stride = prefix_stride;
        auto raw_bytes = prefix_stride * capacity;
        layout.size_bytes = (raw_bytes + 3u) / 4u * 4u;
        LUISA_ASSERT(
            layout.size_bytes <= std::numeric_limits<uint>::max(),
            "Coroutine SoA byte offsets exceed the current 32-bit byte-buffer ABI "
            "(capacity={}, stride={}, bytes={}).",
            capacity, prefix_stride, layout.size_bytes);
        return layout;
    }
};

inline void coro_frame_mark_raw_access(
    const CoroFrameStorageLayout &layout) noexcept {
    if (layout.size_bytes <= std::numeric_limits<uint>::max()) {
        luisa::compute::detail::comment(coro_frame_raw_access_comment);
    }
}

[[nodiscard]] inline auto coro_frame_is_active_field(
    size_t index, luisa::optional<luisa::span<const size_t>> active_fields,
    bool include_reserved_fields = true) noexcept {
    if (include_reserved_fields &&
        index < CoroFrameDesc::reserved_field_count) { return true; }
    return !active_fields || std::find(active_fields->begin(), active_fields->end(), index) != active_fields->end();
}

inline void coro_frame_append_unique(luisa::vector<size_t> &fields, size_t field) noexcept {
    if (std::find(fields.begin(), fields.end(), field) == fields.end()) {
        fields.emplace_back(field);
    }
}

[[nodiscard]] inline auto coro_frame_collect_input_fields(const CoroGraph &graph, size_t node_index) noexcept {
    return luisa::vector<size_t>{graph.node(node_index).input_fields};
}

[[nodiscard]] inline auto coro_frame_collect_output_fields(const CoroGraph &graph, size_t node_index) noexcept {
    return luisa::vector<size_t>{graph.node(node_index).output_fields};
}

[[nodiscard]] inline auto coro_frame_collect_output_fields(const CoroGraph &graph,
                                                          size_t node_index,
                                                          size_t target_index) noexcept {
    luisa::vector<size_t> fields;
    if (auto *edge = graph.edge(node_index, target_index)) {
        for (auto field : edge->store_fields) {
            coro_frame_append_unique(fields, field);
        }
    }
    luisa::sort(fields.begin(), fields.end());
    return fields;
}

/// Return the exact token-indexed frame state that must survive relocation of
/// a queued continuation. CoroGraph projects cfg-distill's already solved
/// live_begin sets onto physical frame fields; do not infer this state from
/// immediate callable inputs or materialized stores, because both omit
/// dormant pass-through values by design.
[[nodiscard]] inline auto coro_frame_collect_relocation_fields(
    const CoroGraph &graph, size_t frame_field_count,
    size_t domain_id = 0u) noexcept {
    luisa::vector<luisa::vector<size_t>> relocation_fields;
    relocation_fields.reserve(graph.node_count());
    for (auto &&node : graph.nodes()) {
        if (node.domain_id != domain_id) {
            relocation_fields.emplace_back();
            continue;
        }
        auto fields = luisa::vector<size_t>{node.relocation_fields};
        for (auto field : fields) {
            LUISA_ASSERT(
                field < frame_field_count,
                "Coroutine node {} relocation field {} is outside frame field "
                "count {}.",
                node.index, field, frame_field_count);
        }
        luisa::sort(fields.begin(), fields.end());
        fields.erase(std::unique(fields.begin(), fields.end()), fields.end());
        relocation_fields.emplace_back(std::move(fields));
    }
    return relocation_fields;
}

/// Scheduler-visible coroutine frame transport contract.
///
/// For continuation t and graph edge s -> t:
///
///   load[t]       = fields actually read by continuation t
///   store[s][t]   = fields defined on s -> t and live in t
///   relocate[t]   = complete token-indexed resident payload R[t]
///
/// Impossible graph edges have an empty store set. A scheduler that keeps its
/// routing token in frame storage may request field 6 in every realizable
/// output (including the implicit normal-return outcome zero) and queued
/// relocation payload;
/// schedulers with a separate token/index queue must not duplicate it.
struct CoroFrameIOPlanConfig {
    bool externalize_target_token{false};
};

struct CoroFrameIOPlan {
    luisa::vector<luisa::vector<size_t>> input_fields;
    luisa::vector<luisa::vector<luisa::vector<size_t>>>
        transition_output_fields;
    luisa::vector<luisa::vector<size_t>> relocation_fields;

    [[nodiscard]] auto input(size_t node) const noexcept {
        return luisa::span<const size_t>{input_fields[node]};
    }
    [[nodiscard]] auto output(size_t source, size_t target) const noexcept {
        return luisa::span<const size_t>{
            transition_output_fields[source][target]};
    }
    [[nodiscard]] auto relocation(size_t node) const noexcept {
        return luisa::span<const size_t>{relocation_fields[node]};
    }
};

[[nodiscard]] inline auto coro_frame_make_io_plan(
    const CoroGraph &graph, size_t frame_field_count,
    CoroFrameIOPlanConfig config = {},
    size_t domain_id = 0u) noexcept {
    CoroFrameIOPlan plan;
    auto node_count = graph.node_count();
    plan.input_fields.resize(node_count);
    plan.transition_output_fields.resize(node_count);
    plan.relocation_fields = coro_frame_collect_relocation_fields(
        graph, frame_field_count, domain_id);
    for (auto node = 0u; node < node_count; ++node) {
        plan.transition_output_fields[node].resize(node_count);
        if (graph.node(node).domain_id != domain_id) { continue; }
        plan.input_fields[node] = coro_frame_collect_input_fields(
            graph, node);
        for (auto field : plan.input_fields[node]) {
            LUISA_ASSERT(field < frame_field_count,
                         "Coroutine input field {} is outside frame field "
                         "count {}.",
                         field, frame_field_count);
        }
    }
    for (auto &&edge : graph.edges()) {
        LUISA_ASSERT(edge.from_index < node_count &&
                         edge.to_index < node_count,
                     "Coroutine edge {} -> {} is outside node count {}.",
                     edge.from_index, edge.to_index, node_count);
        if (graph.node(edge.from_index).domain_id != domain_id ||
            graph.node(edge.to_index).domain_id != domain_id) {
            continue;
        }
        auto &fields =
            plan.transition_output_fields[edge.from_index][edge.to_index];
        fields = edge.store_fields;
        for (auto field : fields) {
            LUISA_ASSERT(field < frame_field_count,
                         "Coroutine transition field {} is outside frame "
                         "field count {}.",
                         field, frame_field_count);
        }
        if (config.externalize_target_token) {
            coro_frame_append_unique(fields, 6u);
        }
        luisa::sort(fields.begin(), fields.end());
        fields.erase(std::unique(fields.begin(), fields.end()), fields.end());
    }
    if (config.externalize_target_token) {
        const size_t domain_entry =
            domain_id < graph.frame_domain_count() ?
                graph.frame_domain(domain_id).entry_node_index :
                graph.entry_index();
        for (auto &&node : graph.nodes()) {
            if (node.domain_id != domain_id) { continue; }
            // Graph edges model suspend-to-resume transitions. Normal return
            // is the scheduler's implicit outcome zero and is therefore not a
            // CoroGraph edge (nor equivalent to Scope::is_terminal, which
            // records an explicit CoroTerminate path). Every materialized
            // callable has this ABI outcome; the dynamic `next == 0` guard
            // ensures the token write executes only on that outcome.
            coro_frame_append_unique(
                plan.transition_output_fields[node.index][0u], 6u);
            if (node.index != domain_entry) {
                coro_frame_append_unique(
                    plan.relocation_fields[node.index], 6u);
                luisa::sort(
                    plan.relocation_fields[node.index].begin(),
                    plan.relocation_fields[node.index].end());
            }
        }
    }
    return plan;
}

/// Factor token-indexed relocation payloads R[t] into
///
///   C = intersection(t != 0) R[t]
///   D[t] = R[t] - C.
///
/// A queued coroutine frame is a tagged union: for target token t, only R[t]
/// is defined. Schedulers may copy C unconditionally and dispatch only D[t]
/// on the token, which is exactly R[t] without reading inactive physical
/// slots. The factorization is a code-size optimization, not a liveness
/// approximation; CoroGraph remains the sole source of the relocation proof.
struct CoroFrameRelocationFieldPartition {
    luisa::vector<size_t> common_fields;
    luisa::vector<luisa::vector<size_t>> residual_fields;
};

[[nodiscard]] inline auto coro_frame_partition_relocation_fields(
    luisa::vector<luisa::vector<size_t>> exact_fields,
    const CoroFrameStorageLayout *layout = nullptr,
    const CoroGraph *graph = nullptr,
    size_t domain_id = 0u) noexcept {
    CoroFrameRelocationFieldPartition partition;
    partition.residual_fields = exact_fields;
    auto is_domain_reloc_node = [&](size_t idx) noexcept {
        if (graph == nullptr || idx >= graph->node_count()) {
            return idx > 0u;
        }
        const auto &node = graph->node(idx);
        if (node.domain_id != domain_id) { return false; }
        const size_t entry_idx =
            domain_id < graph->frame_domain_count() ?
                graph->frame_domain(domain_id).entry_node_index :
                graph->entry_index();
        return idx != entry_idx &&
               node.role == CoroGraph::Node::Role::continuation;
    };
    size_t first_node = exact_fields.size();
    for (size_t i = 0u; i < exact_fields.size(); ++i) {
        if (is_domain_reloc_node(i)) {
            first_node = i;
            break;
        }
    }
    if (first_node < exact_fields.size()) {
        partition.common_fields = exact_fields[first_node];
        for (size_t token = first_node + 1u; token < exact_fields.size(); ++token) {
            if (!is_domain_reloc_node(token)) { continue; }
            auto &fields = exact_fields[token];
            partition.common_fields.erase(
                std::remove_if(
                    partition.common_fields.begin(),
                    partition.common_fields.end(),
                    [&](auto field) noexcept {
                        return std::find(
                                   fields.begin(), fields.end(), field) ==
                               fields.end();
                    }),
                partition.common_fields.end());
        }
        if (layout != nullptr && !layout->packed_chunks.empty()) {
            auto contains_field = [](const auto &vec, size_t f) noexcept {
                return std::find(vec.begin(), vec.end(), f) != vec.end();
            };
            for (const auto &chunk : layout->packed_chunks) {
                bool all_in_common = true;
                bool any_in_common = false;
                for (uint8_t lane = 0u; lane < chunk.width; ++lane) {
                    const bool in_c =
                        contains_field(partition.common_fields, chunk.fields[lane]);
                    all_in_common = all_in_common && in_c;
                    any_in_common = any_in_common || in_c;
                }
                if (any_in_common && !all_in_common) {
                    bool full_in_some_token = false;
                    for (size_t token = first_node; token < exact_fields.size(); ++token) {
                        if (!is_domain_reloc_node(token)) { continue; }
                        bool full = true;
                        for (uint8_t lane = 0u; lane < chunk.width; ++lane) {
                            if (!contains_field(exact_fields[token],
                                                chunk.fields[lane])) {
                                full = false;
                                break;
                            }
                        }
                        if (full) {
                            full_in_some_token = true;
                            break;
                        }
                    }
                    if (full_in_some_token) {
                        for (uint8_t lane = 0u; lane < chunk.width; ++lane) {
                            partition.common_fields.erase(
                                std::remove(partition.common_fields.begin(),
                                            partition.common_fields.end(),
                                            chunk.fields[lane]),
                                partition.common_fields.end());
                        }
                    }
                }
            }
        }
    }
    for (size_t token = 0u;
         token < partition.residual_fields.size(); ++token) {
        auto &fields = partition.residual_fields[token];
        if (!is_domain_reloc_node(token)) {
            fields.clear();
            continue;
        }
        fields.erase(
            std::remove_if(
                fields.begin(), fields.end(),
                [&](auto field) noexcept {
                    return std::find(
                               partition.common_fields.begin(),
                               partition.common_fields.end(), field) !=
                           partition.common_fields.end();
                }),
            fields.end());
    }
    return partition;
}

[[nodiscard]] inline auto coro_frame_partition_relocation_fields(
    const CoroGraph &graph, size_t frame_field_count,
    size_t domain_id = 0u) noexcept {
    return coro_frame_partition_relocation_fields(
        coro_frame_collect_relocation_fields(graph, frame_field_count, domain_id),
        nullptr, &graph, domain_id);
}

[[nodiscard]] inline auto coro_frame_partition_relocation_fields(
    const CoroFrameIOPlan &plan,
    const CoroFrameStorageLayout *layout = nullptr,
    const CoroGraph *graph = nullptr,
    size_t domain_id = 0u) noexcept {
    return coro_frame_partition_relocation_fields(
        plan.relocation_fields, layout, graph, domain_id);
}

struct CoroFrameRelocationTablePlan {
    // [0 .. token_count - 1]: uint4(op_begin, op_count, 0u, 0u)
    // [token_count .. ]:      uint4(cap_stride >> shift, elem_stride >> shift, byte_offset >> shift, width_code)
    // width_code: 0=1B(ubyte), 1=2B(ushort), 2=4B(uint), 3=8B(uint2), 4=16B(uint4)
    luisa::vector<uint4> table;
    uint32_t token_count{0u};
    uint8_t width_mask{0u};
    [[nodiscard]] bool has_ops() const noexcept { return width_mask != 0u; }
};

namespace detail {

struct CoroFrameRelocByteRange {
    size_t cap_stride{0u};
    size_t elem_stride{0u};
    size_t begin{0u};
    size_t end{0u};
};

inline void coro_frame_append_type_reloc_ranges(
    const Type *type, size_t offset, size_t cap_stride, size_t elem_stride,
    luisa::vector<CoroFrameRelocByteRange> &ranges) noexcept {
    LUISA_ASSERT(type != nullptr && !type->is_resource() && !type->is_custom(),
                 "Unsupported coroutine frame field type '{}' in relocation plan.",
                 type == nullptr ? luisa::string_view{"null"} : type->description());
    switch (type->tag()) {
        case Type::Tag::VECTOR: {
            auto *elem = type->element();
            auto active_bytes = elem->size() * static_cast<size_t>(type->dimension());
            if (active_bytes != 0u) {
                ranges.emplace_back(CoroFrameRelocByteRange{
                    cap_stride, elem_stride, offset, offset + active_bytes});
            }
            break;
        }
        case Type::Tag::COOPERATIVE_VECTOR: {
            auto *elem = type->element();
            auto active_bytes = elem->size() * static_cast<size_t>(type->dimension());
            if (active_bytes != 0u) {
                ranges.emplace_back(CoroFrameRelocByteRange{
                    cap_stride, elem_stride, offset, offset + active_bytes});
            }
            break;
        }
        case Type::Tag::MATRIX: {
            auto dim = static_cast<size_t>(type->dimension());
            auto *col_type = Type::vector(type->element(), dim);
            auto col_stride = col_type->size();
            for (size_t col = 0u; col < dim; ++col) {
                coro_frame_append_type_reloc_ranges(
                    col_type, offset + col * col_stride, cap_stride, elem_stride, ranges);
            }
            break;
        }
        case Type::Tag::ARRAY: {
            auto *elem = type->element();
            auto dim = static_cast<size_t>(type->dimension());
            auto elem_size = elem->size();
            for (size_t i = 0u; i < dim; ++i) {
                coro_frame_append_type_reloc_ranges(
                    elem, offset + i * elem_size, cap_stride, elem_stride, ranges);
            }
            break;
        }
        case Type::Tag::STRUCTURE: {
            size_t member_offset = 0u;
            for (auto *member : type->members()) {
                auto align = member->alignment();
                member_offset = (member_offset + align - 1u) / align * align;
                coro_frame_append_type_reloc_ranges(
                    member, offset + member_offset, cap_stride, elem_stride, ranges);
                member_offset += member->size();
            }
            break;
        }
        default: {
            auto sz = type->size();
            if (sz != 0u) {
                ranges.emplace_back(CoroFrameRelocByteRange{
                    cap_stride, elem_stride, offset, offset + sz});
            }
            break;
        }
    }
}

}// namespace detail

[[nodiscard]] inline CoroFrameRelocationTablePlan coro_frame_make_relocation_table_plan(
    const CoroFrameDesc *desc,
    const CoroFrameStorageLayout &layout,
    bool soa,
    luisa::span<const luisa::vector<size_t>> residual_fields) noexcept {
    LUISA_ASSERT(desc != nullptr, "Coroutine frame descriptor is null.");
    CoroFrameRelocationTablePlan plan;
    plan.token_count = static_cast<uint32_t>(residual_fields.size());
    plan.table.assign(residual_fields.size(), make_uint4(0u));
    if (residual_fields.size() <= 1u) { return plan; }

    static constexpr std::array<std::pair<size_t, uint32_t>, 5u> kChunkWidths{
        std::pair{size_t{16u}, uint32_t{4u}},
        std::pair{size_t{8u}, uint32_t{3u}},
        std::pair{size_t{4u}, uint32_t{2u}},
        std::pair{size_t{2u}, uint32_t{1u}},
        std::pair{size_t{1u}, uint32_t{0u}},
    };

    luisa::vector<detail::CoroFrameRelocByteRange> ranges;
    for (size_t token = 1u; token < residual_fields.size(); ++token) {
        ranges.clear();
        for (auto field_index : residual_fields[token]) {
            LUISA_ASSERT(
                field_index < desc->frame_field_count(),
                "Coroutine relocation field {} is outside frame field count {}.",
                field_index, desc->frame_field_count());
            if (soa && layout.field_strides[field_index] == 0u) {
                continue;
            }
            const size_t cap_stride =
                (soa && layout.has_runtime_capacity()) ?
                    layout.field_capacity_strides[field_index] :
                    size_t{0u};
            const size_t elem_stride =
                soa ? layout.field_strides[field_index] : layout.frame_stride;
            const size_t field_off = layout.field_offsets[field_index];
            if (soa && field_index == 6u && layout.has_compact_token_byte()) {
                ranges.emplace_back(detail::CoroFrameRelocByteRange{
                    cap_stride, elem_stride, field_off, field_off + 1u});
            } else {
                detail::coro_frame_append_type_reloc_ranges(
                    desc->frame_field_type(field_index),
                    field_off, cap_stride, elem_stride, ranges);
            }
        }
        if (ranges.empty()) { continue; }
        luisa::sort(ranges.begin(), ranges.end(),
                    [](const auto &lhs, const auto &rhs) noexcept {
                        if (lhs.cap_stride != rhs.cap_stride) {
                            return lhs.cap_stride < rhs.cap_stride;
                        }
                        if (lhs.elem_stride != rhs.elem_stride) {
                            return lhs.elem_stride < rhs.elem_stride;
                        }
                        return lhs.begin < rhs.begin;
                    });
        size_t merged_count = 0u;
        for (size_t i = 0u; i < ranges.size(); ++i) {
            if (merged_count != 0u &&
                ranges[merged_count - 1u].cap_stride == ranges[i].cap_stride &&
                ranges[merged_count - 1u].elem_stride == ranges[i].elem_stride &&
                ranges[merged_count - 1u].end == ranges[i].begin) {
                ranges[merged_count - 1u].end = ranges[i].end;
            } else {
                ranges[merged_count++] = ranges[i];
            }
        }
        ranges.resize(merged_count);

        const auto op_begin = static_cast<uint32_t>(plan.table.size());
        for (const auto &r : ranges) {
            size_t cur = r.begin;
            while (cur < r.end) {
                const size_t rem = r.end - cur;
                size_t chosen_w = 1u;
                uint32_t chosen_shift = 0u;
                for (auto [w, shift] : kChunkWidths) {
                    if (w <= rem &&
                        (r.cap_stride % w) == 0u &&
                        (r.elem_stride % w) == 0u &&
                        (cur % w) == 0u) {
                        chosen_w = w;
                        chosen_shift = shift;
                        break;
                    }
                }
                plan.width_mask |= static_cast<uint8_t>(1u << chosen_shift);
                plan.table.emplace_back(make_uint4(
                    static_cast<uint32_t>(r.cap_stride >> chosen_shift),
                    static_cast<uint32_t>(r.elem_stride >> chosen_shift),
                    static_cast<uint32_t>(cur >> chosen_shift),
                    chosen_shift));
                cur += chosen_w;
            }
        }
        const auto op_count = static_cast<uint32_t>(plan.table.size()) - op_begin;
        plan.table[token] = make_uint4(op_begin, op_count, 0u, 0u);
    }
    return plan;
}

class CoroFrameSharedStorage {

private:
    const CoroFrameDesc *_desc{nullptr};
    luisa::vector<const RefExpr *> _expressions;
    size_t _size{0u};

private:
    [[nodiscard]] auto _is_soa() const noexcept { return _expressions.size() > 1u; }

public:
    CoroFrameSharedStorage(const CoroFrameDesc *desc, size_t size, bool soa) noexcept
        : _desc{desc}, _size{size} {
        auto *fb = luisa::compute::detail::FunctionBuilder::current();
        if (!soa) {
            _expressions.emplace_back(fb->shared(Type::array(_desc->frame_type(), _size)));
        } else {
            _expressions.reserve(_desc->frame_field_count());
            for (auto i = 0u; i < _desc->frame_field_count(); i++) {
                auto *type = _desc->frame_field_type(i);
                _expressions.emplace_back(fb->shared(Type::array(type, _size)));
            }
        }
    }

    CoroFrameSharedStorage(CoroFrameSharedStorage &&) noexcept = default;
    CoroFrameSharedStorage(const CoroFrameSharedStorage &) noexcept = delete;
    CoroFrameSharedStorage &operator=(CoroFrameSharedStorage &&) noexcept = delete;
    CoroFrameSharedStorage &operator=(const CoroFrameSharedStorage &) noexcept = delete;

    [[nodiscard]] auto desc() const noexcept { return _desc; }
    [[nodiscard]] auto size() const noexcept { return _size; }

    template<typename I>
        requires is_integral_expr_v<I>
    void read_into(
        I &&index, const CoroFrame &frame,
        luisa::optional<luisa::span<const size_t>> active_fields = luisa::nullopt,
        bool include_reserved_fields = true) const noexcept {
        auto i = def(std::forward<I>(index));
        auto *fb = luisa::compute::detail::FunctionBuilder::current();
        if (!_is_soa()) {
            auto *src = fb->access(_desc->frame_type(), _expressions.front(), i.expression());
            if (!active_fields) {
                fb->assign(frame.expression(), src);
            } else {
                for (auto field_index = 0u;
                     field_index < _desc->frame_field_count();
                     field_index++) {
                    if (!coro_frame_is_active_field(
                            field_index, active_fields,
                            include_reserved_fields)) { continue; }
                    auto *type = _desc->frame_field_type(field_index);
                    auto *dst = fb->member(
                        type, frame.expression(), field_index);
                    auto *field = fb->member(type, src, field_index);
                    fb->assign(dst, field);
                }
            }
        } else {
            for (auto field_index = 0u; field_index < _desc->frame_field_count(); field_index++) {
                if (!coro_frame_is_active_field(
                        field_index, active_fields,
                        include_reserved_fields)) { continue; }
                auto *type = _desc->frame_field_type(field_index);
                auto *dst = fb->member(
                    type, frame.expression(), field_index);
                auto *src = fb->access(type, _expressions[field_index], i.expression());
                fb->assign(dst, src);
            }
        }
    }

    template<typename I>
        requires is_integral_expr_v<I>
    [[nodiscard]] auto read(
        I &&index,
        luisa::optional<luisa::span<const size_t>> active_fields = luisa::nullopt,
        bool include_reserved_fields = true) const noexcept {
        auto frame = CoroFrame::create(_desc);
        read_into(
            std::forward<I>(index), frame, active_fields,
            include_reserved_fields);
        return frame;
    }

    template<typename I>
        requires is_integral_expr_v<I>
    void write(
        I &&index, const CoroFrame &frame,
        luisa::optional<luisa::span<const size_t>> active_fields = luisa::nullopt,
        bool include_reserved_fields = true) const noexcept {
        auto i = def(std::forward<I>(index));
        auto *fb = luisa::compute::detail::FunctionBuilder::current();
        if (!_is_soa()) {
            auto *dst = fb->access(_desc->frame_type(), _expressions.front(), i.expression());
            if (!active_fields) {
                fb->assign(dst, frame.expression());
            } else {
                for (auto field_index = 0u;
                     field_index < _desc->frame_field_count();
                     field_index++) {
                    if (!coro_frame_is_active_field(
                            field_index, active_fields,
                            include_reserved_fields)) { continue; }
                    auto *type = _desc->frame_field_type(field_index);
                    auto *src = fb->member(type, frame.expression(), field_index);
                    auto *field = fb->member(type, dst, field_index);
                    fb->assign(field, src);
                }
            }
        } else {
            for (auto field_index = 0u; field_index < _desc->frame_field_count(); field_index++) {
                if (!coro_frame_is_active_field(
                        field_index, active_fields,
                        include_reserved_fields)) { continue; }
                auto *type = _desc->frame_field_type(field_index);
                auto *src = fb->member(type, frame.expression(), field_index);
                auto *dst = fb->access(type, _expressions[field_index], i.expression());
                fb->assign(dst, src);
            }
        }
    }
};

inline void coro_frame_store_aos(
    const Expr<ByteBuffer> &buffer, Expr<uint> frame_index, const CoroFrame &frame,
    const CoroFrameStorageLayout &layout,
    luisa::optional<luisa::span<const size_t>> active_fields = luisa::nullopt,
    bool is_volatile = false,
    bool include_reserved_fields = true) noexcept {
    auto base = frame_index * static_cast<uint>(layout.frame_stride);
    auto *fb = luisa::compute::detail::FunctionBuilder::current();
    for (auto field_index = 0u; field_index < frame.desc()->frame_field_count(); field_index++) {
        if (layout.is_field_omitted(field_index) ||
            !coro_frame_is_active_field(
                field_index, active_fields,
                include_reserved_fields)) { continue; }
        auto *type = frame.desc()->frame_field_type(field_index);
        auto *member = fb->member(type, frame.expression(), field_index);
        auto offset = def(base + static_cast<uint>(layout.field_offsets[field_index]));
        coro_frame_mark_raw_access(layout);
        fb->call(is_volatile ? CallOp::BYTE_BUFFER_VOLATILE_WRITE : CallOp::BYTE_BUFFER_WRITE,
                 {buffer.expression(),
                  luisa::compute::detail::extract_expression(offset),
                  member});
    }
}

inline void coro_frame_load_aos_into(
    const CoroFrame &frame, const Expr<ByteBuffer> &buffer, Expr<uint> frame_index,
    const CoroFrameStorageLayout &layout,
    luisa::optional<luisa::span<const size_t>> active_fields = luisa::nullopt,
    bool is_volatile = false,
    bool include_reserved_fields = true) noexcept {
    auto base = frame_index * static_cast<uint>(layout.frame_stride);
    auto *fb = luisa::compute::detail::FunctionBuilder::current();
    for (auto field_index = 0u;
         field_index < frame.desc()->frame_field_count(); field_index++) {
        if (layout.is_field_omitted(field_index) ||
            !coro_frame_is_active_field(
                field_index, active_fields,
                include_reserved_fields)) { continue; }
        auto *type = frame.desc()->frame_field_type(field_index);
        auto offset = def(base + static_cast<uint>(layout.field_offsets[field_index]));
        coro_frame_mark_raw_access(layout);
        auto *value = fb->call(type, is_volatile ? CallOp::BYTE_BUFFER_VOLATILE_READ : CallOp::BYTE_BUFFER_READ,
                               {buffer.expression(),
                                luisa::compute::detail::extract_expression(offset)});
        auto *member = fb->member(type, frame.expression(), field_index);
        fb->assign(member, value);
    }
}

[[nodiscard]] inline auto coro_frame_load_aos(
    const CoroFrameDesc *desc, const Expr<ByteBuffer> &buffer, Expr<uint> frame_index,
    const CoroFrameStorageLayout &layout,
    luisa::optional<luisa::span<const size_t>> active_fields = luisa::nullopt,
    bool is_volatile = false,
    bool include_reserved_fields = true) noexcept {
    auto frame = CoroFrame::create(desc);
    coro_frame_load_aos_into(
        frame, buffer, frame_index, layout, active_fields, is_volatile,
        include_reserved_fields);
    return frame;
}

inline void coro_frame_store_soa(
    const Expr<ByteBuffer> &buffer, Expr<uint> frame_index, const CoroFrame &frame,
    const CoroFrameStorageLayout &layout,
    luisa::optional<luisa::span<const size_t>> active_fields = luisa::nullopt,
    bool is_volatile = false,
    bool include_reserved_fields = true) noexcept {
    auto *fb = luisa::compute::detail::FunctionBuilder::current();
    for (auto field_index = 0u; field_index < frame.desc()->frame_field_count(); field_index++) {
        if (layout.is_field_omitted(field_index) ||
            !coro_frame_is_active_field(
                field_index, active_fields,
                include_reserved_fields)) { continue; }
        auto offset = def(static_cast<uint>(layout.field_offsets[field_index]) +
                          frame_index * static_cast<uint>(layout.field_strides[field_index]));
        auto *type = frame.desc()->frame_field_type(field_index);
        auto *member = fb->member(type, frame.expression(), field_index);
        coro_frame_mark_raw_access(layout);
        fb->call(is_volatile ? CallOp::BYTE_BUFFER_VOLATILE_WRITE : CallOp::BYTE_BUFFER_WRITE,
                 {buffer.expression(), luisa::compute::detail::extract_expression(offset), member});
    }
}

inline void coro_frame_load_soa_into(
    const CoroFrame &frame, const Expr<ByteBuffer> &buffer, Expr<uint> frame_index,
    const CoroFrameStorageLayout &layout,
    luisa::optional<luisa::span<const size_t>> active_fields = luisa::nullopt,
    bool is_volatile = false,
    bool include_reserved_fields = true) noexcept {
    auto *fb = luisa::compute::detail::FunctionBuilder::current();
    for (auto field_index = 0u;
         field_index < frame.desc()->frame_field_count(); field_index++) {
        if (layout.is_field_omitted(field_index) ||
            !coro_frame_is_active_field(
                field_index, active_fields,
                include_reserved_fields)) { continue; }
        auto offset = def(static_cast<uint>(layout.field_offsets[field_index]) +
                          frame_index * static_cast<uint>(layout.field_strides[field_index]));
        auto *type = frame.desc()->frame_field_type(field_index);
        coro_frame_mark_raw_access(layout);
        auto *value = fb->call(type, is_volatile ? CallOp::BYTE_BUFFER_VOLATILE_READ : CallOp::BYTE_BUFFER_READ,
                               {buffer.expression(), luisa::compute::detail::extract_expression(offset)});
        auto *member = fb->member(type, frame.expression(), field_index);
        fb->assign(member, value);
    }
}

[[nodiscard]] inline auto coro_frame_load_soa(
    const CoroFrameDesc *desc, const Expr<ByteBuffer> &buffer, Expr<uint> frame_index,
    const CoroFrameStorageLayout &layout,
    luisa::optional<luisa::span<const size_t>> active_fields = luisa::nullopt,
    bool is_volatile = false,
    bool include_reserved_fields = true) noexcept {
    auto frame = CoroFrame::create(desc);
    coro_frame_load_soa_into(
        frame, buffer, frame_index, layout, active_fields, is_volatile,
        include_reserved_fields);
    return frame;
}

[[nodiscard]] inline auto coro_frame_runtime_soa_offset(
    Expr<uint> frame_index, Expr<uint> capacity,
    const CoroFrameStorageLayout &layout, size_t field_index) noexcept {
    LUISA_ASSERT(layout.has_runtime_capacity(),
                 "A runtime SoA address requires a capacity-parameterized layout.");
    LUISA_ASSERT(field_index < layout.field_offsets.size(),
                 "Coroutine frame field index {} is out of range {}.",
                 field_index, layout.field_offsets.size());
    return capacity * static_cast<uint>(layout.field_capacity_strides[field_index]) +
           frame_index * static_cast<uint>(layout.field_strides[field_index]) +
           static_cast<uint>(layout.field_offsets[field_index]);
}

/// Copy exactly the fields proved live for one tagged coroutine state.
/// Source and destination frame indices must be distinct, and concurrent
/// invocations must own disjoint destinations. Copying through a complete
/// CoroFrame aggregate is intentionally avoided: fields outside the token's
/// relocation set are undefined and therefore may not be loaded merely to
/// simplify storage movement.
inline void coro_frame_copy_fields(
    const Expr<ByteBuffer> &buffer, Expr<uint> source_index,
    Expr<uint> destination_index, Expr<uint> soa_capacity,
    const CoroFrameDesc *desc, const CoroFrameStorageLayout &layout,
    bool soa, luisa::span<const size_t> fields,
    bool is_volatile = false) noexcept {
    LUISA_ASSERT(desc != nullptr, "Coroutine frame descriptor is null.");
    auto *fb = luisa::compute::detail::FunctionBuilder::current();
    struct PendingCopyOp {
        const Type *type{nullptr};
        const Expression *source_offset{nullptr};
        const Expression *destination_offset{nullptr};
        size_t words{0u};
    };
    constexpr size_t max_batch_ops = 8u;
    constexpr size_t max_batch_words = 16u;
    std::array<PendingCopyOp, max_batch_ops> pending_ops{};
    std::array<const Expression *, max_batch_ops> loaded_values{};
    size_t pending_count = 0u;
    size_t pending_words = 0u;
    auto flush_pending = [&]() noexcept {
        if (pending_count == 0u) { return; }
        for (size_t i = 0u; i < pending_count; ++i) {
            coro_frame_mark_raw_access(layout);
            auto *read_expr = fb->call(
                pending_ops[i].type,
                is_volatile ? CallOp::BYTE_BUFFER_VOLATILE_READ :
                              CallOp::BYTE_BUFFER_READ,
                {buffer.expression(), pending_ops[i].source_offset});
            if (pending_count > 1u) {
                auto *tmp = fb->local(pending_ops[i].type);
                fb->assign(tmp, read_expr);
                loaded_values[i] = tmp;
            } else {
                loaded_values[i] = read_expr;
            }
        }
        for (size_t i = 0u; i < pending_count; ++i) {
            coro_frame_mark_raw_access(layout);
            fb->call(
                is_volatile ? CallOp::BYTE_BUFFER_VOLATILE_WRITE :
                              CallOp::BYTE_BUFFER_WRITE,
                {buffer.expression(),
                 pending_ops[i].destination_offset,
                 loaded_values[i]});
        }
        pending_count = 0u;
        pending_words = 0u;
    };
    auto enqueue_copy = [&](const Type *type,
                            const Expression *src_offset,
                            const Expression *dst_offset) noexcept {
        const size_t op_words = std::max<size_t>(1u, (type->size() + 3u) / 4u);
        if (!is_volatile && pending_count > 0u &&
            (pending_count >= max_batch_ops ||
             pending_words + op_words > max_batch_words)) {
            flush_pending();
        }
        pending_ops[pending_count++] =
            PendingCopyOp{type, src_offset, dst_offset, op_words};
        pending_words += op_words;
        if (is_volatile || pending_count >= max_batch_ops ||
            pending_words >= max_batch_words) {
            flush_pending();
        }
    };
    luisa::vector<uint8_t> field_remaining;
    if (soa && layout.has_runtime_capacity() && !layout.packed_chunks.empty()) {
        field_remaining.assign(desc->frame_field_count(), 0u);
        for (auto field_index : fields) {
            LUISA_ASSERT(
                field_index < desc->frame_field_count(),
                "Coroutine relocation field {} is outside frame field count {}.",
                field_index, desc->frame_field_count());
            field_remaining[field_index] = 1u;
        }
        for (const auto &chunk : layout.packed_chunks) {
            auto all_active = true;
            for (uint8_t lane = 0u; lane < chunk.width; ++lane) {
                if (field_remaining[chunk.fields[lane]] == 0u) {
                    all_active = false;
                    break;
                }
            }
            if (all_active) {
                auto *vec_type = chunk.width == 4u ? Type::of<uint4>() : Type::of<uint2>();
                auto chunk_stride = static_cast<uint>(chunk.width) * 4u;
                auto base_offset = soa_capacity * static_cast<uint>(chunk.capacity_stride);
                auto source_byte_offset = def(base_offset + source_index * chunk_stride);
                auto destination_byte_offset = def(base_offset + destination_index * chunk_stride);
                enqueue_copy(
                    vec_type,
                    luisa::compute::detail::extract_expression(source_byte_offset),
                    luisa::compute::detail::extract_expression(destination_byte_offset));
                for (uint8_t lane = 0u; lane < chunk.width; ++lane) {
                    field_remaining[chunk.fields[lane]] = 0u;
                }
            } else if (chunk.width == 4u) {
                auto base_offset = soa_capacity * static_cast<uint>(chunk.capacity_stride);
                if (field_remaining[chunk.fields[0]] != 0u &&
                    field_remaining[chunk.fields[1]] != 0u) {
                    auto src_off = def(base_offset + source_index * 16u);
                    auto dst_off = def(base_offset + destination_index * 16u);
                    enqueue_copy(
                        Type::of<uint2>(),
                        luisa::compute::detail::extract_expression(src_off),
                        luisa::compute::detail::extract_expression(dst_off));
                    field_remaining[chunk.fields[0]] = 0u;
                    field_remaining[chunk.fields[1]] = 0u;
                }
                if (field_remaining[chunk.fields[2]] != 0u &&
                    field_remaining[chunk.fields[3]] != 0u) {
                    auto src_off = def(base_offset + source_index * 16u + 8u);
                    auto dst_off = def(base_offset + destination_index * 16u + 8u);
                    enqueue_copy(
                        Type::of<uint2>(),
                        luisa::compute::detail::extract_expression(src_off),
                        luisa::compute::detail::extract_expression(dst_off));
                    field_remaining[chunk.fields[2]] = 0u;
                    field_remaining[chunk.fields[3]] = 0u;
                }
            }
        }
    }
    for (auto field_index : fields) {
        LUISA_ASSERT(
            field_index < desc->frame_field_count(),
            "Coroutine relocation field {} is outside frame field count {}.",
            field_index, desc->frame_field_count());
        if (layout.is_field_omitted(field_index) ||
            (soa && layout.field_strides[field_index] == 0u)) {
            continue;
        }
        if (!field_remaining.empty() && field_remaining[field_index] == 0u) {
            continue;
        }
        auto *type = (soa && field_index == 6u && layout.has_compact_token_byte()) ?
                         Type::of<ubyte>() :
                         desc->frame_field_type(field_index);
        auto copy_at_offsets = [&](auto source_offset,
                                   auto destination_offset) noexcept {
            auto source_byte_offset = def(source_offset);
            auto destination_byte_offset = def(destination_offset);
            enqueue_copy(
                type,
                luisa::compute::detail::extract_expression(source_byte_offset),
                luisa::compute::detail::extract_expression(
                    destination_byte_offset));
        };
        if (soa) {
            auto source_offset = coro_frame_runtime_soa_offset(
                source_index, soa_capacity, layout, field_index);
            auto destination_offset = coro_frame_runtime_soa_offset(
                destination_index, soa_capacity, layout, field_index);
            copy_at_offsets(source_offset, destination_offset);
        } else {
            auto stride = static_cast<uint>(layout.frame_stride);
            auto field_offset =
                static_cast<uint>(layout.field_offsets[field_index]);
            auto source_offset = source_index * stride + field_offset;
            auto destination_offset =
                destination_index * stride + field_offset;
            copy_at_offsets(source_offset, destination_offset);
        }
    }
    flush_pending();
}

inline void coro_frame_store_runtime_soa(
    const Expr<ByteBuffer> &buffer, Expr<uint> frame_index,
    Expr<uint> capacity, const CoroFrame &frame,
    const CoroFrameStorageLayout &layout,
    luisa::optional<luisa::span<const size_t>> active_fields = luisa::nullopt,
    bool is_volatile = false,
    bool include_reserved_fields = true) noexcept {
    auto *fb = luisa::compute::detail::FunctionBuilder::current();
    auto field_count = frame.desc()->frame_field_count();
    luisa::vector<uint8_t> field_active(field_count, 0u);
    for (auto field_index = 0u; field_index < field_count; ++field_index) {
        if (layout.field_strides[field_index] != 0u &&
            coro_frame_is_active_field(
                field_index, active_fields, include_reserved_fields)) {
            field_active[field_index] = 1u;
        }
    }
    if (!layout.packed_chunks.empty()) {
        auto *uint_type = Type::of<uint>();
        auto emit_store_subchunk = [&](const CoroFrameStorageLayout::PackedChunk &chunk,
                                       uint8_t start_lane, uint8_t sub_width) noexcept {
            std::array<const Expression *, 4u> words{};
            for (uint8_t i = 0u; i < sub_width; ++i) {
                auto field_index = chunk.fields[start_lane + i];
                auto *type = frame.desc()->frame_field_type(field_index);
                const Expression *member =
                    fb->member(type, frame.expression(), field_index);
                words[i] =
                    type == uint_type ?
                        member :
                        static_cast<const Expression *>(
                            fb->cast(uint_type, CastOp::BITWISE, member));
                field_active[field_index] = 0u;
            }
            auto *vec_type = sub_width == 4u ? Type::of<uint4>() : Type::of<uint2>();
            auto *vec = fb->call(
                vec_type,
                sub_width == 4u ? CallOp::MAKE_UINT4 : CallOp::MAKE_UINT2,
                luisa::span<const Expression *const>{words.data(), sub_width});
            auto offset = def(capacity * static_cast<uint>(chunk.capacity_stride) +
                              frame_index * (static_cast<uint>(chunk.width) * 4u) +
                              static_cast<uint>(start_lane) * 4u);
            coro_frame_mark_raw_access(layout);
            fb->call(is_volatile ? CallOp::BYTE_BUFFER_VOLATILE_WRITE :
                                   CallOp::BYTE_BUFFER_WRITE,
                     {buffer.expression(),
                      luisa::compute::detail::extract_expression(offset), vec});
        };
        for (const auto &chunk : layout.packed_chunks) {
            auto all_active = true;
            for (uint8_t lane = 0u; lane < chunk.width; ++lane) {
                if (field_active[chunk.fields[lane]] == 0u) {
                    all_active = false;
                    break;
                }
            }
            if (all_active) {
                emit_store_subchunk(chunk, 0u, chunk.width);
            } else if (chunk.width == 4u) {
                if (field_active[chunk.fields[0]] != 0u &&
                    field_active[chunk.fields[1]] != 0u) {
                    emit_store_subchunk(chunk, 0u, 2u);
                }
                if (field_active[chunk.fields[2]] != 0u &&
                    field_active[chunk.fields[3]] != 0u) {
                    emit_store_subchunk(chunk, 2u, 2u);
                }
            }
        }
    }
    for (auto field_index = 0u; field_index < field_count; field_index++) {
        if (field_active[field_index] == 0u) { continue; }
        auto offset = def(coro_frame_runtime_soa_offset(
            frame_index, capacity, layout, field_index));
        auto *type = frame.desc()->frame_field_type(field_index);
        const Expression *member = fb->member(type, frame.expression(), field_index);
        if (field_index == 6u && layout.has_compact_token_byte()) {
            member = fb->cast(Type::of<ubyte>(), CastOp::STATIC, member);
        }
        coro_frame_mark_raw_access(layout);
        fb->call(is_volatile ? CallOp::BYTE_BUFFER_VOLATILE_WRITE :
                               CallOp::BYTE_BUFFER_WRITE,
                 {buffer.expression(),
                  luisa::compute::detail::extract_expression(offset), member});
    }
}

inline void coro_frame_load_runtime_soa_into(
    const CoroFrame &frame, const Expr<ByteBuffer> &buffer,
    Expr<uint> frame_index, Expr<uint> capacity,
    const CoroFrameStorageLayout &layout,
    luisa::optional<luisa::span<const size_t>> active_fields = luisa::nullopt,
    bool is_volatile = false,
    bool include_reserved_fields = true) noexcept {
    auto *fb = luisa::compute::detail::FunctionBuilder::current();
    auto field_count = frame.desc()->frame_field_count();
    luisa::vector<uint8_t> field_active(field_count, 0u);
    for (auto field_index = 0u; field_index < field_count; ++field_index) {
        if (layout.field_strides[field_index] != 0u &&
            coro_frame_is_active_field(
                field_index, active_fields, include_reserved_fields)) {
            field_active[field_index] = 1u;
        }
    }
    if (!layout.packed_chunks.empty()) {
        auto *uint_type = Type::of<uint>();
        auto emit_load_subchunk = [&](const CoroFrameStorageLayout::PackedChunk &chunk,
                                      uint8_t start_lane, uint8_t sub_width) noexcept {
            auto *vec_type = sub_width == 4u ? Type::of<uint4>() : Type::of<uint2>();
            auto offset = def(capacity * static_cast<uint>(chunk.capacity_stride) +
                              frame_index * (static_cast<uint>(chunk.width) * 4u) +
                              static_cast<uint>(start_lane) * 4u);
            coro_frame_mark_raw_access(layout);
            auto *vec_call = fb->call(
                vec_type,
                is_volatile ? CallOp::BYTE_BUFFER_VOLATILE_READ :
                              CallOp::BYTE_BUFFER_READ,
                {buffer.expression(),
                 luisa::compute::detail::extract_expression(offset)});
            auto *vec_local = fb->local(vec_type);
            fb->assign(vec_local, vec_call);
            for (uint8_t i = 0u; i < sub_width; ++i) {
                auto field_index = chunk.fields[start_lane + i];
                if (field_active[field_index] == 0u) { continue; }
                auto *type = frame.desc()->frame_field_type(field_index);
                const Expression *lane_expr =
                    fb->swizzle(uint_type, vec_local, 1u, i);
                const Expression *value =
                    type == uint_type ?
                        lane_expr :
                        static_cast<const Expression *>(
                            fb->cast(type, CastOp::BITWISE, lane_expr));
                auto *member = fb->member(type, frame.expression(), field_index);
                fb->assign(member, value);
                field_active[field_index] = 0u;
            }
        };
        for (const auto &chunk : layout.packed_chunks) {
            uint8_t active_cnt = 0u;
            for (uint8_t lane = 0u; lane < chunk.width; ++lane) {
                if (field_active[chunk.fields[lane]] != 0u) { ++active_cnt; }
            }
            if (active_cnt < 2u) { continue; }
            if (chunk.width == 4u) {
                const bool lo = field_active[chunk.fields[0]] != 0u &&
                                field_active[chunk.fields[1]] != 0u;
                const bool hi = field_active[chunk.fields[2]] != 0u &&
                                field_active[chunk.fields[3]] != 0u;
                if (active_cnt >= 3u) {
                    emit_load_subchunk(chunk, 0u, 4u);
                } else if (lo) {
                    emit_load_subchunk(chunk, 0u, 2u);
                } else if (hi) {
                    emit_load_subchunk(chunk, 2u, 2u);
                }
            } else {
                emit_load_subchunk(chunk, 0u, 2u);
            }
        }
    }
    for (auto field_index = 0u; field_index < field_count; field_index++) {
        if (field_active[field_index] == 0u) { continue; }
        auto offset = def(coro_frame_runtime_soa_offset(
            frame_index, capacity, layout, field_index));
        auto *type = frame.desc()->frame_field_type(field_index);
        coro_frame_mark_raw_access(layout);
        const Expression *value = nullptr;
        if (field_index == 6u && layout.has_compact_token_byte()) {
            auto *raw_byte = fb->call(
                Type::of<ubyte>(),
                is_volatile ? CallOp::BYTE_BUFFER_VOLATILE_READ :
                              CallOp::BYTE_BUFFER_READ,
                {buffer.expression(),
                 luisa::compute::detail::extract_expression(offset)});
            value = fb->cast(type, CastOp::STATIC, raw_byte);
        } else {
            value = fb->call(
                type,
                is_volatile ? CallOp::BYTE_BUFFER_VOLATILE_READ :
                              CallOp::BYTE_BUFFER_READ,
                {buffer.expression(),
                 luisa::compute::detail::extract_expression(offset)});
        }
        auto *member = fb->member(type, frame.expression(), field_index);
        fb->assign(member, value);
    }
}

[[nodiscard]] inline auto coro_frame_load_runtime_soa(
    const CoroFrameDesc *desc, const Expr<ByteBuffer> &buffer,
    Expr<uint> frame_index, Expr<uint> capacity,
    const CoroFrameStorageLayout &layout,
    luisa::optional<luisa::span<const size_t>> active_fields = luisa::nullopt,
    bool is_volatile = false,
    bool include_reserved_fields = true) noexcept {
    auto frame = CoroFrame::create(desc);
    coro_frame_load_runtime_soa_into(
        frame, buffer, frame_index, capacity,
        layout, active_fields, is_volatile,
        include_reserved_fields);
    return frame;
}

inline void coro_frame_store(
    const Expr<ByteBuffer> &buffer, Expr<uint> frame_index, const CoroFrame &frame,
    const CoroFrameStorageLayout &layout, bool soa,
    luisa::optional<luisa::span<const size_t>> active_fields = luisa::nullopt,
    bool is_volatile = false,
    bool include_reserved_fields = true) noexcept {
    if (soa) {
        coro_frame_store_soa(
            buffer, frame_index, frame, layout, active_fields,
            is_volatile, include_reserved_fields);
    } else {
        coro_frame_store_aos(
            buffer, frame_index, frame, layout, active_fields,
            is_volatile, include_reserved_fields);
    }
}

inline void coro_frame_store(
    const Expr<ByteBuffer> &buffer, Expr<uint> frame_index,
    Expr<uint> soa_capacity, const CoroFrame &frame,
    const CoroFrameStorageLayout &layout, bool soa,
    luisa::optional<luisa::span<const size_t>> active_fields = luisa::nullopt,
    bool is_volatile = false,
    bool include_reserved_fields = true) noexcept {
    if (soa) {
        coro_frame_store_runtime_soa(
            buffer, frame_index, soa_capacity, frame,
            layout, active_fields, is_volatile,
            include_reserved_fields);
    } else {
        coro_frame_store_aos(
            buffer, frame_index, frame,
            layout, active_fields, is_volatile,
            include_reserved_fields);
    }
}

inline void coro_frame_load_into(
    const CoroFrame &frame, const Expr<ByteBuffer> &buffer,
    Expr<uint> frame_index, const CoroFrameStorageLayout &layout, bool soa,
    luisa::optional<luisa::span<const size_t>> active_fields = luisa::nullopt,
    bool is_volatile = false,
    bool include_reserved_fields = true) noexcept {
    if (soa) {
        coro_frame_load_soa_into(
            frame, buffer, frame_index, layout,
            active_fields, is_volatile,
            include_reserved_fields);
    } else {
        coro_frame_load_aos_into(
            frame, buffer, frame_index, layout,
            active_fields, is_volatile,
            include_reserved_fields);
    }
}

inline void coro_frame_load_into(
    const CoroFrame &frame, const Expr<ByteBuffer> &buffer,
    Expr<uint> frame_index, Expr<uint> soa_capacity,
    const CoroFrameStorageLayout &layout, bool soa,
    luisa::optional<luisa::span<const size_t>> active_fields = luisa::nullopt,
    bool is_volatile = false,
    bool include_reserved_fields = true) noexcept {
    if (soa) {
        coro_frame_load_runtime_soa_into(
            frame, buffer, frame_index, soa_capacity,
            layout, active_fields, is_volatile,
            include_reserved_fields);
    } else {
        coro_frame_load_aos_into(
            frame, buffer, frame_index, layout,
            active_fields, is_volatile,
            include_reserved_fields);
    }
}

[[nodiscard]] inline auto coro_frame_load(
    const CoroFrameDesc *desc, const Expr<ByteBuffer> &buffer, Expr<uint> frame_index,
    const CoroFrameStorageLayout &layout, bool soa,
    luisa::optional<luisa::span<const size_t>> active_fields = luisa::nullopt,
    bool is_volatile = false,
    bool include_reserved_fields = true) noexcept {
    return soa ?
               coro_frame_load_soa(desc, buffer, frame_index, layout,
                                   active_fields, is_volatile,
                                   include_reserved_fields) :
               coro_frame_load_aos(desc, buffer, frame_index, layout,
                                   active_fields, is_volatile,
                                   include_reserved_fields);
}

[[nodiscard]] inline auto coro_frame_load(
    const CoroFrameDesc *desc, const Expr<ByteBuffer> &buffer,
    Expr<uint> frame_index, Expr<uint> soa_capacity,
    const CoroFrameStorageLayout &layout, bool soa,
    luisa::optional<luisa::span<const size_t>> active_fields = luisa::nullopt,
    bool is_volatile = false,
    bool include_reserved_fields = true) noexcept {
    return soa ?
               coro_frame_load_runtime_soa(
                   desc, buffer, frame_index, soa_capacity,
                   layout, active_fields, is_volatile,
                   include_reserved_fields) :
               coro_frame_load_aos(
                   desc, buffer, frame_index,
                   layout, active_fields, is_volatile,
                   include_reserved_fields);
}

template<typename T>
[[nodiscard]] inline auto coro_frame_read_field(
    const Expr<ByteBuffer> &buffer, Expr<uint> frame_index,
    const CoroFrameStorageLayout &layout, bool soa, size_t field_index) noexcept {
    auto offset = def(static_cast<uint>(layout.field_offsets[field_index]));
    offset += frame_index * static_cast<uint>(soa ? layout.field_strides[field_index] : layout.frame_stride);
    coro_frame_mark_raw_access(layout);
    return buffer.template read<T>(offset);
}

template<typename V>
inline void coro_frame_write_field(
    const Expr<ByteBuffer> &buffer, Expr<uint> frame_index,
    const CoroFrameStorageLayout &layout, bool soa, size_t field_index, V &&value) noexcept {
    auto offset = def(static_cast<uint>(layout.field_offsets[field_index]));
    offset += frame_index * static_cast<uint>(soa ? layout.field_strides[field_index] : layout.frame_stride);
    coro_frame_mark_raw_access(layout);
    buffer.write(offset, std::forward<V>(value));
}

template<typename T>
[[nodiscard]] inline auto coro_frame_read_field(
    const Expr<ByteBuffer> &buffer, Expr<uint> frame_index,
    Expr<uint> soa_capacity, const CoroFrameStorageLayout &layout,
    bool soa, size_t field_index) noexcept {
    if (soa) {
        LUISA_ASSERT(layout.field_strides[field_index] != 0u,
                     "Reading unallocated coroutine frame field {}.", field_index);
        auto offset = def(coro_frame_runtime_soa_offset(
            frame_index, soa_capacity, layout, field_index));
        coro_frame_mark_raw_access(layout);
        if constexpr (std::is_same_v<T, uint>) {
            if (field_index == 6u && layout.has_compact_token_byte()) {
                return cast<uint>(buffer.template read<ubyte>(offset));
            }
        }
        return buffer.template read<T>(offset);
    }
    return coro_frame_read_field<T>(
        buffer, frame_index, layout, false, field_index);
}

template<typename V>
inline void coro_frame_write_field(
    const Expr<ByteBuffer> &buffer, Expr<uint> frame_index,
    Expr<uint> soa_capacity, const CoroFrameStorageLayout &layout,
    bool soa, size_t field_index, V &&value) noexcept {
    if (soa) {
        LUISA_ASSERT(layout.field_strides[field_index] != 0u,
                     "Writing unallocated coroutine frame field {}.", field_index);
        auto offset = def(coro_frame_runtime_soa_offset(
            frame_index, soa_capacity, layout, field_index));
        coro_frame_mark_raw_access(layout);
        if (field_index == 6u && layout.has_compact_token_byte()) {
            if constexpr (is_same_expr_v<V, uint>) {
                buffer.write(offset, cast<ubyte>(std::forward<V>(value)));
            } else {
                LUISA_ERROR_WITH_LOCATION(
                    "Compact coroutine frame tokens must be written as uint.");
            }
        } else {
            buffer.write(offset, std::forward<V>(value));
        }
    } else {
        coro_frame_write_field(
            buffer, frame_index, layout, false,
            field_index, std::forward<V>(value));
    }
}

/// Copy a single physical frame field from `src` to `dst` in registers (any identical type).
inline void coro_frame_copy_member(
    CoroFrame &dst, size_t dst_physical_field,
    const CoroFrame &src, size_t src_physical_field) noexcept {
    auto *fb = luisa::compute::detail::FunctionBuilder::current();
    auto *dst_type = dst.desc()->frame_field_type(dst_physical_field);
    auto *src_type = src.desc()->frame_field_type(src_physical_field);
    LUISA_ASSERT(dst_type == src_type,
                 "CoroFrame copy field type mismatch: '{}' vs '{}'.",
                 dst_type->description(), src_type->description());
    auto *lhs = fb->member(dst_type, dst.expression(), dst_physical_field);
    auto *rhs = fb->member(src_type, src.expression(), src_physical_field);
    fb->assign(lhs, rhs);
}

/// Execute all child domains of one SpawnEdge synchronously in registers for
/// StateMachineCoroScheduler and PersistentThreadsCoroScheduler, supporting
/// nested $spawn inside child jobs and writing disjoint JoinEdge writebacks
/// directly back into `parent_frame`.
template<typename CoroT, typename... Args>
inline void coro_frame_run_register_spawn_jobs(
    const CoroT &coro,
    size_t spawn_edge_index,
    CoroFrame &parent_frame,
    const Var<std::remove_cvref_t<Args>> &...args) noexcept {
    const auto &graph = coro.graph();
    auto run_domain = [&](auto &self, size_t dom_id, CoroFrame &frame,
                          uint32_t stop_token) noexcept -> void {
        loop([&] {
            auto has_active_token =
                stop_token == 0u ?
                    !frame.is_terminated() :
                    (!frame.is_terminated() & (frame.target_token != stop_token));
            if_(!has_active_token, [&] { break_(); });
            auto dispatch = switch_(frame.target_token);
            const size_t entry_idx = graph.frame_domain(dom_id).entry_node_index;
            for (size_t ni = 0u; ni < graph.node_count(); ++ni) {
                const auto &n = graph.node(ni);
                if (n.domain_id != dom_id ||
                    n.role != CoroGraph::Node::Role::continuation ||
                    n.index == entry_idx) {
                    continue;
                }
                const CoroGraph::SpawnEdge *matched_se = nullptr;
                for (size_t se_i = 0u; se_i < graph.spawn_edge_count(); ++se_i) {
                    const auto &se = graph.spawn_edge(se_i);
                    if (se.parent_domain_id == dom_id &&
                        se.after_spawn_node_index == n.index) {
                        matched_se = &se;
                        break;
                    }
                }
                dispatch = std::move(dispatch).case_(
                    static_cast<uint>(n.token), [&, ni, matched_se] {
                        if (matched_se != nullptr) {
                            coro_frame_run_register_spawn_jobs<CoroT, Args...>(
                                coro,
                                static_cast<size_t>(matched_se - graph.spawn_edges().data()),
                                frame, args...);
                        }
                        coro[ni](frame, args...);
                    });
            }
            std::move(dispatch).default_([] {});
        });
    };

    const auto &se = graph.spawn_edge(spawn_edge_index);
    const auto &parent_dom = graph.frame_domain(se.parent_domain_id);
    static_cast<void>(parent_dom);

    for (size_t ji = 0u; ji < se.jobs.size(); ++ji) {
        const auto &jg = se.jobs[ji];
        const auto &cdom = graph.frame_domain(jg.child_domain_id);

        // Locate JoinEdge for this child job if joined.
        const CoroGraph::JoinEdge *matched_je = nullptr;
        if (jg.is_joined) {
            for (const auto &je : graph.join_edges()) {
                if (je.child_domain_id == jg.child_domain_id) {
                    matched_je = &je;
                    break;
                }
            }
            LUISA_ASSERT(matched_je != nullptr,
                         "Joined SpawnJobGroup is missing its JoinEdge (domain {}).",
                         jg.child_domain_id);
        }

        auto c_frame = CoroFrame::create(&cdom.frame_desc);
        c_frame.coro_id = parent_frame.coro_id;
        c_frame.dispatch_size_x = parent_frame.dispatch_size_x;
        c_frame.dispatch_size_y = parent_frame.dispatch_size_y;
        c_frame.dispatch_size_z = parent_frame.dispatch_size_z;
        c_frame.target_token = static_cast<uint>(jg.child_entry_token);

        for (const auto &m : jg.shared_read_mappings) {
            coro_frame_copy_member(c_frame, m.child_field_index,
                                   parent_frame, m.parent_field_index);
        }
        for (const auto &m : jg.seed_mappings) {
            coro_frame_copy_member(c_frame, m.child_field_index,
                                   parent_frame, m.parent_field_index);
        }

        coro[jg.child_entry_node_index](c_frame, args...);
        const uint32_t stop_tok = jg.is_joined ?
                                      static_cast<uint32_t>(matched_je->child_exit_token) :
                                      0u;
        run_domain(run_domain, jg.child_domain_id, c_frame, stop_tok);
        if (jg.is_joined) {
            for (const auto &wb : matched_je->writeback_mappings) {
                coro_frame_copy_member(parent_frame, wb.parent_field_index,
                                       c_frame, wb.child_field_index);
            }
        }
    }
}

}// namespace luisa::compute::coro
