#pragma once

#include <cstdint>

#include <luisa/core/dll_export.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>

namespace luisa::compute::xir {

class Value;
class Instruction;
class FunctionDefinition;
class Use;

// Forward, bounded-depth known-bits abstraction for scalar and vector integer
// values. Vector types use a conservative lane-intersection abstraction: a bit
// is known only when it has the same known value in every lane. `zero` and
// `one` are always masked to `bit_width` and are disjoint.
struct KnownBits {
    uint64_t zero{0u};
    uint64_t one{0u};
    uint32_t bit_width{0u};

    [[nodiscard]] static constexpr uint64_t mask_for_width(uint32_t width) noexcept {
        if (width == 0u) { return 0u; }
        if (width >= 64u) { return ~uint64_t{0u}; }
        return (uint64_t{1u} << width) - 1u;
    }

    [[nodiscard]] constexpr uint64_t width_mask() const noexcept {
        return mask_for_width(bit_width);
    }

    [[nodiscard]] constexpr bool is_unknown() const noexcept {
        auto mask = width_mask();
        return (zero & mask) == 0u && (one & mask) == 0u;
    }

    [[nodiscard]] constexpr bool has_conflict() const noexcept {
        return (zero & one) != 0u;
    }

    [[nodiscard]] constexpr bool is_conflict() const noexcept {
        return has_conflict();
    }

    [[nodiscard]] constexpr bool is_constant() const noexcept {
        auto mask = width_mask();
        return bit_width != 0u && ((zero | one) & mask) == mask;
    }

    [[nodiscard]] constexpr bool is_zero() const noexcept {
        auto mask = width_mask();
        return bit_width != 0u && (zero & mask) == mask;
    }

    [[nodiscard]] constexpr bool is_all_ones() const noexcept {
        auto mask = width_mask();
        return bit_width != 0u && (one & mask) == mask;
    }

    [[nodiscard]] constexpr bool is_non_negative() const noexcept {
        return bit_width != 0u && bit_width <= 64u &&
               (zero & (uint64_t{1u} << (bit_width - 1u))) != 0u;
    }

    [[nodiscard]] constexpr bool is_negative() const noexcept {
        return bit_width != 0u && bit_width <= 64u &&
               (one & (uint64_t{1u} << (bit_width - 1u))) != 0u;
    }

    [[nodiscard]] constexpr uint64_t known_mask() const noexcept {
        return (zero | one) & width_mask();
    }

    // Minimum number of trailing zero bits guaranteed by the known-zero mask.
    [[nodiscard]] constexpr uint32_t count_min_trailing_zeros() const noexcept {
        auto z = zero & width_mask();
        uint32_t count = 0u;
        while (count < bit_width && (z & 1u) != 0u) {
            z >>= 1u;
            ++count;
        }
        return count;
    }

    // Minimum number of leading zero bits guaranteed by the known-zero mask.
    [[nodiscard]] constexpr uint32_t count_min_leading_zeros() const noexcept {
        auto z = zero & width_mask();
        uint32_t count = 0u;
        while (count < bit_width) {
            auto position = bit_width - 1u - count;
            if (((z >> position) & 1u) == 0u) { break; }
            ++count;
        }
        return count;
    }

    [[nodiscard]] constexpr KnownBits intersect_with(const KnownBits &rhs) const noexcept {
        return KnownBits{zero & rhs.zero, one & rhs.one, bit_width};
    }

    [[nodiscard]] static constexpr KnownBits make_unknown(uint32_t width) noexcept {
        return KnownBits{0u, 0u, width};
    }

    [[nodiscard]] static constexpr KnownBits make_constant(
        uint32_t width, uint64_t value) noexcept {
        auto mask = mask_for_width(width);
        auto v = value & mask;
        return KnownBits{(~v) & mask, v & mask, width};
    }
};

// Memoization cache for bounded-depth known-bits queries. Cached entries carry
// the remaining recursion depth they were computed with; a cached value is
// reused only when its remaining depth is at least the current query budget.
struct KnownBitsCache {
    struct Entry {
        KnownBits bits{};
        uint32_t remaining_depth{0u};
    };
    luisa::unordered_map<const Value *, Entry> entries;

    void clear() noexcept { entries.clear(); }
    void invalidate(const Value *value) noexcept {
        if (value != nullptr) { entries.erase(value); }
    }
};

// Computes conservative known-zero/known-one bits for `value`. Supports scalar
// integer types (bool, i8/u8, i16/u16, i32/u32, i64/u64) and integer vector
// types (lane intersection). Unsupported types and values outside the bounded
// depth return an all-unknown result with `bit_width` set to the scalar lane
// width (or zero for non-integer types).
[[nodiscard]] LUISA_XIR_API KnownBits
compute_known_bits(const Value *value, uint32_t max_depth = 6u) noexcept;
[[nodiscard]] LUISA_XIR_API KnownBits
compute_known_bits(const Value *value, KnownBitsCache *cache,
                   uint32_t max_depth = 6u) noexcept;

// Backward bit-liveness ("demanded bits") analysis over a function definition.
// The worklist propagates the set of output bits each instruction's users
// depend on backwards through operands, converging monotonically in at most
// 64 * N bit updates. Works identically on structured and plain CFG because it
// only relies on instruction operand uses and terminators gathered through
// `traverse_basic_blocks`.
//
// `get_demanded_bits` returns the union of bits of the instruction's result
// demanded by its users (masked to the element bit width). Instructions that
// do not produce an integer/vector-integer result report all bits set.
// `is_use_dead` reports a specific operand use whose demanded-bit mask is zero.
// `is_instruction_dead` reports an instruction that is not always-live and was
// not reached by the analysis at all (for example an unused or unreachable
// value computation).
class LUISA_XIR_API DemandedBitsAnalysis {

private:
    FunctionDefinition *_definition{nullptr};
    bool _analyzed{false};
    luisa::unordered_map<const Instruction *, uint64_t> _alive_bits;
    luisa::unordered_set<const Instruction *> _analyzed_insts;
    luisa::unordered_set<const Instruction *> _visited;
    mutable KnownBitsCache _known_bits_cache;
    luisa::unordered_set<const Use *> _dead_uses;

public:
    DemandedBitsAnalysis() noexcept = default;

    void analyze(FunctionDefinition *def) noexcept;

    [[nodiscard]] bool is_analyzed() const noexcept { return _analyzed; }

    [[nodiscard]] KnownBits get_known_bits(const Value *value) const noexcept;

    [[nodiscard]] uint64_t get_demanded_bits(const Instruction *inst) const noexcept;
    [[nodiscard]] uint64_t get_demanded_bits(const Use *use) const noexcept;

    [[nodiscard]] bool is_instruction_dead(const Instruction *inst) const noexcept;
    [[nodiscard]] bool is_use_dead(const Use *use) const noexcept;

    // Terminators and instructions that cannot be removed when unused (memory
    // writes, volatile operations, synchronization, calls, I/O, ...).
    [[nodiscard]] bool is_always_live(const Instruction *inst) const noexcept;
};

}// namespace luisa::compute::xir
