#pragma once

#include <cstddef>
#include <cstdint>

#include <luisa/core/dll_export.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/passes/dom_tree.h>

namespace luisa::compute {
class Type;
}// namespace luisa::compute

namespace luisa::compute::xir {

class Value;
class Instruction;
class FunctionDefinition;

/// Returns a conservative power-of-two divisor of every defined value that
/// `value` can produce, capped by `maximum_alignment`. The analysis follows
/// integer arithmetic modulo the result bit width. Unsupported operations,
/// non-integer values, and cyclic dependencies that cannot be established
/// without a fixed point conservatively return one.
///
/// A non-power-of-two cap is rounded down to its greatest power-of-two; zero
/// is treated as one. This makes the result directly usable as a guaranteed
/// byte alignment without turning malformed analysis input into an assertion.
[[nodiscard]] LUISA_XIR_API size_t
integer_value_guaranteed_alignment(
    const Value *value, size_t maximum_alignment) noexcept;

/// Function-scoped alignment analysis. It preserves the stateless contract of
/// `integer_value_guaranteed_alignment` while adding three facts that require
/// whole-function context:
///   - dominating `ASSUME` predicates `(v & mask) == c` and `(v % A) == 0`
///     (including leaves of scalar boolean conjunctions `a & b`);
///   - a greatest-fixed-point recurrence alignment for loop `PHI` nodes (a
///     degenerate cycle without a non-cyclic incoming value stays at one);
///   - a non-wrapping span proof for `base + const_offset` accesses.
///
/// The analysis is only valid until the IR is mutated. On structured control
/// flow, or when no dominator tree is supplied, only same-block assumptions
/// that precede the queried context are applied.
class LUISA_XIR_API AlignmentAnalysis {

public:
    struct AssumeFact {
        const Instruction *assume{nullptr};
        const Value *value{nullptr};
        size_t alignment{1u};
    };

private:
    const FunctionDefinition *_definition{nullptr};
    const DomTree *_dom_tree{nullptr};
    size_t _maximum_alignment{1u};
    bool _analyzed{false};
    DomTree _owned_dom_tree;
    luisa::unordered_map<const Value *, size_t> _base_alignment;
    luisa::unordered_map<const Value *, size_t> _known_bits_alignment;
    luisa::unordered_set<const Value *> _ungrounded_phis;
    luisa::unordered_map<const Instruction *, uint32_t> _instruction_positions;
    luisa::vector<AssumeFact> _assume_facts;

private:
    [[nodiscard]] bool _assume_applies(
        const Instruction *assume, const Instruction *context) const noexcept;
    [[nodiscard]] size_t _base_alignment_of(
        const Value *value, size_t maximum_alignment) const noexcept;
    [[nodiscard]] size_t _known_bits_alignment_of(
        const Value *value, size_t maximum_alignment) const noexcept;
    [[nodiscard]] size_t _guaranteed_alignment_with_facts(
        const Value *value, const Instruction *context,
        size_t maximum_alignment) const noexcept;

public:
    AlignmentAnalysis() noexcept = default;
    ~AlignmentAnalysis() noexcept = default;
    AlignmentAnalysis(const AlignmentAnalysis &) noexcept = delete;
    AlignmentAnalysis &operator=(const AlignmentAnalysis &) noexcept = delete;
    AlignmentAnalysis(AlignmentAnalysis &&) noexcept = default;
    AlignmentAnalysis &operator=(AlignmentAnalysis &&) noexcept = default;

    void analyze(const FunctionDefinition *def,
                 size_t maximum_alignment = 64u) noexcept;
    void analyze(const FunctionDefinition *def,
                 const DomTree *dom_tree,
                 size_t maximum_alignment = 64u) noexcept;

    [[nodiscard]] bool is_analyzed() const noexcept { return _analyzed; }

    [[nodiscard]] size_t guaranteed_alignment(
        const Value *value,
        const Instruction *context = nullptr,
        size_t maximum_alignment = 64u) const noexcept;

    /// Proves that the span `[base + const_offset, base + const_offset +
    /// span_bytes)` is both aligned to `required_align` and contiguous without
    /// modular wraparound. `base == nullptr` denotes an absolute constant
    /// offset. For a dynamic base, the proof requires the first offset
    /// expression to be divisible by `max(required_align, bit_ceil(span_bytes))`
    /// modulo the offset type's bit width; a multiple of a power of two can
    /// never carry across the top of the low `log2(span)` bits, so every lane
    /// `base + const_offset + k` (`0 <= k < span_bytes`) is contiguous.
    [[nodiscard]] bool is_aligned_and_nowrap_span(
        const Value *base, int64_t const_offset,
        size_t span_bytes, size_t required_align,
        const Instruction *context = nullptr) const noexcept;

    /// Type-aware overload that also rejects spans that exceed the offset
    /// type's representable range or whose alignment cannot divide its
    /// modular ring (`log2(required_align) > bit_width`).
    [[nodiscard]] bool is_aligned_and_nowrap_span(
        const Value *base, int64_t const_offset,
        size_t span_bytes, size_t required_align,
        const Type *offset_type,
        const Instruction *context = nullptr) const noexcept;
};

}// namespace luisa::compute::xir
