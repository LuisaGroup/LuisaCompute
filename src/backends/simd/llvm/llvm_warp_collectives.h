#pragma once

#include <array>
#include <cstdint>
#include <string>

#include <llvm/IR/IRBuilder.h>

namespace llvm {
class Value;
}// namespace llvm

namespace luisa::compute {
class Type;
}// namespace luisa::compute

namespace luisa::compute::simd {

struct LLVMReadLaneResult {
    ::llvm::Value *values{nullptr};
    ::llvm::Value *invalid_lanes{nullptr};
};

enum struct WarpReductionKind : uint32_t {
    sum,
    product,
    min,
    max,
    bit_and,
    bit_or,
    bit_xor,
};

// Target-independent fixed-vector lowering for the core warp operations. All
// methods preserve physical lane order and take the dynamic participant mask
// explicitly; no operation consults an implicit process-global mask.
class LLVMWarpCollectives {

private:
    uint32_t _width{0u};
    std::string _error;

private:
    [[nodiscard]] bool _validate_vector(
        ::llvm::Value *value, const char *role) noexcept;
    [[nodiscard]] bool _validate_mask(
        ::llvm::Value *value, const char *role) noexcept;
    [[nodiscard]] ::llvm::Value *_active_values(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        ::llvm::Value *participants, bool product) noexcept;
    [[nodiscard]] ::llvm::Value *_prefix(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        ::llvm::Value *participants, bool product) noexcept;
    [[nodiscard]] ::llvm::Value *_prefix_inclusive(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        ::llvm::Value *participants, bool product) noexcept;
    [[nodiscard]] ::llvm::Value *_active_extreme(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        ::llvm::Value *participants, bool maximum,
        bool signed_integer) noexcept;
    [[nodiscard]] ::llvm::Value *_mask_bits(
        ::llvm::IRBuilder<> &builder,
        ::llvm::Value *mask) noexcept;
    [[nodiscard]] ::llvm::Value *_lane_ids(
        ::llvm::IRBuilder<> &builder) noexcept;
    [[nodiscard]] ::llvm::Value *_splat_i32(
        ::llvm::IRBuilder<> &builder, uint32_t value) noexcept;
    [[nodiscard]] ::llvm::Value *_broadcast_lane(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        uint32_t lane) noexcept;
    [[nodiscard]] ::llvm::Value *_count_leading_zeros(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *value) noexcept;
    [[nodiscard]] ::llvm::Value *_identity(
        ::llvm::IRBuilder<> &builder, ::llvm::Type *vector_type,
        WarpReductionKind kind, bool signed_integer) noexcept;
    [[nodiscard]] ::llvm::Value *_combine(
        ::llvm::IRBuilder<> &builder, WarpReductionKind kind,
        bool signed_integer, ::llvm::Value *lhs,
        ::llvm::Value *rhs) noexcept;
    [[nodiscard]] bool _is_bfloat16(const Type *leaf_type) noexcept;
    [[nodiscard]] ::llvm::Value *_widen_bf16_if_needed(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        const Type *leaf_type) noexcept;
    [[nodiscard]] ::llvm::Value *_narrow_bf16_if_needed(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        const Type *leaf_type) noexcept;
    [[nodiscard]] bool _is_float_leaf(
        const Type *leaf_type, ::llvm::Value *values) noexcept;
    [[nodiscard]] bool _is_signed_leaf(
        const Type *leaf_type, ::llvm::Value *values) noexcept;
    void _fail(const char *message) noexcept;

public:
    explicit LLVMWarpCollectives(uint32_t width) noexcept;

    [[nodiscard]] static ::llvm::Value *bf16_to_f32(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *i16_lanes,
        uint32_t width) noexcept;
    [[nodiscard]] static ::llvm::Value *f32_to_bf16(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *f32_lanes,
        uint32_t width) noexcept;
    [[nodiscard]] ::llvm::Value *bf16_to_f32(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *i16_lanes) noexcept;
    [[nodiscard]] ::llvm::Value *f32_to_bf16(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *f32_lanes) noexcept;

    [[nodiscard]] ::llvm::Value *first_active_lane(
        ::llvm::IRBuilder<> &builder,
        ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *last_active_lane(
        ::llvm::IRBuilder<> &builder,
        ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *is_first_active_lane(
        ::llvm::IRBuilder<> &builder,
        ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *active_count_bits(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *predicate,
        ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *active_all(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *predicate,
        ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *active_any(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *predicate,
        ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *active_all_equal(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *active_bit_mask(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *predicate,
        ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *active_sum(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *active_product(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *active_min(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        ::llvm::Value *participants, bool signed_integer) noexcept;
    [[nodiscard]] ::llvm::Value *active_max(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        ::llvm::Value *participants, bool signed_integer) noexcept;
    [[nodiscard]] ::llvm::Value *active_bit_and(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *active_bit_or(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *active_bit_xor(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *prefix_count_bits(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *predicate,
        ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *prefix_count_bits_inclusive(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *predicate,
        ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *prefix_sum(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *prefix_product(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *prefix_sum_inclusive(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        const Type *leaf_type, ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *prefix_product_inclusive(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        const Type *leaf_type, ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *ballot_find_msb(
        ::llvm::IRBuilder<> &builder,
        const std::array<::llvm::Value *, 4u> &words,
        ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *ballot_bit_extract(
        ::llvm::IRBuilder<> &builder,
        const std::array<::llvm::Value *, 4u> &words,
        ::llvm::Value *lanes, ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *inverse_ballot(
        ::llvm::IRBuilder<> &builder,
        const std::array<::llvm::Value *, 4u> &words,
        ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *match_any_word(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        const Type *leaf_type, ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *multi_prefix(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        ::llvm::Value *mask_word0, const Type *leaf_type,
        WarpReductionKind kind, ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *multi_prefix_count_bits(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *predicate,
        ::llvm::Value *mask_word0,
        ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *clustered_reduce(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        const Type *leaf_type, WarpReductionKind kind,
        uint32_t cluster_size, ::llvm::Value *participants) noexcept;
    [[nodiscard]] ::llvm::Value *quad_vote(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *predicate,
        bool all, ::llvm::Value *participants) noexcept;
    [[nodiscard]] LLVMReadLaneResult read_lane(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        ::llvm::Value *source_lanes,
        ::llvm::Value *participants) noexcept;
    [[nodiscard]] LLVMReadLaneResult read_first_active_lane(
        ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
        ::llvm::Value *participants) noexcept;

    [[nodiscard]] uint32_t width() const noexcept { return _width; }
    [[nodiscard]] bool succeeded() const noexcept { return _error.empty(); }
    [[nodiscard]] const std::string &error() const noexcept { return _error; }
};

}// namespace luisa::compute::simd
