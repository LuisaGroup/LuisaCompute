#pragma once

#include <cstddef>
#include <cstdint>

#include <luisa/ast/type.h>
#include <luisa/core/stl/vector.h>
#include <luisa/core/stl/unordered_map.h>
#include "../pointer_containers.h"
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/inst_combine.h>
#include <luisa/xir/value.h>

namespace luisa::compute::xir::inst_combine_detail {

enum class CombineKind : uint8_t {
    COMBINED = 0,
    FMA,
    DIV_MOD,
    CAST,
    VECTOR_AGG,
    CMP_SELECT,
    BITFIELD_ROTATE,
    GEP,
    NARROWED,
};

struct Context {
    Module *module{nullptr};
    FunctionDefinition *definition{nullptr};
    InstCombineOptions options{};
    InstCombineInfo info{};
    XIRBuilder builder{};
    luisa::vector<ManagedPtr<Instruction>> removed_storage;
    luisa::vector<Instruction *> worklist;
    detail::DensePointerSet<Instruction *> in_worklist;
    detail::DensePointerMap<const Value *, uint32_t> def_order;
    uint32_t next_def_order{1u};
    size_t worklist_head{0u};
    uint32_t steps{0u};
    bool hit_step_limit{false};

    [[nodiscard]] uint32_t value_order(const Value *value) noexcept;
    void push(Value *value) noexcept;
    void push_users(Value *value) noexcept;
    void note_change(CombineKind kind, size_t count = 1u) noexcept;
    void note_in_place(Instruction *inst, CombineKind kind) noexcept;
    void notify_use_decreased(Value *value) noexcept;
    void cleanup_dead_operand(Instruction *value) noexcept;
    void erase_instruction(Instruction *inst) noexcept;

    // Collapse `inst` into a shared operand or pooled constant. Skipped when
    // `inst` carries metadata or the types/side-effect contract do not match.
    bool collapse_to_value(Instruction *inst, Value *replacement,
                           CombineKind kind) noexcept;
    // Replace `inst` with a newly created 1-to-1 instruction, transferring
    // `inst`'s metadata onto `replacement`.
    bool replace_with_new_inst(Instruction *inst, Instruction *replacement,
                               CombineKind kind) noexcept;
};

// Shared type/constant utilities (inst_combine.cpp).
[[nodiscard]] bool is_supported_int_elem_type(const Type *type) noexcept;
[[nodiscard]] bool is_int_arith_type(const Type *type) noexcept;
[[nodiscard]] bool is_signed_int_arith_type(const Type *type) noexcept;
[[nodiscard]] bool is_unsigned_int_arith_type(const Type *type) noexcept;
[[nodiscard]] bool is_float_arith_type(const Type *type) noexcept;
[[nodiscard]] bool is_bool_arith_type(const Type *type) noexcept;
[[nodiscard]] bool is_uint32_or_uint64_type(const Type *type) noexcept;
[[nodiscard]] uint32_t int_element_bits(const Type *type) noexcept;
[[nodiscard]] uint64_t int_width_mask(uint32_t width) noexcept;
[[nodiscard]] const Type *element_type_of(const Type *type) noexcept;
[[nodiscard]] uint32_t shape_dimension_of(const Type *type) noexcept;

[[nodiscard]] bool decode_uniform_int_constant(
    const Value *value, uint64_t &bits,
    uint32_t *width = nullptr, bool *is_signed = nullptr) noexcept;
[[nodiscard]] bool decode_uniform_int_nonnegative(
    const Value *value, uint64_t &value_out) noexcept;
[[nodiscard]] bool int_constant_all_zero(const Value *value) noexcept;
[[nodiscard]] bool int_constant_all_ones(const Value *value) noexcept;
[[nodiscard]] bool int_constant_all_nonnegative(const Value *value) noexcept;
[[nodiscard]] bool int_constant_all_positive_signed(const Value *value) noexcept;
[[nodiscard]] bool decode_uniform_bool_constant(
    const Value *value, bool &result) noexcept;
[[nodiscard]] bool is_float_constant_one(const Value *value) noexcept;
[[nodiscard]] bool is_float_constant_positive_zero(const Value *value) noexcept;
[[nodiscard]] bool is_float_constant_zero_any_sign(const Value *value) noexcept;

[[nodiscard]] Constant *create_uniform_int_constant(
    Module *module, const Type *type, uint64_t bits) noexcept;
[[nodiscard]] Constant *create_uniform_bool_constant(
    Module *module, const Type *type, bool value) noexcept;
[[nodiscard]] Constant *create_scalar_index_constant(
    Module *module, size_t index) noexcept;
[[nodiscard]] Constant *combine_int_constants(
    Module *module, ArithmeticOp op,
    const Value *lhs, const Value *rhs, const Type *result_type) noexcept;
[[nodiscard]] Constant *negate_int_constant(
    Module *module, const Value *constant) noexcept;
[[nodiscard]] Constant *truncate_int_constant(
    Module *module, const Value *constant, const Type *narrow_type) noexcept;
[[nodiscard]] Constant *negate_float_constant(
    Module *module, const Value *constant, const Type *type) noexcept;
[[nodiscard]] Constant *combine_float_constants(
    Module *module, ArithmeticOp op,
    const Value *lhs, const Value *rhs, const Type *type) noexcept;
[[nodiscard]] Constant *build_div_reciprocal_float_constant(
    Module *module, const Value *divisor, const Type *type,
    bool enable_fast_math, bool &used_approximate) noexcept;
[[nodiscard]] bool decode_constant_index(
    const Value *value, size_t &index) noexcept;
[[nodiscard]] bool indices_equal(Value *a, Value *b) noexcept;
[[nodiscard]] bool indices_provably_different(Value *a, Value *b) noexcept;
[[nodiscard]] bool is_identity_matrix_value(const Value *value) noexcept;
void clone_metadata(const Instruction *from, Instruction *to) noexcept;
[[nodiscard]] bool is_proven_nonnegative(
    const Value *value, uint32_t depth = 0u) noexcept;

// Category hooks.
[[nodiscard]] bool simplify_arith_core(
    Context &ctx, ArithmeticInst *inst) noexcept;
[[nodiscard]] bool simplify_bitfield_arith(
    Context &ctx, ArithmeticInst *inst) noexcept;
[[nodiscard]] bool try_aggressive_narrow(
    Context &ctx, ArithmeticInst *inst) noexcept;
[[nodiscard]] bool simplify_cast(
    Context &ctx, CastInst *inst) noexcept;
[[nodiscard]] bool simplify_vector_agg_arith(
    Context &ctx, ArithmeticInst *inst) noexcept;
[[nodiscard]] bool simplify_gep(
    Context &ctx, GEPInst *inst) noexcept;

void dispatch_instruction(Context &ctx, Instruction *inst) noexcept;

}// namespace luisa::compute::xir::inst_combine_detail
