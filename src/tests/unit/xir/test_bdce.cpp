// Test for KnownBits, DemandedBitsAnalysis, and BDCE.
// This test covers:
// - KnownBits transfer functions for constants, bitwise ops, shifts/rotates,
//   ADD/SUB/MUL carry/trailing-zero chains, MIN/MAX, CLZ/CTZ/POPCOUNT, casts,
//   SELECT operand order, PHIs (including cycle guard), vectors, WARP_LANE_ID,
//   and bounded-depth behavior
// - DemandedBits backward propagation: redundant masks, signed right-shift
//   sign-bit demand, ADD/MUL carry demand, BIT_AND/BIT_OR asymmetric demand
//   (both-known-zero/one soundness), STATIC_CAST sign/zero extension, PHIs,
//   and side-effecting roots
// - BDCE rewrites: redundant masks, dead high-bit trees, dead-use replacement,
//   zero-demand instructions, metadata preservation, side-effect safety,
//   structured and plain CFG, idempotence, report schema, and verifier checks
// - InstCombine signed div/mod non-negativity proof via KnownBits
// - Integer alignment strengthening from KnownBits trailing zeros

#include "ut/ut.hpp"

#include <luisa/ast/type_registry.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/metadata/comment.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/bdce.h>
#include <luisa/xir/passes/demanded_bits.h>
#include <luisa/xir/passes/inst_combine.h>
#include <luisa/xir/passes/integer_alignment.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/special_register.h>
#include <luisa/xir/verifier.h>

#include <array>
#include <bit>
#include <cstring>
#include <limits>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

[[nodiscard]] bool verify(Module &module) noexcept {
    auto result = xir_verify_module(&module);
    if (!result.succeeded()) {
        for (auto &&error : result.errors) {
            if (error.instruction != nullptr) {
                LUISA_WARNING("bdce test verify error: {} [inst: {}]",
                              error.message, error.instruction->intrinsic_identifier());
            } else {
                LUISA_WARNING("bdce test verify error: {}", error.message);
            }
        }
    }
    return result.succeeded();
}

template<typename T>
[[nodiscard]] Constant *make_const(Module &module, T value) noexcept {
    return module.create_constant(Type::of<T>(), &value);
}

[[nodiscard]] Constant *make_bool(Module &module, bool value) noexcept {
    return module.create_constant(Type::of<bool>(), &value);
}

[[nodiscard]] uint32_t constant_bits_u32(const Value *value) noexcept {
    if (value == nullptr || !value->isa<Constant>()) { return 0u; }
    uint32_t bits = 0u;
    std::memcpy(&bits, static_cast<const Constant *>(value)->data(), sizeof(bits));
    return bits;
}

[[nodiscard]] size_t count_arith(Function *function, ArithmeticOp op) noexcept {
    size_t count = 0u;
    if (auto *definition = function->definition()) {
        definition->traverse_instructions([&](Instruction *inst) noexcept {
            if (inst->isa<ArithmeticInst>() &&
                static_cast<ArithmeticInst *>(inst)->op() == op) {
                ++count;
            }
        });
    }
    return count;
}

[[nodiscard]] ArithmeticInst *find_first_arith(
    Function *function, ArithmeticOp op) noexcept {
    ArithmeticInst *found = nullptr;
    if (auto *definition = function->definition()) {
        definition->traverse_instructions([&](Instruction *inst) noexcept {
            if (found == nullptr && inst->isa<ArithmeticInst>() &&
                static_cast<ArithmeticInst *>(inst)->op() == op) {
                found = static_cast<ArithmeticInst *>(inst);
            }
        });
    }
    return found;
}

[[nodiscard]] PhiInst *find_first_phi(Function *function) noexcept {
    PhiInst *found = nullptr;
    if (auto *definition = function->definition()) {
        definition->traverse_instructions([&](Instruction *inst) noexcept {
            if (found == nullptr && inst->isa<PhiInst>()) {
                found = static_cast<PhiInst *>(inst);
            }
        });
    }
    return found;
}

[[nodiscard]] bool tree_has_leaf(
    const PassPipeline::Stats::Record &record, luisa::string_view name) noexcept {
    if (luisa::string_view{record.name} == name) { return true; }
    for (auto &&child : record.children) {
        if (tree_has_leaf(child, name)) { return true; }
    }
    return false;
}

[[nodiscard]] bool stats_has_leaf(
    const PassPipeline::Stats &stats, luisa::string_view name) noexcept {
    for (auto &&record : stats.records) {
        if (tree_has_leaf(record, name)) { return true; }
    }
    return false;
}

}// namespace

void reg_known_bits() {

    "known_bits_constants_and_bitwise"_test = [] {
        Module m;
        auto *zero = make_const<uint32_t>(m, 0u);
        auto *all_ones = make_const<uint32_t>(m, 0xFFFFFFFFu);
        auto kb_zero = compute_known_bits(zero);
        auto kb_ones = compute_known_bits(all_ones);
        expect(kb_zero.bit_width == 32u);
        expect(kb_zero.is_zero());
        expect(kb_zero.is_constant());
        expect(kb_ones.is_all_ones());
        expect(kb_ones.is_constant());

        auto *i8_neg = make_const<int8_t>(m, -1);
        auto kb_i8 = compute_known_bits(i8_neg);
        expect(kb_i8.bit_width == 8u);
        expect(kb_i8.is_negative());
        expect(kb_i8.is_all_ones());

        auto *u64 = make_const<uint64_t>(m, 0x8000000000000000ull);
        auto kb_u64 = compute_known_bits(u64);
        expect(kb_u64.bit_width == 64u);
        expect(kb_u64.one == 0x8000000000000000ull);
        expect(kb_u64.zero == 0x7FFFFFFFFFFFFFFFull);
        auto *i64_pos = make_const<int64_t>(m, 0x7FFFFFFFFFFFFFFFull);
        expect(compute_known_bits(i64_pos).is_non_negative());

        auto *b_true = make_bool(m, true);
        auto *b_false = make_bool(m, false);
        auto kb_true = compute_known_bits(b_true);
        auto kb_false = compute_known_bits(b_false);
        expect(kb_true.bit_width == 1u && kb_true.is_all_ones() && !kb_true.is_zero());
        expect(kb_false.bit_width == 1u && kb_false.is_zero());

        auto *k = m.create_callable(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        auto *a = k->create_value_argument(Type::of<uint32_t>());
        auto *b = k->create_value_argument(Type::of<uint32_t>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *and_mask = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {a, make_const<uint32_t>(m, 0xFFu)});
        auto *or_bit = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_OR,
            {b, make_const<uint32_t>(m, 0x100u)});
        auto *not_and = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::UNARY_BIT_NOT, {and_mask});
        auto *xor_known = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_XOR,
            {make_const<uint32_t>(m, 0x0Fu), make_const<uint32_t>(m, 0xF0u)});
        auto *bool_not = builder.call(
            Type::of<bool>(), ArithmeticOp::UNARY_BIT_NOT, {b_true});
        builder.return_(xor_known);

        auto kb_and = compute_known_bits(and_mask);
        expect(kb_and.zero == 0xFFFFFF00u);
        expect(kb_and.one == 0u);
        auto kb_or = compute_known_bits(or_bit);
        expect(kb_or.zero == 0u);
        expect(kb_or.one == 0x100u);
        auto kb_not = compute_known_bits(not_and);
        expect(kb_not.zero == 0u);
        expect(kb_not.one == 0xFFFFFF00u);
        auto kb_xor = compute_known_bits(xor_known);
        expect(kb_xor.is_constant());
        expect(kb_xor.one == 0xFFu);
        expect(kb_xor.zero == 0xFFFFFF00u);
        auto kb_bool_not = compute_known_bits(bool_not);
        expect(kb_bool_not.is_zero());
        expect(verify(m));
    };

    "known_bits_shifts_rotates_and_out_of_range"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        auto *x = k->create_value_argument(Type::of<uint32_t>());
        auto *si = k->create_value_argument(Type::of<int32_t>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *shl = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_LEFT,
            {x, make_const<uint32_t>(m, 8u)});
        auto *lshr = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_RIGHT,
            {x, make_const<uint32_t>(m, 24u)});
        auto *pos_sign = builder.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {si, make_const<int32_t>(m, std::numeric_limits<int32_t>::max())});
        auto *ashr_pos = builder.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_SHIFT_RIGHT,
            {pos_sign, make_const<int32_t>(m, 2)});
        auto *neg_sign = builder.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_BIT_OR,
            {si, make_const<int32_t>(m, std::numeric_limits<int32_t>::min())});
        auto *ashr_neg = builder.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_SHIFT_RIGHT,
            {neg_sign, make_const<int32_t>(m, 2)});
        auto *ashr_unknown = builder.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_SHIFT_RIGHT,
            {si, make_const<int32_t>(m, 2)});
        auto *shl_oob = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_LEFT,
            {x, make_const<uint32_t>(m, 32u)});
        auto *lshr_oob = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_RIGHT,
            {x, make_const<uint32_t>(m, 32u)});
        auto *rotl_oob = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ROTATE_LEFT,
            {x, make_const<uint32_t>(m, 32u)});
        auto *rot_src = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_OR,
            {x, make_const<uint32_t>(m, 0x80000000u)});
        auto *rotl = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ROTATE_LEFT,
            {rot_src, make_const<uint32_t>(m, 4u)});
        auto *rotr = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ROTATE_RIGHT,
            {rot_src, make_const<uint32_t>(m, 4u)});
        builder.return_(rotl);

        auto kb_shl = compute_known_bits(shl);
        expect(kb_shl.zero == 0xFFu);
        expect(kb_shl.one == 0u);
        auto kb_lshr = compute_known_bits(lshr);
        expect(kb_lshr.zero == 0xFFFFFF00u);
        expect(kb_lshr.one == 0u);
        auto kb_ashr_pos = compute_known_bits(ashr_pos);
        expect(kb_ashr_pos.zero == 0xE0000000u);
        expect(kb_ashr_pos.one == 0u);
        auto kb_ashr_neg = compute_known_bits(ashr_neg);
        expect(kb_ashr_neg.one == 0xE0000000u);
        expect(kb_ashr_neg.zero == 0u);
        expect(compute_known_bits(ashr_unknown).is_unknown());
        expect(compute_known_bits(shl_oob).is_unknown());
        expect(compute_known_bits(lshr_oob).is_unknown());
        expect(compute_known_bits(rotl_oob).is_unknown());
        auto kb_rotl = compute_known_bits(rotl);
        expect(kb_rotl.one == 8u);
        expect(kb_rotl.zero == 0u);
        auto kb_rotr = compute_known_bits(rotr);
        expect(kb_rotr.one == 0x08000000u);
        expect(kb_rotr.zero == 0u);
        expect(verify(m));
    };

    "known_bits_add_sub_mul_and_min_max"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        auto *a = k->create_value_argument(Type::of<uint32_t>());
        auto *b = k->create_value_argument(Type::of<uint32_t>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *a_lo = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {a, make_const<uint32_t>(m, 0xFFu)});
        auto *b_lo = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {b, make_const<uint32_t>(m, 0xFFu)});
        auto *sum_one = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
            {a_lo, make_const<uint32_t>(m, 1u)});
        auto *sum_two = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {a_lo, b_lo});
        auto *sub_const = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_SUB,
            {a, make_const<uint32_t>(m, 8u)});
        auto *mul_twelve = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_MUL,
            {a, make_const<uint32_t>(m, 12u)});
        auto *mul_zero = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_MUL,
            {a, make_const<uint32_t>(m, 0u)});
        auto *min_inst = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::MIN, {a_lo, b_lo});
        auto *max_inst = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::MAX, {a_lo, b_lo});
        builder.return_(sum_one);

        expect(compute_known_bits(sum_one).zero == 0xFFFFFE00u);
        expect(compute_known_bits(sum_two).zero == 0xFFFFFE00u);
        // Subtracting 8 (trailing zeros 3) leaves the low 3 bits unchanged,
        // but our KnownBits abstraction only proves trailing zeros here.
        auto kb_sub = compute_known_bits(sub_const);
        expect(kb_sub.bit_width == 32u);
        expect(kb_sub.zero == 0u);
        auto kb_mul = compute_known_bits(mul_twelve);
        expect(kb_mul.zero == 3u);
        expect(kb_mul.one == 0u);
        auto kb_mul_zero = compute_known_bits(mul_zero);
        expect(kb_mul_zero.is_zero());
        auto kb_min = compute_known_bits(min_inst);
        expect(kb_min.zero == 0xFFFFFF00u);
        expect(kb_min.one == 0u);
        auto kb_max = compute_known_bits(max_inst);
        expect(kb_max.zero == 0xFFFFFF00u);
        expect(kb_max.one == 0u);
        expect(verify(m));
    };

    "known_bits_count_ops_and_casts"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        auto *u32 = k->create_value_argument(Type::of<uint32_t>());
        auto *u8 = k->create_value_argument(Type::of<uint8_t>());
        auto *i8 = k->create_value_argument(Type::of<int8_t>());
        auto *flag = k->create_value_argument(Type::of<bool>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *pc = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::POPCOUNT, {u32});
        auto *clz = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::CLZ, {u32});
        auto *ctz = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::CTZ, {u32});
        auto *zext = builder.cast_(
            Type::of<uint32_t>(), CastOp::STATIC_CAST, u8);
        auto *i8_pos = builder.call(
            Type::of<int8_t>(), ArithmeticOp::BINARY_BIT_AND,
            {i8, make_const<int8_t>(m, 0x7F)});
        auto *sext_pos = builder.cast_(
            Type::of<int32_t>(), CastOp::STATIC_CAST, i8_pos);
        int8_t neg_bit = std::bit_cast<int8_t>(uint8_t{0x80u});
        auto *neg_const = make_const<int8_t>(m, neg_bit);
        auto *i8_neg = builder.call(
            Type::of<int8_t>(), ArithmeticOp::BINARY_BIT_OR,
            {i8, neg_const});
        auto *sext_neg = builder.cast_(
            Type::of<int32_t>(), CastOp::STATIC_CAST, i8_neg);
        auto *sext_unknown = builder.cast_(
            Type::of<int32_t>(), CastOp::STATIC_CAST, i8);
        auto *trunc_source = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {u32, make_const<uint32_t>(m, 0xFF00u)});
        auto *trunc = builder.cast_(
            Type::of<uint8_t>(), CastOp::STATIC_CAST, trunc_source);
        {
            auto *bool_from_zero = builder.cast_(
                Type::of<bool>(), CastOp::STATIC_CAST, make_const<uint32_t>(m, 0u));
            auto kb = compute_known_bits(bool_from_zero);
            expect(kb.bit_width == 1u && kb.is_zero());
        }
        {
            auto *bool_from_one = builder.cast_(
                Type::of<bool>(), CastOp::STATIC_CAST, make_const<uint32_t>(m, 1u));
            auto kb = compute_known_bits(bool_from_one);
            expect(kb.bit_width == 1u && kb.is_all_ones());
        }
        {
            auto *bool_from_unknown = builder.cast_(
                Type::of<bool>(), CastOp::STATIC_CAST, u32);
            expect(compute_known_bits(bool_from_unknown).is_unknown());
        }
        {
            auto *u32_from_bool = builder.cast_(
                Type::of<uint32_t>(), CastOp::STATIC_CAST, flag);
            auto kb = compute_known_bits(u32_from_bool);
            expect(kb.zero == 0xFFFFFFFEu);
            expect(kb.one == 0u);
        }
        builder.return_(zext);

        auto kb_pc = compute_known_bits(pc);
        expect(kb_pc.bit_width == 32u);
        expect(kb_pc.zero == 0xFFFFFFC0u);
        expect(kb_pc.one == 0u);
        expect(compute_known_bits(clz).zero == 0xFFFFFFC0u);
        expect(compute_known_bits(ctz).zero == 0xFFFFFFC0u);
        auto kb_zext = compute_known_bits(zext);
        expect(kb_zext.zero == 0xFFFFFF00u);
        expect(kb_zext.one == 0u);
        auto kb_sext_pos = compute_known_bits(sext_pos);
        expect(kb_sext_pos.bit_width == 32u);
        expect(kb_sext_pos.zero == 0xFFFFFF80u);
        expect(kb_sext_pos.one == 0u);
        auto kb_sext_neg = compute_known_bits(sext_neg);
        expect(kb_sext_neg.bit_width == 32u);
        expect(kb_sext_neg.zero == 0u);
        expect(kb_sext_neg.one == 0xFFFFFF80u);
        expect(compute_known_bits(sext_unknown).is_unknown());
        auto kb_trunc = compute_known_bits(trunc);
        expect(kb_trunc.bit_width == 8u);
        expect(kb_trunc.zero == 0xFFu);
        expect(verify(m));
    };

    "known_bits_select_phi_vectors_and_warp_lane"_test = [] {
        Module m;
        auto *lane = m.create_warp_lane_id();
        auto kb_lane = compute_known_bits(lane);
        expect(kb_lane.bit_width == 32u);
        expect(kb_lane.zero == 0xFFFFFF80u);
        expect(kb_lane.one == 0u);

        // Vector constant: lane intersection.
        auto *vec_type = Type::vector(Type::of<uint32_t>(), 4u);
        uint32_t lanes[4] = {0u, 1u, 2u, 3u};
        auto *vec_const = m.create_constant(vec_type, lanes);
        auto kb_vec_const = compute_known_bits(vec_const);
        expect(kb_vec_const.bit_width == 32u);
        expect(kb_vec_const.zero == 0xFFFFFFFCu);
        expect(kb_vec_const.one == 0u);

        auto *k = m.create_callable(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        auto *a = k->create_value_argument(Type::of<uint32_t>());
        auto *b = k->create_value_argument(Type::of<uint32_t>());
        auto *flag = k->create_value_argument(Type::of<bool>());
        auto *varg = k->create_value_argument(vec_type);
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *sel_true = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::SELECT,
            {make_const<uint32_t>(m, 0u), make_const<uint32_t>(m, 1u),
             make_bool(m, true)});
        auto *sel_false = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::SELECT,
            {make_const<uint32_t>(m, 0u), make_const<uint32_t>(m, 1u),
             make_bool(m, false)});
        auto *a_lo = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {a, make_const<uint32_t>(m, 0xFFu)});
        auto *b_lo = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {b, make_const<uint32_t>(m, 0xF0u)});
        auto *sel_unknown = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::SELECT,
            {a_lo, b_lo, flag});
        uint32_t splat_mask[4] = {0xFFu, 0xFFu, 0xFFu, 0xFFu};
        auto *vec_mask = m.create_constant(vec_type, splat_mask);
        auto *vec_and = builder.call(
            vec_type, ArithmeticOp::BINARY_BIT_AND, {varg, vec_mask});
        uint32_t splat_shift[4] = {8u, 8u, 8u, 8u};
        auto *vec_shift_amount = m.create_constant(vec_type, splat_shift);
        auto *vec_shift = builder.call(
            vec_type, ArithmeticOp::BINARY_SHIFT_LEFT, {varg, vec_shift_amount});
        uint32_t mixed_shift[4] = {1u, 2u, 3u, 4u};
        auto *vec_mixed_amount = m.create_constant(vec_type, mixed_shift);
        auto *vec_shift_mixed = builder.call(
            vec_type, ArithmeticOp::BINARY_SHIFT_LEFT, {varg, vec_mixed_amount});
        // Non-uniform select with a constant condition is per-lane truthiness;
        // a uniform condition still selects the exact operand.
        bool cond_lanes[4] = {true, true, true, true};
        auto *vec_bool_type = Type::vector(Type::of<bool>(), 4u);
        auto *vec_true = m.create_constant(vec_bool_type, cond_lanes);
        auto *vec_select = builder.call(
            vec_type, ArithmeticOp::SELECT, {vec_const, vec_mask, vec_true});

        auto kb_sel_true = compute_known_bits(sel_true);
        expect(kb_sel_true.is_constant());
        expect(kb_sel_true.zero == 0xFFFFFFFEu);
        expect(kb_sel_true.one == 1u);
        auto kb_sel_false = compute_known_bits(sel_false);
        expect(kb_sel_false.is_constant());
        expect(kb_sel_false.zero == 0xFFFFFFFFu);
        expect(kb_sel_false.one == 0u);
        auto kb_sel_unknown = compute_known_bits(sel_unknown);
        expect(kb_sel_unknown.zero == 0xFFFFFF00u);
        expect(kb_sel_unknown.one == 0u);
        auto kb_vec_and = compute_known_bits(vec_and);
        expect(kb_vec_and.bit_width == 32u);
        expect(kb_vec_and.zero == 0xFFFFFF00u);
        expect(kb_vec_and.one == 0u);
        auto kb_vec_shift = compute_known_bits(vec_shift);
        expect(kb_vec_shift.zero == 0xFFu);
        expect(kb_vec_shift.one == 0u);
        expect(compute_known_bits(vec_shift_mixed).is_unknown());
        expect(compute_known_bits(vec_select).is_constant());
        expect(compute_known_bits(vec_select).one == 0xFFu);
        builder.return_(sel_unknown);
        expect(verify(m));

        // PHI meet over incoming values using a plain-CFG merge.
        Module pm;
        auto *pk = pm.create_callable(Type::of<uint32_t>());
        auto *entry = pk->create_body_block();
        auto *left = pk->create_basic_block();
        auto *right = pk->create_basic_block();
        auto *merge = pk->create_basic_block();
        auto *pa = pk->create_value_argument(Type::of<uint32_t>());
        auto *pb = pk->create_value_argument(Type::of<uint32_t>());
        auto *pflag = pk->create_value_argument(Type::of<bool>());
        XIRBuilder pbuild;
        pbuild.set_insertion_point(entry);
        pbuild.cond_br(pflag, left, right);
        pbuild.set_insertion_point(left);
        auto *lv = pbuild.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {pa, make_const<uint32_t>(pm, 0xFFu)});
        pbuild.br(merge);
        pbuild.set_insertion_point(right);
        auto *rv = pbuild.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {pb, make_const<uint32_t>(pm, 0xF0u)});
        pbuild.br(merge);
        pbuild.set_insertion_point(merge);
        auto *phi = pbuild.phi(
            Type::of<uint32_t>(), {{lv, left}, {rv, right}});
        pbuild.return_(phi);
        auto kb_phi = compute_known_bits(phi);
        expect(kb_phi.bit_width == 32u);
        expect(kb_phi.zero == 0xFFFFFF00u);
        expect(kb_phi.one == 0u);
        expect(verify(pm));

        // PHI cycle must terminate conservatively.
        Module cm;
        auto *ck = cm.create_callable(Type::of<uint32_t>());
        auto *c_entry = ck->create_body_block();
        auto *c_header = ck->create_basic_block();
        auto *c_body = ck->create_basic_block();
        auto *c_exit = ck->create_basic_block();
        auto *c_arg = ck->create_value_argument(Type::of<uint32_t>());
        XIRBuilder cbuild;
        cbuild.set_insertion_point(c_entry);
        auto *c_init = cbuild.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {c_arg, make_const<uint32_t>(cm, 0xFFu)});
        cbuild.br(c_header);
        cbuild.set_insertion_point(c_header);
        auto *c_phi = cbuild.phi(Type::of<uint32_t>());
        c_phi->add_incoming(c_init, c_entry);
        auto *c_cond = cbuild.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS,
            {c_phi, c_arg});
        cbuild.cond_br(c_cond, c_body, c_exit);
        cbuild.set_insertion_point(c_body);
        auto *c_next = cbuild.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
            {c_phi, make_const<uint32_t>(cm, 4u)});
        c_phi->add_incoming(c_next, c_body);
        cbuild.br(c_header);
        cbuild.set_insertion_point(c_exit);
        cbuild.return_(c_phi);
        auto kb_cycle = compute_known_bits(c_phi);
        expect(kb_cycle.bit_width == 32u);
        expect(!kb_cycle.has_conflict());
        expect(kb_cycle.is_unknown())
            << "a self-referential PHI must not fabricate known bits";
        expect(verify(cm));

        // Depth bound: the same chain proves facts at depth 6 but not at 1.
        Module dm;
        auto *dk = dm.create_callable(Type::of<uint32_t>());
        auto *dbody = dk->create_body_block();
        auto *dx = dk->create_value_argument(Type::of<uint32_t>());
        XIRBuilder dbuild;
        dbuild.set_insertion_point(dbody);
        auto *deep = dbuild.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {dx, make_const<uint32_t>(dm, 0xFFu)});
        for (uint32_t i = 0u; i < 4u; ++i) {
            deep = dbuild.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_OR,
                {deep, make_const<uint32_t>(dm, 0u)});
        }
        dbuild.return_(deep);
        expect(compute_known_bits(deep, 6u).zero == 0xFFFFFF00u);
        expect(compute_known_bits(deep, 1u).is_unknown());
    };
}

void reg_demanded_bits() {

    "demanded_bits_redundant_mask_and_shift"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        auto *u8 = k->create_value_argument(Type::of<uint8_t>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *cast = builder.cast_(
            Type::of<uint32_t>(), CastOp::STATIC_CAST, u8);
        auto *masked = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {cast, make_const<uint32_t>(m, 0xFFu)});
        builder.return_(masked);
        DemandedBitsAnalysis analysis;
        analysis.analyze(k);
        expect(analysis.get_demanded_bits(masked) == 0xFFFFFFFFu);
        expect(analysis.get_demanded_bits(cast) == 0xFFu);
        expect(analysis.get_demanded_bits(masked->operand_use(0)) == 0xFFu);
        expect(analysis.get_demanded_bits(cast->operand_use(0)) == 0xFFu);
        expect(!analysis.is_use_dead(masked->operand_use(0)));
        expect(!analysis.is_instruction_dead(cast));
        expect(!analysis.is_instruction_dead(masked));
        expect(analysis.is_always_live(body->terminator()));

        Module sm;
        auto *sk = sm.create_callable(Type::of<uint32_t>());
        auto *sbody = sk->create_body_block();
        auto *x = sk->create_value_argument(Type::of<uint32_t>());
        XIRBuilder sb;
        sb.set_insertion_point(sbody);
        auto *shr = sb.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_RIGHT,
            {x, make_const<uint32_t>(sm, 24u)});
        auto *smasked = sb.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {shr, make_const<uint32_t>(sm, 0xFFu)});
        sb.return_(smasked);
        DemandedBitsAnalysis sanalysis;
        sanalysis.analyze(sk);
        expect(sanalysis.get_demanded_bits(shr) == 0xFFu);
        expect(sanalysis.get_demanded_bits(shr->operand_use(0)) == 0xFF000000u);
        expect(verify(sm));
    };

    "demanded_bits_signed_shift_sign_bit"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<int32_t>());
        auto *body = k->create_body_block();
        auto *si = k->create_value_argument(Type::of<int32_t>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *shr = builder.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_SHIFT_RIGHT,
            {si, make_const<int32_t>(m, 2)});
        auto *sign_only = builder.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {shr, make_const<int32_t>(m, std::numeric_limits<int32_t>::min())});
        builder.return_(sign_only);
        DemandedBitsAnalysis analysis;
        analysis.analyze(k);
        expect(analysis.get_demanded_bits(shr) == 0x80000000u);
        expect(analysis.get_demanded_bits(shr->operand_use(0)) == 0x80000000u)
            << "arithmetic shift must demand the sign bit when top result bits are used";
        expect(verify(m));

        Module lm;
        auto *lk = lm.create_callable(Type::of<int32_t>());
        auto *lbody = lk->create_body_block();
        auto *li = lk->create_value_argument(Type::of<int32_t>());
        XIRBuilder lb;
        lb.set_insertion_point(lbody);
        auto *lshr = lb.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_SHIFT_RIGHT,
            {li, make_const<int32_t>(lm, 2)});
        auto *low_only = lb.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {lshr, make_const<int32_t>(lm, 0xFF)});
        lb.return_(low_only);
        DemandedBitsAnalysis lanalysis;
        lanalysis.analyze(lk);
        expect(lanalysis.get_demanded_bits(lshr) == 0xFFu);
        auto low_demand = lanalysis.get_demanded_bits(lshr->operand_use(0));
        expect(low_demand == 0x3FCu);
        expect((low_demand & 0x80000000u) == 0u)
            << "low result bits must not demand the sign bit";
    };

    "demanded_bits_add_mul_carry_and_bitwise_asymmetry"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        auto *a = k->create_value_argument(Type::of<uint32_t>());
        auto *b = k->create_value_argument(Type::of<uint32_t>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *sum = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {a, b});
        auto *sum_masked = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {sum, make_const<uint32_t>(m, 0x80000000u)});
        builder.return_(sum_masked);
        DemandedBitsAnalysis analysis;
        analysis.analyze(k);
        expect(analysis.get_demanded_bits(sum) == 0x80000000u);
        expect(analysis.get_demanded_bits(sum->operand_use(0)) == 0xFFFFFFFFu);
        expect(analysis.get_demanded_bits(sum->operand_use(1)) == 0xFFFFFFFFu);
        expect(verify(m));

        Module mm;
        auto *mk = mm.create_callable(Type::of<uint32_t>());
        auto *mbody = mk->create_body_block();
        auto *ma = mk->create_value_argument(Type::of<uint32_t>());
        auto *mb = mk->create_value_argument(Type::of<uint32_t>());
        XIRBuilder mbuilder;
        mbuilder.set_insertion_point(mbody);
        auto *prod = mbuilder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_MUL, {ma, mb});
        auto *prod_masked = mbuilder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {prod, make_const<uint32_t>(mm, 0x80000000u)});
        mbuilder.return_(prod_masked);
        DemandedBitsAnalysis manalysis;
        manalysis.analyze(mk);
        expect(manalysis.get_demanded_bits(prod) == 0x80000000u);
        expect(manalysis.get_demanded_bits(prod->operand_use(0)) == 0xFFFFFFFFu);
        expect(manalysis.get_demanded_bits(prod->operand_use(1)) == 0xFFFFFFFFu);

        // BIT_AND against a variable operand with known zero high bits.
        Module am;
        auto *ak = am.create_callable(Type::of<uint32_t>());
        auto *abody = ak->create_body_block();
        auto *aa = ak->create_value_argument(Type::of<uint32_t>());
        auto *ax = ak->create_value_argument(Type::of<uint32_t>());
        XIRBuilder ab;
        ab.set_insertion_point(abody);
        auto *known_zero = ab.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {ax, make_const<uint32_t>(am, 0xFFu)});
        auto *r = ab.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {aa, known_zero});
        ab.return_(r);
        DemandedBitsAnalysis aanalysis;
        aanalysis.analyze(ak);
        expect(aanalysis.get_demanded_bits(r) == 0xFFFFFFFFu);
        expect(aanalysis.get_demanded_bits(r->operand_use(0)) == 0xFFu);
        expect(aanalysis.get_demanded_bits(r->operand_use(1)) == 0xFFFFFFFFu);
        expect(!aanalysis.is_use_dead(r->operand_use(0)));
        expect(!aanalysis.is_use_dead(r->operand_use(1)));

        // BIT_OR where both operands have bit 0 known one: only one operand
        // may be marked dead at bit 0.
        Module om;
        auto *ok = om.create_callable(Type::of<uint32_t>());
        auto *obody = ok->create_body_block();
        auto *oa = ok->create_value_argument(Type::of<uint32_t>());
        auto *oc = ok->create_value_argument(Type::of<uint32_t>());
        XIRBuilder ob;
        ob.set_insertion_point(obody);
        auto *oa1 = ob.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_OR,
            {oa, make_const<uint32_t>(om, 1u)});
        auto *ob1 = ob.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_OR,
            {oc, make_const<uint32_t>(om, 1u)});
        auto *or_inst = ob.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_OR,
            {oa1, ob1});
        auto *or_masked = ob.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {or_inst, make_const<uint32_t>(om, 1u)});
        ob.return_(or_masked);
        DemandedBitsAnalysis oanalysis;
        oanalysis.analyze(ok);
        expect(oanalysis.get_demanded_bits(or_inst) == 1u);
        expect(oanalysis.get_demanded_bits(or_inst->operand_use(0)) == 0u);
        expect(oanalysis.get_demanded_bits(or_inst->operand_use(1)) == 1u);
        expect(oanalysis.is_use_dead(or_inst->operand_use(0)));
        expect(!oanalysis.is_use_dead(or_inst->operand_use(1)));

        // Symmetric BIT_AND where both operands have bit 0 known zero.
        Module zm;
        auto *zk = zm.create_callable(Type::of<uint32_t>());
        auto *zbody = zk->create_body_block();
        auto *za = zk->create_value_argument(Type::of<uint32_t>());
        auto *zc = zk->create_value_argument(Type::of<uint32_t>());
        XIRBuilder zb;
        zb.set_insertion_point(zbody);
        auto *za0 = zb.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {za, make_const<uint32_t>(zm, 0xFFFFFFFEu)});
        auto *zc0 = zb.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {zc, make_const<uint32_t>(zm, 0xFFFFFFFEu)});
        auto *and_inst = zb.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {za0, zc0});
        auto *and_masked = zb.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {and_inst, make_const<uint32_t>(zm, 1u)});
        zb.return_(and_masked);
        DemandedBitsAnalysis zanalysis;
        zanalysis.analyze(zk);
        expect(zanalysis.get_demanded_bits(and_inst) == 1u);
        expect(zanalysis.get_demanded_bits(and_inst->operand_use(0)) == 0u);
        expect(zanalysis.get_demanded_bits(and_inst->operand_use(1)) == 1u);
        expect(zanalysis.is_use_dead(and_inst->operand_use(0)));
        expect(!zanalysis.is_use_dead(and_inst->operand_use(1)));
    };

    "demanded_bits_casts_phi_and_side_effects"_test = [] {
        // Signed widening cast demands the sign bit only when extension bits
        // are observed.
        Module m;
        auto *k = m.create_callable(Type::of<int32_t>());
        auto *body = k->create_body_block();
        auto *i8 = k->create_value_argument(Type::of<int8_t>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *sext = builder.cast_(
            Type::of<int32_t>(), CastOp::STATIC_CAST, i8);
        auto *masked = builder.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {sext, make_const<int32_t>(m, std::numeric_limits<int32_t>::min())});
        builder.return_(masked);
        DemandedBitsAnalysis analysis;
        analysis.analyze(k);
        expect(analysis.get_demanded_bits(sext) == 0x80000000u);
        expect(analysis.get_demanded_bits(sext->operand_use(0)) == 0x80u);
        expect(verify(m));

        Module lm;
        auto *lk = lm.create_callable(Type::of<int32_t>());
        auto *lbody = lk->create_body_block();
        auto *li8 = lk->create_value_argument(Type::of<int8_t>());
        XIRBuilder lb;
        lb.set_insertion_point(lbody);
        auto *lsext = lb.cast_(
            Type::of<int32_t>(), CastOp::STATIC_CAST, li8);
        auto *low_masked = lb.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {lsext, make_const<int32_t>(lm, 1)});
        lb.return_(low_masked);
        DemandedBitsAnalysis lanalysis;
        lanalysis.analyze(lk);
        expect(lanalysis.get_demanded_bits(lsext) == 1u);
        expect(lanalysis.get_demanded_bits(lsext->operand_use(0)) == 1u);

        // Zero-extension: high demanded bits do not depend on the source.
        Module zm;
        auto *zk = zm.create_callable(Type::of<uint32_t>());
        auto *zbody = zk->create_body_block();
        auto *zu8 = zk->create_value_argument(Type::of<uint8_t>());
        XIRBuilder zb;
        zb.set_insertion_point(zbody);
        auto *zext = zb.cast_(
            Type::of<uint32_t>(), CastOp::STATIC_CAST, zu8);
        auto *zhigh = zb.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {zext, make_const<uint32_t>(zm, 0xFF000000u)});
        zb.return_(zhigh);
        DemandedBitsAnalysis zanalysis;
        zanalysis.analyze(zk);
        expect(zanalysis.get_demanded_bits(zext) == 0xFF000000u);
        expect(zanalysis.get_demanded_bits(zext->operand_use(0)) == 0u);
        expect(zanalysis.is_use_dead(zext->operand_use(0)));

        // PHI demand propagation in a plain-CFG merge.
        Module pm;
        auto *pk = pm.create_callable(Type::of<uint32_t>());
        auto *entry = pk->create_body_block();
        auto *left = pk->create_basic_block();
        auto *right = pk->create_basic_block();
        auto *merge = pk->create_basic_block();
        auto *pa = pk->create_value_argument(Type::of<uint32_t>());
        auto *pb = pk->create_value_argument(Type::of<uint32_t>());
        auto *pflag = pk->create_value_argument(Type::of<bool>());
        XIRBuilder pbuilder;
        pbuilder.set_insertion_point(entry);
        auto *branch = pbuilder.cond_br(pflag, left, right);
        pbuilder.set_insertion_point(left);
        auto *lv = pbuilder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {pa, make_const<uint32_t>(pm, 0xFFu)});
        pbuilder.br(merge);
        pbuilder.set_insertion_point(right);
        auto *rv = pbuilder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {pb, make_const<uint32_t>(pm, 0xF0u)});
        pbuilder.br(merge);
        pbuilder.set_insertion_point(merge);
        auto *phi = pbuilder.phi(
            Type::of<uint32_t>(), {{lv, left}, {rv, right}});
        auto *pmasked = pbuilder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {phi, make_const<uint32_t>(pm, 0xFFu)});
        pbuilder.return_(pmasked);
        DemandedBitsAnalysis panalysis;
        panalysis.analyze(pk);
        expect(panalysis.get_demanded_bits(phi) == 0xFFu);
        expect(panalysis.get_demanded_bits(phi->operand_use(0)) == 0xFFu);
        expect(panalysis.get_demanded_bits(phi->operand_use(1)) == 0xFFu);
        expect(panalysis.get_demanded_bits(lv) == 0xFFu);
        expect(panalysis.get_demanded_bits(rv) == 0xFFu);
        expect(panalysis.get_demanded_bits(branch->operand_use(0)) == 1u);
        expect(!panalysis.is_use_dead(branch->operand_use(0)));
        expect(verify(pm));

        // Loop-carried PHI must converge monotonically.
        Module cm;
        auto *ck = cm.create_callable(Type::of<uint32_t>());
        auto *c_entry = ck->create_body_block();
        auto *header = ck->create_basic_block();
        auto *loop_body = ck->create_basic_block();
        auto *exit = ck->create_basic_block();
        auto *c_arg = ck->create_value_argument(Type::of<uint32_t>());
        XIRBuilder cb;
        cb.set_insertion_point(c_entry);
        cb.br(header);
        cb.set_insertion_point(header);
        auto *c_phi = cb.phi(Type::of<uint32_t>());
        auto *zero = make_const<uint32_t>(cm, 0u);
        c_phi->add_incoming(zero, c_entry);
        auto *cond = cb.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS,
            {c_phi, c_arg});
        cb.cond_br(cond, loop_body, exit);
        cb.set_insertion_point(loop_body);
        auto *next = cb.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
            {c_phi, make_const<uint32_t>(cm, 1u)});
        c_phi->add_incoming(next, loop_body);
        cb.br(header);
        cb.set_insertion_point(exit);
        auto *cmasked = cb.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {c_phi, make_const<uint32_t>(cm, 0xFFu)});
        cb.return_(cmasked);
        DemandedBitsAnalysis canalysis;
        canalysis.analyze(ck);
        expect(canalysis.get_demanded_bits(c_phi) == 0xFFFFFFFFu)
            << "the loop comparison demands all bits of the loop-carried PHI";
        expect(verify(cm));

        // Side-effect roots demand all bits of integer operands.
        Module sm;
        auto *sk = sm.create_kernel();
        auto *sbody = sk->create_body_block();
        auto *sx = sk->create_value_argument(Type::of<uint32_t>());
        XIRBuilder sb;
        sb.set_insertion_point(sbody);
        auto *sv = sb.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {sx, make_const<uint32_t>(sm, 0xFFu)});
        auto *store_var = sb.alloca_local(Type::of<uint32_t>());
        auto *store = sb.store(store_var, sv);
        sb.return_void();
        DemandedBitsAnalysis sanalysis;
        sanalysis.analyze(sk);
        expect(sanalysis.is_always_live(store));
        expect(sanalysis.get_demanded_bits(sv) == 0xFFFFFFFFu);
        expect(sanalysis.get_demanded_bits(store->operand_use(1)) == 0xFFFFFFFFu);
        expect(!sanalysis.is_use_dead(store->operand_use(1)));

        Module am;
        auto *ak = am.create_kernel();
        auto *abody = ak->create_body_block();
        auto *ax = ak->create_value_argument(Type::of<uint32_t>());
        XIRBuilder ab;
        ab.set_insertion_point(abody);
        auto *aval = ab.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {ax, make_const<uint32_t>(am, 0xFFu)});
        auto *atomic_buffer = ak->create_resource_argument(
            Type::buffer(Type::of<uint32_t>()));
        auto *atomic_index = make_const<uint32_t>(am, 0u);
        std::array<Value *, 1u> atomic_indices{atomic_index};
        auto *atomic = ab.atomic_fetch_add(
            Type::of<uint32_t>(), atomic_buffer,
            luisa::span<Value *const>{atomic_indices.data(), atomic_indices.size()},
            aval);
        ab.return_void();
        DemandedBitsAnalysis aanalysis;
        aanalysis.analyze(ak);
        expect(aanalysis.is_always_live(atomic));
        expect(!aanalysis.is_instruction_dead(atomic));
        expect(aanalysis.get_demanded_bits(aval) == 0xFFFFFFFFu);
        auto atomic_value_use = atomic->value_uses()[0];
        expect(aanalysis.get_demanded_bits(atomic_value_use) == 0xFFFFFFFFu);
        expect(!aanalysis.is_use_dead(atomic_value_use));

        Module rw;
        auto *rk = rw.create_kernel();
        auto *rbody = rk->create_body_block();
        auto *rx = rk->create_value_argument(Type::of<uint32_t>());
        auto *write_buffer = rk->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
        XIRBuilder rb;
        rb.set_insertion_point(rbody);
        auto *rval = rb.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {rx, make_const<uint32_t>(rw, 0xFFu)});
        auto *write = rb.call(
            ResourceWriteOp::BUFFER_WRITE,
            {write_buffer, make_const<uint32_t>(rw, 0u), rval});
        rb.return_void();
        DemandedBitsAnalysis ranalysis;
        ranalysis.analyze(rk);
        expect(ranalysis.is_always_live(write));
        expect(ranalysis.get_demanded_bits(rval) == 0xFFFFFFFFu);
        expect(ranalysis.get_demanded_bits(write->operand_use(2)) == 0xFFFFFFFFu);
        expect(!ranalysis.is_use_dead(write->operand_use(2)));

        Module clkm;
        auto *clkk = clkm.create_kernel();
        auto *clkbody = clkk->create_body_block();
        XIRBuilder clkb;
        clkb.set_insertion_point(clkbody);
        auto *clock = clkb.clock();
        auto *clk_alloc = clkb.alloca_local(Type::of<uint64_t>());
        clkb.store(clk_alloc, clock);
        clkb.return_void();
        DemandedBitsAnalysis clkanalysis;
        clkanalysis.analyze(clkk);
        expect(!clkanalysis.is_instruction_dead(clock));
        expect(clkanalysis.get_demanded_bits(clock) == ~uint64_t{0u});
        expect(!clkanalysis.is_use_dead(clock->use_list().front()));
        expect(verify(sm));
        expect(verify(am));
        expect(verify(rw));
        expect(verify(clkm));
    };
}

void reg_bdce() {

    "bdce_redundant_masks_and_idempotence"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        auto *u8 = k->create_value_argument(Type::of<uint8_t>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *cast = builder.cast_(
            Type::of<uint32_t>(), CastOp::STATIC_CAST, u8);
        auto *masked = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {cast, make_const<uint32_t>(m, 0xFFu)});
        auto *ret = builder.return_(masked);
        auto info = bdce_pass_run_on_function(k);
        expect(verify(m));
        expect(info.changed());
        expect(info.simplified_op_count >= 1u);
        expect(count_arith(k, ArithmeticOp::BINARY_BIT_AND) == 0u);
        expect(ret->return_value() == cast);
        auto second = bdce_pass_run_on_function(k);
        expect(verify(m));
        expect(!second.changed()) << "bdce must be idempotent";

        Module sm;
        auto *sk = sm.create_callable(Type::of<uint32_t>());
        auto *sbody = sk->create_body_block();
        auto *x = sk->create_value_argument(Type::of<uint32_t>());
        XIRBuilder sb;
        sb.set_insertion_point(sbody);
        auto *shr = sb.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_RIGHT,
            {x, make_const<uint32_t>(sm, 24u)});
        auto *smasked = sb.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {shr, make_const<uint32_t>(sm, 0xFFu)});
        auto *sret = sb.return_(smasked);
        auto sinfo = bdce_pass_run_on_function(sk);
        expect(verify(sm));
        expect(sinfo.changed());
        expect(count_arith(sk, ArithmeticOp::BINARY_BIT_AND) == 0u);
        expect(count_arith(sk, ArithmeticOp::BINARY_SHIFT_RIGHT) == 1u);
        expect(sret->return_value() == shr);
        auto ssecond = bdce_pass_run_on_function(sk);
        expect(verify(sm));
        expect(!ssecond.changed());
    };

    "bdce_dead_high_bit_computation"_test = [] {
        Module m;
        auto *k = m.create_callable(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        auto *x = k->create_value_argument(Type::of<uint32_t>());
        auto *y = k->create_value_argument(Type::of<uint32_t>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *shl = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_LEFT,
            {y, make_const<uint32_t>(m, 8u)});
        auto *add = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {x, shl});
        auto *masked = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {add, make_const<uint32_t>(m, 0xFFu)});
        builder.return_(masked);
        auto info = bdce_pass_run_on_function(k);
        expect(verify(m));
        expect(info.changed());
        expect(info.simplified_op_count >= 2u);
        expect(count_arith(k, ArithmeticOp::BINARY_ADD) == 0u);
        expect(count_arith(k, ArithmeticOp::BINARY_SHIFT_LEFT) == 0u);
        expect(count_arith(k, ArithmeticOp::BINARY_BIT_AND) == 1u);
        auto *remaining_and = find_first_arith(k, ArithmeticOp::BINARY_BIT_AND);
        expect(remaining_and != nullptr);
        if (remaining_and != nullptr) {
            expect(remaining_and->operand(0) == x);
            expect(remaining_and->operand(1)->isa<Constant>());
        }
        auto second = bdce_pass_run_on_function(k);
        expect(verify(m));
        expect(!second.changed());
    };

    "bdce_dead_use_and_zero_demand_instructions"_test = [] {
        // Annotated BIT_OR with both operands known one at bit 0: only the
        // dead operand use is replaced with zero; the metadata survives.
        Module m;
        auto *k = m.create_callable(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        auto *a = k->create_value_argument(Type::of<uint32_t>());
        auto *c = k->create_value_argument(Type::of<uint32_t>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *a1 = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_OR,
            {a, make_const<uint32_t>(m, 1u)});
        auto *b1 = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_OR,
            {c, make_const<uint32_t>(m, 1u)});
        auto *or_inst = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_OR,
            {a1, b1});
        or_inst->add_comment("keep annotated");
        auto *masked = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {or_inst, make_const<uint32_t>(m, 1u)});
        masked->add_comment("keep demand on bit 0");
        builder.return_(masked);
        auto info = bdce_pass_run_on_function(k);
        expect(verify(m));
        expect(info.changed());
        expect(or_inst->is_linked());
        expect(!or_inst->metadata_list().empty());
        expect(or_inst->operand_count() == 2u);
        expect(or_inst->operand(0)->isa<Constant>());
        expect(constant_bits_u32(or_inst->operand(0)) == 0u);
        expect(or_inst->operand(1)->isa<Constant>());
        expect(constant_bits_u32(or_inst->operand(1)) == 0xFFFFFFFFu);
        expect(info.simplified_use_count >= 1u);
        expect(info.simplified_op_count >= 1u);

        // Annotated OR over a dead computation: the dead computation is
        // replaced with zero and erased; the annotated instruction stays.
        Module zm;
        auto *zk = zm.create_callable(Type::of<uint32_t>());
        auto *zbody = zk->create_body_block();
        auto *zx = zk->create_value_argument(Type::of<uint32_t>());
        auto *zy = zk->create_value_argument(Type::of<uint32_t>());
        XIRBuilder zb;
        zb.set_insertion_point(zbody);
        auto *sum = zb.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {zx, zy});
        auto *z_or = zb.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_OR,
            {sum, make_const<uint32_t>(zm, 0xFFFFFFFFu)});
        z_or->add_comment("keep annotated");
        zb.return_(z_or);
        auto zinfo = bdce_pass_run_on_function(zk);
        expect(verify(zm));
        expect(z_or->is_linked());
        expect(!z_or->metadata_list().empty());
        expect(z_or->operand(0)->isa<Constant>());
        expect(constant_bits_u32(z_or->operand(0)) == 0u);
        expect(count_arith(zk, ArithmeticOp::BINARY_ADD) == 0u);
        expect(zinfo.dead_inst_count >= 1u);
        expect(zinfo.simplified_use_count >= 1u);
    };

    "bdce_metadata_and_side_effect_safety"_test = [] {
        // Annotated instruction that would otherwise be trivialized stays.
        Module m;
        auto *k = m.create_callable(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        auto *u8 = k->create_value_argument(Type::of<uint8_t>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *cast = builder.cast_(
            Type::of<uint32_t>(), CastOp::STATIC_CAST, u8);
        auto *masked = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {cast, make_const<uint32_t>(m, 0xFFu)});
        masked->add_comment("annotated mask");
        auto *ret = builder.return_(masked);
        auto info = bdce_pass_run_on_function(k);
        expect(verify(m));
        expect(!info.changed());
        expect(masked->is_linked());
        expect(!masked->metadata_list().empty());
        expect(ret->return_value() == masked);

        // Atomic result unused: atomic and its operand tree are preserved.
        Module am;
        auto *ak = am.create_kernel();
        auto *abody = ak->create_body_block();
        auto *ax = ak->create_value_argument(Type::of<uint32_t>());
        XIRBuilder ab;
        ab.set_insertion_point(abody);
        auto *aval = ab.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {ax, make_const<uint32_t>(am, 0xFFu)});
        auto *atomic_buffer = ak->create_resource_argument(
            Type::buffer(Type::of<uint32_t>()));
        auto *atomic_index = make_const<uint32_t>(am, 0u);
        std::array<Value *, 1u> atomic_indices{atomic_index};
        auto *atomic = ab.atomic_fetch_add(
            Type::of<uint32_t>(), atomic_buffer,
            luisa::span<Value *const>{atomic_indices.data(), atomic_indices.size()},
            aval);
        ab.return_void();
        auto ainfo = bdce_pass_run_on_function(ak);
        expect(verify(am));
        expect(!ainfo.changed());
        expect(atomic->is_linked());
        expect(count_arith(ak, ArithmeticOp::BINARY_BIT_AND) == 1u);

        // Resource write preserves its value computation.
        Module rm;
        auto *rk = rm.create_kernel();
        auto *rbody = rk->create_body_block();
        auto *rx = rk->create_value_argument(Type::of<uint32_t>());
        auto *buffer = rk->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
        XIRBuilder rb;
        rb.set_insertion_point(rbody);
        auto *rval = rb.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {rx, make_const<uint32_t>(rm, 0xFFu)});
        auto *write = rb.call(
            ResourceWriteOp::BUFFER_WRITE,
            {buffer, make_const<uint32_t>(rm, 0u), rval});
        rb.return_void();
        auto rinfo = bdce_pass_run_on_function(rk);
        expect(verify(rm));
        expect(!rinfo.changed());
        expect(write->is_linked());
        expect(count_arith(rk, ArithmeticOp::BINARY_BIT_AND) == 1u);

        // Clock value flowing into a store is preserved.
        Module cm;
        auto *ck = cm.create_kernel();
        auto *cbody = ck->create_body_block();
        XIRBuilder cb;
        cb.set_insertion_point(cbody);
        auto *clock = cb.clock();
        auto *clk_alloc = cb.alloca_local(Type::of<uint64_t>());
        cb.store(clk_alloc, clock);
        cb.return_void();
        auto cinfo = bdce_pass_run_on_function(ck);
        expect(verify(cm));
        expect(!cinfo.changed());
        expect(clock->is_linked());
    };

    "bdce_structured_and_plain_cfg"_test = [] {
        // Structured If.
        Module m;
        auto *k = m.create_callable(Type::of<uint32_t>());
        auto *entry = k->create_body_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *u8 = k->create_value_argument(Type::of<uint8_t>());
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *if_inst = builder.if_(cond);
        auto *true_block = if_inst->create_true_block();
        auto *false_block = if_inst->create_false_block();
        auto *merge = if_inst->create_merge_block();
        builder.set_insertion_point(true_block);
        auto *cast = builder.cast_(
            Type::of<uint32_t>(), CastOp::STATIC_CAST, u8);
        auto *masked = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {cast, make_const<uint32_t>(m, 0xFFu)});
        builder.br(merge);
        builder.set_insertion_point(false_block);
        auto *zero = make_const<uint32_t>(m, 0u);
        builder.br(merge);
        builder.set_insertion_point(merge);
        auto *phi = builder.phi(
            Type::of<uint32_t>(), {{masked, true_block}, {zero, false_block}});
        builder.return_(phi);
        auto info = bdce_pass_run_on_function(k);
        expect(verify(m));
        expect(info.changed());
        expect(count_arith(k, ArithmeticOp::BINARY_BIT_AND) == 0u);
        expect(find_first_phi(k) != nullptr);
        expect(phi->incoming(0).value == cast);
        auto second = bdce_pass_run_on_function(k);
        expect(verify(m));
        expect(!second.changed());

        // Plain CFG.
        Module pm;
        auto *pk = pm.create_callable(Type::of<uint32_t>());
        auto *pentry = pk->create_body_block();
        auto *left = pk->create_basic_block();
        auto *right = pk->create_basic_block();
        auto *pmerge = pk->create_basic_block();
        auto *pcond = pk->create_value_argument(Type::of<bool>());
        auto *pu8 = pk->create_value_argument(Type::of<uint8_t>());
        XIRBuilder pbuilder;
        pbuilder.set_insertion_point(pentry);
        pbuilder.cond_br(pcond, left, right);
        pbuilder.set_insertion_point(left);
        auto *pcast = pbuilder.cast_(
            Type::of<uint32_t>(), CastOp::STATIC_CAST, pu8);
        auto *pmasked = pbuilder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {pcast, make_const<uint32_t>(pm, 0xFFu)});
        pbuilder.br(pmerge);
        pbuilder.set_insertion_point(right);
        pbuilder.br(pmerge);
        pbuilder.set_insertion_point(pmerge);
        auto *pphi = pbuilder.phi(Type::of<uint32_t>());
        pphi->add_incoming(pmasked, left);
        pphi->add_incoming(make_const<uint32_t>(pm, 0u), right);
        pbuilder.return_(pphi);
        auto pinfo = bdce_pass_run_on_function(pk);
        expect(verify(pm));
        expect(pinfo.changed());
        expect(count_arith(pk, ArithmeticOp::BINARY_BIT_AND) == 0u);
        expect(pphi->incoming(0).value == pcast);
        auto psecond = bdce_pass_run_on_function(pk);
        expect(verify(pm));
        expect(!psecond.changed());
    };

    "bdce_report_schema_and_pipeline_integration"_test = [] {
        expect(!bdce_pass_run_on_function(nullptr).changed());
        PassReport null_report;
        auto null_info = bdce_pass_run_on_module(nullptr, &null_report);
        expect(!null_info.changed());
        expect(null_report.entries().size() == 3u);
        for (auto &&entry : null_report.entries()) {
            expect(entry.value == 0u);
        }

        Module m;
        auto *k = m.create_callable(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        auto *u8 = k->create_value_argument(Type::of<uint8_t>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *cast = builder.cast_(
            Type::of<uint32_t>(), CastOp::STATIC_CAST, u8);
        auto *masked = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {cast, make_const<uint32_t>(m, 0xFFu)});
        builder.return_(masked);
        PassReport report;
        auto module_info = bdce_pass_run_on_module(&m, &report);
        expect(verify(m));
        expect(module_info.changed());
        expect(report.entries().size() == 3u);
        bool has_simplified_op = false;
        for (auto &&entry : report.entries()) {
            if (entry.key == "simplified_op" && entry.value >= 1u) {
                has_simplified_op = true;
            }
        }
        expect(has_simplified_op);

        Module empty;
        auto check_pipeline = [&](PassPipeline pipeline) noexcept {
            auto stats = pipeline.run(&empty);
            expect(stats.succeeded());
            expect(stats_has_leaf(stats, "bdce"))
                << "factory pipeline must run bdce";
        };
        check_pipeline(create_basic_optimization_pipeline({}));
        check_pipeline(create_post_inline_cleanup_pipeline({}));
        check_pipeline(create_ssa_optimization_pipeline({}));
    };

    "bdce_inst_combine_knownbits_nonnegative_div_mod"_test = [] {
        auto run = [](ArithmeticOp op, uint32_t expected_immediate) {
            Module m;
            auto *k = m.create_callable(Type::of<int32_t>());
            auto *body = k->create_body_block();
            auto *u = k->create_value_argument(Type::of<uint32_t>());
            XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *pc = builder.call(
                Type::of<uint32_t>(), ArithmeticOp::POPCOUNT, {u});
            auto *signed_pc = builder.cast_(
                Type::of<int32_t>(), CastOp::STATIC_CAST, pc);
            auto *inst = builder.call(
                Type::of<int32_t>(), op,
                {signed_pc, make_const<int32_t>(m, 4)});
            builder.return_(inst);
            auto info = inst_combine_pass_run_on_function(k, {});
            expect(verify(m));
            expect(info.changed());
            expect(inst->is_linked());
            if (op == ArithmeticOp::BINARY_DIV) {
                expect(inst->op() == ArithmeticOp::BINARY_SHIFT_RIGHT)
                    << "non-negative signed division by 4 should become ashr";
            } else {
                expect(inst->op() == ArithmeticOp::BINARY_BIT_AND)
                    << "non-negative signed modulo by 4 should become and";
            }
            if (inst->operand_count() >= 2u) {
                expect(constant_bits_u32(inst->operand(1)) == expected_immediate);
            }
        };
        run(ArithmeticOp::BINARY_DIV, 2u);
        run(ArithmeticOp::BINARY_MOD, 3u);

        // Carry-chain known bits strengthen alignment proofs past the modular
        // transfer rules.
        Module m;
        auto *k = m.create_callable(Type::of<uint32_t>());
        auto *body = k->create_body_block();
        auto *x = k->create_value_argument(Type::of<uint32_t>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *or_one = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_OR,
            {x, make_const<uint32_t>(m, 1u)});
        auto *double_or = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
            {or_one, or_one});
        builder.return_(double_or);
        expect(integer_value_guaranteed_alignment(double_or, 64u) == 2u)
            << "carry chain proves (x | 1) + (x | 1) is even";

        // Non-scalar-integer types (bool and integer vectors) must stay at 1.
        auto *bool_false = make_const<bool>(m, false);
        expect(integer_value_guaranteed_alignment(bool_false, 64u) == 1u);
        auto *vec_zero = m.create_constant_zero(Type::of<uint4>());
        expect(integer_value_guaranteed_alignment(vec_zero, 64u) == 1u);
    };

    "bdce_chained_mask_simultaneous_soundness"_test = [] {
        // Regression: `(x & 0xFF) & 0xFF` must keep ONE mask, never collapse both to `x`.
        {
            Module m;
            auto *k = m.create_callable(Type::of<uint32_t>());
            auto *body = k->create_body_block();
            auto *x = k->create_value_argument(Type::of<uint32_t>());
            XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *m1 = builder.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
                {x, make_const<uint32_t>(m, 0xFFu)});
            auto *m2 = builder.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
                {m1, make_const<uint32_t>(m, 0xFFu)});
            auto *ret = builder.return_(m2);
            auto info = bdce_pass_run_on_function(k);
            expect(verify(m));
            expect(info.changed());
            expect(count_arith(k, ArithmeticOp::BINARY_BIT_AND) == 1u)
                << "exactly one & 0xFF mask must remain";
            expect(ret->return_value() == m1);
            expect(m1->is_linked());
            auto second = bdce_pass_run_on_function(k);
            expect(verify(m));
            expect(!second.changed());
        }
        // Regression: `(x | 0xFF) | 0xFF` must keep ONE mask, never collapse both to `x`.
        {
            Module m;
            auto *k = m.create_callable(Type::of<uint32_t>());
            auto *body = k->create_body_block();
            auto *x = k->create_value_argument(Type::of<uint32_t>());
            XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *o1 = builder.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_OR,
                {x, make_const<uint32_t>(m, 0xFFu)});
            auto *o2 = builder.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_OR,
                {o1, make_const<uint32_t>(m, 0xFFu)});
            auto *ret = builder.return_(o2);
            auto info = bdce_pass_run_on_function(k);
            expect(verify(m));
            expect(info.changed());
            expect(count_arith(k, ArithmeticOp::BINARY_BIT_OR) == 1u)
                << "exactly one | 0xFF mask must remain";
            expect(ret->return_value() == o1);
            expect(o1->is_linked());
            auto second = bdce_pass_run_on_function(k);
            expect(verify(m));
            expect(!second.changed());
        }
        // Regression: `(((x & 0x0F) | 0xF0) & 0xFF) & 0xFF` -> `(x | 0xF0) & 0xFF`.
        {
            Module m;
            auto *k = m.create_callable(Type::of<uint32_t>());
            auto *body = k->create_body_block();
            auto *x = k->create_value_argument(Type::of<uint32_t>());
            XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *a = builder.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
                {x, make_const<uint32_t>(m, 0x0Fu)});
            auto *b = builder.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_OR,
                {a, make_const<uint32_t>(m, 0xF0u)});
            auto *c = builder.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
                {b, make_const<uint32_t>(m, 0xFFu)});
            auto *d = builder.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
                {c, make_const<uint32_t>(m, 0xFFu)});
            auto *ret = builder.return_(d);
            auto info = bdce_pass_run_on_function(k);
            expect(verify(m));
            expect(info.changed());
            expect(count_arith(k, ArithmeticOp::BINARY_BIT_AND) == 1u)
                << "inner & 0x0F must survive when redundant outer & 0xFF masks are removed";
            expect(count_arith(k, ArithmeticOp::BINARY_BIT_OR) == 1u);
            expect(ret->return_value() == b);
            expect(a->is_linked());
            expect(b->is_linked());
            expect(b->operand(0) == a);
            auto second = bdce_pass_run_on_function(k);
            expect(verify(m));
            expect(!second.changed());
        }
        // Phase 1 demanded-bits mask elimination while keeping non-redundant outer mask:
        // `((x & 0x1FF) | 0xF0) & 0xFF` -> `(x | 0xF0) & 0xFF`.
        {
            Module m;
            auto *k = m.create_callable(Type::of<uint32_t>());
            auto *body = k->create_body_block();
            auto *x = k->create_value_argument(Type::of<uint32_t>());
            XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *a = builder.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
                {x, make_const<uint32_t>(m, 0x1FFu)});
            auto *b = builder.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_OR,
                {a, make_const<uint32_t>(m, 0xF0u)});
            auto *c = builder.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
                {b, make_const<uint32_t>(m, 0xFFu)});
            auto *ret = builder.return_(c);
            auto info = bdce_pass_run_on_function(k);
            expect(verify(m));
            expect(info.changed());
            expect(count_arith(k, ArithmeticOp::BINARY_BIT_AND) == 1u);
            expect(count_arith(k, ArithmeticOp::BINARY_BIT_OR) == 1u);
            expect(ret->return_value() == c);
            expect(c->is_linked());
            expect(b->is_linked());
            expect(b->operand(0) == x);
            auto second = bdce_pass_run_on_function(k);
            expect(verify(m));
            expect(!second.changed());
        }
    };
}

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    reg_known_bits();
    reg_demanded_bits();
    reg_bdce();
    return 0;
}
