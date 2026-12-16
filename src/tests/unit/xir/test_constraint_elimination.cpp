// Test for XIR constraint elimination, ASSUME propagation in SCCP/SCEV/
// integer alignment, and pass-pipeline wiring.
// This test covers:
// - signed and unsigned transitive difference-constraint chains
// - MIN/MAX fact ingestion and folding (signed/unsigned, both operand orders)
// - affine no-wrap proofs (`x + 1 <= w` guarded by `x < w <= INT_MAX`)
// - ASSUME-derived no-wrap proofs and wraparound soundness negatives
// - non-leakage of ASSUME facts across same-block order and sibling blocks
// - bounded solver caps on a 200-variable CFG
// - SCCP dominated-ASSUME constant/branch propagation and float safety
// - SCEV guarded symbolic trip-count simplification
// - AlignmentAnalysis compound conjunction ASSUME extraction

#include "ut/ut.hpp"

#include <cstdint>
#include <limits>

#include <luisa/ast/type.h>
#include <luisa/ast/type_registry.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/assume.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/constraint_elimination.h>
#include <luisa/xir/passes/integer_alignment.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/scalar_evolution.h>
#include <luisa/xir/passes/sccp.h>
#include <luisa/xir/verifier.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

[[nodiscard]] Constant *make_const_for_type(
    Module &m, const Type *type, int64_t value) noexcept {
    if (type->is_uint32()) {
        auto v = static_cast<uint32_t>(value);
        return m.create_constant(type, &v);
    }
    if (type->is_int32()) {
        auto v = static_cast<int32_t>(value);
        return m.create_constant(type, &v);
    }
    if (type->is_uint64()) {
        auto v = static_cast<uint64_t>(value);
        return m.create_constant(type, &v);
    }
    if (type->is_int64()) {
        auto v = static_cast<int64_t>(value);
        return m.create_constant(type, &v);
    }
    if (type->is_uint16()) {
        auto v = static_cast<uint16_t>(value);
        return m.create_constant(type, &v);
    }
    if (type->is_int16()) {
        auto v = static_cast<int16_t>(value);
        return m.create_constant(type, &v);
    }
    if (type->is_uint8()) {
        auto v = static_cast<uint8_t>(value);
        return m.create_constant(type, &v);
    }
    if (type->is_int8()) {
        auto v = static_cast<int8_t>(value);
        return m.create_constant(type, &v);
    }
    return nullptr;
}

[[nodiscard]] bool is_bool_constant(const Value *value, bool expected) noexcept {
    if (value == nullptr || !value->isa<Constant>()) { return false; }
    auto *constant = static_cast<const Constant *>(value);
    if (constant->type() == nullptr || !constant->type()->is_bool()) {
        return false;
    }
    return constant->as<bool>() == expected;
}

[[nodiscard]] bool is_int_constant(
    const Value *value, const Type *type, int64_t expected) noexcept {
    if (value == nullptr || !value->isa<Constant>()) { return false; }
    auto *constant = static_cast<const Constant *>(value);
    if (constant->type() != type) { return false; }
    if (type->is_int32()) { return constant->as<int32_t>() == expected; }
    if (type->is_uint32()) {
        return constant->as<uint32_t>() == static_cast<uint32_t>(expected);
    }
    if (type->is_int64()) { return constant->as<int64_t>() == expected; }
    if (type->is_uint64()) {
        return constant->as<uint64_t>() == static_cast<uint64_t>(expected);
    }
    return false;
}

}// namespace

void reg_constraint_elimination() {

    "constraint_elimination_signed_transitive_chain"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *a = k->create_value_argument(Type::of<int32_t>());
        auto *b = k->create_value_argument(Type::of<int32_t>());
        auto *c = k->create_value_argument(Type::of<int32_t>());
        auto *entry = k->create_body_block();
        auto *then_block = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *zero = make_const_for_type(m, Type::of<int32_t>(), 0);
        auto *one = make_const_for_type(m, Type::of<int32_t>(), 1);
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *cmp1 = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {a, b});
        auto *cmp2 = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS_EQUAL, {b, c});
        auto *cond = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_BIT_AND, {cmp1, cmp2});
        builder.cond_br(cond, then_block, merge);
        builder.set_insertion_point(then_block);
        auto *test_lt = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {a, c});
        auto *test_ge = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_GREATER_EQUAL, {a, c});
        auto *consumer_true = builder.call(
            Type::of<int32_t>(), ArithmeticOp::SELECT,
            {zero, one, test_lt});
        auto *consumer_false = builder.call(
            Type::of<int32_t>(), ArithmeticOp::SELECT,
            {zero, one, test_ge});
        builder.br(merge);
        builder.set_insertion_point(merge);
        builder.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = constraint_elimination_pass_run_on_function(def);
        expect(info.eliminated_comparison_count == 2u);
        expect(info.folded_min_max_count == 0u);
        expect(info.changed());
        expect(is_bool_constant(consumer_true->operand(2u), true));
        expect(is_bool_constant(consumer_false->operand(2u), false));
        expect(!test_lt->is_linked());
        expect(!test_ge->is_linked());
        expect(xir_verify_module(&m).succeeded());
    };

    "constraint_elimination_unsigned_transitive_chain"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *u = k->create_value_argument(Type::of<uint32_t>());
        auto *n = k->create_value_argument(Type::of<uint32_t>());
        auto *cap = k->create_value_argument(Type::of<uint32_t>());
        auto *entry = k->create_body_block();
        auto *then_block = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *zero = make_const_for_type(m, Type::of<uint32_t>(), 0);
        auto *one = make_const_for_type(m, Type::of<uint32_t>(), 1);
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *cmp1 = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {u, n});
        auto *cmp2 = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS_EQUAL, {n, cap});
        auto *cond = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_BIT_AND, {cmp1, cmp2});
        builder.cond_br(cond, then_block, merge);
        builder.set_insertion_point(then_block);
        auto *test = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {u, cap});
        auto *consumer = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::SELECT,
            {zero, one, test});
        builder.br(merge);
        builder.set_insertion_point(merge);
        builder.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = constraint_elimination_pass_run_on_function(def);
        expect(info.eliminated_comparison_count == 1u);
        expect(is_bool_constant(consumer->operand(2u), true));
        expect(!test->is_linked());
        expect(xir_verify_module(&m).succeeded());
    };

    "constraint_elimination_min_max_unsigned_n_gt_zero"_test = [] {
        auto run = [](const Type *type) {
            Module m;
            auto *k = m.create_kernel();
            auto *def = k->definition();
            auto *i = k->create_value_argument(type);
            auto *n = k->create_value_argument(type);
            auto *entry = k->create_body_block();
            auto *then_block = def->create_basic_block();
            auto *merge = def->create_basic_block();
            auto *zero = make_const_for_type(m, type, 0);
            auto *one = make_const_for_type(m, type, 1);
            XIRBuilder builder;
            builder.set_insertion_point(entry);
            auto *n_gt_zero = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_GREATER, {n, zero});
            builder.cond_br(n_gt_zero, then_block, merge);
            builder.set_insertion_point(then_block);
            auto *n_minus_one = builder.call(
                type, ArithmeticOp::BINARY_SUB, {n, one});
            auto *min_inst = builder.call(
                type, ArithmeticOp::MIN, {i, n_minus_one});
            auto *test = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_LESS, {min_inst, n});
            auto *consumer = builder.call(
                type, ArithmeticOp::SELECT, {zero, one, test});
            builder.br(merge);
            builder.set_insertion_point(merge);
            builder.return_void();
            expect(xir_verify_module(&m).succeeded());

            auto info = constraint_elimination_pass_run_on_function(def);
            expect(info.eliminated_comparison_count == 1u);
            expect(is_bool_constant(consumer->operand(2u), true));
            expect(!test->is_linked());
            expect(xir_verify_module(&m).succeeded());
        };
        run(Type::of<uint32_t>());
        run(Type::of<int32_t>());
    };

    "constraint_elimination_affine_no_wrap_with_bounds"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *x = k->create_value_argument(Type::of<int32_t>());
        auto *w = k->create_value_argument(Type::of<int32_t>());
        auto *entry = k->create_body_block();
        auto *then_block = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *zero = make_const_for_type(m, Type::of<int32_t>(), 0);
        auto *one = make_const_for_type(m, Type::of<int32_t>(), 1);
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *x_ge_zero = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_GREATER_EQUAL, {x, zero});
        auto *x_lt_w = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {x, w});
        auto *cond = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_BIT_AND,
            {x_ge_zero, x_lt_w});
        builder.cond_br(cond, then_block, merge);
        builder.set_insertion_point(then_block);
        auto *x_plus_one = builder.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {x, one});
        auto *test = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS_EQUAL,
            {x_plus_one, w});
        auto *consumer = builder.call(
            Type::of<int32_t>(), ArithmeticOp::SELECT,
            {zero, one, test});
        builder.br(merge);
        builder.set_insertion_point(merge);
        builder.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = constraint_elimination_pass_run_on_function(def);
        expect(info.eliminated_comparison_count == 1u);
        expect(is_bool_constant(consumer->operand(2u), true));
        expect(!test->is_linked());
        expect(xir_verify_module(&m).succeeded());
    };

    "constraint_elimination_assume_no_wrap_proof_and_negative"_test = [] {
        auto build = [](const Type *type, bool with_cap, int &out_folded,
                        bool &out_consumer_true, bool &out_test_linked) {
            Module m;
            auto *k = m.create_kernel();
            auto *def = k->definition();
            auto *tid = k->create_value_argument(type);
            auto *n = k->create_value_argument(type);
            auto *entry = k->create_body_block();
            auto *zero = make_const_for_type(m, type, 0);
            auto *one = make_const_for_type(m, type, 1);
            auto *cap = make_const_for_type(m, type, 1000);
            auto *sixteen = make_const_for_type(m, type, 16);
            XIRBuilder builder;
            builder.set_insertion_point(entry);
            auto *tid_lt_n = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_LESS, {tid, n});
            builder.assume_(tid_lt_n, "tid < N");
            if (with_cap) {
                auto *n_le_cap = builder.call(
                    Type::of<bool>(), ArithmeticOp::BINARY_LESS_EQUAL,
                    {n, cap});
                builder.assume_(n_le_cap, "N <= 1000");
            }
            auto *n_plus_16 = builder.call(
                type, ArithmeticOp::BINARY_ADD, {n, sixteen});
            auto *test = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                {tid, n_plus_16});
            auto *consumer = builder.call(
                type, ArithmeticOp::SELECT, {zero, one, test});
            builder.return_void();
            expect(xir_verify_module(&m).succeeded());

            auto info = constraint_elimination_pass_run_on_function(def);
            out_folded = static_cast<int>(info.eliminated_comparison_count);
            out_consumer_true =
                is_bool_constant(consumer->operand(2u), true);
            out_test_linked = test->is_linked();
            expect(xir_verify_module(&m).succeeded());
        };
        for (auto *type : {Type::of<uint32_t>(), Type::of<int32_t>()}) {
            int folded = 0;
            bool consumer_true = false;
            bool linked = true;
            build(type, true, folded, consumer_true, linked);
            expect(folded == 1);
            expect(consumer_true);
            expect(!linked);

            folded = 0;
            consumer_true = false;
            linked = true;
            build(type, false, folded, consumer_true, linked);
            expect(folded == 0);
            expect(!consumer_true);
            expect(linked);
        }
    };

    "constraint_elimination_wraparound_negative"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *a = k->create_value_argument(Type::of<uint32_t>());
        auto *b = k->create_value_argument(Type::of<uint32_t>());
        auto *entry = k->create_body_block();
        auto *then_block = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *zero = make_const_for_type(m, Type::of<uint32_t>(), 0);
        auto *one = make_const_for_type(m, Type::of<uint32_t>(), 1);
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *a_plus_one = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {a, one});
        auto *outer = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {a_plus_one, b});
        builder.cond_br(outer, then_block, merge);
        builder.set_insertion_point(then_block);
        auto *test = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {a, b});
        auto *consumer = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::SELECT, {zero, one, test});
        builder.br(merge);
        builder.set_insertion_point(merge);
        builder.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = constraint_elimination_pass_run_on_function(def);
        expect(info.eliminated_comparison_count == 0u);
        expect(!info.changed());
        expect(test->is_linked());
        expect(consumer->operand(2u) == test);
        expect(xir_verify_module(&m).succeeded());
    };

    "constraint_elimination_min_max_folding"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *a = k->create_value_argument(Type::of<int32_t>());
        auto *b = k->create_value_argument(Type::of<int32_t>());
        auto *c = k->create_value_argument(Type::of<int32_t>());
        auto *entry = k->create_body_block();
        auto *then_block = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *zero = make_const_for_type(m, Type::of<int32_t>(), 0);
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *cmp1 = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {a, b});
        auto *cmp2 = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS_EQUAL, {b, c});
        auto *cond = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_BIT_AND, {cmp1, cmp2});
        builder.cond_br(cond, then_block, merge);
        builder.set_insertion_point(then_block);
        auto *min1 = builder.call(
            Type::of<int32_t>(), ArithmeticOp::MIN, {a, c});
        auto *max1 = builder.call(
            Type::of<int32_t>(), ArithmeticOp::MAX, {a, c});
        auto *min2 = builder.call(
            Type::of<int32_t>(), ArithmeticOp::MIN, {c, a});
        auto *max2 = builder.call(
            Type::of<int32_t>(), ArithmeticOp::MAX, {c, a});
        auto *use_min1 = builder.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {min1, zero});
        auto *use_max1 = builder.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {max1, zero});
        auto *use_min2 = builder.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {min2, zero});
        auto *use_max2 = builder.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {max2, zero});
        builder.br(merge);
        builder.set_insertion_point(merge);
        builder.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = constraint_elimination_pass_run_on_function(def);
        expect(info.folded_min_max_count == 4u);
        expect(info.eliminated_comparison_count == 0u);
        expect(use_min1->operand(0u) == a);
        expect(use_max1->operand(0u) == c);
        expect(use_min2->operand(0u) == a);
        expect(use_max2->operand(0u) == c);
        expect(!min1->is_linked());
        expect(!max1->is_linked());
        expect(!min2->is_linked());
        expect(!max2->is_linked());
        expect(xir_verify_module(&m).succeeded());
    };

    "constraint_elimination_assume_non_leakage"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *x = k->create_value_argument(Type::of<int32_t>());
        auto *flag = k->create_value_argument(Type::of<bool>());
        auto *entry = k->create_body_block();
        auto *then_block = def->create_basic_block();
        auto *else_block = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *zero = make_const_for_type(m, Type::of<int32_t>(), 0);
        auto *one = make_const_for_type(m, Type::of<int32_t>(), 1);
        auto *five = make_const_for_type(m, Type::of<int32_t>(), 5);
        auto *ten = make_const_for_type(m, Type::of<int32_t>(), 10);
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        builder.cond_br(flag, then_block, else_block);
        builder.set_insertion_point(then_block);
        auto *pre_cmp = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {x, ten});
        auto *x_le_five = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS_EQUAL, {x, five});
        builder.assume_(x_le_five, "x <= 5");
        auto *post_cmp = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {x, ten});
        auto *post_consumer = builder.call(
            Type::of<int32_t>(), ArithmeticOp::SELECT,
            {zero, one, post_cmp});
        builder.br(merge);
        builder.set_insertion_point(else_block);
        auto *sibling_cmp = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {x, ten});
        builder.br(merge);
        builder.set_insertion_point(merge);
        auto *merge_cmp = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {x, ten});
        builder.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = constraint_elimination_pass_run_on_function(def);
        expect(info.eliminated_comparison_count == 1u);
        expect(is_bool_constant(post_consumer->operand(2u), true));
        expect(!post_cmp->is_linked());
        expect(pre_cmp->is_linked());
        expect(sibling_cmp->is_linked());
        expect(merge_cmp->is_linked());
        expect(xir_verify_module(&m).succeeded());
    };

    "constraint_elimination_pathological_200_variables"_test = [] {
        auto build_and_run = [](uint32_t max_variables,
                                uint32_t max_constraints) {
            Module m;
            auto *k = m.create_kernel();
            auto *def = k->definition();
            constexpr size_t kVariableCount = 201u;
            constexpr size_t kBlockCount = 200u;
            luisa::vector<Value *> args;
            args.reserve(kVariableCount);
            for (size_t i = 0u; i < kVariableCount; ++i) {
                args.emplace_back(
                    k->create_value_argument(Type::of<int32_t>()));
            }
            auto *body = k->create_body_block();
            luisa::vector<BasicBlock *> blocks;
            blocks.reserve(kBlockCount + 1u);
            for (size_t i = 0u; i < kBlockCount; ++i) {
                blocks.emplace_back(def->create_basic_block());
            }
            blocks.emplace_back(def->create_basic_block());// exit
            XIRBuilder builder;
            builder.set_insertion_point(body);
            builder.br(blocks.front());
            for (size_t i = 0u; i < kBlockCount; ++i) {
                builder.set_insertion_point(blocks[i]);
                auto *cmp = builder.call(
                    Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                    {args[i], args[i + 1u]});
                builder.assume_(cmp, "chain");
                auto *test = builder.call(
                    Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                    {args[0], args[i + 1u]});
                static_cast<void>(test);
                builder.br(blocks[i + 1u]);
            }
            builder.set_insertion_point(blocks[kBlockCount]);
            builder.return_void();
            expect(xir_verify_module(&m).succeeded());

            ConstraintEliminationOptions options{};
            options.max_variables = max_variables;
            options.max_constraints = max_constraints;
            auto info = constraint_elimination_pass_run_on_module(&m, options);
            expect(xir_verify_module(&m).succeeded());
            return info;
        };
        auto default_info = build_and_run(32u, 64u);
        expect(default_info.eliminated_comparison_count <= 32u);
        auto small_info = build_and_run(4u, 4u);
        expect(small_info.eliminated_comparison_count <= 4u);
        expect(small_info.eliminated_comparison_count <
               default_info.eliminated_comparison_count);
    };

    "sccp_assume_propagation_and_float_safety"_test = [] {
        Module m;
        // Kernel 1: entry assume(x == 42) + assume(cond), dominated uses and
        // branch folding; pre-assume use must remain unknown.
        auto *k1 = m.create_kernel();
        auto *def1 = k1->definition();
        auto *x = k1->create_value_argument(Type::of<int32_t>());
        auto *cond = k1->create_value_argument(Type::of<bool>());
        auto *entry1 = k1->create_body_block();
        auto *then1 = def1->create_basic_block();
        auto *else1 = def1->create_basic_block();
        auto *merge1 = def1->create_basic_block();
        auto *zero_i = make_const_for_type(m, Type::of<int32_t>(), 0);
        auto *one_i = make_const_for_type(m, Type::of<int32_t>(), 1);
        auto *forty_two = make_const_for_type(m, Type::of<int32_t>(), 42);
        XIRBuilder builder;
        builder.set_insertion_point(entry1);
        auto *pre_add = builder.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {x, one_i});
        auto *pre_consumer = builder.call(
            Type::of<int32_t>(), ArithmeticOp::SELECT,
            {zero_i, pre_add, cond});
        auto *x_eq_42 = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {x, forty_two});
        builder.assume_(x_eq_42, "x == 42");
        builder.assume_(cond, "cond");
        auto *post_add = builder.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {x, one_i});
        auto *post_consumer = builder.call(
            Type::of<int32_t>(), ArithmeticOp::SELECT,
            {zero_i, post_add, cond});
        auto *branch_cmp = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {x, forty_two});
        builder.cond_br(branch_cmp, then1, else1);
        builder.set_insertion_point(then1);
        auto *then_add = builder.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {x, one_i});
        auto *then_consumer = builder.call(
            Type::of<int32_t>(), ArithmeticOp::SELECT,
            {zero_i, then_add, cond});
        builder.br(merge1);
        builder.set_insertion_point(else1);
        builder.br(merge1);
        builder.set_insertion_point(merge1);
        builder.return_void();

        // Kernel 2: sibling arm non-leakage and pre/post assume ordering.
        auto *k2 = m.create_kernel();
        auto *def2 = k2->definition();
        auto *x2 = k2->create_value_argument(Type::of<int32_t>());
        auto *flag2 = k2->create_value_argument(Type::of<bool>());
        auto *entry2 = k2->create_body_block();
        auto *arm_true = def2->create_basic_block();
        auto *arm_false = def2->create_basic_block();
        auto *merge2 = def2->create_basic_block();
        builder.set_insertion_point(entry2);
        builder.cond_br(flag2, arm_true, arm_false);
        builder.set_insertion_point(arm_true);
        auto *arm_true_before = builder.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {x2, one_i});
        auto *arm_true_before_consumer = builder.call(
            Type::of<int32_t>(), ArithmeticOp::SELECT,
            {zero_i, arm_true_before, flag2});
        auto *x2_eq_42 = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {x2, forty_two});
        builder.assume_(x2_eq_42, "x2 == 42");
        auto *arm_true_after = builder.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {x2, one_i});
        auto *arm_true_after_consumer = builder.call(
            Type::of<int32_t>(), ArithmeticOp::SELECT,
            {zero_i, arm_true_after, flag2});
        builder.br(merge2);
        builder.set_insertion_point(arm_false);
        auto *arm_false_add = builder.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {x2, one_i});
        auto *arm_false_consumer = builder.call(
            Type::of<int32_t>(), ArithmeticOp::SELECT,
            {zero_i, arm_false_add, flag2});
        builder.br(merge2);
        builder.set_insertion_point(merge2);
        builder.return_void();

        // Kernel 3: dependent branch folding from assume(cond).
        auto *k3 = m.create_kernel();
        auto *def3 = k3->definition();
        auto *cond3 = k3->create_value_argument(Type::of<bool>());
        auto *entry3 = k3->create_body_block();
        auto *then3 = def3->create_basic_block();
        auto *else3 = def3->create_basic_block();
        builder.set_insertion_point(entry3);
        builder.assume_(cond3, "cond3");
        builder.cond_br(cond3, then3, else3);
        builder.set_insertion_point(then3);
        builder.return_void();
        builder.set_insertion_point(else3);
        builder.return_void();

        // Kernel 4: float equality must never propagate a float constant.
        auto *k4 = m.create_kernel();
        auto *def4 = k4->definition();
        auto *f = k4->create_value_argument(Type::of<float>());
        auto *entry4 = k4->create_body_block();
        float zero_f_value = 0.0f;
        auto *zero_f = m.create_constant(Type::of<float>(), &zero_f_value);
        builder.set_insertion_point(entry4);
        auto *cmp_f = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {f, zero_f});
        builder.assume_(cmp_f, "f == 0.0f");
        auto *cmp_after = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {f, zero_f});
        builder.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = sccp_pass_run_on_module(&m);
        expect(info.changed());
        expect(info.folded_inst_count > 0u);
        expect(info.removed_branch_count >= 1u);

        // Kernel 1 checks.
        expect(pre_add->is_linked());
        expect(pre_add->operand(0u) == x);
        expect(pre_consumer->operand(1u) == pre_add);
        expect(is_int_constant(post_consumer->operand(1u), Type::of<int32_t>(), 43));
        expect(is_int_constant(then_consumer->operand(1u), Type::of<int32_t>(), 43));
        expect(entry1->terminator()->isa<BranchInst>());
        if (entry1->terminator()->isa<BranchInst>()) {
            expect(static_cast<BranchInst *>(entry1->terminator())
                       ->target_block() == then1);
        }

        // Kernel 2 checks: pre-assume and sibling arm must not leak.
        expect(arm_true_before_consumer->operand(1u) == arm_true_before);
        expect(arm_true_before->operand(0u) == x2);
        expect(is_int_constant(
            arm_true_after_consumer->operand(1u), Type::of<int32_t>(), 43));
        expect(arm_false_consumer->operand(1u) == arm_false_add);
        expect(arm_false_add->operand(0u) == x2);

        // Kernel 3 checks: branch folded to the taken arm.
        expect(entry3->terminator()->isa<BranchInst>());
        if (entry3->terminator()->isa<BranchInst>()) {
            expect(static_cast<BranchInst *>(entry3->terminator())
                       ->target_block() == then3);
        }

        // Kernel 4 checks: float operand must remain the original value.
        expect(cmp_after->is_linked());
        expect(cmp_after->operand(0u) == f);
        expect(!cmp_after->operand(0u)->isa<Constant>());
        expect(xir_verify_module(&m).succeeded());
    };

    "scalar_evolution_assume_guarded_trip_count"_test = [] {
        struct TripResult {
            SCEV::Kind kind{SCEV::Kind::UNKNOWN};
            const Value *bound{nullptr};
            const SCEV *symbolic{nullptr};
        };
        auto build = [](bool with_assume) {
            Module m;
            auto *kernel = m.create_kernel();
            auto *def = kernel->definition();
            auto *entry = kernel->create_body_block();
            auto *header = def->create_basic_block();
            auto *latch = def->create_basic_block();
            auto *exit = def->create_basic_block();
            auto *n = kernel->create_value_argument(Type::of<int32_t>());
            auto *zero = make_const_for_type(m, Type::of<int32_t>(), 0);
            auto *one = make_const_for_type(m, Type::of<int32_t>(), 1);
            XIRBuilder b;
            b.set_insertion_point(entry);
            if (with_assume) {
                auto *positive = b.call(
                    Type::of<bool>(), ArithmeticOp::BINARY_GREATER,
                    {n, zero});
                b.assume_(positive, "N > 0");
            }
            b.br(header);
            b.set_insertion_point(header);
            auto *phi = b.phi(Type::of<int32_t>());
            auto *cmp = b.call(
                Type::of<bool>(), ArithmeticOp::BINARY_LESS, {phi, n});
            b.cond_br(cmp, latch, exit);
            b.set_insertion_point(latch);
            auto *inc = b.call(
                Type::of<int32_t>(), ArithmeticOp::BINARY_ADD, {phi, one});
            b.br(header);
            b.set_insertion_point(exit);
            b.return_void();
            phi->add_incoming(zero, entry);
            phi->add_incoming(inc, latch);
            expect(xir_verify_module(&m).succeeded());

            SCEVAnalysis analysis;
            auto info = analysis.analyze(def);
            expect(info.succeeded());
            expect(info.analyzed_loop_count == 1u);
            auto trip = analysis.get_trip_count(header);
            expect(trip.is_known);
            expect(!trip.is_constant);
            expect(trip.symbolic_count != nullptr);
            return TripResult{
                .kind = trip.symbolic_count->kind(),
                .bound = n,
                .symbolic = trip.symbolic_count};
        };
        auto assumed = build(true);
        expect(assumed.kind == SCEV::Kind::UNKNOWN);
        if (assumed.kind == SCEV::Kind::UNKNOWN) {
            auto *unknown = static_cast<const SCEVUnknown *>(assumed.symbolic);
            expect(unknown->value() == assumed.bound);
        }
        auto unguarded = build(false);
        expect(unguarded.kind == SCEV::Kind::SMAX);
    };

    "integer_alignment_compound_assume_conjunction"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *x = k->create_value_argument(Type::of<uint32_t>());
        auto *n = k->create_value_argument(Type::of<uint32_t>());
        auto *flag = k->create_value_argument(Type::of<bool>());
        auto *entry = k->create_body_block();
        auto *then_block = def->create_basic_block();
        auto *else_block = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *zero = make_const_for_type(m, Type::of<uint32_t>(), 0);
        auto *mask = make_const_for_type(m, Type::of<uint32_t>(), 15);
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *masked = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND, {x, mask});
        auto *aligned = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {masked, zero});
        auto *n_positive = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_GREATER, {n, zero});
        auto *compound = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_BIT_AND,
            {aligned, n_positive});
        builder.cond_br(flag, then_block, else_block);
        builder.set_insertion_point(then_block);
        auto *before_use = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {x, zero});
        builder.assume_(compound, "((x & 15) == 0) & (n > 0)");
        auto *after_use = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {x, zero});
        builder.br(merge);
        builder.set_insertion_point(else_block);
        auto *sibling_use = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {x, zero});
        builder.br(merge);
        builder.set_insertion_point(merge);
        auto *merge_use = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {x, zero});
        builder.return_void();
        expect(xir_verify_module(&m).succeeded());

        AlignmentAnalysis analysis;
        analysis.analyze(def);
        expect(analysis.is_analyzed());
        expect(analysis.guaranteed_alignment(x, after_use, 16u) == 16u);
        expect(analysis.guaranteed_alignment(x, before_use, 16u) == 1u);
        expect(analysis.guaranteed_alignment(x, sibling_use, 16u) == 1u);
        expect(analysis.guaranteed_alignment(x, merge_use, 16u) == 1u);
    };
}

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    reg_constraint_elimination();
    return 0;
}
