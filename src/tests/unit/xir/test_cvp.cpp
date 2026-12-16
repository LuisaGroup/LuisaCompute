// Test for extended Correlated Value Propagation (CVP), range-powered
// simplifications, AssumeInst ingestion, and CVPAnalysis consumers.
// This test covers:
// - signed non-negative division/modulo strength reduction and guards for
//   negative or unknown signed dividends
// - ABS folding only when non-negative, with INT_MIN wraparound preserved
// - CLAMP/MIN/MAX/SELECT folding and derived ranges from casts, masks, MOD,
//   POPCOUNT and SELECT unions
// - AssumeInst fact ingestion in the same block and dominated blocks without
//   leaking to earlier instructions or non-dominated sibling blocks
// - floating-point signed-zero and MIN/MAX/CLAMP/ABS safety
// - CVPAnalysis nonzero/div-safe queries plus LICM and speculative_execution
//   wiring
// - PassReport extended counters

#include "ut/ut.hpp"

#include <cstdint>
#include <limits>

#include <luisa/ast/type_registry.h>
#include <luisa/core/basic_types.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/assume.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/cvp.h>
#include <luisa/xir/passes/licm.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/speculative_execution.h>
#include <luisa/xir/special_register.h>
#include <luisa/xir/verifier.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

[[nodiscard]] luisa::vector<StoreInst *> collect_stores(BasicBlock *block) noexcept {
    luisa::vector<StoreInst *> stores;
    if (block == nullptr) { return stores; }
    for (auto *inst : block->instructions()) {
        if (inst->isa<StoreInst>()) {
            stores.emplace_back(static_cast<StoreInst *>(inst));
        }
    }
    return stores;
}

[[nodiscard]] size_t count_arith_op(FunctionDefinition *def, ArithmeticOp op) noexcept {
    size_t count = 0u;
    for (auto *block : def->basic_blocks()) {
        if (block == nullptr) { continue; }
        for (auto *inst : block->instructions()) {
            if (inst->isa<ArithmeticInst>() &&
                static_cast<ArithmeticInst *>(inst)->op() == op) {
                ++count;
            }
        }
    }
    return count;
}

[[nodiscard]] bool is_bool_constant(const Value *value, bool expected) noexcept {
    if (value == nullptr || !value->isa<Constant>()) { return false; }
    auto *constant = static_cast<const Constant *>(value);
    if (constant->type() == nullptr || !constant->type()->is_bool()) {
        return false;
    }
    return constant->as<bool>() == expected;
}

[[nodiscard]] bool is_int32_constant(const Value *value, int32_t expected) noexcept {
    if (value == nullptr || !value->isa<Constant>()) { return false; }
    auto *constant = static_cast<const Constant *>(value);
    if (constant->type() == nullptr || !constant->type()->is_int32()) {
        return false;
    }
    return constant->as<int32_t>() == expected;
}

[[nodiscard]] const ArithmeticInst *as_arith(const Value *value) noexcept {
    if (value == nullptr || !value->isa<ArithmeticInst>()) { return nullptr; }
    return static_cast<const ArithmeticInst *>(value);
}

[[nodiscard]] uint64_t report_value(const PassReport &report, luisa::string_view key) noexcept {
    for (auto &&entry : report.entries()) {
        if (entry.key == key) { return entry.value; }
    }
    return ~uint64_t{0u};
}

} // namespace

void reg_cvp() {

    "cvp_signed_nonnegative_div_mod_strength_reduced"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *body = k->create_body_block();
        auto *s = k->create_value_argument(Type::of<int>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *sink = builder.alloca_local(Type::of<int>());
        auto *zero = m.create_constant_zero(Type::of<int>());
        auto *cond = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_GREATER_EQUAL, {s, zero});
        auto *if_inst = builder.if_(cond);
        auto *true_block = if_inst->create_true_block();
        auto *false_block = if_inst->create_false_block();
        auto *merge = if_inst->create_merge_block();
        builder.set_insertion_point(true_block);
        int32_t four_value = 4;
        auto *four = m.create_constant(Type::of<int>(), &four_value);
        auto *division = builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_DIV, {s, four});
        auto *mod = builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_MOD, {s, four});
        builder.store(sink, division);
        builder.store(sink, mod);
        builder.br(merge);
        builder.set_insertion_point(false_block);
        builder.br(merge);
        builder.set_insertion_point(merge);
        builder.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = cvp_pass_run_on_function(k);
        expect(info.strength_reduced_inst_count == 2u);
        expect(count_arith_op(k, ArithmeticOp::BINARY_DIV) == 0u);
        expect(count_arith_op(k, ArithmeticOp::BINARY_MOD) == 0u);
        auto stores = collect_stores(true_block);
        expect(stores.size() == 2u);
        if (stores.size() == 2u) {
            auto *shift = as_arith(stores[0]->value());
            expect(shift != nullptr);
            if (shift != nullptr) {
                expect(shift->op() == ArithmeticOp::BINARY_SHIFT_RIGHT);
                expect(shift->operand(0) == s);
                expect(is_int32_constant(shift->operand(1), 2));
            }
            auto *masked = as_arith(stores[1]->value());
            expect(masked != nullptr);
            if (masked != nullptr) {
                expect(masked->op() == ArithmeticOp::BINARY_BIT_AND);
                expect(masked->operand(0) == s);
                expect(is_int32_constant(masked->operand(1), 3));
            }
        }
        expect(xir_verify_module(&m).succeeded());

        auto second = cvp_pass_run_on_function(k);
        expect(!second.changed());
    };

    "cvp_signed_negative_and_unknown_div_mod_not_reduced"_test = [] {
        {
            Module m;
            auto *k = m.create_kernel();
            auto *body = k->create_body_block();
            auto *s = k->create_value_argument(Type::of<int>());
            XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *sink = builder.alloca_local(Type::of<int>());
            auto *zero = m.create_constant_zero(Type::of<int>());
            auto *cond = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_LESS, {s, zero});
            auto *if_inst = builder.if_(cond);
            auto *true_block = if_inst->create_true_block();
            auto *false_block = if_inst->create_false_block();
            auto *merge = if_inst->create_merge_block();
            builder.set_insertion_point(true_block);
            int32_t four_value = 4;
            auto *four = m.create_constant(Type::of<int>(), &four_value);
            auto *division = builder.call(
                Type::of<int>(), ArithmeticOp::BINARY_DIV, {s, four});
            auto *mod = builder.call(
                Type::of<int>(), ArithmeticOp::BINARY_MOD, {s, four});
            builder.store(sink, division);
            builder.store(sink, mod);
            builder.br(merge);
            builder.set_insertion_point(false_block);
            builder.br(merge);
            builder.set_insertion_point(merge);
            builder.return_void();
            expect(xir_verify_module(&m).succeeded());

            auto info = cvp_pass_run_on_function(k);
            expect(info.strength_reduced_inst_count == 0u);
            expect(count_arith_op(k, ArithmeticOp::BINARY_DIV) == 1u);
            expect(count_arith_op(k, ArithmeticOp::BINARY_MOD) == 1u);
            auto stores = collect_stores(true_block);
            expect(stores.size() == 2u);
            if (stores.size() == 2u) {
                auto *div = as_arith(stores[0]->value());
                auto *rem = as_arith(stores[1]->value());
                expect(div != nullptr && div->op() == ArithmeticOp::BINARY_DIV);
                expect(rem != nullptr && rem->op() == ArithmeticOp::BINARY_MOD);
            }
            expect(xir_verify_module(&m).succeeded());
        }
        {
            Module m;
            auto *k = m.create_kernel();
            auto *body = k->create_body_block();
            auto *s = k->create_value_argument(Type::of<int>());
            XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *sink = builder.alloca_local(Type::of<int>());
            int32_t four_value = 4;
            auto *four = m.create_constant(Type::of<int>(), &four_value);
            auto *division = builder.call(
                Type::of<int>(), ArithmeticOp::BINARY_DIV, {s, four});
            auto *mod = builder.call(
                Type::of<int>(), ArithmeticOp::BINARY_MOD, {s, four});
            builder.store(sink, division);
            builder.store(sink, mod);
            builder.return_void();
            expect(xir_verify_module(&m).succeeded());

            auto info = cvp_pass_run_on_function(k);
            expect(info.strength_reduced_inst_count == 0u);
            expect(count_arith_op(k, ArithmeticOp::BINARY_DIV) == 1u);
            expect(count_arith_op(k, ArithmeticOp::BINARY_MOD) == 1u);
            expect(xir_verify_module(&m).succeeded());
        }
    };

    "cvp_nonnegative_abs_folds_to_operand"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *body = k->create_body_block();
        auto *s = k->create_value_argument(Type::of<int>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *sink = builder.alloca_local(Type::of<int>());
        auto *zero = m.create_constant_zero(Type::of<int>());
        auto *cond = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_GREATER_EQUAL, {s, zero});
        auto *if_inst = builder.if_(cond);
        auto *true_block = if_inst->create_true_block();
        auto *false_block = if_inst->create_false_block();
        auto *merge = if_inst->create_merge_block();
        builder.set_insertion_point(true_block);
        auto *abs_value = builder.call(
            Type::of<int>(), ArithmeticOp::ABS, {s});
        builder.store(sink, abs_value);
        builder.br(merge);
        builder.set_insertion_point(false_block);
        builder.br(merge);
        builder.set_insertion_point(merge);
        builder.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = cvp_pass_run_on_function(k);
        expect(info.simplified_inst_count == 1u);
        expect(count_arith_op(k, ArithmeticOp::ABS) == 0u);
        auto stores = collect_stores(true_block);
        expect(stores.size() == 1u);
        if (stores.size() == 1u) {
            expect(stores[0]->value() == s);
        }
        expect(xir_verify_module(&m).succeeded());
        auto second = cvp_pass_run_on_function(k);
        expect(!second.changed());
    };

    "cvp_abs_with_int_min_possible_is_not_proven_nonnegative"_test = [] {
        Module m;
        auto *f = m.create_callable(Type::of<bool>());
        auto *x = f->create_value_argument(Type::of<int>());
        auto *body = f->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *zero = m.create_constant_zero(Type::of<int>());
        auto *abs_value = builder.call(
            Type::of<int>(), ArithmeticOp::ABS, {x});
        auto *ge = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_GREATER_EQUAL,
            {abs_value, zero});
        builder.return_(ge);
        expect(xir_verify_module(&m).succeeded());

        auto info = cvp_pass_run_on_function(f);
        expect(info.replaced_inst_count == 0u);
        expect(info.simplified_inst_count == 0u);
        expect(ge->is_linked());
        expect(ge->op() == ArithmeticOp::BINARY_GREATER_EQUAL);
        expect(static_cast<ReturnInst *>(body->terminator())->return_value() == ge);
        expect(xir_verify_module(&m).succeeded());
    };

    "cvp_abs_with_input_above_int_min_proves_nonnegative"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *body = k->create_body_block();
        auto *x = k->create_value_argument(Type::of<int>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *sink = builder.alloca_local(Type::of<bool>());
        int32_t minus100_value = -100;
        auto *minus100 = m.create_constant(Type::of<int>(), &minus100_value);
        auto *cond = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_GREATER_EQUAL,
            {x, minus100});
        auto *if_inst = builder.if_(cond);
        auto *true_block = if_inst->create_true_block();
        auto *false_block = if_inst->create_false_block();
        auto *merge = if_inst->create_merge_block();
        builder.set_insertion_point(true_block);
        auto *zero = m.create_constant_zero(Type::of<int>());
        auto *abs_value = builder.call(
            Type::of<int>(), ArithmeticOp::ABS, {x});
        auto *ge = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_GREATER_EQUAL,
            {abs_value, zero});
        builder.store(sink, ge);
        builder.br(merge);
        builder.set_insertion_point(false_block);
        builder.br(merge);
        builder.set_insertion_point(merge);
        builder.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = cvp_pass_run_on_function(k);
        expect(info.replaced_inst_count >= 1u);
        auto stores = collect_stores(true_block);
        expect(stores.size() == 1u);
        if (stores.size() == 1u) {
            expect(is_bool_constant(stores[0]->value(), true));
        }
        expect(xir_verify_module(&m).succeeded());
    };

    "cvp_clamp_bounds_fold_and_identity_applies"_test = [] {
        {
            Module m;
            auto *f = m.create_callable(Type::of<bool>());
            auto *x = f->create_value_argument(Type::of<int>());
            auto *body = f->create_body_block();
            XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *zero = m.create_constant_zero(Type::of<int>());
            int32_t ten_value = 10;
            auto *ten = m.create_constant(Type::of<int>(), &ten_value);
            auto *clamped = builder.call(
                Type::of<int>(), ArithmeticOp::CLAMP, {x, zero, ten});
            auto *le = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_LESS_EQUAL,
                {clamped, ten});
            auto *ge = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_GREATER_EQUAL,
                {clamped, zero});
            auto *both = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_BIT_AND, {le, ge});
            builder.return_(both);
            expect(xir_verify_module(&m).succeeded());

            auto info = cvp_pass_run_on_function(f);
            expect(info.replaced_inst_count == 2u);
            expect(is_bool_constant(both->operand(0), true));
            expect(is_bool_constant(both->operand(1), true));
            expect(xir_verify_module(&m).succeeded());
            auto second = cvp_pass_run_on_function(f);
            expect(!second.changed());
        }
        {
            Module m;
            auto *k = m.create_kernel();
            auto *body = k->create_body_block();
            auto *y = k->create_value_argument(Type::of<int>());
            XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *sink = builder.alloca_local(Type::of<int>());
            auto *zero = m.create_constant_zero(Type::of<int>());
            int32_t two_value = 2;
            int32_t five_value = 5;
            int32_t ten_value = 10;
            auto *two = m.create_constant(Type::of<int>(), &two_value);
            auto *five = m.create_constant(Type::of<int>(), &five_value);
            auto *ten = m.create_constant(Type::of<int>(), &ten_value);
            auto *before_div = builder.call(
                Type::of<int>(), ArithmeticOp::BINARY_DIV, {y, two});
            builder.store(sink, before_div);
            auto *ge0 = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_GREATER_EQUAL,
                {y, zero});
            builder.assume_(ge0);
            auto *le5 = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_LESS_EQUAL,
                {y, five});
            builder.assume_(le5);
            auto *clamped = builder.call(
                Type::of<int>(), ArithmeticOp::CLAMP, {y, zero, ten});
            builder.store(sink, clamped);
            builder.return_void();
            expect(xir_verify_module(&m).succeeded());

            auto info = cvp_pass_run_on_function(k);
            expect(info.strength_reduced_inst_count == 0u);
            expect(info.simplified_inst_count == 1u);
            auto stores = collect_stores(body);
            expect(stores.size() == 2u);
            if (stores.size() == 2u) {
                auto *div = as_arith(stores[0]->value());
                expect(div != nullptr &&
                       div->op() == ArithmeticOp::BINARY_DIV);
                expect(stores[1]->value() == y);
            }
            expect(xir_verify_module(&m).succeeded());
        }
    };

    "cvp_min_max_fold_by_ordered_ranges"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *body = k->create_body_block();
        auto *x = k->create_value_argument(Type::of<int>());
        auto *y = k->create_value_argument(Type::of<int>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *sink = builder.alloca_local(Type::of<int>());
        int32_t five_value = 5;
        int32_t ten_value = 10;
        auto *five = m.create_constant(Type::of<int>(), &five_value);
        auto *ten = m.create_constant(Type::of<int>(), &ten_value);
        auto *x_le5 = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS_EQUAL, {x, five});
        builder.assume_(x_le5);
        auto *y_ge10 = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_GREATER_EQUAL, {y, ten});
        builder.assume_(y_ge10);
        auto *min_value = builder.call(
            Type::of<int>(), ArithmeticOp::MIN, {x, y});
        auto *max_value = builder.call(
            Type::of<int>(), ArithmeticOp::MAX, {x, y});
        builder.store(sink, min_value);
        builder.store(sink, max_value);
        builder.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = cvp_pass_run_on_function(k);
        expect(info.simplified_inst_count == 2u);
        expect(count_arith_op(k, ArithmeticOp::MIN) == 0u);
        expect(count_arith_op(k, ArithmeticOp::MAX) == 0u);
        auto stores = collect_stores(body);
        expect(stores.size() == 2u);
        if (stores.size() == 2u) {
            expect(stores[0]->value() == x);
            expect(stores[1]->value() == y);
        }
        expect(xir_verify_module(&m).succeeded());
    };

    "cvp_derived_ranges_cast_mask_mod_popcount"_test = [] {
        // uint8 -> uint32 cast is below 256.
        {
            Module m;
            auto *f = m.create_callable(Type::of<bool>());
            auto *u8 = f->create_value_argument(Type::of<uint8_t>());
            auto *body = f->create_body_block();
            XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *cast_inst = builder.static_cast_(Type::of<uint32_t>(), u8);
            expect(cast_inst->isa<CastInst>());
            auto *cast = static_cast<CastInst *>(cast_inst);
            uint32_t limit_value = 256u;
            auto *limit = m.create_constant(Type::of<uint32_t>(), &limit_value);
            auto *lt = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_LESS, {cast, limit});
            builder.return_(lt);
            expect(xir_verify_module(&m).succeeded());

            auto info = cvp_pass_run_on_function(f);
            expect(info.replaced_inst_count >= 1u);
            expect(is_bool_constant(
                static_cast<ReturnInst *>(body->terminator())->return_value(),
                true));
            expect(xir_verify_module(&m).succeeded());
        }
        // x & 7 stays in [0, 7].
        {
            Module m;
            auto *f = m.create_callable(Type::of<bool>());
            auto *x = f->create_value_argument(Type::of<int>());
            auto *body = f->create_body_block();
            XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *zero = m.create_constant_zero(Type::of<int>());
            int32_t mask_value = 7;
            auto *mask = m.create_constant(Type::of<int>(), &mask_value);
            auto *masked = builder.call(
                Type::of<int>(), ArithmeticOp::BINARY_BIT_AND, {x, mask});
            auto *ge = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_GREATER_EQUAL,
                {masked, zero});
            auto *le = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_LESS_EQUAL,
                {masked, mask});
            auto *both = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_BIT_AND, {ge, le});
            builder.return_(both);
            expect(xir_verify_module(&m).succeeded());

            auto info = cvp_pass_run_on_function(f);
            expect(info.replaced_inst_count == 2u);
            expect(is_bool_constant(both->operand(0), true));
            expect(is_bool_constant(both->operand(1), true));
            expect(xir_verify_module(&m).succeeded());
        }
        // Unsigned u % 5 is below 5.
        {
            Module m;
            auto *f = m.create_callable(Type::of<bool>());
            auto *x = f->create_value_argument(Type::of<uint32_t>());
            auto *body = f->create_body_block();
            XIRBuilder builder;
            builder.set_insertion_point(body);
            uint32_t divisor_value = 5u;
            auto *divisor = m.create_constant(
                Type::of<uint32_t>(), &divisor_value);
            auto *remainder = builder.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_MOD,
                {x, divisor});
            auto *lt = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                {remainder, divisor});
            builder.return_(lt);
            expect(xir_verify_module(&m).succeeded());

            auto info = cvp_pass_run_on_function(f);
            expect(info.replaced_inst_count >= 1u);
            expect(is_bool_constant(
                static_cast<ReturnInst *>(body->terminator())->return_value(),
                true));
            expect(xir_verify_module(&m).succeeded());
        }
        // popcount(u32) <= 32.
        {
            Module m;
            auto *f = m.create_callable(Type::of<bool>());
            auto *x = f->create_value_argument(Type::of<uint32_t>());
            auto *body = f->create_body_block();
            XIRBuilder builder;
            builder.set_insertion_point(body);
            uint32_t bound_value = 32u;
            auto *bound = m.create_constant(
                Type::of<uint32_t>(), &bound_value);
            auto *count = builder.call(
                Type::of<uint32_t>(), ArithmeticOp::POPCOUNT, {x});
            auto *le = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_LESS_EQUAL,
                {count, bound});
            builder.return_(le);
            expect(xir_verify_module(&m).succeeded());

            auto info = cvp_pass_run_on_function(f);
            expect(info.replaced_inst_count >= 1u);
            expect(is_bool_constant(
                static_cast<ReturnInst *>(body->terminator())->return_value(),
                true));
            expect(xir_verify_module(&m).succeeded());
        }
    };

    "cvp_select_range_union_and_constant_cond"_test = [] {
        // Range union of the two arms.
        {
            Module m;
            auto *f = m.create_callable(Type::of<bool>());
            auto *x = f->create_value_argument(Type::of<int>());
            auto *y = f->create_value_argument(Type::of<int>());
            auto *cond_arg = f->create_value_argument(Type::of<bool>());
            auto *body = f->create_body_block();
            XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *zero = m.create_constant_zero(Type::of<int>());
            int32_t ten_value = 10;
            int32_t twenty_value = 20;
            int32_t thirty_value = 30;
            auto *ten = m.create_constant(Type::of<int>(), &ten_value);
            auto *twenty = m.create_constant(Type::of<int>(), &twenty_value);
            auto *thirty = m.create_constant(Type::of<int>(), &thirty_value);
            auto *x_ge0 = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_GREATER_EQUAL,
                {x, zero});
            builder.assume_(x_ge0);
            auto *x_le10 = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_LESS_EQUAL,
                {x, ten});
            builder.assume_(x_le10);
            auto *y_ge20 = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_GREATER_EQUAL,
                {y, twenty});
            builder.assume_(y_ge20);
            auto *y_le30 = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_LESS_EQUAL,
                {y, thirty});
            builder.assume_(y_le30);
            auto *selected = builder.call(
                Type::of<int>(), ArithmeticOp::SELECT,
                {x, y, cond_arg});
            auto *le = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_LESS_EQUAL,
                {selected, thirty});
            builder.return_(le);
            expect(xir_verify_module(&m).succeeded());

            auto info = cvp_pass_run_on_function(f);
            expect(info.replaced_inst_count >= 1u);
            expect(is_bool_constant(
                static_cast<ReturnInst *>(body->terminator())->return_value(),
                true));
            expect(xir_verify_module(&m).succeeded());
        }
        // Constant condition folds SELECT.
        {
            Module m;
            auto *f = m.create_callable(Type::of<int>());
            auto *x = f->create_value_argument(Type::of<int>());
            auto *body = f->create_body_block();
            XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *zero = m.create_constant_zero(Type::of<int>());
            int32_t false_value = 11;
            int32_t true_value = 22;
            auto *false_const = m.create_constant(
                Type::of<int>(), &false_value);
            auto *true_const = m.create_constant(
                Type::of<int>(), &true_value);
            auto *cond = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_GREATER_EQUAL,
                {x, zero});
            builder.assume_(cond);
            auto *selected = builder.call(
                Type::of<int>(), ArithmeticOp::SELECT,
                {false_const, true_const, cond});
            builder.return_(selected);
            expect(xir_verify_module(&m).succeeded());

            auto info = cvp_pass_run_on_function(f);
            expect(info.simplified_inst_count == 1u);
            expect(static_cast<ReturnInst *>(body->terminator())->return_value() ==
                   true_const);
            expect(xir_verify_module(&m).succeeded());
        }
    };

    "cvp_assume_ingestion_and_no_leak"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *entry = k->create_body_block();
        auto *left = def->create_basic_block();
        auto *left_child = def->create_basic_block();
        auto *right = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *x = k->create_value_argument(Type::of<int>());
        auto *cond_arg = k->create_value_argument(Type::of<bool>());
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *sink = builder.alloca_local(Type::of<int>());
        int32_t eight_value = 8;
        auto *eight = m.create_constant(Type::of<int>(), &eight_value);
        auto *zero = m.create_constant_zero(Type::of<int>());
        builder.cond_br(cond_arg, left, right);
        builder.set_insertion_point(left);
        auto *before_div = builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_DIV, {x, eight});
        builder.store(sink, before_div);
        auto *nonnegative = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_GREATER_EQUAL,
            {x, zero});
        builder.assume_(nonnegative);
        auto *after_div = builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_DIV, {x, eight});
        builder.store(sink, after_div);
        builder.br(left_child);
        builder.set_insertion_point(left_child);
        auto *abs_value = builder.call(
            Type::of<int>(), ArithmeticOp::ABS, {x});
        builder.store(sink, abs_value);
        builder.br(merge);
        builder.set_insertion_point(right);
        auto *right_div = builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_DIV, {x, eight});
        builder.store(sink, right_div);
        builder.br(merge);
        builder.set_insertion_point(merge);
        builder.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = cvp_pass_run_on_function(k);
        expect(info.strength_reduced_inst_count == 1u);
        expect(info.simplified_inst_count == 1u);
        auto left_stores = collect_stores(left);
        expect(left_stores.size() == 2u);
        if (left_stores.size() == 2u) {
            auto *before = as_arith(left_stores[0]->value());
            expect(before != nullptr &&
                   before->op() == ArithmeticOp::BINARY_DIV);
            auto *after = as_arith(left_stores[1]->value());
            expect(after != nullptr &&
                   after->op() == ArithmeticOp::BINARY_SHIFT_RIGHT);
            if (after != nullptr) {
                expect(after->operand(0) == x);
                expect(is_int32_constant(after->operand(1), 3));
            }
        }
        auto child_stores = collect_stores(left_child);
        expect(child_stores.size() == 1u);
        if (child_stores.size() == 1u) {
            expect(child_stores[0]->value() == x);
        }
        auto right_stores = collect_stores(right);
        expect(right_stores.size() == 1u);
        if (right_stores.size() == 1u) {
            auto *div = as_arith(right_stores[0]->value());
            expect(div != nullptr &&
                   div->op() == ArithmeticOp::BINARY_DIV);
        }
        expect(xir_verify_module(&m).succeeded());
        auto second = cvp_pass_run_on_function(k);
        expect(!second.changed());
    };

    "cvp_floating_point_signed_zero_and_ops_preserved"_test = [] {
        Module m;
        auto *f = m.create_callable(Type::of<float>());
        auto *x = f->create_value_argument(Type::of<float>());
        auto *body = f->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *zero = m.create_constant_zero(Type::of<float>());
        auto *one = m.create_constant_one(Type::of<float>());
        float two_value = 2.0f;
        auto *two = m.create_constant(Type::of<float>(), &two_value);
        auto *negated = builder.call(
            Type::of<float>(), ArithmeticOp::UNARY_MINUS, {x});
        auto *eq = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {negated, zero});
        auto *if_inst = builder.if_(eq);
        auto *true_block = if_inst->create_true_block();
        auto *false_block = if_inst->create_false_block();
        auto *merge = if_inst->create_merge_block();
        builder.set_insertion_point(true_block);
        auto *division = builder.call(
            Type::of<float>(), ArithmeticOp::BINARY_DIV, {one, negated});
        auto *fdiv2 = builder.call(
            Type::of<float>(), ArithmeticOp::BINARY_DIV, {negated, two});
        auto *abs_value = builder.call(
            Type::of<float>(), ArithmeticOp::ABS, {negated});
        auto *min_value = builder.call(
            Type::of<float>(), ArithmeticOp::MIN, {negated, zero});
        auto *max_value = builder.call(
            Type::of<float>(), ArithmeticOp::MAX, {negated, zero});
        auto *clamp_value = builder.call(
            Type::of<float>(), ArithmeticOp::CLAMP,
            {negated, zero, one});
        auto *sink = builder.alloca_local(Type::of<float>());
        builder.store(sink, division);
        builder.store(sink, fdiv2);
        builder.store(sink, abs_value);
        builder.store(sink, min_value);
        builder.store(sink, max_value);
        builder.store(sink, clamp_value);
        builder.br(merge);
        builder.set_insertion_point(false_block);
        builder.br(merge);
        builder.set_insertion_point(merge);
        builder.return_(zero);
        expect(xir_verify_module(&m).succeeded());

        auto info = cvp_pass_run_on_function(f);
        expect(info.replaced_inst_count == 0u);
        expect(info.strength_reduced_inst_count == 0u);
        expect(info.simplified_inst_count == 0u);
        expect(division->operand(1) == negated);
        expect(abs_value->is_linked());
        expect(min_value->is_linked());
        expect(max_value->is_linked());
        expect(clamp_value->is_linked());
        auto stores = collect_stores(true_block);
        expect(stores.size() == 6u);
        if (stores.size() == 6u) {
            expect(stores[0]->value() == division);
            expect(stores[1]->value() == fdiv2);
            expect(stores[2]->value() == abs_value);
            expect(stores[3]->value() == min_value);
            expect(stores[4]->value() == max_value);
            expect(stores[5]->value() == clamp_value);
        }
        expect(xir_verify_module(&m).succeeded());
    };

    "cvp_report_includes_extended_counters"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *body = k->create_body_block();
        auto *s = k->create_value_argument(Type::of<int>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *sink = builder.alloca_local(Type::of<int>());
        auto *zero = m.create_constant_zero(Type::of<int>());
        auto *nonnegative = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_GREATER_EQUAL, {s, zero});
        builder.assume_(nonnegative);
        int32_t four_value = 4;
        auto *four = m.create_constant(Type::of<int>(), &four_value);
        auto *division = builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_DIV, {s, four});
        auto *abs_value = builder.call(
            Type::of<int>(), ArithmeticOp::ABS, {s});
        builder.store(sink, division);
        builder.store(sink, abs_value);
        builder.return_void();
        expect(xir_verify_module(&m).succeeded());

        PassReport report;
        auto info = cvp_pass_run_on_module(&m, &report);
        expect(info.strength_reduced_inst_count == 1u);
        expect(info.simplified_inst_count == 1u);
        expect(report_value(report, "replaced_inst") ==
               info.replaced_inst_count);
        expect(report_value(report, "strength_reduced_inst") == 1u);
        expect(report_value(report, "simplified_inst") == 1u);
        expect(xir_verify_module(&m).succeeded());
    };

    "cvp_analysis_nonzero_and_safe_div_queries"_test = [] {
        // Unsigned b != 0 edge.
        {
            Module m;
            auto *f = m.create_callable(Type::of<void>());
            auto *lhs = f->create_value_argument(Type::of<uint32_t>());
            auto *rhs = f->create_value_argument(Type::of<uint32_t>());
            auto *entry = f->create_body_block();
            auto *then_block = f->create_basic_block();
            auto *else_block = f->create_basic_block();
            XIRBuilder builder;
            builder.set_insertion_point(entry);
            auto *zero = m.create_constant_zero(Type::of<uint32_t>());
            auto *neq = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_NOT_EQUAL,
                {rhs, zero});
            builder.cond_br(neq, then_block, else_block);
            builder.set_insertion_point(then_block);
            builder.return_void();
            builder.set_insertion_point(else_block);
            builder.return_void();
            expect(xir_verify_module(&m).succeeded());

            CVPAnalysis analysis;
            analysis.analyze(f);
            expect(analysis.is_proven_nonzero(rhs, then_block));
            expect(!analysis.is_proven_nonzero(rhs, else_block));
            expect(analysis.is_safe_integer_div_or_mod(lhs, rhs, then_block));
            expect(!analysis.is_safe_integer_div_or_mod(lhs, rhs, else_block));
            // Instruction query before any dominating fact.
            expect(!analysis.is_proven_nonzero(rhs, neq));
            expect(!analysis.is_safe_integer_div_or_mod(lhs, rhs, neq));
            uint32_t five_value = 5u;
            auto *five = m.create_constant(Type::of<uint32_t>(), &five_value);
            expect(analysis.is_proven_nonzero(five, entry));
            expect(!analysis.is_proven_nonzero(zero, entry));
        }
        // Signed b > 0 edge.
        {
            Module m;
            auto *f = m.create_callable(Type::of<void>());
            auto *lhs = f->create_value_argument(Type::of<int>());
            auto *rhs = f->create_value_argument(Type::of<int>());
            auto *entry = f->create_body_block();
            auto *then_block = f->create_basic_block();
            auto *else_block = f->create_basic_block();
            XIRBuilder builder;
            builder.set_insertion_point(entry);
            auto *zero = m.create_constant_zero(Type::of<int>());
            auto *gt = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_GREATER,
                {rhs, zero});
            builder.cond_br(gt, then_block, else_block);
            builder.set_insertion_point(then_block);
            builder.return_void();
            builder.set_insertion_point(else_block);
            builder.return_void();
            expect(xir_verify_module(&m).succeeded());

            CVPAnalysis analysis;
            analysis.analyze(f);
            expect(analysis.is_proven_nonzero(rhs, then_block));
            expect(analysis.is_safe_integer_div_or_mod(lhs, rhs, then_block));
            expect(!analysis.is_safe_integer_div_or_mod(lhs, rhs, else_block));
        }
        // Signed b != 0 with unknown lhs can hit INT_MIN / -1: rejected.
        {
            Module m;
            auto *f = m.create_callable(Type::of<void>());
            auto *lhs = f->create_value_argument(Type::of<int>());
            auto *rhs = f->create_value_argument(Type::of<int>());
            auto *entry = f->create_body_block();
            auto *then_block = f->create_basic_block();
            auto *else_block = f->create_basic_block();
            XIRBuilder builder;
            builder.set_insertion_point(entry);
            auto *zero = m.create_constant_zero(Type::of<int>());
            auto *neq = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_NOT_EQUAL,
                {rhs, zero});
            builder.cond_br(neq, then_block, else_block);
            builder.set_insertion_point(then_block);
            builder.return_void();
            builder.set_insertion_point(else_block);
            builder.return_void();
            expect(xir_verify_module(&m).succeeded());

            CVPAnalysis analysis;
            analysis.analyze(f);
            expect(analysis.is_proven_nonzero(rhs, then_block));
            expect(!analysis.is_safe_integer_div_or_mod(lhs, rhs, then_block));
        }
        // Signed b != 0 && b != -1 excludes both 0 and -1: accepted.
        {
            Module m;
            auto *f = m.create_callable(Type::of<void>());
            auto *lhs = f->create_value_argument(Type::of<int>());
            auto *rhs = f->create_value_argument(Type::of<int>());
            auto *entry = f->create_body_block();
            auto *then_block = f->create_basic_block();
            auto *else_block = f->create_basic_block();
            XIRBuilder builder;
            builder.set_insertion_point(entry);
            auto *zero = m.create_constant_zero(Type::of<int>());
            int32_t minus_one_value = -1;
            auto *minus_one = m.create_constant(
                Type::of<int>(), &minus_one_value);
            auto *neq_zero = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_NOT_EQUAL,
                {rhs, zero});
            auto *neq_minus_one = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_NOT_EQUAL,
                {rhs, minus_one});
            auto *both = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_BIT_AND,
                {neq_zero, neq_minus_one});
            builder.cond_br(both, then_block, else_block);
            builder.set_insertion_point(then_block);
            builder.return_void();
            builder.set_insertion_point(else_block);
            builder.return_void();
            expect(xir_verify_module(&m).succeeded());

            CVPAnalysis analysis;
            analysis.analyze(f);
            expect(analysis.is_proven_nonzero(rhs, then_block));
            expect(analysis.is_safe_integer_div_or_mod(lhs, rhs, then_block));
        }
        // Signed b != 0 with lhs > INT_MIN: accepted; instruction ordering
        // before the assumes is not affected.
        {
            Module m;
            auto *f = m.create_callable(Type::of<void>());
            auto *lhs = f->create_value_argument(Type::of<int>());
            auto *rhs = f->create_value_argument(Type::of<int>());
            auto *entry = f->create_body_block();
            XIRBuilder builder;
            builder.set_insertion_point(entry);
            auto *zero = m.create_constant_zero(Type::of<int>());
            int32_t int_min_value = std::numeric_limits<int32_t>::min();
            auto *int_min = m.create_constant(
                Type::of<int>(), &int_min_value);
            auto *lhs_gt = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_GREATER,
                {lhs, int_min});
            auto *neq_zero = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_NOT_EQUAL,
                {rhs, zero});
            builder.assume_(neq_zero);
            builder.assume_(lhs_gt);
            builder.return_void();
            expect(xir_verify_module(&m).succeeded());

            CVPAnalysis analysis;
            analysis.analyze(f);
            expect(analysis.is_proven_nonzero(rhs, entry));
            expect(analysis.is_safe_integer_div_or_mod(lhs, rhs, entry));
            expect(!analysis.is_safe_integer_div_or_mod(lhs, rhs, neq_zero));
            expect(!analysis.is_proven_nonzero(rhs, neq_zero));
        }
    };

    "cvp_analysis_wires_into_licm_and_speculative_execution"_test = [] {
        // LICM: loop-invariant division hoists when assume(d > 0) dominates
        // the preheader, and stays in place without the proof.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *def = k->definition();
            auto *entry = k->create_body_block();
            auto *header = def->create_basic_block();
            auto *body = def->create_basic_block();
            auto *exit = def->create_basic_block();
            auto *cond = k->create_value_argument(Type::of<bool>());
            auto *a = k->create_value_argument(Type::of<int>());
            auto *d = k->create_value_argument(Type::of<int>());
            XIRBuilder builder;
            builder.set_insertion_point(entry);
            auto *zero = m.create_constant_zero(Type::of<int>());
            auto *d_positive = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_GREATER, {d, zero});
            builder.assume_(d_positive);
            builder.br(header);
            builder.set_insertion_point(header);
            builder.cond_br(cond, body, exit);
            builder.set_insertion_point(body);
            auto *division = builder.call(
                Type::of<int>(), ArithmeticOp::BINARY_DIV, {a, d});
            builder.br(header);
            builder.set_insertion_point(exit);
            builder.return_void();
            expect(xir_verify_module(&m).succeeded());

            auto info = licm_pass_run_on_function(k);
            expect(info.hoisted_plain_cfg_count == 1u);
            expect(division->parent_block() == entry);
            expect(xir_verify_module(&m).succeeded());
        }
        {
            Module m;
            auto *k = m.create_kernel();
            auto *def = k->definition();
            auto *entry = k->create_body_block();
            auto *header = def->create_basic_block();
            auto *body = def->create_basic_block();
            auto *exit = def->create_basic_block();
            auto *cond = k->create_value_argument(Type::of<bool>());
            auto *a = k->create_value_argument(Type::of<int>());
            auto *d = k->create_value_argument(Type::of<int>());
            XIRBuilder builder;
            builder.set_insertion_point(entry);
            builder.br(header);
            builder.set_insertion_point(header);
            builder.cond_br(cond, body, exit);
            builder.set_insertion_point(body);
            auto *division = builder.call(
                Type::of<int>(), ArithmeticOp::BINARY_DIV, {a, d});
            builder.br(header);
            builder.set_insertion_point(exit);
            builder.return_void();
            expect(xir_verify_module(&m).succeeded());

            auto info = licm_pass_run_on_function(k);
            expect(info.hoisted_count == 0u);
            expect(division->parent_block() == body);
            expect(xir_verify_module(&m).succeeded());
        }
        // Speculative execution: integer division is speculated into the
        // divergent branch header only when the header assume proves it safe.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *entry = k->create_body_block();
            auto *then_block = k->create_basic_block();
            auto *merge = k->create_basic_block();
            auto *a = k->create_value_argument(Type::of<int>());
            auto *d = k->create_value_argument(Type::of<int>());
            XIRBuilder builder;
            builder.set_insertion_point(entry);
            auto *zero = m.create_constant_zero(Type::of<int>());
            auto *d_positive = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_GREATER, {d, zero});
            builder.assume_(d_positive);
            auto *lane = m.create_special_register(
                DerivedSpecialRegisterTag::WARP_LANE_ID);
            auto *lane_zero = m.create_constant_zero(Type::of<uint32_t>());
            auto *divergent = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
                {lane, lane_zero});
            builder.cond_br(divergent, then_block, merge);
            builder.set_insertion_point(then_block);
            auto *division = builder.call(
                Type::of<int>(), ArithmeticOp::BINARY_DIV, {a, d});
            builder.br(merge);
            builder.set_insertion_point(merge);
            builder.phi(Type::of<int>(), {{zero, entry}, {division, then_block}});
            builder.return_void();
            expect(xir_verify_module(&m).succeeded());

            auto info = speculative_execution_pass_run_on_function(k);
            expect(info.hoisted_inst_count == 1u);
            expect(info.simplified_branch_count == 1u);
            expect(division->parent_block() == entry);
            expect(xir_verify_module(&m).succeeded());
        }
        {
            Module m;
            auto *k = m.create_kernel();
            auto *entry = k->create_body_block();
            auto *then_block = k->create_basic_block();
            auto *merge = k->create_basic_block();
            auto *a = k->create_value_argument(Type::of<int>());
            auto *d = k->create_value_argument(Type::of<int>());
            XIRBuilder builder;
            builder.set_insertion_point(entry);
            auto *zero = m.create_constant_zero(Type::of<int>());
            auto *lane = m.create_special_register(
                DerivedSpecialRegisterTag::WARP_LANE_ID);
            auto *lane_zero = m.create_constant_zero(Type::of<uint32_t>());
            auto *divergent = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
                {lane, lane_zero});
            builder.cond_br(divergent, then_block, merge);
            builder.set_insertion_point(then_block);
            auto *division = builder.call(
                Type::of<int>(), ArithmeticOp::BINARY_DIV, {a, d});
            builder.br(merge);
            builder.set_insertion_point(merge);
            builder.phi(Type::of<int>(), {{zero, entry}, {division, then_block}});
            builder.return_void();
            expect(xir_verify_module(&m).succeeded());

            auto info = speculative_execution_pass_run_on_function(k);
            expect(info.hoisted_inst_count == 0u);
            expect(division->parent_block() == then_block);
            expect(xir_verify_module(&m).succeeded());
        }
    };
}

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    reg_cvp();
    return 0;
}
