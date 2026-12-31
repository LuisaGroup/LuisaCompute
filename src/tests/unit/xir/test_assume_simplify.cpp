// Test for the XIR assume_simplify pass and ephemeral value hygiene.
// This test covers:
// - conjunction decomposition (nested) and dead ephemeral operand cleanup
// - trivial assume(true) removal and default preservation of assume(false)
// - duplicate removal across domination and same-block, without sibling leaks
// - opt-in assume(false) folding to UnreachableInst with PHI edge cleanup
// - opt-in strip_assumes erasing ephemeral pure chains while preserving live
//   and side-effecting instructions
// - coroutine safety (strip/fold are no-ops in coroutine functions)
// - structured CFG block-local decomposition/redundancy handling
// - inst_combine FMA contraction with an AssumeInst user and follow-up strip

#include "ut/ut.hpp"

#include <cstdint>

#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/assume.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/unreachable.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/assume_simplify.h>
#include <luisa/xir/passes/inst_combine.h>
#include <luisa/xir/verifier.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

[[nodiscard]] luisa::vector<AssumeInst *> collect_assumes(FunctionDefinition *def) noexcept {
    luisa::vector<AssumeInst *> assumes;
    for (auto *block : def->basic_blocks()) {
        if (block == nullptr) { continue; }
        for (auto *inst : block->instructions()) {
            if (inst->isa<AssumeInst>()) {
                assumes.emplace_back(static_cast<AssumeInst *>(inst));
            }
        }
    }
    return assumes;
}

[[nodiscard]] size_t count_assumes_in_block(BasicBlock *block) noexcept {
    size_t count = 0u;
    if (block == nullptr) { return count; }
    for (auto *inst : block->instructions()) {
        if (inst->isa<AssumeInst>()) { ++count; }
    }
    return count;
}

[[nodiscard]] size_t count_instructions_in_block(BasicBlock *block) noexcept {
    size_t count = 0u;
    if (block == nullptr) { return count; }
    for (auto *inst : block->instructions()) {
        (void)inst;
        ++count;
    }
    return count;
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

} // namespace

void reg_assume_simplify() {

    "assume_simplify_splits_nested_conjunctions"_test = [] {
        Module m;
        auto *f = m.create_callable(Type::of<void>());
        auto *a = f->create_value_argument(Type::of<bool>());
        auto *b = f->create_value_argument(Type::of<bool>());
        auto *c = f->create_value_argument(Type::of<bool>());
        auto *body = f->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *and1 = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_BIT_AND, {a, b});
        auto *and2 = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_BIT_AND, {and1, c});
        builder.assume_(and2, "conj");
        builder.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = assume_simplify_pass_run_on_function(f);
        expect(info.decomposed_assume_count == 1u);
        expect(info.removed_ephemeral_inst_count == 2u);
        auto assumes = collect_assumes(f);
        expect(assumes.size() == 3u);
        if (assumes.size() == 3u) {
            expect(assumes[0]->condition() == a);
            expect(assumes[1]->condition() == b);
            expect(assumes[2]->condition() == c);
            expect(assumes[0]->message() == "conj");
            expect(assumes[1]->message() == "conj");
            expect(assumes[2]->message() == "conj");
        }
        expect(xir_verify_module(&m).succeeded());

        auto second = assume_simplify_pass_run_on_function(f);
        expect(!second.changed());
    };

    "assume_simplify_removes_true_and_keeps_false_by_default"_test = [] {
        Module m;
        auto *f = m.create_callable(Type::of<void>());
        auto *body = f->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *true_const = m.create_constant_one(Type::of<bool>());
        builder.assume_(true_const);
        auto *false_const = m.create_constant_zero(Type::of<bool>());
        builder.assume_(false_const);
        builder.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = assume_simplify_pass_run_on_function(f);
        expect(info.removed_trivial_assume_count == 1u);
        expect(info.folded_unreachable_count == 0u);
        auto assumes = collect_assumes(f);
        expect(assumes.size() == 1u);
        if (assumes.size() == 1u) {
            expect(is_bool_constant(assumes[0]->condition(), false));
        }
        expect(xir_verify_module(&m).succeeded());
    };

    "assume_simplify_removes_dominated_duplicates_not_siblings"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *entry = k->create_body_block();
        auto *left = def->create_basic_block();
        auto *left_child = def->create_basic_block();
        auto *right = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *a = k->create_value_argument(Type::of<bool>());
        auto *cond = k->create_value_argument(Type::of<bool>());
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        builder.cond_br(cond, left, right);
        builder.set_insertion_point(left);
        builder.assume_(a);
        builder.assume_(a);
        builder.br(left_child);
        builder.set_insertion_point(left_child);
        builder.assume_(a);
        builder.br(merge);
        builder.set_insertion_point(right);
        builder.assume_(a);
        builder.br(merge);
        builder.set_insertion_point(merge);
        builder.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = assume_simplify_pass_run_on_function(k);
        expect(info.removed_redundant_assume_count == 2u);
        expect(count_assumes_in_block(left) == 1u);
        expect(count_assumes_in_block(left_child) == 0u);
        expect(count_assumes_in_block(right) == 1u);
        expect(count_assumes_in_block(entry) == 0u);
        auto assumes = collect_assumes(k);
        expect(assumes.size() == 2u);
        expect(xir_verify_module(&m).succeeded());

        auto second = assume_simplify_pass_run_on_function(k);
        expect(!second.changed());
    };

    "assume_simplify_folds_false_to_unreachable_when_enabled"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *entry = k->create_body_block();
        auto *true_block = def->create_basic_block();
        auto *false_block = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        builder.cond_br(cond, true_block, false_block);
        builder.set_insertion_point(true_block);
        auto *false_const = m.create_constant_zero(Type::of<bool>());
        builder.assume_(false_const);
        auto *one = m.create_constant_one(Type::of<int>());
        auto *dead = builder.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {one, one});
        builder.br(merge);
        builder.set_insertion_point(false_block);
        builder.br(merge);
        builder.set_insertion_point(merge);
        auto *zero = m.create_constant_zero(Type::of<int>());
        auto *phi = builder.phi(Type::of<int>(), {{dead, true_block}, {zero, false_block}});
        builder.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto default_info = assume_simplify_pass_run_on_function(k);
        expect(default_info.folded_unreachable_count == 0u);
        expect(collect_assumes(k).size() == 1u);
        expect(!true_block->terminator()->isa<UnreachableInst>());
        expect(phi->incoming_count() == 2u);

        AssumeSimplifyOptions options{};
        options.fold_assume_false_to_unreachable = true;
        auto info = assume_simplify_pass_run_on_function(k, options);
        expect(info.folded_unreachable_count == 1u);
        expect(collect_assumes(k).empty());
        expect(true_block->terminator()->isa<UnreachableInst>());
        expect(count_instructions_in_block(true_block) == 1u);
        expect(phi->incoming_count() == 1u);
        if (phi->incoming_count() == 1u) {
            expect(phi->incoming(0u).block == false_block);
        }
        expect(xir_verify_module(&m).succeeded());

        auto second = assume_simplify_pass_run_on_function(k, options);
        expect(!second.changed());
    };

    "assume_simplify_strip_cleans_ephemeral_chain_keeps_live"_test = [] {
        Module m;
        auto *f = m.create_callable(Type::of<bool>());
        auto *x = f->create_value_argument(Type::of<int>());
        auto *y = f->create_value_argument(Type::of<int>());
        auto *body = f->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *cmp = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {x, y});
        auto *inverted = builder.call(
            Type::of<bool>(), ArithmeticOp::UNARY_BIT_NOT, {cmp});
        builder.assume_(inverted);
        auto *live = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_GREATER, {y, x});
        auto *local = builder.alloca_local(Type::of<int>());
        auto *one = m.create_constant_one(Type::of<int>());
        auto *store = builder.store(local, one);
        builder.return_(live);
        expect(xir_verify_module(&m).succeeded());

        AssumeSimplifyOptions options{};
        options.strip_assumes = true;
        auto info = assume_simplify_pass_run_on_function(f, options);
        expect(info.stripped_assume_count == 1u);
        expect(info.removed_ephemeral_inst_count == 2u);
        expect(collect_assumes(f).empty());
        expect(count_arith_op(f, ArithmeticOp::BINARY_LESS) == 0u);
        expect(count_arith_op(f, ArithmeticOp::UNARY_BIT_NOT) == 0u);
        expect(live->is_linked());
        expect(live->parent_block() == body);
        expect(store->is_linked());
        expect(static_cast<ReturnInst *>(body->terminator())->return_value() == live);
        expect(xir_verify_module(&m).succeeded());

        auto second = assume_simplify_pass_run_on_function(f, options);
        expect(!second.changed());
    };

    "assume_simplify_coroutine_preserves_assumes"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *body = k->create_body_block();
        auto *a = k->create_value_argument(Type::of<bool>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        builder.assume_(a);
        auto *false_const = m.create_constant_zero(Type::of<bool>());
        builder.assume_(false_const);
        builder.coro_suspend(1u, "suspend", nullptr);
        expect(xir_verify_module(&m).succeeded());

        AssumeSimplifyOptions options{};
        options.fold_assume_false_to_unreachable = true;
        options.strip_assumes = true;
        auto info = assume_simplify_pass_run_on_function(k, options);
        expect(!info.changed());
        expect(info.folded_unreachable_count == 0u);
        expect(info.stripped_assume_count == 0u);
        expect(collect_assumes(k).size() == 2u);
        expect(body->terminator()->isa<CoroSuspendInst>());
        expect(xir_verify_module(&m).succeeded());
    };

    "assume_simplify_structured_cfg_block_local_ops"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *body = k->create_body_block();
        auto *a = k->create_value_argument(Type::of<bool>());
        auto *b_arg = k->create_value_argument(Type::of<bool>());
        auto *cond = k->create_value_argument(Type::of<bool>());
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *if_inst = builder.if_(cond);
        auto *true_block = if_inst->create_true_block();
        auto *false_block = if_inst->create_false_block();
        auto *merge = if_inst->create_merge_block();
        builder.set_insertion_point(true_block);
        builder.assume_(a);
        auto *conj = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_BIT_AND, {a, b_arg});
        builder.assume_(conj);
        auto *true_const = m.create_constant_one(Type::of<bool>());
        builder.assume_(true_const);
        builder.br(merge);
        builder.set_insertion_point(false_block);
        builder.br(merge);
        builder.set_insertion_point(merge);
        builder.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = assume_simplify_pass_run_on_function(k);
        expect(info.decomposed_assume_count == 1u);
        expect(info.removed_trivial_assume_count == 1u);
        expect(info.removed_redundant_assume_count == 1u);
        expect(info.removed_ephemeral_inst_count == 1u);
        expect(count_assumes_in_block(true_block) == 2u);
        auto assumes = collect_assumes(k);
        expect(assumes.size() == 2u);
        if (assumes.size() == 2u) {
            expect(assumes[0]->condition() == a);
            expect(assumes[1]->condition() == b_arg);
            expect(assumes[0]->parent_block() == true_block);
            expect(assumes[1]->parent_block() == true_block);
        }
        expect(xir_verify_module(&m).succeeded());

        auto second = assume_simplify_pass_run_on_function(k);
        expect(!second.changed());
    };

    "ephemeral_hygiene_inst_combine_fma_with_assume"_test = [] {
        Module m;
        auto *f = m.create_callable(Type::of<float>());
        auto *a = f->create_value_argument(Type::of<float>());
        auto *b_arg = f->create_value_argument(Type::of<float>());
        auto *c = f->create_value_argument(Type::of<float>());
        auto *body = f->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *zero = m.create_constant_zero(Type::of<float>());
        auto *mul = builder.call(
            Type::of<float>(), ArithmeticOp::BINARY_MUL, {a, b_arg});
        auto *add = builder.call(
            Type::of<float>(), ArithmeticOp::BINARY_ADD, {mul, c});
        auto *cmp = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_GREATER, {mul, zero});
        auto *assume = builder.assume_(cmp);
        builder.return_(add);
        expect(xir_verify_module(&m).succeeded());

        InstCombineOptions options{};
        options.enable_fast_math = true;
        options.contract_fma = true;
        auto info = inst_combine_pass_run_on_function(f, options);
        expect(info.fma_contracted_count == 1u);
        expect(count_arith_op(f, ArithmeticOp::FMA) == 1u);
        expect(mul->is_linked());
        expect(assume->is_linked());
        expect(xir_verify_module(&m).succeeded());
        auto *ret = static_cast<ReturnInst *>(body->terminator());
        expect(ret->return_value()->isa<ArithmeticInst>());
        if (ret->return_value()->isa<ArithmeticInst>()) {
            expect(static_cast<ArithmeticInst *>(ret->return_value())->op() ==
                   ArithmeticOp::FMA);
        }

        AssumeSimplifyOptions strip_options{};
        strip_options.strip_assumes = true;
        auto strip_info = assume_simplify_pass_run_on_function(f, strip_options);
        expect(strip_info.stripped_assume_count == 1u);
        expect(strip_info.removed_ephemeral_inst_count == 2u);
          expect(collect_assumes(f).empty());
          expect(count_arith_op(f, ArithmeticOp::FMA) == 1u);
          expect(xir_verify_module(&m).succeeded());
      };

      "strip_assumes_retains_argument_dependent_hints"_test = [] {
          Module m;
          auto *f = m.create_callable(Type::of<void>());
          auto *condition = f->create_value_argument(Type::of<bool>());
          auto *body = f->create_body_block();
          XIRBuilder builder;
          builder.set_insertion_point(body);
          auto *assume = builder.assume_(condition);
          builder.return_void();
          expect(xir_verify_module(&m).succeeded());

          AssumeSimplifyOptions retain_options{};
          retain_options.strip_assumes = true;
          retain_options.retain_unconsumed_assumes = true;
          auto retained =
              assume_simplify_pass_run_on_function(f, retain_options);
          expect(retained.stripped_assume_count == 0u);
          expect(assume->is_linked());
          expect(collect_assumes(f).size() == 1u);
          expect(xir_verify_module(&m).succeeded());

          AssumeSimplifyOptions strip_options{};
          strip_options.strip_assumes = true;
          auto stripped =
              assume_simplify_pass_run_on_function(f, strip_options);
          expect(stripped.stripped_assume_count == 1u);
          expect(collect_assumes(f).empty());
          expect(xir_verify_module(&m).succeeded());
      };

    "strip_assumes_can_retain_runtime_dependent_hints"_test = [] {
        Module m;
        auto *f = m.create_callable(Type::of<void>());
        auto *value = f->create_value_argument(Type::of<uint32_t>());
        auto *body = f->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *zero = m.create_constant_zero(Type::of<uint32_t>());
        auto *cmp = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_NOT_EQUAL, {value, zero});
        auto *assume = builder.assume_(cmp);
        builder.return_void();
        expect(xir_verify_module(&m).succeeded());

        AssumeSimplifyOptions retain_options{};
        retain_options.strip_assumes = true;
        retain_options.retain_unconsumed_assumes = true;
        auto retained =
            assume_simplify_pass_run_on_function(f, retain_options);
        expect(retained.stripped_assume_count == 0u);
        expect(collect_assumes(f).size() == 1u);
        expect(xir_verify_module(&m).succeeded());

        AssumeSimplifyOptions strip_options{};
        strip_options.strip_assumes = true;
        auto stripped =
            assume_simplify_pass_run_on_function(f, strip_options);
        expect(stripped.stripped_assume_count == 1u);
        expect(collect_assumes(f).empty());
        expect(xir_verify_module(&m).succeeded());
    };
}

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    reg_assume_simplify();
    return 0;
}
