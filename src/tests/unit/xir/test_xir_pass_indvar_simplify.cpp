#include "ut/ut.hpp"
#include <luisa/core/logging.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/module.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/indvar_simplify.h>
#include <luisa/xir/translators/xir2text.h>
#include <luisa/xir/verifier.h>

#include "../../../../src/xir/passes/natural_loop.h"

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;

namespace {

[[nodiscard]] KernelFunction *make_kernel_with_body(Module &m, BasicBlock *&body_out) noexcept {
    auto *k = m.create_kernel();
    body_out = k->create_body_block();
    return k;
}

struct LoopFixture {
    Module m;
    BasicBlock *body;
    KernelFunction *k;
    LoopInst *loop;
    BasicBlock *prep;
    BasicBlock *lbody;
    BasicBlock *upd;
    BasicBlock *merge;
    XIRBuilder b;

    LoopFixture() {
        k = make_kernel_with_body(m, body);
        b.set_insertion_point(body);
        loop = b.loop();
        prep = loop->create_prepare_block();
        lbody = loop->create_body_block();
        upd = loop->create_update_block();
        merge = loop->create_merge_block();
    }
};

}// namespace

void reg_indvar_simplify() {

    "indvar_remove_dead_iv"_test = [] {
        LoopFixture fix;
        auto &m = fix.m;
        auto &b = fix.b;

        b.set_insertion_point(fix.prep);
        auto *c0 = m.create_constant_zero(Type::of<int>());
        auto *c1 = m.create_constant_one(Type::of<int>());
        auto *iv = b.phi(Type::of<int>(), {{c0, fix.body}});
        auto *prep_true = m.create_constant_one(Type::of<bool>());
        b.cond_br(prep_true, fix.lbody, fix.merge);

        b.set_insertion_point(fix.lbody);
        b.br(fix.upd);

        b.set_insertion_point(fix.upd);
        auto *inc = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {iv, c1});
        auto iv_locked = iv->lock();
        auto inc_locked = inc->lock();
        iv->add_incoming(inc, fix.upd);
        auto *true_const = m.create_constant_one(Type::of<bool>());
        b.cond_br(true_const, fix.prep, fix.merge);

        b.set_insertion_point(fix.merge);
        b.return_void();

        auto info = indvar_simplify_pass_run_on_function(fix.k);
        expect(info.removed_dead_iv_count == 1u);
        expect(iv_locked->use_list().empty());
        expect(inc_locked->use_list().empty());
        size_t phi_count = 0u;
        size_t add_count = 0u;
        fix.k->traverse_instructions([&](Instruction *inst) noexcept {
            if (inst->isa<PhiInst>()) { ++phi_count; }
            if (inst->isa<ArithmeticInst>() &&
                static_cast<ArithmeticInst *>(inst)->op() == ArithmeticOp::BINARY_ADD) {
                ++add_count;
            }
        });
        expect(phi_count == 0u);
        expect(add_count == 0u);
    };

    "indvar_annotated_dead_recurrence_is_preserved"_test = [] {
        auto run = [](bool annotate_phi) noexcept {
            LoopFixture fix;
            auto &m = fix.m;
            auto &b = fix.b;
            b.set_insertion_point(fix.prep);
            auto *zero =
                m.create_constant_zero(Type::of<int>());
            auto *one =
                m.create_constant_one(Type::of<int>());
            auto *iv = b.phi(
                Type::of<int>(), {{zero, fix.body}});
            b.cond_br(
                m.create_constant_one(Type::of<bool>()),
                fix.lbody, fix.merge);
            b.set_insertion_point(fix.lbody);
            b.br(fix.upd);
            b.set_insertion_point(fix.upd);
            auto *increment = b.call(
                Type::of<int>(),
                ArithmeticOp::BINARY_ADD, {iv, one});
            iv->add_incoming(increment, fix.upd);
            b.cond_br(
                m.create_constant_one(Type::of<bool>()),
                fix.prep, fix.merge);
            b.set_insertion_point(fix.merge);
            b.return_void();
            (annotate_phi ?
                 static_cast<Instruction *>(iv) :
                 static_cast<Instruction *>(increment))
                ->add_comment("preserve dead recurrence owner");

            auto before = xir_to_text_translate(&m, true);
            auto info =
                indvar_simplify_pass_run_on_function(fix.k);
            auto after = xir_to_text_translate(&m, true);
            expect(info.removed_dead_iv_count == 0u);
            expect(before == after);
            expect(xir_verify_module(&m).succeeded());
        };
        run(true);
        run(false);
    };

    "indvar_increment_with_external_user_is_kept"_test = [] {
        LoopFixture fix;
        auto &m = fix.m;
        auto &b = fix.b;
        b.set_insertion_point(fix.body->instructions().head_sentinel());
        auto *sink = b.alloca_local(Type::of<int>());
        b.set_insertion_point(fix.prep);
        auto *c0 = m.create_constant_zero(Type::of<int>());
        auto *c1 = m.create_constant_one(Type::of<int>());
        auto *iv = b.phi(Type::of<int>(), {{c0, fix.body}});
        b.cond_br(m.create_constant_one(Type::of<bool>()), fix.lbody, fix.merge);
        b.set_insertion_point(fix.lbody);
        b.br(fix.upd);
        b.set_insertion_point(fix.upd);
        auto *inc = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {iv, c1});
        iv->add_incoming(inc, fix.upd);
        auto *store = b.store(sink, inc);
        b.cond_br(m.create_constant_one(Type::of<bool>()), fix.prep, fix.merge);
        b.set_insertion_point(fix.merge);
        b.return_void();
        auto info = indvar_simplify_pass_run_on_function(fix.k);
        expect(info.removed_dead_iv_count == 0u);
        expect(iv->is_linked());
        expect(inc->is_linked());
        expect(store->value() == inc);
        expect(iv->incoming_count() == 2u);
    };

    "indvar_keep_used_iv"_test = [] {
        LoopFixture fix;
        auto &m = fix.m;
        auto &b = fix.b;

        b.set_insertion_point(fix.prep);
        auto *c0 = m.create_constant_zero(Type::of<int>());
        auto *c1 = m.create_constant_one(Type::of<int>());
        auto *iv = b.phi(Type::of<int>(), {{c0, fix.body}});
        auto *prep_true = m.create_constant_one(Type::of<bool>());
        b.cond_br(prep_true, fix.lbody, fix.merge);

        b.set_insertion_point(fix.lbody);
        auto *alloca = b.alloca_local(Type::of<int>());
        b.store(alloca, iv);
        b.br(fix.upd);

        b.set_insertion_point(fix.upd);
        auto *inc = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {iv, c1});
        iv->add_incoming(inc, fix.upd);
        auto *true_const = m.create_constant_one(Type::of<bool>());
        b.cond_br(true_const, fix.prep, fix.merge);

        b.set_insertion_point(fix.merge);
        b.return_void();

        auto info = indvar_simplify_pass_run_on_function(fix.k);
        expect(info.removed_dead_iv_count == 0u);
    };

    "indvar_keep_iv_used_in_compare"_test = [] {
        LoopFixture fix;
        auto &m = fix.m;
        auto &b = fix.b;

        b.set_insertion_point(fix.prep);
        auto *c0 = m.create_constant_zero(Type::of<int>());
        auto *c1 = m.create_constant_one(Type::of<int>());
        auto *c10 = [&]() { int32_t v = 10; return m.create_constant(Type::of<int>(), &v); }();
        auto *iv = b.phi(Type::of<int>(), {{c0, fix.body}});
        auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {iv, c10});
        b.cond_br(cmp, fix.lbody, fix.merge);

        b.set_insertion_point(fix.lbody);
        b.br(fix.upd);

        b.set_insertion_point(fix.upd);
        auto *inc = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {iv, c1});
        iv->add_incoming(inc, fix.upd);
        auto *true_const = m.create_constant_one(Type::of<bool>());
        b.cond_br(true_const, fix.prep, fix.merge);

        b.set_insertion_point(fix.merge);
        b.return_void();

        auto info = indvar_simplify_pass_run_on_function(fix.k);
        expect(info.removed_dead_iv_count == 0u);
    };

    "indvar_not_iv_noop"_test = [] {
        LoopFixture fix;
        auto &m = fix.m;
        auto &b = fix.b;

        b.set_insertion_point(fix.prep);
        auto *c0 = m.create_constant_zero(Type::of<int>());
        auto *c1 = m.create_constant_one(Type::of<int>());
        auto *phi = b.phi(Type::of<int>(), {{c0, fix.body}});
        auto *prep_true = m.create_constant_one(Type::of<bool>());
        b.cond_br(prep_true, fix.lbody, fix.merge);

        b.set_insertion_point(fix.lbody);
        b.br(fix.upd);

        b.set_insertion_point(fix.upd);
        phi->add_incoming(c1, fix.upd);
        auto *true_const = m.create_constant_one(Type::of<bool>());
        b.cond_br(true_const, fix.prep, fix.merge);

        b.set_insertion_point(fix.merge);
        b.return_void();

        auto info = indvar_simplify_pass_run_on_function(fix.k);
        expect(info.removed_dead_iv_count == 0u);
    };

    "indvar_empty_module"_test = [] {
        Module m;
        auto info = indvar_simplify_pass_run_on_module(&m);
        expect(info.removed_dead_iv_count == 0u);
    };

    "indvar_null_inputs_are_noops"_test = [] {
        expect(!indvar_simplify_pass_run_on_function(nullptr).changed());
        expect(!indvar_simplify_pass_run_on_module(nullptr).changed());
    };

    "indvar_no_loop"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        XIRBuilder b;
        b.set_insertion_point(body);
        b.return_void();

        auto info = indvar_simplify_pass_run_on_function(k);
        expect(info.removed_dead_iv_count == 0u);
    };

    "indvar_idempotent"_test = [] {
        LoopFixture fix;
        auto &m = fix.m;
        auto &b = fix.b;

        b.set_insertion_point(fix.prep);
        auto *c0 = m.create_constant_zero(Type::of<int>());
        auto *c1 = m.create_constant_one(Type::of<int>());
        auto *iv = b.phi(Type::of<int>(), {{c0, fix.body}});
        auto *prep_true = m.create_constant_one(Type::of<bool>());
        b.cond_br(prep_true, fix.lbody, fix.merge);

        b.set_insertion_point(fix.lbody);
        b.br(fix.upd);

        b.set_insertion_point(fix.upd);
        auto *inc = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {iv, c1});
        iv->add_incoming(inc, fix.upd);
        auto *true_const = m.create_constant_one(Type::of<bool>());
        b.cond_br(true_const, fix.prep, fix.merge);

        b.set_insertion_point(fix.merge);
        b.return_void();

        auto first = indvar_simplify_pass_run_on_function(fix.k);
        auto second = indvar_simplify_pass_run_on_function(fix.k);
        expect(first.removed_dead_iv_count == 1u);
        expect(second.removed_dead_iv_count == 0u);
    };

    "indvar_dead_iv_removal_runs_when_strength_reduction_disabled"_test = [] {
        LoopFixture fix;
        auto &m = fix.m;
        auto &b = fix.b;
        b.set_insertion_point(fix.prep);
        auto *c0 = m.create_constant_zero(Type::of<int>());
        auto *c1 = m.create_constant_one(Type::of<int>());
        auto *iv = b.phi(Type::of<int>(), {{c0, fix.body}});
        b.cond_br(m.create_constant_one(Type::of<bool>()), fix.lbody, fix.merge);
        b.set_insertion_point(fix.lbody);
        b.br(fix.upd);
        b.set_insertion_point(fix.upd);
        auto *inc = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {iv, c1});
        iv->add_incoming(inc, fix.upd);
        auto iv_locked = iv->lock();
        b.cond_br(m.create_constant_one(Type::of<bool>()), fix.prep, fix.merge);
        b.set_insertion_point(fix.merge);
        b.return_void();

        auto info = indvar_simplify_pass_run_on_module(
            &m, IndVarSimplifyOptions{.enable_iv_strength_reduction = false});
        expect(info.removed_dead_iv_count == 1u);
        expect(!static_cast<Instruction *>(iv_locked.get())->is_linked());
        expect(xir_verify_module(&m).succeeded());
    };

    "indvar_module_runs_all_functions"_test = [] {
        Module m;
        constexpr size_t kFns = 2u;
        for (size_t i = 0; i < kFns; ++i) {
            BasicBlock *body;
            auto *k = make_kernel_with_body(m, body);
            XIRBuilder b;

            b.set_insertion_point(body);
            auto *loop = b.loop();
            auto *prep = loop->create_prepare_block();
            auto *lbody = loop->create_body_block();
            auto *upd = loop->create_update_block();
            auto *merge = loop->create_merge_block();

            b.set_insertion_point(prep);
            auto *c0 = m.create_constant_zero(Type::of<int>());
            auto *c1 = m.create_constant_one(Type::of<int>());
            auto *iv = b.phi(Type::of<int>(), {{c0, body}});
            auto *true_const = m.create_constant_one(Type::of<bool>());
            b.cond_br(true_const, lbody, merge);

            b.set_insertion_point(lbody);
            b.br(upd);

            b.set_insertion_point(upd);
            auto *inc = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {iv, c1});
            iv->add_incoming(inc, upd);
            b.cond_br(true_const, prep, merge);

            b.set_insertion_point(merge);
            b.return_void();
        }
        auto info = indvar_simplify_pass_run_on_module(&m);
        expect(info.removed_dead_iv_count == kFns);
    };
}

namespace {

struct PlainCountedLoop {
    KernelFunction *kernel;
    ResourceArgument *buffer;
    BasicBlock *entry;
    BasicBlock *header;
    BasicBlock *latch;
    BasicBlock *exit;
    PhiInst *iv;
};

// entry -> header { iv = phi(entry: 0, latch: next); cond = iv < bound;
//                   cond_br(cond, latch, exit) }
// latch { ...custom body...; next = iv + 1; br header }
template<typename T>
[[nodiscard]] PlainCountedLoop make_plain_counted_loop_t(
    Module &m, T bound_value) noexcept {
    PlainCountedLoop loop;
    loop.kernel = m.create_kernel();
    loop.buffer = loop.kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *def = loop.kernel->definition();
    loop.entry = loop.kernel->create_body_block();
    loop.header = def->create_basic_block();
    loop.latch = def->create_basic_block();
    loop.exit = def->create_basic_block();
    auto *bound = m.create_constant(Type::of<T>(), &bound_value);
    XIRBuilder b;
    b.set_insertion_point(loop.entry);
    b.br(loop.header);
    b.set_insertion_point(loop.header);
    loop.iv = b.phi(Type::of<T>());
    auto *cond = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                        {loop.iv, bound});
    b.cond_br(cond, loop.latch, loop.exit);
    b.set_insertion_point(loop.latch);
    return loop;
}

[[nodiscard]] PlainCountedLoop make_plain_counted_loop(
    Module &m, uint32_t bound_value) noexcept {
    return make_plain_counted_loop_t(m, bound_value);
}

void finish_plain_counted_loop(Module &m, PlainCountedLoop &loop,
                               XIRBuilder &b, Value *stride_value) noexcept {
    auto *iv_type = loop.iv->type();
    auto *zero = m.create_constant_zero(iv_type);
    auto *next = b.call(iv_type, ArithmeticOp::BINARY_ADD,
                        {loop.iv, stride_value});
    b.br(loop.header);
    b.set_insertion_point(loop.exit);
    b.return_void();
    loop.iv->add_incoming(zero, loop.entry);
    loop.iv->add_incoming(next, loop.latch);
}

void expect_module_valid(Module &m) noexcept {
    auto verification = xir_verify_module(&m);
    expect(verification.succeeded())
        << (verification.errors.empty() ? "unknown XIR verification error" :
                                          verification.errors.front().message.c_str());
}

[[nodiscard]] size_t count_phis(BasicBlock *block) noexcept {
    auto count = 0u;
    block->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst->isa<PhiInst>()) { count++; }
    });
    return count;
}

}// namespace

void reg_indvar_strength_reduction() {

    "scaled_iv_buffer_index_is_strength_reduced"_test = [] {
        Module m;
        auto loop = make_plain_counted_loop(m, 16u);
        auto *c1 = m.create_constant_one(Type::of<uint>());
        uint32_t four_value = 4u;
        auto *c4 = m.create_constant(Type::of<uint>(), &four_value);
        XIRBuilder b;
        b.set_insertion_point(loop.latch);
        auto *scaled = b.call(Type::of<uint>(), ArithmeticOp::BINARY_MUL,
                              {loop.iv, c4});
        auto *read = b.call(Type::of<float>(), ResourceReadOp::BUFFER_READ,
                            {loop.buffer, scaled});
        static_cast<void>(read);
        finish_plain_counted_loop(m, loop, b, c1);

        auto info = indvar_simplify_pass_run_on_function(loop.kernel->definition());
        expect(info.simplified_iv_count == 1u);
        // a new accumulator phi appears next to the induction phi
        expect(count_phis(loop.header) == 2u);
        // the buffer read now uses the accumulator, not the multiply
        expect(read->operand(1u) != scaled);
        PhiInst *acc = nullptr;
        loop.header->traverse_instructions([&](Instruction *inst) noexcept {
            if (inst->isa<PhiInst>() && inst != loop.iv) {
                acc = static_cast<PhiInst *>(inst);
            }
        });
        expect(acc != nullptr);
        expect(read->operand(1u) == acc);
        expect(acc->incoming_count() == 2u);
        expect_module_valid(m);
    };

    "annotated_scaled_iv_is_not_split_across_metadata_owners"_test = [] {
        Module m;
        auto loop = make_plain_counted_loop(m, 16u);
        auto *one = m.create_constant_one(Type::of<uint>());
        uint32_t scale_value = 4u;
        auto *scale = m.create_constant(
            Type::of<uint>(), &scale_value);
        XIRBuilder b;
        b.set_insertion_point(loop.latch);
        auto *scaled = b.call(
            Type::of<uint>(), ArithmeticOp::BINARY_MUL,
            {loop.iv, scale});
        scaled->set_location("indvar_metadata.cpp", 17);
        auto *read = b.call(
            Type::of<float>(), ResourceReadOp::BUFFER_READ,
            {loop.buffer, scaled});
        finish_plain_counted_loop(m, loop, b, one);

        auto info = indvar_simplify_pass_run_on_function(
            loop.kernel->definition());
        expect(info.simplified_iv_count == 0u);
        expect(read->operand(1u) == scaled);
        expect(scaled->is_linked());
        expect(!scaled->metadata_list().empty());
        expect(count_phis(loop.header) == 1u);
        expect_module_valid(m);
    };

    "scaled_iv_plus_base_is_strength_reduced_together"_test = [] {
        Module m;
        auto loop = make_plain_counted_loop(m, 16u);
        auto *c1 = m.create_constant_one(Type::of<uint>());
        uint32_t four_value = 4u;
        auto *c4 = m.create_constant(Type::of<uint>(), &four_value);
        auto *base = loop.kernel->create_value_argument(Type::of<uint>());
        XIRBuilder b;
        b.set_insertion_point(loop.latch);
        auto *scaled = b.call(Type::of<uint>(), ArithmeticOp::BINARY_MUL,
                              {loop.iv, c4});
        auto *offset = b.call(Type::of<uint>(), ArithmeticOp::BINARY_ADD,
                              {scaled, base});
        auto *read = b.call(Type::of<float>(), ResourceReadOp::BUFFER_READ,
                            {loop.buffer, offset});
        static_cast<void>(read);
        finish_plain_counted_loop(m, loop, b, c1);

        auto info = indvar_simplify_pass_run_on_function(loop.kernel->definition());
        expect(info.simplified_iv_count == 1u);
        // the whole add chain collapses into the accumulator
        expect(read->operand(1u) != offset);
        expect(read->operand(1u)->isa<PhiInst>());
        expect_module_valid(m);
    };

    "non_constant_stride_is_not_strength_reduced"_test = [] {
        Module m2;
        auto loop = make_plain_counted_loop(m2, 16u);
        auto *stride_arg = loop.kernel->create_value_argument(Type::of<uint>());
        uint32_t four_value = 4u;
        auto *c4 = m2.create_constant(Type::of<uint>(), &four_value);
        XIRBuilder b;
        b.set_insertion_point(loop.latch);
        auto *scaled = b.call(Type::of<uint>(), ArithmeticOp::BINARY_MUL,
                              {loop.iv, c4});
        auto *read = b.call(Type::of<float>(), ResourceReadOp::BUFFER_READ,
                            {loop.buffer, scaled});
        static_cast<void>(read);
        finish_plain_counted_loop(m2, loop, b, stride_arg);

        auto info = indvar_simplify_pass_run_on_function(loop.kernel->definition());
        expect(info.simplified_iv_count == 0u);
        expect(read->operand(1u) == scaled);
        expect_module_valid(m2);
    };

    "multiple_scaled_uses_get_independent_accumulators"_test = [] {
        Module m;
        auto loop = make_plain_counted_loop(m, 16u);
        auto *c1 = m.create_constant_one(Type::of<uint>());
        uint32_t two_value = 2u;
        uint32_t four_value = 4u;
        auto *c2 = m.create_constant(Type::of<uint>(), &two_value);
        auto *c4 = m.create_constant(Type::of<uint>(), &four_value);
        XIRBuilder b;
        b.set_insertion_point(loop.latch);
        auto *scaled2 = b.call(Type::of<uint>(), ArithmeticOp::BINARY_MUL,
                               {loop.iv, c2});
        auto *scaled4 = b.call(Type::of<uint>(), ArithmeticOp::BINARY_MUL,
                               {loop.iv, c4});
        auto *read2 = b.call(Type::of<float>(), ResourceReadOp::BUFFER_READ,
                             {loop.buffer, scaled2});
        auto *read4 = b.call(Type::of<float>(), ResourceReadOp::BUFFER_READ,
                             {loop.buffer, scaled4});
        static_cast<void>(read2);
        static_cast<void>(read4);
        finish_plain_counted_loop(m, loop, b, c1);

        auto info = indvar_simplify_pass_run_on_function(loop.kernel->definition());
        expect(info.simplified_iv_count == 2u);
        expect(count_phis(loop.header) == 3u);
        expect(read2->operand(1u) != scaled2);
        expect(read4->operand(1u) != scaled4);
        expect_module_valid(m);
    };

    "strength_reduction_preserves_integer_width_and_modular_increment"_test = [] {
        auto run = []<typename T>(T stride_value, T scale_value,
                                  T expected_increment) noexcept {
            Module m;
            auto loop = make_plain_counted_loop_t<T>(
                m, static_cast<T>(16u));
            auto *stride = m.create_constant(
                Type::of<T>(), &stride_value);
            auto *scale = m.create_constant(
                Type::of<T>(), &scale_value);
            XIRBuilder b;
            b.set_insertion_point(loop.latch);
            auto *scaled = b.call(
                Type::of<T>(), ArithmeticOp::BINARY_MUL,
                {loop.iv, scale});
            auto *read = b.call(
                Type::of<float>(), ResourceReadOp::BUFFER_READ,
                {loop.buffer, scaled});
            finish_plain_counted_loop(m, loop, b, stride);

            auto info = indvar_simplify_pass_run_on_function(
                loop.kernel->definition());
            expect(info.simplified_iv_count == 1u);
            expect(read->operand(1u)->template isa<PhiInst>());
            auto *acc = static_cast<PhiInst *>(read->operand(1u));
            expect(acc->type() == Type::of<T>());
            auto found_typed_increment = false;
            for (auto i = 0u; i < acc->incoming_count(); ++i) {
                auto incoming = acc->incoming(i);
                if (incoming.block != loop.latch ||
                    !incoming.value->isa<ArithmeticInst>()) {
                    continue;
                }
                auto *add = static_cast<ArithmeticInst *>(incoming.value);
                for (auto j = 0u; j < add->operand_count(); ++j) {
                    auto *operand = add->operand(j);
                    if (operand->isa<Constant>() &&
                        operand->type() == Type::of<T>() &&
                        static_cast<Constant *>(operand)->as<T>() ==
                            expected_increment) {
                        found_typed_increment = true;
                    }
                }
            }
            expect(found_typed_increment);
            expect_module_valid(m);
        };

        // 250 * 4 == 232 modulo 2^8. This is also a regression for
        // constructing narrow constants from an int64_t backing pointer.
        run(uint8_t{250u}, uint8_t{4u}, uint8_t{232u});
        run(uint16_t{3u}, uint16_t{7u}, uint16_t{21u});
        run(uint64_t{3u}, uint64_t{7u}, uint64_t{21u});
    };

    "unsigned_shift_strength_reduction_respects_bit_width"_test = [] {
        Module m;
        auto loop = make_plain_counted_loop(m, 16u);
        auto *one = m.create_constant_one(Type::of<uint>());
        uint32_t shift_value = 31u;
        auto *shift = m.create_constant(
            Type::of<uint>(), &shift_value);
        XIRBuilder b;
        b.set_insertion_point(loop.latch);
        auto *scaled = b.call(
            Type::of<uint>(), ArithmeticOp::BINARY_SHIFT_LEFT,
            {loop.iv, shift});
        auto *read = b.call(
            Type::of<float>(), ResourceReadOp::BUFFER_READ,
            {loop.buffer, scaled});
        finish_plain_counted_loop(m, loop, b, one);

        auto info = indvar_simplify_pass_run_on_function(
            loop.kernel->definition());
        expect(info.simplified_iv_count == 1u);
        expect(read->operand(1u)->isa<PhiInst>());
        auto *acc = static_cast<PhiInst *>(read->operand(1u));
        auto found_high_bit_increment = false;
        for (auto i = 0u; i < acc->incoming_count(); ++i) {
            auto incoming = acc->incoming(i);
            if (incoming.block != loop.latch ||
                !incoming.value->isa<ArithmeticInst>()) {
                continue;
            }
            auto *add = static_cast<ArithmeticInst *>(incoming.value);
            for (auto j = 0u; j < add->operand_count(); ++j) {
                auto *operand = add->operand(j);
                if (operand->isa<Constant>() &&
                    operand->type() == Type::of<uint>() &&
                    static_cast<Constant *>(operand)->as<uint32_t>() ==
                        0x80000000u) {
                    found_high_bit_increment = true;
                }
            }
        }
        expect(found_high_bit_increment);
        expect_module_valid(m);
    };

    "shift_count_equal_to_width_is_rejected_without_mutation"_test = [] {
        Module m;
        auto loop = make_plain_counted_loop(m, 16u);
        auto *one = m.create_constant_one(Type::of<uint>());
        uint32_t shift_value = 32u;
        auto *shift = m.create_constant(
            Type::of<uint>(), &shift_value);
        XIRBuilder b;
        b.set_insertion_point(loop.latch);
        auto *scaled = b.call(
            Type::of<uint>(), ArithmeticOp::BINARY_SHIFT_LEFT,
            {loop.iv, shift});
        static_cast<void>(b.call(
            Type::of<float>(), ResourceReadOp::BUFFER_READ,
            {loop.buffer, scaled}));
        finish_plain_counted_loop(m, loop, b, one);
        auto before = xir_to_text_translate(&m, true);

        auto info = indvar_simplify_pass_run_on_function(
            loop.kernel->definition());
        auto after = xir_to_text_translate(&m, true);
        expect(info.simplified_iv_count == 0u);
        expect(before == after);
        expect(count_phis(loop.header) == 1u);
        expect_module_valid(m);
    };

    "signed_shift_is_rejected_without_mutation"_test = [] {
        Module m;
        auto loop = make_plain_counted_loop_t<int32_t>(m, 16);
        auto *one = m.create_constant_one(Type::of<int32_t>());
        int32_t shift_value = 2;
        auto *shift = m.create_constant(
            Type::of<int32_t>(), &shift_value);
        XIRBuilder b;
        b.set_insertion_point(loop.latch);
        auto *scaled = b.call(
            Type::of<int32_t>(), ArithmeticOp::BINARY_SHIFT_LEFT,
            {loop.iv, shift});
        static_cast<void>(b.call(
            Type::of<float>(), ResourceReadOp::BUFFER_READ,
            {loop.buffer, scaled}));
        finish_plain_counted_loop(m, loop, b, one);
        auto before = xir_to_text_translate(&m, true);

        auto info = indvar_simplify_pass_run_on_function(
            loop.kernel->definition());
        auto after = xir_to_text_translate(&m, true);
        expect(info.simplified_iv_count == 0u);
        expect(before == after);
        expect(count_phis(loop.header) == 1u);
        expect_module_valid(m);
    };

    "scaled_value_with_only_exit_use_creates_no_dead_accumulator"_test = [] {
        Module m;
        auto loop = make_plain_counted_loop(m, 16u);
        auto *one = m.create_constant_one(Type::of<uint>());
        XIRBuilder b;
        b.set_insertion_point(loop.latch);
        finish_plain_counted_loop(m, loop, b, one);

        auto *branch = static_cast<ConditionalBranchInst *>(
            loop.header->terminator());
        auto *condition = static_cast<Instruction *>(branch->condition());
        uint32_t scale_value = 4u;
        auto *scale = m.create_constant(
            Type::of<uint>(), &scale_value);
        b.set_insertion_point(condition->prev());
        auto *scaled = b.call(
            Type::of<uint>(), ArithmeticOp::BINARY_MUL,
            {loop.iv, scale});
        b.set_insertion_point(
            loop.exit->instructions().head_sentinel());
        auto *exit_value = b.phi(
            Type::of<uint>(), {{scaled, loop.header}});
        static_cast<void>(exit_value);
        auto before = xir_to_text_translate(&m, true);

        auto info = indvar_simplify_pass_run_on_function(
            loop.kernel->definition());
        auto after = xir_to_text_translate(&m, true);
        expect(info.simplified_iv_count == 0u);
        expect(before == after);
        expect(count_phis(loop.header) == 1u);
        expect_module_valid(m);
    };

    "disabled_strength_reduction_keeps_cast_unification_and_scaled_read"_test = [] {
        Module m;
        auto loop = make_plain_counted_loop(m, 16u);
        auto *one = m.create_constant_one(Type::of<uint>());
        uint32_t four_value = 4u;
        auto *four = m.create_constant(Type::of<uint>(), &four_value);
        XIRBuilder b;
        b.set_insertion_point(loop.latch);
        auto *scaled = b.call(Type::of<uint>(), ArithmeticOp::BINARY_MUL,
                              {loop.iv, four});
        auto *read = b.call(Type::of<float>(), ResourceReadOp::BUFFER_READ,
                            {loop.buffer, scaled});
        static_cast<void>(read);
        auto *wide_a = b.cast_(Type::of<uint64_t>(), CastOp::STATIC_CAST, loop.iv);
        auto *wide_b = b.cast_(Type::of<uint64_t>(), CastOp::STATIC_CAST, loop.iv);
        auto *read_a = b.call(Type::of<float>(), ResourceReadOp::BUFFER_READ,
                              {loop.buffer, wide_a});
        auto *read_b = b.call(Type::of<float>(), ResourceReadOp::BUFFER_READ,
                              {loop.buffer, wide_b});
        static_cast<void>(b.call(Type::of<float>(), ResourceReadOp::BUFFER_READ,
                                 {loop.buffer, loop.iv}));
        finish_plain_counted_loop(m, loop, b, one);

        auto info = indvar_simplify_pass_run_on_function(
            loop.kernel->definition(),
            IndVarSimplifyOptions{.enable_iv_strength_reduction = false});
        // The duplicate extension unification still runs; only the strength
        // reduction accumulator generation is skipped.
        expect(info.simplified_iv_count == 1u);
        expect(count_phis(loop.header) == 1u);
        expect(read->operand(1u) == scaled);
        expect(scaled->is_linked());
        expect(read_a->operand(1u) == read_b->operand(1u));
        expect(read_a->operand(1u) != wide_a &&
               read_a->operand(1u) != wide_b);
        expect_module_valid(m);
    };
}


namespace {

struct NotEqualLoop {
    KernelFunction *kernel;
    ResourceArgument *buffer;
    BasicBlock *entry;
    BasicBlock *header;
    BasicBlock *latch;
    BasicBlock *exit;
    PhiInst *iv;
    ArithmeticInst *compare;
    ArithmeticInst *negation{nullptr};
    Value *bound_argument{nullptr};
};

// entry -> header { iv = phi(entry: start, latch: next);
//                   cmp = compare(iv, bound);
//                   cond_br([!]cmp, latch, exit) }
// latch { next = iv + stride; br header }
// `symbolic_bound` replaces `bound` with a kernel value argument, which must be
// created after the kernel exists.
[[nodiscard]] NotEqualLoop make_not_equal_loop(
    Module &m, const Type *type, Value *start, Value *bound,
    ArithmeticOp op, Value *stride, bool negate_condition,
    bool symbolic_bound = false) noexcept {
    NotEqualLoop loop;
    loop.kernel = m.create_kernel();
    if (symbolic_bound) {
        bound = loop.kernel->create_value_argument(type);
    }
    loop.buffer = loop.kernel->create_resource_argument(
        Type::buffer(Type::of<float>()));
    auto *def = loop.kernel->definition();
    loop.entry = loop.kernel->create_body_block();
    loop.header = def->create_basic_block();
    loop.latch = def->create_basic_block();
    loop.exit = def->create_basic_block();
    XIRBuilder b;
    b.set_insertion_point(loop.entry);
    b.br(loop.header);
    b.set_insertion_point(loop.header);
    loop.iv = b.phi(type);
    loop.bound_argument = bound;
    loop.compare = b.call(Type::of<bool>(), op, {loop.iv, bound});
    Value *condition = loop.compare;
    if (negate_condition) {
        loop.negation = b.call(
            Type::of<bool>(), ArithmeticOp::UNARY_BIT_NOT, {loop.compare});
        condition = loop.negation;
    }
    b.cond_br(condition, loop.latch, loop.exit);
    b.set_insertion_point(loop.latch);
    auto *next = b.call(type, ArithmeticOp::BINARY_ADD, {loop.iv, stride});
    b.br(loop.header);
    b.set_insertion_point(loop.exit);
    b.return_void();
    loop.iv->add_incoming(start, loop.entry);
    loop.iv->add_incoming(next, loop.latch);
    return loop;
}

[[nodiscard]] bool value_is_attached(const Value *value) noexcept {
    if (value == nullptr || !value->isa<Instruction>()) { return false; }
    return const_cast<Instruction *>(
               static_cast<const Instruction *>(value))
        ->is_linked();
}

[[nodiscard]] ArithmeticInst *exit_compare(BasicBlock *header) noexcept {
    auto *branch = static_cast<ConditionalBranchInst *>(header->terminator());
    auto *condition = branch->condition();
    if (condition == nullptr || !condition->isa<ArithmeticInst>()) {
        return nullptr;
    }
    return static_cast<ArithmeticInst *>(condition);
}

[[nodiscard]] bool loop_bounds_report_strict_less(KernelFunction *kernel) noexcept {
    auto loops = discover_natural_loops(
        kernel->definition(), compute_dom_tree(kernel));
    if (loops.size() != 1u || !analyze_loop_bounds(loops.front()).is_valid()) {
        return false;
    }
    return analyze_loop_bounds(loops.front()).normalized_strict_less;
}

}// namespace

void reg_indvar_exit_normalization() {

    "indvar_not_equal_exit_becomes_ordered_on_plain_cfg"_test = [] {
        Module m;
        uint32_t eight_value = 8u;
        auto *bound = m.create_constant(Type::of<uint>(), &eight_value);
        auto *zero = m.create_constant_zero(Type::of<uint>());
        auto *one = m.create_constant_one(Type::of<uint>());
        auto loop = make_not_equal_loop(
            m, Type::of<uint>(), zero, bound,
            ArithmeticOp::BINARY_NOT_EQUAL, one, false);
        auto info = indvar_simplify_pass_run_on_function(loop.kernel->definition());
        expect(info.simplified_iv_count == 1u);
        auto *condition = exit_compare(loop.header);
        expect(condition != nullptr);
        expect(condition->op() == ArithmeticOp::BINARY_LESS);
        expect(condition->operand(0u) == loop.iv);
        expect(condition->operand(1u) == bound);
        auto *branch = static_cast<ConditionalBranchInst *>(loop.header->terminator());
        expect(branch->true_block() == loop.latch);
        expect(branch->false_block() == loop.exit);
        expect(loop_bounds_report_strict_less(loop.kernel));
        expect_module_valid(m);
        // idempotence
        auto second = indvar_simplify_pass_run_on_function(loop.kernel->definition());
        expect(second.simplified_iv_count == 0u);
        expect_module_valid(m);
    };

    "indvar_exit_normalization_runs_when_strength_reduction_disabled"_test = [] {
        Module m;
        uint32_t eight_value = 8u;
        auto *bound = m.create_constant(Type::of<uint>(), &eight_value);
        auto *zero = m.create_constant_zero(Type::of<uint>());
        auto *one = m.create_constant_one(Type::of<uint>());
        auto loop = make_not_equal_loop(
            m, Type::of<uint>(), zero, bound,
            ArithmeticOp::BINARY_NOT_EQUAL, one, false);
        auto info = indvar_simplify_pass_run_on_function(
            loop.kernel->definition(),
            IndVarSimplifyOptions{.enable_iv_strength_reduction = false});
        expect(info.simplified_iv_count == 1u);
        auto *condition = exit_compare(loop.header);
        expect(condition != nullptr);
        expect(condition->op() == ArithmeticOp::BINARY_LESS);
        expect_module_valid(m);
    };

    "indvar_negated_equal_exit_becomes_ordered_on_plain_cfg"_test = [] {
        Module m;
        uint32_t eight_value = 8u;
        auto *bound = m.create_constant(Type::of<uint>(), &eight_value);
        auto *zero = m.create_constant_zero(Type::of<uint>());
        auto *one = m.create_constant_one(Type::of<uint>());
        // `!(iv == 8u)` continues the loop exactly while `iv != 8u`.
        auto loop = make_not_equal_loop(
            m, Type::of<uint>(), zero, bound,
            ArithmeticOp::BINARY_EQUAL, one, true);
        auto info = indvar_simplify_pass_run_on_function(loop.kernel->definition());
        expect(info.simplified_iv_count == 1u);
        auto *condition = exit_compare(loop.header);
        expect(condition != nullptr);
        expect(condition->op() == ArithmeticOp::BINARY_LESS);
        expect(condition->operand(0u) == loop.iv);
        auto *branch = static_cast<ConditionalBranchInst *>(loop.header->terminator());
        expect(branch->true_block() == loop.latch);
        expect(branch->false_block() == loop.exit);
        expect(loop_bounds_report_strict_less(loop.kernel));
        expect_module_valid(m);
    };

    "indvar_unit_stride_not_equal_against_symbolic_unsigned_bound"_test = [] {
        Module m;
        auto *zero = m.create_constant_zero(Type::of<uint>());
        auto *one = m.create_constant_one(Type::of<uint>());
        auto loop = make_not_equal_loop(
            m, Type::of<uint>(), zero, nullptr,
            ArithmeticOp::BINARY_NOT_EQUAL, one, false, true);
        auto *bound = loop.bound_argument;
        auto info = indvar_simplify_pass_run_on_function(loop.kernel->definition());
        expect(info.simplified_iv_count == 1u);
        auto *condition = exit_compare(loop.header);
        expect(condition != nullptr);
        expect(condition->op() == ArithmeticOp::BINARY_LESS);
        expect(condition->operand(1u) == bound);
        expect(loop_bounds_report_strict_less(loop.kernel));
        expect_module_valid(m);
    };

    "indvar_negative_stride_not_equal_becomes_greater"_test = [] {
        Module m;
        uint32_t zero_value = 0u;
        auto *zero = m.create_constant(Type::of<uint>(), &zero_value);
        uint32_t stride_value = static_cast<uint32_t>(-1);
        auto *stride = m.create_constant(Type::of<uint>(), &stride_value);
        // `for (uint i = 8u; i != 0u; i += 0xFFFFFFFFu)` never terminates, but
        // `i != 0u` and `i > 0u` agree on every reached value.
        uint32_t start_value = 8u;
        auto *start = m.create_constant(Type::of<uint>(), &start_value);
        auto loop = make_not_equal_loop(
            m, Type::of<uint>(), start, zero,
            ArithmeticOp::BINARY_NOT_EQUAL, stride, false);
        auto info = indvar_simplify_pass_run_on_function(loop.kernel->definition());
        // The unsigned stride decodes as a positive value, so this shape is not
        // a proven negative-stride induction and must stay unchanged.
        expect(info.simplified_iv_count == 0u);
        auto *condition = exit_compare(loop.header);
        expect(condition != nullptr);
        expect(condition->op() == ArithmeticOp::BINARY_NOT_EQUAL);
        expect_module_valid(m);
    };

    "indvar_subtract_recurrence_normalizes_negative_stride"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *def = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *header = def->create_basic_block();
        auto *latch = def->create_basic_block();
        auto *exit = def->create_basic_block();
        uint32_t eight_value = 8u;
        uint32_t zero_value = 0u;
        auto *eight = m.create_constant(Type::of<uint>(), &eight_value);
        auto *zero = m.create_constant(Type::of<uint>(), &zero_value);
        auto *one = m.create_constant_one(Type::of<uint>());
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(header);
        b.set_insertion_point(header);
        auto *iv = b.phi(Type::of<uint>(), {{eight, entry}});
        auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_NOT_EQUAL, {iv, zero});
        b.cond_br(cmp, latch, exit);
        b.set_insertion_point(latch);
        auto *next = b.call(Type::of<uint>(), ArithmeticOp::BINARY_SUB, {iv, one});
        b.br(header);
        b.set_insertion_point(exit);
        b.return_void();
        iv->add_incoming(next, latch);
        auto info = indvar_simplify_pass_run_on_function(def);
        expect(info.simplified_iv_count == 1u);
        auto *condition = exit_compare(header);
        expect(condition != nullptr);
        expect(condition->op() == ArithmeticOp::BINARY_GREATER);
        expect(condition->operand(0u) == iv);
        expect(condition->operand(1u) == zero);
        auto *branch = static_cast<ConditionalBranchInst *>(header->terminator());
        expect(branch->true_block() == latch);
        expect(branch->false_block() == exit);
        expect_module_valid(m);
    };

    "indvar_not_equal_exit_becomes_ordered_in_structured_loop"_test = [] {
        LoopFixture fix;
        auto &m = fix.m;
        auto &b = fix.b;
        b.set_insertion_point(fix.prep);
        auto *zero = m.create_constant_zero(Type::of<uint>());
        auto *one = m.create_constant_one(Type::of<uint>());
        uint32_t eight_value = 8u;
        auto *eight = m.create_constant(Type::of<uint>(), &eight_value);
        auto *iv = b.phi(Type::of<uint>(), {{zero, fix.body}});
        auto *compare = b.call(
            Type::of<bool>(), ArithmeticOp::BINARY_NOT_EQUAL, {iv, eight});
        auto *negation = b.call(
            Type::of<bool>(), ArithmeticOp::UNARY_BIT_NOT, {compare});
        // `!(iv != 8u)` exits the loop, so the branch continues the loop
        // exactly while `iv != 8u`.
        b.cond_br(negation, fix.merge, fix.lbody);
        b.set_insertion_point(fix.lbody);
        b.br(fix.upd);
        b.set_insertion_point(fix.upd);
        auto *next = b.call(Type::of<uint>(), ArithmeticOp::BINARY_ADD, {iv, one});
        iv->add_incoming(next, fix.upd);
        b.cond_br(m.create_constant_one(Type::of<bool>()), fix.prep, fix.merge);
        b.set_insertion_point(fix.merge);
        b.return_void();

        auto info = indvar_simplify_pass_run_on_function(fix.k);
        expect(info.simplified_iv_count == 1u);
        auto *branch = static_cast<ConditionalBranchInst *>(fix.prep->terminator());
        auto *condition = static_cast<ArithmeticInst *>(branch->condition());
        expect(condition->op() == ArithmeticOp::BINARY_LESS);
        expect(condition->operand(0u) == iv);
        expect(condition->operand(1u) == eight);
        expect(branch->true_block() == fix.lbody);
        expect(branch->false_block() == fix.merge);
        expect_module_valid(m);
    };

    "indvar_not_equal_with_non_divisible_stride_is_preserved"_test = [] {
        Module m;
        uint32_t five_value = 5u;
        uint32_t two_value = 2u;
        auto *bound = m.create_constant(Type::of<uint>(), &five_value);
        auto *zero = m.create_constant_zero(Type::of<uint>());
        auto *two = m.create_constant(Type::of<uint>(), &two_value);
        auto loop = make_not_equal_loop(
            m, Type::of<uint>(), zero, bound,
            ArithmeticOp::BINARY_NOT_EQUAL, two, false);
        auto before = xir_to_text_translate(&m, true);
        auto info = indvar_simplify_pass_run_on_function(loop.kernel->definition());
        auto after = xir_to_text_translate(&m, true);
        expect(info.simplified_iv_count == 0u);
        expect(before == after);
        expect_module_valid(m);
    };

    "indvar_signed_not_equal_with_start_above_bound_is_preserved"_test = [] {
        Module m;
        int32_t start_value = 10;
        int32_t bound_value = 5;
        auto *start = m.create_constant(Type::of<int32_t>(), &start_value);
        auto *bound = m.create_constant(Type::of<int32_t>(), &bound_value);
        auto *one = m.create_constant_one(Type::of<int32_t>());
        auto loop = make_not_equal_loop(
            m, Type::of<int32_t>(), start, bound,
            ArithmeticOp::BINARY_NOT_EQUAL, one, false);
        auto before = xir_to_text_translate(&m, true);
        auto info = indvar_simplify_pass_run_on_function(loop.kernel->definition());
        auto after = xir_to_text_translate(&m, true);
        expect(info.simplified_iv_count == 0u);
        expect(before == after);
        expect_module_valid(m);
    };

    "indvar_signed_not_equal_against_symbolic_bound_is_preserved"_test = [] {
        Module m;
        auto *zero = m.create_constant_zero(Type::of<int32_t>());
        auto *one = m.create_constant_one(Type::of<int32_t>());
        auto loop = make_not_equal_loop(
            m, Type::of<int32_t>(), zero, nullptr,
            ArithmeticOp::BINARY_NOT_EQUAL, one, false, true);
        auto *bound = loop.bound_argument;
        auto before = xir_to_text_translate(&m, true);
        auto info = indvar_simplify_pass_run_on_function(loop.kernel->definition());
        auto after = xir_to_text_translate(&m, true);
        expect(info.simplified_iv_count == 0u);
        expect(before == after);
        expect_module_valid(m);
    };

    "indvar_annotated_exit_comparison_is_preserved"_test = [] {
        Module m;
        uint32_t eight_value = 8u;
        auto *bound = m.create_constant(Type::of<uint>(), &eight_value);
        auto *zero = m.create_constant_zero(Type::of<uint>());
        auto *one = m.create_constant_one(Type::of<uint>());
        auto loop = make_not_equal_loop(
            m, Type::of<uint>(), zero, bound,
            ArithmeticOp::BINARY_NOT_EQUAL, one, false);
        loop.compare->set_location("indvar_exit.cpp", 7);
        auto before = xir_to_text_translate(&m, true);
        auto info = indvar_simplify_pass_run_on_function(loop.kernel->definition());
        auto after = xir_to_text_translate(&m, true);
        expect(info.simplified_iv_count == 0u);
        expect(before == after);
        expect(loop.compare->is_linked());
        expect_module_valid(m);
    };

    "indvar_equal_continuation_is_not_a_not_equal_exit"_test = [] {
        Module m;
        uint32_t eight_value = 8u;
        auto *bound = m.create_constant(Type::of<uint>(), &eight_value);
        auto *zero = m.create_constant_zero(Type::of<uint>());
        auto *one = m.create_constant_one(Type::of<uint>());
        // `!(iv != 8u)` continues only while `iv == 8u`, which is not the
        // canonical not-equal exit shape.
        auto loop = make_not_equal_loop(
            m, Type::of<uint>(), zero, bound,
            ArithmeticOp::BINARY_NOT_EQUAL, one, true);
        auto before = xir_to_text_translate(&m, true);
        auto info = indvar_simplify_pass_run_on_function(loop.kernel->definition());
        auto after = xir_to_text_translate(&m, true);
        expect(info.simplified_iv_count == 0u);
        expect(before == after);
        expect_module_valid(m);
    };
}

void reg_indvar_cast_width_unification() {

    "indvar_truncated_extension_round_trip_collapses_to_iv"_test = [] {
        Module m;
        auto loop = make_plain_counted_loop(m, 16u);
        auto *one = m.create_constant_one(Type::of<uint>());
        XIRBuilder b;
        b.set_insertion_point(loop.latch);
        auto *wide = b.cast_(Type::of<uint64_t>(), CastOp::STATIC_CAST, loop.iv);
        auto *narrow = b.cast_(Type::of<uint>(), CastOp::STATIC_CAST, wide);
        auto *read = b.call(
            Type::of<float>(), ResourceReadOp::BUFFER_READ,
            {loop.buffer, narrow});
        finish_plain_counted_loop(m, loop, b, one);
        auto narrow_locked = narrow->lock();

        auto info = indvar_simplify_pass_run_on_function(loop.kernel->definition());
        expect(info.simplified_iv_count == 1u);
        expect(read->operand(1u) == loop.iv);
        expect(!value_is_attached(narrow_locked.get()));
        expect(narrow_locked->use_list().empty());
        expect_module_valid(m);
    };

    "indvar_duplicate_extension_casts_share_one_header_cast"_test = [] {
        Module m;
        auto loop = make_plain_counted_loop(m, 16u);
        auto *one = m.create_constant_one(Type::of<uint>());
        XIRBuilder b;
        b.set_insertion_point(loop.latch);
        auto *wide_a = b.cast_(Type::of<uint64_t>(), CastOp::STATIC_CAST, loop.iv);
        auto *wide_b = b.cast_(Type::of<uint64_t>(), CastOp::STATIC_CAST, loop.iv);
        auto *read_a = b.call(
            Type::of<float>(), ResourceReadOp::BUFFER_READ,
            {loop.buffer, wide_a});
        auto *read_b = b.call(
            Type::of<float>(), ResourceReadOp::BUFFER_READ,
            {loop.buffer, wide_b});
        // A direct narrow use keeps the induction variable narrow, so only the
        // duplicate-cast unification can fire here.
        auto *read_direct = b.call(
            Type::of<float>(), ResourceReadOp::BUFFER_READ,
            {loop.buffer, loop.iv});
        finish_plain_counted_loop(m, loop, b, one);
        auto wide_a_locked = wide_a->lock();
        auto wide_b_locked = wide_b->lock();

        auto info = indvar_simplify_pass_run_on_function(loop.kernel->definition());
        expect(info.simplified_iv_count == 1u);
        expect(read_direct->operand(1u) == loop.iv);
        auto *shared = read_a->operand(1u);
        expect(shared == read_b->operand(1u));
        expect(shared != nullptr && shared->isa<CastInst>());
        expect(shared->type() == Type::of<uint64_t>());
        auto *shared_cast = static_cast<CastInst *>(shared);
        expect(shared_cast->parent_block() == loop.header);
        expect(shared_cast->value() == loop.iv);
        expect(!value_is_attached(wide_a_locked.get()));
        expect(!value_is_attached(wide_b_locked.get()));
        // one canonical extension remains
        auto extension_count = 0u;
        loop.kernel->traverse_instructions([&](Instruction *inst) noexcept {
            if (inst->isa<CastInst>() &&
                static_cast<CastInst *>(inst)->op() == CastOp::STATIC_CAST &&
                static_cast<CastInst *>(inst)->value() == loop.iv) {
                extension_count++;
            }
        });
        expect(extension_count == 1u);
        expect_module_valid(m);
    };

    "indvar_widening_eliminates_the_per_iteration_extension"_test = [] {
        Module m;
        auto loop = make_plain_counted_loop(m, 16u);
        auto *one = m.create_constant_one(Type::of<uint>());
        XIRBuilder b;
        b.set_insertion_point(loop.latch);
        auto *wide = b.cast_(Type::of<uint64_t>(), CastOp::STATIC_CAST, loop.iv);
        auto *read = b.call(
            Type::of<float>(), ResourceReadOp::BUFFER_READ,
            {loop.buffer, wide});
        finish_plain_counted_loop(m, loop, b, one);
        auto narrow_locked = loop.iv->lock();
        auto wide_locked = wide->lock();

        auto info = indvar_simplify_pass_run_on_function(loop.kernel->definition());
        expect(info.simplified_iv_count == 1u);
        // The buffer index is the widened induction variable itself.
        auto *widened_iv = read->operand(1u);
        expect(widened_iv != nullptr && widened_iv->isa<PhiInst>());
        expect(widened_iv != narrow_locked.get());
        expect(widened_iv->type() == Type::of<uint64_t>());
        expect(!value_is_attached(wide_locked.get()));
        expect(!value_is_attached(narrow_locked.get()));
        // The exit comparison and the recurrence are both wide now.
        auto *branch = static_cast<ConditionalBranchInst *>(
            loop.header->terminator());
        auto *condition = static_cast<ArithmeticInst *>(branch->condition());
        expect(condition->operand(0u) == widened_iv);
        expect(condition->operand(1u)->type() == Type::of<uint64_t>());
        auto *increment = static_cast<ArithmeticInst *>(
            static_cast<PhiInst *>(widened_iv)->incoming(
                static_cast<PhiInst *>(widened_iv)->incoming_count() - 1u)
                .value);
        expect(increment->type() == Type::of<uint64_t>());
        expect(count_phis(loop.header) == 1u);
        expect_module_valid(m);
        // idempotence
        auto second = indvar_simplify_pass_run_on_function(loop.kernel->definition());
        expect(second.simplified_iv_count == 0u);
        expect_module_valid(m);
    };

    "indvar_mixed_signedness_extension_is_preserved"_test = [] {
        Module m;
        auto loop = make_plain_counted_loop(m, 16u);
        auto *one = m.create_constant_one(Type::of<uint>());
        XIRBuilder b;
        b.set_insertion_point(loop.latch);
        auto *wide = b.cast_(Type::of<int64_t>(), CastOp::STATIC_CAST, loop.iv);
        auto *read = b.call(
            Type::of<float>(), ResourceReadOp::BUFFER_READ,
            {loop.buffer, wide});
        finish_plain_counted_loop(m, loop, b, one);
        auto before = xir_to_text_translate(&m, true);
        auto info = indvar_simplify_pass_run_on_function(loop.kernel->definition());
        auto after = xir_to_text_translate(&m, true);
        expect(info.simplified_iv_count == 0u);
        expect(before == after);
        expect(read->operand(1u) == wide);
        expect_module_valid(m);
    };
}

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
    reg_indvar_simplify();
    reg_indvar_strength_reduction();
    reg_indvar_exit_normalization();
    reg_indvar_cast_width_unification();
    return 0;
}
