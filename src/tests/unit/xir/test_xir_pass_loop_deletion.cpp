// Tests for the XIR loop-deletion pass.
// This test covers:
// - zero-trip structured loops (constant comparison and constant condition)
// - zero-trip simple loops (`$while (false)` and a statically taken `break` arm)
// - one-trip structured loops, including a side-effecting body store
// - negative one-trip cases (continue / break inside the body)
// - dead finite constant-trip loops and the negative dead-loop cases
// - null, bodyless, and empty-module inputs plus idempotence

#include "ut/ut.hpp"
#include <luisa/core/logging.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/function.h>
#include <luisa/xir/module.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/break.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/continue.h>
#include <luisa/xir/instructions/if.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/passes/loop_deletion.h>
#include <luisa/xir/translators/xir2text.h>
#include <luisa/xir/verifier.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;

namespace {

[[nodiscard]] size_t count_blocks(FunctionDefinition *def) noexcept {
    auto count = size_t{0u};
    for (auto *block : def->basic_blocks()) {
        static_cast<void>(block);
        count++;
    }
    return count;
}

[[nodiscard]] size_t count_instructions(FunctionDefinition *def,
                                        DerivedInstructionTag tag) noexcept {
    auto count = size_t{0u};
    def->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst->derived_instruction_tag() == tag) { count++; }
    });
    return count;
}

void expect_module_valid(Module &m) noexcept {
    auto verification = xir_verify_module(&m);
    expect(verification.succeeded())
        << (verification.errors.empty() ? "unknown XIR verification error" :
                                          verification.errors.front().message.c_str());
}

// owner -> loop { prepare, body, update }, merge
struct LoopFixture {
    Module m;
    BasicBlock *owner;
    KernelFunction *kernel;
    LoopInst *loop{nullptr};
    BasicBlock *prepare{nullptr};
    BasicBlock *lbody{nullptr};
    BasicBlock *update{nullptr};
    BasicBlock *merge{nullptr};
    XIRBuilder b;

    LoopFixture() {
        kernel = m.create_kernel();
        owner = kernel->create_body_block();
        b.set_insertion_point(owner);
        loop = b.loop();
        prepare = loop->create_prepare_block();
        lbody = loop->create_body_block();
        update = loop->create_update_block();
        merge = loop->create_merge_block();
    }
};

// prepare { iv = phi(owner: 0u); cond = iv < 1u (or `bound`); cond_br(cond, body, merge) }
// body    { ... }
// update  { next = iv + stride; br prepare }
// merge   { return }
struct CountedLoopFixture : LoopFixture {
    PhiInst *iv{nullptr};

    explicit CountedLoopFixture(uint32_t bound, uint32_t stride = 1u) {
        b.set_insertion_point(prepare);
        auto *zero = m.create_constant_zero(Type::of<uint>());
        auto *bound_value = m.create_constant(Type::of<uint>(), &bound);
        auto *stride_value = m.create_constant(Type::of<uint>(), &stride);
        iv = b.phi(Type::of<uint>(), {{zero, owner}});
        auto *condition = b.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {iv, bound_value});
        b.cond_br(condition, lbody, merge);
        b.set_insertion_point(update);
        auto *next = b.call(
            Type::of<uint>(), ArithmeticOp::BINARY_ADD, {iv, stride_value});
        b.br(prepare);
        iv->add_incoming(next, update);
    }
};

}// namespace

void reg_loop_deletion_zero_trip() {

    "loop_deletion_null_inputs_are_noops"_test = [] {
        auto info = loop_deletion_pass_run_on_function(nullptr);
        expect(!info.changed());
        auto module_info = loop_deletion_pass_run_on_module(nullptr);
        expect(!module_info.changed());
    };

    "loop_deletion_empty_module_is_a_noop"_test = [] {
        Module m;
        auto info = loop_deletion_pass_run_on_module(&m);
        expect(!info.changed());
        expect_module_valid(m);
    };

    "loop_deletion_bodyless_function_is_a_noop"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto info = loop_deletion_pass_run_on_function(kernel->definition());
        expect(!info.changed());
        // A bodyless definition is intentionally not verifier-clean, so only the
        // pass result is asserted here.
    };

    "loop_deletion_removes_statically_false_counted_loop"_test = [] {
        CountedLoopFixture fix{0u};
        auto &m = fix.m;
        auto *def = fix.kernel->definition();
        fix.b.set_insertion_point(fix.lbody);
        fix.b.br(fix.update);
        fix.b.set_insertion_point(fix.merge);
        fix.b.return_void();
        auto loop_locked = fix.loop->lock_into<Instruction>();
        auto blocks_before = count_blocks(def);

        auto info = loop_deletion_pass_run_on_function(def);
        expect(info.deleted_zero_trip_loop_count == 1u);
        expect(info.simplified_one_trip_loop_count == 0u);
        expect(info.deleted_dead_loop_count == 0u);
        expect(!loop_locked->is_linked());
        // owner now branches directly to the merge block
        expect(fix.owner->terminator()->isa<BranchInst>());
        auto *branch = static_cast<BranchInst *>(fix.owner->terminator());
        expect(branch->target_block() == fix.merge);
        expect(count_blocks(def) == blocks_before - 3u);
        expect_module_valid(m);
        // idempotence
        auto second = loop_deletion_pass_run_on_function(def);
        expect(!second.changed());
        expect_module_valid(m);
    };

    "loop_deletion_removes_constant_false_conditional_header"_test = [] {
        LoopFixture fix;
        auto &m = fix.m;
        auto *def = fix.kernel->definition();
        fix.b.set_insertion_point(fix.prepare);
        auto *f = m.create_constant_zero(Type::of<bool>());
        fix.b.cond_br(f, fix.lbody, fix.merge);
        fix.b.set_insertion_point(fix.lbody);
        fix.b.br(fix.update);
        fix.b.set_insertion_point(fix.update);
        fix.b.br(fix.prepare);
        fix.b.set_insertion_point(fix.merge);
        fix.b.return_void();

        auto info = loop_deletion_pass_run_on_function(def);
        expect(info.deleted_zero_trip_loop_count == 1u);
        expect(fix.owner->terminator()->isa<BranchInst>());
        expect(static_cast<BranchInst *>(fix.owner->terminator())
                   ->target_block() == fix.merge);
        expect_module_valid(m);
    };

    "loop_deletion_removes_statically_true_comparison_header"_test = [] {
        // `3u < 0u` is already false before constant folding runs.
        LoopFixture fix;
        auto &m = fix.m;
        auto *def = fix.kernel->definition();
        fix.b.set_insertion_point(fix.prepare);
        uint32_t three = 3u;
        uint32_t zero_value = 0u;
        auto *lhs = m.create_constant(Type::of<uint>(), &three);
        auto *rhs = m.create_constant(Type::of<uint>(), &zero_value);
        auto *condition = fix.b.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {lhs, rhs});
        fix.b.cond_br(condition, fix.lbody, fix.merge);
        fix.b.set_insertion_point(fix.lbody);
        fix.b.br(fix.update);
        fix.b.set_insertion_point(fix.update);
        fix.b.br(fix.prepare);
        fix.b.set_insertion_point(fix.merge);
        fix.b.return_void();

        auto info = loop_deletion_pass_run_on_function(def);
        expect(info.deleted_zero_trip_loop_count == 1u);
        expect_module_valid(m);
    };

    "loop_deletion_removes_immediately_breaking_simple_loop"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *owner = kernel->create_body_block();
        auto *def = kernel->definition();
        XIRBuilder b;
        b.set_insertion_point(owner);
        auto *loop = b.simple_loop();
        auto *body = loop->create_body_block();
        auto *merge = loop->create_merge_block();
        b.set_insertion_point(body);
        auto *f = m.create_constant_zero(Type::of<bool>());
        // `$while (false)` leaves the loop on the first check.
        b.cond_br(f, body, merge);
        b.set_insertion_point(merge);
        b.return_void();
        auto loop_locked = loop->lock_into<Instruction>();

        auto info = loop_deletion_pass_run_on_function(def);
        expect(info.deleted_zero_trip_loop_count == 1u);
        expect(!loop_locked->is_linked());
        expect(owner->terminator()->isa<BranchInst>());
        expect(static_cast<BranchInst *>(owner->terminator())->target_block() == merge);
        expect_module_valid(m);
    };

    "loop_deletion_removes_simple_loop_with_statically_taken_break_arm"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *owner = kernel->create_body_block();
        auto *def = kernel->definition();
        XIRBuilder b;
        b.set_insertion_point(owner);
        auto *loop = b.simple_loop();
        auto *body = loop->create_body_block();
        auto *merge = loop->create_merge_block();
        b.set_insertion_point(body);
        auto *f = m.create_constant_zero(Type::of<bool>());
        auto *if_inst = b.if_(f);
        auto *untaken_arm = if_inst->create_true_block();
        auto *taken_arm = if_inst->create_false_block();
        if_inst->set_merge_block(merge);
        b.set_insertion_point(untaken_arm);
        b.br(body);
        b.set_insertion_point(taken_arm);
        b.break_(merge);
        b.set_insertion_point(merge);
        b.return_void();

        auto info = loop_deletion_pass_run_on_function(def);
        expect(info.deleted_zero_trip_loop_count == 1u);
        expect(owner->terminator()->isa<BranchInst>());
        expect(static_cast<BranchInst *>(owner->terminator())->target_block() == merge);
        expect_module_valid(m);
    };

    "loop_deletion_maps_zero_trip_merge_phi_to_the_preheader_value"_test = [] {
        CountedLoopFixture fix{0u};
        auto &m = fix.m;
        auto *def = fix.kernel->definition();
        fix.b.set_insertion_point(fix.owner->instructions().head_sentinel());
        auto *slot = fix.b.alloca_local(Type::of<uint>());
        fix.b.set_insertion_point(fix.lbody);
        fix.b.br(fix.update);
        fix.b.set_insertion_point(fix.merge->instructions().head_sentinel());
        auto *live_out = fix.b.phi(
            Type::of<uint>(), {{fix.iv, fix.prepare}});
        fix.b.set_insertion_point(fix.merge);
        auto *store = fix.b.store(slot, live_out);
        fix.b.return_void();
        auto store_locked = store->lock_into<Instruction>();

        auto info = loop_deletion_pass_run_on_function(def);
        expect(info.deleted_zero_trip_loop_count == 1u);
        expect(store_locked->is_linked());
        // The merge PHI now takes the induction variable's preheader value from
        // the loop owner block.
        expect(live_out->incoming_count() == 1u);
        expect(live_out->incoming(0u).block == fix.owner);
        expect(live_out->incoming(0u).value->isa<Constant>());
        expect(static_cast<Constant *>(live_out->incoming(0u).value)
                   ->as<uint32_t>() == 0u);
        expect(store->value() == live_out);
        expect_module_valid(m);
    };

    "loop_deletion_maps_one_trip_merge_phi_to_the_update_value"_test = [] {
        CountedLoopFixture fix{1u};
        auto &m = fix.m;
        auto *def = fix.kernel->definition();
        fix.b.set_insertion_point(fix.owner->instructions().head_sentinel());
        auto *slot = fix.b.alloca_local(Type::of<uint>());
        fix.b.set_insertion_point(fix.lbody);
        fix.b.br(fix.update);
        fix.b.set_insertion_point(fix.merge->instructions().head_sentinel());
        auto *live_out = fix.b.phi(
            Type::of<uint>(), {{fix.iv, fix.prepare}});
        fix.b.set_insertion_point(fix.merge);
        auto *store = fix.b.store(slot, live_out);
        fix.b.return_void();

        auto info = loop_deletion_pass_run_on_function(def);
        expect(info.simplified_one_trip_loop_count == 1u);
        expect(live_out->incoming_count() == 1u);
        expect(live_out->incoming(0u).block == fix.update);
        expect(live_out->incoming(0u).value->isa<ArithmeticInst>());
        expect(store->value() == live_out);
        expect(fix.update->terminator()->isa<BranchInst>());
        expect(static_cast<BranchInst *>(fix.update->terminator())
                   ->target_block() == fix.merge);
        expect_module_valid(m);
    };

    "loop_deletion_keeps_simple_loop_with_side_effecting_body"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *owner = kernel->create_body_block();
        auto *def = kernel->definition();
        XIRBuilder b;
        b.set_insertion_point(owner);
        auto *slot = b.alloca_local(Type::of<uint>());
        auto *loop = b.simple_loop();
        auto *body = loop->create_body_block();
        auto *merge = loop->create_merge_block();
        b.set_insertion_point(body);
        auto *one = m.create_constant_one(Type::of<uint>());
        b.store(slot, one);
        b.break_(merge);
        b.set_insertion_point(merge);
        b.return_void();
        auto before = xir_to_text_translate(&m, true);

        auto info = loop_deletion_pass_run_on_function(def);
        auto after = xir_to_text_translate(&m, true);
        expect(!info.changed());
        expect(before == after);
        expect_module_valid(m);
    };
}

void reg_loop_deletion_one_trip() {

    "loop_deletion_simplifies_one_trip_loop_and_keeps_side_effects"_test = [] {
        CountedLoopFixture fix{1u};
        auto &m = fix.m;
        auto *def = fix.kernel->definition();
        // A local slot allocated before the loop must survive.
        fix.b.set_insertion_point(fix.owner->instructions().head_sentinel());
        auto *slot = fix.b.alloca_local(Type::of<uint>());
        fix.b.set_insertion_point(fix.lbody);
        uint32_t value = 42u;
        auto *constant = m.create_constant(Type::of<uint>(), &value);
        auto *store = fix.b.store(slot, constant);
        fix.b.br(fix.update);
        fix.b.set_insertion_point(fix.merge);
        fix.b.return_void();
        auto store_locked = store->lock_into<Instruction>();
        auto loop_locked = fix.loop->lock_into<Instruction>();
        auto prepare_locked = fix.prepare->lock_into<BasicBlock>();

        auto info = loop_deletion_pass_run_on_function(def);
        expect(info.simplified_one_trip_loop_count == 1u);
        expect(info.deleted_zero_trip_loop_count == 0u);
        expect(info.deleted_dead_loop_count == 0u);
        expect(!loop_locked->is_linked());
        expect(!prepare_locked->is_linked());
        // The single body execution is preserved exactly once.
        expect(store_locked->is_linked());
        expect(count_instructions(def, DerivedInstructionTag::STORE) == 1u);
        expect(fix.owner->terminator()->isa<BranchInst>());
        expect(static_cast<BranchInst *>(fix.owner->terminator())->target_block() == fix.lbody);
        expect(fix.update->terminator()->isa<BranchInst>());
        expect(static_cast<BranchInst *>(fix.update->terminator())->target_block() == fix.merge);
        expect_module_valid(m);
        // idempotence
        auto second = loop_deletion_pass_run_on_function(def);
        expect(!second.changed());
        expect_module_valid(m);
    };

    "loop_deletion_keeps_one_trip_loop_with_continue"_test = [] {
        LoopFixture fix;
        auto &m = fix.m;
        auto *def = fix.kernel->definition();
        fix.b.set_insertion_point(fix.prepare);
        auto *zero = m.create_constant_zero(Type::of<uint>());
        auto *one = m.create_constant_one(Type::of<uint>());
        auto *iv = fix.b.phi(Type::of<uint>(), {{zero, fix.owner}});
        auto *condition = fix.b.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {iv, one});
        fix.b.cond_br(condition, fix.lbody, fix.merge);
        fix.b.set_insertion_point(fix.lbody);
        // The canonical continue target is the update block; the pass must still
        // refuse to simplify a body that leaves early.
        fix.b.continue_(fix.update);
        fix.b.set_insertion_point(fix.update);
        auto *next = fix.b.call(
            Type::of<uint>(), ArithmeticOp::BINARY_ADD, {iv, one});
        iv->add_incoming(next, fix.update);
        fix.b.br(fix.prepare);
        fix.b.set_insertion_point(fix.merge);
        fix.b.return_void();
        auto before = xir_to_text_translate(&m, true);

        auto info = loop_deletion_pass_run_on_function(def);
        auto after = xir_to_text_translate(&m, true);
        expect(!info.changed());
        expect(before == after);
        expect_module_valid(m);
    };

    "loop_deletion_keeps_one_trip_loop_with_break"_test = [] {
        LoopFixture fix;
        auto &m = fix.m;
        auto *def = fix.kernel->definition();
        fix.b.set_insertion_point(fix.prepare);
        auto *zero = m.create_constant_zero(Type::of<uint>());
        auto *one = m.create_constant_one(Type::of<uint>());
        auto *iv = fix.b.phi(Type::of<uint>(), {{zero, fix.owner}});
        auto *condition = fix.b.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {iv, one});
        fix.b.cond_br(condition, fix.lbody, fix.merge);
        fix.b.set_insertion_point(fix.lbody);
        fix.b.break_(fix.merge);
        fix.b.set_insertion_point(fix.update);
        auto *next = fix.b.call(
            Type::of<uint>(), ArithmeticOp::BINARY_ADD, {iv, one});
        iv->add_incoming(next, fix.update);
        fix.b.br(fix.prepare);
        fix.b.set_insertion_point(fix.merge);
        fix.b.return_void();
        auto before = xir_to_text_translate(&m, true);

        auto info = loop_deletion_pass_run_on_function(def);
        auto after = xir_to_text_translate(&m, true);
        expect(!info.changed());
        expect(before == after);
        expect_module_valid(m);
    };
}

void reg_loop_deletion_dead_loop() {

    "loop_deletion_removes_dead_constant_trip_loop"_test = [] {
        CountedLoopFixture fix{4u};
        auto &m = fix.m;
        auto *def = fix.kernel->definition();
        fix.b.set_insertion_point(fix.lbody);
        uint32_t scale_value = 3u;
        auto *scale = m.create_constant(Type::of<uint>(), &scale_value);
        auto *scaled = fix.b.call(
            Type::of<uint>(), ArithmeticOp::BINARY_MUL, {fix.iv, scale});
        static_cast<void>(scaled);
        fix.b.br(fix.update);
        fix.b.set_insertion_point(fix.merge);
        fix.b.return_void();
        auto loop_locked = fix.loop->lock_into<Instruction>();
        auto blocks_before = count_blocks(def);

        auto info = loop_deletion_pass_run_on_function(def);
        expect(info.deleted_dead_loop_count == 1u);
        expect(info.deleted_zero_trip_loop_count == 0u);
        expect(!loop_locked->is_linked());
        expect(count_blocks(def) == blocks_before - 3u);
        expect(fix.owner->terminator()->isa<BranchInst>());
        expect(static_cast<BranchInst *>(fix.owner->terminator())
                   ->target_block() == fix.merge);
        expect_module_valid(m);
    };

    "loop_deletion_deletes_nested_dead_loops_inner_first"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *owner = kernel->create_body_block();
        auto *def = kernel->definition();
        XIRBuilder b;
        b.set_insertion_point(owner);
        auto *outer = b.loop();
        auto *outer_prepare = outer->create_prepare_block();
        auto *outer_body = outer->create_body_block();
        auto *outer_update = outer->create_update_block();
        auto *outer_merge = outer->create_merge_block();
        auto *zero = m.create_constant_zero(Type::of<uint>());
        auto *one = m.create_constant_one(Type::of<uint>());
        uint32_t outer_bound_value = 4u;
        auto *outer_bound = m.create_constant(Type::of<uint>(), &outer_bound_value);
        b.set_insertion_point(outer_prepare);
        auto *outer_iv = b.phi(Type::of<uint>(), {{zero, owner}});
        auto *outer_condition = b.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {outer_iv, outer_bound});
        b.cond_br(outer_condition, outer_body, outer_merge);
        // The inner loop is the terminator of the outer body.
        b.set_insertion_point(outer_body);
        auto *inner = b.loop();
        auto *inner_prepare = inner->create_prepare_block();
        auto *inner_body = inner->create_body_block();
        auto *inner_update = inner->create_update_block();
        auto *inner_merge = inner->create_merge_block();
        uint32_t inner_bound_value = 2u;
        auto *inner_bound = m.create_constant(Type::of<uint>(), &inner_bound_value);
        b.set_insertion_point(inner_prepare);
        auto *inner_iv = b.phi(Type::of<uint>(), {{zero, outer_body}});
        auto *inner_condition = b.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {inner_iv, inner_bound});
        b.cond_br(inner_condition, inner_body, inner_merge);
        b.set_insertion_point(inner_body);
        uint32_t scale_value = 3u;
        auto *scale = m.create_constant(Type::of<uint>(), &scale_value);
        static_cast<void>(b.call(
            Type::of<uint>(), ArithmeticOp::BINARY_MUL, {inner_iv, scale}));
        b.br(inner_update);
        b.set_insertion_point(inner_update);
        inner_iv->add_incoming(
            b.call(Type::of<uint>(), ArithmeticOp::BINARY_ADD, {inner_iv, one}),
            inner_update);
        b.br(inner_prepare);
        b.set_insertion_point(inner_merge);
        b.br(outer_update);
        b.set_insertion_point(outer_update);
        outer_iv->add_incoming(
            b.call(Type::of<uint>(), ArithmeticOp::BINARY_ADD, {outer_iv, one}),
            outer_update);
        b.br(outer_prepare);
        b.set_insertion_point(outer_merge);
        b.return_void();
        auto before_blocks = count_blocks(def);

        auto info = loop_deletion_pass_run_on_function(def);
        expect(info.deleted_dead_loop_count == 2u);
        // The inner loop removes three blocks, the outer loop removes its four
        // remaining region blocks.
        expect(count_blocks(def) == before_blocks - 7u);
        expect(owner->terminator()->isa<BranchInst>());
        expect(static_cast<BranchInst *>(owner->terminator())
                   ->target_block() == outer_merge);
        expect_module_valid(m);
    };

    "loop_deletion_keeps_dead_loop_with_store"_test = [] {
        CountedLoopFixture fix{4u};
        auto &m = fix.m;
        auto *def = fix.kernel->definition();
        fix.b.set_insertion_point(fix.owner->instructions().head_sentinel());
        auto *slot = fix.b.alloca_local(Type::of<uint>());
        fix.b.set_insertion_point(fix.lbody);
        auto *one = m.create_constant_one(Type::of<uint>());
        fix.b.store(slot, one);
        fix.b.br(fix.update);
        fix.b.set_insertion_point(fix.merge);
        fix.b.return_void();
        auto before = xir_to_text_translate(&m, true);

        auto info = loop_deletion_pass_run_on_function(def);
        auto after = xir_to_text_translate(&m, true);
        expect(!info.changed());
        expect(before == after);
        expect_module_valid(m);
    };

    "loop_deletion_keeps_dead_loop_with_barrier"_test = [] {
        CountedLoopFixture fix{4u};
        auto &m = fix.m;
        auto *def = fix.kernel->definition();
        fix.b.set_insertion_point(fix.lbody);
        fix.b.synchronize_block();
        fix.b.br(fix.update);
        fix.b.set_insertion_point(fix.merge);
        fix.b.return_void();
        auto before = xir_to_text_translate(&m, true);

        auto info = loop_deletion_pass_run_on_function(def);
        auto after = xir_to_text_translate(&m, true);
        expect(!info.changed());
        expect(before == after);
        expect_module_valid(m);
    };

    "loop_deletion_keeps_dead_loop_with_call"_test = [] {
        CountedLoopFixture fix{4u};
        auto &m = fix.m;
        auto *def = fix.kernel->definition();
        auto *callee = m.create_callable(nullptr);
        auto *callee_body = callee->create_body_block();
        XIRBuilder callee_builder;
        callee_builder.set_insertion_point(callee_body);
        callee_builder.return_void();
        fix.b.set_insertion_point(fix.lbody);
        fix.b.call(nullptr, callee, {});
        fix.b.br(fix.update);
        fix.b.set_insertion_point(fix.merge);
        fix.b.return_void();
        auto before = xir_to_text_translate(&m, true);

        auto info = loop_deletion_pass_run_on_function(def);
        auto after = xir_to_text_translate(&m, true);
        expect(!info.changed());
        expect(before == after);
        expect_module_valid(m);
    };

    "loop_deletion_keeps_dead_loop_with_live_out_phi"_test = [] {
        CountedLoopFixture fix{4u};
        auto &m = fix.m;
        auto *def = fix.kernel->definition();
        fix.b.set_insertion_point(fix.owner->instructions().head_sentinel());
        auto *slot = fix.b.alloca_local(Type::of<uint>());
        fix.b.set_insertion_point(fix.lbody);
        fix.b.br(fix.update);
        fix.b.set_insertion_point(fix.merge->instructions().head_sentinel());
        auto *live_out = fix.b.phi(Type::of<uint>(), {{fix.iv, fix.prepare}});
        fix.b.set_insertion_point(fix.merge);
        fix.b.store(slot, live_out);
        fix.b.return_void();
        auto before = xir_to_text_translate(&m, true);

        auto info = loop_deletion_pass_run_on_function(def);
        auto after = xir_to_text_translate(&m, true);
        expect(!info.changed());
        expect(before == after);
        expect_module_valid(m);
    };

    "loop_deletion_keeps_loop_with_unknown_trip_count"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *owner = kernel->create_body_block();
        auto *def = kernel->definition();
        auto *bound = kernel->create_value_argument(Type::of<uint>());
        XIRBuilder b;
        b.set_insertion_point(owner);
        auto *loop = b.loop();
        auto *prepare = loop->create_prepare_block();
        auto *body = loop->create_body_block();
        auto *update = loop->create_update_block();
        auto *merge = loop->create_merge_block();
        b.set_insertion_point(prepare);
        auto *zero = m.create_constant_zero(Type::of<uint>());
        auto *one = m.create_constant_one(Type::of<uint>());
        auto *iv = b.phi(Type::of<uint>(), {{zero, owner}});
        auto *condition = b.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {iv, bound});
        b.cond_br(condition, body, merge);
        b.set_insertion_point(body);
        b.br(update);
        b.set_insertion_point(update);
        auto *next = b.call(Type::of<uint>(), ArithmeticOp::BINARY_ADD, {iv, one});
        iv->add_incoming(next, update);
        b.br(prepare);
        b.set_insertion_point(merge);
        b.return_void();
        auto before = xir_to_text_translate(&m, true);

        auto info = loop_deletion_pass_run_on_function(def);
        auto after = xir_to_text_translate(&m, true);
        expect(!info.changed());
        expect(before == after);
        expect_module_valid(m);
    };

    "loop_deletion_keeps_annotated_loop"_test = [] {
        CountedLoopFixture fix{4u};
        auto &m = fix.m;
        auto *def = fix.kernel->definition();
        fix.b.set_insertion_point(fix.lbody);
        uint32_t scale_value = 3u;
        auto *scale = m.create_constant(Type::of<uint>(), &scale_value);
        static_cast<void>(fix.b.call(
            Type::of<uint>(), ArithmeticOp::BINARY_MUL, {fix.iv, scale}));
        fix.b.br(fix.update);
        fix.b.set_insertion_point(fix.merge);
        fix.b.return_void();
        fix.loop->add_comment("keep this loop");
        auto before = xir_to_text_translate(&m, true);

        auto info = loop_deletion_pass_run_on_function(def);
        auto after = xir_to_text_translate(&m, true);
        expect(!info.changed());
        expect(before == after);
        expect_module_valid(m);
    };

    "loop_deletion_module_runs_every_function"_test = [] {
        Module m;
        constexpr size_t kernel_count = 2u;
        for (auto i = 0u; i < kernel_count; ++i) {
            auto *kernel = m.create_kernel();
            auto *owner = kernel->create_body_block();
            auto *def = kernel->definition();
            XIRBuilder b;
            b.set_insertion_point(owner);
            auto *loop = b.loop();
            auto *prepare = loop->create_prepare_block();
            auto *body = loop->create_body_block();
            auto *update = loop->create_update_block();
            auto *merge = loop->create_merge_block();
            b.set_insertion_point(prepare);
            auto *f = m.create_constant_zero(Type::of<bool>());
            b.cond_br(f, body, merge);
            b.set_insertion_point(body);
            b.br(update);
            b.set_insertion_point(update);
            b.br(prepare);
            b.set_insertion_point(merge);
            b.return_void();
        }
        auto info = loop_deletion_pass_run_on_module(&m);
        expect(info.deleted_zero_trip_loop_count == kernel_count);
        expect_module_valid(m);
    };

    "loop_deletion_zero_trip_while_with_continue_backedge"_test = [] {
        // Real `$while (false)` shape: IfInst takes break arm on iteration 0,
        // while the dead merge/body block ends with ContinueInst(body).
        Module m;
        auto *kernel = m.create_kernel();
        auto *owner = kernel->create_body_block();
        auto *def = kernel->definition();
        XIRBuilder b;
        b.set_insertion_point(owner);
        auto *sink = b.alloca_local(Type::of<int>());
        auto *loop = b.simple_loop();
        auto *body = loop->create_body_block();
        auto *merge = loop->create_merge_block();

        b.set_insertion_point(body);
        uint32_t three = 3u;
        uint32_t seven = 7u;
        auto *c3 = m.create_constant(Type::of<uint>(), &three);
        auto *c7 = m.create_constant(Type::of<uint>(), &seven);
        auto *cond = b.call(Type::of<bool>(), ArithmeticOp::BINARY_GREATER, {c3, c7});
        auto *if_inst = b.if_(cond);
        auto *true_arm = if_inst->create_true_block();
        auto *false_arm = if_inst->create_false_block();
        auto *if_merge = if_inst->create_merge_block();

        b.set_insertion_point(true_arm);
        b.br(if_merge);
        b.set_insertion_point(false_arm);
        b.break_(merge);
        b.set_insertion_point(if_merge);
        int32_t val = 99;
        b.store(sink, m.create_constant(Type::of<int>(), &val));
        b.continue_(body);

        b.set_insertion_point(merge);
        b.return_void();

        auto info = loop_deletion_pass_run_on_function(def);
        expect(info.deleted_zero_trip_loop_count == 1u);
        expect_module_valid(m);
        size_t loop_count = 0u;
        size_t store_count = 0u;
        def->traverse_instructions([&](Instruction *inst) noexcept {
            if (inst->isa<SimpleLoopInst>()) { ++loop_count; }
            if (inst->isa<StoreInst>()) { ++store_count; }
        });
        expect(loop_count == 0u);
        expect(store_count == 0u);
        expect(!loop_deletion_pass_run_on_function(def).changed());
    };

    "loop_deletion_one_trip_negated_condition"_test = [] {
        // Guard against double-negation when `!(iv < 1)` exits on true.
        Module m;
        auto *kernel = m.create_kernel();
        auto *owner = kernel->create_body_block();
        auto *def = kernel->definition();
        XIRBuilder b;
        b.set_insertion_point(owner);
        auto *sink = b.alloca_local(Type::of<uint>());
        auto *loop = b.loop();
        auto *prepare = loop->create_prepare_block();
        auto *body = loop->create_body_block();
        auto *update = loop->create_update_block();
        auto *merge = loop->create_merge_block();

        b.set_insertion_point(prepare);
        auto *c0 = m.create_constant_zero(Type::of<uint>());
        auto *c1 = m.create_constant_one(Type::of<uint>());
        auto *iv = b.phi(Type::of<uint>(), {{c0, owner}});
        auto *lt = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {iv, c1});
        auto *not_lt = b.call(Type::of<bool>(), ArithmeticOp::UNARY_BIT_NOT, {lt});
        // True exits to merge, false enters body: equivalent to `iv < 1` -> 1 trip.
        b.cond_br(not_lt, merge, body);

        b.set_insertion_point(body);
        b.store(sink, iv);
        b.br(update);

        b.set_insertion_point(update);
        auto *next = b.call(Type::of<uint>(), ArithmeticOp::BINARY_ADD, {iv, c1});
        iv->add_incoming(next, update);
        b.br(prepare);

        b.set_insertion_point(merge);
        b.return_void();

        auto info = loop_deletion_pass_run_on_function(def);
        expect(info.simplified_one_trip_loop_count == 1u);
        expect(info.deleted_zero_trip_loop_count == 0u);
        expect_module_valid(m);
        size_t loop_count = 0u;
        size_t store_count = 0u;
        def->traverse_instructions([&](Instruction *inst) noexcept {
            if (inst->isa<LoopInst>()) { ++loop_count; }
            if (inst->isa<StoreInst>()) { ++store_count; }
        });
        expect(loop_count == 0u);
        expect(store_count == 1u);
    };

    "loop_deletion_negated_argument_condition_does_not_crash"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *arg = kernel->create_value_argument(Type::of<bool>());
        auto *owner = kernel->create_body_block();
        auto *def = kernel->definition();
        XIRBuilder b;
        b.set_insertion_point(owner);
        auto *sink = b.alloca_local(Type::of<uint>());
        auto *loop = b.loop();
        auto *prepare = loop->create_prepare_block();
        auto *body = loop->create_body_block();
        auto *update = loop->create_update_block();
        auto *merge = loop->create_merge_block();

        b.set_insertion_point(prepare);
        auto *not_arg = b.call(Type::of<bool>(), ArithmeticOp::UNARY_BIT_NOT, {arg});
        auto *not_not_arg = b.call(Type::of<bool>(), ArithmeticOp::UNARY_BIT_NOT, {not_arg});
        b.cond_br(not_not_arg, body, merge);

        b.set_insertion_point(body);
        b.store(sink, m.create_constant_one(Type::of<uint>()));
        b.br(update);

        b.set_insertion_point(update);
        b.br(prepare);

        b.set_insertion_point(merge);
        b.return_void();

        auto info = loop_deletion_pass_run_on_function(def);
        expect(!info.changed());
        expect_module_valid(m);
    };

    "loop_deletion_negated_constant_false_continuing_header_does_not_crash"_test = [] {
        LoopFixture fix;
        auto &m = fix.m;
        auto *def = fix.kernel->definition();
        fix.b.set_insertion_point(fix.owner->instructions().head_sentinel());
        auto *sink = fix.b.alloca_local(Type::of<uint>());

        fix.b.set_insertion_point(fix.prepare);
        auto *f = m.create_constant_zero(Type::of<bool>());
        auto *not_f = fix.b.call(Type::of<bool>(), ArithmeticOp::UNARY_BIT_NOT, {f});
        fix.b.cond_br(not_f, fix.lbody, fix.merge);

        fix.b.set_insertion_point(fix.lbody);
        fix.b.store(sink, m.create_constant_one(Type::of<uint>()));
        fix.b.br(fix.update);

        fix.b.set_insertion_point(fix.update);
        fix.b.br(fix.prepare);

        fix.b.set_insertion_point(fix.merge);
        fix.b.return_void();

        auto info = loop_deletion_pass_run_on_function(def);
        expect(!info.changed());
        expect_module_valid(m);
    };
}

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    reg_loop_deletion_zero_trip();
    reg_loop_deletion_one_trip();
    reg_loop_deletion_dead_loop();
    return 0;
}
