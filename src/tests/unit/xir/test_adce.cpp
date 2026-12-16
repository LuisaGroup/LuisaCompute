// Test for XIR post-dominance-based aggressive dead code elimination (ADCE).
// This test covers:
// - dead diamond elimination and dead instruction cleanup
// - dead self-referential PHI cycle removal inside live loops
// - dead provably-finite loop / PHI cycle elimination in dead branches
// - potentially infinite loop preservation
// - live seeding of convergent, memory, and implicit-LOD sample operations
// - live PHI preservation vs dead PHI branch elimination
// - structured CFG and coroutine fail-closed rejection
// - restructure_cfg compatibility after ADCE

#include "ut/ut.hpp"

#include <luisa/ast/type_registry.h>
#include <luisa/core/logging.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/adce.h>
#include <luisa/xir/passes/restructure_cfg.h>
#include <luisa/xir/verifier.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

[[nodiscard]] size_t count_instructions(
    FunctionDefinition *def, DerivedInstructionTag tag) noexcept {
    size_t count = 0u;
    def->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst->derived_instruction_tag() == tag) { ++count; }
    });
    return count;
}

[[nodiscard]] size_t count_blocks(FunctionDefinition *def) noexcept {
    size_t count = 0u;
    def->traverse_basic_blocks([&](BasicBlock *) noexcept { ++count; });
    return count;
}

[[nodiscard]] KernelFunction *make_kernel_with_body(
    Module &m, BasicBlock *&body) noexcept {
    auto *k = m.create_kernel();
    body = k->create_body_block();
    return k;
}

[[nodiscard]] Constant *int_const(Module &m, int value) noexcept {
    return m.create_constant(Type::of<int>(), &value);
}

}// namespace

void reg_adce() {

    "dead_diamond_collapses_to_unconditional_branch"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *then_block = def->create_basic_block();
        auto *else_block = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *one_i = m.create_constant_one(Type::of<int>());
        auto *two_i = int_const(m, 2);

        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(cond, then_block, else_block);
        b.set_insertion_point(then_block);
        auto *dead_add = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {one_i, two_i});
        b.br(merge);
        b.set_insertion_point(else_block);
        auto *dead_mul = b.call(Type::of<int>(), ArithmeticOp::BINARY_MUL, {one_i, two_i});
        b.br(merge);
        b.set_insertion_point(merge);
        b.return_void();
        (void)dead_add;
        (void)dead_mul;
        expect(xir_verify_module(&m).succeeded());

        auto info = adce_pass_run_on_function(k);
        expect(info.changed());
        expect(info.simplified_branch_count == 1u);
        expect(info.removed_block_count >= 2u);
        expect(count_instructions(def, DerivedInstructionTag::CONDITIONAL_BRANCH) == 0u);
        expect(count_instructions(def, DerivedInstructionTag::ARITHMETIC) == 0u);
        expect(count_instructions(def, DerivedInstructionTag::PHI) == 0u);
        expect(count_blocks(def) <= 2u);
        expect(xir_verify_module(&m).succeeded())
            << "verifier must succeed after dead diamond elimination";

        auto second = adce_pass_run_on_function(k);
        expect(!second.changed())
            << "ADCE must be idempotent";
        expect(xir_verify_module(&m).succeeded());
    };

    "dead_self_referential_phi_cycle_in_live_loop_removed"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *header = def->create_basic_block();
        auto *body = def->create_basic_block();
        auto *exit_block = def->create_basic_block();
        auto *loop_cond = k->create_value_argument(Type::of<bool>());
        auto *zero_u = m.create_constant_zero(Type::of<uint32_t>());
        auto *one_u = m.create_constant_one(Type::of<uint32_t>());

        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(header);
        b.set_insertion_point(header);
        auto *dead_phi = b.phi(Type::of<uint32_t>());
        b.cond_br(loop_cond, body, exit_block);
        b.set_insertion_point(body);
        auto *dead_next = b.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {dead_phi, one_u});
        static_cast<void>(b.synchronize_block());
        b.br(header);
        b.set_insertion_point(exit_block);
        b.return_void();
        dead_phi->add_incoming(zero_u, entry);
        dead_phi->add_incoming(dead_next, body);
        expect(xir_verify_module(&m).succeeded());

        auto info = adce_pass_run_on_function(k);
        expect(info.removed_inst_count >= 2u)
            << "dead PHI cycle instructions must be removed";
        expect(count_instructions(def, DerivedInstructionTag::PHI) == 0u);
        expect(count_instructions(def, DerivedInstructionTag::ARITHMETIC) == 0u);
        expect(count_instructions(def, DerivedInstructionTag::THREAD_GROUP) == 1u)
            << "live loop synchronization must remain";
        expect(count_instructions(def, DerivedInstructionTag::CONDITIONAL_BRANCH) == 1u)
            << "live loop control flow must remain intact";
        expect(xir_verify_module(&m).succeeded());

        auto second = adce_pass_run_on_function(k);
        expect(!second.changed());
        expect(xir_verify_module(&m).succeeded());
    };

    "dead_finite_loop_with_phi_cycle_in_dead_branch_eliminated"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *header = def->create_basic_block();
        auto *latch = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *branch_cond = k->create_value_argument(Type::of<bool>());
        auto *zero_u = m.create_constant_zero(Type::of<uint32_t>());
        auto *one_u = m.create_constant_one(Type::of<uint32_t>());
        uint32_t limit_value = 4u;
        auto *limit_u = m.create_constant(Type::of<uint32_t>(), &limit_value);

        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(branch_cond, header, merge);
        b.set_insertion_point(header);
        auto *induction = b.phi(Type::of<uint32_t>());
        auto *less = b.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {induction, limit_u});
        b.cond_br(less, latch, merge);
        b.set_insertion_point(latch);
        auto *next = b.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {induction, one_u});
        b.br(header);
        b.set_insertion_point(merge);
        b.return_void();
        induction->add_incoming(zero_u, entry);
        induction->add_incoming(next, latch);
        expect(xir_verify_module(&m).succeeded());

        auto info = adce_pass_run_on_function(k);
        expect(info.changed());
        expect(info.simplified_branch_count >= 1u);
        expect(info.removed_block_count >= 2u);
        expect(count_instructions(def, DerivedInstructionTag::PHI) == 0u)
            << "self-referential PHI cycle must be eliminated";
        expect(count_instructions(def, DerivedInstructionTag::CONDITIONAL_BRANCH) == 0u);
        expect(count_instructions(def, DerivedInstructionTag::ARITHMETIC) == 0u);
        expect(xir_verify_module(&m).succeeded());

        auto second = adce_pass_run_on_function(k);
        expect(!second.changed());
        expect(xir_verify_module(&m).succeeded());
    };

    "potentially_infinite_loop_is_preserved"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *header = def->create_basic_block();
        auto *body = def->create_basic_block();
        auto *exit_block = def->create_basic_block();
        auto *loop_cond = k->create_value_argument(Type::of<bool>());

        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(header);
        b.set_insertion_point(header);
        b.cond_br(loop_cond, body, exit_block);
        b.set_insertion_point(body);
        b.br(header);
        b.set_insertion_point(exit_block);
        b.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = adce_pass_run_on_function(k);
        expect(!info.changed())
            << "ADCE must not delete a potentially infinite loop";
        expect(count_instructions(def, DerivedInstructionTag::CONDITIONAL_BRANCH) == 1u);
        expect(count_blocks(def) == 4u);
        expect(xir_verify_module(&m).succeeded());

        auto second = adce_pass_run_on_function(k);
        expect(!second.changed());
        expect(count_blocks(def) == 4u);
    };

    "convergent_and_implicit_lod_guards_remain_live"_test = [] {
        // Each arm holds a single root that must keep the controlling branch
        // live even when its result is unused.
        auto check_guard_survives = [](auto make_effect) {
            Module m;
            BasicBlock *entry;
            auto *k = make_kernel_with_body(m, entry);
            auto *def = k->definition();
            auto *arm = def->create_basic_block();
            auto *merge = def->create_basic_block();
            auto *cond = k->create_value_argument(Type::of<bool>());
            XIRBuilder b;
            b.set_insertion_point(entry);
            b.cond_br(cond, arm, merge);
            b.set_insertion_point(arm);
            auto *effect = make_effect(m, k, b);
            b.br(merge);
            b.set_insertion_point(merge);
            b.return_void();
            expect(xir_verify_module(&m).succeeded());

            auto info = adce_pass_run_on_function(k);
            expect(!info.changed()) << "effectful guard must leave IR unchanged";
            expect(effect->is_linked()) << "effectful instruction must remain live";
            expect(entry->terminator()->isa<ConditionalBranchInst>())
                << "controlling branch must remain live";
            expect(xir_verify_module(&m).succeeded());
        };

        check_guard_survives([](Module &, KernelFunction *, XIRBuilder &b) -> Instruction * {
            return b.synchronize_block();
        });
        check_guard_survives([&](Module &m, KernelFunction *, XIRBuilder &b) -> Instruction * {
            auto *one = m.create_constant_one(Type::of<int>());
            return b.call(Type::of<int>(), ThreadGroupOp::WARP_ACTIVE_SUM, {one});
        });
        check_guard_survives([&](Module &m, KernelFunction *, XIRBuilder &b) -> Instruction * {
            auto *zero = m.create_constant_zero(Type::of<float>());
            return b.raster_quad_ddx(Type::of<float>(), zero);
        });
        check_guard_survives([&](Module &m, KernelFunction *k, XIRBuilder &b) -> Instruction * {
            auto *texture = k->create_resource_argument(
                Type::texture(Type::of<float>(), 2u));
            auto *uv = m.create_constant_zero(Type::of<float2>());
            auto *selector = m.create_constant_zero(Type::of<uint>());
            return b.call(Type::of<float4>(), ResourceQueryOp::TEXTURE2D_SAMPLE,
                          {texture, uv, selector, selector});
        });
    };

    "store_and_resource_write_guards_remain_live"_test = [] {
        {
            Module m;
            BasicBlock *entry;
            auto *k = make_kernel_with_body(m, entry);
            auto *def = k->definition();
            auto *arm = def->create_basic_block();
            auto *merge = def->create_basic_block();
            auto *cond = k->create_value_argument(Type::of<bool>());
            auto *one = m.create_constant_one(Type::of<int>());
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *slot = b.alloca_local(Type::of<int>());
            b.cond_br(cond, arm, merge);
            b.set_insertion_point(arm);
            auto *store = b.store(slot, one);
            b.br(merge);
            b.set_insertion_point(merge);
            b.return_void();
            expect(xir_verify_module(&m).succeeded());

            auto info = adce_pass_run_on_function(k);
            expect(!info.changed());
            expect(store->is_linked());
            expect(slot->is_linked());
            expect(entry->terminator()->isa<ConditionalBranchInst>());
            expect(xir_verify_module(&m).succeeded());
        }
        {
            Module m;
            BasicBlock *entry;
            auto *k = make_kernel_with_body(m, entry);
            auto *def = k->definition();
            auto *arm = def->create_basic_block();
            auto *merge = def->create_basic_block();
            auto *cond = k->create_value_argument(Type::of<bool>());
            auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
            auto *zero_u = m.create_constant_zero(Type::of<uint>());
            auto *one_i = m.create_constant_one(Type::of<int>());
            XIRBuilder b;
            b.set_insertion_point(entry);
            b.cond_br(cond, arm, merge);
            b.set_insertion_point(arm);
            auto *write = b.call(
                ResourceWriteOp::BUFFER_WRITE, {buffer, zero_u, one_i});
            b.br(merge);
            b.set_insertion_point(merge);
            b.return_void();
            expect(xir_verify_module(&m).succeeded());

            auto info = adce_pass_run_on_function(k);
            expect(!info.changed());
            expect(write->is_linked());
            expect(entry->terminator()->isa<ConditionalBranchInst>());
            expect(xir_verify_module(&m).succeeded());
        }
    };

    "live_phi_preserves_branch_and_dead_phi_allows_elimination"_test = [] {
        {
            // Live PHI at the post-dominator must preserve the controlling
            // branch.
            Module m;
            BasicBlock *entry;
            auto *k = make_kernel_with_body(m, entry);
            auto *def = k->definition();
            auto *then_block = def->create_basic_block();
            auto *else_block = def->create_basic_block();
            auto *merge = def->create_basic_block();
            auto *cond = k->create_value_argument(Type::of<bool>());
            auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
            auto *zero_u = m.create_constant_zero(Type::of<uint>());
            auto *one_i = m.create_constant_one(Type::of<int>());
            auto *zero_i = m.create_constant_zero(Type::of<int>());
            XIRBuilder b;
            b.set_insertion_point(entry);
            b.cond_br(cond, then_block, else_block);
            b.set_insertion_point(then_block);
            b.br(merge);
            b.set_insertion_point(else_block);
            b.br(merge);
            b.set_insertion_point(merge);
            auto *phi = b.phi(Type::of<int>());
            b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero_u, phi});
            b.return_void();
            phi->add_incoming(one_i, then_block);
            phi->add_incoming(zero_i, else_block);
            expect(xir_verify_module(&m).succeeded());

            auto info = adce_pass_run_on_function(k);
            expect(!info.changed());
            expect(count_instructions(def, DerivedInstructionTag::PHI) == 1u);
            expect(entry->terminator()->isa<ConditionalBranchInst>())
                << "live PHI must keep the controlling branch live";
            expect(xir_verify_module(&m).succeeded());
        }
        {
            // Dead PHI at the post-dominator allows eliminating the branch.
            Module m;
            BasicBlock *entry;
            auto *k = make_kernel_with_body(m, entry);
            auto *def = k->definition();
            auto *then_block = def->create_basic_block();
            auto *else_block = def->create_basic_block();
            auto *merge = def->create_basic_block();
            auto *cond = k->create_value_argument(Type::of<bool>());
            auto *one_i = m.create_constant_one(Type::of<int>());
            auto *zero_i = m.create_constant_zero(Type::of<int>());
            XIRBuilder b;
            b.set_insertion_point(entry);
            b.cond_br(cond, then_block, else_block);
            b.set_insertion_point(then_block);
            b.br(merge);
            b.set_insertion_point(else_block);
            b.br(merge);
            b.set_insertion_point(merge);
            auto *phi = b.phi(Type::of<int>());
            b.return_void();
            phi->add_incoming(one_i, then_block);
            phi->add_incoming(zero_i, else_block);
            expect(xir_verify_module(&m).succeeded());

            auto info = adce_pass_run_on_function(k);
            expect(info.changed());
            expect(info.simplified_branch_count == 1u);
            expect(info.removed_inst_count >= 1u);
            expect(count_instructions(def, DerivedInstructionTag::PHI) == 0u);
            expect(count_instructions(def, DerivedInstructionTag::CONDITIONAL_BRANCH) == 0u);
            expect(xir_verify_module(&m).succeeded());
            auto second = adce_pass_run_on_function(k);
            expect(!second.changed());
        }
    };

    "structured_cfg_fails_closed"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *cond = k->create_value_argument(Type::of<bool>());
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *if_inst = b.if_(cond);
        auto *true_block = if_inst->create_true_block();
        auto *false_block = if_inst->create_false_block();
        auto *merge_block = if_inst->create_merge_block();
        b.set_insertion_point(true_block);
        b.br(merge_block);
        b.set_insertion_point(false_block);
        b.br(merge_block);
        b.set_insertion_point(merge_block);
        b.return_void();
        expect(xir_verify_module(&m).succeeded());
        auto before_blocks = def->basic_blocks().count_size();
        auto *before_term = body->terminator();

        auto info = adce_pass_run_on_function(k);
        expect(!info.changed());
        expect(info.removed_inst_count == 0u);
        expect(info.simplified_branch_count == 0u);
        expect(info.removed_block_count == 0u);
        expect(def->basic_blocks().count_size() == before_blocks);
        expect(body->terminator() == before_term);
        expect(xir_verify_module(&m).succeeded());
    };

    "coroutine_function_fails_closed"_test = [] {
        Module m;
        auto *callable = m.create_callable(nullptr);
        auto *entry = callable->create_body_block();
        auto *suspend_block = callable->create_basic_block();
        auto *resume_block = callable->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(m.create_constant_one(Type::of<bool>()),
                  suspend_block, resume_block);
        b.set_insertion_point(suspend_block);
        b.coro_suspend(9u, "edge", nullptr);
        b.set_insertion_point(resume_block);
        b.coro_resume(9u, nullptr);
        b.coro_terminate();
        expect(xir_verify_module(&m).succeeded());
        auto *def = callable->definition();
        auto before_blocks = def->basic_blocks().count_size();

        auto info = adce_pass_run_on_function(callable);
        expect(!info.changed());
        expect(info.removed_inst_count == 0u);
        expect(info.simplified_branch_count == 0u);
        expect(info.removed_block_count == 0u);
        expect(def->basic_blocks().count_size() == before_blocks);
        expect(xir_verify_module(&m).succeeded());
    };

    "restructure_cfg_succeeds_after_adce"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *dead_entry = def->create_basic_block();
        auto *dead_a = def->create_basic_block();
        auto *dead_b = def->create_basic_block();
        auto *dead_merge = def->create_basic_block();
        auto *live_entry = def->create_basic_block();
        auto *loop_header = def->create_basic_block();
        auto *loop_body = def->create_basic_block();
        auto *exit_block = def->create_basic_block();
        auto *c0 = k->create_value_argument(Type::of<bool>());
        auto *c1 = k->create_value_argument(Type::of<bool>());
        auto *c2 = k->create_value_argument(Type::of<bool>());
        auto *c3 = k->create_value_argument(Type::of<bool>());
        auto *one_i = m.create_constant_one(Type::of<int>());
        auto *two_i = int_const(m, 2);

        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(c0, dead_entry, live_entry);
        b.set_insertion_point(dead_entry);
        b.cond_br(c1, dead_a, dead_b);
        b.set_insertion_point(dead_a);
        static_cast<void>(b.call(
            Type::of<int>(), ArithmeticOp::BINARY_ADD, {one_i, two_i}));
        b.br(dead_merge);
        b.set_insertion_point(dead_b);
        static_cast<void>(b.call(
            Type::of<int>(), ArithmeticOp::BINARY_MUL, {one_i, two_i}));
        b.br(dead_merge);
        b.set_insertion_point(dead_merge);
        b.br(live_entry);
        b.set_insertion_point(live_entry);
        b.cond_br(c2, loop_header, exit_block);
        b.set_insertion_point(loop_header);
        b.cond_br(c3, loop_body, exit_block);
        b.set_insertion_point(loop_body);
        b.br(loop_header);
        b.set_insertion_point(exit_block);
        b.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = adce_pass_run_on_function(k);
        expect(info.changed());
        expect(info.simplified_branch_count >= 1u);
        expect(xir_verify_module(&m).succeeded());
        expect(count_instructions(def, DerivedInstructionTag::CONDITIONAL_BRANCH) == 2u)
            << "dead diamond branch is removed while the live loop branch remains";

        auto restructure = restructure_cfg_pass_run_on_function(k);
        expect(restructure.succeeded());
        expect(restructure.irreducible_region_count == 0u);
        expect(restructure.unstructured_branch_count == 0u);
        expect(restructure.invalid_construct_count == 0u);
        expect(restructure.iteration_limit_count == 0u);
        expect(xir_verify_module(&m).succeeded());
    };
}

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    reg_adce();
    return 0;
}
