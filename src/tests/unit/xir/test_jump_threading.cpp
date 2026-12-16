// Test for XIR uniformity-aware jump threading.
// This test covers:
// - uniform PHI-of-constants state machines (conditional and indexed branches)
// - uniform correlated comparisons (equality, inequality range, boolean not)
// - block cloning with pure instructions and IDF SSA repair
// - divergent branches and divergent predecessor control rejection
// - loop-header reducibility rejection
// - convergent/memory/call/alloca side-effect rejection
// - duplication budget enforcement
// - structured CFG and coroutine fail-closed rejection
// - restructure_cfg compatibility

#include "ut/ut.hpp"

#include <array>

#include <luisa/ast/type_registry.h>
#include <luisa/core/logging.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/jump_threading.h>
#include <luisa/xir/passes/reg2mem.h>
#include <luisa/xir/passes/restructure_cfg.h>
#include <luisa/xir/special_register.h>
#include <luisa/xir/verifier.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

[[nodiscard]] size_t count_blocks(FunctionDefinition *def) noexcept {
    size_t count = 0u;
    def->traverse_basic_blocks([&](BasicBlock *) noexcept { ++count; });
    return count;
}

[[nodiscard]] size_t count_instructions(
    FunctionDefinition *def, DerivedInstructionTag tag) noexcept {
    size_t count = 0u;
    def->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst->derived_instruction_tag() == tag) { ++count; }
    });
    return count;
}

[[nodiscard]] KernelFunction *make_kernel_with_body(
    Module &m, BasicBlock *&body) noexcept {
    auto *k = m.create_kernel();
    body = k->create_body_block();
    return k;
}

[[nodiscard]] Constant *uint_const(Module &m, uint32_t value) noexcept {
    return m.create_constant(Type::of<uint>(), &value);
}

[[nodiscard]] Constant *int_const(Module &m, int value) noexcept {
    return m.create_constant(Type::of<int>(), &value);
}

[[nodiscard]] Constant *bool_const(Module &m, bool value) noexcept {
    return m.create_constant(Type::of<bool>(), &value);
}

void expect_restructure_succeeds(KernelFunction *k) {
    auto info = restructure_cfg_pass_run_on_function(k);
    expect(info.succeeded())
        << "restructure_cfg must succeed after jump threading";
    expect(info.irreducible_region_count == 0u);
    expect(info.unstructured_branch_count == 0u);
    expect(info.invalid_construct_count == 0u);
    expect(info.iteration_limit_count == 0u);
}

}// namespace

void reg_jump_threading() {

    "uniform_phi_of_constants_state_machine_conditional"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *left = def->create_basic_block();
        auto *right = def->create_basic_block();
        auto *dispatch = def->create_basic_block();
        auto *true_target = def->create_basic_block();
        auto *false_target = def->create_basic_block();
        auto *c0 = k->create_value_argument(Type::of<bool>());

        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(c0, left, right);
        b.set_insertion_point(left);
        b.br(dispatch);
        b.set_insertion_point(right);
        b.br(dispatch);
        b.set_insertion_point(dispatch);
        auto *state = b.phi(Type::of<bool>());
        b.cond_br(state, true_target, false_target);
        b.set_insertion_point(true_target);
        b.return_void();
        b.set_insertion_point(false_target);
        b.return_void();
        state->add_incoming(bool_const(m, true), left);
        state->add_incoming(bool_const(m, false), right);
        expect(xir_verify_module(&m).succeeded());

        auto info = jump_threading_pass_run_on_function(k);
        expect(info.threaded_edge_count == 2u);
        expect(count_instructions(def, DerivedInstructionTag::PHI) == 0u);
        expect(xir_verify_module(&m).succeeded());
        expect_restructure_succeeds(k);
        expect(xir_verify_module(&m).succeeded());
        auto second = jump_threading_pass_run_on_function(k);
        expect(!second.changed());
    };

    "uniform_phi_of_constants_state_machine_indexed"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *left = def->create_basic_block();
        auto *right = def->create_basic_block();
        auto *dispatch = def->create_basic_block();
        auto *case_zero = def->create_basic_block();
        auto *fallback = def->create_basic_block();
        auto *c0 = k->create_value_argument(Type::of<bool>());

        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(c0, left, right);
        b.set_insertion_point(left);
        b.br(dispatch);
        b.set_insertion_point(right);
        b.br(dispatch);
        b.set_insertion_point(dispatch);
        auto *state = b.phi(Type::of<uint>());
        auto *indexed = b.indexed_branch(state);
        indexed->set_default_block(fallback);
        indexed->add_case(0u, case_zero);
        b.set_insertion_point(case_zero);
        b.return_void();
        b.set_insertion_point(fallback);
        b.return_void();
        state->add_incoming(uint_const(m, 0u), left);
        state->add_incoming(uint_const(m, 1u), right);
        expect(xir_verify_module(&m).succeeded());

        auto info = jump_threading_pass_run_on_function(k);
        expect(info.threaded_edge_count == 2u);
        expect(count_instructions(def, DerivedInstructionTag::PHI) == 0u);
        expect(xir_verify_module(&m).succeeded());
        expect_restructure_succeeds(k);
        expect(xir_verify_module(&m).succeeded());
    };

    "uniform_correlated_compare_equality"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *branch_p = def->create_basic_block();
        auto *q = def->create_basic_block();
        auto *dispatch = def->create_basic_block();
        auto *other = def->create_basic_block();
        auto *true_target = def->create_basic_block();
        auto *false_target = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *c0 = k->create_value_argument(Type::of<bool>());
        auto *x = k->create_value_argument(Type::of<uint>());
        auto *zero = uint_const(m, 0u);

        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(c0, branch_p, q);
        b.set_insertion_point(branch_p);
        auto *cmp_p = b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {x, zero});
        b.cond_br(cmp_p, dispatch, other);
        b.set_insertion_point(q);
        b.br(dispatch);
        b.set_insertion_point(dispatch);
        auto *cmp_b = b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {x, zero});
        b.cond_br(cmp_b, true_target, false_target);
        b.set_insertion_point(other);
        b.br(merge);
        b.set_insertion_point(true_target);
        b.br(merge);
        b.set_insertion_point(false_target);
        b.br(merge);
        b.set_insertion_point(merge);
        b.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = jump_threading_pass_run_on_function(k);
        expect(info.threaded_edge_count >= 1u);
        expect(info.cloned_inst_count >= 1u);
        expect(xir_verify_module(&m).succeeded());
        expect_restructure_succeeds(k);
        expect(xir_verify_module(&m).succeeded());
    };

    "uniform_correlated_compare_range"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *branch_p = def->create_basic_block();
        auto *q = def->create_basic_block();
        auto *dispatch = def->create_basic_block();
        auto *other = def->create_basic_block();
        auto *true_target = def->create_basic_block();
        auto *false_target = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *c0 = k->create_value_argument(Type::of<bool>());
        auto *x = k->create_value_argument(Type::of<uint>());
        auto *five = uint_const(m, 5u);
        auto *ten = uint_const(m, 10u);

        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(c0, branch_p, q);
        b.set_insertion_point(branch_p);
        auto *cmp_p = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {x, five});
        b.cond_br(cmp_p, dispatch, other);
        b.set_insertion_point(q);
        b.br(dispatch);
        b.set_insertion_point(dispatch);
        auto *cmp_b = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {x, ten});
        b.cond_br(cmp_b, true_target, false_target);
        b.set_insertion_point(other);
        b.br(merge);
        b.set_insertion_point(true_target);
        b.br(merge);
        b.set_insertion_point(false_target);
        b.br(merge);
        b.set_insertion_point(merge);
        b.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = jump_threading_pass_run_on_function(k);
        expect(info.threaded_edge_count >= 1u);
        expect(xir_verify_module(&m).succeeded());
        expect_restructure_succeeds(k);
        expect(xir_verify_module(&m).succeeded());
    };

    "uniform_correlated_boolean_not"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *branch_p = def->create_basic_block();
        auto *q = def->create_basic_block();
        auto *dispatch = def->create_basic_block();
        auto *other = def->create_basic_block();
        auto *true_target = def->create_basic_block();
        auto *false_target = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *c0 = k->create_value_argument(Type::of<bool>());
        auto *flag = k->create_value_argument(Type::of<bool>());

        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(c0, branch_p, q);
        b.set_insertion_point(branch_p);
        b.cond_br(flag, dispatch, other);
        b.set_insertion_point(q);
        b.br(dispatch);
        b.set_insertion_point(dispatch);
        auto *not_flag = b.call(
            Type::of<bool>(), ArithmeticOp::UNARY_BIT_NOT, {flag});
        b.cond_br(not_flag, true_target, false_target);
        b.set_insertion_point(other);
        b.br(merge);
        b.set_insertion_point(true_target);
        b.br(merge);
        b.set_insertion_point(false_target);
        b.br(merge);
        b.set_insertion_point(merge);
        b.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = jump_threading_pass_run_on_function(k);
        expect(info.threaded_edge_count >= 1u);
        expect(info.cloned_inst_count >= 1u);
        expect(xir_verify_module(&m).succeeded());
        expect_restructure_succeeds(k);
        expect(xir_verify_module(&m).succeeded());
    };

    "uniform_correlated_indexed_selector_exact_value"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *branch_p = def->create_basic_block();
        auto *q = def->create_basic_block();
        auto *dispatch = def->create_basic_block();
        auto *other = def->create_basic_block();
        auto *case_zero = def->create_basic_block();
        auto *fallback = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *c0 = k->create_value_argument(Type::of<bool>());
        auto *x = k->create_value_argument(Type::of<uint>());
        auto *zero = uint_const(m, 0u);

        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(c0, branch_p, q);
        b.set_insertion_point(branch_p);
        auto *cmp_p = b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {x, zero});
        b.cond_br(cmp_p, dispatch, other);
        b.set_insertion_point(q);
        b.br(dispatch);
        b.set_insertion_point(dispatch);
        auto *indexed = b.indexed_branch(x);
        indexed->set_default_block(fallback);
        indexed->add_case(0u, case_zero);
        b.set_insertion_point(other);
        b.br(merge);
        b.set_insertion_point(case_zero);
        b.br(merge);
        b.set_insertion_point(fallback);
        b.br(merge);
        b.set_insertion_point(merge);
        b.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = jump_threading_pass_run_on_function(k);
        expect(info.threaded_edge_count >= 1u);
        expect(xir_verify_module(&m).succeeded());
        expect_restructure_succeeds(k);
        expect(xir_verify_module(&m).succeeded());
    };

    "clone_and_ssa_repair_for_downstream_value_use"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *p1 = def->create_basic_block();
        auto *p2 = def->create_basic_block();
        auto *dispatch = def->create_basic_block();
        auto *true_target = def->create_basic_block();
        auto *false_target = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *c0 = k->create_value_argument(Type::of<bool>());
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *one = int_const(m, 1);
        auto *two = int_const(m, 2);
        auto *ten = int_const(m, 10);
        auto *eleven = int_const(m, 11);
        auto *zero_u = uint_const(m, 0u);

        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(c0, p1, p2);
        b.set_insertion_point(p1);
        b.br(dispatch);
        b.set_insertion_point(p2);
        b.br(dispatch);
        b.set_insertion_point(dispatch);
        auto *state = b.phi(Type::of<int>());
        auto *y = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {state, ten});
        auto *cond = b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {y, eleven});
        b.cond_br(cond, true_target, false_target);
        b.set_insertion_point(true_target);
        b.br(merge);
        b.set_insertion_point(false_target);
        b.br(merge);
        b.set_insertion_point(merge);
        auto *z = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {y, one});
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero_u, z});
        b.return_void();
        state->add_incoming(one, p1);
        state->add_incoming(two, p2);
        expect(xir_verify_module(&m).succeeded());

        auto info = jump_threading_pass_run_on_function(k);
        expect(info.threaded_edge_count >= 1u);
        expect(info.cloned_inst_count >= 1u);
        expect(xir_verify_module(&m).succeeded())
            << "SSA repair must keep the module verifier-clean";
        expect(count_instructions(def, DerivedInstructionTag::PHI) >= 1u)
            << "downstream use requires an SSA repair PHI";
        // The SPIR-V restructure contract requires no PHIs; lower them first as
        // the backend pipeline does.
        static_cast<void>(reg2mem_pass_run_on_function(k));
        expect(xir_verify_module(&m).succeeded());
        expect_restructure_succeeds(k);
        expect(xir_verify_module(&m).succeeded());
    };

    "divergent_branch_is_not_threaded"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *left = def->create_basic_block();
        auto *right = def->create_basic_block();
        auto *dispatch = def->create_basic_block();
        auto *true_target = def->create_basic_block();
        auto *false_target = def->create_basic_block();
        auto *lane = m.create_special_register(
            DerivedSpecialRegisterTag::WARP_LANE_ID);
        auto *zero = uint_const(m, 0u);

        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *divergent_cond = b.call(
            Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {lane, zero});
        b.cond_br(divergent_cond, left, right);
        b.set_insertion_point(left);
        b.br(dispatch);
        b.set_insertion_point(right);
        b.br(dispatch);
        b.set_insertion_point(dispatch);
        auto *state = b.phi(Type::of<bool>());
        b.cond_br(state, true_target, false_target);
        b.set_insertion_point(true_target);
        b.return_void();
        b.set_insertion_point(false_target);
        b.return_void();
        state->add_incoming(bool_const(m, true), left);
        state->add_incoming(bool_const(m, false), right);
        expect(xir_verify_module(&m).succeeded());

        auto before_blocks = count_blocks(def);
        auto info = jump_threading_pass_run_on_function(k);
        expect(info.threaded_edge_count == 0u)
            << "divergent PHI-of-constants branch must not be threaded";
        expect(info.cloned_inst_count == 0u);
        expect(count_blocks(def) == before_blocks);
        expect(xir_verify_module(&m).succeeded());
    };

    "uniform_branch_under_divergent_predecessor_not_threaded"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *uniform_block = def->create_basic_block();
        auto *true_target = def->create_basic_block();
        auto *false_target = def->create_basic_block();
        auto *other = def->create_basic_block();
        auto *lane = m.create_special_register(
            DerivedSpecialRegisterTag::WARP_LANE_ID);
        auto *zero = uint_const(m, 0u);

        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *divergent_cond = b.call(
            Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {lane, zero});
        b.cond_br(divergent_cond, uniform_block, other);
        b.set_insertion_point(uniform_block);
        b.cond_br(bool_const(m, true), true_target, false_target);
        b.set_insertion_point(other);
        b.return_void();
        b.set_insertion_point(true_target);
        b.return_void();
        b.set_insertion_point(false_target);
        b.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto before_blocks = count_blocks(def);
        auto info = jump_threading_pass_run_on_function(k);
        expect(info.threaded_edge_count == 0u)
            << "an edge from a divergent predecessor branch must not be threaded";
        expect(count_blocks(def) == before_blocks);
        expect(uniform_block->terminator()->isa<ConditionalBranchInst>());
        expect(xir_verify_module(&m).succeeded());
    };

    "loop_header_is_not_threaded"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *header = def->create_basic_block();
        auto *body = def->create_basic_block();
        auto *exit_block = def->create_basic_block();
        auto *c0 = k->create_value_argument(Type::of<bool>());

        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *not_c0 = b.call(
            Type::of<bool>(), ArithmeticOp::UNARY_BIT_NOT, {c0});
        b.cond_br(c0, header, exit_block);
        b.set_insertion_point(header);
        b.cond_br(not_c0, body, exit_block);
        b.set_insertion_point(body);
        b.br(header);
        b.set_insertion_point(exit_block);
        b.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = jump_threading_pass_run_on_function(k);
        expect(info.threaded_edge_count == 0u)
            << "threading across a loop header would create irreducible CFG";
        expect(header->terminator()->isa<ConditionalBranchInst>());
        expect(xir_verify_module(&m).succeeded());
        expect_restructure_succeeds(k);
        expect(xir_verify_module(&m).succeeded());
    };

    "unsafe_block_contents_are_not_threaded"_test = [] {
        auto check_rejected = [](auto make_unsafe) {
            Module m;
            BasicBlock *entry;
            auto *k = make_kernel_with_body(m, entry);
            auto *def = k->definition();
            auto *p1 = def->create_basic_block();
            auto *p2 = def->create_basic_block();
            auto *dispatch = def->create_basic_block();
            auto *case_zero = def->create_basic_block();
            auto *fallback = def->create_basic_block();
            auto *merge = def->create_basic_block();
            auto *c0 = k->create_value_argument(Type::of<bool>());
            auto *zero_u = uint_const(m, 0u);
            auto *one_u = uint_const(m, 1u);

            XIRBuilder b;
            b.set_insertion_point(entry);
            b.cond_br(c0, p1, p2);
            b.set_insertion_point(p1);
            b.br(dispatch);
            b.set_insertion_point(p2);
            b.br(dispatch);
            b.set_insertion_point(dispatch);
            auto *state = b.phi(Type::of<uint>());
            auto *unsafe = make_unsafe(m, k, b);
            auto *indexed = b.indexed_branch(state);
            indexed->set_default_block(fallback);
            indexed->add_case(0u, case_zero);
            b.set_insertion_point(case_zero);
            b.br(merge);
            b.set_insertion_point(fallback);
            b.br(merge);
            b.set_insertion_point(merge);
            b.return_void();
            state->add_incoming(uint_const(m, 0u), p1);
            state->add_incoming(one_u, p2);
            expect(xir_verify_module(&m).succeeded());
            auto before_blocks = count_blocks(def);

            auto info = jump_threading_pass_run_on_function(k);
            expect(info.threaded_edge_count == 0u)
                << "unsafe block contents must reject threading";
            expect(info.cloned_inst_count == 0u);
            expect(count_blocks(def) == before_blocks);
            expect(unsafe->is_linked());
            expect(xir_verify_module(&m).succeeded());
        };

        check_rejected([](Module &, KernelFunction *, XIRBuilder &b) -> Instruction * {
            return b.synchronize_block();
        });
        check_rejected([](Module &m, KernelFunction *, XIRBuilder &b) -> Instruction * {
            auto *one = uint_const(m, 1u);
            return b.call(
                Type::of<uint>(), ThreadGroupOp::WARP_ACTIVE_SUM, {one});
        });
        check_rejected([](Module &m, KernelFunction *k, XIRBuilder &b) -> Instruction * {
            auto *buffer = k->create_resource_argument(
                Type::buffer(Type::of<int>()));
            auto *zero_u = uint_const(m, 0u);
            auto *one_i = int_const(m, 1);
            std::array<Value *, 1> indices{zero_u};
            return b.atomic_fetch_add(
                Type::of<int>(), buffer,
                luisa::span<Value *const>{indices}, one_i);
        });
        check_rejected([](Module &m, KernelFunction *, XIRBuilder &b) -> Instruction * {
            auto *callee = m.create_callable(Type::of<int>());
            auto *arg = callee->create_value_argument(Type::of<int>());
            auto *callee_body = callee->create_body_block();
            XIRBuilder callee_builder;
            callee_builder.set_insertion_point(callee_body);
            callee_builder.return_(arg);
            auto *one_i = int_const(m, 1);
            return b.call(Type::of<int>(), callee, {one_i});
        });
        check_rejected([](Module &, KernelFunction *, XIRBuilder &b) -> Instruction * {
            return b.alloca_local(Type::of<int>());
        });
    };

    "max_duplication_insts_budget"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *p1 = def->create_basic_block();
        auto *p2 = def->create_basic_block();
        auto *dispatch = def->create_basic_block();
        auto *case_zero = def->create_basic_block();
        auto *fallback = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *c0 = k->create_value_argument(Type::of<bool>());
        auto *zero_u = uint_const(m, 0u);
        auto *one_u = uint_const(m, 1u);

        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(c0, p1, p2);
        b.set_insertion_point(p1);
        b.br(dispatch);
        b.set_insertion_point(p2);
        b.br(dispatch);
        b.set_insertion_point(dispatch);
        auto *state = b.phi(Type::of<uint>());
        for (int i = 0; i < 9; ++i) {
            static_cast<void>(b.call(
                Type::of<uint>(), ArithmeticOp::BINARY_ADD, {one_u, one_u}));
        }
        auto *indexed = b.indexed_branch(state);
        indexed->set_default_block(fallback);
        indexed->add_case(0u, case_zero);
        b.set_insertion_point(case_zero);
        b.br(merge);
        b.set_insertion_point(fallback);
        b.br(merge);
        b.set_insertion_point(merge);
        b.return_void();
        state->add_incoming(zero_u, p1);
        state->add_incoming(one_u, p2);
        expect(xir_verify_module(&m).succeeded());

        auto rejected = jump_threading_pass_run_on_function(k);
        expect(rejected.threaded_edge_count == 0u)
            << "block over default max_duplication_insts must not be threaded";

        auto accepted = jump_threading_pass_run_on_function(
            k, JumpThreadingOptions{.max_duplication_insts = 16u});
        expect(accepted.threaded_edge_count >= 1u);
        expect(accepted.cloned_inst_count >= 9u);
        expect(xir_verify_module(&m).succeeded());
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

        auto info = jump_threading_pass_run_on_function(k);
        expect(!info.changed());
        expect(info.threaded_edge_count == 0u);
        expect(info.cloned_inst_count == 0u);
        expect(def->basic_blocks().count_size() == before_blocks);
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
        b.cond_br(bool_const(m, true), suspend_block, resume_block);
        b.set_insertion_point(suspend_block);
        b.coro_suspend(9u, "edge", nullptr);
        b.set_insertion_point(resume_block);
        b.coro_resume(9u, nullptr);
        b.coro_terminate();
        expect(xir_verify_module(&m).succeeded());
        auto *def = callable->definition();
        auto before_blocks = def->basic_blocks().count_size();

        auto info = jump_threading_pass_run_on_function(callable);
        expect(!info.changed());
        expect(info.threaded_edge_count == 0u);
        expect(info.cloned_inst_count == 0u);
        expect(def->basic_blocks().count_size() == before_blocks);
        expect(xir_verify_module(&m).succeeded());
    };

    "direct_redirect_preserves_remaining_block_phi_edge"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *u0 = k->create_value_argument(Type::of<bool>());
        auto *u1 = k->create_value_argument(Type::of<bool>());
        auto *buf = k->create_resource_argument(Type::buffer(Type::of<uint>()));
        auto *p1 = def->create_basic_block();
        auto *p2 = def->create_basic_block();
        auto *b_block = def->create_basic_block();
        auto *known_succ = def->create_basic_block();
        auto *other_succ = def->create_basic_block();
        auto *exit = def->create_basic_block();

        auto *t_const = bool_const(m, true);
        auto *v1 = uint_const(m, 11u);
        auto *v2 = uint_const(m, 22u);
        auto *zero_u = uint_const(m, 0u);

        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(u0, p1, p2);

        b.set_insertion_point(p1);
        b.br(b_block);

        b.set_insertion_point(p2);
        b.br(b_block);

        // B has only PHIs + terminator; p1 threads directly to known_succ,
        // while p2 keeps B -> known_succ alive dynamically via u1.
        b.set_insertion_point(b_block);
        auto *cond_phi = b.phi(Type::of<bool>());
        auto *val_phi = b.phi(Type::of<uint>());
        b.cond_br(cond_phi, known_succ, other_succ);

        b.set_insertion_point(known_succ);
        auto *succ_phi = b.phi(Type::of<uint>());
        b.call(ResourceWriteOp::BUFFER_WRITE, {buf, zero_u, succ_phi});
        b.br(exit);

        b.set_insertion_point(other_succ);
        b.br(exit);

        b.set_insertion_point(exit);
        b.return_void();

        cond_phi->add_incoming(t_const, p1);
        cond_phi->add_incoming(u1, p2);
        val_phi->add_incoming(v1, p1);
        val_phi->add_incoming(v2, p2);
        succ_phi->add_incoming(val_phi, b_block);
        expect(xir_verify_module(&m).succeeded());

        auto info = jump_threading_pass_run_on_function(k);
        expect(info.threaded_edge_count == 1u);
        expect(info.cloned_inst_count == 0u);
        expect(xir_verify_module(&m).succeeded());
        expect(succ_phi->incoming_count() == 2u);
        static_cast<void>(reg2mem_pass_run_on_function(k));
        expect(xir_verify_module(&m).succeeded());
        expect_restructure_succeeds(k);
        expect(xir_verify_module(&m).succeeded());
    };

    "nested_divergent_then_uniform_control_dependence_rejected"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *u_cond = k->create_value_argument(Type::of<bool>());
        auto *t1 = def->create_basic_block();
        auto *f1 = def->create_basic_block();
        auto *t2a = def->create_basic_block();
        auto *f2a = def->create_basic_block();
        auto *early_exit = def->create_basic_block();
        auto *b_block = def->create_basic_block();
        auto *succ_t = def->create_basic_block();
        auto *succ_f = def->create_basic_block();
        auto *merge = def->create_basic_block();

        auto *t_const = bool_const(m, true);
        auto *f_const = bool_const(m, false);
        auto *zero_u = uint_const(m, 0u);
        auto *lane = m.create_special_register(
            DerivedSpecialRegisterTag::WARP_LANE_ID);

        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *div_cond = b.call(
            Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {lane, zero_u});
        b.cond_br(div_cond, t1, f1);

        // Both arms branch uniformly; only t2a and f2a reach b_block, so
        // b_block's PHI is transitively control-dependent on div_cond!
        b.set_insertion_point(t1);
        b.cond_br(u_cond, t2a, early_exit);
        b.set_insertion_point(f1);
        b.cond_br(u_cond, f2a, early_exit);

        b.set_insertion_point(t2a);
        b.br(b_block);
        b.set_insertion_point(f2a);
        b.br(b_block);

        b.set_insertion_point(b_block);
        auto *phi = b.phi(Type::of<bool>());
        b.cond_br(phi, succ_t, succ_f);

        b.set_insertion_point(succ_t);
        b.br(merge);
        b.set_insertion_point(succ_f);
        b.br(merge);
        b.set_insertion_point(early_exit);
        b.br(merge);
        b.set_insertion_point(merge);
        b.return_void();

        phi->add_incoming(t_const, t2a);
        phi->add_incoming(f_const, f2a);
        expect(xir_verify_module(&m).succeeded());

        auto info = jump_threading_pass_run_on_function(k);
        expect(info.threaded_edge_count == 0u)
            << "transitively divergent PHI must not be threaded";
        expect(xir_verify_module(&m).succeeded());
    };
}

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    reg_jump_threading();
    return 0;
}
