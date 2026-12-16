#include "ut/ut.hpp"
#include <luisa/ast/type_registry.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/if.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/switch.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/instructions/unreachable.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/simplify_cfg.h>
#include <luisa/xir/passes/coro_cfg_distill.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/reg2mem.h>
#include <luisa/xir/passes/restructure_cfg.h>
#include <luisa/xir/translators/xir2text.h>
#include <luisa/xir/verifier.h>

#include <cstdint>
#include <limits>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

[[nodiscard]] KernelFunction *make_kernel_with_body(Module &m, BasicBlock *&body_out) noexcept {
    auto *k = m.create_kernel();
    body_out = k->create_body_block();
    return k;
}

[[nodiscard]] size_t count_blocks(FunctionDefinition *def) noexcept {
    size_t n = 0u;
    def->traverse_basic_blocks([&](BasicBlock *) noexcept { ++n; });
    return n;
}

[[nodiscard]] size_t count_isa_branch(FunctionDefinition *def) noexcept {
    size_t n = 0u;
    def->traverse_basic_blocks([&](BasicBlock *bb) noexcept {
        if (bb->is_terminated() && bb->terminator()->isa<BranchInst>()) ++n;
    });
    return n;
}

[[nodiscard]] size_t count_isa_cond_branch(FunctionDefinition *def) noexcept {
    size_t n = 0u;
    def->traverse_basic_blocks([&](BasicBlock *bb) noexcept {
        if (bb->is_terminated() && bb->terminator()->isa<ConditionalBranchInst>()) ++n;
    });
    return n;
}

[[nodiscard]] Constant *int_constant(Module &m, int32_t value) noexcept {
    return m.create_constant(Type::of<int>(), &value);
}

[[nodiscard]] size_t count_arithmetic(
    FunctionDefinition *def, ArithmeticOp op) noexcept {
    size_t n = 0u;
    def->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst->isa<ArithmeticInst>() &&
            static_cast<ArithmeticInst *>(inst)->op() == op) {
            ++n;
        }
    });
    return n;
}

[[nodiscard]] luisa::vector<ArithmeticInst *> collect_arithmetic(
    FunctionDefinition *def, ArithmeticOp op) noexcept {
    luisa::vector<ArithmeticInst *> result;
    def->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst->isa<ArithmeticInst>() &&
            static_cast<ArithmeticInst *>(inst)->op() == op) {
            result.emplace_back(static_cast<ArithmeticInst *>(inst));
        }
    });
    return result;
}

[[nodiscard]] size_t count_phi_insts(FunctionDefinition *def) noexcept {
    size_t n = 0u;
    def->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst->isa<PhiInst>()) { ++n; }
    });
    return n;
}

[[nodiscard]] size_t count_stores(
    FunctionDefinition *def, BasicBlock *only_block = nullptr) noexcept {
    size_t n = 0u;
    def->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst->isa<StoreInst>() &&
            (only_block == nullptr || inst->parent_block() == only_block)) {
            ++n;
        }
    });
    return n;
}

[[nodiscard]] size_t count_thread_group(
    FunctionDefinition *def, ThreadGroupOp op) noexcept {
    size_t n = 0u;
    def->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst->isa<ThreadGroupInst>() &&
            static_cast<ThreadGroupInst *>(inst)->op() == op) {
            ++n;
        }
    });
    return n;
}

[[nodiscard]] size_t count_resource_query(
    FunctionDefinition *def, ResourceQueryOp op) noexcept {
    size_t n = 0u;
    def->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst->isa<ResourceQueryInst>() &&
            static_cast<ResourceQueryInst *>(inst)->op() == op) {
            ++n;
        }
    });
    return n;
}

[[nodiscard]] size_t count_resource_write(
    FunctionDefinition *def, ResourceWriteOp op) noexcept {
    size_t n = 0u;
    def->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst->isa<ResourceWriteInst>() &&
            static_cast<ResourceWriteInst *>(inst)->op() == op) {
            ++n;
        }
    });
    return n;
}

[[nodiscard]] PhiInst *first_phi(BasicBlock *block) noexcept {
    for (auto *inst : block->instructions()) {
        if (inst->isa<PhiInst>()) {
            return static_cast<PhiInst *>(inst);
        }
    }
    return nullptr;
}

[[nodiscard]] Value *incoming_value_for(
    PhiInst *phi, BasicBlock *block) noexcept {
    for (size_t i = 0u; i < phi->incoming_count(); ++i) {
        auto incoming = phi->incoming(i);
        if (incoming.block == block) { return incoming.value; }
    }
    return nullptr;
}

void expect_verified(Module &m) noexcept {
    auto verification = xir_verify_module(&m);
    expect(verification.succeeded())
        << (verification.errors.empty() ?
                "XIR verification failed" :
                verification.errors.front().message.c_str());
}

void expect_idempotent(Function *function) noexcept {
    auto second = simplify_cfg_pass_run_on_function(function);
    expect(!second.changed())
        << "simplify_cfg must reach a fixed point in one invocation";
}

void expect_restructure_compatible(Module &m, Function *function) noexcept {
    auto *def = function->definition();
    if (count_phi_insts(def) != 0u) {
        (void)reg2mem_pass_run_on_function(function);
        expect_verified(m);
    }
    auto info = restructure_cfg_pass_run_on_function(function);
    expect(info.succeeded());
    expect(info.irreducible_region_count == 0u);
    expect(info.unstructured_branch_count == 0u);
    expect(info.invalid_construct_count == 0u);
    expect(info.iteration_limit_count == 0u);
}

}// namespace

void reg_simplify_cfg() {

    "simplify_empty_function"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        XIRBuilder b;
        b.set_insertion_point(body);
        b.return_void();
        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.folded_constant_cond_br_count == 0u);
        expect(info.threaded_empty_block_count == 0u);
        expect(info.removed_unreachable_block_count == 0u);
    };

    "fold_constant_true_cond_br"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *t = def->create_basic_block();
        auto *f = def->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *cond = m.create_constant_one(Type::of<bool>());
        b.cond_br(cond, t, f);
        b.set_insertion_point(t);
        b.return_void();
        b.set_insertion_point(f);
        b.return_void();
        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.folded_constant_cond_br_count == 1u);
        expect(count_isa_cond_branch(def) == 0u);
        expect(info.merged_straight_line_count == 1u);
        expect(count_blocks(def) == 1u);
        expect(info.removed_unreachable_block_count == 1u);
    };

    "fold_constant_false_cond_br"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *t = def->create_basic_block();
        auto *f = def->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *cond = m.create_constant_zero(Type::of<bool>());
        b.cond_br(cond, t, f);
        b.set_insertion_point(t);
        b.return_void();
        b.set_insertion_point(f);
        b.return_void();
        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.folded_constant_cond_br_count == 1u);
        expect(info.removed_unreachable_block_count == 1u);
        expect(count_isa_cond_branch(def) == 0u);
    };

    "malformed_constant_conditional_with_null_taken_edge_terminates"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *fallthrough = k->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *branch = b.cond_br(
            m.create_constant_one(Type::of<bool>()),
            nullptr, fallthrough);
        b.set_insertion_point(fallthrough);
        b.return_void();
        auto block_count = count_blocks(k->definition());

        auto info = simplify_cfg_pass_run_on_function(k);
        expect(!info.changed());
        expect(count_blocks(k->definition()) == block_count);
        expect(body->terminator() == branch);
        expect(branch->true_block() == nullptr);
        expect(branch->false_block() == fallthrough);
    };

    "preserve_constant_false_structured_loop_prepare"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *loop = b.loop();
        auto *prepare = loop->create_prepare_block();
        auto *body = loop->create_body_block();
        auto *update = loop->create_update_block();
        auto *merge = loop->create_merge_block();
        b.set_insertion_point(prepare);
        auto *prepare_branch = b.cond_br(
            m.create_constant_zero(Type::of<bool>()), body, merge);
        b.set_insertion_point(body);
        b.br(update);
        b.set_insertion_point(update);
        b.br(prepare);
        b.set_insertion_point(merge);
        b.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto before = xir_to_text_translate(&m, true);
        auto info = simplify_cfg_pass_run_on_function(k);
        auto after = xir_to_text_translate(&m, true);
        expect(info.folded_constant_cond_br_count == 0u);
        expect(prepare->terminator() == prepare_branch);
        expect(before == after);
        expect(xir_verify_module(&m).succeeded());
    };

    "fold_constant_cond_br_removes_dropped_phi_incoming"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *live = def->create_basic_block();
        auto *join = def->create_basic_block();
        auto *from_dropped_edge = m.create_constant_zero(Type::of<int>());
        auto *from_live_edge = m.create_constant_one(Type::of<int>());
        XIRBuilder b;
        b.set_insertion_point(body);
        b.cond_br(m.create_constant_one(Type::of<bool>()), live, join);
        b.set_insertion_point(live);
        b.br(join);
        b.set_insertion_point(join);
        auto *phi = b.phi(Type::of<int>());
        phi->add_incoming(from_dropped_edge, body);
        phi->add_incoming(from_live_edge, live);
        b.return_void();

        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.folded_constant_cond_br_count == 1u);
        expect(body->terminator()->isa<BranchInst>());
        expect(static_cast<BranchInst *>(body->terminator())->target_block() == live);
        expect(phi->incoming_count() == 1u);
        expect(phi->incoming(0u).block == live);
        expect(phi->incoming(0u).value == from_live_edge);
        size_t predecessor_count = 0u;
        join->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
            expect(pred == live);
            ++predecessor_count;
        });
        expect(predecessor_count == 1u);
    };

    "thread_empty_block"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *mid = def->create_basic_block();
        auto *tail = def->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        b.br(mid);
        b.set_insertion_point(mid);
        b.br(tail);
        b.set_insertion_point(tail);
        b.return_void();
        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.threaded_empty_block_count >= 1u);
        expect(count_blocks(def) == 1u);
    };

    "remove_unreachable_block"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *dead = def->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        b.return_void();
        b.set_insertion_point(dead);
        b.return_void();
        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.removed_unreachable_block_count == 1u);
        expect(count_blocks(def) == 1u);
    };

    "remove_dead_coroutine_suspend_resume_pair_but_keep_live_sparse_token"_test = [] {
        Module module;
        auto *callable = module.create_callable(nullptr);
        auto *entry = callable->create_body_block();
        auto *dead_suspend = callable->create_basic_block();
        auto *dead_resume = callable->create_basic_block();
        auto *live_suspend = callable->create_basic_block();
        auto *live_resume = callable->create_basic_block();
        constexpr uint32_t dead_token = 17u;
        constexpr uint32_t live_token = 91u;

        XIRBuilder builder;
        builder.set_insertion_point(entry);
        builder.cond_br(
            module.create_constant_zero(Type::of<bool>()),
            dead_suspend, live_suspend);
        builder.set_insertion_point(dead_suspend);
        builder.coro_suspend(dead_token, "dead", nullptr);
        builder.set_insertion_point(dead_resume);
        builder.coro_resume(dead_token, nullptr);
        builder.br(live_suspend);
        builder.set_insertion_point(live_suspend);
        builder.coro_suspend(live_token, "live", nullptr);
        builder.set_insertion_point(live_resume);
        builder.coro_resume(live_token, nullptr);
        builder.coro_terminate();

        expect(xir_verify_module(&module).succeeded());
        auto info = simplify_cfg_pass_run_on_function(callable);
        expect(info.folded_constant_cond_br_count == 1u);
        expect(info.removed_unreachable_block_count == 2u)
            << "the untaken suspend and its semantic resume successor must be removed together";
        expect(xir_verify_module(&module).succeeded());

        auto suspend_count = size_t{0u};
        auto resume_count = size_t{0u};
        // Resume blocks are semantic successors of suspend tokens, not
        // ordinary CFG successors, so inspect the owned block set here.
        for (auto *block : callable->basic_blocks()) {
            for (auto *instruction : block->instructions()) {
                if (instruction->isa<CoroSuspendInst>()) {
                    ++suspend_count;
                    expect(static_cast<CoroSuspendInst *>(instruction)->token() ==
                           live_token);
                } else if (instruction->isa<CoroResumeInst>()) {
                    ++resume_count;
                    expect(static_cast<CoroResumeInst *>(instruction)->token() ==
                           live_token);
                }
            }
        }
        expect(suspend_count == 1u);
        expect(resume_count == 1u);
        auto cfg = coro_cfg_distill_pass_run_on_function(callable);
        expect(cfg.succeeded());
        expect(cfg.scopes.size() == 2u);
        expect(cfg.scopes[0u].trigger_token == 0u);
        expect(cfg.scopes[1u].trigger_token == live_token);
    };

    "remove_unreachable_cfg_cycle_detaches_before_release"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *dead_a = def->create_basic_block();
        auto *dead_b = def->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.return_void();
        b.set_insertion_point(dead_a);
        auto *x = b.call(
            Type::of<uint>(), ArithmeticOp::BINARY_ADD,
            {m.create_constant_one(Type::of<uint>()),
             m.create_constant_one(Type::of<uint>())});
        b.br(dead_b);
        b.set_insertion_point(dead_b);
        static_cast<void>(b.call(
            Type::of<uint>(), ArithmeticOp::BINARY_ADD,
            {x, m.create_constant_one(Type::of<uint>())}));
        b.br(dead_a);
        expect(xir_verify_module(&m).succeeded());

        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.removed_unreachable_block_count == 2u);
        expect(count_blocks(def) == 1u);
        expect(xir_verify_module(&m).succeeded());
    };

    "switch_default_redirect_via_thread"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *val = m.create_undefined(Type::of<int>());
        auto *sw = b.switch_(val);
        auto *def_bb = sw->create_default_block();
        auto *case_bb = sw->create_case_block(0);
        auto *switch_merge = sw->create_merge_block();
        auto *real_default = def->create_basic_block();
        auto *real_case = def->create_basic_block();
        b.set_insertion_point(def_bb);
        b.br(real_default);
        b.set_insertion_point(case_bb);
        b.br(real_case);
        b.set_insertion_point(real_default);
        b.return_void();
        b.set_insertion_point(real_case);
        b.return_void();
        b.set_insertion_point(switch_merge);
        b.unreachable_();
        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.threaded_empty_block_count >= 2u);
        expect(sw->default_block() == real_default);
        expect(sw->case_block(0) == real_case);
    };

    "structured_if_thread_preserves_if"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *cond = m.create_undefined(Type::of<bool>());
        auto *if_inst = b.if_(cond);
        auto *true_bb = if_inst->create_true_block();
        auto *false_bb = if_inst->create_false_block();
        auto *merge_bb = if_inst->create_merge_block();
        b.set_insertion_point(true_bb);
        b.br(merge_bb);
        b.set_insertion_point(false_bb);
        b.return_void();
        b.set_insertion_point(merge_bb);
        b.return_void();

        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.threaded_empty_block_count == 1u);
        expect(body->terminator()->isa<IfInst>());
        expect(if_inst->true_block() == merge_bb);
        expect(if_inst->false_block() == false_bb);
        expect(count_blocks(def) == 3u);
    };

    "idempotent_on_simplified"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        XIRBuilder b;
        b.set_insertion_point(body);
        b.return_void();
        auto info1 = simplify_cfg_pass_run_on_function(k);
        auto info2 = simplify_cfg_pass_run_on_function(k);
        expect(info1.folded_constant_cond_br_count == 0u);
        expect(info2.folded_constant_cond_br_count == 0u);
        expect(info2.threaded_empty_block_count == 0u);
        expect(info2.removed_unreachable_block_count == 0u);
    };

    "module_entry_point"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *t = def->create_basic_block();
        auto *f = def->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *cond = m.create_constant_one(Type::of<bool>());
        b.cond_br(cond, t, f);
        b.set_insertion_point(t);
        b.return_void();
        b.set_insertion_point(f);
        b.return_void();
        auto info = simplify_cfg_pass_run_on_module(&m);
        expect(info.folded_constant_cond_br_count == 1u);
    };

    "preserve_constant_structured_switch"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        XIRBuilder b;
        b.set_insertion_point(body);
        int32_t selector_v = 7;
        auto *selector = m.create_constant(Type::of<int>(), &selector_v);
        auto *sw = b.switch_(selector);
        auto *default_bb = sw->create_default_block();
        auto *case_bb = sw->create_case_block(7);
        auto *switch_merge = sw->create_merge_block();
        b.set_insertion_point(default_bb);
        b.return_void();
        b.set_insertion_point(case_bb);
        b.return_void();
        b.set_insertion_point(switch_merge);
        b.unreachable_();
        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.folded_switch_count == 0u);
        expect(body->terminator()->isa<SwitchInst>());
        expect(body->terminator() == sw);
        expect(count_blocks(def) == 3u);
    };

    "preserve_degenerate_structured_switch"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *selector = m.create_undefined(Type::of<int>());
        auto *sw = b.switch_(selector);
        auto *target = sw->create_default_block();
        sw->add_case(1, target);
        sw->add_case(2, target);
        auto *switch_merge = sw->create_merge_block();
        b.set_insertion_point(target);
        b.return_void();
        b.set_insertion_point(switch_merge);
        b.unreachable_();
        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.folded_switch_count == 0u);
        expect(body->terminator()->isa<SwitchInst>());
        expect(body->terminator() == sw);
    };

    "fold_constant_indexed_branch"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        XIRBuilder b;
        uint32_t selector_value = 7u;
        auto *selector = m.create_constant(
            Type::of<uint32_t>(), &selector_value);
        b.set_insertion_point(body);
        auto *indexed_branch = b.indexed_branch(selector);
        auto *default_block = indexed_branch->create_default_block();
        auto *case_block = indexed_branch->create_case_block(7u);
        b.set_insertion_point(default_block);
        b.return_void();
        b.set_insertion_point(case_block);
        b.return_void();

        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.folded_switch_count == 1u);
        expect(!body->terminator()->isa<IndexedBranchInst>());
        expect(body->terminator()->isa<ReturnInst>());
    };

    "fold_signed_narrow_indexed_branch_case"_test = [] {
        Module m;
        auto *callable = m.create_callable(Type::of<uint32_t>());
        auto *body = callable->create_body_block();
        int8_t selector_value = -1;
        uint32_t zero_value = 0u;
        uint32_t one_value = 1u;
        auto *selector = m.create_constant(
            Type::of<int8_t>(), &selector_value);
        auto *zero = m.create_constant(
            Type::of<uint32_t>(), &zero_value);
        auto *one = m.create_constant(
            Type::of<uint32_t>(), &one_value);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *indexed_branch = b.indexed_branch(selector);
        auto *default_block =
            indexed_branch->create_default_block();
        auto *case_block = indexed_branch->create_case_block(
            std::numeric_limits<uint64_t>::max());
        b.set_insertion_point(default_block);
        b.return_(zero);
        b.set_insertion_point(case_block);
        b.return_(one);

        expect(indexed_branch->case_value(0u) == uint64_t{0xffu});
        auto info = simplify_cfg_pass_run_on_function(callable);
        expect(info.folded_switch_count == 1u);
        expect(body->terminator()->isa<ReturnInst>());
        expect(static_cast<ReturnInst *>(body->terminator())
                   ->return_value() == one);
    };

    "malformed_constant_indexed_branch_with_null_taken_edge_terminates"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *case_block = k->create_basic_block();
        uint32_t selector_value = 7u;
        auto *selector = m.create_constant(
            Type::of<uint32_t>(), &selector_value);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *indexed = b.indexed_branch(selector);
        indexed->set_default_block(nullptr);
        indexed->add_case(8u, case_block);
        b.set_insertion_point(case_block);
        b.return_void();
        auto block_count = count_blocks(k->definition());

        auto info = simplify_cfg_pass_run_on_function(k);
        expect(!info.changed());
        expect(count_blocks(k->definition()) == block_count);
        expect(body->terminator() == indexed);
        expect(indexed->default_block() == nullptr);
        expect(indexed->case_block(0u) == case_block);
    };

    "merge_straight_line_blocks"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *tail = def->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        b.br(tail);
        b.set_insertion_point(tail);
        auto *undef = m.create_undefined(Type::of<int>());
        b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {undef, undef});
        b.return_void();
        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.merged_straight_line_count == 1u);
        expect(info.changed());
        expect(count_blocks(def) == 1u);
    };

    "merge_straight_line_chain"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *mid = def->create_basic_block();
        auto *tail = def->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        b.br(mid);
        b.set_insertion_point(mid);
        auto *undef = m.create_undefined(Type::of<int>());
        b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {undef, undef});
        b.br(tail);
        b.set_insertion_point(tail);
        b.call(Type::of<int>(), ArithmeticOp::BINARY_SUB, {undef, undef});
        b.return_void();
        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.merged_straight_line_count == 2u);
        expect(info.changed());
        expect(count_blocks(def) == 1u);
    };

    "merge_straight_line_long_chain_is_batched"_test = [] {
        Module module;
        BasicBlock *body;
        auto *kernel = make_kernel_with_body(module, body);
        auto *definition = kernel->definition();
        constexpr auto edge_count = size_t{256u};
        luisa::vector<BasicBlock *> blocks;
        blocks.reserve(edge_count + 1u);
        blocks.emplace_back(body);
        for (auto i = size_t{0u}; i < edge_count; ++i) {
            blocks.emplace_back(
                definition->create_basic_block());
        }
        auto *undefined =
            module.create_undefined(Type::of<int>());
        XIRBuilder builder;
        for (auto i = size_t{0u}; i < edge_count; ++i) {
            builder.set_insertion_point(blocks[i]);
            builder.call(
                Type::of<int>(), ArithmeticOp::BINARY_ADD,
                {undefined, undefined});
            builder.br(blocks[i + 1u]);
        }
        builder.set_insertion_point(blocks.back());
        builder.return_void();

        auto info =
            simplify_cfg_pass_run_on_function(kernel);
        expect(info.merged_straight_line_count == edge_count);
        expect(info.straight_line_scan_count == 2u)
            << "one mutating maximal-chain scan plus one fixed-point "
               "confirmation must replace one full scan per edge";
        expect(info.straight_line_block_visit_count <=
               2u * (edge_count + 1u))
            << "straight-line work must remain linear in the physical "
               "input blocks plus contracted edges";
        expect(count_blocks(definition) == 1u);
    };

    "fold_indexed_branch_with_unreachable_default_to_single_live_case"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *tag = k->create_value_argument(Type::of<uint>());
        auto *dead_default = def->create_basic_block();
        auto *live_target = def->create_basic_block();

        XIRBuilder b;
        b.set_insertion_point(body);
        auto *br = b.indexed_branch(tag);
        br->set_default_block(dead_default);
        br->add_case(0u, live_target);
        b.set_insertion_point(dead_default);
        b.unreachable_();
        b.set_insertion_point(live_target);
        b.return_void();

        expect(xir_verify_module(&m).succeeded());
        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.folded_switch_count >= 1u);
        expect(info.removed_unreachable_block_count >= 1u);
        expect(count_blocks(def) == 1u);
        expect(body->is_terminated() && body->terminator()->isa<ReturnInst>());
        expect(xir_verify_module(&m).succeeded());
    };

    "fold_indexed_branch_with_all_unreachable_arms_to_unreachable"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *tag = k->create_value_argument(Type::of<uint>());
        auto *dead_def = def->create_basic_block();
        auto *dead_c0 = def->create_basic_block();

        XIRBuilder b;
        b.set_insertion_point(body);
        auto *br = b.indexed_branch(tag);
        br->set_default_block(dead_def);
        br->add_case(0u, dead_c0);
        b.set_insertion_point(dead_def);
        b.unreachable_();
        b.set_insertion_point(dead_c0);
        b.unreachable_();

        expect(xir_verify_module(&m).succeeded());
        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.folded_switch_count >= 1u);
        expect(count_blocks(def) == 1u);
        expect(body->is_terminated() && body->terminator()->isa<UnreachableInst>());
        expect(xir_verify_module(&m).succeeded());
    };

    "fold_indexed_branch_preserves_distinct_live_cases"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *tag = k->create_value_argument(Type::of<uint>());
        auto *out = k->create_reference_argument(Type::of<uint>());
        auto *dead_def = def->create_basic_block();
        auto *c0 = def->create_basic_block();
        auto *c1 = def->create_basic_block();
        auto *join = def->create_basic_block();

        XIRBuilder b;
        b.set_insertion_point(body);
        auto *br = b.indexed_branch(tag);
        br->set_default_block(dead_def);
        br->add_case(0u, c0);
        br->add_case(1u, c1);
        b.set_insertion_point(dead_def);
        b.unreachable_();
        b.set_insertion_point(c0);
        b.store(out, m.create_constant_one(Type::of<uint>()));
        b.br(join);
        b.set_insertion_point(c1);
        b.store(out, m.create_constant_zero(Type::of<uint>()));
        b.br(join);
        b.set_insertion_point(join);
        b.return_void();

        expect(xir_verify_module(&m).succeeded());
        auto info = simplify_cfg_pass_run_on_function(k);
        static_cast<void>(info);
        expect(body->is_terminated() && body->terminator()->isa<IndexedBranchInst>());
        expect(xir_verify_module(&m).succeeded());
    };

    "fold_cond_br_to_common_successor"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *target = def->create_basic_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *value = int_constant(m, 41);
        XIRBuilder builder;
        builder.set_insertion_point(body);
        builder.cond_br(cond, target, target);
        builder.set_insertion_point(target);
        auto *phi = builder.phi(Type::of<int>());
        phi->add_incoming(value, body);
        builder.return_void();
        expect_verified(m);

        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.folded_common_successor_count == 1u);
        expect(info.folded_constant_cond_br_count == 0u);
        expect(body->terminator()->isa<BranchInst>());
        expect(static_cast<BranchInst *>(body->terminator())
                   ->target_block() == target);
        expect(phi->incoming_count() == 1u);
        expect(phi->incoming(0u).block == body);
        expect(phi->incoming(0u).value == value);
        expect_verified(m);
        expect_idempotent(k);
        expect_restructure_compatible(m, k);
    };

    "fold_indexed_branch_all_default_to_branch"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *target = def->create_basic_block();
        auto *selector = k->create_value_argument(Type::of<uint32_t>());
        auto *value = int_constant(m, 17);
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *branch = builder.indexed_branch(selector);
        branch->set_default_block(target);
        branch->add_case(0u, target);
        branch->add_case(3u, target);
        branch->add_case(9u, target);
        builder.set_insertion_point(target);
        auto *phi = builder.phi(Type::of<int>());
        phi->add_incoming(value, body);
        builder.return_void();
        expect_verified(m);

        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.folded_common_successor_count == 1u);
        expect(body->terminator()->isa<BranchInst>());
        expect(static_cast<BranchInst *>(body->terminator())
                   ->target_block() == target);
        expect(phi->incoming_count() == 1u);
        expect(phi->incoming(0u).value == value);
        expect_verified(m);
        expect_idempotent(k);
        expect_restructure_compatible(m, k);
    };

    "prune_redundant_indexed_branch_case_equal_to_default"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *default_block = def->create_basic_block();
        auto *case6_block = def->create_basic_block();
        auto *case7_block = def->create_basic_block();
        auto *done = def->create_basic_block();
        auto *selector = k->create_value_argument(Type::of<uint32_t>());
        auto *x = k->create_value_argument(Type::of<int>());
        auto *one = int_constant(m, 1);
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *branch = builder.indexed_branch(selector);
        branch->set_default_block(default_block);
        branch->add_case(5u, default_block);
        branch->add_case(6u, case6_block);
        branch->add_case(7u, case7_block);
        builder.set_insertion_point(default_block);
        static_cast<void>(builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_ADD, {x, one}));
        builder.br(done);
        builder.set_insertion_point(case6_block);
        static_cast<void>(builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_SUB, {x, one}));
        builder.br(done);
        builder.set_insertion_point(case7_block);
        static_cast<void>(builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_BIT_XOR, {x, one}));
        builder.br(done);
        builder.set_insertion_point(done);
        builder.return_void();
        expect_verified(m);

        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.folded_common_successor_count == 1u);
        expect(body->terminator()->isa<IndexedBranchInst>());
        auto *remaining =
            static_cast<IndexedBranchInst *>(body->terminator());
        expect(remaining->case_count() == 2u);
        expect(remaining->case_value(0u) == 6u);
        expect(remaining->case_value(1u) == 7u);
        expect(remaining->case_block(0u) == case6_block);
        expect(remaining->case_block(1u) == case7_block);
        expect(remaining->default_block() == default_block);
        expect_verified(m);
        expect_idempotent(k);
        expect_restructure_compatible(m, k);
    };

    "thread_same_cond_branch_true_arm"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *b = def->create_basic_block();
        auto *t = def->create_basic_block();
        auto *f = def->create_basic_block();
        auto *other = def->create_basic_block();
        auto *done = def->create_basic_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *x = k->create_value_argument(Type::of<int>());
        auto *v = int_constant(m, 4);
        auto *one = int_constant(m, 1);
        auto *two = int_constant(m, 2);
        auto *three = int_constant(m, 3);
        XIRBuilder builder;
        builder.set_insertion_point(body);
        builder.cond_br(cond, b, other);
        builder.set_insertion_point(b);
        builder.cond_br(cond, t, f);
        builder.set_insertion_point(t);
        auto *phi = builder.phi(Type::of<int>());
        phi->add_incoming(v, b);
        static_cast<void>(builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_ADD, {x, one}));
        builder.br(done);
        builder.set_insertion_point(f);
        static_cast<void>(builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_MUL, {x, two}));
        builder.br(done);
        builder.set_insertion_point(other);
        static_cast<void>(builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_BIT_XOR, {x, three}));
        builder.br(done);
        builder.set_insertion_point(done);
        builder.return_void();
        expect_verified(m);

        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.threaded_same_cond_branch_count >= 1u);
        auto *entry_branch =
            static_cast<ConditionalBranchInst *>(body->terminator());
        expect(entry_branch->true_block() == t);
        expect(entry_branch->false_block() == other);
        expect(phi->incoming_count() == 1u);
        expect(phi->incoming(0u).block == body);
        expect(phi->incoming(0u).value == v);
        expect_verified(m);
        expect_idempotent(k);
        expect_restructure_compatible(m, k);
    };

    "thread_same_cond_branch_negated_condition"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *b = def->create_basic_block();
        auto *t = def->create_basic_block();
        auto *f = def->create_basic_block();
        auto *other = def->create_basic_block();
        auto *done = def->create_basic_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *x = k->create_value_argument(Type::of<int>());
        auto *one = int_constant(m, 1);
        auto *two = int_constant(m, 2);
        auto *three = int_constant(m, 3);
        XIRBuilder builder;
        builder.set_insertion_point(body);
        builder.cond_br(cond, b, other);
        builder.set_insertion_point(b);
        auto *not_cond = builder.call(
            Type::of<bool>(), ArithmeticOp::UNARY_BIT_NOT, {cond});
        builder.cond_br(not_cond, t, f);
        builder.set_insertion_point(t);
        static_cast<void>(builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_ADD, {x, one}));
        builder.br(done);
        builder.set_insertion_point(f);
        static_cast<void>(builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_MUL, {x, two}));
        builder.br(done);
        builder.set_insertion_point(other);
        static_cast<void>(builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_BIT_XOR, {x, three}));
        builder.br(done);
        builder.set_insertion_point(done);
        builder.return_void();
        expect_verified(m);

        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.threaded_same_cond_branch_count >= 1u);
        auto *entry_branch =
            static_cast<ConditionalBranchInst *>(body->terminator());
        // When cond is true on the entry true arm, !cond is false, so the
        // trivial branch's false target is known.
        expect(entry_branch->true_block() == f);
        expect(entry_branch->false_block() == other);
        expect_verified(m);
        expect_idempotent(k);
        expect_restructure_compatible(m, k);
    };

    "thread_same_cond_branch_rejects_loop_header"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *header = def->create_basic_block();
        auto *t = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *x = k->create_value_argument(Type::of<int>());
        auto *one = int_constant(m, 1);
        XIRBuilder builder;
        builder.set_insertion_point(body);
        builder.cond_br(cond, header, exit);
        builder.set_insertion_point(header);
        builder.cond_br(cond, t, header);
        builder.set_insertion_point(t);
        static_cast<void>(builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_ADD, {x, one}));
        builder.br(exit);
        builder.set_insertion_point(exit);
        builder.return_void();
        expect_verified(m);

        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.threaded_same_cond_branch_count == 0u);
        expect(static_cast<ConditionalBranchInst *>(body->terminator())
                   ->true_block() == header);
        expect_verified(m);
        expect_idempotent(k);
    };

    "hoist_common_head_instruction_diamond"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *t = def->create_basic_block();
        auto *f = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *x = k->create_value_argument(Type::of<int>());
        auto *one = int_constant(m, 1);
        XIRBuilder builder;
        builder.set_insertion_point(body);
        builder.cond_br(cond, t, f);
        builder.set_insertion_point(t);
        auto *add_t = builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_ADD, {x, one});
        builder.br(exit);
        builder.set_insertion_point(f);
        auto *add_f = builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_ADD, {x, one});
        builder.br(exit);
        builder.set_insertion_point(exit);
        builder.return_void();
        expect_verified(m);

        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.hoisted_common_inst_count == 1u);
        expect(count_arithmetic(def, ArithmeticOp::BINARY_ADD) == 1u);
        auto adds = collect_arithmetic(def, ArithmeticOp::BINARY_ADD);
        expect(adds.size() == 1u);
        if (adds.size() == 1u) {
            expect(adds[0u]->parent_block() == body);
            expect(adds[0u]->operand_count() == 2u);
            expect(adds[0u]->operand(0u) == x);
            expect(adds[0u]->operand(1u) == one);
        }
        static_cast<void>(add_t);
        static_cast<void>(add_f);
        expect(body->terminator()->isa<ConditionalBranchInst>() ||
               body->terminator()->isa<ReturnInst>());
        expect_verified(m);
        expect_idempotent(k);
        expect_restructure_compatible(m, k);
    };

    "hoist_rejects_convergent_and_unsafe_instructions"_test = [] {
        {
            // SYNCHRONIZE_BLOCK is convergent and must stay in both arms.
            Module m;
            BasicBlock *body;
            auto *k = make_kernel_with_body(m, body);
            auto *def = k->definition();
            auto *t = def->create_basic_block();
            auto *f = def->create_basic_block();
            auto *cond = k->create_value_argument(Type::of<bool>());
            XIRBuilder builder;
            builder.set_insertion_point(body);
            builder.cond_br(cond, t, f);
            builder.set_insertion_point(t);
            static_cast<void>(builder.synchronize_block());
            builder.return_void();
            builder.set_insertion_point(f);
            static_cast<void>(builder.synchronize_block());
            builder.return_void();
            expect_verified(m);
            auto info = simplify_cfg_pass_run_on_function(k);
            expect(info.hoisted_common_inst_count == 0u);
            expect(count_thread_group(
                       def, ThreadGroupOp::SYNCHRONIZE_BLOCK) == 2u);
            expect_verified(m);
            expect_idempotent(k);
        }
        {
            // WARP_ACTIVE_SUM is a wave collective and must not be hoisted.
            Module m;
            BasicBlock *body;
            auto *k = make_kernel_with_body(m, body);
            auto *def = k->definition();
            auto *t = def->create_basic_block();
            auto *f = def->create_basic_block();
            auto *cond = k->create_value_argument(Type::of<bool>());
            auto *x = k->create_value_argument(Type::of<int>());
            XIRBuilder builder;
            builder.set_insertion_point(body);
            builder.cond_br(cond, t, f);
            builder.set_insertion_point(t);
            static_cast<void>(builder.call(
                Type::of<int>(), ThreadGroupOp::WARP_ACTIVE_SUM, {x}));
            builder.return_void();
            builder.set_insertion_point(f);
            static_cast<void>(builder.call(
                Type::of<int>(), ThreadGroupOp::WARP_ACTIVE_SUM, {x}));
            builder.return_void();
            expect_verified(m);
            auto info = simplify_cfg_pass_run_on_function(k);
            expect(info.hoisted_common_inst_count == 0u);
            expect(count_thread_group(
                       def, ThreadGroupOp::WARP_ACTIVE_SUM) == 2u);
            expect_verified(m);
            expect_idempotent(k);
        }
        {
            // Implicit-LOD texture sampling is derivative-dependent and must
            // not be hoisted out of divergent arms.
            Module m;
            BasicBlock *body;
            auto *k = make_kernel_with_body(m, body);
            auto *def = k->definition();
            auto *t = def->create_basic_block();
            auto *f = def->create_basic_block();
            auto *cond = k->create_value_argument(Type::of<bool>());
            auto *texture = k->create_resource_argument(
                Type::texture(Type::of<float>(), 2u));
            auto *uv = m.create_constant_zero(Type::of<float2>());
            auto *selector = m.create_constant_zero(Type::of<uint32_t>());
            XIRBuilder builder;
            builder.set_insertion_point(body);
            builder.cond_br(cond, t, f);
            builder.set_insertion_point(t);
            static_cast<void>(builder.call(
                Type::of<float4>(), ResourceQueryOp::TEXTURE2D_SAMPLE,
                {texture, uv, selector, selector}));
            builder.return_void();
            builder.set_insertion_point(f);
            static_cast<void>(builder.call(
                Type::of<float4>(), ResourceQueryOp::TEXTURE2D_SAMPLE,
                {texture, uv, selector, selector}));
            builder.return_void();
            expect_verified(m);
            auto info = simplify_cfg_pass_run_on_function(k);
            expect(info.hoisted_common_inst_count == 0u);
            expect(count_resource_query(
                       def, ResourceQueryOp::TEXTURE2D_SAMPLE) == 2u);
            expect_verified(m);
            expect_idempotent(k);
        }
        {
            // Integer division is not safe to speculate.
            Module m;
            BasicBlock *body;
            auto *k = make_kernel_with_body(m, body);
            auto *def = k->definition();
            auto *t = def->create_basic_block();
            auto *f = def->create_basic_block();
            auto *cond = k->create_value_argument(Type::of<bool>());
            auto *x = k->create_value_argument(Type::of<int>());
            auto *y = k->create_value_argument(Type::of<int>());
            XIRBuilder builder;
            builder.set_insertion_point(body);
            builder.cond_br(cond, t, f);
            builder.set_insertion_point(t);
            static_cast<void>(builder.call(
                Type::of<int>(), ArithmeticOp::BINARY_DIV, {x, y}));
            builder.return_void();
            builder.set_insertion_point(f);
            static_cast<void>(builder.call(
                Type::of<int>(), ArithmeticOp::BINARY_DIV, {x, y}));
            builder.return_void();
            expect_verified(m);
            auto info = simplify_cfg_pass_run_on_function(k);
            expect(info.hoisted_common_inst_count == 0u);
            expect(count_arithmetic(def, ArithmeticOp::BINARY_DIV) == 2u);
            expect_verified(m);
            expect_idempotent(k);
        }
    };

    "sink_common_tail_pure_instruction_zero_diff"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *t = def->create_basic_block();
        auto *f = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *x = k->create_value_argument(Type::of<int>());
        auto *one = int_constant(m, 1);
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *slot = builder.alloca_local(Type::of<int>());
        builder.cond_br(cond, t, f);
        builder.set_insertion_point(t);
        static_cast<void>(builder.load(Type::of<int>(), slot));
        auto *add_t = builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_ADD, {x, one});
        builder.br(merge);
        builder.set_insertion_point(f);
        static_cast<void>(builder.load(Type::of<int>(), slot));
        static_cast<void>(builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_ADD, {x, one}));
        builder.br(merge);
        builder.set_insertion_point(merge);
        builder.return_void();
        expect_verified(m);

        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.sunk_common_inst_count == 1u);
        expect(info.hoisted_common_inst_count == 0u);
        expect(count_arithmetic(def, ArithmeticOp::BINARY_ADD) == 1u);
        auto adds = collect_arithmetic(def, ArithmeticOp::BINARY_ADD);
        expect(adds.size() == 1u);
        if (adds.size() == 1u) {
            expect(adds[0u]->parent_block() == merge);
            expect(adds[0u]->operand(0u) == x);
            expect(adds[0u]->operand(1u) == one);
        }
        static_cast<void>(add_t);
        expect_verified(m);
        expect_idempotent(k);
        expect_restructure_compatible(m, k);
    };

    "sink_common_tail_pure_instruction_with_differing_operand_creates_phi"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *t = def->create_basic_block();
        auto *f = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *x = k->create_value_argument(Type::of<int>());
        auto *one = int_constant(m, 1);
        auto *two = int_constant(m, 2);
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *slot = builder.alloca_local(Type::of<int>());
        builder.cond_br(cond, t, f);
        builder.set_insertion_point(t);
        static_cast<void>(builder.load(Type::of<int>(), slot));
        auto *add_t = builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_ADD, {x, one});
        builder.br(merge);
        builder.set_insertion_point(f);
        static_cast<void>(builder.load(Type::of<int>(), slot));
        static_cast<void>(builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_ADD, {x, two}));
        builder.br(merge);
        builder.set_insertion_point(merge);
        builder.return_void();
        expect_verified(m);

        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.sunk_common_inst_count == 1u);
        expect(count_arithmetic(def, ArithmeticOp::BINARY_ADD) == 1u);
        auto adds = collect_arithmetic(def, ArithmeticOp::BINARY_ADD);
        expect(adds.size() == 1u);
        auto *phi = first_phi(merge);
        expect(phi != nullptr);
        if (!adds.empty()) {
            expect(adds[0u]->parent_block() == merge);
            expect(adds[0u]->operand_count() == 2u);
            expect(adds[0u]->operand(0u) == x);
            expect(adds[0u]->operand(1u) == phi);
        }
        if (phi != nullptr) {
            expect(phi->incoming_count() == 2u);
            expect(incoming_value_for(phi, t) == one);
            expect(incoming_value_for(phi, f) == two);
        }
        static_cast<void>(add_t);
        expect_verified(m);
        expect_idempotent(k);
        expect_restructure_compatible(m, k);
    };

    "sink_common_tail_store_with_differing_value_creates_phi"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *t = def->create_basic_block();
        auto *f = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *out = k->create_reference_argument(Type::of<int>());
        auto *one = int_constant(m, 1);
        auto *two = int_constant(m, 2);
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *slot = builder.alloca_local(Type::of<int>());
        builder.cond_br(cond, t, f);
        builder.set_insertion_point(t);
        static_cast<void>(builder.load(Type::of<int>(), slot));
        static_cast<void>(builder.store(out, one));
        builder.br(merge);
        builder.set_insertion_point(f);
        static_cast<void>(builder.load(Type::of<int>(), slot));
        static_cast<void>(builder.store(out, two));
        builder.br(merge);
        builder.set_insertion_point(merge);
        builder.return_void();
        expect_verified(m);

        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.sunk_common_inst_count == 1u);
        expect(count_stores(def) == 1u);
        expect(count_stores(def, merge) == 1u);
        StoreInst *sunk_store = nullptr;
        for (auto *inst : merge->instructions()) {
            if (inst->isa<StoreInst>()) {
                sunk_store = static_cast<StoreInst *>(inst);
                break;
            }
        }
        expect(sunk_store != nullptr);
        auto *phi = first_phi(merge);
        expect(phi != nullptr);
        if (sunk_store != nullptr && phi != nullptr) {
            expect(sunk_store->variable() == out);
            expect(sunk_store->value() == phi);
            expect(phi->incoming_count() == 2u);
            expect(incoming_value_for(phi, t) == one);
            expect(incoming_value_for(phi, f) == two);
        }
        expect_verified(m);
        expect_idempotent(k);
        expect_restructure_compatible(m, k);
    };

    "sink_rejects_convergent_and_volatile_instructions"_test = [] {
        {
            Module m;
            BasicBlock *body;
            auto *k = make_kernel_with_body(m, body);
            auto *def = k->definition();
            auto *t = def->create_basic_block();
            auto *f = def->create_basic_block();
            auto *merge = def->create_basic_block();
            auto *cond = k->create_value_argument(Type::of<bool>());
            XIRBuilder builder;
            builder.set_insertion_point(body);
            builder.cond_br(cond, t, f);
            builder.set_insertion_point(t);
            static_cast<void>(builder.synchronize_block());
            builder.br(merge);
            builder.set_insertion_point(f);
            static_cast<void>(builder.synchronize_block());
            builder.br(merge);
            builder.set_insertion_point(merge);
            builder.return_void();
            expect_verified(m);
            auto info = simplify_cfg_pass_run_on_function(k);
            expect(info.sunk_common_inst_count == 0u);
            expect(info.hoisted_common_inst_count == 0u);
            expect(count_thread_group(
                       def, ThreadGroupOp::SYNCHRONIZE_BLOCK) == 2u);
            expect_verified(m);
            expect_idempotent(k);
        }
        {
            Module m;
            BasicBlock *body;
            auto *k = make_kernel_with_body(m, body);
            auto *def = k->definition();
            auto *t = def->create_basic_block();
            auto *f = def->create_basic_block();
            auto *merge = def->create_basic_block();
            auto *cond = k->create_value_argument(Type::of<bool>());
            auto *x = k->create_value_argument(Type::of<int>());
            XIRBuilder builder;
            builder.set_insertion_point(body);
            builder.cond_br(cond, t, f);
            builder.set_insertion_point(t);
            static_cast<void>(builder.call(
                Type::of<int>(), ThreadGroupOp::WARP_ACTIVE_SUM, {x}));
            builder.br(merge);
            builder.set_insertion_point(f);
            static_cast<void>(builder.call(
                Type::of<int>(), ThreadGroupOp::WARP_ACTIVE_SUM, {x}));
            builder.br(merge);
            builder.set_insertion_point(merge);
            builder.return_void();
            expect_verified(m);
            auto info = simplify_cfg_pass_run_on_function(k);
            expect(info.sunk_common_inst_count == 0u);
            expect(info.hoisted_common_inst_count == 0u);
            expect(count_thread_group(
                       def, ThreadGroupOp::WARP_ACTIVE_SUM) == 2u);
            expect_verified(m);
            expect_idempotent(k);
        }
        {
            Module m;
            BasicBlock *body;
            auto *k = make_kernel_with_body(m, body);
            auto *def = k->definition();
            auto *t = def->create_basic_block();
            auto *f = def->create_basic_block();
            auto *merge = def->create_basic_block();
            auto *cond = k->create_value_argument(Type::of<bool>());
            auto *buffer = k->create_resource_argument(
                Type::buffer(Type::of<int>()));
            auto *zero = m.create_constant_zero(Type::of<uint32_t>());
            auto *one = int_constant(m, 1);
            auto *two = int_constant(m, 2);
            XIRBuilder builder;
            builder.set_insertion_point(body);
            builder.cond_br(cond, t, f);
            builder.set_insertion_point(t);
            static_cast<void>(builder.call(
                ResourceWriteOp::BUFFER_VOLATILE_WRITE,
                {buffer, zero, one}));
            builder.br(merge);
            builder.set_insertion_point(f);
            static_cast<void>(builder.call(
                ResourceWriteOp::BUFFER_VOLATILE_WRITE,
                {buffer, zero, two}));
            builder.br(merge);
            builder.set_insertion_point(merge);
            builder.return_void();
            expect_verified(m);
            auto info = simplify_cfg_pass_run_on_function(k);
            expect(info.sunk_common_inst_count == 0u);
            expect(info.hoisted_common_inst_count == 0u);
            expect(count_resource_write(
                       def, ResourceWriteOp::BUFFER_VOLATILE_WRITE) == 2u);
            expect_verified(m);
            expect_idempotent(k);
        }
    };

    "simplify_one_case_indexed_branch_to_cond_branch"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *true_block = def->create_basic_block();
        auto *false_block = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *selector = k->create_value_argument(Type::of<uint32_t>());
        auto *x = k->create_value_argument(Type::of<int>());
        auto *one = int_constant(m, 1);
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *indexed = builder.indexed_branch(selector);
        indexed->set_default_block(false_block);
        indexed->add_case(5u, true_block);
        indexed->add_comment("single-case switch");
        builder.set_insertion_point(true_block);
        static_cast<void>(builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_ADD, {x, one}));
        builder.br(exit);
        builder.set_insertion_point(false_block);
        static_cast<void>(builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_SUB, {x, one}));
        builder.br(exit);
        builder.set_insertion_point(exit);
        builder.return_void();
        expect_verified(m);

        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.simplified_switch_to_branch_or_select_count == 1u);
        expect(body->terminator()->isa<ConditionalBranchInst>());
        auto *branch =
            static_cast<ConditionalBranchInst *>(body->terminator());
        expect(branch->true_block() == true_block);
        expect(branch->false_block() == false_block);
        auto *condition = branch->condition();
        expect(condition != nullptr && condition->isa<ArithmeticInst>());
        if (condition != nullptr && condition->isa<ArithmeticInst>()) {
            auto *equal = static_cast<ArithmeticInst *>(condition);
            expect(equal->op() == ArithmeticOp::BINARY_EQUAL);
            expect(equal->operand_count() == 2u);
            expect(equal->operand(0u) == selector);
            expect(equal->operand(1u)->isa<Constant>());
            auto *constant =
                static_cast<Constant *>(equal->operand(1u));
            expect(constant->type() == selector->type());
            expect(constant->as<uint32_t>() == 5u);
        }
        expect(!branch->metadata_list().empty())
            << "terminator metadata must be cloned onto the replacement";
        expect_verified(m);
        expect_idempotent(k);
        expect_restructure_compatible(m, k);
    };

    "simplify_two_case_empty_arm_indexed_branch_to_select_chain"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *b0 = def->create_basic_block();
        auto *b1 = def->create_basic_block();
        auto *bd = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *selector = k->create_value_argument(Type::of<uint32_t>());
        auto *v0 = int_constant(m, 1);
        auto *v1 = int_constant(m, 2);
        auto *vd = int_constant(m, 3);
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *indexed = builder.indexed_branch(selector);
        indexed->set_default_block(bd);
        indexed->add_case(10u, b0);
        indexed->add_case(20u, b1);
        builder.set_insertion_point(b0);
        builder.br(merge);
        builder.set_insertion_point(b1);
        builder.br(merge);
        builder.set_insertion_point(bd);
        builder.br(merge);
        builder.set_insertion_point(merge);
        auto *phi = builder.phi(Type::of<int>());
        phi->add_incoming(v0, b0);
        phi->add_incoming(v1, b1);
        phi->add_incoming(vd, bd);
        builder.return_void();
        expect_verified(m);

        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.simplified_switch_to_branch_or_select_count == 1u);
        expect(info.folded_empty_diamond_to_select_count == 0u);
        expect(count_phi_insts(def) == 0u);
        auto selects =
            collect_arithmetic(def, ArithmeticOp::SELECT);
        auto equals =
            collect_arithmetic(def, ArithmeticOp::BINARY_EQUAL);
        expect(selects.size() == 2u);
        expect(equals.size() == 2u);
        if (selects.size() == 2u && equals.size() == 2u) {
            auto *inner = selects[0u];
            auto *outer = selects[1u];
            // inner = SELECT(vd, v1, idx == 20)
            expect(inner->operand_count() == 3u);
            expect(inner->operand(0u) == vd);
            expect(inner->operand(1u) == v1);
            expect(inner->operand(2u) == equals[1u]);
            // outer = SELECT(inner, v0, idx == 10)
            expect(outer->operand_count() == 3u);
            expect(outer->operand(0u) == inner);
            expect(outer->operand(1u) == v0);
            expect(outer->operand(2u) == equals[0u]);
            auto *eq0_constant = static_cast<Constant *>(
                equals[0u]->operand(1u));
            auto *eq1_constant = static_cast<Constant *>(
                equals[1u]->operand(1u));
            expect(eq0_constant->as<uint32_t>() == 10u);
            expect(eq1_constant->as<uint32_t>() == 20u);
        }
        expect_verified(m);
        expect_idempotent(k);
        expect_restructure_compatible(m, k);
    };

    "fold_empty_diamond_to_select_keeps_other_predecessor"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *header = def->create_basic_block();
        auto *t = def->create_basic_block();
        auto *f = def->create_basic_block();
        auto *other = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *select_cond = k->create_value_argument(Type::of<bool>());
        auto *arm_cond = k->create_value_argument(Type::of<bool>());
        auto *v_t = int_constant(m, 1);
        auto *v_f = int_constant(m, 2);
        auto *v_o = int_constant(m, 3);
        XIRBuilder builder;
        builder.set_insertion_point(body);
        builder.cond_br(select_cond, header, other);
        builder.set_insertion_point(header);
        builder.cond_br(arm_cond, t, f);
        builder.set_insertion_point(t);
        builder.br(merge);
        builder.set_insertion_point(f);
        builder.br(merge);
        builder.set_insertion_point(other);
        builder.br(merge);
        builder.set_insertion_point(merge);
        auto *phi = builder.phi(Type::of<int>());
        phi->add_incoming(v_t, t);
        phi->add_incoming(v_f, f);
        phi->add_incoming(v_o, other);
        builder.return_void();
        expect_verified(m);

        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.folded_empty_diamond_to_select_count == 1u);
        expect(header->terminator()->isa<BranchInst>());
        expect(static_cast<BranchInst *>(header->terminator())
                   ->target_block() == merge);
        auto selects =
            collect_arithmetic(def, ArithmeticOp::SELECT);
        expect(selects.size() == 1u);
        Value *select_value = selects.empty() ? nullptr : selects[0u];
        if (!selects.empty()) {
            expect(selects[0u]->parent_block() == header);
            expect(selects[0u]->operand_count() == 3u);
            // SELECT(false_val, true_val, cond)
            expect(selects[0u]->operand(0u) == v_f);
            expect(selects[0u]->operand(1u) == v_t);
            expect(selects[0u]->operand(2u) == arm_cond);
        }
        expect(phi->incoming_count() == 2u);
        expect(incoming_value_for(phi, header) == select_value);
        expect(incoming_value_for(phi, other) == v_o);
        expect_verified(m);
        expect_idempotent(k);
        expect_restructure_compatible(m, k);
    };

    "fold_empty_diamond_single_predecessors_remove_phi"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *t = def->create_basic_block();
        auto *f = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *v_t = int_constant(m, 1);
        auto *v_f = int_constant(m, 2);
        XIRBuilder builder;
        builder.set_insertion_point(body);
        builder.cond_br(cond, t, f);
        builder.set_insertion_point(t);
        builder.br(merge);
        builder.set_insertion_point(f);
        builder.br(merge);
        builder.set_insertion_point(merge);
        auto *phi = builder.phi(Type::of<int>());
        phi->add_incoming(v_t, t);
        phi->add_incoming(v_f, f);
        builder.return_void();
        expect_verified(m);

        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.folded_empty_diamond_to_select_count == 1u);
        expect(count_phi_insts(def) == 0u);
        auto selects =
            collect_arithmetic(def, ArithmeticOp::SELECT);
        expect(selects.size() == 1u);
        if (!selects.empty()) {
            expect(selects[0u]->parent_block() == body);
            expect(selects[0u]->operand_count() == 3u);
            expect(selects[0u]->operand(0u) == v_f);
            expect(selects[0u]->operand(1u) == v_t);
            expect(selects[0u]->operand(2u) == cond);
        }
        expect(body->terminator()->isa<ReturnInst>());
        expect_verified(m);
        expect_idempotent(k);
        expect_restructure_compatible(m, k);
    };

    "fold_empty_triangle_to_select_direct_arm"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *header = def->create_basic_block();
        auto *t = def->create_basic_block();
        auto *other = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *select_cond = k->create_value_argument(Type::of<bool>());
        auto *arm_cond = k->create_value_argument(Type::of<bool>());
        auto *v_t = int_constant(m, 1);
        auto *v_h = int_constant(m, 2);
        auto *v_o = int_constant(m, 3);
        XIRBuilder builder;
        builder.set_insertion_point(body);
        builder.cond_br(select_cond, header, other);
        builder.set_insertion_point(header);
        // True arm is an empty block jumping to merge; false arm jumps directly.
        builder.cond_br(arm_cond, t, merge);
        builder.set_insertion_point(t);
        builder.br(merge);
        builder.set_insertion_point(other);
        builder.br(merge);
        builder.set_insertion_point(merge);
        auto *phi = builder.phi(Type::of<int>());
        phi->add_incoming(v_t, t);
        phi->add_incoming(v_h, header);
        phi->add_incoming(v_o, other);
        builder.return_void();
        expect_verified(m);

        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.folded_empty_diamond_to_select_count == 1u);
        expect(header->terminator()->isa<BranchInst>());
        expect(static_cast<BranchInst *>(header->terminator())
                   ->target_block() == merge);
        auto selects =
            collect_arithmetic(def, ArithmeticOp::SELECT);
        expect(selects.size() == 1u);
        Value *select_value = selects.empty() ? nullptr : selects[0u];
        if (!selects.empty()) {
            expect(selects[0u]->parent_block() == header);
            // cond true -> t -> merge gives v_t; cond false -> direct gives v_h.
            expect(selects[0u]->operand(0u) == v_h);
            expect(selects[0u]->operand(1u) == v_t);
            expect(selects[0u]->operand(2u) == arm_cond);
        }
        expect(phi->incoming_count() == 2u);
        expect(incoming_value_for(phi, header) == select_value);
        expect(incoming_value_for(phi, other) == v_o);
        expect_verified(m);
        expect_idempotent(k);
        expect_restructure_compatible(m, k);
    };

    "fold_empty_triangle_single_predecessors_remove_phi"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *t = def->create_basic_block();
        auto *merge = def->create_basic_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *v_t = int_constant(m, 1);
        auto *v_h = int_constant(m, 2);
        XIRBuilder builder;
        builder.set_insertion_point(body);
        builder.cond_br(cond, t, merge);
        builder.set_insertion_point(t);
        builder.br(merge);
        builder.set_insertion_point(merge);
        auto *phi = builder.phi(Type::of<int>());
        phi->add_incoming(v_t, t);
        phi->add_incoming(v_h, body);
        builder.return_void();
        expect_verified(m);

        auto info = simplify_cfg_pass_run_on_function(k);
        expect(info.folded_empty_diamond_to_select_count == 1u);
        expect(count_phi_insts(def) == 0u);
        auto selects =
            collect_arithmetic(def, ArithmeticOp::SELECT);
        expect(selects.size() == 1u);
        if (!selects.empty()) {
            expect(selects[0u]->parent_block() == body);
            expect(selects[0u]->operand_count() == 3u);
            expect(selects[0u]->operand(0u) == v_h);
            expect(selects[0u]->operand(1u) == v_t);
            expect(selects[0u]->operand(2u) == cond);
        }
        expect(body->terminator()->isa<ReturnInst>());
        expect_verified(m);
        expect_idempotent(k);
        expect_restructure_compatible(m, k);
    };

    "simplify_cfg_report_publishes_new_counters_when_changed"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *def = k->definition();
        auto *target = def->create_basic_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *value = int_constant(m, 9);
        XIRBuilder builder;
        builder.set_insertion_point(body);
        builder.cond_br(cond, target, target);
        builder.set_insertion_point(target);
        auto *phi = builder.phi(Type::of<int>());
        phi->add_incoming(value, body);
        builder.return_void();
        expect_verified(m);

        PassReport report;
        auto info = simplify_cfg_pass_run_on_module(&m, &report);
        expect(info.folded_common_successor_count == 1u);
        auto found = false;
        for (auto &&entry : report.entries()) {
            if (entry.key == "folded_common_successor") {
                found = true;
                expect(entry.value == 1u);
            }
        }
        expect(found);
        // Seven legacy keys plus the one non-zero enhancement counter.
        expect(report.entries().size() == 8u);

        // The null-module legacy schema remains at seven entries.
        PassReport null_report;
        auto null_info = simplify_cfg_pass_run_on_module(nullptr, &null_report);
        expect(!null_info.changed());
        expect(null_report.entries().size() == 7u);
    };
}

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
    reg_simplify_cfg();
    return 0;
}
