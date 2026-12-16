// Test for XIR break_critical_edges pass.
// This test covers:
// - conditional branch critical edge splitting with PHI update and metadata preserve
// - non-critical edges (single distinct successor, single predecessor, degenerate arm)
// - IndexedBranchInst multi-case critical edge sharing one trampoline
// - skip_unreachable_targets option behavior
// - structured CFG and coroutine fail-closed rejection
// - restructure_cfg compatibility after breaking critical edges
// - direct split_critical_edge helper validation

#include "ut/ut.hpp"
#include <luisa/ast/type_registry.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/if.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/unreachable.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/break_critical_edges.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/restructure_cfg.h>
#include <luisa/xir/verifier.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

[[nodiscard]] KernelFunction *make_kernel_with_body(
    Module &m, BasicBlock *&body_out) noexcept {
    auto *k = m.create_kernel();
    body_out = k->create_body_block();
    return k;
}

[[nodiscard]] size_t count_blocks(FunctionDefinition *def) noexcept {
    size_t n = 0u;
    def->traverse_basic_blocks([&](BasicBlock *) noexcept { ++n; });
    return n;
}

[[nodiscard]] size_t count_predecessors(BasicBlock *block) noexcept {
    size_t n = 0u;
    block->traverse_predecessors(false, [&](BasicBlock *) noexcept { ++n; });
    return n;
}

[[nodiscard]] PhiInst *find_first_phi(BasicBlock *block) noexcept {
    for (auto *inst : block->instructions()) {
        if (inst->isa<PhiInst>()) {
            return static_cast<PhiInst *>(inst);
        }
    }
    return nullptr;
}

[[nodiscard]] size_t find_incoming_count(
    PhiInst *phi, BasicBlock *block) noexcept {
    size_t count = 0u;
    for (size_t i = 0u; i < phi->incoming_count(); ++i) {
        if (phi->incoming(i).block == block) { ++count; }
    }
    return count;
}

[[nodiscard]] Value *find_incoming_value(
    PhiInst *phi, BasicBlock *block) noexcept {
    for (size_t i = 0u; i < phi->incoming_count(); ++i) {
        auto incoming = phi->incoming(i);
        if (incoming.block == block) { return incoming.value; }
    }
    return nullptr;
}

}// namespace

void reg_break_critical_edges() {

    "split_conditional_critical_edge_direct_helper"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *target = def->create_basic_block();
        auto *other = def->create_basic_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *from_entry = m.create_constant_one(Type::of<int>());
        auto *from_other = m.create_constant_zero(Type::of<int>());

        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *entry_branch = b.cond_br(cond, target, other);
        entry_branch->add_comment("critical edge");
        b.set_insertion_point(other);
        b.br(target);
        b.set_insertion_point(target);
        auto *phi = b.phi(Type::of<int>());
        phi->add_incoming(from_entry, entry);
        phi->add_incoming(from_other, other);
        b.return_void();

        expect(xir_verify_module(&m).succeeded());
        auto *trampoline = split_critical_edge(entry, target);
        expect(trampoline != nullptr);
        if (trampoline == nullptr) { return; }
        expect(trampoline->parent_function() == k);
        expect(trampoline->is_terminated());
        expect(trampoline->terminator()->isa<BranchInst>());
        expect(static_cast<BranchInst *>(trampoline->terminator())
                   ->target_block() == target);
        expect(!entry_branch->metadata_list().empty())
            << "existing terminator metadata must be preserved";
        auto *new_entry_branch =
            static_cast<ConditionalBranchInst *>(entry->terminator());
        expect(new_entry_branch->true_block() == trampoline);
        expect(new_entry_branch->false_block() == other);
        expect(phi->incoming_count() == 2u);
        expect(find_incoming_count(phi, entry) == 0u);
        expect(find_incoming_count(phi, trampoline) == 1u);
        expect(find_incoming_value(phi, trampoline) == from_entry);
        expect(find_incoming_count(phi, other) == 1u);
        expect(find_incoming_value(phi, other) == from_other);
        expect(count_blocks(def) == 4u);
        expect(xir_verify_module(&m).succeeded());

        // Re-splitting the same edge is a no-op:
        // `entry` no longer targets `target` directly and the edge is not critical.
        expect(split_critical_edge(entry, target) == nullptr);
        expect(split_critical_edge(nullptr, target) == nullptr);
        expect(split_critical_edge(entry, nullptr) == nullptr);
        expect(count_blocks(def) == 4u);
    };

    "break_critical_edges_pass_conditional_and_idempotent"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *target = def->create_basic_block();
        auto *other = def->create_basic_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *from_entry = m.create_constant_one(Type::of<int>());
        auto *from_other = m.create_constant_zero(Type::of<int>());
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(cond, target, other);
        b.set_insertion_point(other);
        b.br(target);
        b.set_insertion_point(target);
        auto *phi = b.phi(Type::of<int>());
        phi->add_incoming(from_entry, entry);
        phi->add_incoming(from_other, other);
        b.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = break_critical_edges_pass_run_on_function(k);
        expect(info.changed());
        expect(info.split_edge_count == 1u);
        auto *branch = static_cast<ConditionalBranchInst *>(entry->terminator());
        auto *trampoline = branch->true_block();
        expect(trampoline != nullptr && trampoline != target &&
               trampoline != other);
        expect(count_predecessors(target) == 2u);
        expect(find_incoming_count(phi, trampoline) == 1u);
        expect(find_incoming_count(phi, other) == 1u);
        expect(count_blocks(def) == 4u);
        expect(xir_verify_module(&m).succeeded());

        auto second = break_critical_edges_pass_run_on_function(k);
        expect(!second.changed());
        expect(second.split_edge_count == 0u);
        expect(count_blocks(def) == 4u);
        expect(xir_verify_module(&m).succeeded());
    };

    "non_critical_edges_are_not_split"_test = [] {
        {
            // Degenerate conditional branch: both arms target the same block, so
            // there is only one distinct successor.
            Module m;
            BasicBlock *entry;
            auto *k = make_kernel_with_body(m, entry);
            auto *def = k->definition();
            auto *target = def->create_basic_block();
            auto *cond = k->create_value_argument(Type::of<bool>());
            XIRBuilder b;
            b.set_insertion_point(entry);
            b.cond_br(cond, target, target);
            b.set_insertion_point(target);
            b.return_void();
            expect(xir_verify_module(&m).succeeded());
            auto info = break_critical_edges_pass_run_on_function(k);
            expect(!info.changed());
            expect(info.split_edge_count == 0u);
            expect(count_blocks(def) == 2u);
            expect(entry->terminator()->isa<ConditionalBranchInst>());
            expect(static_cast<ConditionalBranchInst *>(entry->terminator())
                       ->true_block() == target);
            expect(static_cast<ConditionalBranchInst *>(entry->terminator())
                       ->false_block() == target);
            expect(xir_verify_module(&m).succeeded());
        }
        {
            // Target with a single predecessor block is not critical.
            Module m;
            BasicBlock *entry;
            auto *k = make_kernel_with_body(m, entry);
            auto *def = k->definition();
            auto *target = def->create_basic_block();
            auto *other = def->create_basic_block();
            auto *cond = k->create_value_argument(Type::of<bool>());
            XIRBuilder b;
            b.set_insertion_point(entry);
            b.cond_br(cond, target, other);
            b.set_insertion_point(target);
            b.return_void();
            b.set_insertion_point(other);
            b.return_void();
            expect(xir_verify_module(&m).succeeded());
            auto info = break_critical_edges_pass_run_on_function(k);
            expect(!info.changed());
            expect(count_blocks(def) == 3u);
            expect(xir_verify_module(&m).succeeded());
        }
        {
            // Single-successor source is never critical.
            Module m;
            BasicBlock *entry;
            auto *k = make_kernel_with_body(m, entry);
            auto *def = k->definition();
            auto *target = def->create_basic_block();
            XIRBuilder b;
            b.set_insertion_point(entry);
            b.br(target);
            b.set_insertion_point(target);
            b.return_void();
            expect(xir_verify_module(&m).succeeded());
            auto info = break_critical_edges_pass_run_on_function(k);
            expect(!info.changed());
            expect(count_blocks(def) == 2u);
            expect(xir_verify_module(&m).succeeded());
        }
    };

    "indexed_branch_multi_case_edge_shares_one_trampoline"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *target = def->create_basic_block();
        auto *other = def->create_basic_block();
        auto *selector = k->create_value_argument(Type::of<uint32_t>());
        auto *from_entry = m.create_constant_one(Type::of<int>());
        auto *from_other = m.create_constant_zero(Type::of<int>());
        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *indexed = b.indexed_branch(selector);
        indexed->set_default_block(target);
        indexed->add_case(0u, target);
        indexed->add_case(7u, other);
        b.set_insertion_point(other);
        b.br(target);
        b.set_insertion_point(target);
        auto *phi = b.phi(Type::of<int>());
        phi->add_incoming(from_entry, entry);
        phi->add_incoming(from_other, other);
        b.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = break_critical_edges_pass_run_on_function(k);
        expect(info.changed());
        expect(info.split_edge_count == 1u);
        expect(entry->terminator()->isa<IndexedBranchInst>());
        auto *new_indexed =
            static_cast<IndexedBranchInst *>(entry->terminator());
        auto *trampoline = new_indexed->default_block();
        expect(trampoline != nullptr && trampoline != target &&
               trampoline != other);
        // Default and case 0 both targeted `target` and must share one block.
        expect(new_indexed->case_count() == 2u);
        expect(new_indexed->case_block(0u) == trampoline);
        expect(new_indexed->case_block(1u) == other);
        expect(new_indexed->case_value(0u) == 0u);
        expect(new_indexed->case_value(1u) == 7u);
        expect(trampoline->terminator()->isa<BranchInst>());
        expect(static_cast<BranchInst *>(trampoline->terminator())
                   ->target_block() == target);
        expect(phi->incoming_count() == 2u);
        expect(find_incoming_count(phi, entry) == 0u);
        expect(find_incoming_count(phi, trampoline) == 1u);
        expect(find_incoming_value(phi, trampoline) == from_entry);
        expect(find_incoming_count(phi, other) == 1u);
        expect(find_incoming_value(phi, other) == from_other);
        expect(count_blocks(def) == 4u);
        expect(xir_verify_module(&m).succeeded());

        auto second = break_critical_edges_pass_run_on_function(k);
        expect(!second.changed());
        expect(second.split_edge_count == 0u);
        expect(count_blocks(def) == 4u);
        expect(xir_verify_module(&m).succeeded());
    };

    "skip_unreachable_targets_option"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *sink = def->create_basic_block();
        auto *other = def->create_basic_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(cond, sink, other);
        b.set_insertion_point(other);
        b.br(sink);
        b.set_insertion_point(sink);
        b.unreachable_();
        expect(xir_verify_module(&m).succeeded());

        // Default: unreachable-only sink targets are skipped.
        auto skipped = break_critical_edges_pass_run_on_function(k);
        expect(!skipped.changed());
        expect(skipped.split_edge_count == 0u);
        expect(count_blocks(def) == 3u);
        expect(static_cast<ConditionalBranchInst *>(entry->terminator())
                   ->true_block() == sink);
        expect(xir_verify_module(&m).succeeded());

        // Explicitly opting in splits the edge to the unreachable sink.
        auto split = break_critical_edges_pass_run_on_function(
            k, {.skip_unreachable_targets = false});
        expect(split.changed());
        expect(split.split_edge_count == 1u);
        expect(count_blocks(def) == 4u);
        auto *trampoline =
            static_cast<ConditionalBranchInst *>(entry->terminator())
                ->true_block();
        expect(trampoline != sink && trampoline != other);
        expect(trampoline->terminator()->isa<BranchInst>());
        expect(static_cast<BranchInst *>(trampoline->terminator())
                   ->target_block() == sink);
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
        auto before_blocks = count_blocks(def);
        auto before_text = static_cast<BasicBlock *>(body)->terminator();

        expect(split_critical_edge(body, true_block) == nullptr);
        auto info = break_critical_edges_pass_run_on_function(k);
        expect(!info.changed());
        expect(info.split_edge_count == 0u);
        expect(count_blocks(def) == before_blocks);
        expect(body->terminator() == before_text);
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
        auto before_blocks = count_blocks(def);
        expect(split_critical_edge(entry, suspend_block) == nullptr);
        auto info = break_critical_edges_pass_run_on_function(callable);
        expect(!info.changed());
        expect(info.split_edge_count == 0u);
        expect(count_blocks(def) == before_blocks);
        expect(xir_verify_module(&m).succeeded());
    };

    "restructure_cfg_succeeds_after_break_critical_edges"_test = [] {
        Module m;
        BasicBlock *entry;
        auto *k = make_kernel_with_body(m, entry);
        auto *def = k->definition();
        auto *left = def->create_basic_block();
        auto *right = def->create_basic_block();
        auto *other = def->create_basic_block();
        auto *join = def->create_basic_block();
        auto *body = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *c_entry = k->create_value_argument(Type::of<bool>());
        auto *c_inner = k->create_value_argument(Type::of<bool>());
        auto *c_loop = k->create_value_argument(Type::of<bool>());
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(c_entry, left, right);
        b.set_insertion_point(left);
        b.cond_br(c_inner, join, other);
        b.set_insertion_point(right);
        b.br(join);
        b.set_insertion_point(other);
        b.return_void();
        b.set_insertion_point(join);
        b.cond_br(c_loop, body, exit);
        b.set_insertion_point(body);
        b.br(join);
        b.set_insertion_point(exit);
        b.return_void();
        expect(xir_verify_module(&m).succeeded());

        auto info = break_critical_edges_pass_run_on_function(k);
        expect(info.split_edge_count >= 1u);
        expect(xir_verify_module(&m).succeeded());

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
    reg_break_critical_edges();
    return 0;
}
