#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/unreachable.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/break_critical_edges.h>
#include <luisa/xir/passes/pass_pipeline.h>

#include "helpers.h"

namespace luisa::compute::xir {

namespace break_critical_edges_detail {

[[nodiscard]] bool contains_coro_control_flow(FunctionDefinition *def) noexcept {
    if (def == nullptr) { return true; }
    for (auto *block : def->basic_blocks()) {
        if (block == nullptr) { continue; }
        for (auto *inst : block->instructions()) {
            switch (inst->derived_instruction_tag()) {
                case DerivedInstructionTag::CORO_SUSPEND:
                case DerivedInstructionTag::CORO_RESUME:
                case DerivedInstructionTag::CORO_TERMINATE: return true;
                default: break;
            }
        }
    }
    return false;
}

[[nodiscard]] bool is_unreachable_only_sink(BasicBlock *block) noexcept {
    if (block == nullptr || !block->is_terminated()) { return false; }
    auto *term = block->terminator();
    return term->isa<UnreachableInst>() &&
           block->instructions().front() == term;
}

[[nodiscard]] bool terminator_targets(BasicBlock *src, BasicBlock *dst) noexcept {
    if (src == nullptr || dst == nullptr || !src->is_terminated()) {
        return false;
    }
    auto *term = src->terminator();
    if (term->isa<ConditionalBranchInst>()) {
        auto *branch = static_cast<ConditionalBranchInst *>(term);
        return branch->true_block() == dst || branch->false_block() == dst;
    }
    if (term->isa<IndexedBranchInst>()) {
        auto *branch = static_cast<IndexedBranchInst *>(term);
        if (branch->default_block() == dst) { return true; }
        for (size_t i = 0u; i < branch->case_count(); ++i) {
            if (branch->case_block(i) == dst) { return true; }
        }
    }
    return false;
}

[[nodiscard]] bool is_critical_edge(
    BasicBlock *src, BasicBlock *dst,
    BreakCriticalEdgesOptions options) noexcept {
    if (src == nullptr || dst == nullptr) { return false; }
    auto *function = src->parent_function();
    if (function == nullptr || dst->parent_function() != function ||
        !function->is_definition()) {
        return false;
    }
    auto *def = static_cast<FunctionDefinition *>(function);
    if (dst == def->body_block()) { return false; }
    if (!src->is_terminated() || !dst->is_terminated()) { return false; }
    if (!terminator_targets(src, dst)) { return false; }
    // Successor and predecessor traversal report unique blocks. A degenerate
    // conditional branch or indexed branch whose arms all target `dst` is
    // therefore not a critical edge even though its terminator has duplicates.
    auto successor_count = size_t{0u};
    src->traverse_successors(false, [&](BasicBlock *) noexcept {
        ++successor_count;
    });
    if (successor_count <= 1u) { return false; }
    auto predecessor_count = size_t{0u};
    dst->traverse_predecessors(false, [&](BasicBlock *) noexcept {
        ++predecessor_count;
    });
    if (predecessor_count <= 1u) { return false; }
    if (options.skip_unreachable_targets && is_unreachable_only_sink(dst)) {
        return false;
    }
    return true;
}

[[nodiscard]] BasicBlock *split_critical_edge_impl(
    BasicBlock *src, BasicBlock *dst,
    BreakCriticalEdgesOptions options) noexcept {
    if (!is_critical_edge(src, dst, options)) { return nullptr; }
    auto *def = static_cast<FunctionDefinition *>(src->parent_function());
    auto *trampoline = def->create_basic_block();
    XIRBuilder builder;
    builder.set_insertion_point(trampoline);
    static_cast<void>(builder.br(dst));

    auto *term = src->terminator();
    if (term->isa<ConditionalBranchInst>()) {
        auto *branch = static_cast<ConditionalBranchInst *>(term);
        if (branch->true_block() == dst) { branch->set_true_target(trampoline); }
        if (branch->false_block() == dst) { branch->set_false_target(trampoline); }
    } else {
        // Every slot targeting `dst` shares the same trampoline so `dst` keeps
        // exactly one predecessor block (and one PHI entry) for this source.
        auto *branch = static_cast<IndexedBranchInst *>(term);
        if (branch->default_block() == dst) {
            branch->set_default_block(trampoline);
        }
        for (size_t i = 0u; i < branch->case_count(); ++i) {
            if (branch->case_block(i) == dst) {
                branch->set_case_block(i, trampoline);
            }
        }
    }

    for (auto *inst : dst->instructions()) {
        if (!inst->isa<PhiInst>()) { continue; }
        auto *phi = static_cast<PhiInst *>(inst);
        auto replaced = false;
        for (size_t i = phi->incoming_count(); i-- > 0u;) {
            auto incoming = phi->incoming(i);
            if (incoming.block != src) { continue; }
            if (!replaced) {
                phi->set_incoming(i, incoming.value, trampoline);
                replaced = true;
            } else {
                // Malformed duplicate predecessor entries collapse to one.
                phi->remove_incoming(i);
            }
        }
    }
    return trampoline;
}

[[nodiscard]] luisa::vector<BasicBlock *> collect_reachable_blocks_in_order(
    FunctionDefinition *def) noexcept {
    luisa::vector<BasicBlock *> order;
    if (def == nullptr || def->body_block() == nullptr) { return order; }
    luisa::unordered_set<BasicBlock *> reachable;
    luisa::vector<BasicBlock *> work;
    auto add = [&](BasicBlock *block) noexcept {
        if (block != nullptr && reachable.emplace(block).second) {
            work.emplace_back(block);
        }
    };
    add(def->body_block());
    while (!work.empty()) {
        auto *block = work.back();
        work.pop_back();
        if (block->is_terminated()) {
            block->traverse_successors(false, [&](BasicBlock *succ) noexcept {
                add(succ);
            });
        }
    }
    order.reserve(reachable.size());
    for (auto *block : def->basic_blocks()) {
        if (block != nullptr && reachable.contains(block)) {
            order.emplace_back(block);
        }
    }
    return order;
}

}// namespace break_critical_edges_detail

BasicBlock *split_critical_edge(
    BasicBlock *src, BasicBlock *dst,
    BreakCriticalEdgesOptions options) noexcept {
    if (src == nullptr || dst == nullptr) { return nullptr; }
    auto *function = src->parent_function();
    if (function == nullptr || dst->parent_function() != function ||
        !function->is_definition()) {
        return nullptr;
    }
    auto *def = static_cast<FunctionDefinition *>(function);
    if (contains_structured_control_flow(def) ||
        break_critical_edges_detail::contains_coro_control_flow(def)) {
        return nullptr;
    }
    return break_critical_edges_detail::split_critical_edge_impl(
        src, dst, options);
}

BreakCriticalEdgesInfo break_critical_edges_pass_run_on_function(
    Function *function, BreakCriticalEdgesOptions options) noexcept {
    BreakCriticalEdgesInfo info;
    if (function == nullptr || !function->is_definition()) { return info; }
    auto *def = static_cast<FunctionDefinition *>(function);
    if (def->body_block() == nullptr) { return info; }
    if (contains_structured_control_flow(def) ||
        break_critical_edges_detail::contains_coro_control_flow(def)) {
        return info;
    }

    struct EdgeCandidate {
        BasicBlock *src;
        BasicBlock *dst;
    };
    luisa::vector<EdgeCandidate> candidates;
    auto blocks =
        break_critical_edges_detail::collect_reachable_blocks_in_order(def);
    for (auto *src : blocks) {
        if (src == nullptr || !src->is_terminated()) { continue; }
        auto *term = src->terminator();
        if (!term->isa<ConditionalBranchInst>() &&
            !term->isa<IndexedBranchInst>()) {
            continue;
        }
        src->traverse_successors(false, [&](BasicBlock *dst) noexcept {
            if (break_critical_edges_detail::is_critical_edge(
                    src, dst, options)) {
                candidates.emplace_back(EdgeCandidate{src, dst});
            }
        });
    }
    // Candidates were snapshotted before any mutation, so trampolines created
    // by an earlier split can never be re-split in the same invocation.
    for (auto &candidate : candidates) {
        if (break_critical_edges_detail::split_critical_edge_impl(
                candidate.src, candidate.dst, options) != nullptr) {
            ++info.split_edge_count;
        }
    }
    return info;
}

BreakCriticalEdgesInfo break_critical_edges_pass_run_on_module(
    Module *module, PassReport *report) noexcept {
    return break_critical_edges_pass_run_on_module(
        module, BreakCriticalEdgesOptions{}, report);
}

BreakCriticalEdgesInfo break_critical_edges_pass_run_on_module(
    Module *module, BreakCriticalEdgesOptions options,
    PassReport *report) noexcept {
    BreakCriticalEdgesInfo info;
    if (module != nullptr) {
        for (auto *function : module->function_list()) {
            auto sub = break_critical_edges_pass_run_on_function(
                function, options);
            info.split_edge_count += sub.split_edge_count;
        }
    }
    if (report != nullptr) {
        report->set("split_edge", info.split_edge_count);
    }
    return info;
}

}// namespace luisa::compute::xir
