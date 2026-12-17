#include <luisa/xir/passes/loop_simplify.h>

#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/switch.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/pass_pipeline.h>

#include "helpers.h"
#include "natural_loop.h"

namespace luisa::compute::xir {

namespace loop_simplify_detail {

[[nodiscard]] bool terminator_can_retarget(Instruction *terminator) noexcept {
    if (terminator == nullptr) { return false; }
    switch (terminator->derived_instruction_tag()) {
        case DerivedInstructionTag::BRANCH:
        case DerivedInstructionTag::CONDITIONAL_BRANCH:
        case DerivedInstructionTag::INDEXED_BRANCH:
        case DerivedInstructionTag::SWITCH: return true;
        default: return false;
    }
}

// Redirects every executable edge from `source` targeting `old_target` to
// `new_target`. A multi-way branch may reference the same block through its
// default arm and several cases; every matching operand is retargeted while
// the block-level predecessor relation remains unique.
[[nodiscard]] bool retarget_edges(BasicBlock *source,
                                  BasicBlock *old_target,
                                  BasicBlock *new_target) noexcept {
    if (source == nullptr || old_target == nullptr || new_target == nullptr ||
        !source->is_terminated()) {
        return false;
    }
    auto *terminator = source->terminator();
    switch (terminator->derived_instruction_tag()) {
        case DerivedInstructionTag::BRANCH: {
            auto *branch = static_cast<BranchInst *>(terminator);
            if (branch->target_block() == old_target) {
                branch->set_target_block(new_target);
                return true;
            }
            return false;
        }
        case DerivedInstructionTag::CONDITIONAL_BRANCH: {
            auto *branch = static_cast<ConditionalBranchInst *>(terminator);
            auto changed = false;
            if (branch->true_block() == old_target) {
                branch->set_true_target(new_target);
                changed = true;
            }
            if (branch->false_block() == old_target) {
                branch->set_false_target(new_target);
                changed = true;
            }
            return changed;
        }
        case DerivedInstructionTag::SWITCH:
        case DerivedInstructionTag::INDEXED_BRANCH: {
            auto *branch = static_cast<IndexedBranchTerminatorInstruction *>(terminator);
            auto changed = false;
            if (branch->default_block() == old_target) {
                branch->set_default_block(new_target);
                changed = true;
            }
            for (auto i = 0u; i < branch->case_count(); ++i) {
                if (branch->case_block(i) == old_target) {
                    branch->set_case_block(i, new_target);
                    changed = true;
                }
            }
            return changed;
        }
        default: return false;
    }
}

[[nodiscard]] bool contains_coro_control_flow(FunctionDefinition *def) noexcept {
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

[[nodiscard]] luisa::vector<BasicBlock *> unique_predecessors(BasicBlock *block) noexcept {
    luisa::vector<BasicBlock *> predecessors;
    if (block == nullptr) { return predecessors; }
    block->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
        if (pred != nullptr) { predecessors.emplace_back(pred); }
    });
    return predecessors;
}

[[nodiscard]] bool is_phi_prefix_instruction(Instruction *inst) noexcept {
    return inst != nullptr && inst->isa<PhiInst>();
}

// Checks that every header/exit PHI has exactly one incoming entry for each
// unique predecessor block. `moved_preds` must be a subset of those
// predecessors.
[[nodiscard]] bool validate_phi_entries(
    BasicBlock *block,
    const luisa::unordered_set<BasicBlock *> &all_preds,
    const luisa::unordered_set<BasicBlock *> &moved_preds) noexcept {
    if (block == nullptr) { return false; }
    for (auto *pred : moved_preds) {
        if (!all_preds.contains(pred)) { return false; }
    }
    for (auto *inst : block->instructions()) {
        if (!is_phi_prefix_instruction(inst)) { break; }
        auto *phi = static_cast<PhiInst *>(inst);
        if (phi->incoming_count() != all_preds.size()) { return false; }
        auto seen = luisa::unordered_set<BasicBlock *>{};
        for (auto i = 0u; i < phi->incoming_count(); ++i) {
            auto incoming = phi->incoming(i);
            if (incoming.value == nullptr || incoming.block == nullptr) { return false; }
            if (!all_preds.contains(incoming.block)) { return false; }
            if (!seen.emplace(incoming.block).second) { return false; }
        }
        if (seen.size() != all_preds.size()) { return false; }
        if (!moved_preds.empty()) {
            auto moved_count = size_t{0u};
            for (auto i = 0u; i < phi->incoming_count(); ++i) {
                if (moved_preds.contains(phi->incoming(i).block)) { ++moved_count; }
            }
            if (moved_count != moved_preds.size()) { return false; }
        }
    }
    return true;
}

struct PhiEntry {
    Value *value;
    BasicBlock *block;
};

// Moves the incoming entries from `moved_preds` out of every PHI in
// `target_block` into new PHIs in `new_block` (or directly rewires to
// `new_block` when all moved values are identical). The caller must have
// validated the PHIs and must redirect the corresponding edges afterwards.
void split_block_phis(BasicBlock *target_block,
                      const luisa::unordered_set<BasicBlock *> &moved_preds,
                      BasicBlock *new_block) noexcept {
    if (target_block == nullptr || new_block == nullptr || moved_preds.empty()) { return; }
    XIRBuilder builder;
    builder.set_insertion_point(new_block->instructions().head_sentinel());
    for (auto *inst : target_block->instructions()) {
        if (!is_phi_prefix_instruction(inst)) { break; }
        auto *phi = static_cast<PhiInst *>(inst);
        luisa::vector<PhiEntry> moved;
        for (auto i = 0u; i < phi->incoming_count(); ++i) {
            auto incoming = phi->incoming(i);
            if (moved_preds.contains(incoming.block)) {
                moved.emplace_back(PhiEntry{.value = incoming.value,
                                            .block = incoming.block});
            }
        }
        if (moved.empty()) { continue; }
        auto all_same = true;
        auto *first_value = moved.front().value;
        for (auto &entry : moved) {
            if (entry.value != first_value) {
                all_same = false;
                break;
            }
        }
        Value *replacement = nullptr;
        if (all_same) {
            replacement = first_value;
        } else {
            auto *new_phi = builder.phi(phi->type());
            luisa::unordered_set<BasicBlock *> seen;
            for (auto &entry : moved) {
                if (seen.emplace(entry.block).second) {
                    new_phi->add_incoming(entry.value, entry.block);
                }
            }
            replacement = new_phi;
        }
        for (auto i = phi->incoming_count(); i-- > 0u;) {
            if (moved_preds.contains(phi->incoming(i).block)) {
                phi->remove_incoming(i);
            }
        }
        phi->add_incoming(replacement, new_block);
    }
}

[[nodiscard]] bool try_insert_preheader(
    FunctionDefinition *def, const NaturalLoop &loop,
    LoopSimplifyInfo &info) noexcept {
    auto *header = loop.header;
    if (header == nullptr || header == def->body_block()) { return false; }
    if (loop.preheader != nullptr) { return false; }
    auto all_preds = unique_predecessors(header);
    luisa::vector<BasicBlock *> outside_preds;
    luisa::unordered_set<BasicBlock *> all_pred_set;
    luisa::unordered_set<BasicBlock *> outside_pred_set;
    for (auto *pred : all_preds) {
        all_pred_set.emplace(pred);
        if (!loop.contains(pred)) {
            outside_preds.emplace_back(pred);
            outside_pred_set.emplace(pred);
        }
    }
    if (outside_preds.empty()) { return false; }
    for (auto *pred : outside_preds) {
        if (pred == nullptr || !pred->is_terminated() ||
            !terminator_can_retarget(pred->terminator())) {
            return false;
        }
    }
    if (!validate_phi_entries(header, all_pred_set, outside_pred_set)) { return false; }
    // All checks passed; mutate.
    auto *preheader = def->create_basic_block();
    if (preheader == nullptr) { return false; }
    XIRBuilder builder;
    builder.set_insertion_point(preheader);
    builder.br(header);
    split_block_phis(header, outside_pred_set, preheader);
    for (auto *pred : outside_preds) {
        static_cast<void>(retarget_edges(pred, header, preheader));
    }
    ++info.preheader_inserted_count;
    return true;
}

[[nodiscard]] bool try_insert_latch(
    FunctionDefinition *def, const NaturalLoop &loop,
    LoopSimplifyInfo &info) noexcept {
    auto *header = loop.header;
    if (header == nullptr || loop.latches.size() <= 1u) { return false; }
    auto all_preds = unique_predecessors(header);
    luisa::unordered_set<BasicBlock *> all_pred_set;
    for (auto *pred : all_preds) { all_pred_set.emplace(pred); }
    luisa::unordered_set<BasicBlock *> latch_set;
    for (auto *latch : loop.latches) {
        if (latch == nullptr || !latch->is_terminated() ||
            !terminator_can_retarget(latch->terminator())) {
            return false;
        }
        if (!all_pred_set.contains(latch)) { return false; }
        if (!latch_set.emplace(latch).second) { return false; }
    }
    if (!validate_phi_entries(header, all_pred_set, latch_set)) { return false; }
    // All checks passed; mutate.
    auto *latch_block = def->create_basic_block();
    if (latch_block == nullptr) { return false; }
    XIRBuilder builder;
    builder.set_insertion_point(latch_block);
    builder.br(header);
    split_block_phis(header, latch_set, latch_block);
    for (auto *old_latch : loop.latches) {
        static_cast<void>(retarget_edges(old_latch, header, latch_block));
    }
    ++info.latch_inserted_count;
    return true;
}

[[nodiscard]] bool try_split_dedicated_exit(
    FunctionDefinition *def, const NaturalLoop &loop,
    LoopSimplifyInfo &info) noexcept {
    for (auto *exit_block : loop.exit_blocks) {
        if (exit_block == nullptr) { continue; }
        auto all_preds = unique_predecessors(exit_block);
        if (all_preds.empty()) { continue; }
        luisa::unordered_set<BasicBlock *> all_pred_set;
        luisa::unordered_set<BasicBlock *> in_loop_pred_set;
        luisa::vector<BasicBlock *> in_loop_preds;
        auto out_of_loop_pred_count = 0u;
        for (auto *pred : all_preds) {
            all_pred_set.emplace(pred);
            if (loop.contains(pred)) {
                in_loop_preds.emplace_back(pred);
                in_loop_pred_set.emplace(pred);
            } else {
                ++out_of_loop_pred_count;
            }
        }
        if (in_loop_preds.empty() || out_of_loop_pred_count == 0u) { continue; }
        auto retargetable = true;
        for (auto *pred : in_loop_preds) {
            if (!pred->is_terminated() ||
                !terminator_can_retarget(pred->terminator())) {
                retargetable = false;
                break;
            }
        }
        if (!retargetable) { continue; }
        if (!validate_phi_entries(exit_block, all_pred_set, in_loop_pred_set)) { continue; }
        // All checks passed; mutate.
        auto *dedicated_exit = def->create_basic_block();
        if (dedicated_exit == nullptr) { return false; }
        XIRBuilder builder;
        builder.set_insertion_point(dedicated_exit);
        builder.br(exit_block);
        split_block_phis(exit_block, in_loop_pred_set, dedicated_exit);
        for (auto *pred : in_loop_preds) {
            static_cast<void>(retarget_edges(pred, exit_block, dedicated_exit));
        }
        ++info.dedicated_exit_inserted_count;
        return true;
    }
    return false;
}

[[nodiscard]] LoopSimplifyInfo run_on_definition(FunctionDefinition *def) noexcept {
    LoopSimplifyInfo info;
    if (def == nullptr || def->body_block() == nullptr) { return info; }
    if (contains_structured_control_flow(def)) { return info; }
    if (contains_coro_control_flow(def)) { return info; }
    if (!function_may_have_loops(def)) { return info; }
    auto max_steps = size_t{1024u};
    for (auto *block : def->basic_blocks()) {
        static_cast<void>(block);
        max_steps += 16u;
    }
    for (auto step = size_t{0u}; step < max_steps; ++step) {
        auto dom_tree = compute_dom_tree(
            def, {.compute_dominance_frontiers = false});
        if (dom_tree.root() == nullptr) { break; }
        auto loops = discover_natural_loops(def, dom_tree);
        if (loops.empty()) { break; }
        auto mutated = false;
        // Batch pairwise-disjoint loop rewrites per rebuild. A loop whose
        // blocks or header/exit predecessors overlap an already-mutated loop
        // is deferred to the next DominatorTree/NaturalLoops rebuild.
        luisa::unordered_set<BasicBlock *> touched;
        luisa::vector<BasicBlock *> involved;
        auto loop_collides = [&](const NaturalLoop &loop) noexcept {
            involved.clear();
            auto add = [&](BasicBlock *block) noexcept {
                if (block != nullptr) { involved.emplace_back(block); }
            };
            add(loop.header);
            for (auto *block : loop.body_blocks) { add(block); }
            for (auto *latch : loop.latches) { add(latch); }
            for (auto *exit_block : loop.exit_blocks) {
                add(exit_block);
                for (auto *pred : unique_predecessors(exit_block)) {
                    add(pred);
                }
            }
            if (loop.header != nullptr) {
                for (auto *pred : unique_predecessors(loop.header)) {
                    add(pred);
                }
            }
            for (auto *block : involved) {
                if (touched.contains(block)) { return true; }
            }
            return false;
        };
        // discover_natural_loops orders inner-to-outer; process outer-to-inner.
        for (auto iter = loops.rbegin(); iter != loops.rend(); ++iter) {
            auto &loop = *iter;
            if (loop_collides(loop)) { continue; }
            if (try_insert_preheader(def, loop, info) ||
                try_insert_latch(def, loop, info) ||
                try_split_dedicated_exit(def, loop, info)) {
                mutated = true;
                for (auto *block : involved) {
                    touched.emplace(block);
                }
            }
        }
        if (!mutated) { break; }
    }
    return info;
}

}// namespace loop_simplify_detail

using namespace loop_simplify_detail;

LoopSimplifyInfo loop_simplify_pass_run_on_function(Function *function) noexcept {
    if (function == nullptr) { return {}; }
    return run_on_definition(function->definition());
}

LoopSimplifyInfo loop_simplify_pass_run_on_module(Module *module, PassReport *report) noexcept {
    LoopSimplifyInfo info;
    if (module != nullptr) {
        for (auto *function : module->function_list()) {
            if (function == nullptr) { continue; }
            auto function_info = loop_simplify_pass_run_on_function(function);
            info.preheader_inserted_count += function_info.preheader_inserted_count;
            info.latch_inserted_count += function_info.latch_inserted_count;
            info.dedicated_exit_inserted_count += function_info.dedicated_exit_inserted_count;
        }
    }
    if (report != nullptr) {
        report->set("preheader_inserted", info.preheader_inserted_count);
        report->set("latch_inserted", info.latch_inserted_count);
        report->set("dedicated_exit_inserted", info.dedicated_exit_inserted_count);
    }
    return info;
}

}// namespace luisa::compute::xir
