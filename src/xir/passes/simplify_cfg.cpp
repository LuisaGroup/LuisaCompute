#include <luisa/core/logging.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/if.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/switch.h>
#include <luisa/xir/instructions/unreachable.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/simplify_cfg.h>
#include <luisa/xir/passes/pass_pipeline.h>

#include "coro_semantic_cfg.h"
#include "helpers.h"
#include "natural_loop.h"

namespace luisa::compute::xir {

namespace detail {

[[nodiscard]] static bool retarget_terminator(Instruction *term, BasicBlock *from, BasicBlock *to) noexcept {
    if (term == nullptr || from == nullptr || to == nullptr) { return false; }
    auto changed = false;
    switch (term->derived_instruction_tag()) {
        case DerivedInstructionTag::BRANCH: {
            auto br = static_cast<BranchInst *>(term);
            if (br->target_block() == from) {
                br->set_target_block(to);
                changed = true;
            }
            break;
        }
        case DerivedInstructionTag::CONDITIONAL_BRANCH: {
            auto cb = static_cast<ConditionalBranchInst *>(term);
            if (cb->true_block() == from) {
                cb->set_true_target(to);
                changed = true;
            }
            if (cb->false_block() == from) {
                cb->set_false_target(to);
                changed = true;
            }
            break;
        }
        case DerivedInstructionTag::IF: {
            auto if_inst = static_cast<IfInst *>(term);
            if (if_inst->true_block() == from) {
                if_inst->set_true_target(to);
                changed = true;
            }
            if (if_inst->false_block() == from) {
                if_inst->set_false_target(to);
                changed = true;
            }
            break;
        }
        case DerivedInstructionTag::SWITCH:
        case DerivedInstructionTag::INDEXED_BRANCH: {
            auto sw = static_cast<
                IndexedBranchTerminatorInstruction *>(term);
            if (sw->default_block() == from) {
                sw->set_default_block(to);
                changed = true;
            }
            for (size_t i = 0; i < sw->case_count(); ++i) {
                if (sw->case_block(i) == from) {
                    sw->set_case_block(i, to);
                    changed = true;
                }
            }
            break;
        }
        default: break;
    }
    return changed;
}

[[nodiscard]] static luisa::vector<BasicBlock *> collect_structurally_reachable_order(
    FunctionDefinition *def) noexcept;

static bool fold_constant_cond_br(
    FunctionDefinition *def,
    const luisa::vector<BasicBlock *> &blocks,
    SimplifyCFGInfo &info) noexcept {
    luisa::unordered_map<BasicBlock *, LoopInst *> loop_prepares;
    for (auto *block : blocks) {
        if (block != nullptr && block->is_terminated() &&
            block->terminator()->isa<LoopInst>()) {
            auto *loop = static_cast<LoopInst *>(block->terminator());
            if (loop->prepare_block() != nullptr) {
                loop_prepares.emplace(loop->prepare_block(), loop);
            }
        }
    }
    luisa::vector<ConditionalBranchInst *> targets;
    for (auto *bb : blocks) {
        if (bb == nullptr) { continue; }
        auto t = bb->terminator();
        if (t != nullptr && t->isa<ConditionalBranchInst>()) {
            auto cb = static_cast<ConditionalBranchInst *>(t);
            auto cond = cb->condition();
            if (cb->true_block() != nullptr && cb->true_block() == cb->false_block()) {
                targets.push_back(cb);
            } else if (cond != nullptr && cond->isa<Constant>()) {
                auto cc = static_cast<Constant *>(cond);
                if (cc->type() != nullptr && cc->type()->is_bool()) {
                    // A canonical structured Loop prepare may be simplified
                    // to Branch(body) when true. Branch(merge) when false,
                    // however, destroys the prepare/body/update contract
                    // while leaving the owning LoopInst in place.
                    auto prepare = loop_prepares.find(bb);
                    if (!cc->as<bool>() &&
                        prepare != loop_prepares.end() &&
                        cb->true_block() ==
                            prepare->second->body_block() &&
                        cb->false_block() ==
                            prepare->second->merge_block()) {
                        continue;
                    }
                    targets.push_back(cb);
                }
            }
        }
    }
    if (targets.empty()) return false;
    auto any = false;
    for (auto cb : targets) {
        auto bb = cb->parent_block();
        if (bb == nullptr) { continue; }
        BasicBlock *taken = nullptr;
        if (cb->true_block() != nullptr && cb->true_block() == cb->false_block()) {
            taken = cb->true_block();
        } else {
            auto c = static_cast<Constant *>(cb->condition());
            taken = c->as<bool>() ? cb->true_block() : cb->false_block();
        }
        if (taken == nullptr) { continue; }
        auto *dropped = taken == cb->true_block() ? cb->false_block() : cb->true_block();
        // Replacing the conditional branch removes `bb` as a predecessor of the
        // untaken successor. Keep its phi nodes in sync with that CFG update.
        // Degenerate branches (`true == false`) still retain the edge, so there
        // is no incoming to remove in that case.
        if (dropped != nullptr && dropped != taken) {
            for (auto *inst : dropped->instructions()) {
                if (!inst->isa<PhiInst>()) { continue; }
                auto *phi = static_cast<PhiInst *>(inst);
                for (size_t i = phi->incoming_count(); i-- > 0u;) {
                    if (phi->incoming(i).block == bb) { phi->remove_incoming(i); }
                }
            }
        }
        auto removed = cb->remove_self();
        XIRBuilder b;
        b.set_insertion_point(bb);
        auto *branch = b.br(taken);
        for (auto *metadata : removed->metadata_list()) {
            branch->metadata_list().push_front(metadata->clone());
        }
        ++info.folded_constant_cond_br_count;
        any = true;
    }
    return any;
}

[[nodiscard]] static luisa::optional<
    IndexedBranchTerminatorInstruction::case_value_type>
evaluate_constant_indexed_branch(Value *value) noexcept {
    if (value == nullptr || !value->isa<Constant>()) {
        return luisa::nullopt;
    }
    auto *constant = static_cast<Constant *>(value);
    switch (constant->type()->tag()) {
        case Type::Tag::BOOL: return constant->as<bool>();
        case Type::Tag::INT8:
            return luisa::bit_cast<uint8_t>(constant->as<int8_t>());
        case Type::Tag::UINT8: return constant->as<uint8_t>();
        case Type::Tag::INT16:
            return luisa::bit_cast<uint16_t>(constant->as<int16_t>());
        case Type::Tag::UINT16: return constant->as<uint16_t>();
        case Type::Tag::INT32:
            return luisa::bit_cast<uint32_t>(constant->as<int32_t>());
        case Type::Tag::UINT32: return constant->as<uint32_t>();
        case Type::Tag::INT64:
            return luisa::bit_cast<uint64_t>(constant->as<int64_t>());
        case Type::Tag::UINT64: return constant->as<uint64_t>();
        default: return luisa::nullopt;
    }
}

[[nodiscard]] static bool is_pure_unreachable_block(const BasicBlock *bb) noexcept {
    return bb != nullptr && !bb->instructions().empty() &&
           bb->instructions().front() == bb->terminator() &&
           bb->terminator()->isa<UnreachableInst>();
}

[[nodiscard]] static BasicBlock *degenerate_indexed_branch_target(
    IndexedBranchInst *indexed_branch) noexcept {
    if (indexed_branch == nullptr) { return nullptr; }
    auto *default_bb = indexed_branch->default_block();
    if (default_bb == nullptr) { return nullptr; }
    if (indexed_branch->case_count() == 0u) {
        return default_bb;
    }
    auto has_unreachable_target = is_pure_unreachable_block(default_bb);
    BasicBlock *unique_live = has_unreachable_target ? nullptr : default_bb;
    auto live_ambiguous = false;
    for (auto i = 0u; i < indexed_branch->case_count(); ++i) {
        auto *target = indexed_branch->case_block(i);
        if (target == nullptr) { return nullptr; }
        if (is_pure_unreachable_block(target)) {
            has_unreachable_target = true;
        } else if (unique_live == nullptr) {
            unique_live = target;
        } else if (unique_live != target) {
            live_ambiguous = true;
        }
    }
    if (has_unreachable_target && !live_ambiguous) {
        return unique_live != nullptr ? unique_live : default_bb;
    }
    return nullptr;
}

static bool fold_constant_indexed_branch(
    FunctionDefinition *def,
    const luisa::vector<BasicBlock *> &blocks,
    SimplifyCFGInfo &info) noexcept {
    struct Candidate {
        IndexedBranchInst *inst{nullptr};
        bool is_constant{false};
        IndexedBranchTerminatorInstruction::case_value_type constant_selector{0u};
        BasicBlock *degenerate_target{nullptr};
    };
    luisa::vector<Candidate> candidates;
    for (auto *block : blocks) {
        if (block != nullptr && block->is_terminated() &&
            block->terminator()->isa<IndexedBranchInst>()) {
            auto *indexed_branch =
                static_cast<IndexedBranchInst *>(block->terminator());
            if (auto selector = evaluate_constant_indexed_branch(
                    indexed_branch->value())) {
                candidates.emplace_back(Candidate{
                    .inst = indexed_branch,
                    .is_constant = true,
                    .constant_selector = *selector});
            } else if (auto *target = degenerate_indexed_branch_target(
                           indexed_branch)) {
                candidates.emplace_back(Candidate{
                    .inst = indexed_branch,
                    .is_constant = false,
                    .degenerate_target = target});
            }
        }
    }
    auto any = false;
    for (auto &candidate : candidates) {
        auto *indexed_branch = candidate.inst;
        auto *block = indexed_branch->parent_block();
        BasicBlock *taken = nullptr;
        luisa::unordered_set<BasicBlock *> dropped;
        dropped.emplace(indexed_branch->default_block());
        if (candidate.is_constant) {
            taken = indexed_branch->default_block();
            for (auto i = 0u; i < indexed_branch->case_count(); i++) {
                auto *target = indexed_branch->case_block(i);
                dropped.emplace(target);
                if (indexed_branch->case_value(i) == candidate.constant_selector) {
                    taken = target;
                }
            }
        } else {
            taken = candidate.degenerate_target;
            for (auto i = 0u; i < indexed_branch->case_count(); i++) {
                dropped.emplace(indexed_branch->case_block(i));
            }
        }
        // A malformed raw branch may have no default or a null selected case.
        // Do not replace it with Branch(nullptr), and do not claim progress:
        // the caller's fixed-point loop must still terminate on rejected IR.
        if (taken == nullptr) { continue; }
        dropped.erase(taken);
        for (auto *target : dropped) {
            if (target == nullptr) { continue; }
            for (auto *inst : target->instructions()) {
                if (!inst->isa<PhiInst>()) { continue; }
                auto *phi = static_cast<PhiInst *>(inst);
                for (auto i = phi->incoming_count(); i-- > 0u;) {
                    if (phi->incoming(i).block == block) {
                        phi->remove_incoming(i);
                    }
                }
            }
        }
        auto removed = indexed_branch->remove_self();
        XIRBuilder b;
        b.set_insertion_point(block);
        auto *branch = b.br(taken);
        for (auto *metadata : removed->metadata_list()) {
            branch->metadata_list().push_front(metadata->clone());
        }
        ++info.folded_switch_count;
        any = true;
    }
    return any;
}

template<typename Visit>
static void traverse_structural_successors(BasicBlock *block, Visit &&visit) noexcept {
    if (block == nullptr || !block->is_terminated()) { return; }
    auto *term = block->terminator();
    for (auto use : term->operand_uses()) {
        if (auto *value = use->value(); value != nullptr && value->isa<BasicBlock>()) {
            visit(static_cast<BasicBlock *>(value));
        }
    }
    if (auto *merge = term->control_flow_merge(); merge != nullptr) {
        if (auto *merge_block = merge->merge_block(); merge_block != nullptr) { visit(merge_block); }
    }
    if (term->isa<LoopInst>()) {
        auto *loop = static_cast<LoopInst *>(term);
        if (auto *body = loop->body_block(); body != nullptr) { visit(body); }
        if (auto *update = loop->update_block(); update != nullptr) { visit(update); }
    }
}

static luisa::unordered_set<BasicBlock *> collect_structurally_reachable_blocks(FunctionDefinition *def) noexcept {
    CoroTransferGraph coro_transfers{def};
    luisa::unordered_set<BasicBlock *> reachable;
    luisa::vector<BasicBlock *> work;
    auto add = [&](BasicBlock *block) noexcept {
        if (block != nullptr && reachable.emplace(block).second) { work.emplace_back(block); }
    };
    add(def->body_block());
    while (!work.empty()) {
        auto *block = work.back();
        work.pop_back();
        traverse_structural_successors(block, add);
        coro_transfers.traverse_successors(block, add);
    }
    return reachable;
}

static luisa::vector<BasicBlock *> collect_structurally_reachable_order(
    FunctionDefinition *def) noexcept {
    auto reachable = collect_structurally_reachable_blocks(def);
    luisa::vector<BasicBlock *> order;
    order.reserve(reachable.size());
    for (auto *bb : def->basic_blocks()) {
        if (reachable.contains(bb)) {
            order.emplace_back(bb);
        }
    }
    return order;
}

static luisa::unordered_set<BasicBlock *> collect_loop_headers(FunctionDefinition *def) noexcept {
    luisa::unordered_set<BasicBlock *> headers;
    if (def == nullptr || def->body_block() == nullptr) { return headers; }
    CoroTransferGraph coro_transfers{def};
    luisa::unordered_set<BasicBlock *> visiting;
    luisa::unordered_set<BasicBlock *> visited;
    luisa::vector<BasicBlock *> all_succs;
    struct DfsFrame {
        BasicBlock *block{nullptr};
        size_t succ_begin{0u};
        size_t succ_end{0u};
        size_t next_idx{0u};
    };
    luisa::vector<DfsFrame> stack;
    auto push = [&](BasicBlock *block) noexcept {
        if (block == nullptr || visited.contains(block) || !visiting.emplace(block).second) {
            return;
        }
        auto begin = all_succs.size();
        auto append = [&](BasicBlock *succ) noexcept {
            if (succ != nullptr) { all_succs.emplace_back(succ); }
        };
        traverse_structural_successors(block, append);
        coro_transfers.traverse_successors(block, append);
        auto end = all_succs.size();
        stack.emplace_back(DfsFrame{block, begin, end, begin});
    };
    push(def->body_block());
    while (!stack.empty()) {
        auto &frame = stack.back();
        if (frame.next_idx < frame.succ_end) {
            auto *succ = all_succs[frame.next_idx++];
            if (visiting.contains(succ)) {
                headers.emplace(succ);
            } else if (!visited.contains(succ)) {
                push(succ);
            }
        } else {
            visiting.erase(frame.block);
            visited.emplace(frame.block);
            stack.pop_back();
        }
    }
    return headers;
}

static luisa::unordered_set<BasicBlock *> collect_structural_targets(
    FunctionDefinition *def,
    luisa::span<BasicBlock *const> blocks) noexcept {
    luisa::unordered_set<BasicBlock *> targets;
    CoroTransferGraph coro_transfers{def};
    for (auto *bb : blocks) {
        coro_transfers.traverse_successors(bb, [&](BasicBlock *target) noexcept {
            if (target != nullptr) { targets.emplace(target); }
        });
        for (auto *inst : bb->instructions()) {
            if (inst->isa<CoroResumeInst>()) {
                targets.emplace(bb);
                break;
            }
        }
        auto term = bb->terminator();
        if (term == nullptr) continue;
        if (auto merge = term->control_flow_merge()) {
            if (auto merge_block = merge->merge_block()) targets.emplace(merge_block);
        }
        if (term->isa<LoopInst>()) {
            auto loop = static_cast<LoopInst *>(term);
            if (auto prepare = loop->prepare_block()) { targets.emplace(prepare); }
            if (auto body = loop->body_block()) { targets.emplace(body); }
            if (auto update = loop->update_block()) { targets.emplace(update); }
        } else if (term->isa<SimpleLoopInst>()) {
            auto loop = static_cast<SimpleLoopInst *>(term);
            if (auto body = loop->body_block()) { targets.emplace(body); }
        }
    }
    return targets;
}

// Per-iteration snapshot of structural block reachability and loop/CFG
// metadata shared by simplify_cfg sub-passes until one mutates the CFG.
struct SimplifyCFGSnapshot {
    FunctionDefinition *def{nullptr};
    luisa::vector<BasicBlock *> blocks;
    luisa::unordered_set<BasicBlock *> reachable_set;
    luisa::unordered_set<BasicBlock *> structural_targets;
    luisa::unordered_set<BasicBlock *> loop_headers;
    bool has_structural_targets{false};
    bool has_loop_headers{false};

    explicit SimplifyCFGSnapshot(FunctionDefinition *definition) noexcept
        : def{definition} {
        blocks = collect_structurally_reachable_order(definition);
        reachable_set.reserve(blocks.size());
        for (auto *block : blocks) { reachable_set.emplace(block); }
    }

    [[nodiscard]] const luisa::unordered_set<BasicBlock *> &
    get_structural_targets() noexcept {
        if (!has_structural_targets) {
            structural_targets = collect_structural_targets(def, blocks);
            has_structural_targets = true;
        }
        return structural_targets;
    }

    [[nodiscard]] const luisa::unordered_set<BasicBlock *> &
    get_loop_headers() noexcept {
        if (!has_loop_headers) {
            loop_headers = collect_loop_headers(def);
            has_loop_headers = true;
        }
        return loop_headers;
    }
};

static bool thread_empty_blocks(
    FunctionDefinition *def, SimplifyCFGSnapshot &snapshot,
    SimplifyCFGInfo &info) noexcept {
    auto entry = def->body_block();
    auto &blocks = snapshot.blocks;
    auto &loop_headers = snapshot.get_loop_headers();
    auto &structural_targets = snapshot.get_structural_targets();
    luisa::vector<BasicBlock *> candidates;
    for (auto *bb : blocks) {
        if (bb == entry) continue;
        auto &insts = bb->instructions();
        if (insts.empty()) continue;
        if (insts.front() != bb->terminator()) continue;
        auto t = bb->terminator();
        if (t == nullptr || !t->isa<BranchInst>()) continue;
        auto br = static_cast<BranchInst *>(t);
        if (br->target_block() == bb) continue;
        if (br->target_block() != nullptr && loop_headers.contains(br->target_block())) continue;
        if (structural_targets.contains(bb)) continue;
        candidates.push_back(bb);
    }
    if (candidates.empty()) return false;
    bool any = false;
    for (auto bb : candidates) {
        if (bb->terminator() == nullptr) continue;
        auto br = static_cast<BranchInst *>(bb->terminator());
        auto target = br->target_block();
        if (target == nullptr) { continue; }
        bool target_has_phi = false;
        for (auto inst : target->instructions()) {
            if (inst->isa<PhiInst>()) {
                target_has_phi = true;
                break;
            }
        }
        if (target_has_phi) continue;
        luisa::vector<BasicBlock *> preds;
        bb->traverse_predecessors(true, [&](BasicBlock *p) noexcept {
            preds.push_back(p);
        });
        bool redirected = false;
        for (auto p : preds) {
            if (p == bb) continue;
            redirected |= retarget_terminator(p->terminator(), bb, target);
        }
        if (redirected) {
            ++info.threaded_empty_block_count;
            any = true;
        }
    }
    return any;
}

static bool remove_unreachable_blocks(
    FunctionDefinition *def, SimplifyCFGSnapshot &snapshot,
    SimplifyCFGInfo &info) noexcept {
    auto entry = def->body_block();
    if (entry == nullptr) return false;
    auto &reachable = snapshot.reachable_set;
    luisa::vector<BasicBlock *> dead;
    for (auto bb : def->basic_blocks()) {
        if (bb == entry) continue;
        if (!reachable.contains(bb)) {
            dead.push_back(bb);
        }
    }
    if (dead.empty()) return false;
    luisa::unordered_set<BasicBlock *> dead_set{dead.begin(), dead.end()};
    for (auto bb : def->basic_blocks()) {
        if (dead_set.contains(bb)) continue;
        for (auto inst : bb->instructions()) {
            if (!inst->isa<PhiInst>()) continue;
            auto phi = static_cast<PhiInst *>(inst);
            for (size_t i = phi->incoming_count(); i-- > 0;) {
                if (dead_set.contains(phi->incoming(i).block)) {
                    phi->remove_incoming(i);
                }
            }
        }
    }
    luisa::vector<ManagedPtr<Instruction>> removed_instructions;
    for (auto *bb : dead) {
        while (!bb->instructions().empty()) {
            removed_instructions.emplace_back(
                bb->instructions().front()->remove_self());
        }
    }
    // Terminator operands are now detached, so dead blocks no longer keep
    // one another alive through CFG Use nodes. Retain the blocks until all
    // of them have been unlinked for deterministic lifetime safety.
    luisa::vector<ManagedPtr<BasicBlock>> removed_blocks;
    removed_blocks.reserve(dead.size());
    for (auto *bb : dead) {
        removed_blocks.emplace_back(bb->remove_self());
        ++info.removed_unreachable_block_count;
    }
    return true;
}

[[nodiscard]] static bool block_has_phi(BasicBlock *bb) noexcept {
    auto has_phi = false;
    bb->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst->isa<PhiInst>()) has_phi = true;
    });
    return has_phi;
}

[[nodiscard]] static bool has_phi_sensitive_successor(BasicBlock *bb, BasicBlock *succ) noexcept {
    auto sensitive = false;
    succ->traverse_successors(false, [&](BasicBlock *target) noexcept {
        if (target == bb || target == succ || block_has_phi(target)) sensitive = true;
    });
    return sensitive;
}

static bool merge_straight_line_blocks(
    FunctionDefinition *def, SimplifyCFGSnapshot &snapshot,
    SimplifyCFGInfo &info) noexcept {
    auto entry = def->body_block();
    auto &blocks = snapshot.blocks;
    auto &structural_targets = snapshot.get_structural_targets();
    ++info.straight_line_scan_count;
    auto changed = false;
    luisa::unordered_set<BasicBlock *> removed;
    // Snapshot entries are raw pointers. Retain detached blocks until every
    // entry has been skipped or visited, so no worklist pointer can dangle.
    luisa::vector<ManagedPtr<BasicBlock>> removed_blocks;
    for (auto *block : blocks) {
        if (removed.contains(block)) { continue; }
        // Contract the maximal chain rooted at this physical-order block.
        // A contraction changes no predecessor relation except replacing
        // (block -> successor -> target) with (block -> target), so only the
        // same source can become newly eligible. All other live sources were
        // already present in `blocks` and are revalidated when visited.
        for (;;) {
            ++info.straight_line_block_visit_count;
            auto *terminator = block->terminator();
            if (terminator == nullptr ||
                !terminator->isa<BranchInst>()) {
                break;
            }
            auto *branch = static_cast<BranchInst *>(terminator);
            auto *successor = branch->target_block();
            if (successor == nullptr || successor == block ||
                successor == entry || removed.contains(successor) ||
                structural_targets.contains(block) ||
                structural_targets.contains(successor) ||
                block_has_phi(successor) ||
                has_phi_sensitive_successor(block, successor)) {
                break;
            }
            auto predecessor_count = size_t{0u};
            BasicBlock *predecessor = nullptr;
            successor->traverse_predecessors(
                false, [&](BasicBlock *candidate) noexcept {
                    ++predecessor_count;
                    predecessor = candidate;
                });
            if (predecessor_count != 1u || predecessor != block) {
                break;
            }

            branch->remove_self();
            XIRBuilder builder;
            builder.set_insertion_point(block);
            while (!successor->instructions().empty()) {
                auto instruction =
                    successor->instructions().front()->remove_self();
                builder.append(std::move(instruction));
            }
            removed.emplace(successor);
            removed_blocks.emplace_back(successor->remove_self());
            ++info.merged_straight_line_count;
            changed = true;
        }
    }
    return changed;
}

}// namespace detail

namespace simplify_cfg_detail {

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

void clone_metadata_to(const Instruction *source,
                       Instruction *replacement) noexcept {
    if (source == nullptr || replacement == nullptr) { return; }
    for (auto *metadata : source->metadata_list()) {
        replacement->metadata_list().push_front(metadata->clone());
    }
}

[[nodiscard]] bool single_predecessor_is(
    BasicBlock *block, BasicBlock *expected) noexcept {
    if (block == nullptr) { return false; }
    auto count = size_t{0u};
    BasicBlock *only = nullptr;
    block->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
        ++count;
        only = pred;
    });
    return count == 1u && only == expected;
}

[[nodiscard]] BasicBlock *unique_predecessor(BasicBlock *block) noexcept {
    if (block == nullptr) { return nullptr; }
    auto count = size_t{0u};
    BasicBlock *only = nullptr;
    block->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
        ++count;
        only = pred;
    });
    return count == 1u ? only : nullptr;
}

[[nodiscard]] bool block_is_empty_branch_to(
    BasicBlock *block, BasicBlock *&target) noexcept {
    target = nullptr;
    if (block == nullptr || !block->is_terminated()) { return false; }
    auto *term = block->terminator();
    if (!term->isa<BranchInst>()) { return false; }
    // The block must contain only its unconditional branch terminator.
    if (block->instructions().front() != term) { return false; }
    target = static_cast<BranchInst *>(term)->target_block();
    return target != nullptr;
}

[[nodiscard]] bool block_is_predecessor_of(
    BasicBlock *block, BasicBlock *predecessor) noexcept {
    if (block == nullptr || predecessor == nullptr) { return false; }
    auto found = false;
    block->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
        if (pred == predecessor) { found = true; }
    });
    return found;
}

[[nodiscard]] bool is_scalar_numeric_or_bool(const Type *type) noexcept {
    if (type == nullptr) { return false; }
    if (type->is_vector()) { type = type->element(); }
    if (type == nullptr) { return false; }
    return type->is_bool() || type->is_float() ||
           type->is_int() || type->is_uint();
}

// ArithmeticOp::SELECT accepts any non-resource/non-custom data result with
// matching operands and a scalar-bool or matching bool-vector condition. The
// pass restricts the transform to scalar/vector numeric and bool results.
[[nodiscard]] bool is_select_legal_type(const Type *type) noexcept {
    return type != nullptr && !type->is_resource() &&
           !type->is_custom() && type->is_scalar_or_vector() &&
           is_scalar_numeric_or_bool(type);
}

[[nodiscard]] bool is_switch_selector_supported(const Type *type) noexcept {
    if (type == nullptr || !type->is_scalar()) { return false; }
    switch (type->tag()) {
        case Type::Tag::BOOL:
        case Type::Tag::INT8:
        case Type::Tag::UINT8:
        case Type::Tag::INT16:
        case Type::Tag::UINT16:
        case Type::Tag::INT32:
        case Type::Tag::UINT32:
        case Type::Tag::INT64:
        case Type::Tag::UINT64: return true;
        default: return false;
    }
}

[[nodiscard]] Constant *make_selector_constant(
    Module *module, const Type *type, uint64_t bits) noexcept {
    if (module == nullptr || type == nullptr) { return nullptr; }
    switch (type->tag()) {
        case Type::Tag::BOOL: {
            auto value = (bits & 1u) != 0u;
            return module->create_constant(type, &value);
        }
        case Type::Tag::INT8: {
            auto value = luisa::bit_cast<int8_t>(static_cast<uint8_t>(bits));
            return module->create_constant(type, &value);
        }
        case Type::Tag::UINT8: {
            auto value = static_cast<uint8_t>(bits);
            return module->create_constant(type, &value);
        }
        case Type::Tag::INT16: {
            auto value = luisa::bit_cast<int16_t>(static_cast<uint16_t>(bits));
            return module->create_constant(type, &value);
        }
        case Type::Tag::UINT16: {
            auto value = static_cast<uint16_t>(bits);
            return module->create_constant(type, &value);
        }
        case Type::Tag::INT32: {
            auto value = luisa::bit_cast<int32_t>(static_cast<uint32_t>(bits));
            return module->create_constant(type, &value);
        }
        case Type::Tag::UINT32: {
            auto value = static_cast<uint32_t>(bits);
            return module->create_constant(type, &value);
        }
        case Type::Tag::INT64: {
            auto value = luisa::bit_cast<int64_t>(bits);
            return module->create_constant(type, &value);
        }
        case Type::Tag::UINT64: {
            return module->create_constant(type, &bits);
        }
        default: return nullptr;
    }
}

[[nodiscard]] bool is_value_valid_for_phi(Value *value) noexcept {
    return value != nullptr && value->type() != nullptr &&
           !value->isa<BasicBlock>() && !value->isa<Function>() &&
           !value->is_lvalue() &&
           !value->type()->is_resource() &&
           !value->type()->is_custom();
}

[[nodiscard]] bool value_available_at_block_exit(
    Value *value, BasicBlock *block, const DomTree &dom) noexcept {
    if (value == nullptr || block == nullptr) { return false; }
    if (!value->isa<Instruction>()) { return true; }
    auto *inst = static_cast<Instruction *>(value);
    if (inst->is_terminator()) { return false; }
    auto *def_block = inst->parent_block();
    if (def_block == nullptr) { return false; }
    if (def_block == block) { return true; }
    return dom.contains(def_block) && dom.contains(block) &&
           dom.dominates(def_block, block);
}

// Explicit fail-closed blocklist for every convergent, side-effecting, or
// otherwise motion-sensitive instruction. Hoisting and sinking additionally
// whitelist their exact tags below, so future instruction kinds stay put.
[[nodiscard]] bool is_convergent_or_effectful_tag(
    DerivedInstructionTag tag) noexcept {
    switch (tag) {
        case DerivedInstructionTag::THREAD_GROUP:
        case DerivedInstructionTag::RESOURCE_QUERY:
        case DerivedInstructionTag::RESOURCE_READ:
        case DerivedInstructionTag::RESOURCE_WRITE:
        case DerivedInstructionTag::LOAD:
        case DerivedInstructionTag::STORE:
        case DerivedInstructionTag::ATOMIC:
        case DerivedInstructionTag::CALL:
        case DerivedInstructionTag::CLOCK:
        case DerivedInstructionTag::PRINT:
        case DerivedInstructionTag::ASSERT:
        case DerivedInstructionTag::ASSUME:
        case DerivedInstructionTag::DEBUG_BREAK:
        case DerivedInstructionTag::ALLOCA:
        case DerivedInstructionTag::PHI:
        case DerivedInstructionTag::RAY_QUERY_LOOP:
        case DerivedInstructionTag::RAY_QUERY_DISPATCH:
        case DerivedInstructionTag::RAY_QUERY_OBJECT_READ:
        case DerivedInstructionTag::RAY_QUERY_OBJECT_WRITE:
        case DerivedInstructionTag::RAY_QUERY_PIPELINE:
        case DerivedInstructionTag::AUTODIFF_SCOPE:
        case DerivedInstructionTag::AUTODIFF_INTRINSIC:
        case DerivedInstructionTag::OUTLINE:
        case DerivedInstructionTag::CORO_SUSPEND:
        case DerivedInstructionTag::CORO_RESUME:
        case DerivedInstructionTag::CORO_TERMINATE:
        case DerivedInstructionTag::IF:
        case DerivedInstructionTag::SWITCH:
        case DerivedInstructionTag::LOOP:
        case DerivedInstructionTag::SIMPLE_LOOP:
        case DerivedInstructionTag::BRANCH:
        case DerivedInstructionTag::CONDITIONAL_BRANCH:
        case DerivedInstructionTag::INDEXED_BRANCH:
        case DerivedInstructionTag::UNREACHABLE:
        case DerivedInstructionTag::BREAK:
        case DerivedInstructionTag::CONTINUE:
        case DerivedInstructionTag::RETURN:
        case DerivedInstructionTag::RASTER_DISCARD: return true;
        case DerivedInstructionTag::ARITHMETIC:
        case DerivedInstructionTag::CAST:
        case DerivedInstructionTag::GEP: return false;
    }
    return true;
}

[[nodiscard]] bool is_hoist_safe_instruction(Instruction *inst) noexcept {
    if (inst == nullptr || inst->is_terminator()) { return false; }
    auto tag = inst->derived_instruction_tag();
    if (is_convergent_or_effectful_tag(tag)) { return false; }
    auto mem = get_memory_info(inst);
    if (!mem.is_pure()) { return false; }
    switch (tag) {
        case DerivedInstructionTag::ARITHMETIC: {
            auto *arithmetic = static_cast<ArithmeticInst *>(inst);
            return is_arithmetic_op_safe_to_speculate(arithmetic->op());
        }
        case DerivedInstructionTag::CAST: {
            auto *cast = static_cast<CastInst *>(inst);
            if (cast->op() == CastOp::BITWISE_CAST) { return true; }
            if (cast->op() != CastOp::STATIC_CAST) { return false; }
            auto *source = cast->value() == nullptr ?
                               nullptr :
                               cast->value()->type();
            auto *target = cast->type();
            if (source == nullptr || target == nullptr) { return false; }
            auto source_is_float = source->is_float_or_float_vector();
            auto target_is_integer =
                target->is_int_or_int_vector() ||
                target->is_uint_or_uint_vector();
            return !(source_is_float && target_is_integer);
        }
        case DerivedInstructionTag::GEP: return true;
        default: return false;
    }
}

[[nodiscard]] bool is_sinkable_common_instruction(Instruction *inst) noexcept {
    if (inst == nullptr || inst->is_terminator()) { return false; }
    auto tag = inst->derived_instruction_tag();
    auto mem = get_memory_info(inst);
    switch (tag) {
        case DerivedInstructionTag::ARITHMETIC:
        case DerivedInstructionTag::CAST:
        case DerivedInstructionTag::GEP:
            return !is_convergent_or_effectful_tag(tag) && mem.is_pure();
        case DerivedInstructionTag::STORE:
            return !mem.is_volatile && mem.writes_memory();
        case DerivedInstructionTag::RESOURCE_WRITE: {
            if (mem.is_volatile || !mem.writes_memory()) { return false; }
            auto *write = static_cast<ResourceWriteInst *>(inst);
            return write->op() != ResourceWriteOp::BUFFER_VOLATILE_WRITE &&
                   write->op() != ResourceWriteOp::BYTE_BUFFER_VOLATILE_WRITE;
        }
        default: return false;
    }
}

[[nodiscard]] bool pair_metadata_compatible(
    Instruction *a, Instruction *b) noexcept {
    return a->metadata_list().empty() || b->metadata_list().empty();
}

[[nodiscard]] bool hoist_pair_matches(
    Instruction *iT, Instruction *iF) noexcept {
    if (iT == nullptr || iF == nullptr || iT == iF) { return false; }
    if (iT->is_terminator() || iF->is_terminator()) { return false; }
    auto tag = iT->derived_instruction_tag();
    if (tag != iF->derived_instruction_tag()) { return false; }
    if (!is_hoist_safe_instruction(iT) ||
        !is_hoist_safe_instruction(iF)) {
        return false;
    }
    if (iT->type() != iF->type()) { return false; }
    switch (tag) {
        case DerivedInstructionTag::ARITHMETIC:
            if (static_cast<ArithmeticInst *>(iT)->op() !=
                static_cast<ArithmeticInst *>(iF)->op()) {
                return false;
            }
            break;
        case DerivedInstructionTag::CAST:
            if (static_cast<CastInst *>(iT)->op() !=
                static_cast<CastInst *>(iF)->op()) {
                return false;
            }
            break;
        default: break;
    }
    if (iT->operand_count() != iF->operand_count()) { return false; }
    for (auto i = size_t{0u}; i < iT->operand_count(); ++i) {
        if (iT->operand(i) != iF->operand(i)) { return false; }
    }
    return pair_metadata_compatible(iT, iF);
}

struct SinkPairInfo {
    Instruction *iT{nullptr};
    Instruction *iF{nullptr};
    size_t differing_operand{0u};
    bool has_differing_operand{false};
    Value *valueT{nullptr};
    Value *valueF{nullptr};
};

[[nodiscard]] bool analyze_sink_pair(
    Instruction *iT, Instruction *iF, SinkPairInfo &out) noexcept {
    out = SinkPairInfo{.iT = iT, .iF = iF};
    if (iT == nullptr || iF == nullptr || iT == iF) { return false; }
    if (iT->is_terminator() || iF->is_terminator()) { return false; }
    auto tag = iT->derived_instruction_tag();
    if (tag != iF->derived_instruction_tag()) { return false; }
    if (!is_sinkable_common_instruction(iT) ||
        !is_sinkable_common_instruction(iF)) {
        return false;
    }
    if (iT->type() != iF->type()) { return false; }
    if (iT->operand_count() != iF->operand_count()) { return false; }
    switch (tag) {
        case DerivedInstructionTag::ARITHMETIC:
            if (static_cast<ArithmeticInst *>(iT)->op() !=
                static_cast<ArithmeticInst *>(iF)->op()) {
                return false;
            }
            break;
        case DerivedInstructionTag::CAST:
            if (static_cast<CastInst *>(iT)->op() !=
                static_cast<CastInst *>(iF)->op()) {
                return false;
            }
            break;
        case DerivedInstructionTag::RESOURCE_WRITE: {
            auto *wT = static_cast<ResourceWriteInst *>(iT);
            auto *wF = static_cast<ResourceWriteInst *>(iF);
            if (wT->op() != wF->op() ||
                !(wT->bindless_access() == wF->bindless_access())) {
                return false;
            }
            break;
        }
        default: break;
    }
    if (!pair_metadata_compatible(iT, iF)) { return false; }
    for (auto i = size_t{0u}; i < iT->operand_count(); ++i) {
        auto *vT = iT->operand(i);
        auto *vF = iF->operand(i);
        if (vT == nullptr || vF == nullptr) { return false; }
        if (vT->type() != vF->type()) { return false; }
        if (vT != vF) {
            if (out.has_differing_operand) {
                // Cap at one differing operand so sinking cannot grow live
                // ranges or introduce a PHI chain.
                return false;
            }
            out.has_differing_operand = true;
            out.differing_operand = i;
            out.valueT = vT;
            out.valueF = vF;
        }
    }
    if (out.has_differing_operand) {
        // Resource writes and GEPs are kept conservative: resource writes avoid
        // fresh merge PHIs, and GEPs may require constant struct field indices.
        if (tag == DerivedInstructionTag::RESOURCE_WRITE ||
            tag == DerivedInstructionTag::GEP) {
            return false;
        }
        if (tag == DerivedInstructionTag::ARITHMETIC) {
            auto op = static_cast<ArithmeticInst *>(iT)->op();
            if (op == ArithmeticOp::SHUFFLE ||
                (op == ArithmeticOp::EXTRACT &&
                 out.differing_operand >= 1u) ||
                (op == ArithmeticOp::INSERT &&
                 out.differing_operand >= 2u)) {
                return false;
            }
        }
        if (!is_value_valid_for_phi(out.valueT) ||
            !is_value_valid_for_phi(out.valueF)) {
            return false;
        }
        if (out.valueT->type() != out.valueF->type()) { return false; }
        if (out.valueT == iT || out.valueT == iF ||
            out.valueF == iT || out.valueF == iF) {
            return false;
        }
    }
    return true;
}

static bool fold_branch_to_common_successor(
    FunctionDefinition *def, detail::SimplifyCFGSnapshot &snapshot,
    SimplifyCFGInfo &info) noexcept {
    auto &blocks = snapshot.blocks;
    auto any = false;
    for (auto *block : blocks) {
        if (block == nullptr || !block->is_terminated()) { continue; }
        auto *term = block->terminator();
        if (term->isa<ConditionalBranchInst>()) {
            auto *branch = static_cast<ConditionalBranchInst *>(term);
            auto *true_block = branch->true_block();
            auto *false_block = branch->false_block();
            if (true_block == nullptr || false_block == nullptr ||
                true_block != false_block) {
                continue;
            }
            // Keep PHI invariants exact if malformed duplicate entries exist.
            for (auto *inst : true_block->instructions()) {
                if (!inst->isa<PhiInst>()) { continue; }
                auto *phi = static_cast<PhiInst *>(inst);
                auto saw_block = false;
                for (auto i = size_t{0u}; i < phi->incoming_count();) {
                    auto incoming = phi->incoming(i);
                    if (incoming.block != block) {
                        ++i;
                        continue;
                    }
                    if (saw_block) {
                        phi->remove_incoming(i);
                    } else {
                        saw_block = true;
                        ++i;
                    }
                }
            }
            auto removed = branch->remove_self();
            XIRBuilder builder;
            builder.set_insertion_point(block);
            auto *replacement = builder.br(true_block);
            clone_metadata_to(removed.get(), replacement);
            ++info.folded_common_successor_count;
            any = true;
        } else if (term->isa<IndexedBranchInst>()) {
            auto *branch = static_cast<IndexedBranchInst *>(term);
            auto *default_block = branch->default_block();
            if (default_block == nullptr || branch->value() == nullptr) {
                continue;
            }
            auto well_formed = true;
            for (auto i = size_t{0u}; i < branch->case_count(); ++i) {
                if (branch->case_block(i) == nullptr) {
                    well_formed = false;
                    break;
                }
            }
            if (!well_formed) { continue; }
            if (branch->case_count() != 0u) {
                auto all_default = true;
                for (auto i = size_t{0u}; i < branch->case_count(); ++i) {
                    if (branch->case_block(i) != default_block) {
                        all_default = false;
                        break;
                    }
                }
                if (all_default) {
                    auto removed = branch->remove_self();
                    XIRBuilder builder;
                    builder.set_insertion_point(block);
                    auto *replacement = builder.br(default_block);
                    clone_metadata_to(removed.get(), replacement);
                    ++info.folded_common_successor_count;
                    any = true;
                    continue;
                }
            }
            auto pruned = false;
            for (auto i = branch->case_count(); i-- > 0u;) {
                if (branch->case_block(i) == default_block) {
                    branch->remove_case(i);
                    pruned = true;
                }
            }
            if (pruned) {
                ++info.folded_common_successor_count;
                any = true;
            }
        }
    }
    return any;
}

static bool simplify_trivial_switch(
    FunctionDefinition *def, detail::SimplifyCFGSnapshot &snapshot,
    SimplifyCFGInfo &info) noexcept {
    auto &blocks = snapshot.blocks;
    auto &structural_targets = snapshot.get_structural_targets();
    auto &loop_headers = snapshot.get_loop_headers();
    auto *entry = def->body_block();
    auto any = false;
    auto applied_two_case = false;
    for (auto *block : blocks) {
        if (block == nullptr || !block->is_terminated()) { continue; }
        auto *term = block->terminator();
        if (!term->isa<IndexedBranchInst>()) { continue; }
        auto *branch = static_cast<IndexedBranchInst *>(term);
        auto *selector = branch->value();
        auto *selector_type = selector == nullptr ? nullptr : selector->type();
        if (!is_switch_selector_supported(selector_type)) { continue; }
        auto *default_block = branch->default_block();
        if (default_block == nullptr) { continue; }
        auto case_count = branch->case_count();
        if (case_count == 1u) {
            auto *case_block = branch->case_block(0u);
            if (case_block == nullptr) { continue; }
            auto *module = block->parent_module();
            auto *constant = make_selector_constant(
                module, selector_type, branch->case_value(0u));
            if (constant == nullptr) { continue; }
            auto removed = branch->remove_self();
            XIRBuilder builder;
            builder.set_insertion_point(block);
            auto *equal = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
                {selector, constant});
            auto *replacement = builder.cond_br(
                equal, case_block, default_block);
            clone_metadata_to(removed.get(), replacement);
            ++info.simplified_switch_to_branch_or_select_count;
            any = true;
            continue;
        }
        if (case_count != 2u || applied_two_case) { continue; }
        auto *b0 = branch->case_block(0u);
        auto *b1 = branch->case_block(1u);
        if (b0 == nullptr || b1 == nullptr) { continue; }
        auto k0 = branch->case_value(0u);
        auto k1 = branch->case_value(1u);
        if (k0 == k1) { continue; }
        if (b0 == b1 || b0 == default_block || b1 == default_block) {
            continue;
        }
        if (b0 == block || b1 == block || default_block == block) {
            continue;
        }
        BasicBlock *m0 = nullptr;
        BasicBlock *m1 = nullptr;
        BasicBlock *md = nullptr;
        if (!block_is_empty_branch_to(b0, m0) ||
            !block_is_empty_branch_to(b1, m1) ||
            !block_is_empty_branch_to(default_block, md)) {
            continue;
        }
        auto *merge = m0;
        if (merge == nullptr || m1 != merge || md != merge) { continue; }
        if (merge == block || merge == b0 || merge == b1 ||
            merge == default_block || merge == entry) {
            continue;
        }
        if (!merge->is_terminated()) { continue; }
        if (!single_predecessor_is(b0, block) ||
            !single_predecessor_is(b1, block) ||
            !single_predecessor_is(default_block, block)) {
            continue;
        }
        if (structural_targets.contains(b0) ||
            structural_targets.contains(b1) ||
            structural_targets.contains(default_block) ||
            structural_targets.contains(merge)) {
            continue;
        }
        if (loop_headers.contains(b0) || loop_headers.contains(b1) ||
            loop_headers.contains(default_block) ||
            loop_headers.contains(merge)) {
            continue;
        }
        if (!b0->terminator()->metadata_list().empty() ||
            !b1->terminator()->metadata_list().empty() ||
            !default_block->terminator()->metadata_list().empty()) {
            continue;
        }
        if (block_is_predecessor_of(merge, block)) { continue; }
        PhiInst *phi = nullptr;
        auto phi_count = size_t{0u};
        for (auto *inst : merge->instructions()) {
            if (inst->isa<PhiInst>()) {
                ++phi_count;
                phi = static_cast<PhiInst *>(inst);
            }
        }
        if (phi_count != 1u || phi == nullptr ||
            !is_select_legal_type(phi->type())) {
            continue;
        }
        Value *value0 = nullptr;
        Value *value1 = nullptr;
        Value *value_default = nullptr;
        auto count0 = size_t{0u};
        auto count1 = size_t{0u};
        auto count_default = size_t{0u};
        for (auto i = size_t{0u}; i < phi->incoming_count(); ++i) {
            auto incoming = phi->incoming(i);
            if (incoming.block == b0) {
                ++count0;
                value0 = incoming.value;
            } else if (incoming.block == b1) {
                ++count1;
                value1 = incoming.value;
            } else if (incoming.block == default_block) {
                ++count_default;
                value_default = incoming.value;
            }
        }
        if (count0 != 1u || count1 != 1u || count_default != 1u ||
            value0 == nullptr || value1 == nullptr ||
            value_default == nullptr) {
            continue;
        }
        auto *module = block->parent_module();
        auto *constant0 = make_selector_constant(module, selector_type, k0);
        auto *constant1 = make_selector_constant(module, selector_type, k1);
        if (constant0 == nullptr || constant1 == nullptr) { continue; }
        auto only_arm_predecessors = true;
        auto predecessor_count = size_t{0u};
        merge->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
            ++predecessor_count;
            if (pred != b0 && pred != b1 && pred != default_block) {
                only_arm_predecessors = false;
            }
        });
        only_arm_predecessors =
            only_arm_predecessors && predecessor_count == 3u;
        auto *phi_type = phi->type();
        auto removed = branch->remove_self();
        XIRBuilder builder;
        builder.set_insertion_point(block);
        auto *equal0 = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
            {selector, constant0});
        auto *equal1 = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
            {selector, constant1});
        // SELECT operand order is (false_val, true_val, condition).
        auto *inner = builder.call(
            phi_type, ArithmeticOp::SELECT,
            {value_default, value1, equal1});
        auto *outer = builder.call(
            phi_type, ArithmeticOp::SELECT,
            {inner, value0, equal0});
        auto *replacement = builder.br(merge);
        clone_metadata_to(removed.get(), replacement);
        if (only_arm_predecessors) {
            clone_metadata_to(phi, outer);
            phi->replace_all_uses_with(outer);
            phi->remove_self();
        } else {
            for (auto i = phi->incoming_count(); i-- > 0u;) {
                auto incoming_block = phi->incoming(i).block;
                if (incoming_block == b0 || incoming_block == b1 ||
                    incoming_block == default_block) {
                    phi->remove_incoming(i);
                }
            }
            phi->add_incoming(outer, block);
        }
        ++info.simplified_switch_to_branch_or_select_count;
        any = true;
        applied_two_case = true;
    }
    return any;
}

[[nodiscard]] bool is_trivial_same_cond_branch_block(
    BasicBlock *block, Value *condition, bool condition_known_true,
    BasicBlock *&known_successor) noexcept {
    known_successor = nullptr;
    if (block == nullptr || condition == nullptr ||
        !block->is_terminated()) {
        return false;
    }
    auto *term = block->terminator();
    if (!term->isa<ConditionalBranchInst>()) { return false; }
    auto *branch = static_cast<ConditionalBranchInst *>(term);
    auto *true_block = branch->true_block();
    auto *false_block = branch->false_block();
    if (true_block == nullptr || false_block == nullptr) { return false; }
    auto *branch_condition = branch->condition();
    if (branch_condition == nullptr || condition->type() == nullptr ||
        !condition->type()->is_bool()) {
        return false;
    }
    auto negated = false;
    auto &instructions = block->instructions();
    if (branch_condition == condition) {
        if (instructions.front() != term) { return false; }
    } else {
        if (instructions.front() == term) { return false; }
        auto *first = instructions.front();
        if (first->isa<PhiInst>() || !first->isa<ArithmeticInst>()) {
            return false;
        }
        auto *not_inst = static_cast<ArithmeticInst *>(first);
        if (not_inst->op() != ArithmeticOp::UNARY_BIT_NOT ||
            not_inst->operand_count() != 1u ||
            not_inst->operand(0u) != condition ||
            not_inst->type() == nullptr ||
            !not_inst->type()->is_bool()) {
            return false;
        }
        if (first->next() != term || branch_condition != not_inst) {
            return false;
        }
        negated = true;
    }
    auto branch_condition_true =
        negated ? !condition_known_true : condition_known_true;
    auto *successor = branch_condition_true ? true_block : false_block;
    if (successor == nullptr || successor == block) { return false; }
    known_successor = successor;
    return true;
}

static bool thread_same_cond_branch(
    FunctionDefinition *def, detail::SimplifyCFGSnapshot &snapshot,
    SimplifyCFGInfo &info) noexcept {
    auto &blocks = snapshot.blocks;
    auto &structural_targets = snapshot.get_structural_targets();
    auto &loop_headers = snapshot.get_loop_headers();
    auto *entry = def->body_block();
    struct Candidate {
        BasicBlock *a{nullptr};
        BasicBlock *b{nullptr};
        bool arm_true{false};
    };
    luisa::vector<Candidate> candidates;
    for (auto *a : blocks) {
        if (a == nullptr || !a->is_terminated()) { continue; }
        // Keep loop headers structurally canonical: threading out of a header
        // can bypass a loop's only entry guard and erase the loop entirely.
        if (loop_headers.contains(a)) { continue; }
        auto *term = a->terminator();
        if (!term->isa<ConditionalBranchInst>()) { continue; }
        auto *branch = static_cast<ConditionalBranchInst *>(term);
        auto *true_block = branch->true_block();
        auto *false_block = branch->false_block();
        if (true_block == nullptr || false_block == nullptr ||
            true_block == false_block) {
            continue;
        }
        auto *condition = branch->condition();
        if (condition == nullptr) { continue; }
        auto consider = [&](BasicBlock *b, bool arm_true) noexcept {
            if (b == nullptr || b == a || b == entry) { return; }
            if (structural_targets.contains(b) ||
                loop_headers.contains(b)) {
                return;
            }
            BasicBlock *known = nullptr;
            if (!is_trivial_same_cond_branch_block(
                    b, condition, arm_true, known)) {
                return;
            }
            if (known == nullptr || known == b) { return; }
            candidates.emplace_back(Candidate{a, b, arm_true});
        };
        consider(true_block, true);
        consider(false_block, false);
    }
    if (candidates.empty()) { return false; }
    auto dom = compute_dom_tree(def);
    if (dom.root() == nullptr) { return false; }
    auto loops = discover_natural_loops(def, dom);
    for (auto &candidate : candidates) {
        auto *a = candidate.a;
        auto *b = candidate.b;
        if (a == nullptr || b == nullptr || !a->is_terminated()) {
            continue;
        }
        auto *term = a->terminator();
        if (!term->isa<ConditionalBranchInst>()) { continue; }
        auto *branch = static_cast<ConditionalBranchInst *>(term);
        auto *current_target = candidate.arm_true ?
                                   branch->true_block() :
                                   branch->false_block();
        if (current_target != b) { continue; }
        auto *condition = branch->condition();
        if (condition == nullptr || condition->type() == nullptr ||
            !condition->type()->is_bool()) {
            continue;
        }
        auto *other_target = candidate.arm_true ?
                                 branch->false_block() :
                                 branch->true_block();
        BasicBlock *known = nullptr;
        if (!is_trivial_same_cond_branch_block(
                b, condition, candidate.arm_true, known)) {
            continue;
        }
        if (known == nullptr || known == b) { continue; }
        // Reducibility guards: never thread through or into a loop header, and
        // never introduce an entry into a loop body from outside that loop.
        if (loop_headers.contains(b) || loop_headers.contains(known)) {
            continue;
        }
        auto loop_safe = true;
        for (auto &loop : loops) {
            if (loop.header == b || loop.header == known) {
                loop_safe = false;
                break;
            }
            if (loop.contains(known) && !loop.contains(a)) {
                loop_safe = false;
                break;
            }
        }
        if (!loop_safe) { continue; }
        struct PhiAddition {
            PhiInst *phi;
            Value *value;
        };
        luisa::vector<PhiAddition> additions;
        auto phi_valid = true;
        auto a_already_predecessor = (other_target == known);
        for (auto *inst : known->instructions()) {
            if (!inst->isa<PhiInst>()) { break; }
            auto *phi = static_cast<PhiInst *>(inst);
            Value *value_from_b = nullptr;
            Value *value_from_a = nullptr;
            auto count_b = size_t{0u};
            auto count_a = size_t{0u};
            for (auto i = size_t{0u}; i < phi->incoming_count(); ++i) {
                auto incoming = phi->incoming(i);
                if (incoming.block == b) {
                    ++count_b;
                    value_from_b = incoming.value;
                } else if (incoming.block == a) {
                    ++count_a;
                    value_from_a = incoming.value;
                }
            }
            if (count_b != 1u || value_from_b == nullptr) {
                phi_valid = false;
                break;
            }
            if (count_a > 1u) {
                phi_valid = false;
                break;
            }
            if (value_from_b->isa<Instruction>() &&
                static_cast<Instruction *>(value_from_b)->parent_block() == b) {
                phi_valid = false;
                break;
            }
            if (!value_available_at_block_exit(value_from_b, a, dom)) {
                phi_valid = false;
                break;
            }
            if (a_already_predecessor) {
                if (count_a != 1u || value_from_a != value_from_b) {
                    phi_valid = false;
                    break;
                }
            } else {
                if (count_a != 0u) {
                    phi_valid = false;
                    break;
                }
                additions.emplace_back(PhiAddition{phi, value_from_b});
            }
        }
        if (!phi_valid) { continue; }
        if (candidate.arm_true) {
            branch->set_true_target(known);
        } else {
            branch->set_false_target(known);
        }
        for (auto &addition : additions) {
            addition.phi->add_incoming(addition.value, a);
        }
        ++info.threaded_same_cond_branch_count;
        return true;
    }
    return false;
}

[[nodiscard]] bool try_fold_empty_diamond(
    BasicBlock *block, FunctionDefinition *def,
    const luisa::unordered_set<BasicBlock *> &structural_targets,
    const luisa::unordered_set<BasicBlock *> &loop_headers,
    SimplifyCFGInfo &info) noexcept {
    if (block == nullptr || !block->is_terminated()) { return false; }
    auto *term = block->terminator();
    if (!term->isa<ConditionalBranchInst>()) { return false; }
    auto *branch = static_cast<ConditionalBranchInst *>(term);
    auto *condition = branch->condition();
    if (condition == nullptr || condition->type() == nullptr ||
        !condition->type()->is_bool()) {
        return false;
    }
    auto *true_target = branch->true_block();
    auto *false_target = branch->false_block();
    if (true_target == nullptr || false_target == nullptr ||
        true_target == false_target || true_target == block ||
        false_target == block) {
        return false;
    }
    auto *entry = def->body_block();
    BasicBlock *true_merge = nullptr;
    BasicBlock *false_merge = nullptr;
    auto true_is_empty = block_is_empty_branch_to(
        true_target, true_merge);
    auto false_is_empty = block_is_empty_branch_to(
        false_target, false_merge);
    BasicBlock *merge = nullptr;
    BasicBlock *true_pred = nullptr;
    BasicBlock *false_pred = nullptr;
    BasicBlock *true_empty = nullptr;
    BasicBlock *false_empty = nullptr;
    auto triangle = false;
    if (true_is_empty && false_is_empty &&
        true_merge == false_merge) {
        merge = true_merge;
        true_pred = true_target;
        false_pred = false_target;
        true_empty = true_target;
        false_empty = false_target;
    } else if (true_is_empty && false_target == true_merge) {
        merge = true_merge;
        true_pred = true_target;
        false_pred = block;
        true_empty = true_target;
        triangle = true;
    } else if (false_is_empty && true_target == false_merge) {
        merge = false_merge;
        true_pred = block;
        false_pred = false_target;
        false_empty = false_target;
        triangle = true;
    } else {
        return false;
    }
    if (merge == nullptr || merge == block || merge == entry ||
        merge == true_empty || merge == false_empty) {
        return false;
    }
    if (!merge->is_terminated()) { return false; }
    if (structural_targets.contains(merge) ||
        loop_headers.contains(merge)) {
        return false;
    }
    if (true_pred == nullptr || false_pred == nullptr ||
        true_pred == false_pred) {
        return false;
    }
    if (true_empty != nullptr) {
        if (true_empty == entry ||
            !single_predecessor_is(true_empty, block) ||
            structural_targets.contains(true_empty) ||
            loop_headers.contains(true_empty) ||
            !true_empty->terminator()->metadata_list().empty()) {
            return false;
        }
    }
    if (false_empty != nullptr) {
        if (false_empty == entry ||
            !single_predecessor_is(false_empty, block) ||
            structural_targets.contains(false_empty) ||
            loop_headers.contains(false_empty) ||
            !false_empty->terminator()->metadata_list().empty()) {
            return false;
        }
    }
    auto block_already_predecessor =
        block_is_predecessor_of(merge, block);
    if (!triangle && block_already_predecessor) { return false; }
    if (triangle && !block_already_predecessor) { return false; }
    struct PhiRewrite {
        PhiInst *phi;
        Value *true_value;
        Value *false_value;
    };
    luisa::vector<PhiRewrite> rewrites;
    auto phi_count = size_t{0u};
    for (auto *inst : merge->instructions()) {
        if (!inst->isa<PhiInst>()) { continue; }
        ++phi_count;
        if (phi_count > 4u) { return false; }
        auto *phi = static_cast<PhiInst *>(inst);
        if (!is_select_legal_type(phi->type())) { return false; }
        Value *true_value = nullptr;
        Value *false_value = nullptr;
        auto count_true = size_t{0u};
        auto count_false = size_t{0u};
        for (auto i = size_t{0u}; i < phi->incoming_count(); ++i) {
            auto incoming = phi->incoming(i);
            if (incoming.block == true_pred) {
                ++count_true;
                true_value = incoming.value;
            } else if (incoming.block == false_pred) {
                ++count_false;
                false_value = incoming.value;
            }
        }
        if (count_true != 1u || count_false != 1u ||
            true_value == nullptr || false_value == nullptr) {
            return false;
        }
        rewrites.emplace_back(PhiRewrite{phi, true_value, false_value});
    }
    auto predecessor_count = size_t{0u};
    merge->traverse_predecessors(false, [&](BasicBlock *) noexcept {
        ++predecessor_count;
    });
    auto only_arm_predecessors = predecessor_count == 2u;
    auto removed = branch->remove_self();
    XIRBuilder builder;
    builder.set_insertion_point(block);
    struct SelectRewrite {
        PhiInst *phi;
        Value *select;
    };
    luisa::vector<SelectRewrite> selects;
    selects.reserve(rewrites.size());
    for (auto &rewrite : rewrites) {
        // SELECT operand order is (false_val, true_val, condition).
        auto *select = builder.call(
            rewrite.phi->type(), ArithmeticOp::SELECT,
            {rewrite.false_value, rewrite.true_value, condition});
        if (only_arm_predecessors) {
            clone_metadata_to(rewrite.phi, select);
        }
        selects.emplace_back(SelectRewrite{rewrite.phi, select});
    }
    auto *replacement = builder.br(merge);
    clone_metadata_to(removed.get(), replacement);
    for (auto &rewrite : selects) {
        if (only_arm_predecessors) {
            rewrite.phi->replace_all_uses_with(rewrite.select);
            rewrite.phi->remove_self();
        } else {
            for (auto i = rewrite.phi->incoming_count(); i-- > 0u;) {
                auto incoming_block = rewrite.phi->incoming(i).block;
                if (incoming_block == true_pred ||
                    incoming_block == false_pred) {
                    rewrite.phi->remove_incoming(i);
                }
            }
            rewrite.phi->add_incoming(rewrite.select, block);
        }
    }
    ++info.folded_empty_diamond_to_select_count;
    return true;
}

static bool fold_empty_diamond_to_select(
    FunctionDefinition *def, detail::SimplifyCFGSnapshot &snapshot,
    SimplifyCFGInfo &info) noexcept {
    auto &blocks = snapshot.blocks;
    auto &structural_targets = snapshot.get_structural_targets();
    auto &loop_headers = snapshot.get_loop_headers();
    for (auto *block : blocks) {
        if (try_fold_empty_diamond(
                block, def, structural_targets, loop_headers, info)) {
            return true;
        }
    }
    return false;
}

static bool hoist_common_head_insts(
    FunctionDefinition *def, detail::SimplifyCFGSnapshot &snapshot,
    SimplifyCFGInfo &info,
    luisa::unordered_map<BasicBlock *, size_t> &hoisted_by_header) noexcept {
    constexpr auto max_hoisted_per_diamond = size_t{8u};
    auto &blocks = snapshot.blocks;
    auto &structural_targets = snapshot.get_structural_targets();
    auto &loop_headers = snapshot.get_loop_headers();
    auto *entry = def->body_block();
    auto any = false;
    for (auto *header : blocks) {
        if (header == nullptr || !header->is_terminated()) { continue; }
        auto *term = header->terminator();
        if (!term->isa<ConditionalBranchInst>()) { continue; }
        auto *branch = static_cast<ConditionalBranchInst *>(term);
        auto *true_block = branch->true_block();
        auto *false_block = branch->false_block();
        if (true_block == nullptr || false_block == nullptr ||
            true_block == false_block || true_block == header ||
            false_block == header) {
            continue;
        }
        if (true_block == entry || false_block == entry) { continue; }
        if (structural_targets.contains(true_block) ||
            structural_targets.contains(false_block) ||
            loop_headers.contains(true_block) ||
            loop_headers.contains(false_block)) {
            continue;
        }
        if (unique_predecessor(true_block) != header ||
            unique_predecessor(false_block) != header) {
            continue;
        }
        if (detail::block_has_phi(true_block) ||
            detail::block_has_phi(false_block)) {
            continue;
        }
        if (!true_block->is_terminated() ||
            !false_block->is_terminated()) {
            continue;
        }
        auto &hoisted_count = hoisted_by_header[header];
        while (hoisted_count < max_hoisted_per_diamond) {
            auto &true_instructions = true_block->instructions();
            auto &false_instructions = false_block->instructions();
            if (true_instructions.empty() || false_instructions.empty()) {
                break;
            }
            if (true_instructions.front() == true_block->terminator() ||
                false_instructions.front() == false_block->terminator()) {
                break;
            }
            auto *iT = true_instructions.front();
            auto *iF = false_instructions.front();
            if (!hoist_pair_matches(iT, iF)) { break; }
            auto *keep = iT;
            auto *drop = iF;
            if (iT->metadata_list().empty() &&
                !iF->metadata_list().empty()) {
                keep = iF;
                drop = iT;
            }
            auto owned = keep->remove_self();
            auto *anchor = header->terminator();
            anchor->insert_before_self(std::move(owned));
            drop->replace_all_uses_with(keep);
            drop->remove_self();
            ++hoisted_count;
            ++info.hoisted_common_inst_count;
            any = true;
        }
    }
    return any;
}

[[nodiscard]] bool try_sink_common_tail(
    BasicBlock *merge, FunctionDefinition *def,
    const luisa::unordered_set<BasicBlock *> &structural_targets,
    const luisa::unordered_set<BasicBlock *> &loop_headers,
    SimplifyCFGInfo &info) noexcept {
    if (merge == nullptr || merge == def->body_block() ||
        !merge->is_terminated()) {
        return false;
    }
    if (structural_targets.contains(merge) ||
        loop_headers.contains(merge)) {
        return false;
    }
    BasicBlock *t_block = nullptr;
    BasicBlock *f_block = nullptr;
    auto predecessor_count = size_t{0u};
    merge->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
        if (predecessor_count == 0u) {
            t_block = pred;
        } else if (predecessor_count == 1u) {
            f_block = pred;
        }
        ++predecessor_count;
    });
    if (predecessor_count != 2u || t_block == nullptr ||
        f_block == nullptr || t_block == f_block ||
        t_block == merge || f_block == merge) {
        return false;
    }
    if (structural_targets.contains(t_block) ||
        structural_targets.contains(f_block) ||
        loop_headers.contains(t_block) ||
        loop_headers.contains(f_block)) {
        return false;
    }
    if (!t_block->is_terminated() || !f_block->is_terminated()) {
        return false;
    }
    auto *t_term = t_block->terminator();
    auto *f_term = f_block->terminator();
    if (!t_term->isa<BranchInst>() || !f_term->isa<BranchInst>()) {
        return false;
    }
    if (static_cast<BranchInst *>(t_term)->target_block() != merge ||
        static_cast<BranchInst *>(f_term)->target_block() != merge) {
        return false;
    }
    auto count_non_terminators = [](BasicBlock *block) noexcept -> size_t {
        auto count = size_t{0u};
        auto *term = block->terminator();
        for (auto *inst : block->instructions()) {
            if (inst == term) { break; }
            ++count;
        }
        return count;
    };
    auto t_count = count_non_terminators(t_block);
    auto f_count = count_non_terminators(f_block);
    auto max_steps = t_count < f_count ? t_count : f_count;
    auto any = false;
    for (auto step = size_t{0u}; step < max_steps; ++step) {
        if (t_block->instructions().front() == t_term ||
            f_block->instructions().front() == f_term) {
            break;
        }
        auto *iT = t_term->prev();
        auto *iF = f_term->prev();
        if (iT == nullptr || iF == nullptr) { break; }
        SinkPairInfo pair;
        if (!analyze_sink_pair(iT, iF, pair)) { break; }
        luisa::vector<PhiInst *> paired_phis;
        auto uses_ok = true;
        for (auto *inst : merge->instructions()) {
            if (!inst->isa<PhiInst>()) { break; }
            auto *phi = static_cast<PhiInst *>(inst);
            Value *value_t = nullptr;
            Value *value_f = nullptr;
            auto count_t = size_t{0u};
            auto count_f = size_t{0u};
            for (auto i = size_t{0u}; i < phi->incoming_count(); ++i) {
                auto incoming = phi->incoming(i);
                if (incoming.block == t_block) {
                    ++count_t;
                    value_t = incoming.value;
                } else if (incoming.block == f_block) {
                    ++count_f;
                    value_f = incoming.value;
                }
            }
            if (phi->incoming_count() != 2u || count_t != 1u ||
                count_f != 1u || value_t == nullptr ||
                value_f == nullptr) {
                uses_ok = false;
                break;
            }
            auto uses_iT = value_t == iT || value_f == iT;
            auto uses_iF = value_t == iF || value_f == iF;
            if (uses_iT || uses_iF) {
                if (!(value_t == iT && value_f == iF)) {
                    uses_ok = false;
                    break;
                }
                if (!phi->metadata_list().empty()) {
                    uses_ok = false;
                    break;
                }
                paired_phis.emplace_back(phi);
            }
        }
        if (!uses_ok) { break; }
        if (!has_exact_use_count(iT, paired_phis.size()) ||
            !has_exact_use_count(iF, paired_phis.size())) {
            break;
        }
        PhiInst *operand_phi = nullptr;
        if (pair.has_differing_operand) {
            if (pair.valueT == iT || pair.valueT == iF ||
                pair.valueF == iT || pair.valueF == iF) {
                break;
            }
            // Reuse an existing merge PHI that already carries exactly this
            // arm pair; otherwise create one for the differing operand.
            for (auto *inst : merge->instructions()) {
                if (!inst->isa<PhiInst>()) { break; }
                auto *candidate = static_cast<PhiInst *>(inst);
                if (candidate->type() != pair.valueT->type() ||
                    candidate->incoming_count() != 2u) {
                    continue;
                }
                Value *candidate_t = nullptr;
                Value *candidate_f = nullptr;
                for (auto i = size_t{0u};
                     i < candidate->incoming_count(); ++i) {
                    auto incoming = candidate->incoming(i);
                    if (incoming.block == t_block) {
                        candidate_t = incoming.value;
                    } else if (incoming.block == f_block) {
                        candidate_f = incoming.value;
                    }
                }
                if (candidate_t == pair.valueT &&
                    candidate_f == pair.valueF) {
                    operand_phi = candidate;
                    break;
                }
            }
            if (operand_phi == nullptr) {
                XIRBuilder builder;
                builder.set_insertion_point(
                    merge->instructions().head_sentinel());
                operand_phi = builder.phi(pair.valueT->type());
                operand_phi->add_incoming(pair.valueT, t_block);
                operand_phi->add_incoming(pair.valueF, f_block);
            }
        }
        auto *keep = iT;
        auto *drop = iF;
        if (iT->metadata_list().empty() &&
            !iF->metadata_list().empty()) {
            keep = iF;
            drop = iT;
        }
        if (operand_phi != nullptr) {
            keep->set_operand(pair.differing_operand, operand_phi);
        }
        auto owned = keep->remove_self();
        Instruction *anchor = nullptr;
        for (auto *inst : merge->instructions()) {
            if (!inst->isa<PhiInst>()) {
                anchor = inst;
                break;
            }
        }
        if (anchor == nullptr) { anchor = merge->terminator(); }
        anchor->insert_before_self(std::move(owned));
        for (auto *phi : paired_phis) {
            phi->replace_all_uses_with(keep);
            phi->remove_self();
        }
        if (drop != keep) {
            drop->replace_all_uses_with(keep);
            drop->remove_self();
        }
        ++info.sunk_common_inst_count;
        any = true;
    }
    return any;
}

static bool sink_common_tail_insts(
    FunctionDefinition *def, detail::SimplifyCFGSnapshot &snapshot,
    SimplifyCFGInfo &info) noexcept {
    auto &blocks = snapshot.blocks;
    auto &structural_targets = snapshot.get_structural_targets();
    auto &loop_headers = snapshot.get_loop_headers();
    auto any = false;
    for (auto *block : blocks) {
        if (try_sink_common_tail(
                block, def, structural_targets, loop_headers, info)) {
            any = true;
        }
    }
    return any;
}

}// namespace simplify_cfg_detail

SimplifyCFGInfo simplify_cfg_pass_run_on_function(Function *function) noexcept {
    SimplifyCFGInfo info;
    if (function == nullptr || !function->is_definition()) return info;
    auto def = static_cast<FunctionDefinition *>(function);
    if (def->body_block() == nullptr) return info;
    auto plain_cfg = !contains_structured_control_flow(def) &&
                     !simplify_cfg_detail::contains_coro_control_flow(def);
    luisa::unordered_map<BasicBlock *, size_t> hoisted_by_header;
    auto max_iterations = size_t{64u} +
                          4u * def->basic_blocks().count_size();
    bool changed = true;
    for (auto iteration = size_t{0u};
         changed && iteration < max_iterations; ++iteration) {
        changed = false;
        // Build reachability once per iteration; sub-passes that run before
        // the first successful mutation reuse this snapshot.
        detail::SimplifyCFGSnapshot snapshot{def};
        if (plain_cfg &&
            simplify_cfg_detail::fold_branch_to_common_successor(
                def, snapshot, info)) {
            changed = true;
            continue;
        }
        if (detail::fold_constant_cond_br(def, snapshot.blocks, info)) {
            changed = true;
            continue;
        }
        if (detail::fold_constant_indexed_branch(
                def, snapshot.blocks, info)) {
            changed = true;
            continue;
        }
        if (detail::thread_empty_blocks(def, snapshot, info)) {
            changed = true;
            continue;
        }
        if (detail::merge_straight_line_blocks(def, snapshot, info)) {
            changed = true;
            continue;
        }
        if (detail::remove_unreachable_blocks(def, snapshot, info)) {
            changed = true;
            continue;
        }
        if (plain_cfg) {
            if (simplify_cfg_detail::simplify_trivial_switch(
                    def, snapshot, info)) {
                changed = true;
                continue;
            }
            if (simplify_cfg_detail::thread_same_cond_branch(
                    def, snapshot, info)) {
                changed = true;
                continue;
            }
            if (simplify_cfg_detail::fold_empty_diamond_to_select(
                    def, snapshot, info)) {
                changed = true;
                continue;
            }
            if (simplify_cfg_detail::hoist_common_head_insts(
                    def, snapshot, info, hoisted_by_header)) {
                changed = true;
                continue;
            }
            if (simplify_cfg_detail::sink_common_tail_insts(
                    def, snapshot, info)) {
                changed = true;
                continue;
            }
        }
    }
    return info;
}

SimplifyCFGInfo simplify_cfg_pass_run_on_module(Module *module, PassReport *report) noexcept {
    SimplifyCFGInfo info;
    if (module != nullptr) {
        for (auto f : module->function_list()) {
            auto sub = simplify_cfg_pass_run_on_function(f);
            info.folded_constant_cond_br_count += sub.folded_constant_cond_br_count;
            info.folded_switch_count += sub.folded_switch_count;
            info.threaded_empty_block_count += sub.threaded_empty_block_count;
            info.merged_straight_line_count += sub.merged_straight_line_count;
            info.removed_unreachable_block_count += sub.removed_unreachable_block_count;
            info.straight_line_scan_count += sub.straight_line_scan_count;
            info.straight_line_block_visit_count +=
                sub.straight_line_block_visit_count;
            info.folded_common_successor_count +=
                sub.folded_common_successor_count;
            info.threaded_same_cond_branch_count +=
                sub.threaded_same_cond_branch_count;
            info.hoisted_common_inst_count += sub.hoisted_common_inst_count;
            info.sunk_common_inst_count += sub.sunk_common_inst_count;
            info.simplified_switch_to_branch_or_select_count +=
                sub.simplified_switch_to_branch_or_select_count;
            info.folded_empty_diamond_to_select_count +=
                sub.folded_empty_diamond_to_select_count;
        }
    }
    if (report != nullptr) {
        report->set("folded_constant_cond_br", info.folded_constant_cond_br_count);
        report->set("folded_switch", info.folded_switch_count);
        report->set("threaded_empty_block", info.threaded_empty_block_count);
        report->set("merged_straight_line", info.merged_straight_line_count);
        report->set("removed_unreachable_block", info.removed_unreachable_block_count);
        report->set("straight_line_scan", info.straight_line_scan_count);
        report->set(
            "straight_line_block_visit",
            info.straight_line_block_visit_count);
        // The six enhancement counters are published only when non-zero so the
        // existing seven-entry stable schema (including the null-module report
        // contract) stays unchanged when no new simplification fires.
        if (info.folded_common_successor_count != 0u) {
            report->set("folded_common_successor",
                        info.folded_common_successor_count);
        }
        if (info.threaded_same_cond_branch_count != 0u) {
            report->set("threaded_same_cond_branch",
                        info.threaded_same_cond_branch_count);
        }
        if (info.hoisted_common_inst_count != 0u) {
            report->set("hoisted_common_inst",
                        info.hoisted_common_inst_count);
        }
        if (info.sunk_common_inst_count != 0u) {
            report->set("sunk_common_inst",
                        info.sunk_common_inst_count);
        }
        if (info.simplified_switch_to_branch_or_select_count != 0u) {
            report->set("simplified_switch_to_branch_or_select",
                        info.simplified_switch_to_branch_or_select_count);
        }
        if (info.folded_empty_diamond_to_select_count != 0u) {
            report->set("folded_empty_diamond_to_select",
                        info.folded_empty_diamond_to_select_count);
        }
    }
    return info;
}

}// namespace luisa::compute::xir
