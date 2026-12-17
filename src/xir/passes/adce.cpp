#include <luisa/xir/passes/adce.h>

#include <algorithm>
#include <utility>

#include <luisa/core/logging.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>

#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/phi_cleanup.h>
#include <luisa/xir/passes/post_dom_tree.h>
#include <luisa/xir/passes/scalar_evolution.h>
#include <luisa/xir/passes/simplify_cfg.h>

#include "../pointer_containers.h"
#include "helpers.h"
#include "natural_loop.h"

namespace luisa::compute::xir {

namespace adce_detail {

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

[[nodiscard]] bool is_implicit_lod_sample(ResourceQueryOp op) noexcept {
    switch (op) {
        case ResourceQueryOp::TEXTURE2D_SAMPLE:
        case ResourceQueryOp::TEXTURE3D_SAMPLE:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_SAMPLER:
            return true;
        default: return false;
    }
}

[[nodiscard]] bool is_always_live_seed(Instruction *inst) noexcept {
    if (inst == nullptr) { return false; }
    switch (inst->derived_instruction_tag()) {
        // Branch terminators are control-flow decisions whose liveness is
        // derived from control dependences and PHI edges, not memory effects.
        case DerivedInstructionTag::BRANCH:
        case DerivedInstructionTag::CONDITIONAL_BRANCH:
        case DerivedInstructionTag::INDEXED_BRANCH:
            return false;

        // Non-branch terminators and explicit side-effect / convergent /
        // stateful operations are always live roots.
        case DerivedInstructionTag::RETURN:
        case DerivedInstructionTag::UNREACHABLE:
        case DerivedInstructionTag::RASTER_DISCARD:
        case DerivedInstructionTag::PRINT:
        case DerivedInstructionTag::ASSERT:
        case DerivedInstructionTag::ASSUME:
        case DerivedInstructionTag::DEBUG_BREAK:
        case DerivedInstructionTag::CLOCK:
        case DerivedInstructionTag::OUTLINE:
        case DerivedInstructionTag::CORO_SUSPEND:
        case DerivedInstructionTag::CORO_RESUME:
        case DerivedInstructionTag::CORO_TERMINATE:
        case DerivedInstructionTag::RAY_QUERY_LOOP:
        case DerivedInstructionTag::RAY_QUERY_DISPATCH:
        case DerivedInstructionTag::RAY_QUERY_PIPELINE:
        case DerivedInstructionTag::RAY_QUERY_OBJECT_READ:
        case DerivedInstructionTag::RAY_QUERY_OBJECT_WRITE:
        case DerivedInstructionTag::AUTODIFF_SCOPE:
        case DerivedInstructionTag::AUTODIFF_INTRINSIC:
        case DerivedInstructionTag::THREAD_GROUP:
            return true;

        case DerivedInstructionTag::RESOURCE_QUERY: {
            auto *query = static_cast<ResourceQueryInst *>(inst);
            if (is_implicit_lod_sample(query->op())) { return true; }
            return !get_memory_info(inst).is_removable_if_unused();
        }

        default:
            return !get_memory_info(inst).is_removable_if_unused();
    }
}

[[nodiscard]] luisa::vector<BasicBlock *> distinct_successors_of(Instruction *term) noexcept {
    luisa::vector<BasicBlock *> result;
    if (term == nullptr) { return result; }
    auto add_target = [&](BasicBlock *target) noexcept {
        if (target == nullptr) { return; }
        if (std::find(result.begin(), result.end(), target) == result.end()) {
            result.emplace_back(target);
        }
    };
    switch (term->derived_instruction_tag()) {
        case DerivedInstructionTag::BRANCH:
            add_target(static_cast<BranchInst *>(term)->target_block());
            break;
        case DerivedInstructionTag::CONDITIONAL_BRANCH: {
            auto *branch = static_cast<ConditionalBranchInst *>(term);
            add_target(branch->true_block());
            add_target(branch->false_block());
            break;
        }
        case DerivedInstructionTag::INDEXED_BRANCH: {
            auto *branch = static_cast<IndexedBranchInst *>(term);
            add_target(branch->default_block());
            for (size_t i = 0u; i < branch->case_count(); ++i) {
                add_target(branch->case_block(i));
            }
            break;
        }
        default: break;
    }
    return result;
}

void clone_metadata_to(const Instruction *source, Instruction *destination) noexcept {
    if (source == nullptr || destination == nullptr) { return; }
    for (auto *metadata : source->metadata_list()) {
        destination->metadata_list().push_front(metadata->clone());
    }
}

struct LivenessState {
    const PostDomTree *post_dom_tree{nullptr};
    const detail::DensePointerSet<BasicBlock *> *reachable{nullptr};
    detail::DensePointerSet<BasicBlock *> live_blocks;
    detail::DensePointerSet<Instruction *> live_insts;
    luisa::vector<Instruction *> worklist;

    void mark_block_live(BasicBlock *block) noexcept;
    void mark_instruction_live(Instruction *inst) noexcept;

    void propagate() noexcept {
        while (!worklist.empty()) {
            auto *inst = worklist.back();
            worklist.pop_back();
            for (size_t i = 0u; i < inst->operand_count(); ++i) {
                auto *operand = inst->operand(i);
                if (operand != nullptr && operand->isa<Instruction>()) {
                    mark_instruction_live(static_cast<Instruction *>(operand));
                }
            }
            if (inst->isa<PhiInst>()) {
                auto *phi = static_cast<PhiInst *>(inst);
                for (size_t i = 0u; i < phi->incoming_count(); ++i) {
                    auto incoming = phi->incoming(i);
                    if (incoming.value != nullptr && incoming.value->isa<Instruction>()) {
                        mark_instruction_live(static_cast<Instruction *>(incoming.value));
                    }
                    if (incoming.block != nullptr) {
                        mark_block_live(incoming.block);
                        if (incoming.block->is_terminated()) {
                            auto *pred_term = incoming.block->terminator();
                            if (pred_term->isa<ConditionalBranchInst>() ||
                                pred_term->isa<IndexedBranchInst>()) {
                                mark_instruction_live(pred_term);
                            }
                        }
                    }
                }
            }
        }
    }
};

void LivenessState::mark_block_live(BasicBlock *block) noexcept {
    if (block == nullptr || reachable == nullptr ||
        !reachable->contains(block) ||
        !live_blocks.emplace(block).second) {
        return;
    }
    if (block->is_terminated()) {
        auto *term = block->terminator();
        if (term->isa<BranchInst>()) {
            mark_instruction_live(term);
        } else if (!term->isa<ConditionalBranchInst>() &&
                   !term->isa<IndexedBranchInst>()) {
            mark_instruction_live(term);
        }
    }
    const PostDomTreeNode *node = post_dom_tree == nullptr ?
                                      nullptr :
                                      post_dom_tree->node_or_null(block);
    if (node == nullptr) { return; }
    for (auto *frontier_node : node->frontiers()) {
        if (frontier_node == nullptr) { continue; }
        auto *controller = frontier_node->block();
        if (controller == nullptr || !reachable->contains(controller) ||
            !controller->is_terminated()) {
            continue;
        }
        mark_instruction_live(controller->terminator());
    }
}

void LivenessState::mark_instruction_live(Instruction *inst) noexcept {
    if (inst == nullptr || !live_insts.emplace(inst).second) { return; }
    worklist.emplace_back(inst);
    if (inst->is_terminator() && !inst->isa<BranchInst>()) {
        auto *block = inst->parent_block();
        if (block != nullptr) {
            block->traverse_successors(false, [&](BasicBlock *successor) noexcept {
                mark_block_live(successor);
            });
        }
    }
    mark_block_live(inst->parent_block());
}

struct AnalysisState {
    luisa::vector<BasicBlock *> reachable_order;
    detail::DensePointerSet<BasicBlock *> reachable;
    PostDomTree post_dom_tree;
    DomTree dom_tree;
    luisa::vector<NaturalLoop> loops;
    LivenessState liveness;
    bool had_unreachable_blocks{false};
};

void compute_reachable_blocks(
    FunctionDefinition *def,
    luisa::vector<BasicBlock *> &order,
    detail::DensePointerSet<BasicBlock *> &reachable) noexcept {
    order.clear();
    reachable.clear();
    def->traverse_basic_blocks([&](BasicBlock *block) noexcept {
        if (block != nullptr && reachable.emplace(block).second) {
            order.emplace_back(block);
        }
    });
}

[[nodiscard]] AnalysisState analyze_function(
    FunctionDefinition *def, size_t owned_block_count) noexcept {
    AnalysisState state;
    compute_reachable_blocks(def, state.reachable_order, state.reachable);
    state.had_unreachable_blocks = owned_block_count > state.reachable.size();
    state.post_dom_tree = compute_post_dom_tree(
        def, PostDomTreeOptions{.account_for_infinite_paths = true,
                                .ignore_unreachable = false});
    state.dom_tree = compute_dom_tree(def);
    if (state.dom_tree.root() != nullptr) {
        state.loops = discover_natural_loops(def, state.dom_tree);
    }
    state.liveness.post_dom_tree = &state.post_dom_tree;
    state.liveness.reachable = &state.reachable;
    state.liveness.mark_block_live(def->body_block());
    for (auto *block : state.reachable_order) {
        if (block == nullptr || !block->is_terminated()) { continue; }
        for (auto *inst : block->instructions()) {
            if (is_always_live_seed(inst)) {
                state.liveness.mark_instruction_live(inst);
            }
        }
    }
    state.liveness.propagate();
    return state;
}

// ---------------------------------------------------------------------------
// Dead provably-finite loop neutralization
// ---------------------------------------------------------------------------

struct FiniteLoopCandidate {
    const NaturalLoop *loop{nullptr};
    BasicBlock *header{nullptr};
    BasicBlock *latch{nullptr};
    BasicBlock *exit_block{nullptr};
    luisa::vector<BasicBlock *> outside_preds;
};

[[nodiscard]] bool collect_finite_loop_candidate(
    FunctionDefinition *def,
    const NaturalLoop &loop,
    const detail::DensePointerSet<BasicBlock *> &reachable,
    const detail::DensePointerSet<Instruction *> &live_insts,
    const luisa::vector<NaturalLoop> &all_loops,
    FiniteLoopCandidate &out) noexcept {
    auto *header = loop.header;
    if (header == nullptr || !reachable.contains(header) ||
        header == def->body_block() ||
        loop.latches.size() != 1u) {
        return false;
    }
    auto *latch = loop.latches.front();
    if (latch == nullptr || !reachable.contains(latch) ||
        !latch->is_terminated()) {
        return false;
    }
    auto *latch_term = latch->terminator();
    if (!latch_term->isa<BranchInst>() ||
        static_cast<BranchInst *>(latch_term)->target_block() != header) {
        return false;
    }
    detail::DensePointerSet<BasicBlock *> loop_set;
    loop_set.emplace(header);
    for (auto *block : loop.body_blocks) {
        if (block == nullptr || !reachable.contains(block)) { return false; }
        loop_set.emplace(block);
    }
    if (!loop_set.contains(latch)) { return false; }
    // The loop must contain no always-live root (side effect, convergent op,
    // implicit-LOD sample, non-branch terminator, etc.), and no instruction
    // defined inside the loop may be used outside the loop. Control-dependence
    // liveness propagated from the loop exit may have marked pure loop
    // instructions live; those are ignored here because bypassing a proven
    // terminating loop with no escaping observable values preserves them.
    for (auto *block : loop_set) {
        if (!block->is_terminated()) { return false; }
        for (auto *inst : block->instructions()) {
            if (is_always_live_seed(inst)) { return false; }
            for (auto *use : inst->use_list()) {
                auto *user = use->user();
                if (user == nullptr || !user->isa<Instruction>()) { continue; }
                auto *user_inst = static_cast<Instruction *>(user);
                auto *user_block = user_inst->parent_block();
                if (user_block == nullptr || !loop_set.contains(user_block)) {
                    return false;
                }
            }
        }
    }
    // Reject nested or overlapping natural loops inside this loop.
    for (auto &other : all_loops) {
        if (&other == &loop || other.header == nullptr || other.header == header) {
            continue;
        }
        if (loop_set.contains(other.header)) { return false; }
    }
    // The loop must contain no cycle other than the unique latch backedge.
    {
        detail::DensePointerMap<BasicBlock *, uint8_t> color;
        struct Frame {
            BasicBlock *block;
            luisa::vector<BasicBlock *> successors;
            size_t next{0u};
        };
        luisa::vector<Frame> stack;
        auto collect_succs = [&](BasicBlock *block) noexcept {
            Frame frame;
            frame.block = block;
            if (block != nullptr && block->is_terminated()) {
                block->traverse_successors(false, [&](BasicBlock *succ) noexcept {
                    if (succ == nullptr || !loop_set.contains(succ)) { return; }
                    if (block == latch && succ == header) { return; }
                    frame.successors.emplace_back(succ);
                });
            }
            return frame;
        };
        color[header] = 1u;
        stack.emplace_back(collect_succs(header));
        while (!stack.empty()) {
            auto &frame = stack.back();
            if (frame.next == frame.successors.size()) {
                color[frame.block] = 2u;
                stack.pop_back();
                continue;
            }
            auto *succ = frame.successors[frame.next++];
            auto succ_color = color[succ];
            if (succ_color == 1u) { return false; }
            if (succ_color == 0u) {
                color[succ] = 1u;
                stack.emplace_back(collect_succs(succ));
            }
        }
        for (auto *block : loop_set) {
            if (color[block] != 2u) { return false; }
        }
    }
    // Exactly one distinct exit block and no external edge from the header's
    // non-header targets.
    luisa::vector<BasicBlock *> exit_blocks;
    auto add_exit = [&](BasicBlock *block) noexcept {
        if (block == nullptr) { return; }
        if (std::find(exit_blocks.begin(), exit_blocks.end(), block) == exit_blocks.end()) {
            exit_blocks.emplace_back(block);
        }
    };
    for (auto *block : loop_set) {
        if (!block->is_terminated()) { return false; }
        auto succs = distinct_successors_of(block->terminator());
        for (auto *succ : succs) {
            if (!loop_set.contains(succ)) { add_exit(succ); }
        }
    }
    if (exit_blocks.size() != 1u) { return false; }
    auto *exit_block = exit_blocks.front();
    if (exit_block == nullptr || exit_block == def->body_block() ||
        loop_set.contains(exit_block)) {
        return false;
    }
    // The exit block must not carry a live PHI: bypassing the loop changes its
    // predecessor set. (A live PHI would already keep the loop blocks live, but
    // verify defensively.)
    for (auto *inst : exit_block->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        if (live_insts.contains(inst)) { return false; }
    }
    // All reachable outside predecessors of the loop must target only the
    // header.
    luisa::vector<BasicBlock *> outside_preds;
    for (auto *block : loop_set) {
        block->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
            if (pred == nullptr || loop_set.contains(pred) ||
                !reachable.contains(pred)) {
                return;
            }
            if (std::find(outside_preds.begin(), outside_preds.end(), pred) ==
                outside_preds.end()) {
                outside_preds.emplace_back(pred);
            }
        });
    }
    if (outside_preds.empty()) { return false; }
    for (auto *pred : outside_preds) {
        if (pred == exit_block || !pred->is_terminated()) { return false; }
        if (!pred->terminator()->isa<BranchInst>() &&
            !pred->terminator()->isa<ConditionalBranchInst>() &&
            !pred->terminator()->isa<IndexedBranchInst>()) {
            return false;
        }
        auto targets = distinct_successors_of(pred->terminator());
        auto targets_loop = false;
        for (auto *target : targets) {
            if (target == nullptr) { return false; }
            if (loop_set.contains(target)) {
                if (target != header) { return false; }
                targets_loop = true;
            }
        }
        if (!targets_loop) { return false; }
    }
    out.loop = &loop;
    out.header = header;
    out.latch = latch;
    out.exit_block = exit_block;
    out.outside_preds = std::move(outside_preds);
    return true;
}

void retarget_terminator_slots(
    Instruction *term, BasicBlock *from, BasicBlock *to) noexcept {
    if (term == nullptr || from == nullptr || to == nullptr) { return; }
    if (term->isa<BranchInst>()) {
        auto *branch = static_cast<BranchInst *>(term);
        if (branch->target_block() == from) {
            branch->set_target_block(to);
        }
    } else if (term->isa<ConditionalBranchInst>()) {
        auto *branch = static_cast<ConditionalBranchInst *>(term);
        if (branch->true_block() == from) {
            branch->set_true_target(to);
        }
        if (branch->false_block() == from) {
            branch->set_false_target(to);
        }
    } else if (term->isa<IndexedBranchInst>()) {
        auto *branch = static_cast<IndexedBranchInst *>(term);
        if (branch->default_block() == from) {
            branch->set_default_block(to);
        }
        for (size_t i = 0u; i < branch->case_count(); ++i) {
            if (branch->case_block(i) == from) {
                branch->set_case_block(i, to);
            }
        }
    }
}

void remove_phi_incoming_for_block(BasicBlock *block, BasicBlock *pred) noexcept {
    if (block == nullptr || pred == nullptr) { return; }
    for (auto *inst : block->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(inst);
        for (size_t i = phi->incoming_count(); i-- > 0u;) {
            if (phi->incoming(i).block == pred) {
                phi->remove_incoming(i);
            }
        }
    }
}

// Returns true if at least one dead provably-finite loop was neutralized.
// All pairwise-disjoint candidates are neutralized in one analysis epoch;
// overlapping loops are deferred to the next PostDom/Dom/Liveness rebuild.
[[nodiscard]] bool try_neutralize_dead_finite_loops(
    FunctionDefinition *def,
    const AnalysisState &state,
    size_t &removed_insts) noexcept {
    luisa::vector<FiniteLoopCandidate> candidates;
    for (const auto &loop : state.loops) {
        FiniteLoopCandidate candidate;
        if (collect_finite_loop_candidate(
                def, loop, state.reachable,
                state.liveness.live_insts, state.loops, candidate)) {
            candidates.emplace_back(std::move(candidate));
        }
    }
    if (candidates.empty()) { return false; }

    struct SelectedFiniteLoop {
        FiniteLoopCandidate candidate;
        luisa::vector<PhiInst *> dead_exit_phis;
        luisa::vector<Value *> dead_phi_replacements;
    };
    luisa::vector<SelectedFiniteLoop> selected;
    detail::DensePointerSet<BasicBlock *> touched;
    auto collect_touched =
        [](const FiniteLoopCandidate &candidate,
           luisa::vector<BasicBlock *> &blocks) noexcept {
            auto add = [&](BasicBlock *block) noexcept {
                if (block == nullptr) { return; }
                if (std::find(blocks.begin(), blocks.end(), block) ==
                    blocks.end()) {
                    blocks.emplace_back(block);
                }
            };
            add(candidate.header);
            add(candidate.latch);
            add(candidate.exit_block);
            if (candidate.loop != nullptr) {
                for (auto *block : candidate.loop->body_blocks) { add(block); }
            }
            for (auto *pred : candidate.outside_preds) { add(pred); }
        };

    SCEVAnalysis scev;
    static_cast<void>(scev.analyze(def));
    for (auto &candidate : candidates) {
        if (!scev.get_trip_count(candidate.header).is_known) { continue; }
        luisa::vector<BasicBlock *> blocks;
        collect_touched(candidate, blocks);
        auto collision = false;
        for (auto *block : blocks) {
            if (touched.contains(block)) {
                collision = true;
                break;
            }
        }
        if (collision) { continue; }
        // Dead PHIs in the exit block would keep incoming entries for the loop
        // exit source, or be left with predecessor sets that no longer match
        // the CFG once outside predecessors are retargeted directly to
        // exit_block. Validate them now; replace dead uses with undef before
        // retargeting.
        luisa::vector<PhiInst *> dead_exit_phis;
        auto valid = true;
        for (auto *inst : candidate.exit_block->instructions()) {
            if (!inst->isa<PhiInst>()) { break; }
            if (state.liveness.live_insts.contains(inst)) {
                valid = false;
                break;
            }
            auto *phi = static_cast<PhiInst *>(inst);
            for (auto &&use : phi->use_list()) {
                auto *user = use == nullptr ? nullptr : use->user();
                if (user == nullptr || !user->isa<Instruction>() ||
                    state.liveness.live_insts.contains(
                        static_cast<Instruction *>(user))) {
                    valid = false;
                    break;
                }
            }
            if (!valid) { break; }
            dead_exit_phis.emplace_back(phi);
        }
        if (!valid) { continue; }
        auto *module = def->parent_module();
        if (!dead_exit_phis.empty() && module == nullptr) { continue; }
        // Precreate replacements after validation so no IR mutation occurs if
        // undefined creation fails.
        SelectedFiniteLoop entry;
        entry.candidate = std::move(candidate);
        entry.dead_exit_phis = std::move(dead_exit_phis);
        for (auto *phi : entry.dead_exit_phis) {
            auto *undef = module == nullptr ? nullptr : module->create_undefined(phi->type());
            if (undef == nullptr) {
                valid = false;
                break;
            }
            entry.dead_phi_replacements.emplace_back(undef);
        }
        if (!valid) { continue; }
        for (auto *block : blocks) { touched.emplace(block); }
        selected.emplace_back(std::move(entry));
    }
    if (selected.empty()) { return false; }
    for (auto &entry : selected) {
        auto &c = entry.candidate;
        for (size_t i = 0u; i < entry.dead_exit_phis.size(); ++i) {
            auto *phi = entry.dead_exit_phis[i];
            auto *undef = entry.dead_phi_replacements[i];
            phi->replace_all_uses_with(undef);
            static_cast<void>(phi->remove_self());
            ++removed_insts;
        }
        for (auto *pred : c.outside_preds) {
            retarget_terminator_slots(
                pred->terminator(), c.header, c.exit_block);
            remove_phi_incoming_for_block(c.header, pred);
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Dead branch planning and rewriting
// ---------------------------------------------------------------------------

struct DeadBranchPlan {
    BasicBlock *block{nullptr};
    Instruction *old_terminator{nullptr};
    BasicBlock *target{nullptr};
    luisa::vector<BasicBlock *> old_successors;
    bool add_phi_incoming{false};
    luisa::vector<std::pair<PhiInst *, Value *>> phi_additions;
};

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

[[nodiscard]] bool find_phi_incoming(
    PhiInst *phi, BasicBlock *block, Value *&value_out) noexcept {
    for (size_t i = 0u; i < phi->incoming_count(); ++i) {
        auto incoming = phi->incoming(i);
        if (incoming.block == block) {
            value_out = incoming.value;
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool compute_live_phi_value_from_edge(
    BasicBlock *from, BasicBlock *target, const luisa::vector<BasicBlock *> &successors,
    PhiInst *phi, const DomTree &dom, Value *&value_out) noexcept {
    detail::DensePointerSet<BasicBlock *> visited;
    luisa::vector<BasicBlock *> stack;
    visited.emplace(from);
    for (auto *succ : successors) {
        if (succ != nullptr && succ != target && visited.emplace(succ).second) {
            stack.emplace_back(succ);
        }
    }
    luisa::vector<BasicBlock *> predecessors_of_target;
    while (!stack.empty()) {
        auto *block = stack.back();
        stack.pop_back();
        auto reaches_target = false;
        if (block->is_terminated()) {
            block->traverse_successors(false, [&](BasicBlock *succ) noexcept {
                if (succ == target) { reaches_target = true; }
            });
        }
        if (reaches_target) {
            predecessors_of_target.emplace_back(block);
        }
        if (block->is_terminated()) {
            block->traverse_successors(false, [&](BasicBlock *succ) noexcept {
                if (succ != nullptr && succ != target &&
                    visited.emplace(succ).second) {
                    stack.emplace_back(succ);
                }
            });
        }
    }
    if (predecessors_of_target.empty()) { return false; }
    Value *agreed = nullptr;
    for (auto *pred : predecessors_of_target) {
        Value *incoming_value = nullptr;
        if (!find_phi_incoming(phi, pred, incoming_value)) { return false; }
        if (incoming_value == nullptr) { return false; }
        if (agreed == nullptr) {
            agreed = incoming_value;
        } else if (agreed != incoming_value) {
            return false;
        }
    }
    if (agreed == nullptr ||
        !value_available_at_block_exit(agreed, from, dom)) {
        return false;
    }
    value_out = agreed;
    return true;
}

[[nodiscard]] luisa::optional<DeadBranchPlan> try_plan_dead_branch(
    BasicBlock *block,
    const PostDomTree &post_dom_tree,
    const DomTree &dom_tree,
    const luisa::vector<NaturalLoop> &loops,
    const LivenessState &liveness) noexcept {
    if (block == nullptr || !block->is_terminated()) { return luisa::nullopt; }
    auto *term = block->terminator();
    if (!term->isa<ConditionalBranchInst>() && !term->isa<IndexedBranchInst>()) {
        return luisa::nullopt;
    }
    auto successors = distinct_successors_of(term);
    for (auto *succ : successors) {
        if (succ == nullptr) { return luisa::nullopt; }
    }
    BasicBlock *target = post_dom_tree.immediate_post_dominator(block);
    while (target != nullptr && !liveness.live_blocks.contains(target)) {
        target = post_dom_tree.immediate_post_dominator(target);
    }
    if (target == nullptr || target == block || !target->is_terminated()) {
        return luisa::nullopt;
    }
    // Reducibility guard: never jump from outside a natural loop into it.
    for (const auto &loop : loops) {
        if (loop.contains(target) && !loop.contains(block)) {
            return luisa::nullopt;
        }
    }
    DeadBranchPlan plan;
    plan.block = block;
    plan.old_terminator = term;
    plan.target = target;
    for (auto *succ : successors) {
        if (succ != target) {
            plan.old_successors.emplace_back(succ);
        }
    }
    // Check live PHIs in the target block.
    luisa::vector<PhiInst *> live_target_phis;
    for (auto *inst : target->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        if (liveness.live_insts.contains(inst)) {
            live_target_phis.emplace_back(static_cast<PhiInst *>(inst));
        }
    }
    if (!live_target_phis.empty()) {
        auto already_predecessor =
            std::find(successors.begin(), successors.end(), target) != successors.end();
        if (already_predecessor) {
            for (auto *phi : live_target_phis) {
                Value *unused = nullptr;
                if (!find_phi_incoming(phi, block, unused)) {
                    return luisa::nullopt;
                }
            }
        } else {
            plan.add_phi_incoming = true;
            for (auto *phi : live_target_phis) {
                Value *value = nullptr;
                if (!compute_live_phi_value_from_edge(
                        block, target, successors, phi, dom_tree, value)) {
                    return luisa::nullopt;
                }
                plan.phi_additions.emplace_back(phi, value);
            }
        }
    }
    return plan;
}

void apply_dead_branch_plan(
    const DeadBranchPlan &plan,
    luisa::vector<ManagedPtr<Instruction>> &removed_instructions) noexcept {
    auto *block = plan.block;
    auto *target = plan.target;
    // Remove block from the predecessor lists of all pruned successors.
    for (auto *succ : plan.old_successors) {
        if (succ == nullptr || succ == target) { continue; }
        remove_phi_incoming_for_block(succ, block);
    }
    if (plan.add_phi_incoming) {
        for (auto &[phi, value] : plan.phi_additions) {
            phi->add_incoming(value, block);
        }
    }
    auto removed = plan.old_terminator->remove_self();
    XIRBuilder builder;
    builder.set_insertion_point(block);
    auto *branch = builder.br(target);
    clone_metadata_to(removed.get(), branch);
    removed_instructions.emplace_back(std::move(removed));
}

// ---------------------------------------------------------------------------
// Main ADCE driver
// ---------------------------------------------------------------------------

void run_adce_on_definition(FunctionDefinition *def, ADCEInfo &info) noexcept {
    auto owned_block_count = def->basic_blocks().count_size();
    size_t function_removed_insts = 0u;
    size_t function_simplified_branches = 0u;
    size_t function_removed_blocks = 0u;
    luisa::vector<ManagedPtr<Instruction>> removed_instructions;

    for (;;) {
        auto state = analyze_function(def, owned_block_count);
        if (try_neutralize_dead_finite_loops(
                def, state, function_removed_insts)) {
            continue;
        }

        luisa::vector<DeadBranchPlan> plans;
        for (;;) {
            plans.clear();
            auto forced_live = false;
            for (auto *block : state.reachable_order) {
                if (block == nullptr || !block->is_terminated()) { continue; }
                auto *term = block->terminator();
                if (!term->isa<ConditionalBranchInst>() &&
                    !term->isa<IndexedBranchInst>()) {
                    continue;
                }
                if (state.liveness.live_insts.contains(term)) { continue; }
                auto plan = try_plan_dead_branch(
                    block, state.post_dom_tree, state.dom_tree,
                    state.loops, state.liveness);
                if (plan) {
                    plans.emplace_back(std::move(*plan));
                } else {
                    state.liveness.mark_instruction_live(term);
                    forced_live = true;
                }
            }
            if (!forced_live) { break; }
            // Marking a terminator live can propagate through post-dominance
            // frontiers to other candidate branches; recompute plans with the
            // final live set before mutating the CFG.
            state.liveness.propagate();
        }

        for (auto &plan : plans) {
            apply_dead_branch_plan(plan, removed_instructions);
            ++function_simplified_branches;
        }

        // Remove non-live, non-terminator instructions in currently reachable
        // blocks. Unreachable blocks are handled by simplify_cfg below.
        luisa::vector<BasicBlock *> current_order;
        detail::DensePointerSet<BasicBlock *> current_reachable;
        compute_reachable_blocks(def, current_order, current_reachable);
        luisa::vector<Instruction *> dead_insts;
        for (auto *block : current_order) {
            if (block == nullptr) { continue; }
            for (auto *inst : block->instructions()) {
                if (inst->is_terminator()) { continue; }
                if (!state.liveness.live_insts.contains(inst)) {
                    dead_insts.emplace_back(inst);
                }
            }
        }
        for (auto *inst : dead_insts) {
            if (!inst->is_linked()) { continue; }
            removed_instructions.emplace_back(inst->remove_self());
            ++function_removed_insts;
        }

        auto needs_cfg_cleanup =
            !plans.empty() || state.had_unreachable_blocks;
        if (needs_cfg_cleanup) {
            auto cfg_info = simplify_cfg_pass_run_on_function(def);
            function_removed_blocks += cfg_info.removed_unreachable_block_count;
        }
        if (function_simplified_branches != 0u) {
            auto phi_info = phi_cleanup_pass_run_on_function(def);
            function_removed_insts += phi_info.removed_phi_count;
        }
        break;
    }

    info.removed_inst_count += function_removed_insts;
    info.simplified_branch_count += function_simplified_branches;
    info.removed_block_count += function_removed_blocks;
}

}// namespace adce_detail

ADCEInfo adce_pass_run_on_function(Function *function) noexcept {
    ADCEInfo info;
    if (function == nullptr || !function->is_definition()) { return info; }
    auto *def = static_cast<FunctionDefinition *>(function);
    if (def->body_block() == nullptr) { return info; }
    if (contains_structured_control_flow(def) ||
        adce_detail::contains_coro_control_flow(def)) {
        return info;
    }
    for (auto *block : def->basic_blocks()) {
        if (block == nullptr || !block->is_terminated()) {
            return info;
        }
    }
    adce_detail::run_adce_on_definition(def, info);
    return info;
}

ADCEInfo adce_pass_run_on_module(Module *module, PassReport *report) noexcept {
    ADCEInfo info;
    if (module != nullptr) {
        for (auto *function : module->function_list()) {
            if (function == nullptr) { continue; }
            auto sub = adce_pass_run_on_function(function);
            info.removed_inst_count += sub.removed_inst_count;
            info.simplified_branch_count += sub.simplified_branch_count;
            info.removed_block_count += sub.removed_block_count;
        }
    }
    if (report != nullptr) {
        report->set("removed_inst", info.removed_inst_count);
        report->set("simplified_branch", info.simplified_branch_count);
        report->set("removed_block", info.removed_block_count);
    }
    return info;
}

}// namespace luisa::compute::xir
