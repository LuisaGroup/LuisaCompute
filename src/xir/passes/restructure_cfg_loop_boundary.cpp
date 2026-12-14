#include "restructure_cfg_loop_boundary.h"

#include "restructure_cfg_selection_merge.h"

#include <luisa/core/logging.h>
#include <luisa/core/stl/algorithm.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/break.h>
#include <luisa/xir/instructions/continue.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/raster_discard.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/instructions/switch.h>
#include <luisa/xir/instructions/unreachable.h>
#include <luisa/xir/passes/dom_tree.h>

#include <cstdint>
#include <set>
#include <utility>

namespace luisa::compute::xir {
namespace {

template<typename Visitor>
void restructure_cfg_loop_boundary_traverse_structured_successors(
    BasicBlock *block, Visitor &&visit) noexcept {
    if (block == nullptr || !block->is_terminated()) { return; }
    auto *terminator = block->terminator();
    for (auto *operand_use : terminator->operand_uses()) {
        auto *operand = operand_use->value();
        if (operand != nullptr && operand->isa<BasicBlock>()) {
            visit(static_cast<BasicBlock *>(operand));
        }
    }
    if (auto *merge = terminator->control_flow_merge();
        merge != nullptr && merge->merge_block() != nullptr) {
        visit(merge->merge_block());
    }
    if (terminator->isa<LoopInst>()) {
        auto *loop = static_cast<LoopInst *>(terminator);
        if (loop->body_block() != nullptr) {
            visit(loop->body_block());
        }
        if (loop->update_block() != nullptr) {
            visit(loop->update_block());
        }
    }
}

[[nodiscard]] bool restructure_cfg_loop_boundary_has_only_terminator(
    BasicBlock *block) noexcept {
    if (block == nullptr || !block->is_terminated()) {
        return false;
    }
    auto iter = block->instructions().begin();
    return iter != block->instructions().end() &&
           *iter == block->terminator();
}

[[nodiscard]] BasicBlock *restructure_cfg_loop_boundary_trivial_branch_target(
    BasicBlock *block) noexcept {
    if (!restructure_cfg_loop_boundary_has_only_terminator(block) ||
        !block->terminator()->isa<BranchInst>()) {
        return nullptr;
    }
    return static_cast<BranchInst *>(block->terminator())
        ->target_block();
}

[[nodiscard]] BasicBlock *restructure_cfg_loop_boundary_structured_statement_merge(
    Instruction *terminator) noexcept {
    if (terminator == nullptr ||
        (!terminator->isa<LoopInst>() &&
         !terminator->isa<SimpleLoopInst>() &&
         !terminator->isa<SwitchInst>())) {
        return nullptr;
    }
    auto *merge = terminator->control_flow_merge();
    return merge == nullptr ? nullptr : merge->merge_block();
}

// This is intentionally the exact precondition accepted by the rewrite
// helpers in restructure_cfg.cpp. BREAK/CONTINUE terminators are already
// structured and must never be reinterpreted as raw CFG edges here.
[[nodiscard]] bool retargetable_terminator_targets(
    BasicBlock *block, BasicBlock *target) noexcept {
    if (block == nullptr || target == nullptr ||
        !block->is_terminated()) {
        return false;
    }
    auto *terminator = block->terminator();
    switch (terminator->derived_instruction_tag()) {
        case DerivedInstructionTag::BRANCH:
            return static_cast<BranchInst *>(terminator)
                       ->target_block() == target;
        case DerivedInstructionTag::CONDITIONAL_BRANCH: {
            auto *branch = static_cast<
                ConditionalBranchInst *>(terminator);
            return branch->true_block() == target ||
                   branch->false_block() == target;
        }
        case DerivedInstructionTag::SWITCH:
        case DerivedInstructionTag::INDEXED_BRANCH: {
            auto *branch = static_cast<
                IndexedBranchTerminatorInstruction *>(terminator);
            if (branch->default_block() == target) { return true; }
            for (auto i = size_t{0u}; i < branch->case_count(); ++i) {
                if (branch->case_block(i) == target) { return true; }
            }
            return false;
        }
        default: return false;
    }
}

}// namespace

class LoopContinueBatchAnalysis::Impl {
private:
    enum struct ScopeKind : uint8_t {
        LOOP,
        SWITCH,
    };
    struct Scope {
        BasicBlock *header{nullptr};
        BasicBlock *merge{nullptr};
        BasicBlock *continue_target{nullptr};
        ScopeKind kind{ScopeKind::LOOP};
        size_t depth{0u};
        bool can_be_active{true};
    };

    FunctionDefinition *_definition;
    const DomTree &_dominance;
    luisa::unordered_set<BasicBlock *> _function_blocks;
    luisa::unordered_set<BasicBlock *>
        _structured_forwarding_barriers;
    // Function-wide lexical scope universe. The nearest active break scope and
    // the nearest active continue scope of every reachable block depend only on
    // the immutable CFG and its dominator tree, never on the loop site being
    // queried. They are therefore resolved exactly once per analysis into two
    // dense tables indexed by DomTreeNode::preorder_index(), which turns every
    // per-loop boundary guard into an O(1) load instead of a full
    // dominator-tree walk plus two pointer hash maps per loop site.
    luisa::vector<Scope> _scopes;
    luisa::unordered_map<BasicBlock *, size_t> _scope_by_header;
    luisa::vector<BasicBlock *> _expected_break_merge;
    luisa::vector<BasicBlock *> _expected_continue_target;
    luisa::vector<LoopContinueRewrite> _rewrites;
    LoopContinueBatchStats _stats;

private:
    [[nodiscard]] bool _is_live(
        BasicBlock *block) const noexcept {
        return block != nullptr &&
               _function_blocks.contains(block);
    }

    [[nodiscard]] BasicBlock *_expected_target(
        const luisa::vector<BasicBlock *> &table,
        BasicBlock *block) const noexcept {
        if (block == nullptr || table.empty()) { return nullptr; }
        auto *node = _dominance.node_or_null(block);
        if (node == nullptr) { return nullptr; }
        auto index = node->preorder_index();
        return index < table.size() ? table[index] : nullptr;
    }

    [[nodiscard]] BasicBlock *_expected_break_merge_for(
        BasicBlock *block) const noexcept {
        return _expected_target(_expected_break_merge, block);
    }

    [[nodiscard]] BasicBlock *_expected_continue_target_for(
        BasicBlock *block) const noexcept {
        return _expected_target(_expected_continue_target, block);
    }

    void _append(size_t site_index,
                 BasicBlock *block,
                 BasicBlock *from,
                 BasicBlock *target,
                 LoopContinueRewriteKind kind) noexcept {
        // Preserve the immutable-version proof obligation in the plan itself:
        // an action exists iff its raw source edge exists in the CFG version
        // seen by this analysis. Application may reject an edge consumed by an
        // earlier action, but can never accept an edge created by one.
        if (!retargetable_terminator_targets(block, from)) { return; }
        _rewrites.emplace_back(LoopContinueRewrite{
            .block = block,
            .from = from,
            .target = target,
            .site_index = site_index,
            .kind = kind});
    }

    // One sparse event walk over the dominator tree resolves, for every
    // reachable block, the nearest lexical Loop-or-Switch scope (Break) and the
    // nearest lexical Loop scope (Continue). Both are exactly the predicates
    // applied by lower_noncanonical_structured_boundaries:
    //
    //   scope.header dom B && !(scope.merge dom B)
    //
    // evaluated for all B in O((V + S) log S) instead of O(V * S), and executed
    // once per immutable CFG version instead of once per loop site. The walk
    // uses the DFS stack height as the dominator depth, so it never re-walks
    // parent pointers.
    void _build_expected_targets(
        const luisa::unordered_map<BasicBlock *, luisa::vector<size_t>>
            &merge_events) noexcept {
        auto *root = _dominance.root();
        if (root == nullptr || _scopes.empty()) { return; }
        auto node_count = _dominance.nodes().size();
        _expected_break_merge.resize(node_count, nullptr);
        _expected_continue_target.resize(node_count, nullptr);

        using ActiveScopeKey =
            std::pair<size_t, size_t>;// (dom depth, scope index)
        std::set<ActiveScopeKey> active_break_scopes;
        std::set<ActiveScopeKey> active_continue_scopes;
        struct WalkFrame {
            const DomTreeNode *node{nullptr};
            size_t next_child{0u};
            size_t activated_scope{SIZE_MAX};
            luisa::vector<size_t> suspended_scopes;
        };
        luisa::vector<WalkFrame> walk;
        walk.emplace_back(WalkFrame{.node = root});
        while (!walk.empty()) {
            auto &frame = walk.back();
            auto *block = frame.node->block();
            if (frame.next_child == 0u) {
                ++_stats.scope_dom_visit_count;
                if (auto iter = merge_events.find(block);
                    iter != merge_events.end()) {
                    for (auto scope_index : iter->second) {
                        auto key = ActiveScopeKey{
                            _scopes[scope_index].depth, scope_index};
                        if (active_break_scopes.erase(key) != 0u) {
                            active_continue_scopes.erase(key);
                            frame.suspended_scopes.emplace_back(
                                scope_index);
                        }
                    }
                }
                if (auto iter = _scope_by_header.find(block);
                    iter != _scope_by_header.end() &&
                    _scopes[iter->second].can_be_active) {
                    auto scope_index = iter->second;
                    // The DFS stack holds precisely the ancestor chain of
                    // `block`, so its height is the exact dominator depth.
                    auto depth = walk.size() - 1u;
                    _scopes[scope_index].depth = depth;
                    auto key = ActiveScopeKey{depth, scope_index};
                    active_break_scopes.emplace(key);
                    if (_scopes[scope_index].kind == ScopeKind::LOOP) {
                        active_continue_scopes.emplace(key);
                    }
                    frame.activated_scope = scope_index;
                }
                // Record the expected targets AFTER activating this block's own
                // scope. LoopContinueBatchAnalysis only queries retargetable
                // predecessors: Branch/ConditionalBranch/IndexedBranch never
                // activate a scope (so before == after), whereas retargeting a
                // SwitchInst edge spawns a child proxy block strictly dominated
                // by the SwitchInst where the switch's own break scope IS
                // active (while its continue scope remains the enclosing loop).
                auto table_index = frame.node->preorder_index();
                LUISA_DEBUG_ASSERT(
                    table_index < _expected_break_merge.size(),
                    "Dominator preorder index is out of range.");
                _expected_break_merge[table_index] =
                    active_break_scopes.empty() ?
                        nullptr :
                        _scopes[active_break_scopes.rbegin()->second].merge;
                _expected_continue_target[table_index] =
                    active_continue_scopes.empty() ? nullptr :
                                                     _scopes[active_continue_scopes.rbegin()->second].continue_target;
            }
            auto children = frame.node->children();
            if (frame.next_child < children.size()) {
                walk.emplace_back(WalkFrame{
                    .node = children[frame.next_child++]});
                continue;
            }
            if (frame.activated_scope != SIZE_MAX) {
                auto scope_index = frame.activated_scope;
                auto key = ActiveScopeKey{
                    _scopes[scope_index].depth, scope_index};
                active_break_scopes.erase(key);
                active_continue_scopes.erase(key);
            }
            for (auto scope_index : frame.suspended_scopes) {
                auto key = ActiveScopeKey{
                    _scopes[scope_index].depth, scope_index};
                active_break_scopes.emplace(key);
                if (_scopes[scope_index].kind == ScopeKind::LOOP) {
                    active_continue_scopes.emplace(key);
                }
            }
            walk.pop_back();
        }
    }

public:
    Impl(FunctionDefinition *definition,
         const DomTree &dominance) noexcept
        : _definition{definition}, _dominance{dominance} {
        if (_definition == nullptr) { return; }
        luisa::unordered_map<BasicBlock *, luisa::vector<size_t>>
            merge_events;
        for (auto *block : _definition->basic_blocks()) {
            _function_blocks.emplace(block);
            if (!block->is_terminated()) { continue; }
            auto *terminator = block->terminator();
            if (auto *merge = terminator->control_flow_merge();
                merge != nullptr && merge->merge_block() != nullptr) {
                _structured_forwarding_barriers.emplace(
                    merge->merge_block());
            }
            if (terminator->isa<LoopInst>()) {
                auto *loop = static_cast<LoopInst *>(terminator);
                _structured_forwarding_barriers.emplace(
                    loop->prepare_block());
                _structured_forwarding_barriers.emplace(
                    loop->body_block());
                _structured_forwarding_barriers.emplace(
                    loop->update_block());
            } else if (terminator->isa<SimpleLoopInst>()) {
                _structured_forwarding_barriers.emplace(
                    static_cast<SimpleLoopInst *>(terminator)
                        ->body_block());
            }
            if (!_dominance.contains(block)) { continue; }
            auto scope = Scope{.header = block};
            if (terminator->isa<LoopInst>()) {
                auto *loop = static_cast<LoopInst *>(terminator);
                scope.merge = loop->merge_block();
                scope.continue_target = loop->update_block();
            } else if (terminator->isa<SimpleLoopInst>()) {
                auto *loop = static_cast<SimpleLoopInst *>(terminator);
                scope.merge = loop->merge_block();
                scope.continue_target = loop->body_block();
            } else if (terminator->isa<SwitchInst>()) {
                scope.kind = ScopeKind::SWITCH;
                scope.merge =
                    static_cast<SwitchInst *>(terminator)
                        ->merge_block();
            } else {
                continue;
            }
            auto index = _scopes.size();
            _scope_by_header.emplace(block, index);
            _scopes.emplace_back(scope);
            if (scope.merge == nullptr ||
                !_dominance.contains(scope.merge)) {
                // Mirrors lower_noncanonical_structured_boundaries: an
                // unbounded or unreachable merge keeps the scope active
                // everywhere below its header and is never suspended. Because
                // the expected target of such a scope is null, an outer
                // Break/Continue can never be authorized across it.
                continue;
            }
            if (_dominance.dominates(scope.merge, block)) {
                // A merge that dominates its own header suspends the scope
                // everywhere and therefore cannot authorize any Break target.
                _scopes[index].can_be_active = false;
            } else if (_dominance.dominates(block, scope.merge)) {
                merge_events[scope.merge].emplace_back(index);
            }
        }
        _build_expected_targets(merge_events);
    }

    void plan(size_t site_index,
              BasicBlock *loop_entry,
              BasicBlock *body,
              BasicBlock *continue_target,
              BasicBlock *merge) noexcept {
        if (!_is_live(loop_entry) || !_is_live(body) ||
            !_is_live(continue_target) || !_is_live(merge)) {
            return;
        }
        auto allow_loop_entry_in_region =
            loop_entry == body && body == continue_target;
        luisa::unordered_set<BasicBlock *> loop_region;
        luisa::vector<BasicBlock *> work;
        auto enqueue = [&](BasicBlock *block) noexcept {
            if (!_is_live(block) || block == merge) { return; }
            // Reachability alone is not lexical loop membership. The entry
            // dominance predicate is queried only while this CFG version is
            // immutable; all resulting rewrites are applied later.
            if (!_dominance.contains(loop_entry) ||
                !_dominance.contains(block) ||
                !_dominance.dominates(loop_entry, block)) {
                return;
            }
            if (!allow_loop_entry_in_region &&
                block == loop_entry) {
                return;
            }
            if (loop_region.emplace(block).second) {
                work.emplace_back(block);
                ++_stats.region_block_visit_count;
            }
        };
        enqueue(body);
        enqueue(continue_target);
        while (!work.empty()) {
            auto *block = work.back();
            work.pop_back();
            if (!_is_live(block) ||
                !block->is_terminated()) {
                continue;
            }
            auto *terminator = block->terminator();
            if (terminator->isa<LoopInst>() ||
                terminator->isa<SimpleLoopInst>()) {
                if (auto *nested_merge =
                        restructure_cfg_loop_boundary_structured_statement_merge(terminator);
                    nested_merge != nullptr &&
                    nested_merge != merge) {
                    // The merge is also an outer-loop continuation, so region
                    // discovery must retain it even though the nested body is
                    // opaque to this traversal.
                    enqueue(nested_merge);
                }
                continue;
            }
            // A nested loop is opaque because it installs both a nearer
            // break and a nearer continue scope. A Switch is different: it
            // installs only a nearer break scope, so Continue(U) to this
            // enclosing loop remains the canonical spelling in every case
            // region. Contracting a Switch directly to its merge therefore
            // loses exactly the raw case-to-U edges this analysis must
            // normalize.
            //
            // Walk all Switch successors here. A raw edge to this loop's
            // merge may temporarily become Break(M); the lexical-scope tables
            // computed once in the constructor prove whether a nearer Switch
            // is active and, in that case, the guarded rewrite below is simply
            // never planned. Thus the two independent scope dimensions are
            // handled without guessing from reachability.
            restructure_cfg_loop_boundary_traverse_structured_successors(
                block, [&](BasicBlock *successor) noexcept {
                    ++_stats.region_edge_visit_count;
                    if (!_is_live(successor) ||
                        successor == merge) {
                        return;
                    }
                    if (!allow_loop_entry_in_region &&
                        successor == loop_entry) {
                        return;
                    }
                    enqueue(successor);
                });
        }

        // Break denotes the nearest lexical Loop-or-Switch scope, whereas
        // Continue denotes the nearest Loop scope. The lexical validator in
        // restructure_cfg.cpp rewrites any Break/Continue whose target is not
        // the nearest active scope of its dimension back to a plain Branch, so
        // this analysis may only plan an annotation that the validator would
        // keep. Both nearest-active-scope relations are already resolved for
        // every reachable block by the constructor (one dominator-tree walk per
        // CFG version, O(1) per query here), which also means an enclosing loop
        // never forbids an inner loop from normalizing its own break: at a
        // block inside the inner loop the inner scope is the nearest one.

        // Boundary equivalence is the least reverse closure of a boundary
        // under payload-free Branch edges, with every declared structured
        // role as a quotient barrier. Planning from that closure, rather than
        // testing only literal target identity, handles the canonical latch
        // proxy left by natural-loop recovery:
        //
        //   arm -> L; L -> loop.entry
        //
        // Every path through L has exactly the same executable effect as a
        // Continue, so both incoming edges can be normalized without cloning
        // or a target-state dispatch. A merge/update/body role may itself be
        // normalized, but the reverse closure never crosses it: doing so would
        // make the role unreachable and replace lexical structure with an
        // OpUnreachable block. The immutable region and finite visited set
        // give O(V + E) work and a termination proof.
        auto plan_boundary_predecessors =
            [&](BasicBlock *boundary,
                BasicBlock *replacement_target,
                LoopContinueRewriteKind kind,
                BasicBlock *excluded_forwarder) noexcept {
                if (!_is_live(boundary)) { return; }
                luisa::unordered_set<BasicBlock *> aliases;
                luisa::vector<BasicBlock *> alias_work;
                aliases.emplace(boundary);
                alias_work.emplace_back(boundary);
                while (!alias_work.empty()) {
                    auto *alias = alias_work.back();
                    alias_work.pop_back();
                    alias->traverse_predecessors(
                        false, [&](BasicBlock *predecessor) noexcept {
                            if (!loop_region.contains(predecessor) ||
                                predecessor == excluded_forwarder) {
                                return;
                            }
                            // An annotation is canonical only if it names the
                            // nearest active scope of its own dimension.
                            // Planning anything else would be undone by the
                            // lexical validator on the next round, so it is
                            // rejected here with one dense table load.
                            auto expected =
                                kind == LoopContinueRewriteKind::BREAK ?
                                    _expected_break_merge_for(predecessor) :
                                    _expected_continue_target_for(predecessor);
                            if (expected != replacement_target) {
                                return;
                            }
                            _append(site_index, predecessor, alias,
                                    replacement_target, kind);
                            if (restructure_cfg_loop_boundary_has_only_terminator(
                                    predecessor) &&
                                predecessor->terminator()->isa<BranchInst>() &&
                                static_cast<BranchInst *>(
                                    predecessor->terminator())
                                        ->target_block() == alias &&
                                !_structured_forwarding_barriers.contains(
                                    predecessor) &&
                                aliases.emplace(predecessor).second) {
                                alias_work.emplace_back(predecessor);
                            }
                        });
                }
            };
        plan_boundary_predecessors(
            continue_target, continue_target,
            LoopContinueRewriteKind::CONTINUE, nullptr);
        if (loop_entry != continue_target) {
            // The update-to-prepare edge is the LoopInst backedge. Rewriting
            // it as Continue(update) would create a self-cycle, so it is the
            // unique excluded predecessor in the prepare-boundary closure.
            plan_boundary_predecessors(
                loop_entry, continue_target,
                LoopContinueRewriteKind::CONTINUE,
                continue_target);
        }
        plan_boundary_predecessors(
            merge, merge, LoopContinueRewriteKind::BREAK,
            nullptr);
        if (auto *merge_successor =
                restructure_cfg_loop_boundary_trivial_branch_target(merge);
            merge_successor != nullptr) {
            // Destructured CFGs may have contracted the declared merge and
            // branch directly to its forwarding successor. Preserve the
            // existing quotient rule while excluding the merge itself.
            plan_boundary_predecessors(
                merge_successor, merge,
                LoopContinueRewriteKind::BREAK, merge);
        }
    }

    [[nodiscard]] size_t rewrite_count() const noexcept {
        return _rewrites.size();
    }

    [[nodiscard]] const LoopContinueRewrite &rewrite(
        size_t index) const noexcept {
        return _rewrites[index];
    }

    [[nodiscard]] const LoopContinueBatchStats &stats()
        const noexcept {
        return _stats;
    }
};

// The classification is a finite forward reachability problem over BREAK,
// CONTINUE, and INVALID facts. The reverse graph is immutable and stored as
// dense CSR. Each loop solve is restricted to a successor-closed induced
// region, except for its explicitly seeded boundaries, so its least fixed
// point equals the restriction of the whole-CFG solution.
class LoopBoundaryPathDataflow::Impl {
private:
    static constexpr auto break_bit = uint8_t{1u};
    static constexpr auto continue_bit = uint8_t{2u};
    static constexpr auto invalid_bit = uint8_t{4u};

    luisa::vector<BasicBlock *> _blocks;
    luisa::unordered_map<BasicBlock *, size_t> _block_ids;
    luisa::vector<size_t> _reverse_edge_offsets;
    luisa::vector<size_t> _reverse_edge_sources;
    luisa::vector<BasicBlock *> _canonical_targets;
    luisa::vector<uint8_t> _facts;
    luisa::vector<uint8_t> _terminal;
    luisa::vector<uint32_t> _visit_epochs;
    luisa::vector<uint32_t> _fact_epochs;
    uint32_t _visit_epoch{0u};
    luisa::vector<size_t> _work;
    luisa::vector<size_t> _region;
    luisa::vector<size_t> _active;
    size_t _edge_visit_count{0u};
    bool _reverse_graph_built{false};

private:
    void _begin_visit() noexcept {
        ++_visit_epoch;
        if (_visit_epoch == 0u) {
            std::fill(
                _visit_epochs.begin(),
                _visit_epochs.end(), 0u);
            std::fill(
                _fact_epochs.begin(),
                _fact_epochs.end(), 0u);
            _visit_epoch = 1u;
        }
        _work.clear();
        _region.clear();
        _active.clear();
        _edge_visit_count = 0u;
    }

    void _ensure_reverse_graph() noexcept {
        if (_reverse_graph_built) { return; }
        _reverse_graph_built = true;
        _canonical_targets.reserve(_blocks.size());
        for (auto *block : _blocks) {
            _canonical_targets.emplace_back(
                detail::canonical_trivial_branch_chain_target(
                    block));
        }

        luisa::vector<std::pair<size_t, size_t>> reverse_edges;
        auto add_edge = [&](size_t source,
                            BasicBlock *target) noexcept {
            if (auto iter = _block_ids.find(target);
                iter != _block_ids.end()) {
                reverse_edges.emplace_back(
                    iter->second, source);
            }
        };
        for (auto source = size_t{0u};
             source < _blocks.size(); ++source) {
            auto *block = _blocks[source];
            if (!block->is_terminated()) { continue; }
            auto *terminator = block->terminator();
            if (terminator->isa<BreakInst>() ||
                terminator->isa<ContinueInst>() ||
                terminator->isa<ReturnInst>() ||
                terminator->isa<UnreachableInst>() ||
                terminator->isa<RasterDiscardInst>()) {
                continue;
            }
            if (terminator->isa<LoopInst>() ||
                terminator->isa<SimpleLoopInst>()) {
                if (auto *merge =
                        terminator->control_flow_merge();
                    merge != nullptr) {
                    add_edge(source, merge->merge_block());
                }
                continue;
            }
            restructure_cfg_loop_boundary_traverse_structured_successors(
                block, [&](BasicBlock *successor) noexcept {
                    add_edge(source, successor);
                });
        }
        _reverse_edge_offsets.resize(
            _blocks.size() + 1u, 0u);
        for (auto [target, source] : reverse_edges) {
            static_cast<void>(source);
            ++_reverse_edge_offsets[target + 1u];
        }
        for (auto i = size_t{1u};
             i < _reverse_edge_offsets.size(); ++i) {
            _reverse_edge_offsets[i] +=
                _reverse_edge_offsets[i - 1u];
        }
        _reverse_edge_sources.resize(reverse_edges.size());
        auto cursors = _reverse_edge_offsets;
        for (auto [target, source] : reverse_edges) {
            _reverse_edge_sources[cursors[target]++] = source;
        }
        _facts.resize(_blocks.size(), uint8_t{0u});
        _terminal.resize(_blocks.size(), uint8_t{0u});
        _fact_epochs.resize(_blocks.size(), 0u);
        _active.reserve(_blocks.size());
    }

    void _discover_region(BasicBlock *body,
                          BasicBlock *loop_entry,
                          BasicBlock *merge) noexcept {
        _begin_visit();
        auto enqueue_region = [&](BasicBlock *block,
                                  bool allow_loop_entry) noexcept {
            if (block == nullptr || block == merge ||
                (!allow_loop_entry && block == loop_entry)) {
                return;
            }
            auto iter = _block_ids.find(block);
            if (iter == _block_ids.end()) { return; }
            auto id = iter->second;
            if (_visit_epochs[id] == _visit_epoch) { return; }
            _visit_epochs[id] = _visit_epoch;
            _work.emplace_back(id);
        };
        enqueue_region(body, true);
        while (!_work.empty()) {
            auto id = _work.back();
            _work.pop_back();
            _region.emplace_back(id);
            restructure_cfg_loop_boundary_traverse_structured_successors(
                _blocks[id], [&](BasicBlock *successor) noexcept {
                    enqueue_region(successor, false);
                });
        }
    }

public:
    explicit Impl(FunctionDefinition *definition) noexcept {
        if (definition == nullptr) { return; }
        for (auto *block : definition->basic_blocks()) {
            auto id = _blocks.size();
            _blocks.emplace_back(block);
            _block_ids.emplace(block, id);
        }
        _visit_epochs.resize(_blocks.size(), 0u);
        _work.reserve(_blocks.size());
        _region.reserve(_blocks.size());
    }

    void evaluate_region_only(BasicBlock *body,
                              BasicBlock *loop_entry,
                              BasicBlock *merge) noexcept {
        _discover_region(body, loop_entry, merge);
    }

    void evaluate(BasicBlock *body,
                  BasicBlock *continue_target,
                  BasicBlock *loop_entry,
                  BasicBlock *merge) noexcept {
        _ensure_reverse_graph();
        _discover_region(body, loop_entry, merge);

        auto activate_id = [&](size_t id) noexcept {
            if (_fact_epochs[id] == _visit_epoch) { return; }
            _fact_epochs[id] = _visit_epoch;
            _facts[id] = uint8_t{0u};
            _terminal[id] = uint8_t{0u};
            _active.emplace_back(id);
        };
        for (auto id : _region) { activate_id(id); }
        auto activate_block = [&](BasicBlock *block) noexcept {
            if (auto iter = _block_ids.find(block);
                iter != _block_ids.end()) {
                activate_id(iter->second);
            }
        };
        activate_block(continue_target);
        activate_block(loop_entry);
        activate_block(merge);

        auto *canonical_merge =
            detail::canonical_trivial_branch_chain_target(merge);
        for (auto id : _active) {
            auto *block = _blocks[id];
            auto fact = uint8_t{0u};
            if (block == merge ||
                _canonical_targets[id] == canonical_merge) {
                fact = break_bit;
            } else if (block == continue_target ||
                       block == loop_entry) {
                fact = continue_bit;
            } else if (!block->is_terminated()) {
                fact = invalid_bit;
            } else {
                auto *terminator = block->terminator();
                if (terminator->isa<BreakInst>()) {
                    fact = static_cast<BreakInst *>(terminator)
                                       ->target_block() == merge ?
                               break_bit :
                               invalid_bit;
                } else if (terminator->isa<ContinueInst>()) {
                    auto *target =
                        static_cast<ContinueInst *>(terminator)
                            ->target_block();
                    fact = target == continue_target ||
                                   target == loop_entry ?
                               continue_bit :
                               invalid_bit;
                } else if (terminator->isa<ReturnInst>() ||
                           terminator->isa<UnreachableInst>() ||
                           terminator->isa<RasterDiscardInst>()) {
                    fact = invalid_bit;
                } else if (terminator->isa<LoopInst>() ||
                           terminator->isa<SimpleLoopInst>()) {
                    auto *control_flow_merge =
                        terminator->control_flow_merge();
                    if (control_flow_merge == nullptr ||
                        control_flow_merge->merge_block() ==
                            nullptr) {
                        fact = invalid_bit;
                    }
                }
            }
            if (fact != 0u) {
                _facts[id] = fact;
                _terminal[id] = uint8_t{1u};
                _work.emplace_back(id);
            }
        }
        for (auto cursor = size_t{0u};
             cursor < _work.size(); ++cursor) {
            auto node = _work[cursor];
            auto fact = _facts[node];
            for (auto edge = _reverse_edge_offsets[node];
                 edge < _reverse_edge_offsets[node + 1u];
                 ++edge) {
                ++_edge_visit_count;
                auto predecessor =
                    _reverse_edge_sources[edge];
                if (_fact_epochs[predecessor] !=
                    _visit_epoch) {
                    continue;
                }
                if (_terminal[predecessor] != 0u) { continue; }
                auto combined = static_cast<uint8_t>(
                    _facts[predecessor] | fact);
                if (combined != _facts[predecessor]) {
                    _facts[predecessor] = combined;
                    _work.emplace_back(predecessor);
                }
            }
        }
    }

    [[nodiscard]] bool is_active(
        BasicBlock *target) const noexcept {
        auto iter = _block_ids.find(target);
        return iter != _block_ids.end() &&
               _fact_epochs[iter->second] == _visit_epoch;
    }

    [[nodiscard]] LoopBoundaryTargetKind classify(
        BasicBlock *target) const noexcept {
        auto iter = _block_ids.find(target);
        if (iter == _block_ids.end() ||
            _fact_epochs[iter->second] != _visit_epoch) {
            return LoopBoundaryTargetKind::NONE;
        }
        auto fact = _facts[iter->second];
        if ((fact & invalid_bit) != 0u) {
            return LoopBoundaryTargetKind::NONE;
        }
        switch (fact & (break_bit | continue_bit)) {
            case break_bit:
                return LoopBoundaryTargetKind::BREAK;
            case continue_bit:
                return LoopBoundaryTargetKind::CONTINUE;
            case break_bit | continue_bit:
                return LoopBoundaryTargetKind::MIXED;
            default:
                return LoopBoundaryTargetKind::NONE;
        }
    }

    [[nodiscard]] size_t region_size() const noexcept {
        return _region.size();
    }

    [[nodiscard]] BasicBlock *region_block(
        size_t index) const noexcept {
        return _blocks[_region[index]];
    }

    [[nodiscard]] size_t active_block_count() const noexcept {
        return _active.size();
    }

    [[nodiscard]] size_t edge_visit_count() const noexcept {
        return _edge_visit_count;
    }
};

LoopBoundaryPathDataflow::LoopBoundaryPathDataflow(
    FunctionDefinition *definition) noexcept
    : _impl{luisa::make_unique<Impl>(definition)} {}

LoopBoundaryPathDataflow::~LoopBoundaryPathDataflow() noexcept = default;

LoopBoundaryPathDataflow::LoopBoundaryPathDataflow(
    LoopBoundaryPathDataflow &&) noexcept = default;

LoopBoundaryPathDataflow &
LoopBoundaryPathDataflow::operator=(
    LoopBoundaryPathDataflow &&) noexcept = default;

void LoopBoundaryPathDataflow::evaluate(
    BasicBlock *body,
    BasicBlock *continue_target,
    BasicBlock *loop_entry,
    BasicBlock *merge) noexcept {
    _impl->evaluate(
        body, continue_target, loop_entry, merge);
}

void LoopBoundaryPathDataflow::evaluate_region_only(
    BasicBlock *body,
    BasicBlock *loop_entry,
    BasicBlock *merge) noexcept {
    _impl->evaluate_region_only(
        body, loop_entry, merge);
}

bool LoopBoundaryPathDataflow::is_active(
    BasicBlock *target) const noexcept {
    return _impl->is_active(target);
}

LoopBoundaryTargetKind LoopBoundaryPathDataflow::classify(
    BasicBlock *target) const noexcept {
    return _impl->classify(target);
}

size_t LoopBoundaryPathDataflow::region_size() const noexcept {
    return _impl->region_size();
}

BasicBlock *LoopBoundaryPathDataflow::region_block(
    size_t index) const noexcept {
    return _impl->region_block(index);
}

size_t LoopBoundaryPathDataflow::active_block_count() const noexcept {
    return _impl->active_block_count();
}

size_t LoopBoundaryPathDataflow::edge_visit_count() const noexcept {
    return _impl->edge_visit_count();
}

LoopContinueBatchAnalysis::LoopContinueBatchAnalysis(
    FunctionDefinition *definition,
    const DomTree &dominance) noexcept
    : _impl{luisa::make_unique<Impl>(
          definition, dominance)} {}

LoopContinueBatchAnalysis::~LoopContinueBatchAnalysis() noexcept =
    default;

LoopContinueBatchAnalysis::LoopContinueBatchAnalysis(
    LoopContinueBatchAnalysis &&) noexcept = default;

LoopContinueBatchAnalysis &
LoopContinueBatchAnalysis::operator=(
    LoopContinueBatchAnalysis &&) noexcept = default;

void LoopContinueBatchAnalysis::plan(
    size_t site_index,
    BasicBlock *loop_entry,
    BasicBlock *body,
    BasicBlock *continue_target,
    BasicBlock *merge) noexcept {
    _impl->plan(site_index, loop_entry, body,
                continue_target, merge);
}

size_t LoopContinueBatchAnalysis::rewrite_count()
    const noexcept {
    return _impl->rewrite_count();
}

const LoopContinueRewrite &LoopContinueBatchAnalysis::rewrite(
    size_t index) const noexcept {
    return _impl->rewrite(index);
}

const LoopContinueBatchStats &LoopContinueBatchAnalysis::stats()
    const noexcept {
    return _impl->stats();
}

}// namespace luisa::compute::xir
