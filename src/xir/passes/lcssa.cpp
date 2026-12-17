#include <luisa/xir/passes/lcssa.h>

#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/pass_pipeline.h>

#include "helpers.h"
#include "natural_loop.h"

namespace luisa::compute::xir {

namespace lcssa_detail {

[[nodiscard]] luisa::vector<BasicBlock *> unique_predecessors(BasicBlock *block) noexcept {
    luisa::vector<BasicBlock *> predecessors;
    if (block == nullptr) { return predecessors; }
    block->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
        if (pred != nullptr) { predecessors.emplace_back(pred); }
    });
    return predecessors;
}

[[nodiscard]] bool find_operand_index(Instruction *inst, const Use *use,
                                      size_t &index_out) noexcept {
    for (size_t i = 0u; i < inst->operand_count(); ++i) {
        if (inst->operand_use(i) == use) {
            index_out = i;
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool find_phi_use_block(PhiInst *phi, const Use *use,
                                      size_t &index_out,
                                      BasicBlock *&block_out) noexcept {
    for (size_t i = 0u; i < phi->incoming_count(); ++i) {
        if (phi->incoming_use(i).value == use) {
            index_out = i;
            block_out = phi->incoming(i).block;
            return true;
        }
    }
    return false;
}

// Finds an existing PHI in `block` that already carries `inst` from every
// predecessor (a pre-existing LCSSA PHI). Reusing it keeps the pass strictly
// idempotent and avoids duplicate PHIs on partially canonicalized input.
[[nodiscard]] PhiInst *find_existing_lcssa_phi(
    BasicBlock *block, Instruction *inst) noexcept {
    if (block == nullptr || inst == nullptr) { return nullptr; }
    auto preds = unique_predecessors(block);
    if (preds.empty()) { return nullptr; }
    for (auto *candidate : block->instructions()) {
        if (!candidate->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(candidate);
        if (phi->type() != inst->type() ||
            phi->incoming_count() != preds.size()) {
            continue;
        }
        auto all_inst = true;
        auto blocks_valid = true;
        luisa::unordered_set<BasicBlock *> seen;
        for (auto i = 0u; i < phi->incoming_count(); ++i) {
            auto incoming = phi->incoming(i);
            if (incoming.value != inst) {
                all_inst = false;
                break;
            }
            if (incoming.block == nullptr ||
                !seen.emplace(incoming.block).second) {
                blocks_valid = false;
                break;
            }
        }
        if (!all_inst || !blocks_valid || seen.size() != preds.size()) {
            continue;
        }
        auto covers_preds = true;
        for (auto *pred : preds) {
            if (!seen.contains(pred)) {
                covers_preds = false;
                break;
            }
        }
        if (covers_preds) { return phi; }
    }
    return nullptr;
}

struct UseSite {
    Instruction *user;
    size_t operand_index;
    BasicBlock *use_block;
};

void process_instruction(
    const NaturalLoop &loop, const DomTree &dom,
    Instruction *inst, LCSSAInfo &info) noexcept {
    auto *def_block = inst->parent_block();
    if (def_block == nullptr || inst->type() == nullptr ||
        inst->use_list().empty()) {
        return;
    }

    // Collect reachable uses whose effective use block is outside the loop.
    luisa::vector<UseSite> external_uses;
    for (auto *use : inst->use_list()) {
        auto *user = use->user();
        if (user == nullptr || !user->isa<Instruction>()) { continue; }
        auto *user_inst = static_cast<Instruction *>(user);
        size_t operand_index = 0u;
        BasicBlock *use_block = nullptr;
        if (user_inst->isa<PhiInst>()) {
            if (!find_phi_use_block(static_cast<PhiInst *>(user_inst), use,
                                    operand_index, use_block)) {
                continue;
            }
        } else {
            use_block = user_inst->parent_block();
            if (!find_operand_index(user_inst, use, operand_index)) {
                continue;
            }
        }
        if (use_block == nullptr || !dom.contains(use_block)) {
            continue;// unreachable use sites are outside the transformed domain
        }
        if (loop.contains(use_block)) { continue; }
        external_uses.emplace_back(UseSite{.user = user_inst,
                                           .operand_index = operand_index,
                                           .use_block = use_block});
    }
    if (external_uses.empty()) { return; }

    // Every external use must be dominated by the defining block; otherwise
    // the input is malformed SSA and this instruction is left unchanged.
    for (auto &site : external_uses) {
        if (!dom.dominates(def_block, site.use_block)) { return; }
    }

    // Exit blocks of the loop that are dominated by the defining block.
    luisa::vector<BasicBlock *> exit_blocks;
    for (auto *exit_block : loop.exit_blocks) {
        if (exit_block != nullptr && dom.contains(exit_block) &&
            dom.dominates(def_block, exit_block)) {
            exit_blocks.emplace_back(exit_block);
        }
    }
    if (exit_blocks.empty()) { return; }

    // Plan all value definitions for this instruction: an exit PHI at each
    // dominated exit block plus merge PHIs at the restricted iterated
    // dominance frontier inside the defining block's outside-loop region.
    luisa::unordered_map<BasicBlock *, size_t> def_ids;
    luisa::vector<BasicBlock *> def_blocks;
    luisa::vector<PhiInst *> def_existing_phi;
    luisa::vector<luisa::vector<BasicBlock *>> def_preds;
    auto add_def = [&](BasicBlock *block, PhiInst *existing_phi) noexcept {
        auto id = def_blocks.size();
        def_ids.emplace(block, id);
        def_blocks.emplace_back(block);
        def_existing_phi.emplace_back(existing_phi);
        def_preds.emplace_back(unique_predecessors(block));
    };
    for (auto *exit_block : exit_blocks) {
        add_def(exit_block, find_existing_lcssa_phi(exit_block, inst));
    }
    {
        luisa::vector<BasicBlock *> worklist;
        worklist.reserve(exit_blocks.size());
        for (auto *exit_block : exit_blocks) {
            worklist.emplace_back(exit_block);
        }
        for (size_t index = 0u; index < worklist.size(); ++index) {
            auto *block = worklist[index];
            auto *node = dom.node_or_null(block);
            if (node == nullptr) { continue; }
            for (auto *frontier_node : node->frontiers()) {
                auto *frontier = frontier_node == nullptr ? nullptr :
                                                          frontier_node->block();
                if (frontier == nullptr || !dom.contains(frontier)) { continue; }
                if (loop.contains(frontier) ||
                    !dom.dominates(def_block, frontier)) {
                    continue;
                }
                if (def_ids.contains(frontier)) { continue; }
                add_def(frontier, nullptr);
                worklist.emplace_back(frontier);
            }
        }
    }

    // Compute the nearest definition id reaching each reachable block along
    // the defining block's dominator subtree. Blocks outside def_block's
    // subtree are not dominated by the definition (and loop blocks reset to
    // SIZE_MAX), so walking only the subtree preserves the exact semantics
    // while avoiding a full-function DomTree walk per live-out instruction.
    luisa::unordered_map<BasicBlock *, size_t> block_def;
    struct Frame {
        const DomTreeNode *node;
        size_t inherited;
    };
    luisa::vector<Frame> stack;
    if (auto *def_node = dom.node_or_null(def_block)) {
        stack.emplace_back(Frame{.node = def_node, .inherited = SIZE_MAX});
    }
    while (!stack.empty()) {
        auto frame = stack.back();
        stack.pop_back();
        auto *block = frame.node == nullptr ? nullptr : frame.node->block();
        auto def = frame.inherited;
        if (block != nullptr) {
            if (loop.contains(block)) {
                def = SIZE_MAX;
            } else if (auto iter = def_ids.find(block); iter != def_ids.end()) {
                def = iter->second;
            }
            block_def.emplace(block, def);
        }
        if (frame.node != nullptr) {
            for (auto *child : frame.node->children()) {
                stack.emplace_back(Frame{.node = child, .inherited = def});
            }
        }
    }

    auto has_def_for_pred = [&](BasicBlock *pred) noexcept {
        if (pred == nullptr || loop.contains(pred) || !dom.contains(pred)) {
            return true;
        }
        auto iter = block_def.find(pred);
        return iter != block_def.end() && iter->second != SIZE_MAX;
    };
    for (auto &site : external_uses) {
        if (!has_def_for_pred(site.use_block)) { return; }
    }
    for (auto id = size_t{0u}; id < def_blocks.size(); ++id) {
        for (auto *pred : def_preds[id]) {
            if (!has_def_for_pred(pred)) { return; }
        }
    }

    // All checks passed; materialize the planned PHIs.
    luisa::vector<Value *> def_values(def_blocks.size(), nullptr);
    XIRBuilder builder;
    for (auto id = size_t{0u}; id < def_blocks.size(); ++id) {
        if (def_existing_phi[id] != nullptr) {
            def_values[id] = def_existing_phi[id];
            continue;
        }
        auto *block = def_blocks[id];
        builder.set_insertion_point(block->instructions().head_sentinel());
        auto *phi = builder.phi(inst->type());
        def_values[id] = phi;
        ++info.inserted_phi_count;
    }
    for (auto id = size_t{0u}; id < def_blocks.size(); ++id) {
        if (def_existing_phi[id] != nullptr) { continue; }
        auto *phi = static_cast<PhiInst *>(def_values[id]);
        for (auto *pred : def_preds[id]) {
            Value *value = inst;
            if (pred != nullptr && !loop.contains(pred) && dom.contains(pred)) {
                auto iter = block_def.find(pred);
                if (iter != block_def.end() && iter->second != SIZE_MAX) {
                    value = def_values[iter->second];
                }
            }
            phi->add_incoming(value, pred);
        }
    }

    // Rewrite all external uses (including outside-loop edges of a reused
    // LCSSA PHI) to the value available at their effective use block.
    for (auto &site : external_uses) {
        auto iter = block_def.find(site.use_block);
        if (iter == block_def.end() || iter->second == SIZE_MAX) { continue; }
        auto *new_value = def_values[iter->second];
        if (new_value == nullptr || new_value == inst) { continue; }
        if (site.user->operand(site.operand_index) == inst) {
            site.user->set_operand(site.operand_index, new_value);
            ++info.rewritten_use_count;
        }
    }
}

[[nodiscard]] LCSSAInfo run_on_definition(FunctionDefinition *def) noexcept {
    LCSSAInfo info;
    if (def == nullptr || def->body_block() == nullptr) { return info; }
    if (contains_structured_control_flow(def) ||
        function_has_coro_ops(def)) {
        return info;
    }
    if (!function_may_have_loops(def)) { return info; }
    auto dom = compute_dom_tree(def);
    if (dom.root() == nullptr) { return info; }
    auto loops = discover_natural_loops(def, dom);
    // discover_natural_loops returns loops inner-to-outer. Outer rounds catch
    // LCSSA PHIs that were inserted into blocks owned by another loop (for
    // example a sibling loop that exits into a smaller downstream loop).
    for (auto round = size_t{0u}; round <= loops.size(); ++round) {
        auto before = info.inserted_phi_count + info.rewritten_use_count;
        for (auto &loop : loops) {
            if (loop.header == nullptr || loop.exit_blocks.empty()) { continue; }
            auto process_block = [&](BasicBlock *block) noexcept {
                if (block == nullptr) { return; }
                for (auto *inst : block->instructions()) {
                    if (inst == nullptr) { continue; }
                    process_instruction(loop, dom, inst, info);
                }
            };
            process_block(loop.header);
            for (auto *block : loop.body_blocks) { process_block(block); }
        }
        if (info.inserted_phi_count + info.rewritten_use_count == before) {
            break;
        }
    }
    return info;
}

}// namespace lcssa_detail

LCSSAInfo lcssa_pass_run_on_function(Function *function) noexcept {
    if (function == nullptr) { return {}; }
    return lcssa_detail::run_on_definition(function->definition());
}

LCSSAInfo lcssa_pass_run_on_module(Module *module, PassReport *report) noexcept {
    LCSSAInfo info;
    if (module != nullptr) {
        for (auto *function : module->function_list()) {
            if (function == nullptr) { continue; }
            auto function_info = lcssa_pass_run_on_function(function);
            info.inserted_phi_count += function_info.inserted_phi_count;
            info.rewritten_use_count += function_info.rewritten_use_count;
        }
    }
    if (report != nullptr) {
        report->set("inserted_phi", info.inserted_phi_count);
        report->set("rewritten_use", info.rewritten_use_count);
    }
    return info;
}

bool is_function_in_lcssa_form(FunctionDefinition *def) noexcept {
    if (def == nullptr) { return false; }
    if (contains_structured_control_flow(def)) { return false; }
    if (def->body_block() == nullptr) { return true; }
    auto dom = compute_dom_tree(def);
    if (dom.root() == nullptr) { return true; }
    auto loops = discover_natural_loops(def, dom);
    for (auto &loop : loops) {
        if (loop.header == nullptr || loop.exit_blocks.empty()) { continue; }
        for (auto *block : def->basic_blocks()) {
            if (block == nullptr || !loop.contains(block)) { continue; }
            for (auto *inst : block->instructions()) {
                if (inst == nullptr || inst->type() == nullptr ||
                    inst->use_list().empty()) {
                    continue;
                }
                for (auto *use : inst->use_list()) {
                    auto *user = use->user();
                    if (user == nullptr || !user->isa<Instruction>()) { continue; }
                    auto *user_inst = static_cast<Instruction *>(user);
                    BasicBlock *use_block = nullptr;
                    if (user_inst->isa<PhiInst>()) {
                        size_t index = 0u;
                        if (!lcssa_detail::find_phi_use_block(static_cast<PhiInst *>(user_inst),
                                                              use, index, use_block)) {
                            continue;
                        }
                    } else {
                        use_block = user_inst->parent_block();
                    }
                    if (use_block == nullptr || !dom.contains(use_block)) {
                        continue;
                    }
                    if (!loop.contains(use_block)) { return false; }
                }
            }
        }
    }
    return true;
}

}// namespace luisa::compute::xir
