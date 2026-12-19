#include <luisa/ast/type_registry.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/vector.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/function.h>
#include <luisa/xir/module.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/if.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/reg2mem.h>
#include <luisa/xir/passes/early_return_elimination.h>
#include <luisa/xir/passes/pass_pipeline.h>

namespace luisa::compute::xir {

namespace detail {

[[nodiscard]] static ReturnInst *find_final_return_instruction(FunctionDefinition *def) noexcept {
    luisa::unordered_set<BasicBlock *> visited;
    for (auto block = def->body_block();;) {
        if (block == nullptr || !visited.emplace(block).second) { return nullptr; }
        auto terminator = block->terminator();
        if (terminator->isa<ReturnInst>()) { return static_cast<ReturnInst *>(terminator); }
        auto control_merge = terminator->control_flow_merge();
        if (control_merge == nullptr || control_merge->merge_block() == nullptr) { return nullptr; }
        block = control_merge->merge_block();
    }
}

[[nodiscard]] static luisa::vector<BasicBlock *> build_full_merge_chain(FunctionDefinition *def) noexcept {
    luisa::vector<BasicBlock *> chain;
    luisa::unordered_set<BasicBlock *> visited;
    for (auto block = def->body_block();;) {
        if (block == nullptr || !visited.emplace(block).second) {
            chain.clear();
            break;
        }
        chain.emplace_back(block);
        auto term = block->terminator();
        if (term->isa<ReturnInst>()) { break; }
        auto cfm = term->control_flow_merge();
        if (cfm == nullptr || cfm->merge_block() == nullptr) { break; }
        block = cfm->merge_block();
    }
    return chain;
}

// Resolve the nearest enclosing merge-chain block for EVERY early return in one
// reverse sweep over the chain.
//
// The per-return predicate is: scanning i from |chain|-1 down to 1, take the
// first chain[i] such that chain[i-1] reaches the early-return block without
// crossing chain[i] (chain[i-1] itself counts), else the last chain element.
// The sweep below visits the same i in the same order and, for each i, explores
// the identical "reachable from chain[i-1] while avoiding chain[i]" region
// exactly once. Every still-unresolved early return inside that region gets
// chain[i], which is precisely what the per-return predicate would have decided.
// Work therefore drops from O(returns * |chain| * (V + E)) to O(|chain| * (V + E))
// over pairwise-disjoint segments, i.e. O(V + E) on structured input.
[[nodiscard]] static luisa::vector<BasicBlock *> find_merge_targets(
    const luisa::vector<BasicBlock *> &early_return_blocks,
    const luisa::vector<BasicBlock *> &chain) noexcept {
    luisa::vector<BasicBlock *> targets(early_return_blocks.size(), nullptr);
    auto n = chain.size();
    if (n == 0u) { return targets; }
    // Unresolved early-return blocks grouped by their block, so one region walk
    // resolves all of them at once.
    luisa::unordered_map<BasicBlock *, luisa::vector<size_t>> unresolved;
    auto unresolved_count = size_t{0u};
    for (auto i = size_t{0u}; i < early_return_blocks.size(); ++i) {
        if (auto *block = early_return_blocks[i]; block != nullptr) {
            unresolved[block].emplace_back(i);
            ++unresolved_count;
        }
    }
    luisa::unordered_set<BasicBlock *> visited;
    luisa::vector<BasicBlock *> work;
    for (auto i = n - 1u; i > 0u && unresolved_count != 0u; --i) {
        auto *container = chain[i - 1u];
        auto *candidate = chain[i];
        if (container == nullptr || candidate == nullptr) { continue; }
        visited.clear();
        work.clear();
        visited.emplace(container);
        work.emplace_back(container);
        while (!work.empty() && unresolved_count != 0u) {
            auto *block = work.back();
            work.pop_back();
            if (auto iter = unresolved.find(block);
                iter != unresolved.end()) {
                for (auto index : iter->second) {
                    targets[index] = candidate;
                }
                unresolved_count -= iter->second.size();
                unresolved.erase(iter);
            }
            block->traverse_successors(false, [&](BasicBlock *successor) noexcept {
                if (successor == nullptr || successor == candidate) { return; }
                if (visited.emplace(successor).second) {
                    work.emplace_back(successor);
                }
            });
        }
    }
    if (unresolved_count != 0u) {
        auto *fallback = chain.back();
        for (auto &entry : unresolved) {
            for (auto index : entry.second) {
                targets[index] = fallback;
            }
        }
    }
    return targets;
}

[[nodiscard]] static bool is_already_conditionalized(BasicBlock *block, AllocaInst *not_returned_flag) noexcept {
    auto term = block->terminator();
    if (!term->isa<IfInst>()) { return false; }
    auto if_inst = static_cast<IfInst *>(term);
    auto cond = if_inst->condition();
    if (cond == nullptr || !cond->isa<LoadInst>()) { return false; }
    return static_cast<LoadInst *>(cond)->variable() == not_returned_flag;
}

static void replace_early_return_phi_predecessor(BasicBlock *successor,
                                                 BasicBlock *old_predecessor,
                                                 BasicBlock *new_predecessor) noexcept {
    if (successor == nullptr || old_predecessor == new_predecessor) { return; }
    for (auto *inst : successor->instructions()) {
        if (!inst->isa<PhiInst>()) { continue; }
        auto *phi = static_cast<PhiInst *>(inst);
        for (size_t i = 0u; i < phi->incoming_count(); ++i) {
            auto incoming = phi->incoming(i);
            if (incoming.block == old_predecessor) {
                phi->set_incoming(i, incoming.value, new_predecessor);
            }
        }
    }
}

static void add_undef_phi_predecessor(BasicBlock *successor,
                                      BasicBlock *new_predecessor,
                                      Module *module) noexcept {
    if (successor == nullptr || new_predecessor == nullptr || module == nullptr) { return; }
    for (auto *inst : successor->instructions()) {
        if (!inst->isa<PhiInst>()) { continue; }
        auto *phi = static_cast<PhiInst *>(inst);
        auto already_present = false;
        for (size_t i = 0u; i < phi->incoming_count(); ++i) {
            already_present |= phi->incoming(i).block == new_predecessor;
        }
        if (!already_present) {
            // The false wrapper edge is taken only after an early return. Code
            // consuming this PHI remains guarded by not_returned_flag, so undef
            // is the only semantically observable-free incoming value.
            phi->add_incoming(module->create_undefined(phi->type()), new_predecessor);
        }
    }
}

static BasicBlock *conditionalize_block(BasicBlock *block, AllocaInst *not_returned_flag,
                                        FunctionDefinition *def) noexcept {
    if (is_already_conditionalized(block, not_returned_flag)) {
        auto if_inst = static_cast<IfInst *>(block->terminator());
        return if_inst->merge_block();
    }

    auto &insts = block->instructions();
    auto head = insts.head_sentinel();
    auto term = block->terminator();

    auto cfm = term->control_flow_merge();
    auto next_merge = cfm ? cfm->merge_block() : nullptr;
    luisa::vector<BasicBlock *> old_successors;
    block->traverse_successors(false, [&](BasicBlock *successor) noexcept {
        old_successors.emplace_back(successor);
    });

    luisa::vector<ManagedPtr<Instruction>> non_terms;
    Instruction *insert_after_phi = head;
    for (auto inst = head->next(); inst != term;) {
        auto next = inst->next();
        if (inst->isa<PhiInst>()) {
            insert_after_phi = inst;
            inst = next;
            continue;
        }
        non_terms.emplace_back(inst->remove_self());
        inst = next;
    }
    auto managed_term = term->remove_self();

    auto t_new = def->create_basic_block();
    auto f_new = def->create_basic_block();

    auto t_new_tail = t_new->instructions().tail_sentinel();
    for (auto &inst : non_terms) {
        t_new_tail->insert_before_self(std::move(inst));
    }

    XIRBuilder b;
    BasicBlock *merge_new = nullptr;
    if (next_merge != nullptr) {
        t_new->instructions().tail_sentinel()->insert_before_self(std::move(managed_term));
        for (auto *successor : old_successors) {
            replace_early_return_phi_predecessor(successor, block, t_new);
        }

        b.set_insertion_point(f_new);
        b.br(next_merge);
        add_undef_phi_predecessor(next_merge, f_new, def->parent_module());

        merge_new = next_merge;
    } else {
        merge_new = def->create_basic_block();

        b.set_insertion_point(t_new);
        b.br(merge_new);

        b.set_insertion_point(f_new);
        b.br(merge_new);

        merge_new->instructions().tail_sentinel()->insert_before_self(std::move(managed_term));
        for (auto *successor : old_successors) {
            replace_early_return_phi_predecessor(successor, block, merge_new);
        }
    }

    b.set_insertion_point(insert_after_phi);
    auto load_flag = b.load(Type::of<bool>(), not_returned_flag);
    auto if_inst = b.if_(load_flag);
    if_inst->set_true_target(t_new);
    if_inst->set_false_target(f_new);
    if_inst->set_merge_block(merge_new);

    return merge_new;
}

static void handle_final_return_block(BasicBlock *final_return_block, AllocaInst *not_returned_flag,
                                      AllocaInst *return_value_slot, FunctionDefinition *def) noexcept {
    auto merge_new = conditionalize_block(final_return_block, not_returned_flag, def);

    if (return_value_slot == nullptr) { return; }

    auto if_inst = static_cast<IfInst *>(final_return_block->terminator());
    auto t_new = if_inst->true_block();

    auto t_new_term = t_new->terminator();
    auto ret_type = return_value_slot->type();

    auto merge_new_term = merge_new->terminator();
    LUISA_ASSERT(merge_new_term->isa<ReturnInst>(), "Expected ReturnInst in merge_new block.");
    auto orig_return = static_cast<ReturnInst *>(merge_new_term);
    auto orig_val = orig_return->return_value();

    XIRBuilder b;
    b.set_insertion_point(t_new_term->prev());
    b.store(return_value_slot, orig_val);

    b.set_insertion_point(merge_new->instructions().head_sentinel());
    auto loaded = b.load(ret_type, return_value_slot);

    orig_return->set_return_value(loaded);
}

static void eliminate_early_return(ReturnInst *return_inst, AllocaInst *not_returned_flag,
                                   AllocaInst *return_value_slot, BasicBlock *merge_target,
                                   Module *module) noexcept {
    auto parent = return_inst->parent_block();
    auto bool_type = Type::of<bool>();
    auto const_false = module->create_constant_zero(bool_type);

    XIRBuilder b;
    b.set_insertion_point(parent);
    if (return_value_slot != nullptr) {
        auto val = return_inst->return_value();
        if (val != nullptr) { b.store(return_value_slot, val); }
    }
    b.store(not_returned_flag, const_false);
    auto *replacement_branch = b.br(merge_target);
    for (auto *metadata : return_inst->metadata_list()) {
        replacement_branch->metadata_list().push_front(metadata->clone());
    }
    // The ReturnInst had no CFG successor. Replacing it with an explicit edge
    // makes `parent` a new predecessor of the selected merge. Values produced
    // by merge Phis are guarded by not_returned_flag on this path, so an undef
    // incoming is both structurally required and semantically unobservable.
    add_undef_phi_predecessor(merge_target, parent, module);
    return_inst->remove_self();
}

static void repair_cross_block_addresses(FunctionDefinition *def) noexcept {
    auto dom = compute_dom_tree(def, {.compute_dominance_frontiers = false});
    luisa::vector<std::pair<GEPInst *, Use *>> repairs;
    def->traverse_instructions([&](Instruction *inst) noexcept {
        if (!inst->isa<GEPInst>()) { return; }
        for (auto use : inst->use_list()) {
            auto user = use->user();
            if (user == nullptr || !user->isa<Instruction>()) { continue; }
            auto block = static_cast<Instruction *>(user)->parent_block();
            if (dom.contains(block) && !dom.dominates(inst->parent_block(), block)) {
                repairs.emplace_back(static_cast<GEPInst *>(inst), use);
            }
        }
    });
    // Pointers are not register values and cannot be spilled. Recompute the
    // address at the use and let the ordinary repair handle any moved indices.
    XIRBuilder b;
    auto rematerialize = [&](auto &&self, GEPInst *gep, BasicBlock *block) noexcept -> Value * {
        if (dom.dominates(gep->parent_block(), block)) { return gep; }
        auto base = gep->base();
        if (base->isa<GEPInst>()) { base = self(self, static_cast<GEPInst *>(base), block); }
        luisa::vector<Value *> indices;
        indices.reserve(gep->index_count());
        for (auto i = 0u; i < gep->index_count(); ++i) { indices.emplace_back(gep->index(i)); }
        return b.gep(gep->type(), base, indices);
    };
    for (auto [gep, use] : repairs) {
        auto user = static_cast<Instruction *>(use->user());
        b.set_insertion_point(user->prev());
        User::set_operand_use_value(use, rematerialize(rematerialize, gep, user->parent_block()));
    }
    // Rematerialization can expose a new direct use of a conditionally
    // allocated base. Move only the storage, leaving stores under their guard.
    luisa::vector<AllocaInst *> hoist;
    def->traverse_instructions([&](Instruction *inst) noexcept {
        if (!inst->isa<AllocaInst>()) { return; }
        for (auto use : inst->use_list()) {
            auto user = use->user();
            if (user == nullptr || !user->isa<Instruction>()) { continue; }
            auto block = static_cast<Instruction *>(user)->parent_block();
            if (dom.contains(block) && !dom.dominates(inst->parent_block(), block)) {
                hoist.emplace_back(static_cast<AllocaInst *>(inst));
                break;
            }
        }
    });
    auto entry = def->body_block()->instructions().front();
    for (auto alloca : hoist) { entry->insert_before_self(alloca->remove_self()); }
}

static void eliminate_early_return_in_function(Function *function, EarlyReturnEliminationInfo &info) noexcept {
    if (auto def = function == nullptr ? nullptr : function->definition()) {
        if (def->body_block() == nullptr) { return; }
        luisa::vector<ReturnInst *> early_returns;
        auto final_return = find_final_return_instruction(def);
        def->traverse_basic_blocks([&](BasicBlock *block) noexcept {
            if (auto terminator = block->terminator(); terminator != final_return && terminator->isa<ReturnInst>()) {
                early_returns.emplace_back(static_cast<ReturnInst *>(terminator));
            }
        });
        if (final_return == nullptr) { return; }
        if (!early_returns.empty()) {
            XIRBuilder b;
            b.set_insertion_point(def->body_block()->instructions().head_sentinel());
            auto bool_type = Type::of<bool>();
            auto not_returned_flag = b.alloca_local(bool_type);
            not_returned_flag->add_comment("early return flag");
            auto const_true = function->parent_module()->create_constant_one(bool_type);
            b.set_insertion_point(def->body_block()->terminator()->prev());
            auto store_inst = b.store(not_returned_flag, const_true);
            store_inst->add_comment("initialize early return flag");

            auto chain = build_full_merge_chain(def);

            luisa::vector<std::pair<ReturnInst *, BasicBlock *>> return_targets;
            return_targets.reserve(early_returns.size());
            luisa::vector<BasicBlock *> early_return_blocks;
            early_return_blocks.reserve(early_returns.size());
            for (auto r : early_returns) {
                early_return_blocks.emplace_back(r->parent_block());
            }
            auto merge_targets = find_merge_targets(early_return_blocks, chain);
            for (auto i = size_t{0u}; i < early_returns.size(); ++i) {
                return_targets.emplace_back(
                    early_returns[i], merge_targets[i]);
            }

            // Conditionalizing a chain block also conditionalizes every later
            // chain block: each early return marks the suffix from its own merge
            // target to the end. The union of suffixes is therefore the single
            // suffix starting at the smallest index, so one O(|chain| + R) pass
            // replaces the O(R * |chain|) per-return marking.
            luisa::unordered_map<BasicBlock *, size_t> chain_index;
            chain_index.reserve(chain.size());
            for (auto i = size_t{0u}; i < chain.size(); ++i) {
                chain_index.emplace(chain[i], i);
            }
            auto first_conditionalized = chain.size();
            for (auto &[r, merge_target] : return_targets) {
                static_cast<void>(r);
                auto iter = chain_index.find(merge_target);
                // A miss keeps the historical index 0: the whole chain is
                // conditionalized, which is the safe over-approximation.
                auto index = iter == chain_index.end() ?
                                 size_t{0u} :
                                 iter->second;
                if (index < first_conditionalized) {
                    first_conditionalized = index;
                }
            }
            luisa::unordered_set<BasicBlock *> conditionalized;
            for (auto i = first_conditionalized; i < chain.size(); ++i) {
                conditionalized.emplace(chain[i]);
            }

            auto ret_type = function->type();
            AllocaInst *return_value_slot = nullptr;
            if (ret_type != nullptr) {
                b.set_insertion_point(def->body_block()->instructions().head_sentinel());
                return_value_slot = b.alloca_local(ret_type);
                return_value_slot->add_comment("early return value slot");
            }

            auto final_return_block = final_return->parent_block();
            for (auto block : chain) {
                if (!conditionalized.contains(block)) { continue; }
                if (block == final_return_block) {
                    handle_final_return_block(block, not_returned_flag, return_value_slot, def);
                } else {
                    conditionalize_block(block, not_returned_flag, def);
                }
            }

            for (auto &[r, merge_target] : return_targets) {
                eliminate_early_return(r, not_returned_flag, return_value_slot, merge_target,
                                       function->parent_module());
            }
            // Conditionalizing merge chains moves their original computations
            // into the flag-true arm and adds a bypass edge for early exits.
            // Any rvalue consumed below that split no longer has a dominating
            // definition. Repair those uses immediately, while the CFG is still
            // structured, instead of handing invalid SSA to destructure_cfg.
            repair_cross_block_addresses(def);
            static_cast<void>(
                reg2mem_pass_repair_cross_block_rvalue_uses_on_function(function));
        }
        info.removed_return_count += early_returns.size();
    }
}

}// namespace detail

EarlyReturnEliminationInfo early_return_elimination_pass_run_on_function(Function *function) noexcept {
    EarlyReturnEliminationInfo info;
    detail::eliminate_early_return_in_function(function, info);
    return info;
}

EarlyReturnEliminationInfo early_return_elimination_pass_run_on_module(Module *module, PassReport *report) noexcept {
    EarlyReturnEliminationInfo info;
    if (module != nullptr) {
        for (auto f : module->function_list()) {
            detail::eliminate_early_return_in_function(f, info);
        }
    }
    if (report != nullptr) {
        report->set("removed_return", info.removed_return_count);
    }
    return info;
}

}// namespace luisa::compute::xir
