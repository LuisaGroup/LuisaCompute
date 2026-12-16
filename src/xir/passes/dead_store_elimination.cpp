#include <utility>

#include <luisa/core/logging.h>
#include <luisa/xir/function.h>
#include <luisa/xir/module.h>
#include <luisa/xir/builder.h>
#include <luisa/ast/type.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/raster_discard.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/passes/alias_analysis.h>
#include <luisa/xir/passes/dead_store_elimination.h>
#include <luisa/xir/passes/memory_ssa.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/post_dom_tree.h>

#include "helpers.h"
#include "memory_ssa_internal.h"

namespace luisa::compute::xir {

namespace detail {

using LastStoreMap = luisa::unordered_map<AllocaInst *, luisa::vector<std::pair<Value *, StoreInst *>>>;

// Erase all tracked stores whose pointer traces to the given base alloca.
static void erase_stores_with_base_alloca(
    LastStoreMap &last_store,
    AllocaInst *base) noexcept {
    last_store.erase(base);
}

// Process a single block for dead stores. Mutates last_store in place.
// Returns dead stores found in this block alone.
static luisa::vector<StoreInst *> process_block_dse(
    BasicBlock *block,
    LastStoreMap &last_store) noexcept {

    luisa::vector<StoreInst *> dead_stores;

    for (auto inst : block->instructions()) {
        switch (inst->derived_instruction_tag()) {
            case DerivedInstructionTag::STORE: {
                auto store = static_cast<StoreInst *>(inst);
                auto ptr = store->variable();
                auto *base = trace_pointer_base_local_alloca_inst(ptr);
                if (!base) break;

                auto &entries = last_store[base];
                StoreInst *prev_store = nullptr;
                auto updated = false;
                for (auto &[tracked_ptr, tracked_store] : entries) {
                    if (tracked_ptr == ptr) {
                        prev_store = tracked_store;
                        tracked_store = store;
                        updated = true;
                        break;
                    }
                }
                // The newer store proves the previous value dead, but it is
                // not a unique replacement owner for instruction-local
                // metadata: several annotated stores may be overwritten by
                // the same write, and merging their metadata can itself be
                // verifier-invalid. Retain annotated stores conservatively.
                if (prev_store != nullptr &&
                    prev_store->metadata_list().empty()) {
                    dead_stores.push_back(prev_store);
                }
                if (!updated) {
                    entries.emplace_back(ptr, store);
                }
                break;
            }
            case DerivedInstructionTag::LOAD: {
                auto load = static_cast<LoadInst *>(inst);
                if (auto base = trace_pointer_base_local_alloca_inst(load->variable())) {
                    erase_stores_with_base_alloca(last_store, base);
                }
                break;
            }
            case DerivedInstructionTag::GEP: {
                break;
            }
            default: {
                for (auto op_use : inst->operand_uses()) {
                    if (auto base = trace_pointer_base_local_alloca_inst(op_use->value())) {
                        erase_stores_with_base_alloca(last_store, base);
                    }
                }
                break;
            }
        }
    }

    return dead_stores;
}

// Run intra-block DSE on each block independently.
static size_t run_intra_block_dse(FunctionDefinition *function) noexcept {
    size_t count = 0u;
    function->traverse_basic_blocks([&](BasicBlock *block) noexcept {
        LastStoreMap last_store;
        auto dead = process_block_dse(block, last_store);
        for (auto store : dead) {
            store->remove_self();
            count++;
        }
    });
    return count;
}

// Run cross-block DSE along straight-line chains (single-successor, single-predecessor).
// Carries the last_store map forward across blocks in a chain.
static size_t run_straight_line_dse(FunctionDefinition *function) noexcept {
    size_t count = 0u;
    luisa::unordered_set<BasicBlock *> visited;
    function->traverse_basic_blocks(BasicBlockTraversalOrder::REVERSE_POST_ORDER, [&](BasicBlock *block) noexcept {
        if (visited.contains(block)) return;
        LastStoreMap last_store;
        luisa::vector<StoreInst *> dead_stores;
        BasicBlock *current = block;
        while (visited.emplace(current).second) {
            auto block_dead = process_block_dse(current, last_store);
            dead_stores.insert(dead_stores.end(), block_dead.begin(), block_dead.end());
            BasicBlock *next = nullptr;
            size_t successor_count = 0;
            current->traverse_successors(true, [&](BasicBlock *succ) noexcept {
                successor_count++;
                next = succ;
            });
            if (successor_count != 1) break;
            size_t pred_count = 0;
            next->traverse_predecessors(false, [&](BasicBlock *) noexcept { pred_count++; });
            if (pred_count != 1) break;
            current = next;
        }
        for (auto store : dead_stores) {
            store->remove_self();
            count++;
        }
    });
    return count;
}

// ---------------------------------------------------------------------------
// MemorySSA + PostDomTree cross-block DSE and dead end-of-function LOCAL stores
// ---------------------------------------------------------------------------

[[nodiscard]] static bool has_intervening_dse_blocker(
    Instruction *s1, Instruction *s2, MemoryPartition partition,
    const FunctionAttrsAnalysis *attrs) noexcept {
    auto *b1 = s1->parent_block();
    auto *b2 = s2->parent_block();
    if (b1 == nullptr || b2 == nullptr) { return true; }
    auto blocked_by_inst = [&](Instruction *inst) noexcept -> bool {
        if (inst == nullptr || inst == s1 || inst == s2) { return false; }
        if (inst->isa<AtomicInst>()) { return true; }
        if (inst->isa<CallInst>()) {
            auto *call = static_cast<CallInst *>(inst);
            if (memory_ssa_call_may_write_aliasing(s1, call, attrs)) {
                return true;
            }
            if (memory_ssa_call_may_read_aliasing(s1, call, attrs)) {
                return true;
            }
            return false;
        }
        if (memory_ssa_is_partition_clobber_all(inst, partition, attrs)) { return true; }
        if (inst->is_terminator()) {
            return !(inst->isa<BranchInst>() ||
                     inst->isa<ConditionalBranchInst>() ||
                     inst->isa<IndexedBranchInst>());
        }
        auto mem = get_memory_info(inst, attrs);
        if (mem.is_pure()) { return false; }
        if (mem.scope == MemoryScope::NONE) { return true; }
        return alias_analysis_query(s1, inst) != AliasResult::NoAlias;
    };
    auto scan_range = [&](BasicBlock *bb, Instruction *start_after,
                          Instruction *stop_before, size_t &scanned) noexcept -> bool {
        auto in_range = start_after == nullptr;
        for (auto *inst : bb->instructions()) {
            if (stop_before != nullptr && inst == stop_before) { break; }
            if (start_after != nullptr && inst == start_after) {
                in_range = true;
                continue;
            }
            if (!in_range) { continue; }
            if (++scanned > 4096u) { return true; }
            if (blocked_by_inst(inst)) { return true; }
        }
        return false;
    };
    if (b1 == b2) {
        size_t scanned = 0u;
        return scan_range(b1, s1, s2, scanned);
    }
    if (!b1->is_terminated()) { return true; }
    size_t scanned = 0u;
    if (scan_range(b1, s1, nullptr, scanned)) { return true; }
    luisa::vector<BasicBlock *> worklist;
    b1->traverse_successors(false, [&](BasicBlock *succ) noexcept {
        worklist.emplace_back(succ);
    });
    luisa::unordered_set<BasicBlock *> visited;
    visited.emplace(b1);
    size_t visited_count = 0u;
    while (!worklist.empty()) {
        auto *bb = worklist.back();
        worklist.pop_back();
        if (visited_count++ > 256u) { return true; }
        if (bb == b1) { return true; }
        if (bb == b2) {
            if (scan_range(b2, nullptr, s2, scanned)) { return true; }
            continue;
        }
        if (!visited.emplace(bb).second) { continue; }
        if (!bb->is_terminated()) { return true; }
        if (scan_range(bb, nullptr, nullptr, scanned)) { return true; }
        bb->traverse_successors(false, [&](BasicBlock *succ) noexcept {
            worklist.emplace_back(succ);
        });
    }
    return false;
}

struct DSEWriteCandidate {
    Instruction *inst;
    BasicBlock *block;
    MemoryPartition partition;
    size_t position;
};

[[nodiscard]] static bool pointer_is_non_escaping_local(AllocaInst *alloca) noexcept {
    if (alloca == nullptr || !alloca->is_local()) { return false; }
    luisa::vector<Value *> worklist;
    worklist.emplace_back(alloca);
    luisa::unordered_set<const Value *> visited;
    while (!worklist.empty()) {
        auto *ptr = worklist.back();
        worklist.pop_back();
        if (!visited.emplace(ptr).second) { continue; }
        for (auto &&use : ptr->use_list()) {
            auto *user = use->user();
            if (user == nullptr || !user->isa<Instruction>()) { return false; }
            auto *inst = static_cast<Instruction *>(user);
            if (inst->isa<LoadInst>()) {
                auto *load = static_cast<LoadInst *>(inst);
                if (load->variable() != ptr) { return false; }
            } else if (inst->isa<StoreInst>()) {
                auto *store = static_cast<StoreInst *>(inst);
                if (store->variable() != ptr ||
                    use != store->operand_use(StoreInst::operand_index_variable)) {
                    return false;
                }
            } else if (inst->isa<GEPInst>()) {
                auto *gep = static_cast<GEPInst *>(inst);
                if (gep->base() != ptr ||
                    use != gep->operand_use(GEPInst::operand_index_base)) {
                    return false;
                }
                worklist.emplace_back(gep);
            } else if (inst->isa<AtomicInst>()) {
                auto *atomic = static_cast<AtomicInst *>(inst);
                if (atomic->base() != ptr || use != atomic->base_use()) {
                    return false;
                }
            } else {
                // Calls, phis, stored pointers, returns, etc. escape.
                return false;
            }
        }
    }
    return true;
}

[[nodiscard]] static bool local_store_is_dead_at_exit(
    StoreInst *store, const FunctionAttrsAnalysis *attrs) noexcept {
    auto *b1 = store->parent_block();
    if (b1 == nullptr || !b1->is_terminated()) { return false; }
    auto is_kill = [&](Instruction *inst) noexcept -> bool {
        if (inst == store) { return false; }
        MemoryPartition partition{};
        if (!memory_ssa_is_forwardable_write(inst, partition) ||
            partition != MemoryPartition::LOCAL) {
            return false;
        }
        if (alias_analysis_query(store, inst) != AliasResult::MustAlias) {
            return false;
        }
        return memory_ssa_write_covers(inst, store);
    };
    auto is_observer = [&](Instruction *inst) noexcept -> bool {
        if (inst == store) { return false; }
        if (inst->isa<RasterDiscardInst>()) { return true; }
        if (inst->isa<CallInst>()) {
            auto *call = static_cast<CallInst *>(inst);
            return memory_ssa_call_may_read_aliasing(store, call, attrs) ||
                   memory_ssa_call_may_write_aliasing(store, call, attrs);
        }
        if (memory_ssa_is_partition_clobber_all(
                inst, MemoryPartition::LOCAL, attrs)) {
            return true;
        }
        auto mem = get_memory_info(inst, attrs);
        if (inst->isa<AtomicInst>()) {
            return alias_analysis_query(store, inst) != AliasResult::NoAlias;
        }
        if (mem.reads_memory()) {
            if (mem.scope == MemoryScope::NONE) { return true; }
            if (alias_analysis_query(store, inst) != AliasResult::NoAlias) {
                return true;
            }
        }
        return false;
    };
    // Returns 1 when the stored value is observed, 0 when overwritten before
    // any observer, -1 when the path continues to the block's successors.
    auto process_block = [&](BasicBlock *bb, bool first_block) noexcept -> int {
        auto in_range = !first_block;
        for (auto *inst : bb->instructions()) {
            if (first_block && inst == store) {
                in_range = true;
                continue;
            }
            if (!in_range) { continue; }
            if (is_observer(inst)) { return 1; }
            if (is_kill(inst)) { return 0; }
        }
        return -1;
    };
    luisa::unordered_set<BasicBlock *> visited;
    luisa::vector<BasicBlock *> worklist;
    visited.emplace(b1);
    auto result = process_block(b1, true);
    if (result == 1) { return false; }
    if (result == -1) {
        b1->traverse_successors(false, [&](BasicBlock *succ) noexcept {
            worklist.emplace_back(succ);
        });
    }
    while (!worklist.empty()) {
        auto *bb = worklist.back();
        worklist.pop_back();
        if (!visited.emplace(bb).second) {
            // Reaching a cycle without a proven overwrite cannot establish a
            // path to a function exit; stay conservative.
            return false;
        }
        if (!bb->is_terminated()) { return false; }
        auto block_result = process_block(bb, false);
        if (block_result == 1) { return false; }
        if (block_result == -1) {
            bb->traverse_successors(false, [&](BasicBlock *succ) noexcept {
                worklist.emplace_back(succ);
            });
        }
    }
    return true;
}

static size_t run_memory_ssa_dse(
    FunctionDefinition *def, const FunctionAttrsAnalysis *attrs) noexcept {
    if (def == nullptr || def->body_block() == nullptr) { return 0u; }
    if (contains_structured_control_flow(def) ||
        memory_ssa_function_has_coro_ops(def)) {
        return 0u;
    }
    auto post_dom_tree = compute_post_dom_tree(def);
    if (post_dom_tree.root() == nullptr) { return 0u; }
    size_t eliminated = 0u;

    // Phase 1: cross-block overwritten-store elimination for LOCAL/SHARED/
    // GLOBAL writes with a post-dominating MustAlias full-cover overwrite.
    luisa::vector<DSEWriteCandidate> writes;
    def->traverse_basic_blocks(
        BasicBlockTraversalOrder::REVERSE_POST_ORDER,
        [&](BasicBlock *block) noexcept {
            size_t position = 0u;
            for (auto *inst : block->instructions()) {
                MemoryPartition partition{};
                if (memory_ssa_is_forwardable_write(inst, partition)) {
                    writes.emplace_back(DSEWriteCandidate{inst, block, partition, position});
                }
                ++position;
            }
        });
    luisa::vector<Instruction *> dead;
    luisa::unordered_set<Instruction *> dead_set;
    auto mark_dead = [&](Instruction *inst) noexcept {
        if (dead_set.emplace(inst).second) { dead.emplace_back(inst); }
    };
    for (size_t i = 0u; i < writes.size(); ++i) {
        auto &s1 = writes[i];
        if (!s1.inst->metadata_list().empty()) { continue; }
        if (!post_dom_tree.contains(s1.block)) { continue; }
        for (size_t j = 0u; j < writes.size(); ++j) {
            if (i == j) { continue; }
            auto &s2 = writes[j];
            if (s2.partition != s1.partition) { continue; }
            if (s2.block == s1.block && s2.position <= s1.position) { continue; }
            if (!post_dom_tree.contains(s2.block)) { continue; }
            if (!post_dom_tree.post_dominates(s2.block, s1.block)) { continue; }
            if (alias_analysis_query(s1.inst, s2.inst) != AliasResult::MustAlias) {
                continue;
            }
            if (!memory_ssa_write_covers(s2.inst, s1.inst)) { continue; }
            if (has_intervening_dse_blocker(s1.inst, s2.inst, s1.partition, attrs)) {
                continue;
            }
            mark_dead(s1.inst);
            break;
        }
    }
    for (auto *inst : dead) {
        inst->remove_self();
        ++eliminated;
    }

    // Phase 2: dead end-of-function non-escaping LOCAL stores with no
    // reachable observing MemoryUse on any acyclic path to function exit.
    luisa::vector<AllocaInst *> local_allocas;
    def->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst->isa<AllocaInst>()) {
            auto *alloca = static_cast<AllocaInst *>(inst);
            if (alloca->is_local()) { local_allocas.emplace_back(alloca); }
        }
    });
    luisa::vector<Instruction *> dead_local;
    luisa::unordered_set<Instruction *> dead_local_set;
    for (auto *alloca : local_allocas) {
        if (!pointer_is_non_escaping_local(alloca)) { continue; }
        luisa::vector<StoreInst *> stores;
        def->traverse_basic_blocks([&](BasicBlock *block) noexcept {
            for (auto *inst : block->instructions()) {
                if (!inst->isa<StoreInst>()) { continue; }
                auto *store = static_cast<StoreInst *>(inst);
                if (trace_pointer_base_value(store->variable()) != alloca) {
                    continue;
                }
                stores.emplace_back(store);
            }
        });
        for (auto *store : stores) {
            if (!store->metadata_list().empty()) { continue; }
            MemoryPartition partition{};
            if (!memory_ssa_is_forwardable_write(store, partition) ||
                partition != MemoryPartition::LOCAL) {
                continue;
            }
            if (local_store_is_dead_at_exit(store, attrs) &&
                dead_local_set.emplace(store).second) {
                dead_local.emplace_back(store);
            }
        }
    }
    for (auto *inst : dead_local) {
        inst->remove_self();
        ++eliminated;
    }
    return eliminated;
}

// Run dead store elimination on a function.
static void run_dead_store_elimination_on_function(
    Function *function, DeadStoreEliminationInfo &info,
    const FunctionAttrsAnalysis *attrs) noexcept {
    if (function == nullptr) { return; }
    if (auto def = function->definition()) {
        if (def->body_block() == nullptr) { return; }
        info.eliminated_store_count += run_intra_block_dse(def);
        info.eliminated_store_count += run_straight_line_dse(def);
        info.eliminated_store_count += run_memory_ssa_dse(def, attrs);
    }
}

[[nodiscard]] static bool dse_function_has_call_instruction(Function *function) noexcept {
    if (function == nullptr) { return false; }
    auto *def = function->definition();
    if (def == nullptr) { return false; }
    for (auto *block : def->basic_blocks()) {
        for (auto *inst : block->instructions()) {
            if (inst->isa<CallInst>()) { return true; }
        }
    }
    return false;
}

}// namespace detail

DeadStoreEliminationInfo dead_store_elimination_pass_run_on_function(Function *function) noexcept {
    DeadStoreEliminationInfo info;
    FunctionAttrsAnalysis local_attrs;
    const FunctionAttrsAnalysis *attrs = nullptr;
    if (function != nullptr && function->parent_module() != nullptr &&
        detail::dse_function_has_call_instruction(function)) {
        local_attrs.analyze(function->parent_module());
        attrs = &local_attrs;
    }
    detail::run_dead_store_elimination_on_function(function, info, attrs);
    return info;
}

DeadStoreEliminationInfo dead_store_elimination_pass_run_on_module(Module *module, PassReport *report) noexcept {
    DeadStoreEliminationInfo info;
    if (module == nullptr) {
        if (report != nullptr) { report->set("eliminated_store", 0u); }
        return info;
    }
    FunctionAttrsAnalysis attrs;
    attrs.analyze(module);
    for (auto f : module->function_list()) {
        detail::run_dead_store_elimination_on_function(f, info, &attrs);
    }
    if (report != nullptr) {
        report->set("eliminated_store", info.eliminated_store_count);
    }
    return info;
}

}// namespace luisa::compute::xir
