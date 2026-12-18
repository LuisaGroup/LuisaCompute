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
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/passes/alias_analysis.h>
#include <luisa/xir/passes/dead_store_elimination.h>
#include <luisa/xir/passes/memory_ssa.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/post_dom_tree.h>

#include "../pointer_containers.h"
#include "helpers.h"
#include "memory_ssa_internal.h"

namespace luisa::compute::xir {

namespace detail {

using LastStoreMap = DensePointerMap<AllocaInst *, DensePointerMap<Value *, StoreInst *>>;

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
                if (auto iter = entries.find(ptr); iter != entries.end()) {
                    prev_store = iter->second;
                    iter->second = store;
                    updated = true;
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
                    entries.emplace(ptr, store);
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
    Value *base;
};

[[nodiscard]] static Value *write_base_object(Instruction *inst) noexcept {
    if (inst == nullptr) { return nullptr; }
    if (inst->isa<StoreInst>()) {
        return trace_pointer_base_value(
            static_cast<StoreInst *>(inst)->variable());
    }
    if (inst->isa<ResourceWriteInst>()) {
        auto *write = static_cast<ResourceWriteInst *>(inst);
        return write->operand_count() > 0u ? write->operand(0u) : nullptr;
    }
    return nullptr;
}

[[nodiscard]] static bool pointer_is_non_escaping_local(
    AllocaInst *alloca, bool &has_read_or_atomic) noexcept {
    has_read_or_atomic = false;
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
                has_read_or_atomic = true;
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
                has_read_or_atomic = true;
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
    // Three-state CFG DFS: acyclic diamonds converge to the same shared
    // successor and are not cycles. Only a genuine back-edge to an in-progress
    // block (or a live observer) keeps the store alive.
    enum class DeadPathState : uint8_t {
        UNVISITED,
        IN_PROGRESS,
        PROVEN_DEAD,
        PROVEN_LIVE,
    };
    luisa::unordered_map<BasicBlock *, DeadPathState> states;
    auto block_is_dead = [&](auto &&self, BasicBlock *bb) noexcept -> bool {
        if (bb == nullptr) { return false; }
        auto iter = states.find(bb);
        if (iter != states.end()) {
            switch (iter->second) {
                case DeadPathState::PROVEN_DEAD: return true;
                case DeadPathState::PROVEN_LIVE:
                case DeadPathState::IN_PROGRESS: return false;
                case DeadPathState::UNVISITED: break;
            }
        }
        if (!bb->is_terminated()) {
            states[bb] = DeadPathState::PROVEN_LIVE;
            return false;
        }
        states[bb] = DeadPathState::IN_PROGRESS;
        auto result = process_block(bb, false);
        auto dead = false;
        if (result == 0) {
            dead = true;
        } else if (result == -1) {
            dead = true;
            bb->traverse_successors(false, [&](BasicBlock *succ) noexcept {
                if (dead && !self(self, succ)) { dead = false; }
            });
        }
        states[bb] = dead ? DeadPathState::PROVEN_DEAD :
                           DeadPathState::PROVEN_LIVE;
        return dead;
    };
    states[b1] = DeadPathState::IN_PROGRESS;
    auto result = process_block(b1, true);
    if (result == 1) {
        states[b1] = DeadPathState::PROVEN_LIVE;
        return false;
    }
    if (result == 0) {
        states[b1] = DeadPathState::PROVEN_DEAD;
        return true;
    }
    auto dead = true;
    b1->traverse_successors(false, [&](BasicBlock *succ) noexcept {
        if (dead && !block_is_dead(block_is_dead, succ)) { dead = false; }
    });
    states[b1] = dead ? DeadPathState::PROVEN_DEAD :
                       DeadPathState::PROVEN_LIVE;
    return dead;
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
                    writes.emplace_back(DSEWriteCandidate{
                        inst, block, partition, position, write_base_object(inst)});
                }
                ++position;
            }
        });
    luisa::vector<Instruction *> dead;
    luisa::unordered_set<Instruction *> dead_set;
    auto mark_dead = [&](Instruction *inst) noexcept {
        if (dead_set.emplace(inst).second) { dead.emplace_back(inst); }
    };
    // Bucket write candidates by (partition, base object) so overwrite
    // searches stay local to objects that can actually MustAlias. Candidates
    // without a known base object remain in a per-partition unknown bucket.
    luisa::vector<luisa::vector<size_t>> writes_by_partition(memory_partition_count);
    luisa::vector<DensePointerMap<Value *, luisa::vector<size_t>>> writes_by_base(memory_partition_count);
    luisa::vector<luisa::vector<size_t>> writes_with_unknown_base(memory_partition_count);
    for (size_t i = 0u; i < writes.size(); ++i) {
        auto partition_index = static_cast<size_t>(writes[i].partition);
        if (partition_index >= memory_partition_count) { continue; }
        writes_by_partition[partition_index].emplace_back(i);
        if (writes[i].base != nullptr) {
            writes_by_base[partition_index][writes[i].base].emplace_back(i);
        } else {
            writes_with_unknown_base[partition_index].emplace_back(i);
        }
    }
    auto try_eliminate_overwritten = [&](size_t i,
                                         const luisa::vector<size_t> &indices) noexcept -> bool {
        auto &s1 = writes[i];
        for (auto j : indices) {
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
            return true;
        }
        return false;
    };
    for (size_t i = 0u; i < writes.size(); ++i) {
        auto &s1 = writes[i];
        if (!s1.inst->metadata_list().empty()) { continue; }
        if (!post_dom_tree.contains(s1.block)) { continue; }
        auto partition_index = static_cast<size_t>(s1.partition);
        if (partition_index >= memory_partition_count) { continue; }
        if (s1.base == nullptr) {
            try_eliminate_overwritten(i, writes_by_partition[partition_index]);
        } else {
            auto base_iter = writes_by_base[partition_index].find(s1.base);
            if (base_iter != writes_by_base[partition_index].end() &&
                try_eliminate_overwritten(i, base_iter->second)) {
                continue;
            }
            try_eliminate_overwritten(i, writes_with_unknown_base[partition_index]);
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
    DensePointerMap<AllocaInst *, luisa::vector<StoreInst *>> stores_by_alloca;
    def->traverse_basic_blocks([&](BasicBlock *block) noexcept {
        if (block == nullptr) { return; }
        for (auto *inst : block->instructions()) {
            if (!inst->isa<StoreInst>()) { continue; }
            auto *store = static_cast<StoreInst *>(inst);
            auto *base = trace_pointer_base_value(store->variable());
            if (base != nullptr && base->isa<AllocaInst>()) {
                stores_by_alloca[static_cast<AllocaInst *>(base)]
                    .emplace_back(store);
            }
        }
    });
    luisa::vector<Instruction *> dead_local;
    DensePointerSet<Instruction *> dead_local_set;
    // Functions without any explicit exit block keep the conservative
    // cycle-aware path analysis: an unobserved store inside a cycle is only
    // proven dead when the CFG reaches a real function exit.
    auto function_has_exit = false;
    for (auto *block : def->basic_blocks()) {
        if (block != nullptr && block->is_terminated() &&
            block->terminator()->isa<ReturnInst>()) {
            function_has_exit = true;
            break;
        }
    }
    for (auto *alloca : local_allocas) {
        auto has_read_or_atomic = false;
        if (!pointer_is_non_escaping_local(alloca, has_read_or_atomic)) { continue; }
        auto stores_iter = stores_by_alloca.find(alloca);
        if (stores_iter == stores_by_alloca.end()) { continue; }
        for (auto *store : stores_iter->second) {
            if (!store->metadata_list().empty()) { continue; }
            MemoryPartition partition{};
            if (!memory_ssa_is_forwardable_write(store, partition) ||
                partition != MemoryPartition::LOCAL) {
                continue;
            }
            if ((!has_read_or_atomic && function_has_exit ||
                 local_store_is_dead_at_exit(store, attrs)) &&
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
    const FunctionAttrsAnalysis *attrs_ptr = nullptr;
    if (module_has_any_call(module)) {
        attrs.analyze(module);
        attrs_ptr = &attrs;
    }
    for (auto f : module->function_list()) {
        detail::run_dead_store_elimination_on_function(f, info, attrs_ptr);
    }
    if (report != nullptr) {
        report->set("eliminated_store", info.eliminated_store_count);
    }
    return info;
}

}// namespace luisa::compute::xir
