#include <algorithm>
#include <limits>

#include <luisa/ast/type.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/module.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/passes/alias_analysis.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/memory_ssa.h>
#include <luisa/xir/passes/memcpy_opt.h>
#include <luisa/xir/passes/pass_pipeline.h>

#include "helpers.h"
#include "memory_ssa_internal.h"
#include "../pointer_containers.h"

namespace luisa::compute::xir {

namespace memcpy_opt_detail {

[[nodiscard]] bool is_sized_data_type(const Type *type) noexcept {
    if (type == nullptr) { return false; }
    if (type->is_resource() || type->is_custom() ||
        type->is_cooperative_vector_ref() || type->is_cooperative_matrix_ref()) {
        return false;
    }
    return type->is_scalar() || type->is_vector() || type->is_matrix() ||
           type->is_array() || type->is_structure();
}

// True when `alloca` is a thread-private LOCAL alloca whose every use is a
// direct whole-value load or store (no GEP, no escaping use, no partial
// access). Such an alloca can only be mutated by those exact stores.
[[nodiscard]] bool is_non_escaping_whole_value_local_alloca(AllocaInst *alloca) noexcept {
    if (alloca == nullptr || !alloca->is_local()) { return false; }
    auto *type = alloca->type();
    if (!is_sized_data_type(type)) { return false; }
    for (auto &&use : alloca->use_list()) {
        auto *user = use == nullptr ? nullptr : use->user();
        if (user == nullptr || !user->isa<Instruction>()) { return false; }
        auto *inst = static_cast<Instruction *>(user);
        if (inst->isa<LoadInst>()) {
            auto *load = static_cast<LoadInst *>(inst);
            if (load->variable() != alloca || load->type() != type) { return false; }
        } else if (inst->isa<StoreInst>()) {
            auto *store = static_cast<StoreInst *>(inst);
            if (store->variable() != alloca ||
                store->operand_use(StoreInst::operand_index_variable) != use ||
                store->value() == nullptr || store->value()->type() != type) {
                return false;
            }
        } else {
            return false;
        }
    }
    return true;
}

[[nodiscard]] size_t instruction_position(BasicBlock *block,
                                          const Instruction *target) noexcept {
    size_t position = 0u;
    for (auto *inst : block->instructions()) {
        if (inst == target) { return position; }
        ++position;
    }
    return std::numeric_limits<size_t>::max();
}

// ---------------------------------------------------------------------------
// Redundant local aggregate copy elimination
// ---------------------------------------------------------------------------

struct RedundantCopyCandidate {
    AllocaInst *src_alloca{nullptr};
    AllocaInst *dst_alloca{nullptr};
    LoadInst *copy_load{nullptr};
    StoreInst *copy_store{nullptr};
};

[[nodiscard]] bool collect_redundant_copy(StoreInst *copy_store,
                                          const DomTree &dom_tree,
                                          RedundantCopyCandidate &out) noexcept {
    if (copy_store == nullptr || !copy_store->metadata_list().empty()) { return false; }
    auto *value = copy_store->value();
    if (value == nullptr || !value->isa<LoadInst>()) { return false; }
    auto *copy_load = static_cast<LoadInst *>(value);
    if (!copy_load->metadata_list().empty()) { return false; }
    auto *src_base = trace_pointer_base_value(copy_load->variable());
    auto *dst_base = trace_pointer_base_value(copy_store->variable());
    if (src_base == nullptr || dst_base == nullptr ||
        !src_base->isa<AllocaInst>() || !dst_base->isa<AllocaInst>()) {
        return false;
    }
    if (copy_load->variable() != src_base ||
        copy_store->variable() != dst_base) {
        return false;
    }
    auto *src_alloca = static_cast<AllocaInst *>(src_base);
    auto *dst_alloca = static_cast<AllocaInst *>(dst_base);
    if (src_alloca == dst_alloca) { return false; }
    if (!is_non_escaping_whole_value_local_alloca(src_alloca) ||
        !is_non_escaping_whole_value_local_alloca(dst_alloca)) {
        return false;
    }
    if (src_alloca->type() != dst_alloca->type() ||
        copy_load->type() != src_alloca->type()) {
        return false;
    }
    auto *copy_block = copy_store->parent_block();
    auto *load_block = copy_load->parent_block();
    if (copy_block == nullptr || load_block == nullptr) { return false; }

    // `dst_alloca` must have exactly one store (this copy) and at least one
    // whole-value load that we can redirect.
    size_t dst_store_count = 0u;
    size_t dst_load_count = 0u;
    for (auto &&use : dst_alloca->use_list()) {
        auto *user = use == nullptr ? nullptr : use->user();
        if (user == nullptr) { return false; }
        if (user->isa<StoreInst>()) {
            ++dst_store_count;
            if (user != copy_store) { return false; }
        } else if (user->isa<LoadInst>()) {
            ++dst_load_count;
        }
    }
    if (dst_store_count != 1u || dst_load_count == 0u) { return false; }

    // Every load of `dst_alloca` must be an unannotated load dominated by the
    // copy store (same block after the store, or a strictly dominated block).
    auto copy_store_position = instruction_position(copy_block, copy_store);
    for (auto &&use : dst_alloca->use_list()) {
        auto *user = use == nullptr ? nullptr : use->user();
        if (user == nullptr || !user->isa<LoadInst>()) { continue; }
        auto *load = static_cast<LoadInst *>(user);
        if (!load->metadata_list().empty()) { return false; }
        auto *block = load->parent_block();
        if (block == nullptr) { return false; }
        if (block == copy_block) {
            if (instruction_position(copy_block, load) <= copy_store_position) {
                return false;
            }
        } else {
            if (!dom_tree.contains(copy_block) || !dom_tree.contains(block) ||
                !dom_tree.strictly_dominates(copy_block, block)) {
                return false;
            }
        }
    }

    // `src_alloca` must not be mutated after `copy_load` on any path: every
    // store to it must strictly dominate the copy block or appear before the
    // copy load in the copy block.
    auto copy_load_position = instruction_position(load_block, copy_load);
    for (auto &&use : src_alloca->use_list()) {
        auto *user = use == nullptr ? nullptr : use->user();
        if (user == nullptr || !user->isa<StoreInst>()) { continue; }
        auto *store = static_cast<StoreInst *>(user);
        auto *block = store->parent_block();
        if (block == nullptr) { return false; }
        if (block == load_block) {
            if (instruction_position(load_block, store) >= copy_load_position) {
                return false;
            }
        } else {
            if (!dom_tree.contains(block) || !dom_tree.contains(load_block) ||
                !dom_tree.strictly_dominates(block, load_block)) {
                return false;
            }
        }
    }

    out = RedundantCopyCandidate{
        .src_alloca = src_alloca,
        .dst_alloca = dst_alloca,
        .copy_load = copy_load,
        .copy_store = copy_store,
    };
    return true;
}

void apply_redundant_copy(const RedundantCopyCandidate &candidate,
                          MemCpyOptInfo &info) noexcept {
    if (!candidate.copy_store->is_linked() ||
        !candidate.copy_load->is_linked()) {
        return;
    }
    luisa::vector<LoadInst *> dst_loads;
    for (auto &&use : candidate.dst_alloca->use_list()) {
        auto *user = use == nullptr ? nullptr : use->user();
        if (user != nullptr && user->isa<LoadInst>()) {
            dst_loads.emplace_back(static_cast<LoadInst *>(user));
        }
    }
    if (dst_loads.empty()) { return; }
    XIRBuilder builder;
    for (auto *load : dst_loads) {
        if (!load->is_linked()) { continue; }
        builder.set_insertion_point(load->prev());
        auto *replacement = builder.load(load->type(), candidate.src_alloca);
        load->replace_all_uses_with(replacement);
        static_cast<void>(load->remove_self());
        ++info.eliminated_load_count;
    }
    static_cast<void>(candidate.copy_store->remove_self());
    ++info.eliminated_store_count;
    ++info.eliminated_copy_count;
    if (candidate.copy_load->is_linked() &&
        candidate.copy_load->use_list().empty() &&
        candidate.copy_load->metadata_list().empty()) {
        static_cast<void>(candidate.copy_load->remove_self());
        ++info.eliminated_load_count;
    }
}

void run_redundant_local_copy_elimination(FunctionDefinition *def,
                                          const DomTree &dom_tree,
                                          MemCpyOptInfo &info) noexcept {
    for (size_t round = 0u; round < 64u; ++round) {
        RedundantCopyCandidate candidate;
        auto found = false;
        def->traverse_basic_blocks([&](BasicBlock *block) noexcept {
            if (found || !block->is_terminated()) { return; }
            for (auto *inst : block->instructions()) {
                if (!inst->isa<StoreInst>()) { continue; }
                if (collect_redundant_copy(static_cast<StoreInst *>(inst),
                                           dom_tree, candidate)) {
                    found = true;
                    break;
                }
            }
        });
        if (!found) { break; }
        apply_redundant_copy(candidate, info);
    }
}

// ---------------------------------------------------------------------------
// Store-load-store slot forwarding
// ---------------------------------------------------------------------------

struct PendingSlotForward {
    LoadInst *load{nullptr};
    StoreInst *store_a{nullptr};
    StoreInst *store_b{nullptr};
    Value *value{nullptr};
    AllocaInst *alloca{nullptr};
};

void run_slot_forwarding(FunctionDefinition *def, MemCpyOptInfo &info) noexcept {
    def->traverse_basic_blocks([&](BasicBlock *block) noexcept {
        luisa::vector<PendingSlotForward> pending;
        luisa::unordered_map<AllocaInst *, StoreInst *> last_store;
        detail::DensePointerMap<Value *, Value *> forwarded_from;
        for (auto *inst : block->instructions()) {
            if (inst->isa<StoreInst>()) {
                auto *store = static_cast<StoreInst *>(inst);
                auto *base = trace_pointer_base_local_alloca_inst(store->variable());
                if (base == nullptr) { continue; }
                if (store->variable() != base ||
                    !store->metadata_list().empty() ||
                    !is_non_escaping_whole_value_local_alloca(base)) {
                    last_store.erase(base);
                } else {
                    last_store[base] = store;
                }
                continue;
            }
            if (!inst->isa<LoadInst>()) { continue; }
            auto *load = static_cast<LoadInst *>(inst);
            if (!load->metadata_list().empty()) { continue; }
            auto *base = trace_pointer_base_local_alloca_inst(load->variable());
            if (base == nullptr || load->variable() != base) { continue; }
            if (!is_non_escaping_whole_value_local_alloca(base)) { continue; }
            auto iter = last_store.find(base);
            if (iter == last_store.end()) { continue; }
            auto *store_a = iter->second;
            auto *stored_value = store_a->value();
            if (stored_value == nullptr || stored_value == load ||
                stored_value->type() != load->type()) {
                continue;
            }
            if (!has_single_use(load)) { continue; }
            auto *use = load->use_list().front();
            if (use == nullptr) { continue; }
            auto *user = use->user();
            if (user == nullptr || !user->isa<StoreInst>()) { continue; }
            auto *store_b = static_cast<StoreInst *>(user);
            if (store_b == store_a ||
                store_b->operand_use(StoreInst::operand_index_value) != use ||
                store_b->value() != load) {
                continue;
            }
            auto *resolved_value = stored_value;
            auto resolved_ok = true;
            for (auto hops = 0u; hops < 16u; ++hops) {
                if (resolved_value == load) {
                    resolved_ok = false;
                    break;
                }
                auto iter_forwarded = forwarded_from.find(resolved_value);
                if (iter_forwarded == forwarded_from.end()) { break; }
                resolved_value = iter_forwarded->second;
            }
            if (!resolved_ok || resolved_value == nullptr ||
                resolved_value == load || resolved_value->type() != load->type()) {
                continue;
            }
            forwarded_from.emplace(load, resolved_value);
            pending.emplace_back(PendingSlotForward{
                .load = load,
                .store_a = store_a,
                .store_b = store_b,
                .value = resolved_value,
                .alloca = base,
            });
        }
        // Phase A: update every forwarding store before erasing any load so a
        // chained copy can never read a dangling scheduled-for-deletion value.
        luisa::vector<bool> applied(pending.size(), false);
        for (size_t i = 0u; i < pending.size(); ++i) {
            auto &item = pending[i];
            if (!item.load->is_linked() || !item.store_b->is_linked()) { continue; }
            if (!has_single_use(item.load) ||
                item.store_b->value() != item.load) {
                continue;
            }
            item.store_b->set_value(item.value);
            applied[i] = true;
        }
        // Phase B: erase dead forwarding loads.
        for (size_t i = 0u; i < pending.size(); ++i) {
            if (!applied[i]) { continue; }
            auto &item = pending[i];
            if (item.load->is_linked() && item.load->use_list().empty()) {
                static_cast<void>(item.load->remove_self());
                ++info.forwarded_slot_count;
                ++info.eliminated_load_count;
            }
        }
        // Phase C: erase the original stores when no other load remains.
        for (auto &item : pending) {
            if (!item.store_a->is_linked() || !item.store_a->metadata_list().empty()) {
                continue;
            }
            auto has_other_load = false;
            for (auto &&use : item.alloca->use_list()) {
                auto *user = use == nullptr ? nullptr : use->user();
                if (user != nullptr && user->isa<LoadInst>()) {
                    has_other_load = true;
                    break;
                }
            }
            if (!has_other_load) {
                static_cast<void>(item.store_a->remove_self());
                ++info.eliminated_store_count;
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Aggregate fill collapsing
// ---------------------------------------------------------------------------

struct AggregateFill {
    BasicBlock *block{nullptr};
    LoadInst *load{nullptr};
    luisa::vector<StoreInst *> stores;
    luisa::vector<GEPInst *> geps;
    luisa::vector<Value *> values;
};

[[nodiscard]] bool field_type_for_slot(const Type *type, uint64_t index,
                                       const Type *&field,
                                       size_t &slot_count) noexcept {
    if (type == nullptr) { return false; }
    if (type->is_structure()) {
        auto members = type->members();
        slot_count = members.size();
        if (index >= slot_count) { return false; }
        field = members[static_cast<size_t>(index)];
        return field != nullptr;
    }
    if (type->is_array()) {
        slot_count = static_cast<size_t>(type->dimension());
        if (index >= slot_count) { return false; }
        field = type->element();
        return field != nullptr;
    }
    return false;
}

using InstructionPositionMap =
    detail::DensePointerMap<const Instruction *, uint32_t>;

[[nodiscard]] bool collect_aggregate_fill(
    LoadInst *load, BasicBlock *block, AggregateFill &out,
    const InstructionPositionMap *positions = nullptr) noexcept {
    if (load == nullptr || block == nullptr ||
        !load->metadata_list().empty()) {
        return false;
    }
    auto *type = load->type();
    if (type == nullptr || !(type->is_structure() || type->is_array())) {
        return false;
    }
    size_t slot_count = type->is_structure() ?
                            type->members().size() :
                            static_cast<size_t>(type->dimension());
    if (slot_count == 0u || slot_count > 64u) { return false; }
    auto *base_value = load->variable();
    if (base_value == nullptr || !base_value->isa<AllocaInst>()) { return false; }
    auto *alloca = static_cast<AllocaInst *>(base_value);
    if (!alloca->is_local() || alloca->type() != type) { return false; }

    luisa::vector<StoreInst *> slot_stores;
    slot_stores.resize(slot_count);
    for (auto &slot : slot_stores) { slot = nullptr; }
    luisa::vector<GEPInst *> geps;
    luisa::vector<StoreInst *> stores;
    size_t load_count = 0u;
    for (auto &&use : alloca->use_list()) {
        auto *user = use == nullptr ? nullptr : use->user();
        if (user == nullptr || !user->isa<Instruction>()) { return false; }
        auto *inst = static_cast<Instruction *>(user);
        if (inst == load) {
            if (load->variable() != alloca) { return false; }
            ++load_count;
            continue;
        }
        if (!inst->isa<GEPInst>()) { return false; }
        auto *gep = static_cast<GEPInst *>(inst);
        if (gep->base() != alloca ||
            use != gep->operand_use(GEPInst::operand_index_base) ||
            gep->index_count() != 1u || !gep->metadata_list().empty()) {
            return false;
        }
        uint64_t index = 0u;
        if (!try_decode_constant_nonnegative_integer(gep->index(0u), index)) {
            return false;
        }
        const Type *field_type = nullptr;
        size_t actual_count = 0u;
        if (!field_type_for_slot(type, index, field_type, actual_count) ||
            actual_count != slot_count || gep->type() != field_type) {
            return false;
        }
        if (slot_stores[static_cast<size_t>(index)] != nullptr) { return false; }
        if (!has_single_use(gep)) { return false; }
        auto *gep_use = gep->use_list().front();
        auto *gep_user = gep_use == nullptr ? nullptr : gep_use->user();
        if (gep_user == nullptr || !gep_user->isa<StoreInst>()) { return false; }
        auto *store = static_cast<StoreInst *>(gep_user);
        if (store->variable() != gep ||
            store->operand_use(StoreInst::operand_index_variable) != gep_use ||
            store->value() == nullptr ||
            store->value()->type() != field_type ||
            !store->metadata_list().empty() ||
            store->parent_block() != block) {
            return false;
        }
        auto position_of = [&](const Instruction *target) noexcept -> size_t {
            if (positions != nullptr) {
                auto iter = positions->find(target);
                return iter == positions->end() ?
                           std::numeric_limits<size_t>::max() :
                           static_cast<size_t>(iter->second);
            }
            return instruction_position(block, target);
        };
        if (position_of(store) >= position_of(load)) {
            return false;
        }
        slot_stores[static_cast<size_t>(index)] = store;
        stores.emplace_back(store);
        geps.emplace_back(gep);
    }
    if (load_count != 1u || stores.size() != slot_count) { return false; }

    // No intervening clobber may occur between the earliest field store and
    // the full-aggregate load in the same block.
    auto position_of = [&](const Instruction *target) noexcept -> size_t {
        if (positions != nullptr) {
            auto iter = positions->find(target);
            return iter == positions->end() ?
                       std::numeric_limits<size_t>::max() :
                       static_cast<size_t>(iter->second);
        }
        return instruction_position(block, target);
    };
    size_t earliest = std::numeric_limits<size_t>::max();
    for (auto *store : stores) {
        earliest = std::min(earliest, position_of(store));
    }
    auto load_position = position_of(load);
    if (earliest == std::numeric_limits<size_t>::max() ||
        load_position == std::numeric_limits<size_t>::max() ||
        load_position <= earliest) {
        return false;
    }
    for (auto *inst : block->instructions()) {
        auto current = position_of(inst);
        if (current == std::numeric_limits<size_t>::max() ||
            current <= earliest || current >= load_position) {
            continue;
        }
        auto is_own_store = false;
        for (auto *store : stores) {
            if (store == inst) {
                is_own_store = true;
                break;
            }
        }
        if (is_own_store || inst->isa<GEPInst>() || inst->isa<LoadInst>() ||
            inst->isa<ResourceReadInst>()) {
            continue;
        }
        auto mem = get_memory_info(inst);
        if (mem.is_pure()) { continue; }
        if (inst->isa<StoreInst>()) {
            auto *other = trace_pointer_base_local_alloca_inst(
                static_cast<StoreInst *>(inst)->variable());
            if (other != nullptr && other != alloca) { continue; }
            return false;
        }
        // Barriers, global/read-only operations and queries carry no LOCAL
        // write; anything that models a LOCAL clobber blocks the transform.
        if (memory_ssa_classify_access(inst, MemoryPartition::LOCAL) ==
            MemoryAccessRole::NONE) {
            continue;
        }
        return false;
    }

    luisa::vector<Value *> values;
    values.reserve(slot_count);
    for (size_t i = 0u; i < slot_count; ++i) {
        auto *value = slot_stores[i]->value();
        if (value == nullptr) { return false; }
        values.emplace_back(value);
    }

    out = AggregateFill{
        .block = block,
        .load = load,
        .stores = std::move(stores),
        .geps = std::move(geps),
        .values = std::move(values),
    };
    return true;
}

void apply_aggregate_fill(const AggregateFill &fill, MemCpyOptInfo &info) noexcept {
    if (!fill.load->is_linked()) { return; }
    XIRBuilder builder;
    builder.set_insertion_point(fill.load->prev());
    auto *aggregate = builder.call(
        fill.load->type(), ArithmeticOp::AGGREGATE,
        luisa::span<Value *const>{fill.values.data(), fill.values.size()});
    fill.load->replace_all_uses_with(aggregate);
    static_cast<void>(fill.load->remove_self());
    ++info.collapsed_fill_count;
    ++info.eliminated_load_count;
    for (auto *store : fill.stores) {
        if (store->is_linked()) {
            static_cast<void>(store->remove_self());
            ++info.eliminated_store_count;
        }
    }
    for (auto *gep : fill.geps) {
        if (gep->is_linked() && gep->use_list().empty()) {
            static_cast<void>(gep->remove_self());
        }
    }
}

void run_aggregate_fill_collapsing(FunctionDefinition *def,
                                   MemCpyOptInfo &info) noexcept {
    luisa::vector<BasicBlock *> blocks;
    def->traverse_basic_blocks([&](BasicBlock *block) noexcept {
        if (block != nullptr) { blocks.emplace_back(block); }
    });
    for (auto *block : blocks) {
        InstructionPositionMap positions;
        uint32_t position = 0u;
        for (auto *inst : block->instructions()) {
            positions.emplace(inst, position++);
        }
        // Collapsing only mutates this block; earlier blocks were already
        // driven to a local fixed point, so advance per block instead of
        // restarting from the first block for every collapse.
        for (size_t round = 0u; round < 1024u; ++round) {
            AggregateFill fill;
            auto found = false;
            for (auto *inst : block->instructions()) {
                if (!inst->isa<LoadInst>()) { continue; }
                if (collect_aggregate_fill(static_cast<LoadInst *>(inst),
                                           block, fill, &positions)) {
                    found = true;
                    break;
                }
            }
            if (!found) { break; }
            apply_aggregate_fill(fill, info);
        }
    }
}

void run_on_definition(FunctionDefinition *def, MemCpyOptInfo &info) noexcept {
    if (def == nullptr || def->body_block() == nullptr) { return; }
    if (contains_structured_control_flow(def) ||
        memory_ssa_function_has_coro_ops(def)) {
        return;
    }
    auto dom_tree = compute_dom_tree(
        def, {.compute_dominance_frontiers = false});
    // All three rewrites strictly shrink the instruction stream (or replace
    // loads one-for-one) and can enable each other; iterate to a fixed point
    // so a second pass invocation is a no-op.
    for (size_t round = 0u; round < 64u; ++round) {
        auto before = info.eliminated_copy_count + info.forwarded_slot_count +
                      info.collapsed_fill_count;
        run_redundant_local_copy_elimination(def, dom_tree, info);
        run_slot_forwarding(def, info);
        run_aggregate_fill_collapsing(def, info);
        auto after = info.eliminated_copy_count + info.forwarded_slot_count +
                     info.collapsed_fill_count;
        if (after == before) { break; }
    }
}

}// namespace memcpy_opt_detail

MemCpyOptInfo memcpy_opt_pass_run_on_function(Function *function) noexcept {
    MemCpyOptInfo info;
    if (function == nullptr || !function->is_definition()) { return info; }
    memcpy_opt_detail::run_on_definition(
        static_cast<FunctionDefinition *>(function), info);
    return info;
}

MemCpyOptInfo memcpy_opt_pass_run_on_module(Module *module, PassReport *report) noexcept {
    MemCpyOptInfo total;
    if (module != nullptr) {
        for (auto *function : module->function_list()) {
            if (!function->is_definition()) { continue; }
            auto info = memcpy_opt_pass_run_on_function(function);
            total.eliminated_copy_count += info.eliminated_copy_count;
            total.forwarded_slot_count += info.forwarded_slot_count;
            total.collapsed_fill_count += info.collapsed_fill_count;
            total.eliminated_load_count += info.eliminated_load_count;
            total.eliminated_store_count += info.eliminated_store_count;
        }
    }
    if (report != nullptr) {
        report->set("eliminated_copy", total.eliminated_copy_count);
        report->set("forwarded_slot", total.forwarded_slot_count);
        report->set("collapsed_fill", total.collapsed_fill_count);
        report->set("eliminated_load", total.eliminated_load_count);
        report->set("eliminated_store", total.eliminated_store_count);
    }
    return total;
}

}// namespace luisa::compute::xir
