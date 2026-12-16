#include <luisa/ast/type.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/function.h>
#include <luisa/xir/module.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/passes/alias_analysis.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/memory_ssa.h>
#include <luisa/xir/passes/merged_load_store_motion.h>
#include <luisa/xir/passes/pass_pipeline.h>

#include "helpers.h"
#include "memory_ssa_internal.h"

namespace luisa::compute::xir {

namespace merged_load_store_motion_detail {

struct Diamond {
    BasicBlock *header{nullptr};
    BasicBlock *true_block{nullptr};
    BasicBlock *false_block{nullptr};
    BasicBlock *merge{nullptr};
};

[[nodiscard]] bool has_exact_single_predecessor(BasicBlock *block,
                                                BasicBlock *expected) noexcept {
    if (block == nullptr) { return false; }
    size_t count = 0u;
    BasicBlock *only = nullptr;
    block->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
        ++count;
        only = pred;
    });
    return count == 1u && only == expected;
}

[[nodiscard]] bool merge_has_only_diamond_predecessors(const Diamond &d) noexcept {
    size_t count = 0u;
    auto saw_true = false;
    auto saw_false = false;
    d.merge->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
        ++count;
        if (pred == d.true_block) { saw_true = true; }
        if (pred == d.false_block) { saw_false = true; }
    });
    return count == 2u && saw_true && saw_false;
}

[[nodiscard]] bool match_diamond(BasicBlock *h, const DomTree &dom,
                                 Diamond &out) noexcept {
    if (h == nullptr || !h->is_terminated()) { return false; }
    auto *term = h->terminator();
    if (!term->isa<ConditionalBranchInst>()) { return false; }
    auto *branch = static_cast<ConditionalBranchInst *>(term);
    auto *t = branch->true_block();
    auto *f = branch->false_block();
    if (t == nullptr || f == nullptr || t == f) { return false; }
    if (t == h || f == h) { return false; }
    if (!t->is_terminated() || !f->is_terminated()) { return false; }
    auto *t_term = t->terminator();
    auto *f_term = f->terminator();
    if (!t_term->isa<BranchInst>() || !f_term->isa<BranchInst>()) { return false; }
    auto *m = static_cast<BranchInst *>(t_term)->target_block();
    auto *fm = static_cast<BranchInst *>(f_term)->target_block();
    if (m == nullptr || m != fm) { return false; }
    if (m == h || m == t || m == f) { return false; }
    if (!has_exact_single_predecessor(t, h) ||
        !has_exact_single_predecessor(f, h)) {
        return false;
    }
    if (!dom.contains(h) || !dom.contains(t) || !dom.contains(f) ||
        !dom.contains(m)) {
        return false;
    }
    out = Diamond{h, t, f, m};
    return true;
}

[[nodiscard]] bool value_available_before_terminator(
    Value *value, BasicBlock *block, const DomTree &dom) noexcept {
    if (value == nullptr) { return false; }
    if (!value->isa<Instruction>()) { return true; }
    auto *inst = static_cast<Instruction *>(value);
    auto *def_block = inst->parent_block();
    if (def_block == nullptr) { return false; }
    if (def_block == block) { return !inst->is_terminator(); }
    return dom.contains(def_block) && dom.contains(block) &&
           dom.strictly_dominates(def_block, block);
}

[[nodiscard]] bool value_available_at_block_start(
    Value *value, BasicBlock *block, const DomTree &dom) noexcept {
    if (value == nullptr) { return false; }
    if (!value->isa<Instruction>()) { return true; }
    auto *inst = static_cast<Instruction *>(value);
    auto *def_block = inst->parent_block();
    if (def_block == nullptr) { return false; }
    if (def_block == block) { return inst->isa<PhiInst>(); }
    return dom.contains(def_block) && dom.contains(block) &&
           dom.strictly_dominates(def_block, block);
}

// True when `inst` cannot be reordered across a hoisted non-volatile read
// (an aliasing write, clobber-all, barrier, convergent/stateful operation or
// early exit).
[[nodiscard]] bool blocks_load_hoist(Instruction *inst,
                                     Instruction *load) noexcept {
    if (inst == nullptr || inst == load) { return false; }
    if (inst->is_terminator()) { return true; }
    auto mem = get_memory_info(inst);
    if (mem.is_pure()) { return false; }
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::LOAD:
            return mem.is_volatile;
        case DerivedInstructionTag::RESOURCE_READ:
            return mem.is_volatile;
        case DerivedInstructionTag::RESOURCE_QUERY:
            if (memory_ssa_is_stateful_ray_query_constructor(inst) ||
                memory_ssa_is_implicit_lod_texture_sample(inst)) {
                return true;
            }
            return mem.is_volatile;
        case DerivedInstructionTag::CLOCK:
            return false;
        case DerivedInstructionTag::STORE:
        case DerivedInstructionTag::RESOURCE_WRITE:
            if (mem.is_volatile) { return true; }
            return alias_analysis_query(inst, load) != AliasResult::NoAlias;
        default:
            // ATOMIC, THREAD_GROUP, CALL, PRINT, ASSERT, ASSUME,
            // DEBUG_BREAK, RASTER_DISCARD, CORO_*, AUTODIFF_*, RAY_QUERY_*,
            // OUTLINE and unknown effects fail closed.
            return true;
    }
}

// True when `inst` cannot be reordered across a sunk non-volatile write
// (an aliasing read/write, clobber-all, barrier, convergent/stateful
// operation or early exit).
[[nodiscard]] bool blocks_store_sink(Instruction *inst,
                                     Instruction *store) noexcept {
    if (inst == nullptr || inst == store) { return false; }
    if (inst->is_terminator()) { return true; }
    auto mem = get_memory_info(inst);
    if (mem.is_pure()) { return false; }
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::LOAD:
        case DerivedInstructionTag::RESOURCE_READ:
            if (mem.is_volatile) { return true; }
            return alias_analysis_query(inst, store) != AliasResult::NoAlias;
        case DerivedInstructionTag::RESOURCE_QUERY:
            if (mem.is_volatile ||
                memory_ssa_is_stateful_ray_query_constructor(inst) ||
                memory_ssa_is_implicit_lod_texture_sample(inst)) {
                return true;
            }
            if (mem.reads_memory() &&
                alias_analysis_query(inst, store) != AliasResult::NoAlias) {
                return true;
            }
            return false;
        case DerivedInstructionTag::CLOCK:
            return false;
        case DerivedInstructionTag::STORE:
        case DerivedInstructionTag::RESOURCE_WRITE:
            if (mem.is_volatile) { return true; }
            return alias_analysis_query(inst, store) != AliasResult::NoAlias;
        default:
            return true;
    }
}

[[nodiscard]] bool same_read_operands(Instruction *a,
                                      Instruction *b) noexcept {
    if (a == nullptr || b == nullptr || a == b) { return false; }
    if (a->derived_instruction_tag() != b->derived_instruction_tag()) {
        return false;
    }
    if (a->type() != b->type() || a->operand_count() != b->operand_count()) {
        return false;
    }
    switch (a->derived_instruction_tag()) {
        case DerivedInstructionTag::LOAD:
            break;
        case DerivedInstructionTag::RESOURCE_READ: {
            auto *read_a = static_cast<ResourceReadInst *>(a);
            auto *read_b = static_cast<ResourceReadInst *>(b);
            if (read_a->op() != read_b->op() ||
                read_a->bindless_access() != read_b->bindless_access()) {
                return false;
            }
            break;
        }
        default:
            return false;
    }
    for (size_t i = 0u; i < a->operand_count(); ++i) {
        if (a->operand(i) != b->operand(i)) { return false; }
    }
    return true;
}

[[nodiscard]] Instruction *create_read_like(XIRBuilder &builder,
                                            Instruction *like) noexcept {
    switch (like->derived_instruction_tag()) {
        case DerivedInstructionTag::LOAD: {
            auto *load = static_cast<LoadInst *>(like);
            return builder.load(load->type(), load->variable());
        }
        case DerivedInstructionTag::RESOURCE_READ: {
            auto *read = static_cast<ResourceReadInst *>(like);
            luisa::vector<Value *> operands;
            operands.reserve(read->operand_count());
            for (size_t i = 0u; i < read->operand_count(); ++i) {
                operands.emplace_back(read->operand(i));
            }
            return builder.call(
                read->type(), read->op(),
                luisa::span<Value *const>{operands.data(), operands.size()},
                read->bindless_access());
        }
        default:
            return nullptr;
    }
}

[[nodiscard]] bool prefix_allows_load_hoist(BasicBlock *arm,
                                            Instruction *load) noexcept {
    auto *term = arm->terminator();
    for (auto *inst : arm->instructions()) {
        if (inst == load) { return true; }
        if (inst == term) { return false; }
        if (blocks_load_hoist(inst, load)) { return false; }
    }
    return false;
}

[[nodiscard]] bool suffix_allows_store_sink(BasicBlock *arm,
                                            Instruction *store) noexcept {
    auto *term = arm->terminator();
    auto seen = false;
    for (auto *inst : arm->instructions()) {
        if (inst == store) {
            seen = true;
            continue;
        }
        if (!seen) { continue; }
        if (inst == term) { break; }
        if (blocks_store_sink(inst, store)) { return false; }
    }
    return seen;
}

void collect_arm_instructions(BasicBlock *arm,
                              luisa::vector<Instruction *> &out) noexcept {
    auto *term = arm->terminator();
    for (auto *inst : arm->instructions()) {
        if (inst == term) { break; }
        out.emplace_back(inst);
    }
}

[[nodiscard]] bool try_hoist_one_load(const Diamond &d, const DomTree &dom,
                                      MergedLoadStoreMotionInfo &info) noexcept {
    luisa::vector<Instruction *> t_insts;
    luisa::vector<Instruction *> f_insts;
    collect_arm_instructions(d.true_block, t_insts);
    collect_arm_instructions(d.false_block, f_insts);
    for (auto *lt : t_insts) {
        MemoryPartition pt{};
        if (!memory_ssa_is_dedup_candidate_read(lt, pt)) { continue; }
        if (!lt->metadata_list().empty() || lt->type() == nullptr) { continue; }
        auto operands_ok = true;
        for (size_t i = 0u; i < lt->operand_count(); ++i) {
            if (!value_available_before_terminator(
                    lt->operand(i), d.header, dom)) {
                operands_ok = false;
                break;
            }
        }
        if (!operands_ok) { continue; }
        if (!prefix_allows_load_hoist(d.true_block, lt)) { continue; }
        for (auto *lf : f_insts) {
            MemoryPartition pf{};
            if (!memory_ssa_is_dedup_candidate_read(lf, pf)) { continue; }
            if (pf != pt || !lf->metadata_list().empty() ||
                lf->type() != lt->type()) {
                continue;
            }
            if (!same_read_operands(lt, lf)) { continue; }
            if (!prefix_allows_load_hoist(d.false_block, lf)) { continue; }
            XIRBuilder builder;
            builder.set_insertion_point(d.header->terminator()->prev());
            auto *hoisted = create_read_like(builder, lt);
            if (hoisted == nullptr) { continue; }
            lt->replace_all_uses_with(hoisted);
            lf->replace_all_uses_with(hoisted);
            static_cast<void>(lt->remove_self());
            static_cast<void>(lf->remove_self());
            ++info.hoisted_load_count;
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool same_write_address(Instruction *wt, Instruction *wf,
                                      Value *&value_t,
                                      Value *&value_f) noexcept {
    if (wt == nullptr || wf == nullptr || wt == wf) { return false; }
    if (wt->derived_instruction_tag() != wf->derived_instruction_tag()) {
        return false;
    }
    auto count = wt->operand_count();
    if (count < 1u || count != wf->operand_count()) { return false; }
    switch (wt->derived_instruction_tag()) {
        case DerivedInstructionTag::STORE:
            break;
        case DerivedInstructionTag::RESOURCE_WRITE: {
            auto *write_a = static_cast<ResourceWriteInst *>(wt);
            auto *write_b = static_cast<ResourceWriteInst *>(wf);
            if (write_a->op() != write_b->op() ||
                write_a->bindless_access() != write_b->bindless_access()) {
                return false;
            }
            break;
        }
        default:
            return false;
    }
    for (size_t i = 0u; i + 1u < count; ++i) {
        if (wt->operand(i) != wf->operand(i)) { return false; }
    }
    value_t = wt->operand(count - 1u);
    value_f = wf->operand(count - 1u);
    return value_t != nullptr && value_f != nullptr &&
           value_t->type() != nullptr && value_t->type() == value_f->type();
}

[[nodiscard]] bool try_sink_one_store(const Diamond &d, const DomTree &dom,
                                      MergedLoadStoreMotionInfo &info) noexcept {
    if (!merge_has_only_diamond_predecessors(d)) { return false; }
    luisa::vector<Instruction *> t_insts;
    luisa::vector<Instruction *> f_insts;
    collect_arm_instructions(d.true_block, t_insts);
    collect_arm_instructions(d.false_block, f_insts);
    for (auto *wt : t_insts) {
        MemoryPartition pt{};
        if (!memory_ssa_is_forwardable_write(wt, pt)) { continue; }
        if (!wt->metadata_list().empty()) { continue; }
        if (!suffix_allows_store_sink(d.true_block, wt)) { continue; }
        for (auto *wf : f_insts) {
            MemoryPartition pf{};
            if (!memory_ssa_is_forwardable_write(wf, pf) || pf != pt) {
                continue;
            }
            if (!wf->metadata_list().empty()) { continue; }
            Value *value_t = nullptr;
            Value *value_f = nullptr;
            if (!same_write_address(wt, wf, value_t, value_f)) { continue; }
            if (alias_analysis_query(wt, wf) != AliasResult::MustAlias) {
                continue;
            }
            if (!memory_ssa_write_covers(wt, wf) ||
                !memory_ssa_write_covers(wf, wt)) {
                continue;
            }
            auto count = wt->operand_count();
            auto operands_ok = true;
            for (size_t i = 0u; i + 1u < count; ++i) {
                if (!value_available_at_block_start(
                        wt->operand(i), d.merge, dom)) {
                    operands_ok = false;
                    break;
                }
            }
            if (!operands_ok) { continue; }
            if (!suffix_allows_store_sink(d.false_block, wf)) { continue; }

            // Insert a PHI for differing stored values after the merge
            // block's existing PHIs, then the sunk write after all PHIs.
            Instruction *insert_before = nullptr;
            for (auto *inst : d.merge->instructions()) {
                if (!inst->isa<PhiInst>()) {
                    insert_before = inst;
                    break;
                }
            }
            if (insert_before == nullptr) { continue; }
            XIRBuilder builder;
            Value *selected = nullptr;
            if (value_t == value_f) {
                selected = value_t;
            } else {
                builder.set_insertion_point(insert_before->prev());
                auto *phi = builder.phi(value_t->type());
                phi->add_incoming(value_t, d.true_block);
                phi->add_incoming(value_f, d.false_block);
                selected = phi;
            }
            builder.set_insertion_point(insert_before->prev());
            if (wt->isa<StoreInst>()) {
                builder.store(wt->operand(StoreInst::operand_index_variable),
                              selected);
            } else {
                auto *write = static_cast<ResourceWriteInst *>(wt);
                luisa::vector<Value *> operands;
                operands.reserve(count);
                for (size_t i = 0u; i + 1u < count; ++i) {
                    operands.emplace_back(wt->operand(i));
                }
                operands.emplace_back(selected);
                builder.call(
                    write->op(),
                    luisa::span<Value *const>{operands.data(), operands.size()},
                    write->bindless_access());
            }
            static_cast<void>(wt->remove_self());
            static_cast<void>(wf->remove_self());
            ++info.sunk_store_count;
            return true;
        }
    }
    return false;
}

void run_on_definition(FunctionDefinition *def,
                       MergedLoadStoreMotionInfo &info) noexcept {
    if (def == nullptr || def->body_block() == nullptr) { return; }
    if (contains_structured_control_flow(def) ||
        memory_ssa_function_has_coro_ops(def)) {
        ++info.skipped_function_count;
        return;
    }
    auto dom = compute_dom_tree(
        def, {.compute_dominance_frontiers = false});
    if (dom.root() == nullptr) { return; }
    luisa::vector<BasicBlock *> blocks;
    def->traverse_basic_blocks([&](BasicBlock *block) noexcept {
        blocks.emplace_back(block);
    });
    for (auto *header : blocks) {
        Diamond diamond;
        if (!match_diamond(header, dom, diamond)) { continue; }
        for (;;) {
            if (try_hoist_one_load(diamond, dom, info)) { continue; }
            if (try_sink_one_store(diamond, dom, info)) { continue; }
            break;
        }
    }
}

}// namespace merged_load_store_motion_detail

MergedLoadStoreMotionInfo
merged_load_store_motion_pass_run_on_function(Function *function) noexcept {
    MergedLoadStoreMotionInfo info;
    if (function == nullptr || !function->is_definition()) { return info; }
    merged_load_store_motion_detail::run_on_definition(
        static_cast<FunctionDefinition *>(function), info);
    return info;
}

MergedLoadStoreMotionInfo
merged_load_store_motion_pass_run_on_module(Module *module,
                                            PassReport *report) noexcept {
    MergedLoadStoreMotionInfo total;
    if (module != nullptr) {
        for (auto *function : module->function_list()) {
            if (!function->is_definition()) { continue; }
            auto info = merged_load_store_motion_pass_run_on_function(function);
            total.hoisted_load_count += info.hoisted_load_count;
            total.sunk_store_count += info.sunk_store_count;
            total.skipped_function_count += info.skipped_function_count;
        }
    }
    if (report != nullptr) {
        report->set("hoisted_load", total.hoisted_load_count);
        report->set("sunk_store", total.sunk_store_count);
    }
    return total;
}

}// namespace luisa::compute::xir
