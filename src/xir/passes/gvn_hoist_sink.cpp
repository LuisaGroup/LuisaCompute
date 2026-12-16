#include <luisa/ast/type.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/function.h>
#include <luisa/xir/module.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/gvn_hoist_sink.h>
#include <luisa/xir/passes/memory_ssa.h>
#include <luisa/xir/passes/pass_pipeline.h>

#include "helpers.h"
#include "memory_ssa_internal.h"
#include "natural_loop.h"

namespace luisa::compute::xir {

namespace gvn_hoist_sink_detail {

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

[[nodiscard]] bool value_available_before_terminator(
    Value *value, BasicBlock *block, const DomTree &dom) noexcept {
    if (value == nullptr) { return false; }
    if (!value->isa<Instruction>()) { return true; }
    auto *inst = static_cast<Instruction *>(value);
    auto *def_block = inst->parent_block();
    if (def_block == nullptr) { return false; }
    if (def_block == block) {
        return !inst->is_terminator();
    }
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

[[nodiscard]] size_t count_predecessors(BasicBlock *block,
                                        BasicBlock *&only_pred) noexcept {
    size_t count = 0u;
    BasicBlock *only = nullptr;
    block->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
        ++count;
        only = pred;
    });
    only_pred = only;
    return count;
}

[[nodiscard]] Instruction *first_non_phi_instruction(BasicBlock *block) noexcept {
    for (auto *inst : block->instructions()) {
        if (!inst->isa<PhiInst>()) { return inst; }
    }
    return nullptr;
}

[[nodiscard]] bool find_phi_incoming_index(PhiInst *phi, const Use *use,
                                           size_t &index) noexcept {
    for (size_t i = 0u; i < phi->incoming_count(); ++i) {
        if (phi->operand_use(i) == use) {
            index = i;
            return true;
        }
    }
    return false;
}

using LoopDepthMap = luisa::unordered_map<BasicBlock *, size_t>;

[[nodiscard]] LoopDepthMap compute_loop_depth_map(
    FunctionDefinition *def, const DomTree &dom) noexcept {
    LoopDepthMap depth;
    for (auto *block : def->basic_blocks()) { depth.emplace(block, 0u); }
    auto loops = discover_natural_loops(def, dom);
    for (auto &loop : loops) {
        if (loop.header != nullptr) {
            if (auto it = depth.find(loop.header); it != depth.end()) {
                ++it->second;
            } else {
                depth.emplace(loop.header, 1u);
            }
        }
        for (auto *block : loop.body_blocks) {
            if (auto it = depth.find(block); it != depth.end()) {
                ++it->second;
            } else {
                depth.emplace(block, 1u);
            }
        }
    }
    return depth;
}

[[nodiscard]] size_t lookup_loop_depth(const LoopDepthMap &depth,
                                       BasicBlock *block) noexcept {
    auto it = depth.find(block);
    return it == depth.end() ? 0u : it->second;
}

// ---------------------------------------------------------------------------
// sink
// ---------------------------------------------------------------------------

[[nodiscard]] bool sink_candidate_kind_allowed(Instruction *inst) noexcept {
    if (inst == nullptr || inst->is_terminator() ||
        inst->isa<PhiInst>() || inst->isa<AllocaInst>()) {
        return false;
    }
    if (!inst->metadata_list().empty()) { return false; }
    auto mem = get_memory_info(inst);
    if (!mem.is_pure()) { return false; }
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::ARITHMETIC:
            return is_arithmetic_op_safe_to_speculate(
                static_cast<ArithmeticInst *>(inst)->op());
        case DerivedInstructionTag::CAST:
        case DerivedInstructionTag::GEP:
            return true;
        default:
            return false;
    }
}

// Computes the maximal set of instructions in `block` that can be sunk into
// `target` in program order. Returns them in original block order.
[[nodiscard]] bool compute_sink_set(
    BasicBlock *block, BasicBlock *target, const DomTree &dom,
    luisa::vector<Instruction *> &out) noexcept {
    out.clear();
    auto *term = block->terminator();
    luisa::vector<Instruction *> insts;
    for (auto *inst : block->instructions()) {
        if (inst == term) { break; }
        insts.emplace_back(inst);
    }
    luisa::unordered_set<Instruction *> eligible;
    eligible.reserve(insts.size());
    for (auto *inst : insts) {
        if (!sink_candidate_kind_allowed(inst)) { continue; }
        if (inst->use_list().empty()) { continue; }
        // Every operand must be available at the start of the target block or
        // defined inside this block by another eligible instruction.
        auto operands_ok = true;
        for (size_t i = 0u; i < inst->operand_count(); ++i) {
            auto *operand = inst->operand(i);
            if (operand == nullptr) {
                operands_ok = false;
                break;
            }
            if (!operand->isa<Instruction>()) { continue; }
            auto *operand_inst = static_cast<Instruction *>(operand);
            if (operand_inst->parent_block() == block) {
                // Must be defined earlier in this block and sunk together.
                if (operand_inst == inst) {
                    operands_ok = false;
                    break;
                }
                continue;
            }
            if (!value_available_at_block_start(operand, target, dom)) {
                operands_ok = false;
                break;
            }
        }
        if (!operands_ok) { continue; }
        eligible.emplace(inst);
    }
    // Shrink to a fixed point: an ineligible operand provider or a use that
    // stays in the source block disqualifies its producers.
    bool changed = true;
    while (changed) {
        changed = false;
        luisa::vector<Instruction *> to_remove;
        for (auto *inst : insts) {
            if (!eligible.contains(inst)) { continue; }
            auto ok = true;
            // Operand definitions inside the block must also be sunk.
            for (size_t i = 0u; i < inst->operand_count(); ++i) {
                auto *operand = inst->operand(i);
                if (operand != nullptr && operand->isa<Instruction>()) {
                    auto *operand_inst = static_cast<Instruction *>(operand);
                    if (operand_inst->parent_block() == block &&
                        !eligible.contains(operand_inst)) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok) {
                // All uses must be dominated by the target block after the
                // move. Users in the same block must themselves be eligible.
                for (auto &&use : inst->use_list()) {
                    if (use == nullptr) { ok = false; break; }
                    auto *user = use->user();
                    if (user == nullptr || !user->isa<Instruction>()) {
                        ok = false;
                        break;
                    }
                    auto *user_inst = static_cast<Instruction *>(user);
                    if (user_inst->parent_block() == block) {
                        if (!eligible.contains(user_inst)) {
                            ok = false;
                            break;
                        }
                        continue;
                    }
                    if (user_inst->isa<PhiInst>()) {
                        auto *phi = static_cast<PhiInst *>(user_inst);
                        size_t index = 0u;
                        if (!find_phi_incoming_index(phi, use, index)) {
                            ok = false;
                            break;
                        }
                        auto incoming = phi->incoming(index);
                        auto *incoming_block = incoming.block;
                        if (incoming_block == nullptr) { ok = false; break; }
                        if (incoming_block == target) { continue; }
                        if (!dom.contains(target) || !dom.contains(incoming_block) ||
                            !dom.dominates(target, incoming_block)) {
                            ok = false;
                            break;
                        }
                        continue;
                    }
                    auto *use_block = user_inst->parent_block();
                    if (use_block == nullptr) { ok = false; break; }
                    if (use_block == target) { continue; }
                    if (!dom.contains(target) || !dom.contains(use_block) ||
                        !dom.dominates(target, use_block)) {
                        ok = false;
                        break;
                    }
                }
            }
            if (!ok) { to_remove.emplace_back(inst); }
        }
        for (auto *inst : to_remove) {
            eligible.erase(inst);
            changed = true;
        }
    }
    for (auto *inst : insts) {
        if (eligible.contains(inst)) { out.emplace_back(inst); }
    }
    return !out.empty();
}

void run_sink_on_definition(FunctionDefinition *def, SinkInfo &info) noexcept {
    if (def == nullptr || def->body_block() == nullptr) { return; }
    if (contains_structured_control_flow(def) ||
        memory_ssa_function_has_coro_ops(def)) {
        ++info.skipped_function_count;
        return;
    }
    auto dom = compute_dom_tree(
        def, {.compute_dominance_frontiers = false});
    if (dom.root() == nullptr) { return; }
    auto loop_depth = compute_loop_depth_map(def, dom);
    luisa::unordered_set<BasicBlock *> reported_deeper_loop;
    for (size_t iteration = 0u; iteration < 32u; ++iteration) {
        auto changed = false;
        def->traverse_basic_blocks([&](BasicBlock *block) noexcept {
            if (!block->is_terminated()) { return; }
            auto *term = block->terminator();
            if (!term->isa<BranchInst>()) { return; }
            auto *target = static_cast<BranchInst *>(term)->target_block();
            if (target == nullptr || target == block) { return; }
            if (!dom.contains(block) || !dom.contains(target)) { return; }
            BasicBlock *only_pred = nullptr;
            auto pred_count = count_predecessors(target, only_pred);
            auto sole_pred = pred_count == 1u && only_pred == block;
            auto dominated = dom.strictly_dominates(block, target);
            if (!sole_pred && !dominated) { return; }
            auto block_depth = lookup_loop_depth(loop_depth, block);
            auto target_depth = lookup_loop_depth(loop_depth, target);
            if (target_depth > block_depth) {
                if (reported_deeper_loop.emplace(block).second) {
                    ++info.rejected_deeper_loop_count;
                }
                return;
            }
            luisa::vector<Instruction *> to_sink;
            if (!compute_sink_set(block, target, dom, to_sink)) { return; }
            auto *insert_before = first_non_phi_instruction(target);
            if (insert_before == nullptr) { return; }
            for (auto *inst : to_sink) {
                if (!inst->is_linked()) { continue; }
                auto moved = inst->remove_self();
                insert_before->insert_before_self(std::move(moved));
                ++info.sunk_inst_count;
                changed = true;
            }
        });
        if (!changed) { break; }
    }
}

// ---------------------------------------------------------------------------
// gvn_hoist
// ---------------------------------------------------------------------------

[[nodiscard]] bool hoist_candidate_kind_allowed(Instruction *inst) noexcept {
    if (inst == nullptr || inst->is_terminator() ||
        inst->isa<PhiInst>() || inst->isa<AllocaInst>()) {
        return false;
    }
    if (!inst->metadata_list().empty() || inst->type() == nullptr) {
        return false;
    }
    auto mem = get_memory_info(inst);
    if (!mem.is_pure()) { return false; }
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::ARITHMETIC:
        case DerivedInstructionTag::CAST:
        case DerivedInstructionTag::GEP:
            return true;
        case DerivedInstructionTag::RESOURCE_QUERY:
            return mem.is_safe_to_value_number() &&
                   !memory_ssa_is_stateful_ray_query_constructor(inst) &&
                   !memory_ssa_is_implicit_lod_texture_sample(inst);
        default:
            return false;
    }
}

[[nodiscard]] bool classify_hoist_candidate(Instruction *inst,
                                            const MemorySSA *mssa,
                                            bool &is_read,
                                            const MemoryAccess *&clobber) noexcept {
    is_read = false;
    clobber = nullptr;
    if (hoist_candidate_kind_allowed(inst)) { return true; }
    if (inst == nullptr || inst->is_terminator() ||
        inst->isa<PhiInst>() || inst->isa<AllocaInst>() ||
        !inst->metadata_list().empty() || inst->type() == nullptr) {
        return false;
    }
    if (mssa == nullptr || !mssa->is_valid()) { return false; }
    MemoryPartition partition{};
    if (!memory_ssa_is_dedup_candidate_read(inst, partition)) { return false; }
    auto *access = mssa->get_access(inst, partition);
    if (access == nullptr || access->kind() != MemoryAccessKind::USE) {
        return false;
    }
    auto *resolved = mssa->get_clobbering_access(access);
    if (resolved == nullptr) { return false; }
    is_read = true;
    clobber = resolved;
    return true;
}

[[nodiscard]] bool clobber_dominates_header(const MemoryAccess *clobber,
                                            BasicBlock *header,
                                            const DomTree &dom) noexcept {
    if (clobber == nullptr) { return false; }
    switch (clobber->kind()) {
        case MemoryAccessKind::LIVE_ON_ENTRY:
            return true;
        case MemoryAccessKind::DEF: {
            auto *block = clobber->block();
            auto *inst = clobber->instruction();
            if (block == nullptr || inst == nullptr || inst->is_terminator()) {
                return false;
            }
            if (!dom.contains(block) || !dom.contains(header)) { return false; }
            if (block == header) { return true; }
            return dom.strictly_dominates(block, header);
        }
        case MemoryAccessKind::PHI: {
            auto *block = clobber->block();
            if (block == nullptr || !dom.contains(block) ||
                !dom.contains(header)) {
                return false;
            }
            return block == header || dom.strictly_dominates(block, header);
        }
        case MemoryAccessKind::USE:
        default:
            return false;
    }
}

[[nodiscard]] bool same_hoist_expression(
    Instruction *a, Instruction *b,
    bool a_is_read, const MemoryAccess *a_clobber,
    bool b_is_read, const MemoryAccess *b_clobber) noexcept {
    if (a == nullptr || b == nullptr || a == b) { return false; }
    if (a_is_read != b_is_read) { return false; }
    if (a->derived_instruction_tag() != b->derived_instruction_tag()) {
        return false;
    }
    if (a->type() != b->type() || a->operand_count() != b->operand_count()) {
        return false;
    }
    if (a_is_read && a_clobber != b_clobber) { return false; }
    switch (a->derived_instruction_tag()) {
        case DerivedInstructionTag::ARITHMETIC: {
            if (static_cast<ArithmeticInst *>(a)->op() !=
                static_cast<ArithmeticInst *>(b)->op()) {
                return false;
            }
            break;
        }
        case DerivedInstructionTag::CAST: {
            if (static_cast<CastInst *>(a)->op() !=
                static_cast<CastInst *>(b)->op()) {
                return false;
            }
            break;
        }
        case DerivedInstructionTag::RESOURCE_QUERY: {
            auto *query_a = static_cast<ResourceQueryInst *>(a);
            auto *query_b = static_cast<ResourceQueryInst *>(b);
            if (query_a->op() != query_b->op() ||
                query_a->bindless_access() != query_b->bindless_access()) {
                return false;
            }
            break;
        }
        case DerivedInstructionTag::RESOURCE_READ: {
            auto *read_a = static_cast<ResourceReadInst *>(a);
            auto *read_b = static_cast<ResourceReadInst *>(b);
            if (read_a->op() != read_b->op() ||
                read_a->bindless_access() != read_b->bindless_access()) {
                return false;
            }
            break;
        }
        case DerivedInstructionTag::LOAD:
        case DerivedInstructionTag::GEP:
            break;
        default:
            return false;
    }
    for (size_t i = 0u; i < a->operand_count(); ++i) {
        if (a->operand(i) != b->operand(i)) { return false; }
    }
    return true;
}

[[nodiscard]] Instruction *create_hoisted_copy(XIRBuilder &builder,
                                               Instruction *like) noexcept {
    auto operand_vector = [&](Instruction *inst) noexcept {
        luisa::vector<Value *> operands;
        operands.reserve(inst->operand_count());
        for (size_t i = 0u; i < inst->operand_count(); ++i) {
            operands.emplace_back(inst->operand(i));
        }
        return operands;
    };
    switch (like->derived_instruction_tag()) {
        case DerivedInstructionTag::ARITHMETIC: {
            auto *arith = static_cast<ArithmeticInst *>(like);
            auto operands = operand_vector(like);
            return builder.call(
                like->type(), arith->op(),
                luisa::span<Value *const>{operands.data(), operands.size()});
        }
        case DerivedInstructionTag::CAST: {
            auto *cast = static_cast<CastInst *>(like);
            return builder.cast_(like->type(), cast->op(), cast->value());
        }
        case DerivedInstructionTag::GEP: {
            auto *gep = static_cast<GEPInst *>(like);
            luisa::vector<Value *> indices;
            indices.reserve(gep->index_count());
            for (size_t i = 0u; i < gep->index_count(); ++i) {
                indices.emplace_back(gep->index(i));
            }
            return builder.gep(
                like->type(), gep->base(),
                luisa::span<Value *const>{indices.data(), indices.size()});
        }
        case DerivedInstructionTag::RESOURCE_QUERY: {
            auto *query = static_cast<ResourceQueryInst *>(like);
            auto operands = operand_vector(like);
            return builder.call(
                like->type(), query->op(),
                luisa::span<Value *const>{operands.data(), operands.size()},
                query->bindless_access());
        }
        case DerivedInstructionTag::LOAD: {
            auto *load = static_cast<LoadInst *>(like);
            return builder.load(like->type(), load->variable());
        }
        case DerivedInstructionTag::RESOURCE_READ: {
            auto *read = static_cast<ResourceReadInst *>(like);
            auto operands = operand_vector(like);
            return builder.call(
                like->type(), read->op(),
                luisa::span<Value *const>{operands.data(), operands.size()},
                read->bindless_access());
        }
        default:
            return nullptr;
    }
}

struct HoistArmScan {
    luisa::vector<Instruction *> candidates;
    luisa::vector<bool> is_read;
    luisa::vector<const MemoryAccess *> clobber;
};

void try_hoist_branch(BasicBlock *header, const DomTree &dom,
                      const MemorySSA *mssa, const GVNHoistOptions &options,
                      GVNHoistInfo &info) noexcept {
    if (header == nullptr || !header->is_terminated()) { return; }
    auto *term = header->terminator();
    luisa::vector<BasicBlock *> arms;
    auto add_arm = [&](BasicBlock *block) noexcept {
        if (block == nullptr) { return; }
        for (auto *existing : arms) {
            if (existing == block) { return; }
        }
        arms.emplace_back(block);
    };
    if (term->isa<ConditionalBranchInst>()) {
        auto *branch = static_cast<ConditionalBranchInst *>(term);
        if (branch->true_block() == branch->false_block()) { return; }
        add_arm(branch->true_block());
        add_arm(branch->false_block());
    } else if (term->isa<IndexedBranchInst>()) {
        auto *branch = static_cast<IndexedBranchInst *>(term);
        add_arm(branch->default_block());
        for (size_t i = 0u; i < branch->case_count(); ++i) {
            add_arm(branch->case_block(i));
        }
    } else {
        return;
    }
    if (arms.size() < 2u || arms.size() > 8u) { return; }
    for (auto *arm : arms) {
        if (arm == header || !dom.contains(arm) || !arm->is_terminated()) {
            return;
        }
        BasicBlock *only_pred = nullptr;
        if (count_predecessors(arm, only_pred) != 1u || only_pred != header) {
            return;
        }
    }
    auto hoisted_for_branch = size_t{0u};
    for (;;) {
        luisa::vector<HoistArmScan> scans(arms.size());
        for (size_t a = 0u; a < arms.size(); ++a) {
            auto *arm = arms[a];
            auto *arm_term = arm->terminator();
            auto prefix_pure = true;
            for (auto *inst : arm->instructions()) {
                if (inst == arm_term) { break; }
                if (prefix_pure) {
                    bool is_read = false;
                    const MemoryAccess *clobber = nullptr;
                    if (classify_hoist_candidate(inst, mssa, is_read, clobber)) {
                        auto operands_ok = true;
                        for (size_t i = 0u; i < inst->operand_count(); ++i) {
                            if (!value_available_before_terminator(
                                    inst->operand(i), header, dom)) {
                                operands_ok = false;
                                break;
                            }
                        }
                        if (operands_ok &&
                            (!is_read ||
                             clobber_dominates_header(clobber, header, dom))) {
                            scans[a].candidates.emplace_back(inst);
                            scans[a].is_read.emplace_back(is_read);
                            scans[a].clobber.emplace_back(clobber);
                        }
                    }
                }
                if (prefix_pure && !get_memory_info(inst).is_pure()) {
                    prefix_pure = false;
                }
            }
        }

        Instruction *matched_base = nullptr;
        luisa::vector<Instruction *> matched(arms.size(), nullptr);
        for (size_t ci = 0u; ci < scans[0].candidates.size(); ++ci) {
            auto *base = scans[0].candidates[ci];
            auto base_is_read = scans[0].is_read[ci];
            auto base_clobber = scans[0].clobber[ci];
            auto all_match = true;
            matched[0] = base;
            for (size_t a = 1u; a < arms.size(); ++a) {
                Instruction *found = nullptr;
                for (size_t cj = 0u; cj < scans[a].candidates.size(); ++cj) {
                    if (same_hoist_expression(
                            base, scans[a].candidates[cj],
                            base_is_read, base_clobber,
                            scans[a].is_read[cj], scans[a].clobber[cj])) {
                        found = scans[a].candidates[cj];
                        break;
                    }
                }
                if (found == nullptr) {
                    all_match = false;
                    break;
                }
                matched[a] = found;
            }
            if (all_match) {
                matched_base = base;
                break;
            }
        }
        if (matched_base == nullptr) { break; }
        if (hoisted_for_branch >= options.max_hoisted_per_branch) {
            ++info.budget_rejected_count;
            break;
        }
        XIRBuilder builder;
        builder.set_insertion_point(term->prev());
        auto *hoisted = create_hoisted_copy(builder, matched_base);
        if (hoisted == nullptr) { break; }
        for (auto *old : matched) {
            old->replace_all_uses_with(hoisted);
        }
        for (auto *old : matched) {
            if (old->is_linked()) {
                static_cast<void>(old->remove_self());
            }
        }
        ++hoisted_for_branch;
        ++info.hoisted_inst_count;
    }
}

// ---------------------------------------------------------------------------
// gvn_sink
// ---------------------------------------------------------------------------

[[nodiscard]] bool gvn_sink_candidate_kind_allowed(Instruction *inst) noexcept {
    if (inst == nullptr || inst->is_terminator() ||
        inst->isa<PhiInst>() || inst->isa<AllocaInst>()) {
        return false;
    }
    if (!inst->metadata_list().empty() || inst->type() == nullptr) {
        return false;
    }
    auto mem = get_memory_info(inst);
    if (!mem.is_pure()) { return false; }
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::ARITHMETIC:
        case DerivedInstructionTag::CAST:
        case DerivedInstructionTag::GEP:
            return true;
        case DerivedInstructionTag::RESOURCE_QUERY:
            return mem.is_safe_to_value_number() &&
                   !memory_ssa_is_stateful_ray_query_constructor(inst) &&
                   !memory_ssa_is_implicit_lod_texture_sample(inst);
        default:
            return false;
    }
}

[[nodiscard]] bool gvn_sink_uses_dominated_by_merge(
    Instruction *inst, BasicBlock *merge, const DomTree &dom) noexcept {
    for (auto &&use : inst->use_list()) {
        if (use == nullptr) { return false; }
        auto *user = use->user();
        if (user == nullptr || !user->isa<Instruction>()) { return false; }
        auto *user_inst = static_cast<Instruction *>(user);
        if (user_inst->isa<PhiInst>()) {
            auto *phi = static_cast<PhiInst *>(user_inst);
            if (phi->parent_block() == merge) {
                // A merge-local PHI cannot reference the sunk instruction that
                // is placed after the PHIs.
                return false;
            }
            size_t index = 0u;
            if (!find_phi_incoming_index(phi, use, index)) { return false; }
            auto incoming = phi->incoming(index);
            auto *incoming_block = incoming.block;
            if (incoming_block == nullptr) { return false; }
            if (incoming_block == merge) { continue; }
            if (!dom.contains(merge) || !dom.contains(incoming_block) ||
                !dom.dominates(merge, incoming_block)) {
                return false;
            }
            continue;
        }
        auto *use_block = user_inst->parent_block();
        if (use_block == nullptr) { return false; }
        if (use_block == merge) { continue; }
        if (!dom.contains(merge) || !dom.contains(use_block) ||
            !dom.dominates(merge, use_block)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] Instruction *create_sunk_like(
    XIRBuilder &builder, Instruction *like,
    luisa::span<Value *const> operands) noexcept {
    switch (like->derived_instruction_tag()) {
        case DerivedInstructionTag::ARITHMETIC:
            return builder.call(like->type(),
                                static_cast<ArithmeticInst *>(like)->op(),
                                operands);
        case DerivedInstructionTag::CAST:
            return builder.cast_(like->type(),
                                 static_cast<CastInst *>(like)->op(),
                                 operands[0]);
        case DerivedInstructionTag::GEP:
            return builder.gep(like->type(), operands[0],
                               operands.subspan(1));
        case DerivedInstructionTag::RESOURCE_QUERY: {
            auto *query = static_cast<ResourceQueryInst *>(like);
            return builder.call(like->type(), query->op(), operands,
                                query->bindless_access());
        }
        default:
            return nullptr;
    }
}

void try_sink_merge(BasicBlock *merge, const DomTree &dom,
                    const GVNSinkOptions &options, GVNSinkInfo &info,
                    luisa::unordered_set<BasicBlock *> &rejected_diff_blocks,
                    bool &changed) noexcept {
    if (!dom.contains(merge) || !merge->is_terminated()) { return; }
    luisa::vector<BasicBlock *> preds;
    merge->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
        preds.emplace_back(pred);
    });
    if (preds.size() < 2u || preds.size() > options.max_predecessor_count) {
        return;
    }
    luisa::vector<Instruction *> ops;
    ops.reserve(preds.size());
    for (auto *pred : preds) {
        if (pred == merge || pred == nullptr || !pred->is_terminated() ||
            !dom.contains(pred)) {
            return;
        }
        auto *term = pred->terminator();
        if (!term->isa<BranchInst>()) { return; }
        if (static_cast<BranchInst *>(term)->target_block() != merge) {
            return;
        }
        auto *last = term->prev();
        if (last == nullptr || last->is_sentinel() || last->isa<PhiInst>() ||
            last->is_terminator()) {
            return;
        }
        if (!gvn_sink_candidate_kind_allowed(last)) { return; }
        ops.emplace_back(last);
    }
    auto *base = ops.front();
    auto base_tag = base->derived_instruction_tag();
    auto base_type = base->type();
    auto base_count = base->operand_count();
    for (size_t i = 1u; i < ops.size(); ++i) {
        auto *op = ops[i];
        if (op == base || op->derived_instruction_tag() != base_tag ||
            op->type() != base_type || op->operand_count() != base_count) {
            return;
        }
        switch (base_tag) {
            case DerivedInstructionTag::ARITHMETIC:
                if (static_cast<ArithmeticInst *>(op)->op() !=
                    static_cast<ArithmeticInst *>(base)->op()) {
                    return;
                }
                break;
            case DerivedInstructionTag::CAST:
                if (static_cast<CastInst *>(op)->op() !=
                    static_cast<CastInst *>(base)->op()) {
                    return;
                }
                break;
            case DerivedInstructionTag::RESOURCE_QUERY: {
                auto *query_a = static_cast<ResourceQueryInst *>(base);
                auto *query_b = static_cast<ResourceQueryInst *>(op);
                if (query_a->op() != query_b->op() ||
                    query_a->bindless_access() != query_b->bindless_access()) {
                    return;
                }
                break;
            }
            case DerivedInstructionTag::GEP:
                break;
            default:
                return;
        }
        for (size_t k = 0u; k < base_count; ++k) {
            auto *type_a = base->operand(k) == nullptr ?
                               nullptr :
                               base->operand(k)->type();
            auto *type_b = op->operand(k) == nullptr ?
                               nullptr :
                               op->operand(k)->type();
            if (type_a == nullptr || type_a != type_b) { return; }
        }
    }
    size_t differing_count = 0u;
    for (size_t k = 0u; k < base_count; ++k) {
        auto same = true;
        for (size_t i = 1u; i < ops.size(); ++i) {
            if (ops[i]->operand(k) != base->operand(k)) {
                same = false;
                break;
            }
        }
        if (!same) { ++differing_count; }
    }
    if (differing_count > options.max_differing_operands) {
        if (rejected_diff_blocks.emplace(merge).second) {
            ++info.rejected_operand_diff_count;
        }
        return;
    }
    // In valid SSA, the only uses a predecessor-tail instruction can have are
    // merge PHIs whose incoming value from that predecessor is the
    // instruction itself. Those PHIs collapse to the sunk value and are
    // removed together with the predecessor instructions.
    luisa::vector<PhiInst *> merge_phis;
    auto add_merge_phi = [&](PhiInst *phi) noexcept {
        for (auto *existing : merge_phis) {
            if (existing == phi) { return; }
        }
        merge_phis.emplace_back(phi);
    };
    for (auto *op : ops) {
        if (op->use_list().empty()) { return; }
        for (auto &&use : op->use_list()) {
            if (use == nullptr) { return; }
            auto *user = use->user();
            if (user == nullptr || !user->isa<PhiInst>()) { return; }
            auto *phi = static_cast<PhiInst *>(user);
            if (phi->parent_block() != merge) { return; }
            add_merge_phi(phi);
        }
    }
    if (merge_phis.empty()) { return; }
    for (auto *phi : merge_phis) {
        if (phi->incoming_count() != preds.size()) { return; }
        for (size_t j = 0u; j < preds.size(); ++j) {
            Value *incoming_value = nullptr;
            for (size_t k = 0u; k < phi->incoming_count(); ++k) {
                auto incoming = phi->incoming(k);
                if (incoming.block == preds[j]) {
                    incoming_value = incoming.value;
                    break;
                }
            }
            if (incoming_value == nullptr || incoming_value != ops[j]) {
                return;
            }
        }
        if (!gvn_sink_uses_dominated_by_merge(phi, merge, dom)) { return; }
    }
    auto *insert_before = first_non_phi_instruction(merge);
    if (insert_before == nullptr) { return; }

    XIRBuilder builder;
    luisa::vector<Value *> new_operands;
    new_operands.reserve(base_count);
    for (size_t k = 0u; k < base_count; ++k) {
        auto *value0 = base->operand(k);
        auto same = true;
        for (size_t i = 1u; i < ops.size(); ++i) {
            if (ops[i]->operand(k) != value0) {
                same = false;
                break;
            }
        }
        if (same) {
            new_operands.emplace_back(value0);
            continue;
        }
        builder.set_insertion_point(insert_before->prev());
        auto *phi = builder.phi(value0->type());
        for (size_t i = 0u; i < ops.size(); ++i) {
            phi->add_incoming(ops[i]->operand(k), preds[i]);
        }
        new_operands.emplace_back(phi);
        ++info.created_phi_count;
    }
    builder.set_insertion_point(insert_before->prev());
    auto *sunk = create_sunk_like(
        builder, base,
        luisa::span<Value *const>{new_operands.data(), new_operands.size()});
    if (sunk == nullptr) { return; }
    for (auto *phi : merge_phis) {
        phi->replace_all_uses_with(sunk);
        static_cast<void>(phi->remove_self());
    }
    for (auto *old : ops) {
        if (old->is_linked()) {
            static_cast<void>(old->remove_self());
        }
    }
    ++info.sunk_inst_count;
    changed = true;
}

void run_gvn_sink_on_definition(FunctionDefinition *def,
                                const GVNSinkOptions &options,
                                GVNSinkInfo &info) noexcept {
    if (def == nullptr || def->body_block() == nullptr) { return; }
    if (contains_structured_control_flow(def) ||
        memory_ssa_function_has_coro_ops(def)) {
        ++info.skipped_function_count;
        return;
    }
    auto dom = compute_dom_tree(
        def, {.compute_dominance_frontiers = false});
    if (dom.root() == nullptr) { return; }
    luisa::unordered_set<BasicBlock *> rejected_diff_blocks;
    for (size_t iteration = 0u; iteration < 32u; ++iteration) {
        auto changed = false;
        luisa::vector<BasicBlock *> blocks;
        def->traverse_basic_blocks([&](BasicBlock *block) noexcept {
            blocks.emplace_back(block);
        });
        for (auto *merge : blocks) {
            try_sink_merge(merge, dom, options, info, rejected_diff_blocks,
                           changed);
        }
        if (!changed) { break; }
    }
}

void run_gvn_hoist_on_definition(FunctionDefinition *def,
                                 const GVNHoistOptions &options,
                                 GVNHoistInfo &info) noexcept {
    if (def == nullptr || def->body_block() == nullptr) { return; }
    if (contains_structured_control_flow(def) ||
        memory_ssa_function_has_coro_ops(def)) {
        ++info.skipped_function_count;
        return;
    }
    auto dom = compute_dom_tree(def);
    if (dom.root() == nullptr) { return; }
    MemorySSA mssa;
    mssa.build(def, dom);
    const MemorySSA *mssa_ptr = mssa.is_valid() ? &mssa : nullptr;
    luisa::vector<BasicBlock *> blocks;
    def->traverse_basic_blocks([&](BasicBlock *block) noexcept {
        blocks.emplace_back(block);
    });
    for (auto *block : blocks) {
        try_hoist_branch(block, dom, mssa_ptr, options, info);
    }
}

}// namespace gvn_hoist_sink_detail

SinkInfo sink_pass_run_on_function(Function *function) noexcept {
    SinkInfo info;
    if (function == nullptr || !function->is_definition()) { return info; }
    gvn_hoist_sink_detail::run_sink_on_definition(
        static_cast<FunctionDefinition *>(function), info);
    return info;
}

SinkInfo sink_pass_run_on_module(Module *module, PassReport *report) noexcept {
    SinkInfo total;
    if (module != nullptr) {
        for (auto *function : module->function_list()) {
            if (!function->is_definition()) { continue; }
            auto info = sink_pass_run_on_function(function);
            total.sunk_inst_count += info.sunk_inst_count;
            total.rejected_deeper_loop_count += info.rejected_deeper_loop_count;
            total.skipped_function_count += info.skipped_function_count;
        }
    }
    if (report != nullptr) {
        report->set("sunk_inst", total.sunk_inst_count);
        report->set("rejected_deeper_loop", total.rejected_deeper_loop_count);
    }
    return total;
}

GVNHoistInfo gvn_hoist_pass_run_on_function(
    Function *function, GVNHoistOptions options) noexcept {
    GVNHoistInfo info;
    if (function == nullptr || !function->is_definition()) { return info; }
    gvn_hoist_sink_detail::run_gvn_hoist_on_definition(
        static_cast<FunctionDefinition *>(function), options, info);
    return info;
}

GVNHoistInfo gvn_hoist_pass_run_on_module(
    Module *module, PassReport *report, GVNHoistOptions options) noexcept {
    GVNHoistInfo total;
    if (module != nullptr) {
        for (auto *function : module->function_list()) {
            if (!function->is_definition()) { continue; }
            auto info = gvn_hoist_pass_run_on_function(function, options);
            total.hoisted_inst_count += info.hoisted_inst_count;
            total.budget_rejected_count += info.budget_rejected_count;
            total.skipped_function_count += info.skipped_function_count;
        }
    }
    if (report != nullptr) {
        report->set("hoisted_inst", total.hoisted_inst_count);
        report->set("budget_rejected", total.budget_rejected_count);
    }
    return total;
}

GVNSinkInfo gvn_sink_pass_run_on_function(
    Function *function, GVNSinkOptions options) noexcept {
    GVNSinkInfo info;
    if (function == nullptr || !function->is_definition()) { return info; }
    gvn_hoist_sink_detail::run_gvn_sink_on_definition(
        static_cast<FunctionDefinition *>(function), options, info);
    return info;
}

GVNSinkInfo gvn_sink_pass_run_on_module(
    Module *module, PassReport *report, GVNSinkOptions options) noexcept {
    GVNSinkInfo total;
    if (module != nullptr) {
        for (auto *function : module->function_list()) {
            if (!function->is_definition()) { continue; }
            auto info = gvn_sink_pass_run_on_function(function, options);
            total.sunk_inst_count += info.sunk_inst_count;
            total.created_phi_count += info.created_phi_count;
            total.rejected_operand_diff_count += info.rejected_operand_diff_count;
            total.skipped_function_count += info.skipped_function_count;
        }
    }
    if (report != nullptr) {
        report->set("sunk_inst", total.sunk_inst_count);
        report->set("created_phi", total.created_phi_count);
        report->set("rejected_operand_diff", total.rejected_operand_diff_count);
    }
    return total;
}

}// namespace luisa::compute::xir
