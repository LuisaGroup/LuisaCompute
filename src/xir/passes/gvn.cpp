#include <luisa/core/stl/hash.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/autodiff.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/clock.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/ray_query.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/alias_analysis.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/gvn.h>
#include <luisa/xir/passes/memory_ssa.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/core/stl/algorithm.h>

#include "coro_semantic_graph.h"
#include "../pointer_containers.h"
#include "helpers.h"
#include "memory_ssa_internal.h"

namespace luisa::compute::xir {

namespace detail {

struct GVNLeader {
    Instruction *inst;
    BasicBlock *block;
    uint64_t vn;
};

struct GVNState;

[[nodiscard]] static bool is_commutative_arithmetic(ArithmeticOp op,
                                                    const Type *type) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_BIT_AND:
        case ArithmeticOp::BINARY_BIT_OR:
        case ArithmeticOp::BINARY_BIT_XOR:
        case ArithmeticOp::BINARY_EQUAL:
        case ArithmeticOp::BINARY_NOT_EQUAL:
            return true;
        case ArithmeticOp::BINARY_ADD:
        case ArithmeticOp::BINARY_MUL:
        case ArithmeticOp::MIN:
        case ArithmeticOp::MAX: {
            while (type != nullptr &&
                   (type->is_vector() || type->is_array())) {
                type = type->element();
            }
            // Reordering strict floating-point operands can change NaN payload
            // selection and signed-zero results (notably min/max).
            return type != nullptr && (type->is_int() || type->is_uint());
        }
        default: return false;
    }
}

[[nodiscard]] static uint64_t hash_type(const Type *type, uint64_t seed) noexcept {
    if (type == nullptr) return seed;
    auto th = type->hash();
    return luisa::hash64(&th, sizeof(th), seed);
}

[[nodiscard]] static uint64_t hash_operand_vns(luisa::span<const uint64_t> vns, bool commutative, uint64_t seed) noexcept {
    if (commutative && vns.size() == 2) [[unlikely]] {
        auto a = vns[0];
        auto b = vns[1];
        if (a > b) luisa::swap(a, b);
        uint64_t pair[2] = {a, b};
        return luisa::hash64(pair, sizeof(pair), seed);
    }
    return luisa::hash64(vns.data(), vns.size() * sizeof(uint64_t), seed);
}

[[nodiscard]] static bool is_structurally_equal(Instruction *a, Instruction *b, GVNState &state) noexcept;

struct GVNState {
    detail::DensePointerMap<Value *, uint64_t> value_to_vn;
    luisa::unordered_map<uint64_t, luisa::vector<GVNLeader>> hash_to_leaders;
    uint64_t next_vn = 1;
    const DomTree *dom_tree = nullptr;
    const CoroSemanticGraph *coro_graph = nullptr;
    const MemorySSA *memory_ssa = nullptr;
    const FunctionAttrsAnalysis *function_attrs = nullptr;
    detail::DensePointerMap<Instruction *, MemoryAccess *> read_clobbers;
    size_t rejected_cross_suspend_count = 0u;

    [[nodiscard]] MemoryAccess *get_read_clobber(Instruction *inst) const noexcept {
        auto it = read_clobbers.find(inst);
        return it == read_clobbers.end() ? nullptr : it->second;
    }

    [[nodiscard]] uint64_t get_vn(Value *value) noexcept {
        if (value == nullptr) return 0;
        auto it = value_to_vn.find(value);
        if (it != value_to_vn.end()) return it->second;
        auto vn = next_vn++;
        value_to_vn.emplace(value, vn);
        return vn;
    }

    [[nodiscard]] luisa::fixed_vector<uint64_t, 8> get_operand_vns(Instruction *inst) noexcept {
        luisa::fixed_vector<uint64_t, 8> vns;
        vns.reserve(inst->operand_count());
        for (size_t i = 0; i < inst->operand_count(); ++i) {
            vns.push_back(get_vn(inst->operand(i)));
        }
        return vns;
    }

    [[nodiscard]] Instruction *find_leader(uint64_t hash, BasicBlock *block, Instruction *inst) noexcept {
        auto it = hash_to_leaders.find(hash);
        if (it == hash_to_leaders.end()) return nullptr;
        for (auto &leader : it->second) {
            auto dominates = coro_graph != nullptr ?
                                 coro_graph->dominates(leader.block, block) :
                                 dom_tree->dominates(leader.block, block);
            if (!dominates ||
                !is_structurally_equal(leader.inst, inst, *this)) {
                continue;
            }
            // Dominance proves semantic availability, but it does not model
            // the storage cost of a coroutine boundary. Replacing `inst` by a
            // leader on the other side of a suspend would create a new
            // cross-continuation use and force the leader into the frame.
            // Same-block leaders are always earlier in instruction order and
            // re-execute on every visit, even when the block is in a cycle.
            if (coro_graph != nullptr && leader.block != block &&
                coro_graph->may_cross_suspend_between(
                    leader.block, block)) {
                ++rejected_cross_suspend_count;
                continue;
            }
            return leader.inst;
        }
        return nullptr;
    }

    void record_leader(uint64_t hash, uint64_t vn, Instruction *inst, BasicBlock *block) noexcept {
        hash_to_leaders[hash].push_back({inst, block, vn});
    }
};

[[nodiscard]] static bool can_value_number(
    Instruction *inst, const FunctionAttrsAnalysis *attrs) noexcept {
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::ARITHMETIC:
        case DerivedInstructionTag::CAST:
        case DerivedInstructionTag::GEP:
            return true;
        case DerivedInstructionTag::RESOURCE_QUERY:
            return get_memory_info(inst, attrs).is_safe_to_value_number();
        case DerivedInstructionTag::CALL: {
            // Only value-number calls that are guaranteed pure and do not
            // read invocation-varying special registers.
            if (attrs == nullptr) { return false; }
            auto *call = static_cast<CallInst *>(inst);
            auto *fx = attrs->get(call->callee());
            return fx != nullptr && fx->is_pure() && !fx->uses_special_register;
        }
        // RAY_QUERY_OBJECT_READ reads mutable per-thread state that changes
        // after PROCEED/COMMIT/TERMINATE — not safe to value-number.
        case DerivedInstructionTag::RAY_QUERY_OBJECT_READ: [[fallthrough]];
        // RESOURCE_READ is disabled: without memory dependency analysis,
        // an intervening write could make two reads non-equivalent.
        case DerivedInstructionTag::RESOURCE_READ: [[fallthrough]];
        case DerivedInstructionTag::LOAD: [[fallthrough]];
        default: return false;
    }
}

[[nodiscard]] static bool is_structurally_equal(Instruction *a, Instruction *b, GVNState &state) noexcept {
    if (a == b) return true;
    if (a->derived_instruction_tag() != b->derived_instruction_tag()) return false;
    if (a->type() != b->type()) return false;
    if (a->operand_count() != b->operand_count()) return false;
    switch (a->derived_instruction_tag()) {
        case DerivedInstructionTag::ARITHMETIC: {
            auto ari_a = static_cast<ArithmeticInst *>(a);
            auto ari_b = static_cast<ArithmeticInst *>(b);
            if (ari_a->op() != ari_b->op()) return false;
            if (is_commutative_arithmetic(ari_a->op(), a->type()) &&
                a->operand_count() == 2) {
                auto a0 = state.get_vn(a->operand(0));
                auto a1 = state.get_vn(a->operand(1));
                auto b0 = state.get_vn(b->operand(0));
                auto b1 = state.get_vn(b->operand(1));
                return (a0 == b0 && a1 == b1) || (a0 == b1 && a1 == b0);
            }
            break;
        }
        case DerivedInstructionTag::CAST: {
            auto cast_a = static_cast<CastInst *>(a);
            auto cast_b = static_cast<CastInst *>(b);
            if (cast_a->op() != cast_b->op()) return false;
            break;
        }
        case DerivedInstructionTag::CALL: {
            auto call_a = static_cast<CallInst *>(a);
            auto call_b = static_cast<CallInst *>(b);
            if (call_a->callee() != call_b->callee()) return false;
            break;
        }
        case DerivedInstructionTag::RESOURCE_QUERY: {
            auto rq_a = static_cast<ResourceQueryInst *>(a);
            auto rq_b = static_cast<ResourceQueryInst *>(b);
            if (rq_a->op() != rq_b->op() ||
                rq_a->bindless_access() != rq_b->bindless_access()) {
                return false;
            }
            break;
        }
        case DerivedInstructionTag::RESOURCE_READ: {
            auto rr_a = static_cast<ResourceReadInst *>(a);
            auto rr_b = static_cast<ResourceReadInst *>(b);
            if (rr_a->op() != rr_b->op() ||
                rr_a->bindless_access() != rr_b->bindless_access()) {
                return false;
            }
            auto clobber_a = state.get_read_clobber(a);
            auto clobber_b = state.get_read_clobber(b);
            if (clobber_a == nullptr || clobber_a != clobber_b) {
                return false;
            }
            break;
        }
        case DerivedInstructionTag::RAY_QUERY_OBJECT_READ: {
            auto rq_a = static_cast<RayQueryObjectReadInst *>(a);
            auto rq_b = static_cast<RayQueryObjectReadInst *>(b);
            if (rq_a->op() != rq_b->op()) return false;
            break;
        }
        case DerivedInstructionTag::GEP:
            break;
        case DerivedInstructionTag::LOAD: {
            auto clobber_a = state.get_read_clobber(a);
            auto clobber_b = state.get_read_clobber(b);
            if (clobber_a == nullptr || clobber_a != clobber_b) {
                return false;
            }
            break;
        }
        default:
            return false;
    }
    for (size_t i = 0; i < a->operand_count(); ++i) {
        if (state.get_vn(a->operand(i)) != state.get_vn(b->operand(i))) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] static uint64_t compute_instruction_hash(Instruction *inst, GVNState &state) noexcept {
    auto tag = inst->derived_instruction_tag();
    uint64_t h = luisa::hash64(&tag, sizeof(tag), hash64_default_seed);
    h = hash_type(inst->type(), h);
    switch (tag) {
        case DerivedInstructionTag::ARITHMETIC: {
            auto ari = static_cast<ArithmeticInst *>(inst);
            auto op = ari->op();
            h = luisa::hash64(&op, sizeof(op), h);
            auto vns = state.get_operand_vns(inst);
            h = hash_operand_vns(vns, is_commutative_arithmetic(op, inst->type()), h);
            break;
        }
        case DerivedInstructionTag::CAST: {
            auto cast = static_cast<CastInst *>(inst);
            auto op = cast->op();
            h = luisa::hash64(&op, sizeof(op), h);
            auto vns = state.get_operand_vns(inst);
            h = hash_operand_vns(vns, false, h);
            break;
        }
        case DerivedInstructionTag::GEP: {
            auto vns = state.get_operand_vns(inst);
            h = hash_operand_vns(vns, false, h);
            break;
        }
        case DerivedInstructionTag::LOAD: {
            auto *clobber = state.get_read_clobber(inst);
            auto id = clobber == nullptr ? uint32_t{0u} : clobber->id();
            h = luisa::hash64(&id, sizeof(id), h);
            auto vns = state.get_operand_vns(inst);
            h = hash_operand_vns(vns, false, h);
            break;
        }
        case DerivedInstructionTag::RESOURCE_READ: {
            auto *read = static_cast<ResourceReadInst *>(inst);
            auto op = read->op();
            h = luisa::hash64(&op, sizeof(op), h);
            auto access = read->bindless_access().encoded();
            h = luisa::hash64(&access, sizeof(access), h);
            auto *clobber = state.get_read_clobber(inst);
            auto id = clobber == nullptr ? uint32_t{0u} : clobber->id();
            h = luisa::hash64(&id, sizeof(id), h);
            auto vns = state.get_operand_vns(inst);
            h = hash_operand_vns(vns, false, h);
            break;
        }
        case DerivedInstructionTag::RESOURCE_QUERY: {
            auto rq = static_cast<ResourceQueryInst *>(inst);
            auto op = rq->op();
            h = luisa::hash64(&op, sizeof(op), h);
            auto access = rq->bindless_access().encoded();
            h = luisa::hash64(&access, sizeof(access), h);
            auto vns = state.get_operand_vns(inst);
            h = hash_operand_vns(vns, false, h);
            break;
        }
        case DerivedInstructionTag::CALL: {
            auto *call = static_cast<CallInst *>(inst);
            auto *callee = call->callee();
            h = luisa::hash64(&callee, sizeof(callee), h);
            auto vns = state.get_operand_vns(inst);
            h = hash_operand_vns(vns, false, h);
            break;
        }
        default: break;
    }
    return h;
}

static void process_instruction_for_gvn(Instruction *inst, BasicBlock *block, GVNState &state, GVNInfo &info) noexcept {
    if (inst->type() == nullptr) return;
    if (!can_value_number(inst, state.function_attrs)) {
        if (state.memory_ssa == nullptr) return;
        MemoryPartition partition{};
        if (!memory_ssa_is_dedup_candidate_read(inst, partition)) return;
        auto *access = state.memory_ssa->get_access(inst, partition);
        if (access == nullptr ||
            access->kind() != MemoryAccessKind::USE) {
            return;
        }
        auto *clobber = state.memory_ssa->get_clobbering_access(access);
        if (clobber == nullptr) return;
        state.read_clobbers.emplace(inst, clobber);
    }
    auto hash = compute_instruction_hash(inst, state);
    if (auto leader = state.find_leader(hash, block, inst)) {
        // A shared instruction is not a unique metadata owner. Keep either
        // instruction distinct when the duplicate or the leader is annotated:
        // otherwise the leader's source identity would also be assigned to an
        // occurrence that originally had no such metadata.
        if (inst->metadata_list().empty() &&
            leader->metadata_list().empty()) {
            inst->replace_all_uses_with(leader);
            ++info.replaced_inst_count;
        }
        auto leader_vn = state.value_to_vn[leader];
        state.value_to_vn[inst] = leader_vn;
    } else {
        auto vn = state.next_vn++;
        state.record_leader(hash, vn, inst, block);
        state.value_to_vn[inst] = vn;
    }
}

[[nodiscard]] static bool is_safe_to_remove(
    Instruction *inst, const FunctionAttrsAnalysis *attrs) noexcept {
    auto info = get_memory_info(inst, attrs);
    if (info.is_removable_if_unused()) return true;
    if (inst->derived_instruction_tag() == DerivedInstructionTag::AUTODIFF_INTRINSIC) {
        auto intrinsic = static_cast<AutodiffIntrinsicInst *>(inst);
        return intrinsic->op() == AutodiffIntrinsicOp::AUTODIFF_GRADIENT;
    }
    return false;
}

static void gvn_pass_on_function(
    Function *function, GVNInfo &info,
    const FunctionAttrsAnalysis *attrs) noexcept;

[[nodiscard]] static bool instruction_available_in_block(
    Value *value, BasicBlock *block, const DomTree &dom_tree) noexcept {
    if (value == nullptr) { return false; }
    if (!value->isa<Instruction>()) { return true; }
    auto *inst = static_cast<Instruction *>(value);
    auto *inst_block = inst->parent_block();
    if (inst_block == nullptr) { return false; }
    if (inst_block == block) { return !inst->is_terminator(); }
    return dom_tree.contains(inst_block) && dom_tree.contains(block) &&
           dom_tree.dominates(inst_block, block);
}

[[nodiscard]] static bool instruction_dominates_block_end(
    Instruction *inst, BasicBlock *block, const DomTree &dom_tree) noexcept {
    if (inst == nullptr || block == nullptr) { return false; }
    auto *inst_block = inst->parent_block();
    if (inst_block == nullptr) { return false; }
    if (inst_block == block) { return !inst->is_terminator(); }
    return dom_tree.contains(inst_block) && dom_tree.contains(block) &&
           dom_tree.dominates(inst_block, block);
}

[[nodiscard]] static bool loads_have_same_address(LoadInst *a, LoadInst *b) noexcept {
    return a != nullptr && b != nullptr && a->type() == b->type() &&
           a->variable() == b->variable();
}

// Conservative Load PRE: only for LOCAL/SHARED alloca loads whose address is
// a static constant in-bounds GEP path. Given a merge block M whose load's
// clobbering access is a MemoryPhi in M, if an equivalent value (an identical
// load or a MustAlias store) is available on every predecessor except one P,
// and P has M as its single successor, insert the load in P and replace the
// load in M with a phi. Global buffer reads are never speculated.
static void perform_conservative_load_pre(FunctionDefinition *def,
                                          const DomTree &dom_tree,
                                          MemorySSA &mssa,
                                          GVNInfo &info) noexcept {
    struct Candidate {
        LoadInst *load;
        MemoryAccess *clobber;
        MemoryPartition partition;
        BasicBlock *block;
    };
    luisa::vector<Candidate> candidates;
    def->traverse_basic_blocks(
        BasicBlockTraversalOrder::REVERSE_POST_ORDER,
        [&](BasicBlock *block) noexcept {
            for (auto *inst : block->instructions()) {
                if (!inst->isa<LoadInst>()) { continue; }
                auto *load = static_cast<LoadInst *>(inst);
                if (!load->metadata_list().empty()) { continue; }
                MemoryPartition partition{};
                if (!memory_ssa_is_dedup_candidate_read(inst, partition)) { continue; }
                if (partition != MemoryPartition::LOCAL &&
                    partition != MemoryPartition::SHARED) {
                    continue;
                }
                AllocaInst *base_alloca = nullptr;
                if (!memory_ssa_pointer_is_static_in_bounds(load->variable(), base_alloca)) {
                    continue;
                }
                if (base_alloca == nullptr ||
                    base_alloca->is_shared() != (partition == MemoryPartition::SHARED)) {
                    continue;
                }
                auto *access = mssa.get_access(inst, partition);
                if (access == nullptr || access->kind() != MemoryAccessKind::USE) { continue; }
                auto *clobber = mssa.get_clobbering_access(access);
                if (clobber == nullptr ||
                    clobber->kind() != MemoryAccessKind::PHI ||
                    clobber->block() != block) {
                    continue;
                }
                candidates.emplace_back(Candidate{load, clobber, partition, block});
            }
        });
    for (auto &candidate : candidates) {
        auto *load = candidate.load;
        auto *block = candidate.block;
        if (load == nullptr || !load->is_linked() || load->parent_block() != block) { continue; }
        if (load->use_list().empty()) { continue; }
        auto *phi = candidate.clobber;
        if (phi->incoming_count() < 2u) { continue; }
        // The replacement phi must list exactly the CFG predecessors. Memory
        // phis only track dominator-tree-reachable predecessors, so fail
        // closed when an unreachable predecessor edge exists.
        auto all_predecessors_reachable = true;
        block->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
            if (!dom_tree.contains(pred)) { all_predecessors_reachable = false; }
        });
        if (!all_predecessors_reachable) { continue; }
        BasicBlock *missing_pred = nullptr;
        detail::DensePointerMap<BasicBlock *, Value *> pred_values;
        auto failed = false;
        for (size_t i = 0u; i < phi->incoming_count(); ++i) {
            auto incoming = phi->incoming(i);
            auto *pred = incoming.block;
            if (pred == nullptr || !dom_tree.contains(pred)) {
                failed = true;
                break;
            }
            auto *path_clobber = mssa.resolve_clobbering_access_from(
                incoming.access, load, 64u);
            if (path_clobber == nullptr) {
                failed = true;
                break;
            }
            Value *available = nullptr;
            if (path_clobber->kind() == MemoryAccessKind::DEF &&
                !path_clobber->is_clobber_all()) {
                auto *def_inst = path_clobber->instruction();
                MemoryPartition write_partition{};
                if (def_inst != nullptr &&
                    memory_ssa_is_forwardable_write(def_inst, write_partition) &&
                    write_partition == candidate.partition &&
                    alias_analysis_query(def_inst, load) == AliasResult::MustAlias &&
                    instruction_dominates_block_end(def_inst, pred, dom_tree)) {
                    auto *written = memory_ssa_written_value(def_inst);
                    if (written != nullptr && written->type() == load->type()) {
                        available = written;
                    }
                }
            }
            if (available == nullptr) {
                luisa::vector<Instruction *> pred_insts;
                for (auto *inst : pred->instructions()) {
                    pred_insts.emplace_back(inst);
                }
                for (auto it = pred_insts.rbegin(); it != pred_insts.rend(); ++it) {
                    auto *candidate_inst = *it;
                    if (!candidate_inst->isa<LoadInst>()) { continue; }
                    auto *other_load = static_cast<LoadInst *>(candidate_inst);
                    if (other_load == load || !other_load->metadata_list().empty() ||
                        !loads_have_same_address(other_load, load)) {
                        continue;
                    }
                    auto *other_access = mssa.get_access(other_load, candidate.partition);
                    if (other_access == nullptr ||
                        other_access->kind() != MemoryAccessKind::USE) {
                        continue;
                    }
                    if (mssa.get_clobbering_access(other_access) == path_clobber) {
                        available = other_load;
                        break;
                    }
                }
            }
            if (available == nullptr) {
                if (missing_pred != nullptr) {
                    failed = true;
                    break;
                }
                missing_pred = pred;
            } else {
                pred_values.emplace(pred, available);
            }
        }
        if (failed || missing_pred == nullptr) { continue; }
        if (missing_pred == block || !dom_tree.contains(missing_pred)) { continue; }
        // The load is inserted at the end of the missing predecessor: it must
        // have the merge block as its only successor so it does not execute on
        // any other edge, and it must end with a plain branch terminator.
        size_t successor_count = 0u;
        BasicBlock *only_successor = nullptr;
        missing_pred->traverse_successors(false, [&](BasicBlock *succ) noexcept {
            ++successor_count;
            only_successor = succ;
        });
        if (successor_count != 1u || only_successor != block) { continue; }
        if (!missing_pred->is_terminated()) { continue; }
        auto *terminator = missing_pred->terminator();
        if (!terminator->isa<BranchInst>() &&
            !terminator->isa<ConditionalBranchInst>()) {
            continue;
        }
        // The address operand must be available at the end of the missing
        // predecessor (the static in-bounds proof only covers the alloca base
        // and constant indices, not a GEP defined inside the merge block).
        if (!instruction_available_in_block(load->variable(), missing_pred, dom_tree)) {
            continue;
        }
        luisa::vector<PhiIncoming> incomings;
        incomings.reserve(phi->incoming_count());
        auto complete = true;
        for (size_t i = 0u; i < phi->incoming_count(); ++i) {
            auto *pred = phi->incoming(i).block;
            if (pred == missing_pred) {
                incomings.emplace_back(PhiIncoming{load, pred});
                continue;
            }
            auto iter = pred_values.find(pred);
            if (iter == pred_values.end()) {
                complete = false;
                break;
            }
            incomings.emplace_back(PhiIncoming{iter->second, pred});
        }
        if (!complete) { continue; }
        XIRBuilder builder;
        builder.set_insertion_point(terminator->prev());
        auto *new_load = builder.load(load->type(), load->variable());
        // Replace the pending phi incoming with the freshly inserted load.
        for (auto &incoming : incomings) {
            if (incoming.block == missing_pred) {
                incoming.value = new_load;
                break;
            }
        }
        builder.set_insertion_point(block->instructions().head_sentinel());
        auto *new_phi = builder.phi(load->type(), incomings);
        load->replace_all_uses_with(new_phi);
        load->remove_self();
        ++info.replaced_inst_count;
        ++info.removed_inst_count;
    }
}

static void gvn_pass_on_function(
    Function *function, GVNInfo &info,
    const FunctionAttrsAnalysis *attrs) noexcept {
    if (function == nullptr || !function->is_definition()) return;
    auto def = static_cast<FunctionDefinition *>(function);
    if (def->body_block() == nullptr) return;
    auto use_memory_ssa = !contains_structured_control_flow(def) &&
                          !memory_ssa_function_has_coro_ops(def);
    auto dom_tree = compute_dom_tree(
        function, {.compute_dominance_frontiers = use_memory_ssa});
    CoroSemanticGraph coro_graph{def};
    MemorySSA memory_ssa;
    if (use_memory_ssa) {
        memory_ssa.build(def, dom_tree, attrs);
    }
    GVNState state;
    state.dom_tree = &dom_tree;
    state.coro_graph = coro_graph.valid() ? &coro_graph : nullptr;
    state.memory_ssa = memory_ssa.is_valid() ? &memory_ssa : nullptr;
    state.function_attrs = attrs;
    luisa::vector<BasicBlock *> blocks;
    if (coro_graph.valid()) {
        blocks.reserve(coro_graph.block_count());
        for (size_t i = 0u; i < coro_graph.block_count(); ++i) {
            blocks.emplace_back(coro_graph.block(i));
        }
    } else {
        def->traverse_basic_blocks(
            BasicBlockTraversalOrder::REVERSE_POST_ORDER,
            [&](BasicBlock *block) noexcept {
                blocks.emplace_back(block);
            });
    }
    for (auto *block : blocks) {
        luisa::vector<Instruction *> insts;
        block->traverse_instructions([&](Instruction *inst) noexcept {
            if (!inst->isa<PhiInst>()) insts.push_back(inst);
        });
        for (auto inst : insts) {
            if (inst->isa<PhiInst>()) continue;
            process_instruction_for_gvn(inst, block, state, info);
        }
    }
    info.rejected_cross_suspend_count +=
        state.rejected_cross_suspend_count;
    luisa::vector<Instruction *> to_remove;
    for (auto *block : blocks) {
        block->traverse_instructions([&](Instruction *inst) noexcept {
            if (inst->type() != nullptr && inst->use_list().empty() &&
                !inst->is_terminator() && is_safe_to_remove(inst, attrs)) {
                to_remove.push_back(inst);
            }
        });
    }
    for (auto *inst : to_remove) {
        inst->remove_self();
        ++info.removed_inst_count;
    }
    // Coalesce phis that GVN's value-numbering reduced to a single source
    // (typical after mem2reg + GVN finds equivalent incoming values). The
    // generic helper currently accepts an ordinary-CFG DomTree, so resume
    // components outside that tree are deliberately left to post-split
    // cleanup rather than applying an invalid dominance proof.
    bool changed;
    do {
        changed = false;
        luisa::vector<PhiInst *> phis;
        for (auto *block : blocks) {
            block->traverse_instructions([&](Instruction *inst) noexcept {
                if (inst->isa<PhiInst>()) {
                    phis.push_back(static_cast<PhiInst *>(inst));
                }
            });
        }
        for (auto *phi : phis) {
            if (dom_tree.contains(phi->parent_block()) &&
                simplify_phi_instruction(phi, &dom_tree)) {
                ++info.removed_inst_count;
                changed = true;
            }
        }
    } while (changed);
    if (state.memory_ssa != nullptr) {
        if (!to_remove.empty()) {
            memory_ssa.build(def, dom_tree, attrs);
        }
        if (memory_ssa.is_valid()) {
            perform_conservative_load_pre(def, dom_tree, memory_ssa, info);
        }
    }
}

}// namespace detail

namespace {

[[nodiscard]] bool gvn_function_has_call_instruction(Function *function) noexcept {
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

}// namespace

GVNInfo gvn_pass_run_on_function(Function *function) noexcept {
    GVNInfo info;
    FunctionAttrsAnalysis local_attrs;
    const FunctionAttrsAnalysis *attrs = nullptr;
    if (function != nullptr && function->parent_module() != nullptr &&
        gvn_function_has_call_instruction(function)) {
        local_attrs.analyze(function->parent_module());
        attrs = &local_attrs;
    }
    detail::gvn_pass_on_function(function, info, attrs);
    return info;
}

GVNInfo gvn_pass_run_on_module(Module *module, PassReport *report) noexcept {
    GVNInfo info;
    if (module != nullptr) {
        FunctionAttrsAnalysis attrs;
        const FunctionAttrsAnalysis *attrs_ptr = nullptr;
        if (module_has_any_call(module)) {
            attrs.analyze(module);
            attrs_ptr = &attrs;
        }
        for (auto f : module->function_list()) {
            auto sub = GVNInfo{};
            detail::gvn_pass_on_function(f, sub, attrs_ptr);
            info.replaced_inst_count += sub.replaced_inst_count;
            info.removed_inst_count += sub.removed_inst_count;
            info.rejected_cross_suspend_count +=
                sub.rejected_cross_suspend_count;
        }
    }
    if (report != nullptr) {
        report->set("replaced_inst", info.replaced_inst_count);
        report->set("removed_inst", info.removed_inst_count);
        report->set("rejected_cross_suspend",
                    info.rejected_cross_suspend_count);
    }
    return info;
}

}// namespace luisa::compute::xir
