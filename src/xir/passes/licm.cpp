#include <luisa/core/stl/algorithm.h>
#include <luisa/xir/passes/licm.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/module.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/resource.h>

#include "helpers.h"
#include "natural_loop.h"

namespace luisa::compute::xir {

namespace {

[[nodiscard]] bool is_global_invariant_value(Value *value) noexcept {
    if (value == nullptr) { return false; }
    switch (value->derived_value_tag()) {
        case DerivedValueTag::CONSTANT:
        case DerivedValueTag::ARGUMENT:
        case DerivedValueTag::SPECIAL_REGISTER:
        case DerivedValueTag::UNDEFINED: return true;
        default: return false;
    }
}

// A bitwise cast is a total, representation-preserving operation. Numeric
// casts are not all total: in particular, an out-of-range float-to-integer
// cast can be undefined in source/LLVM backends. Integer-to-float and other
// non-aggregate static casts are total and may be speculated onto a zero-trip
// loop path.
[[nodiscard]] bool is_safe_to_speculate(Instruction *inst) noexcept {
    if (inst->isa<CastInst>()) {
        auto *cast = static_cast<CastInst *>(inst);
        if (cast->op() == CastOp::BITWISE_CAST) { return true; }
        if (cast->op() != CastOp::STATIC_CAST) { return false; }
        auto *source = cast->value() == nullptr ? nullptr : cast->value()->type();
        auto *target = cast->type();
        if (source == nullptr || target == nullptr) { return false; }
        if (source->is_matrix() || target->is_matrix() ||
            source->is_array() || target->is_array() ||
            source->is_structure() || target->is_structure()) {
            return false;
        }
        auto source_is_float = source->is_float_or_float_vector();
        auto target_is_integer = target->is_int_or_int_vector() ||
                                 target->is_uint_or_uint_vector();
        return !(source_is_float && target_is_integer);
    }
    // XIR GEP permits dynamic aggregate indices. Materializing an out-of-range
    // address can be undefined even if the loop body (and the eventual
    // dereference) never executes. A future version may hoist a GEP after
    // proving every index in range.
    if (inst->isa<GEPInst>()) { return false; }
    if (inst->isa<ResourceQueryInst>()) {
        // Only direct-resource metadata queries are total under the XIR
        // resource-binding contract. Bindless queries can index an invalid
        // slot, and sampling queries can carry derivative/control-flow
        // requirements; neither may be speculated onto a zero-trip path merely
        // because the operation has no memory side effect.
        switch (static_cast<ResourceQueryInst *>(inst)->op()) {
            case ResourceQueryOp::BUFFER_SIZE:
            case ResourceQueryOp::BYTE_BUFFER_SIZE:
            case ResourceQueryOp::TEXTURE2D_SIZE:
            case ResourceQueryOp::TEXTURE3D_SIZE:
            case ResourceQueryOp::BUFFER_DEVICE_ADDRESS:
            case ResourceQueryOp::LOCAL_DEVICE_ADDRESS:
                return true;
            default: return false;
        }
    }
    // Keep the speculative set explicit. A future side-effect-free
    // instruction is not automatically total on every operand.
    if (!inst->isa<ArithmeticInst>()) { return false; }
    // LICM moves body instructions before the loop condition, so even a loop
    // with zero iterations will evaluate them. Keep operations with undefined
    // operands in place until the IR has explicit poison/trap semantics.
    return is_arithmetic_op_safe_to_speculate(
        static_cast<ArithmeticInst *>(inst)->op());
}

// Explicit exclusion list for operations that require all active invocations
// to execute together, observe mutable/non-deterministic state, or have side
// effects. `get_memory_info()` already models these conservatively; this list
// keeps the convergence contract fail-closed even if a future memory-effect
// classification changes.
[[nodiscard]] bool is_forbidden_to_hoist(Instruction *inst) noexcept {
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::THREAD_GROUP:
        case DerivedInstructionTag::CLOCK:
        case DerivedInstructionTag::CALL:
        case DerivedInstructionTag::ATOMIC:
        case DerivedInstructionTag::RESOURCE_READ:
        case DerivedInstructionTag::RESOURCE_WRITE:
        case DerivedInstructionTag::RAY_QUERY_OBJECT_READ:
        case DerivedInstructionTag::RAY_QUERY_OBJECT_WRITE:
        case DerivedInstructionTag::RAY_QUERY_LOOP:
        case DerivedInstructionTag::RAY_QUERY_DISPATCH:
        case DerivedInstructionTag::RAY_QUERY_PIPELINE:
        case DerivedInstructionTag::AUTODIFF_SCOPE:
        case DerivedInstructionTag::AUTODIFF_INTRINSIC:
        case DerivedInstructionTag::PRINT:
        case DerivedInstructionTag::ASSERT:
        case DerivedInstructionTag::ASSUME:
        case DerivedInstructionTag::DEBUG_BREAK:
        case DerivedInstructionTag::OUTLINE:
        case DerivedInstructionTag::RASTER_DISCARD:
        case DerivedInstructionTag::CORO_SUSPEND:
        case DerivedInstructionTag::CORO_RESUME:
        case DerivedInstructionTag::CORO_TERMINATE:
        case DerivedInstructionTag::LOAD:
        case DerivedInstructionTag::STORE:
        case DerivedInstructionTag::ALLOCA:
        case DerivedInstructionTag::PHI: return true;
        case DerivedInstructionTag::RESOURCE_QUERY: {
            switch (static_cast<ResourceQueryInst *>(inst)->op()) {
                case ResourceQueryOp::RAY_TRACING_QUERY_ALL:
                case ResourceQueryOp::RAY_TRACING_QUERY_ANY:
                case ResourceQueryOp::RAY_TRACING_QUERY_ALL_MOTION_BLUR:
                case ResourceQueryOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR:
                    return true;
                default: return false;
            }
        }
        default: return false;
    }
}

[[nodiscard]] bool block_has_coro_boundary(const BasicBlock *block) noexcept {
    if (block == nullptr) { return false; }
    for (auto *inst : block->instructions()) {
        switch (inst->derived_instruction_tag()) {
            case DerivedInstructionTag::CORO_SUSPEND:
            case DerivedInstructionTag::CORO_RESUME:
            case DerivedInstructionTag::CORO_TERMINATE:
                return true;
            default: break;
        }
    }
    return false;
}

[[nodiscard]] bool inst_may_early_exit_or_trap(const Instruction *inst) noexcept {
    if (inst == nullptr) { return true; }
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::CALL:
        case DerivedInstructionTag::ASSERT:
        case DerivedInstructionTag::RASTER_DISCARD:
        case DerivedInstructionTag::UNREACHABLE:
        case DerivedInstructionTag::DEBUG_BREAK:
        case DerivedInstructionTag::RETURN:
        case DerivedInstructionTag::CORO_SUSPEND:
        case DerivedInstructionTag::CORO_RESUME:
        case DerivedInstructionTag::CORO_TERMINATE:
            return true;
        default: return false;
    }
}

[[nodiscard]] bool block_may_early_exit_or_trap(const BasicBlock *block) noexcept {
    if (block == nullptr) { return true; }
    for (auto *inst : block->instructions()) {
        if (inst_may_early_exit_or_trap(inst)) { return true; }
    }
    return false;
}

void collect_loop_body_blocks(BasicBlock *body, BasicBlock *update,
                              BasicBlock *prepare, BasicBlock *merge,
                              luisa::unordered_set<BasicBlock *> &out) noexcept {
    luisa::vector<BasicBlock *> worklist;
    auto enqueue = [&](BasicBlock *bb) {
        if (bb && bb != prepare && bb != merge && out.insert(bb).second) {
            worklist.push_back(bb);
        }
    };
    if (body) { enqueue(body); }
    if (update) { enqueue(update); }
    while (!worklist.empty()) {
        auto *bb = worklist.back();
        worklist.pop_back();
        if (!bb->is_terminated()) { continue; }
        bb->traverse_successors(false, [&](BasicBlock *succ) { enqueue(succ); });
    }
}

struct PreparedLoop {
    BasicBlock *prepare{nullptr};
    Instruction *prep_term{nullptr};
    luisa::unordered_set<BasicBlock *> body_blocks;
    luisa::vector<BasicBlock *> ordered_body_blocks;
};

// Collect the hoistable candidate list in deterministic block order and move
// the instructions into `insert_before` in dependency order. Returns false
// without mutating malformed input when the intra-set dependency graph has a
// cycle.
[[nodiscard]] bool hoist_candidates(luisa::vector<Instruction *> &candidates,
                                    Instruction *insert_before,
                                    LICMInfo &info,
                                    bool plain_cfg) noexcept {
    if (candidates.empty()) { return false; }
    luisa::unordered_set<Instruction *> remaining;
    remaining.reserve(candidates.size());
    for (auto *inst : candidates) { remaining.emplace(inst); }
    luisa::vector<Instruction *> to_hoist;
    to_hoist.reserve(candidates.size());
    while (!remaining.empty()) {
        auto made_progress = false;
        for (auto *inst : candidates) {
            if (!remaining.contains(inst)) { continue; }
            auto ready = true;
            for (size_t i = 0u; i < inst->operand_count(); ++i) {
                auto *operand = inst->operand(i);
                if (operand != nullptr && operand->isa<Instruction>() &&
                    remaining.contains(static_cast<Instruction *>(operand))) {
                    ready = false;
                    break;
                }
            }
            if (ready) {
                remaining.erase(inst);
                to_hoist.emplace_back(inst);
                made_progress = true;
            }
        }
        // Valid SSA cannot contain a non-phi instruction dependency cycle. Do
        // not partially mutate malformed input if one is nevertheless present.
        if (!made_progress) { return false; }
    }
    if (to_hoist.empty()) { return false; }
    for (auto *inst : to_hoist) {
        auto m = inst->remove_self();
        insert_before->insert_before_self(std::move(m));
        info.hoisted_count++;
        if (plain_cfg) {
            info.hoisted_plain_cfg_count++;
        } else {
            info.hoisted_structured_count++;
        }
    }
    return true;
}

void licm_on_loop(const PreparedLoop &loop,
                  const luisa::unordered_set<BasicBlock *> &reachable_blocks,
                  LICMInfo &info) noexcept {
    auto *prepare = loop.prepare;
    auto *prep_term = loop.prep_term;
    auto &loop_body_blocks = loop.body_blocks;
    auto &ordered_body_blocks = loop.ordered_body_blocks;
    if (ordered_body_blocks.empty()) { return; }

    // Instructions in reachable blocks outside `prepare` and `loop_body_blocks`
    // are loop-invariant without materializing an O(|function|) set per loop.
    luisa::unordered_set<Instruction *> local_invariant;
    auto is_operand_invariant = [&](Value *op) noexcept -> bool {
        if (is_global_invariant_value(op)) { return true; }
        if (op != nullptr && op->isa<Instruction>()) {
            auto *op_inst = static_cast<Instruction *>(op);
            auto *op_bb = op_inst->parent_block();
            if (op_bb != prepare && !loop_body_blocks.contains(op_bb)) {
                return op_bb != nullptr && reachable_blocks.contains(op_bb);
            }
            return local_invariant.contains(op_inst);
        }
        return false;
    };
    auto all_operands_invariant = [&](Instruction *inst) noexcept -> bool {
        for (size_t i = 0u; i < inst->operand_count(); ++i) {
            if (!is_operand_invariant(inst->operand(i))) { return false; }
        }
        return true;
    };

    bool changed = true;
    while (changed) {
        changed = false;
        auto try_mark = [&](Instruction *inst) {
            if (local_invariant.contains(inst)) { return; }
            if (inst->is_terminator()) { return; }
            if (inst->isa<PhiInst>()) { return; }
            if (inst->isa<AllocaInst>()) { return; }
            if (!all_operands_invariant(inst)) { return; }
            auto *bb = inst->parent_block();
            // Values already defined in the prepare block are loop-invariant
            // roots even when their defining instruction is a memory operation;
            // only instructions moved out of the loop body are constrained.
            bool can_hoist = false;
            if (bb == prepare) {
                can_hoist = true;
            } else {
                if (is_forbidden_to_hoist(inst)) { return; }
                auto mem = get_memory_info(inst);
                // Moving a memory read from the body into prepare speculates it before
                // the loop condition and also requires alias/clobber analysis. Keep
                // memory operations in place until the pass can prove both properties.
                can_hoist = mem.is_pure() && is_safe_to_speculate(inst);
            }
            if (can_hoist) {
                local_invariant.insert(inst);
                changed = true;
            }
        };
        for (auto *inst : prepare->instructions()) { try_mark(inst); }
        for (auto *bb : ordered_body_blocks) {
            for (auto *inst : bb->instructions()) { try_mark(inst); }
        }
    }

    if (local_invariant.empty()) { return; }

    // Collect candidates in the stable function-owned block/instruction order,
    // then topologically order their intra-set dependencies.
    luisa::vector<Instruction *> candidates;
    for (auto *bb : ordered_body_blocks) {
        for (auto *inst : bb->instructions()) {
            if (local_invariant.contains(inst) && !inst->is_terminator()) {
                candidates.emplace_back(inst);
            }
        }
    }
    (void)hoist_candidates(candidates, prep_term, info, false);
}

struct PreparedPlainLoop {
    const NaturalLoop *loop{nullptr};
    luisa::vector<BasicBlock *> ordered_blocks;
};

[[nodiscard]] bool licm_on_plain_cfg_loop(const PreparedPlainLoop &prepared,
                                          const DomTree &dom_tree,
                                          LICMInfo &info) noexcept {
    auto &loop = *prepared.loop;
    auto *header = loop.header;
    auto *preheader = loop.preheader;
    if (header == nullptr || preheader == nullptr) { return false; }
    // A plain-CFG hoist target must be a unique outside predecessor that ends
    // with an unconditional branch to the header. Natural loop discovery sets
    // `preheader` only for a unique outside predecessor with the header as its
    // sole successor; require the branch form explicitly so a coroutine
    // suspension terminator or a conditional edge can never become a hoist
    // target.
    if (!preheader->is_terminated()) { return false; }
    auto *preheader_terminator = preheader->terminator();
    if (!preheader_terminator->isa<BranchInst>()) { return false; }
    if (static_cast<BranchInst *>(preheader_terminator)->target_block() != header) {
        return false;
    }
    if (!dom_tree.contains(preheader) || !dom_tree.contains(header) ||
        !dom_tree.dominates(preheader, header)) {
        return false;
    }

    luisa::unordered_set<BasicBlock *> loop_blocks;
    loop_blocks.emplace(header);
    for (auto *bb : loop.body_blocks) { loop_blocks.emplace(bb); }

    // Never move a value across a coroutine suspension boundary, and do not
    // hoist out of a loop that directly contains suspend/resume/terminate
    // instructions or whose exits carry a suspension state machine.
    if (block_has_coro_boundary(preheader)) { return false; }
    for (auto *bb : loop_blocks) {
        if (block_has_coro_boundary(bb)) { return false; }
    }
    for (auto *bb : loop.exit_blocks) {
        if (block_has_coro_boundary(bb)) { return false; }
    }

    // Collect all in-loop blocks that can exit the loop directly (either via a
    // recorded CFG exit edge or by terminating without in-loop successors, e.g.
    // ReturnInst / UnreachableInst / RasterDiscardInst).
    luisa::vector<BasicBlock *> exit_sources;
    exit_sources.reserve(loop.exit_edges.size() + 2u);
    luisa::unordered_set<BasicBlock *> exit_source_set;
    for (auto &&edge : loop.exit_edges) {
        if (exit_source_set.insert(edge.first).second) {
            exit_sources.emplace_back(edge.first);
        }
    }
    for (auto *bb : prepared.ordered_blocks) {
        if (!bb->is_terminated()) {
            if (exit_source_set.insert(bb).second) { exit_sources.emplace_back(bb); }
            continue;
        }
        bool has_succ = false;
        bb->traverse_successors(false, [&](BasicBlock *) noexcept { has_succ = true; });
        if (!has_succ && exit_source_set.insert(bb).second) {
            exit_sources.emplace_back(bb);
        }
    }

    // Track whether any block in the loop can early-exit/trap before reaching a
    // dominated block, and per-instruction prefix safety within each block.
    luisa::unordered_set<BasicBlock *> blocks_with_early_exit;
    for (auto *bb : prepared.ordered_blocks) {
        if (block_may_early_exit_or_trap(bb)) {
            blocks_with_early_exit.emplace(bb);
        }
    }

    // True when `inst` executes at least once on every path through the loop
    // without any preceding early-exit/trap (CALL, ASSERT, RASTER_DISCARD,
    // UNREACHABLE, RETURN).
    auto inst_guaranteed_to_execute = [&](Instruction *inst) noexcept -> bool {
        auto *bb = inst->parent_block();
        if (bb == nullptr || !loop_blocks.contains(bb)) { return false; }
        // No earlier instruction in `bb` may trap or exit before `inst`.
        for (auto *cur : bb->instructions()) {
            if (cur == inst) { break; }
            if (inst_may_early_exit_or_trap(cur)) { return false; }
        }
        if (bb == header) { return true; }
        if (exit_sources.empty()) { return false; }
        for (auto *source : exit_sources) {
            if (source != bb && !dom_tree.dominates(bb, source)) { return false; }
        }
        // Any block not dominated by `bb` may execute before `bb`; if it can
        // early-exit or trap, `bb` is not guaranteed to be reached.
        for (auto *other : blocks_with_early_exit) {
            if (other != bb && !dom_tree.dominates(bb, other)) { return false; }
        }
        return true;
    };

    luisa::unordered_set<Instruction *> invariant_in_loop;
    auto is_operand_invariant = [&](Value *op) noexcept -> bool {
        if (is_global_invariant_value(op)) { return true; }
        if (op == nullptr || !op->isa<Instruction>()) { return false; }
        auto *op_inst = static_cast<Instruction *>(op);
        auto *op_bb = op_inst->parent_block();
        if (op_bb == nullptr) { return false; }
        if (loop_blocks.contains(op_bb)) {
            return invariant_in_loop.contains(op_inst);
        }
        if (op_bb == preheader) { return true; }
        return dom_tree.contains(op_bb) && dom_tree.dominates(op_bb, preheader);
    };
    auto all_operands_invariant = [&](Instruction *inst) noexcept -> bool {
        for (size_t i = 0u; i < inst->operand_count(); ++i) {
            if (!is_operand_invariant(inst->operand(i))) { return false; }
        }
        return true;
    };

    bool marked = true;
    while (marked) {
        marked = false;
        auto try_mark = [&](Instruction *inst) {
            if (invariant_in_loop.contains(inst)) { return; }
            if (inst->is_terminator()) { return; }
            if (inst->isa<PhiInst>()) { return; }
            if (inst->isa<AllocaInst>()) { return; }
            if (is_forbidden_to_hoist(inst)) { return; }
            auto mem = get_memory_info(inst);
            if (!mem.is_pure()) { return; }
            if (!all_operands_invariant(inst)) { return; }
            auto *bb = inst->parent_block();
            if (bb == nullptr || !loop_blocks.contains(bb)) { return; }
            if (!inst_guaranteed_to_execute(inst) &&
                !is_safe_to_speculate(inst)) {
                return;
            }
            invariant_in_loop.insert(inst);
            marked = true;
        };
        for (auto *bb : prepared.ordered_blocks) {
            for (auto *inst : bb->instructions()) { try_mark(inst); }
        }
    }

    if (invariant_in_loop.empty()) { return false; }
    luisa::vector<Instruction *> candidates;
    for (auto *bb : prepared.ordered_blocks) {
        for (auto *inst : bb->instructions()) {
            if (invariant_in_loop.contains(inst) && !inst->is_terminator()) {
                candidates.emplace_back(inst);
            }
        }
    }
    return hoist_candidates(candidates, preheader_terminator, info, true);
}

void licm_structured_on_function_def(FunctionDefinition *def, LICMInfo &info) noexcept {
    // LICM only hoists non-terminator instructions and never mutates the CFG,
    // so the reachable block set, stable block order, and loop bodies are
    // invariant across outer fixed-point iterations.
    luisa::unordered_set<BasicBlock *> reachable_blocks;
    luisa::vector<LoopInst *> raw_loops;
    luisa::vector<SimpleLoopInst *> raw_simple_loops;
    def->traverse_basic_blocks([&](BasicBlock *bb) noexcept {
        reachable_blocks.emplace(bb);
        for (auto *inst : bb->instructions()) {
            if (inst->isa<LoopInst>()) {
                raw_loops.emplace_back(static_cast<LoopInst *>(inst));
            } else if (inst->isa<SimpleLoopInst>()) {
                raw_simple_loops.emplace_back(
                    static_cast<SimpleLoopInst *>(inst));
            }
        }
    });
    if (raw_loops.empty() && raw_simple_loops.empty()) { return; }

    luisa::unordered_map<BasicBlock *, size_t> block_order;
    size_t order_idx = 0u;
    for (auto *bb : def->basic_blocks()) {
        block_order.emplace(bb, order_idx++);
    }

    auto sort_body_blocks = [&](PreparedLoop &prepared) noexcept {
        prepared.ordered_body_blocks.reserve(prepared.body_blocks.size());
        for (auto *bb : prepared.body_blocks) {
            if (block_order.contains(bb)) {
                prepared.ordered_body_blocks.emplace_back(bb);
            }
        }
        luisa::sort(prepared.ordered_body_blocks.begin(),
                    prepared.ordered_body_blocks.end(),
                    [&](BasicBlock *lhs, BasicBlock *rhs) noexcept {
                        return block_order.at(lhs) < block_order.at(rhs);
                    });
    };

    luisa::vector<PreparedLoop> prepared_loops;
    prepared_loops.reserve(raw_loops.size() + raw_simple_loops.size());
    for (auto *loop : raw_loops) {
        auto *prepare = loop->prepare_block();
        auto *body = loop->body_block();
        auto *update = loop->update_block();
        auto *merge = loop->merge_block();
        if (!prepare || !body || !update || !merge) { continue; }
        auto *prep_term = prepare->terminator();
        if (!prep_term || !prep_term->isa<ConditionalBranchInst>()) { continue; }
        if (block_has_coro_boundary(prepare) || block_has_coro_boundary(body)) {
            continue;
        }
        PreparedLoop prepared;
        prepared.prepare = prepare;
        prepared.prep_term = prep_term;
        collect_loop_body_blocks(body, update, prepare, merge, prepared.body_blocks);
        if (prepared.body_blocks.empty()) { continue; }
        sort_body_blocks(prepared);
        if (!prepared.ordered_body_blocks.empty()) {
            prepared_loops.emplace_back(std::move(prepared));
        }
    }
    for (auto *simple : raw_simple_loops) {
        auto *parent = simple->parent_block();
        auto *body = simple->body_block();
        auto *merge = simple->merge_block();
        if (!parent || !body || !merge) { continue; }
        if (block_has_coro_boundary(parent) || block_has_coro_boundary(body)) {
            continue;
        }
        PreparedLoop prepared;
        prepared.prepare = parent;
        prepared.prep_term = simple;
        collect_loop_body_blocks(body, nullptr, nullptr, merge, prepared.body_blocks);
        if (prepared.body_blocks.empty()) { continue; }
        sort_body_blocks(prepared);
        if (!prepared.ordered_body_blocks.empty()) {
            prepared_loops.emplace_back(std::move(prepared));
        }
    }
    if (prepared_loops.empty()) { return; }

    bool changed = true;
    while (changed) {
        changed = false;
        for (const auto &loop : prepared_loops) {
            auto before = info.hoisted_count;
            licm_on_loop(loop, reachable_blocks, info);
            if (info.hoisted_count > before) { changed = true; }
        }
    }
}

void licm_plain_cfg_on_function_def(FunctionDefinition *def, LICMInfo &info) noexcept {
    auto dom_tree = compute_dom_tree(def);
    auto natural_loops = discover_natural_loops(def, dom_tree);
    if (natural_loops.empty()) { return; }

    luisa::unordered_map<BasicBlock *, size_t> block_order;
    size_t order_idx = 0u;
    for (auto *bb : def->basic_blocks()) {
        block_order.emplace(bb, order_idx++);
    }

    luisa::vector<PreparedPlainLoop> prepared_loops;
    prepared_loops.reserve(natural_loops.size());
    for (const auto &loop : natural_loops) {
        PreparedPlainLoop prepared;
        prepared.loop = &loop;
        prepared.ordered_blocks.reserve(loop.body_blocks.size() + 1u);
        if (loop.header != nullptr && block_order.contains(loop.header)) {
            prepared.ordered_blocks.emplace_back(loop.header);
        }
        for (auto *bb : loop.body_blocks) {
            if (block_order.contains(bb)) {
                prepared.ordered_blocks.emplace_back(bb);
            }
        }
        luisa::sort(prepared.ordered_blocks.begin(),
                    prepared.ordered_blocks.end(),
                    [&](BasicBlock *lhs, BasicBlock *rhs) noexcept {
                        return block_order.at(lhs) < block_order.at(rhs);
                    });
        if (!prepared.ordered_blocks.empty()) {
            prepared_loops.emplace_back(std::move(prepared));
        }
    }
    if (prepared_loops.empty()) { return; }

    // Natural loops are ordered inner-to-outer by ascending body size. Repeating
    // the sweep moves an instruction hoisted out of an inner loop further into
    // the preheader of an enclosing loop, and terminates because every hoist
    // strictly decreases the number of loops containing the instruction.
    bool changed = true;
    while (changed) {
        changed = false;
        for (const auto &loop : prepared_loops) {
            if (licm_on_plain_cfg_loop(loop, dom_tree, info)) {
                changed = true;
            }
        }
    }
}

}// namespace

namespace detail {

static void licm_pass_on_function_def(FunctionDefinition *def, LICMInfo &info) noexcept {
    if (def == nullptr || def->body_block() == nullptr) { return; }
    if (contains_structured_control_flow(def)) {
        licm_structured_on_function_def(def, info);
    } else {
        licm_plain_cfg_on_function_def(def, info);
    }
}

}// namespace detail

LICMInfo licm_pass_run_on_function(FunctionDefinition *def) noexcept {
    LICMInfo info;
    detail::licm_pass_on_function_def(def, info);
    return info;
}

LICMInfo licm_pass_run_on_module(Module *module, PassReport *report) noexcept {
    LICMInfo info;
    if (module != nullptr) {
        for (auto f : module->function_list()) {
            if (auto def = f->definition()) {
                detail::licm_pass_on_function_def(def, info);
            }
        }
    }
    if (report != nullptr) {
        report->set("hoisted", info.hoisted_count);
        report->set("hoisted_structured", info.hoisted_structured_count);
        report->set("hoisted_plain_cfg", info.hoisted_plain_cfg_count);
    }
    return info;
}

}// namespace luisa::compute::xir
