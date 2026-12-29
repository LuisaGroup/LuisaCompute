#include <luisa/ast/type.h>
#include <luisa/core/stl/algorithm.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/passes/alias_analysis.h>
#include <luisa/xir/passes/cvp.h>
#include <luisa/xir/passes/licm.h>
#include <luisa/xir/passes/memory_ssa.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/uniformity_analysis.h>
#include <luisa/xir/module.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/assume.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/resource.h>

#include "../pointer_containers.h"
#include "helpers.h"
#include "memory_ssa_internal.h"
#include "natural_loop.h"

namespace luisa::compute::xir {

namespace {

[[nodiscard]] bool is_global_invariant_value(Value *value) noexcept {
    if (value == nullptr) { return false; }
    switch (value->derived_value_tag()) {
        case DerivedValueTag::CONSTANT:
        case DerivedValueTag::ARGUMENT:
        case DerivedValueTag::SPECIAL_REGISTER:
        case DerivedValueTag::UNDEFINED:
        case DerivedValueTag::FUNCTION: return true;
        default: return false;
    }
}

// A bitwise cast is a total, representation-preserving operation. Numeric
// casts are not all total: in particular, an out-of-range float-to-integer
// cast can be undefined in source/LLVM backends. Integer-to-float and other
// non-aggregate static casts are total and may be speculated onto a zero-trip
// loop path.
[[nodiscard]] bool is_safe_to_speculate(
    Instruction *inst, const FunctionAttrsAnalysis *attrs) noexcept {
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
    if (inst->isa<CallInst>()) {
        // Pure, convergent-free, guaranteed-returning callables may be hoisted
        // (and speculatively executed when the loop may run zero times).
        if (attrs == nullptr) { return false; }
        auto *call = static_cast<CallInst *>(inst);
        auto *fx = attrs->get(call->callee());
        return fx != nullptr && fx->is_pure();
    }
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
        case DerivedInstructionTag::AWAIT:
        case DerivedInstructionTag::ASYNC:
        case DerivedInstructionTag::SPAWN:
        case DerivedInstructionTag::JOIN:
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
        if (is_coro_control_flow(inst->derived_instruction_tag())) { return true; }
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
        case DerivedInstructionTag::AWAIT:
        case DerivedInstructionTag::ASYNC:
        case DerivedInstructionTag::SPAWN:
        case DerivedInstructionTag::JOIN:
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
                              detail::DensePointerSet<BasicBlock *> &out) noexcept {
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
    detail::DensePointerSet<BasicBlock *> body_blocks;
    luisa::vector<BasicBlock *> ordered_body_blocks;
};

// Collect the hoistable candidate list in deterministic block order and move
// the instructions into `insert_before` in dependency order. When uniformity
// information is available, ready subgroup-uniform candidates are placed
// before divergent ones so scalar/SGPR-promotable computations appear first in
// the preheader without changing which instructions are hoisted. Returns false
// without mutating malformed input when the intra-set dependency graph has a
// cycle.
[[nodiscard]] bool hoist_candidates(luisa::vector<Instruction *> &candidates,
                                    Instruction *insert_before,
                                    LICMInfo &info,
                                    bool plain_cfg,
                                    const UniformityAnalysis *uniformity) noexcept {
    if (candidates.empty()) { return false; }
    detail::DensePointerSet<Instruction *> remaining;
    remaining.reserve(candidates.size());
    for (auto *inst : candidates) { remaining.emplace(inst); }
    luisa::vector<Instruction *> to_hoist;
    to_hoist.reserve(candidates.size());
    while (!remaining.empty()) {
        luisa::vector<Instruction *> ready;
        for (auto *inst : candidates) {
            if (!remaining.contains(inst)) { continue; }
            auto can_hoist = true;
            for (size_t i = 0u; i < inst->operand_count(); ++i) {
                auto *operand = inst->operand(i);
                if (operand != nullptr && operand->isa<Instruction>() &&
                    remaining.contains(static_cast<Instruction *>(operand))) {
                    can_hoist = false;
                    break;
                }
            }
            if (can_hoist) { ready.emplace_back(inst); }
        }
        // Valid SSA cannot contain a non-phi instruction dependency cycle. Do
        // not partially mutate malformed input if one is nevertheless present.
        if (ready.empty()) { return false; }
        if (uniformity != nullptr && ready.size() > 1u) {
            luisa::vector<Instruction *> prioritized;
            prioritized.reserve(ready.size());
            for (auto *inst : ready) {
                if (uniformity->is_uniform(
                        inst, UniformityScope::SUBGROUP)) {
                    prioritized.emplace_back(inst);
                }
            }
            for (auto *inst : ready) {
                if (!uniformity->is_uniform(
                        inst, UniformityScope::SUBGROUP)) {
                    prioritized.emplace_back(inst);
                }
            }
            ready = std::move(prioritized);
        }
        for (auto *inst : ready) {
            remaining.erase(inst);
            to_hoist.emplace_back(inst);
        }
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

// ---------------------------------------------------------------------------
// Register-pressure-budgeted candidate filtering
// ---------------------------------------------------------------------------

[[nodiscard]] bool is_expensive_hoist_arithmetic_op(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_DIV:
        case ArithmeticOp::BINARY_MOD:
        case ArithmeticOp::SIN:
        case ArithmeticOp::COS:
        case ArithmeticOp::TAN:
        case ArithmeticOp::ASIN:
        case ArithmeticOp::ACOS:
        case ArithmeticOp::ATAN:
        case ArithmeticOp::ATAN2:
        case ArithmeticOp::SINH:
        case ArithmeticOp::COSH:
        case ArithmeticOp::TANH:
        case ArithmeticOp::ASINH:
        case ArithmeticOp::ACOSH:
        case ArithmeticOp::ATANH:
        case ArithmeticOp::EXP:
        case ArithmeticOp::EXP2:
        case ArithmeticOp::EXP10:
        case ArithmeticOp::LOG:
        case ArithmeticOp::LOG2:
        case ArithmeticOp::LOG10:
        case ArithmeticOp::POW:
        case ArithmeticOp::POW_INT:
        case ArithmeticOp::SQRT:
        case ArithmeticOp::RSQRT:
        case ArithmeticOp::ERF:
        case ArithmeticOp::ERFC:
        case ArithmeticOp::EXPM1:
        case ArithmeticOp::SIN_2PI:
        case ArithmeticOp::COS_2PI:
        case ArithmeticOp::SINCOS_2PI:
        case ArithmeticOp::LDEXP: return true;
        default: return false;
    }
}

[[nodiscard]] bool is_expensive_hoist_op(Instruction *inst) noexcept {
    if (inst == nullptr) { return false; }
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::LOAD:
        case DerivedInstructionTag::RESOURCE_READ:
        case DerivedInstructionTag::CALL: return true;
        case DerivedInstructionTag::ARITHMETIC:
            return is_expensive_hoist_arithmetic_op(
                static_cast<ArithmeticInst *>(inst)->op());
        default: return false;
    }
}

[[nodiscard]] bool is_trivial_remat_op(Instruction *inst) noexcept {
    if (inst == nullptr) { return false; }
    if (inst->isa<GEPInst>()) { return true; }
    if (inst->isa<CastInst>()) {
        auto op = static_cast<CastInst *>(inst)->op();
        return op == CastOp::STATIC_CAST || op == CastOp::BITWISE_CAST;
    }
    if (!inst->isa<ArithmeticInst>()) { return false; }
    auto *arith = static_cast<ArithmeticInst *>(inst);
    auto op = arith->op();
    switch (op) {
        case ArithmeticOp::UNARY_MINUS:
        case ArithmeticOp::UNARY_BIT_NOT: return true;
        case ArithmeticOp::BINARY_ADD:
        case ArithmeticOp::BINARY_SUB:
        case ArithmeticOp::BINARY_BIT_AND:
        case ArithmeticOp::BINARY_BIT_OR:
        case ArithmeticOp::BINARY_BIT_XOR:
        case ArithmeticOp::BINARY_SHIFT_LEFT:
        case ArithmeticOp::BINARY_SHIFT_RIGHT: break;
        default: return false;
    }
    for (size_t i = 0u; i < arith->operand_count(); ++i) {
        auto *operand = arith->operand(i);
        if (operand != nullptr && operand->isa<Constant>()) { return true; }
    }
    return false;
}

// Estimated 32-bit register footprint of a live-in value. Never queries
// `Type::size()` on backend-specific types; dynamic GEPs occupy one address
// register while constant-index GEPs fold into addressing mode.
[[nodiscard]] uint32_t value_reg_units_32b(const Value *value) noexcept {
    if (value == nullptr) { return 0u; }
    switch (value->derived_value_tag()) {
        case DerivedValueTag::CONSTANT:
        case DerivedValueTag::UNDEFINED:
        case DerivedValueTag::BASIC_BLOCK:
        case DerivedValueTag::FUNCTION: return 0u;
        case DerivedValueTag::INSTRUCTION:
        case DerivedValueTag::ARGUMENT:
        case DerivedValueTag::SPECIAL_REGISTER: break;
    }
    auto *type = value->type();
    if (type == nullptr || type->is_resource() || type->is_custom() ||
        type->is_cooperative_vector_ref() ||
        type->is_cooperative_matrix_ref()) {
        return 0u;
    }
    if (value->isa<GEPInst>()) {
        auto *gep = static_cast<const GEPInst *>(value);
        for (size_t i = 0u; i < gep->index_count(); ++i) {
            auto *index = gep->index(i);
            if (index != nullptr && !index->isa<Constant>()) { return 1u; }
        }
        return 0u;
    }
    auto bytes = type->size();
    if (bytes == 0u) { return 0u; }
    auto units = static_cast<uint32_t>((bytes + 3u) / 4u);
    return units == 0u ? 1u : units;
}

struct LiveInRegState {
    detail::DensePointerSet<const Value *> live_in;
    detail::DensePointerMap<const Value *, int64_t> remaining_uses;
    detail::DensePointerMap<const Value *, uint32_t> units;
    int64_t live_in_regs{0};
    int64_t net_growth{0};

    void add_live_in(const Value *value, int64_t use_count) noexcept {
        if (value == nullptr || use_count <= 0) { return; }
        auto unit_iter = units.find(value);
        uint32_t reg_units = 0u;
        if (unit_iter != units.end()) {
            reg_units = unit_iter->second;
        } else {
            reg_units = value_reg_units_32b(value);
            if (reg_units == 0u) { return; }
            units.emplace(value, reg_units);
        }
        if (live_in.emplace(value).second) {
            live_in_regs += static_cast<int64_t>(reg_units);
        }
        auto rem_iter = remaining_uses.find(value);
        if (rem_iter == remaining_uses.end()) {
            remaining_uses.emplace(value, use_count);
        } else {
            rem_iter->second = use_count;
        }
    }

    void add_use(const Value *value) noexcept {
        if (value == nullptr) { return; }
        if (live_in.contains(value)) {
            auto rem_iter = remaining_uses.find(value);
            if (rem_iter != remaining_uses.end()) {
                rem_iter->second += 1;
            } else {
                remaining_uses.emplace(value, 1);
            }
            return;
        }
        add_live_in(value, 1);
    }

    void remove_live_in(const Value *value) noexcept {
        if (value == nullptr) { return; }
        if (live_in.erase(value) != 0u) {
            auto unit_iter = units.find(value);
            if (unit_iter != units.end()) {
                live_in_regs -= static_cast<int64_t>(unit_iter->second);
            }
        }
        remaining_uses.erase(value);
    }
};

void filter_candidates_by_register_pressure(
    luisa::vector<Instruction *> &candidates,
    const luisa::vector<BasicBlock *> &ordered_loop_blocks,
    const UniformityAnalysis *uniformity,
    const LICMOptions &options) noexcept {
    if (candidates.empty()) { return; }
    if (options.max_cheap_hoist_live_in_32b == 0u) { return; }

    detail::DensePointerSet<BasicBlock *> loop_blocks;
    loop_blocks.reserve(ordered_loop_blocks.size() * 2u + 1u);
    for (auto *block : ordered_loop_blocks) {
        if (block != nullptr) { loop_blocks.emplace(block); }
    }

    detail::DensePointerSet<Instruction *> candidate_set;
    candidate_set.reserve(candidates.size() * 2u + 1u);
    for (auto *inst : candidates) {
        if (inst != nullptr) { candidate_set.emplace(inst); }
    }

    LiveInRegState state;
    // Loop-carried / in-loop PHIs occupy registers across the loop.
    for (auto *block : ordered_loop_blocks) {
        if (block == nullptr) { continue; }
        for (auto *inst : block->instructions()) {
            if (inst != nullptr && inst->isa<PhiInst>()) {
                state.live_in_regs +=
                    static_cast<int64_t>(value_reg_units_32b(inst));
            }
        }
    }
    auto value_defined_in_loop = [&](const Value *value) noexcept -> bool {
        if (value == nullptr || !value->isa<Instruction>()) { return false; }
        auto *inst = const_cast<Instruction *>(
            static_cast<const Instruction *>(value));
        auto *block = inst->parent_block();
        return block != nullptr && loop_blocks.contains(block);
    };
    // Every operand use inside the loop of a value defined outside the loop
    // contributes to the loop live-in set and remaining-use counter.
    for (auto *block : ordered_loop_blocks) {
        if (block == nullptr) { continue; }
        for (auto *inst : block->instructions()) {
            if (inst == nullptr) { continue; }
            for (size_t i = 0u; i < inst->operand_count(); ++i) {
                auto *operand = inst->operand(i);
                if (operand == nullptr || value_defined_in_loop(operand)) {
                    continue;
                }
                state.add_use(operand);
            }
        }
    }

    detail::DensePointerMap<Instruction *, size_t> non_cand_in_loop_uses;
    detail::DensePointerSet<Instruction *> candidates_with_cand_users;
    for (auto *inst : candidates) {
        if (inst == nullptr) { continue; }
        size_t non_cand_count = 0u;
        auto has_cand_user = false;
        for (auto *use : inst->use_list()) {
            auto *user = use == nullptr ? nullptr : use->user();
            if (user == nullptr || !user->isa<Instruction>()) { continue; }
            auto *user_inst = static_cast<Instruction *>(user);
            if (candidate_set.contains(user_inst)) {
                has_cand_user = true;
                continue;
            }
            auto *user_block = user_inst->parent_block();
            if (user_block != nullptr && loop_blocks.contains(user_block)) {
                ++non_cand_count;
            }
        }
        non_cand_in_loop_uses.emplace(inst, non_cand_count);
        if (has_cand_user) { candidates_with_cand_users.emplace(inst); }
    }

    auto collect_tree = [&](Instruction *root,
                            const detail::DensePointerSet<Instruction *> &accepted,
                            detail::DensePointerSet<Instruction *> &tree_set,
                            luisa::vector<Instruction *> &tree_list) noexcept {
        tree_set.clear();
        tree_list.clear();
        if (root == nullptr || accepted.contains(root) ||
            !candidate_set.contains(root)) {
            return;
        }
        luisa::vector<Instruction *> stack;
        stack.emplace_back(root);
        tree_set.emplace(root);
        tree_list.emplace_back(root);
        while (!stack.empty()) {
            auto *current = stack.back();
            stack.pop_back();
            for (size_t i = 0u; i < current->operand_count(); ++i) {
                auto *operand = current->operand(i);
                if (operand == nullptr || !operand->isa<Instruction>()) {
                    continue;
                }
                auto *operand_inst = static_cast<Instruction *>(operand);
                if (!candidate_set.contains(operand_inst) ||
                    accepted.contains(operand_inst) ||
                    tree_set.contains(operand_inst)) {
                    continue;
                }
                tree_set.emplace(operand_inst);
                tree_list.emplace_back(operand_inst);
                stack.emplace_back(operand_inst);
            }
        }
    };

    auto compute_net_delta =
        [&](const luisa::vector<Instruction *> &tree_list,
            const detail::DensePointerSet<Instruction *> &accepted,
            const detail::DensePointerSet<Instruction *> &tree_set) noexcept
        -> int64_t {
        int64_t delta = 0;
        for (auto *inst : tree_list) {
            auto has_remaining_in_loop_user = false;
            for (auto *use : inst->use_list()) {
                auto *user = use == nullptr ? nullptr : use->user();
                if (user == nullptr || !user->isa<Instruction>()) { continue; }
                auto *user_inst = static_cast<Instruction *>(user);
                auto *user_block = user_inst->parent_block();
                if (user_block == nullptr ||
                    !loop_blocks.contains(user_block)) {
                    continue;
                }
                if (accepted.contains(user_inst) ||
                    tree_set.contains(user_inst)) {
                    continue;
                }
                has_remaining_in_loop_user = true;
                break;
            }
            if (has_remaining_in_loop_user) {
                delta += static_cast<int64_t>(value_reg_units_32b(inst));
            }
        }
        detail::DensePointerMap<const Value *, int64_t> used_by_tree;
        for (auto *inst : tree_list) {
            for (size_t i = 0u; i < inst->operand_count(); ++i) {
                auto *operand = inst->operand(i);
                if (operand == nullptr) { continue; }
                const Value *key = operand;
                if (!state.live_in.contains(key)) { continue; }
                auto used_iter = used_by_tree.find(key);
                if (used_iter == used_by_tree.end()) {
                    used_by_tree.emplace(key, 1);
                } else {
                    used_iter->second += 1;
                }
            }
        }
        for (auto &entry : used_by_tree) {
            auto rem_iter = state.remaining_uses.find(entry.first);
            if (rem_iter == state.remaining_uses.end() ||
                rem_iter->second != entry.second) {
                continue;
            }
            auto unit_iter = state.units.find(entry.first);
            if (unit_iter != state.units.end()) {
                delta -= static_cast<int64_t>(unit_iter->second);
            }
        }
        return delta;
    };

    struct RootStep {
        Instruction *root{nullptr};
        int64_t initial_net_delta{0};
        bool has_expensive{false};
        bool is_uniform{false};
        size_t non_cand_uses{0u};
        size_t order{0u};
    };
    luisa::vector<RootStep> roots;
    roots.reserve(candidates.size());
    detail::DensePointerSet<Instruction *> empty_accepted;
    for (size_t i = 0u; i < candidates.size(); ++i) {
        auto *inst = candidates[i];
        if (inst == nullptr) { continue; }
        auto non_cand_iter = non_cand_in_loop_uses.find(inst);
        auto non_cand_uses = non_cand_iter == non_cand_in_loop_uses.end() ?
                                 size_t{0u} :
                                 non_cand_iter->second;
        if (non_cand_uses == 0u &&
            candidates_with_cand_users.contains(inst)) {
            continue;
        }
        detail::DensePointerSet<Instruction *> tree_set;
        luisa::vector<Instruction *> tree_list;
        collect_tree(inst, empty_accepted, tree_set, tree_list);
        if (tree_list.empty()) { continue; }
        auto has_expensive = false;
        for (auto *member : tree_list) {
            if (is_expensive_hoist_op(member)) {
                has_expensive = true;
                break;
            }
        }
        RootStep step;
        step.root = inst;
        step.initial_net_delta =
            compute_net_delta(tree_list, empty_accepted, tree_set);
        step.has_expensive = has_expensive;
        step.is_uniform = uniformity != nullptr &&
                          uniformity->is_uniform(inst, UniformityScope::SUBGROUP);
        step.non_cand_uses = non_cand_uses;
        step.order = roots.size();
        roots.emplace_back(step);
    }
    luisa::sort(roots.begin(), roots.end(), [](const RootStep &a, const RootStep &b) noexcept {
        auto a_non_positive = a.initial_net_delta <= 0;
        auto b_non_positive = b.initial_net_delta <= 0;
        if (a_non_positive != b_non_positive) { return a_non_positive; }
        if (a.has_expensive != b.has_expensive) { return a.has_expensive; }
        if (a.is_uniform != b.is_uniform) { return a.is_uniform; }
        if (a.non_cand_uses != b.non_cand_uses) {
            return a.non_cand_uses > b.non_cand_uses;
        }
        return a.order < b.order;
    });

    detail::DensePointerSet<Instruction *> accepted;
    detail::DensePointerSet<Instruction *> tree_set;
    luisa::vector<Instruction *> tree_list;
    for (auto &step : roots) {
        auto *root = step.root;
        if (root == nullptr || accepted.contains(root)) { continue; }
        collect_tree(root, accepted, tree_set, tree_list);
        if (tree_list.empty()) { continue; }
        auto delta = compute_net_delta(tree_list, accepted, tree_set);
        auto tree_has_expensive = false;
        for (auto *inst : tree_list) {
            if (is_expensive_hoist_op(inst)) {
                tree_has_expensive = true;
                break;
            }
        }
        auto accept = false;
        if (delta <= 0) {
            accept = true;
        } else if (tree_has_expensive) {
            accept =
                state.live_in_regs + delta <=
                    static_cast<int64_t>(options.max_expensive_hoist_live_in_32b) &&
                state.net_growth + delta <=
                    2 * static_cast<int64_t>(options.max_net_reg_increase_per_loop_32b);
        } else if (tree_list.size() == 1u && is_trivial_remat_op(root) &&
                   state.live_in_regs >=
                       static_cast<int64_t>(options.max_remat_offset_live_in_32b)) {
            accept = false;
        } else {
            accept =
                state.live_in_regs + delta <=
                    static_cast<int64_t>(options.max_cheap_hoist_live_in_32b) &&
                state.net_growth + delta <=
                    static_cast<int64_t>(options.max_net_reg_increase_per_loop_32b);
        }
        if (!accept) { continue; }
        for (auto *inst : tree_list) { accepted.emplace(inst); }
        detail::DensePointerMap<const Value *, int64_t> used_by_tree;
        for (auto *inst : tree_list) {
            for (size_t i = 0u; i < inst->operand_count(); ++i) {
                auto *operand = inst->operand(i);
                if (operand == nullptr) { continue; }
                const Value *key = operand;
                if (!state.live_in.contains(key)) { continue; }
                auto used_iter = used_by_tree.find(key);
                if (used_iter == used_by_tree.end()) {
                    used_by_tree.emplace(key, 1);
                } else {
                    used_iter->second += 1;
                }
            }
        }
        for (auto &entry : used_by_tree) {
            auto rem_iter = state.remaining_uses.find(entry.first);
            if (rem_iter == state.remaining_uses.end()) { continue; }
            rem_iter->second -= entry.second;
            if (rem_iter->second <= 0) {
                state.remove_live_in(entry.first);
            }
        }
        for (auto *inst : tree_list) {
            int64_t remaining = 0;
            for (auto *use : inst->use_list()) {
                auto *user = use == nullptr ? nullptr : use->user();
                if (user == nullptr || !user->isa<Instruction>()) { continue; }
                auto *user_inst = static_cast<Instruction *>(user);
                auto *user_block = user_inst->parent_block();
                if (user_block == nullptr ||
                    !loop_blocks.contains(user_block)) {
                    continue;
                }
                if (accepted.contains(user_inst)) { continue; }
                ++remaining;
            }
            if (remaining > 0) { state.add_live_in(inst, remaining); }
        }
        state.net_growth += delta;
    }

    luisa::vector<Instruction *> filtered;
    filtered.reserve(accepted.size());
    for (auto *inst : candidates) {
        if (inst != nullptr && accepted.contains(inst)) {
            filtered.emplace_back(inst);
        }
    }
    candidates = std::move(filtered);
}

void licm_on_loop(const PreparedLoop &loop,
                  const detail::DensePointerSet<BasicBlock *> &reachable_blocks,
                  const CVPAnalysis &cvp_analysis,
                  LICMInfo &info,
                  const FunctionAttrsAnalysis *attrs,
                  const LICMOptions &options) noexcept {
    auto *prepare = loop.prepare;
    auto *prep_term = loop.prep_term;
    auto &loop_body_blocks = loop.body_blocks;
    auto &ordered_body_blocks = loop.ordered_body_blocks;
    if (ordered_body_blocks.empty()) { return; }

    // Instructions in reachable blocks outside `prepare` and `loop_body_blocks`
    // are loop-invariant without materializing an O(|function|) set per loop.
    detail::DensePointerSet<Instruction *> local_invariant;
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
        auto mem = get_memory_info(inst, attrs);
        // Moving a memory read from the body into prepare speculates it before
        // the loop condition and also requires alias/clobber analysis. Keep
        // memory operations in place until the pass can prove both properties.
        auto safe_to_speculate = is_safe_to_speculate(inst, attrs);
        if (!safe_to_speculate && prepare != nullptr &&
            inst->isa<ArithmeticInst>()) {
            auto *arith = static_cast<ArithmeticInst *>(inst);
            auto op = arith->op();
            if ((op == ArithmeticOp::BINARY_DIV ||
                 op == ArithmeticOp::BINARY_MOD) &&
                arith->operand_count() == 2u &&
                cvp_analysis.is_safe_integer_div_or_mod(
                    arith->operand(0u), arith->operand(1u), prepare)) {
                safe_to_speculate = true;
            }
        }
        can_hoist = mem.is_pure() && safe_to_speculate;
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
    filter_candidates_by_register_pressure(
        candidates, ordered_body_blocks, nullptr, options);
    (void)hoist_candidates(candidates, prep_term, info, false, nullptr);
}

struct PreparedPlainLoop {
    const NaturalLoop *loop{nullptr};
    luisa::vector<BasicBlock *> ordered_blocks;
};

[[nodiscard]] bool licm_on_plain_cfg_loop(const PreparedPlainLoop &prepared,
                                          const DomTree &dom_tree,
                                          const MemorySSA *mssa,
                                          const UniformityAnalysis *uniformity,
                                          const CVPAnalysis &cvp_analysis,
                                          LICMInfo &info,
                                          const FunctionAttrsAnalysis *attrs,
                                          const LICMOptions &options) noexcept {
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

    detail::DensePointerSet<BasicBlock *> loop_blocks;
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
    detail::DensePointerSet<BasicBlock *> exit_source_set;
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
    detail::DensePointerSet<BasicBlock *> blocks_with_early_exit;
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

    // Hoisting a memory read out of the loop must not move it above an
    // AssumeInst that guards its safety (e.g. an in-bounds index assume).
    auto memory_read_crosses_assume = [&](Instruction *inst) noexcept -> bool {
        auto *bb = inst == nullptr ? nullptr : inst->parent_block();
        if (bb == nullptr) { return true; }
        for (auto *cur : bb->instructions()) {
            if (cur == inst) { break; }
            if (cur->isa<AssumeInst>()) { return true; }
        }
        for (auto *loop_bb : loop_blocks) {
            if (loop_bb == nullptr || loop_bb == bb) { continue; }
            if (!dom_tree.contains(loop_bb) || !dom_tree.contains(bb) ||
                !dom_tree.dominates(loop_bb, bb)) {
                continue;
            }
            for (auto *cur : loop_bb->instructions()) {
                if (cur->isa<AssumeInst>()) { return true; }
            }
        }
        return false;
    };

    detail::DensePointerSet<Instruction *> invariant_in_loop;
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
              auto mem = get_memory_info(inst, attrs);
    if (mem.is_pure()) {
        if (is_forbidden_to_hoist(inst)) { return; }
        if (!all_operands_invariant(inst)) { return; }
        auto *bb = inst->parent_block();
        if (bb == nullptr || !loop_blocks.contains(bb)) { return; }
        if (!inst_guaranteed_to_execute(inst) &&
            !is_safe_to_speculate(inst, attrs)) {
            // Integer division/modulo is otherwise not speculatable, but a
            // dominating assume / edge fact at the preheader can prove the
            // divisor safe (non-zero and not the INT_MIN / -1 overflow).
            auto safe_integer_div = false;
            if (inst->isa<ArithmeticInst>()) {
                auto *arith = static_cast<ArithmeticInst *>(inst);
                auto op = arith->op();
                if ((op == ArithmeticOp::BINARY_DIV ||
                     op == ArithmeticOp::BINARY_MOD) &&
                    arith->operand_count() == 2u &&
                    cvp_analysis.is_safe_integer_div_or_mod(
                        arith->operand(0u), arith->operand(1u), preheader)) {
                    safe_integer_div = true;
                }
            }
            if (!safe_integer_div) { return; }
        }
        invariant_in_loop.insert(inst);
        marked = true;
        return;
    }
            if (mssa == nullptr) { return; }
            MemoryPartition partition{};
            if (!memory_ssa_is_dedup_candidate_read(inst, partition)) { return; }
            if (!all_operands_invariant(inst)) { return; }
            auto *bb = inst->parent_block();
            if (bb == nullptr || !loop_blocks.contains(bb)) { return; }
            if (memory_read_crosses_assume(inst)) { return; }
            auto *access = mssa->get_access(inst, partition);
            if (access == nullptr ||
                access->kind() != MemoryAccessKind::USE) {
                return;
            }
            auto *clobber = mssa->get_clobbering_access(access);
            if (clobber == nullptr) { return; }
            if (clobber->kind() == MemoryAccessKind::DEF) {
                auto *clobber_block = clobber->block();
                if (clobber_block == nullptr ||
                    loop_blocks.contains(clobber_block) ||
                    !dom_tree.contains(clobber_block) ||
                    !dom_tree.dominates(clobber_block, header)) {
                    return;
                }
            } else if (clobber->kind() != MemoryAccessKind::LIVE_ON_ENTRY) {
                // A memory phi or unresolved walk cannot prove loop invariance.
                return;
            }
            if (partition == MemoryPartition::GLOBAL) {
                // Never speculatively hoist a global buffer/texture read out
                // of a loop that could execute zero times.
                if (!inst_guaranteed_to_execute(inst)) { return; }
            } else {
                // Local/shared alloca: static constant in-bounds GEP paths may
                // be hoisted without a zero-trip speculation hazard.
                AllocaInst *base_alloca = nullptr;
                auto static_in_bounds =
                    inst->isa<LoadInst>() &&
                    memory_ssa_pointer_is_static_in_bounds(
                        static_cast<LoadInst *>(inst)->variable(), base_alloca) &&
                    base_alloca != nullptr &&
                    base_alloca->is_shared() == (partition == MemoryPartition::SHARED);
                if (!static_in_bounds && !inst_guaranteed_to_execute(inst)) {
                    return;
                }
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
    filter_candidates_by_register_pressure(
        candidates, prepared.ordered_blocks, uniformity, options);
    return hoist_candidates(
        candidates, preheader_terminator, info, true, uniformity);
}

void licm_structured_on_function_def(
    FunctionDefinition *def, LICMInfo &info,
    const FunctionAttrsAnalysis *attrs,
    const LICMOptions &options) noexcept {
    // LICM only hoists non-terminator instructions and never mutates the CFG,
    // so the reachable block set, stable block order, and loop bodies are
    // invariant across outer fixed-point iterations.
    detail::DensePointerSet<BasicBlock *> reachable_blocks;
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

    detail::DensePointerMap<BasicBlock *, size_t> block_order;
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

    CVPAnalysis cvp_analysis;
    cvp_analysis.analyze(def);
    bool changed = true;
    while (changed) {
        changed = false;
        for (const auto &loop : prepared_loops) {
            auto before = info.hoisted_count;
            licm_on_loop(loop, reachable_blocks, cvp_analysis, info, attrs, options);
            if (info.hoisted_count > before) { changed = true; }
        }
    }
}


// ---------------------------------------------------------------------------
// Bounded loop-local scalar promotion
// ---------------------------------------------------------------------------

static constexpr size_t kMaxPromotedScalarSlotsPerLoop = 8u;

[[nodiscard]] static size_t scalar_promotion_slots(const Type *type) noexcept {
    if (type == nullptr || !type->is_scalar()) { return 0u; }
    if (type->is_resource() || type->is_custom()) { return 0u; }
    auto bytes = static_cast<size_t>(type->size());
    if (bytes == 0u) { return 0u; }
    auto slots = (bytes + 3u) / 4u;
    return slots <= 2u ? slots : 0u;
}

// Reverse postorder of the loop subgraph rooted at `header`. Returns false
// when an in-loop block is unreachable from the header.
[[nodiscard]] static bool collect_loop_rpo(
    BasicBlock *header,
    const detail::DensePointerSet<BasicBlock *> &loop_blocks,
    luisa::vector<BasicBlock *> &rpo) noexcept {
    rpo.clear();
    if (header == nullptr || !loop_blocks.contains(header)) { return false; }
    struct Frame {
        BasicBlock *block;
        luisa::vector<BasicBlock *> successors;
        size_t next_successor{0u};
    };
    detail::DensePointerMap<BasicBlock *, uint8_t> state;
    luisa::vector<Frame> stack;
    luisa::vector<BasicBlock *> postorder;
    auto push_frame = [&](BasicBlock *block) noexcept {
        Frame frame;
        frame.block = block;
        if (block->is_terminated()) {
            block->traverse_successors(false, [&](BasicBlock *succ) noexcept {
                if (loop_blocks.contains(succ)) {
                    frame.successors.emplace_back(succ);
                }
            });
        }
        stack.emplace_back(std::move(frame));
    };
    state.emplace(header, 1u);
    push_frame(header);
    while (!stack.empty()) {
        auto &frame = stack.back();
        if (frame.next_successor < frame.successors.size()) {
            auto *succ = frame.successors[frame.next_successor++];
            if (state.find(succ) != state.end()) { continue; }
            state.emplace(succ, 1u);
            push_frame(succ);
        } else {
            state[frame.block] = 2u;
            postorder.emplace_back(frame.block);
            stack.pop_back();
        }
    }
    if (postorder.size() != loop_blocks.size()) { return false; }
    rpo.reserve(postorder.size());
    for (auto it = postorder.rbegin(); it != postorder.rend(); ++it) {
        rpo.emplace_back(*it);
    }
    return !rpo.empty() && rpo.front() == header;
}

// Promotes a non-escaping LOCAL scalar alloca accessed only by direct
// MustAlias loads/stores inside the loop into loop-carried SSA values:
//   - an initial load is placed at the end of the dedicated preheader,
//   - loads inside the loop are replaced by the current SSA value,
//   - stores inside the loop update that SSA value,
//   - phis are created at the header and at multi-predecessor loop blocks,
//   - the final value is stored at the start of the dedicated exit block.
[[nodiscard]] static bool try_promote_local_alloca(
    const NaturalLoop &loop,
    const DomTree &dom_tree,
    AllocaInst *alloca,
    LICMInfo &info) noexcept {
    if (alloca == nullptr || !alloca->is_local()) { return false; }
    auto *type = alloca->type();
    if (scalar_promotion_slots(type) == 0u) { return false; }
    auto *header = loop.header;
    auto *preheader = loop.preheader;
    if (header == nullptr || preheader == nullptr) { return false; }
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
    // Require a single dedicated exit edge whose target has exactly one
    // predecessor (the exit source inside the loop).
    if (loop.exit_edges.size() != 1u) { return false; }
    auto exit_source = loop.exit_edges.front().first;
    auto exit_block = loop.exit_edges.front().second;
    if (exit_source == nullptr || exit_block == nullptr) { return false; }
    detail::DensePointerSet<BasicBlock *> loop_blocks;
    loop_blocks.emplace(header);
    for (auto *bb : loop.body_blocks) { loop_blocks.emplace(bb); }
    if (!loop_blocks.contains(exit_source) || loop_blocks.contains(exit_block)) {
        return false;
    }
    if (!dom_tree.contains(exit_source) || !dom_tree.contains(exit_block)) {
        return false;
    }
    size_t exit_pred_count = 0u;
    auto exit_pred_ok = true;
    exit_block->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
        ++exit_pred_count;
        if (pred != exit_source) { exit_pred_ok = false; }
    });
    if (exit_pred_count != 1u || !exit_pred_ok) { return false; }
    if (block_has_coro_boundary(preheader) || block_has_coro_boundary(exit_block)) {
        return false;
    }
    Instruction *exit_insert_before = nullptr;
    if (!exit_block->is_terminated()) { return false; }
    for (auto *inst : exit_block->instructions()) {
        if (!inst->isa<PhiInst>()) {
            exit_insert_before = inst;
            break;
        }
    }
    if (exit_insert_before == nullptr) { return false; }
    for (auto *bb : loop_blocks) {
        if (block_has_coro_boundary(bb) || !bb->is_terminated()) { return false; }
        auto *terminator = bb->terminator();
        if (!terminator->isa<BranchInst>() &&
            !terminator->isa<ConditionalBranchInst>()) {
            return false;
        }
        auto successors_ok = true;
        bb->traverse_successors(false, [&](BasicBlock *succ) noexcept {
            if (!loop_blocks.contains(succ) && succ != exit_block) {
                successors_ok = false;
            }
        });
        if (!successors_ok) { return false; }
    }

    // Every use of the alloca must be a direct whole-slot load/store with
    // matching type and no metadata (non-escaping, MustAlias accesses).
    auto has_in_loop_store = false;
    auto has_in_loop_load = false;
    luisa::vector<LoadInst *> in_loop_loads;
    luisa::vector<StoreInst *> in_loop_stores;
    for (auto &&use : alloca->use_list()) {
        auto *user = use->user();
        if (user == nullptr || !user->isa<Instruction>()) { return false; }
        auto *inst = static_cast<Instruction *>(user);
        if (!inst->metadata_list().empty()) { return false; }
        if (inst->isa<LoadInst>()) {
            auto *load = static_cast<LoadInst *>(inst);
            if (load->variable() != alloca || load->type() != type) { return false; }
            auto *bb = load->parent_block();
            if (bb != nullptr && loop_blocks.contains(bb)) {
                has_in_loop_load = true;
                in_loop_loads.emplace_back(load);
            }
        } else if (inst->isa<StoreInst>()) {
            auto *store = static_cast<StoreInst *>(inst);
            if (store->variable() != alloca ||
                use != store->operand_use(StoreInst::operand_index_variable)) {
                return false;
            }
            auto *value = store->value();
            if (value == nullptr || value->type() != type) { return false; }
            auto *bb = store->parent_block();
            if (bb != nullptr && loop_blocks.contains(bb)) {
                has_in_loop_store = true;
                in_loop_stores.emplace_back(store);
            }
        } else {
            // GEP partial accesses, calls, atomics, stored pointers, etc. all
            // prevent safe whole-slot scalar promotion.
            return false;
        }
    }
    if (!has_in_loop_store || !has_in_loop_load) { return false; }
    // Prove through the public alias query that every in-loop access is
    // MustAlias with the anchor access.
    if (!in_loop_stores.empty()) {
        auto *anchor = static_cast<Instruction *>(in_loop_stores.front());
        for (auto *load : in_loop_loads) {
            if (alias_analysis_query(anchor, load) != AliasResult::MustAlias) {
                return false;
            }
        }
        for (auto *store : in_loop_stores) {
            if (alias_analysis_query(anchor, store) != AliasResult::MustAlias) {
                return false;
            }
        }
    }

    luisa::vector<BasicBlock *> rpo;
    if (!collect_loop_rpo(header, loop_blocks, rpo)) { return false; }
    detail::DensePointerMap<BasicBlock *, size_t> rpo_index;
    for (size_t i = 0u; i < rpo.size(); ++i) { rpo_index.emplace(rpo[i], i); }
    if (!rpo_index.contains(header)) { return false; }

    detail::DensePointerMap<BasicBlock *, luisa::vector<BasicBlock *>> in_preds;
    for (auto *bb : rpo) {
        luisa::vector<BasicBlock *> preds;
        bb->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
            if (loop_blocks.contains(pred)) { preds.emplace_back(pred); }
        });
        if (bb != header) {
            size_t total_predecessors = 0u;
            bb->traverse_predecessors(false, [&](BasicBlock *) noexcept {
                ++total_predecessors;
            });
            if (total_predecessors != preds.size() || preds.empty()) { return false; }
            if (preds.size() == 1u) {
                auto iter = rpo_index.find(preds.front());
                if (iter == rpo_index.end() || iter->second >= rpo_index.at(bb)) {
                    // A single-predecessor block whose unique predecessor is
                    // only reached through it cannot carry an SSA value.
                    return false;
                }
            }
        } else {
            size_t outside_count = 0u;
            auto has_preheader = false;
            header->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
                if (!loop_blocks.contains(pred)) {
                    ++outside_count;
                    if (pred == preheader) { has_preheader = true; }
                }
            });
            if (outside_count != 1u || !has_preheader) { return false; }
        }
        in_preds.emplace(bb, std::move(preds));
    }

    // Snapshot instruction order before mutation.
    detail::DensePointerMap<BasicBlock *, luisa::vector<Instruction *>> block_insts;
    for (auto *bb : rpo) {
        auto &insts = block_insts[bb];
        for (auto *inst : bb->instructions()) { insts.emplace_back(inst); }
    }

    XIRBuilder builder;
    detail::DensePointerMap<BasicBlock *, PhiInst *> block_phi;
    for (auto *bb : rpo) {
        auto needs_phi = bb == header || in_preds.at(bb).size() > 1u;
        if (!needs_phi) { continue; }
        builder.set_insertion_point(bb->instructions().head_sentinel());
        auto *phi = builder.phi(type);
        block_phi.emplace(bb, phi);
    }
    builder.set_insertion_point(preheader_terminator->prev());
    auto *init_load = builder.load(type, alloca);

    // Symbolic forward propagation: records load replacements and store
    // updates without mutating the IR first, so a validation failure can roll
    // back by only removing the freshly created phis and initial load.
    detail::DensePointerMap<BasicBlock *, Value *> exit_values;
    detail::DensePointerMap<Value *, Value *> replaced_load_value;
    luisa::vector<std::pair<LoadInst *, Value *>> load_replacements;
    luisa::vector<Instruction *> to_remove;
    auto fail = [&]() noexcept -> bool {
        for (auto &[bb, phi] : block_phi) {
            static_cast<void>(bb);
            phi->remove_self();
        }
        init_load->remove_self();
        return false;
    };
    for (auto *bb : rpo) {
        Value *current = nullptr;
        auto phi_iter = block_phi.find(bb);
        if (phi_iter != block_phi.end()) {
            current = phi_iter->second;
        } else {
            auto &preds = in_preds.at(bb);
            if (preds.empty()) { return fail(); }
            auto iter = exit_values.find(preds.front());
            if (iter == exit_values.end() || iter->second == nullptr) {
                return fail();
            }
            current = iter->second;
        }
        auto *own_phi = phi_iter != block_phi.end() ?
                            static_cast<Instruction *>(phi_iter->second) :
                            nullptr;
        for (auto *inst : block_insts.at(bb)) {
            if (inst == own_phi) { continue; }
            if (inst->isa<LoadInst>()) {
                auto *load = static_cast<LoadInst *>(inst);
                if (load->variable() == alloca) {
                    load_replacements.emplace_back(load, current);
                    replaced_load_value.emplace(load, current);
                    to_remove.emplace_back(load);
                }
            } else if (inst->isa<StoreInst>()) {
                auto *store = static_cast<StoreInst *>(inst);
                if (store->variable() == alloca) {
                    auto *value = store->value();
                    if (auto rep = replaced_load_value.find(value);
                        rep != replaced_load_value.end()) {
                        value = rep->second;
                    }
                    if (value == nullptr) { return fail(); }
                    current = value;
                    to_remove.emplace_back(store);
                }
            }
        }
        if (current == nullptr) { return fail(); }
        exit_values.emplace(bb, current);
    }
    auto exit_iter = exit_values.find(exit_source);
    if (exit_iter == exit_values.end()) { return fail(); }
    for (auto &[bb, phi] : block_phi) {
        if (bb == header) {
            auto fill_ok = true;
            header->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
                Value *value = nullptr;
                if (pred == preheader) {
                    value = init_load;
                } else {
                    auto iter = exit_values.find(pred);
                    if (iter != exit_values.end()) { value = iter->second; }
                }
                if (value == nullptr) {
                    fill_ok = false;
                    return;
                }
                phi->add_incoming(value, pred);
            });
            if (!fill_ok) { return fail(); }
        } else {
            for (auto *pred : in_preds.at(bb)) {
                auto iter = exit_values.find(pred);
                if (iter == exit_values.end() || iter->second == nullptr) {
                    return fail();
                }
                phi->add_incoming(iter->second, pred);
            }
        }
    }
    for (auto &[load, value] : load_replacements) {
        load->replace_all_uses_with(value);
    }
    builder.set_insertion_point(exit_insert_before->prev());
    builder.store(alloca, exit_iter->second);
    for (auto *inst : to_remove) { inst->remove_self(); }
    ++info.promoted_scalar_count;
    return true;
}

void licm_plain_cfg_on_function_def(
    FunctionDefinition *def, LICMInfo &info,
    const FunctionAttrsAnalysis *attrs,
    const LICMOptions &options) noexcept {
    auto dom_tree = compute_dom_tree(def);
    auto natural_loops = discover_natural_loops(def, dom_tree);
    if (natural_loops.empty()) { return; }

    detail::DensePointerMap<BasicBlock *, size_t> block_order;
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

    // MemorySSA-backed invariant memory-read hoisting. The analysis is only
    // used while hoisting read-only (USE) operations, so its def chains stay
    // valid across hoists; scalar promotion runs afterwards and does not
    // consume the stale analysis.
    MemorySSA memory_ssa;
    auto allow_memory_motion = !memory_ssa_function_has_coro_ops(def);
    if (allow_memory_motion) {
        memory_ssa.build(def, dom_tree, attrs);
    }
    const MemorySSA *mssa = memory_ssa.is_valid() ? &memory_ssa : nullptr;

    // Natural loops are ordered inner-to-outer by ascending body size. Repeating
    // the sweep moves an instruction hoisted out of an inner loop further into
    // the preheader of an enclosing loop, and terminates because every hoist
    // strictly decreases the number of loops containing the instruction.
    UniformityAnalysis uniformity;
    uniformity.analyze(def);
    CVPAnalysis cvp_analysis;
    cvp_analysis.analyze(def);
    bool changed = true;
    while (changed) {
        changed = false;
        for (const auto &loop : prepared_loops) {
            if (licm_on_plain_cfg_loop(
                    loop, dom_tree, mssa, &uniformity, cvp_analysis, info, attrs, options)) {
                changed = true;
            }
        }
    }

    // Bounded loop-local scalar promotion, only on plain CFG without coroutine
    // suspension boundaries.
    if (!allow_memory_motion) { return; }
    luisa::vector<AllocaInst *> local_allocas;
    def->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst->isa<AllocaInst>()) {
            auto *alloca = static_cast<AllocaInst *>(inst);
            if (alloca->is_local()) { local_allocas.emplace_back(alloca); }
        }
    });
    if (local_allocas.empty()) { return; }
    detail::DensePointerSet<AllocaInst *> promoted_allocas;
    for (const auto &prepared : prepared_loops) {
        if (prepared.loop == nullptr) { continue; }
        size_t slots_used = 0u;
        for (auto *alloca : local_allocas) {
            if (promoted_allocas.contains(alloca) || !alloca->is_linked()) {
                continue;
            }
            auto slots = scalar_promotion_slots(alloca->type());
            if (slots == 0u ||
                slots_used + slots > kMaxPromotedScalarSlotsPerLoop) {
                continue;
            }
            if (try_promote_local_alloca(*prepared.loop, dom_tree, alloca, info)) {
                slots_used += slots;
                promoted_allocas.emplace(alloca);
            }
        }
    }
}

}// namespace

namespace detail {

static void licm_pass_on_function_def(
    FunctionDefinition *def, LICMInfo &info,
    const FunctionAttrsAnalysis *attrs,
    const LICMOptions &options) noexcept {
    if (def == nullptr || def->body_block() == nullptr) { return; }
    if (!function_may_have_loops(def)) { return; }
    if (contains_structured_control_flow(def)) {
        licm_structured_on_function_def(def, info, attrs, options);
    } else {
        licm_plain_cfg_on_function_def(def, info, attrs, options);
    }
}

}// namespace detail

namespace {

[[nodiscard]] bool licm_function_has_call_instruction(FunctionDefinition *def) noexcept {
    if (def == nullptr) { return false; }
    for (auto *block : def->basic_blocks()) {
        for (auto *inst : block->instructions()) {
            if (inst->isa<CallInst>()) { return true; }
        }
    }
    return false;
}

}// namespace

LICMInfo licm_pass_run_on_function(FunctionDefinition *def) noexcept {
    return licm_pass_run_on_function(def, LICMOptions{});
}

LICMInfo licm_pass_run_on_function(FunctionDefinition *def, LICMOptions options) noexcept {
    LICMInfo info;
    FunctionAttrsAnalysis local_attrs;
    const FunctionAttrsAnalysis *attrs = nullptr;
    if (def != nullptr && def->parent_module() != nullptr &&
        licm_function_has_call_instruction(def)) {
        local_attrs.analyze(def->parent_module());
        attrs = &local_attrs;
    }
    detail::licm_pass_on_function_def(def, info, attrs, options);
    return info;
}

LICMInfo licm_pass_run_on_module(Module *module, PassReport *report) noexcept {
    return licm_pass_run_on_module(module, LICMOptions{}, report);
}

LICMInfo licm_pass_run_on_module(Module *module, LICMOptions options, PassReport *report) noexcept {
    LICMInfo info;
    if (module != nullptr) {
        FunctionAttrsAnalysis attrs;
        attrs.analyze(module);
        for (auto f : module->function_list()) {
            if (auto def = f->definition()) {
                detail::licm_pass_on_function_def(def, info, &attrs, options);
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
