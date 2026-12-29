#include <luisa/xir/passes/loop_deletion.h>

#include <limits>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/core/logging.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/module.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/break.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/continue.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/if.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/instructions/unreachable.h>
#include <luisa/core/stl/unordered_map.h>

#include "helpers.h"

namespace luisa::compute::xir {

namespace detail {

namespace {

[[nodiscard]] uint32_t integer_bit_width(const Type *type) noexcept {
    if (type == nullptr || !(type->is_int() || type->is_uint())) { return 0u; }
    return static_cast<uint32_t>(type->size() * 8u);
}

[[nodiscard]] bool decode_constant_int(const Value *value, int64_t &out) noexcept {
    if (value == nullptr || !value->isa<Constant>()) { return false; }
    auto *constant = static_cast<const Constant *>(value);
    auto *type = constant->type();
    if (type == nullptr) { return false; }
    if (type->is_int8()) {
        out = constant->as<int8_t>();
    } else if (type->is_uint8()) {
        out = constant->as<uint8_t>();
    } else if (type->is_int16()) {
        out = constant->as<int16_t>();
    } else if (type->is_uint16()) {
        out = constant->as<uint16_t>();
    } else if (type->is_int32()) {
        out = constant->as<int32_t>();
    } else if (type->is_uint32()) {
        out = constant->as<uint32_t>();
    } else if (type->is_int64()) {
        out = constant->as<int64_t>();
    } else if (type->is_uint64()) {
        auto unsigned_value = constant->as<uint64_t>();
        if (unsigned_value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) { return false; }
        out = static_cast<int64_t>(unsigned_value);
    } else {
        return false;
    }
    return true;
}

// |stride| as an unsigned magnitude without overflowing on INT64_MIN.
[[nodiscard]] uint64_t integer_stride_magnitude(int64_t stride) noexcept {
    return stride > 0 ?
               static_cast<uint64_t>(stride) :
               static_cast<uint64_t>(-(stride + 1)) + 1u;
}

// Resolve a scalar integer value that is either a constant or a loop-entry PHI
// whose first-iteration incoming value is itself resolvable.
[[nodiscard]] bool resolve_static_int(
    Value *value, BasicBlock *entry, BasicBlock *owner, int64_t &out) noexcept {
    for (auto depth = 0u; depth < 4u; ++depth) {
        if (value == nullptr) { return false; }
        if (value->isa<Constant>()) { return decode_constant_int(value, out); }
        if (!value->isa<PhiInst>()) { return false; }
        auto *phi = static_cast<PhiInst *>(value);
        if (phi->parent_block() != entry) { return false; }
        Value *preheader_value = nullptr;
        for (auto i = 0u; i < phi->incoming_count(); ++i) {
            auto incoming = phi->incoming(i);
            if (incoming.block == owner) {
                preheader_value = incoming.value;
                break;
            }
        }
        if (preheader_value == nullptr) { return false; }
        value = preheader_value;
    }
    return false;
}

// Evaluate a branch condition that is constant or a comparison of values whose
// first-iteration values are constant.
[[nodiscard]] bool evaluate_static_bool(
    Value *condition, BasicBlock *entry, BasicBlock *owner, bool &out) noexcept {
    if (condition == nullptr) { return false; }
    if (condition->isa<Constant>()) {
        auto *constant = static_cast<Constant *>(condition);
        if (constant->type() == nullptr || !constant->type()->is_bool()) { return false; }
        out = constant->as<bool>();
        return true;
    }
    if (!condition->isa<ArithmeticInst>()) { return false; }
    auto *arith = static_cast<ArithmeticInst *>(condition);
    if (arith->op() == ArithmeticOp::UNARY_BIT_NOT && arith->operand_count() == 1u) {
        bool operand_value = false;
        if (!evaluate_static_bool(arith->operand(0u), entry, owner, operand_value)) {
            return false;
        }
        out = !operand_value;
        return true;
    }
    if (arith->operand_count() != 2u) { return false; }
    int64_t lhs = 0;
    int64_t rhs = 0;
    if (!resolve_static_int(arith->operand(0u), entry, owner, lhs) ||
        !resolve_static_int(arith->operand(1u), entry, owner, rhs)) {
        return false;
    }
    auto *operand_type = arith->operand(0u)->type();
    if (operand_type == nullptr ||
        !(operand_type->is_int() || operand_type->is_uint())) {
        return false;
    }
    auto is_signed = operand_type->is_int();
    auto less = [&]() noexcept {
        return is_signed ? lhs < rhs :
                           static_cast<uint64_t>(lhs) < static_cast<uint64_t>(rhs);
    };
    auto equal = [&]() noexcept {
        return is_signed ? lhs == rhs :
                           static_cast<uint64_t>(lhs) == static_cast<uint64_t>(rhs);
    };
    switch (arith->op()) {
        case ArithmeticOp::BINARY_LESS: out = less(); return true;
        case ArithmeticOp::BINARY_GREATER: out = less() ? false : !equal(); return true;
        case ArithmeticOp::BINARY_LESS_EQUAL: out = less() || equal(); return true;
        case ArithmeticOp::BINARY_GREATER_EQUAL: out = !less(); return true;
        case ArithmeticOp::BINARY_EQUAL: out = equal(); return true;
        case ArithmeticOp::BINARY_NOT_EQUAL: out = !equal(); return true;
        default: return false;
    }
}

// The normalized continuation predicate of a counted loop: the loop continues
// while `iv <op> bound`.
enum struct LoopExitOp {
    LESS,
    LESS_EQUAL,
    GREATER,
    GREATER_EQUAL,
    EQUAL,
    NOT_EQUAL,
};

[[nodiscard]] LoopExitOp invert_exit_op(LoopExitOp op) noexcept {
    switch (op) {
        case LoopExitOp::LESS: return LoopExitOp::GREATER_EQUAL;
        case LoopExitOp::LESS_EQUAL: return LoopExitOp::GREATER;
        case LoopExitOp::GREATER: return LoopExitOp::LESS_EQUAL;
        case LoopExitOp::GREATER_EQUAL: return LoopExitOp::LESS;
        case LoopExitOp::EQUAL: return LoopExitOp::NOT_EQUAL;
        case LoopExitOp::NOT_EQUAL: return LoopExitOp::EQUAL;
    }
    return op;
}

[[nodiscard]] LoopExitOp swap_exit_op(LoopExitOp op) noexcept {
    switch (op) {
        case LoopExitOp::LESS: return LoopExitOp::GREATER;
        case LoopExitOp::LESS_EQUAL: return LoopExitOp::GREATER_EQUAL;
        case LoopExitOp::GREATER: return LoopExitOp::LESS;
        case LoopExitOp::GREATER_EQUAL: return LoopExitOp::LESS_EQUAL;
        default: return op;
    }
}

// Every value the recurrence produces, including the final increment that makes
// the exit check fail, must stay representable in the induction type.
[[nodiscard]] bool recurrence_stays_in_range(
    const Type *type, int64_t start, int64_t stride,
    uint64_t trip_count) noexcept {
    auto width = integer_bit_width(type);
    if (width == 0u || stride == 0) { return false; }
    uint64_t type_max = 0u;
    uint64_t type_min_bits = 0u;
    if (type->is_uint()) {
        if (start < 0) { return false; }
        type_max = width == 64u ?
                       std::numeric_limits<uint64_t>::max() :
                       (uint64_t{1u} << width) - 1u;
        type_min_bits = 0u;
    } else {
        type_max = width == 64u ?
                       static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) :
                       (uint64_t{1u} << (width - 1u)) - 1u;
        type_min_bits = width == 64u ?
                            static_cast<uint64_t>(std::numeric_limits<int64_t>::min()) :
                            ~((uint64_t{1u} << (width - 1u)) - 1u);
    }
    if (trip_count == 0u) { return true; }
    if (stride > 0) {
        // `maximum - start` is exact in unsigned arithmetic, including
        // INT64_MIN -> INT64_MAX.
        auto room = type_max - static_cast<uint64_t>(start);
        return trip_count <= room / static_cast<uint64_t>(stride);
    }
    auto room = static_cast<uint64_t>(start) - type_min_bits;
    return trip_count <= room / integer_stride_magnitude(stride);
}

// Exact trip-count proof for `start + k * stride` compared against `bound`.
// Returns false whenever termination (or the absence of wrap-around) cannot be
// proven, so a possible infinite loop is never rewritten.
[[nodiscard]] bool prove_trip_count(
    const Type *type, int64_t start, int64_t bound, int64_t stride,
    LoopExitOp op, uint64_t &trip_count) noexcept {
    if (type == nullptr || !(type->is_int() || type->is_uint()) || stride == 0) {
        return false;
    }
    auto positive = stride > 0;
    auto step = integer_stride_magnitude(stride);
    auto start_is_below = type->is_int() ? start < bound :
                                           static_cast<uint64_t>(start) < static_cast<uint64_t>(bound);
    auto start_is_above = type->is_int() ? start > bound :
                                           static_cast<uint64_t>(start) > static_cast<uint64_t>(bound);
    auto start_is_equal = start == bound;
    uint64_t distance = 0;
    switch (op) {
        case LoopExitOp::LESS: {
            if (!positive) { return false; }
            if (!start_is_below) {
                trip_count = 0u;
                return true;
            }
            distance = static_cast<uint64_t>(bound) - static_cast<uint64_t>(start);
            trip_count = distance / step + static_cast<uint64_t>(distance % step != 0u);
            break;
        }
        case LoopExitOp::LESS_EQUAL: {
            if (!positive) { return false; }
            if (!start_is_below && !start_is_equal) {
                trip_count = 0u;
                return true;
            }
            distance = static_cast<uint64_t>(bound) - static_cast<uint64_t>(start);
            trip_count = distance / step + 1u;
            break;
        }
        case LoopExitOp::GREATER: {
            if (positive) { return false; }
            if (!start_is_above) {
                trip_count = 0u;
                return true;
            }
            distance = static_cast<uint64_t>(start) - static_cast<uint64_t>(bound);
            trip_count = distance / step + static_cast<uint64_t>(distance % step != 0u);
            break;
        }
        case LoopExitOp::GREATER_EQUAL: {
            if (positive) { return false; }
            if (!start_is_above && !start_is_equal) {
                trip_count = 0u;
                return true;
            }
            distance = static_cast<uint64_t>(start) - static_cast<uint64_t>(bound);
            trip_count = distance / step + 1u;
            break;
        }
        case LoopExitOp::NOT_EQUAL: {
            if (start_is_equal) {
                trip_count = 0u;
                return true;
            }
            // The recurrence must step exactly onto the bound; otherwise the
            // test never fails and the loop does not terminate.
            if (positive ? !start_is_below : !start_is_above) { return false; }
            distance = positive ?
                           static_cast<uint64_t>(bound) - static_cast<uint64_t>(start) :
                           static_cast<uint64_t>(start) - static_cast<uint64_t>(bound);
            if (distance % step != 0u) { return false; }
            trip_count = distance / step;
            break;
        }
        case LoopExitOp::EQUAL: {
            if (!start_is_equal) {
                trip_count = 0u;
                return true;
            }
            // A single iteration, provided the increment cannot wrap back onto
            // the bound.
            if (!recurrence_stays_in_range(type, start, stride, 1u)) { return false; }
            trip_count = 1u;
            break;
        }
    }
    return recurrence_stays_in_range(type, start, stride, trip_count);
}

// Strict whitelist of instructions with no observable effect beyond their own
// value. Trapping integer division/shift operations are excluded by
// `is_arithmetic_op_safe_to_speculate`.
[[nodiscard]] bool is_side_effect_free(Instruction *inst) noexcept {
    if (inst == nullptr) { return false; }
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::PHI: return true;
        case DerivedInstructionTag::CAST: return true;
        case DerivedInstructionTag::GEP: return true;
        case DerivedInstructionTag::ARITHMETIC: {
            auto *arith = static_cast<ArithmeticInst *>(inst);
            return is_arithmetic_op_safe_to_speculate(arith->op());
        }
        case DerivedInstructionTag::ALLOCA: {
            auto *alloca = static_cast<AllocaInst *>(inst);
            return !alloca->is_shared();
        }
        case DerivedInstructionTag::LOAD:
        case DerivedInstructionTag::RESOURCE_READ:
            return get_memory_info(inst).is_removable_if_unused();
        default: return false;
    }
}

// Collect the blocks owned by a structured loop: everything reachable from the
// entry without crossing the merge block, plus the structural blocks of nested
// instructions (a loop body/update and a selection merge are not CFG operands).
[[nodiscard]] bool collect_loop_region(
    BasicBlock *entry, BasicBlock *merge,
    luisa::unordered_set<BasicBlock *> &region,
    luisa::vector<BasicBlock *> &blocks) noexcept {
    if (entry == nullptr || merge == nullptr || entry == merge) { return false; }
    luisa::vector<BasicBlock *> worklist;
    auto add = [&](BasicBlock *block) noexcept {
        if (block == nullptr || block == merge) { return; }
        if (region.emplace(block).second) { worklist.emplace_back(block); }
    };
    add(entry);
    while (!worklist.empty()) {
        auto *block = worklist.back();
        worklist.pop_back();
        if (!block->is_terminated()) { return false; }
        blocks.emplace_back(block);
        if (blocks.size() > 4096u) { return false; }
        auto *terminator = block->terminator();
        if (auto *merge_inst = terminator->control_flow_merge()) {
            add(merge_inst->merge_block());
        }
        if (terminator->isa<LoopInst>()) {
            auto *nested = static_cast<LoopInst *>(terminator);
            add(nested->body_block());
            add(nested->update_block());
        }
        block->traverse_successors(false, [&](BasicBlock *successor) noexcept {
            add(successor);
        });
    }
    return !blocks.empty();
}

// The loop region must be entered only through the loop owner block, and no
// region block may transfer control outside the region except to the merge
// block.
[[nodiscard]] bool verify_region_containment(
    const luisa::unordered_set<BasicBlock *> &region, BasicBlock *entry,
    BasicBlock *owner, BasicBlock *merge) noexcept {
    for (auto *block : region) {
        auto predecessors_are_local = true;
        block->traverse_predecessors(false, [&](BasicBlock *predecessor) noexcept {
            if (predecessor == nullptr || region.contains(predecessor)) { return; }
            if (block == entry && predecessor == owner) { return; }
            predecessors_are_local = false;
        });
        if (!predecessors_are_local) { return false; }
        auto successors_are_local = true;
        block->traverse_successors(false, [&](BasicBlock *successor) noexcept {
            if (successor == nullptr || successor == merge ||
                region.contains(successor)) {
                return;
            }
            successors_are_local = false;
        });
        if (!successors_are_local) { return false; }
    }
    return true;
}

// Values defined inside the loop may only be observed inside the loop, or by a
// PHI edge that comes from a region block (such an edge is removed together
// with the region).
[[nodiscard]] bool region_values_are_contained(
    const luisa::unordered_set<BasicBlock *> &region) noexcept {
    for (auto *block : region) {
        for (auto *inst : block->instructions()) {
            for (auto *use : inst->use_list()) {
                auto *user = use->user();
                if (user == nullptr || !user->isa<Instruction>()) { return false; }
                auto *user_inst = static_cast<Instruction *>(user);
                auto *user_block = user_inst->parent_block();
                if (user_block != nullptr && region.contains(user_block)) {
                    continue;
                }
                if (!user_inst->isa<PhiInst>()) { return false; }
                auto *phi = static_cast<PhiInst *>(user_inst);
                auto edge_from_region = false;
                for (auto i = 0u; i < phi->incoming_count(); ++i) {
                    auto incoming = phi->incoming(i);
                    if (incoming.value == inst && incoming.block != nullptr &&
                        region.contains(incoming.block)) {
                        edge_from_region = true;
                        break;
                    }
                }
                if (!edge_from_region) { return false; }
            }
        }
    }
    return true;
}

// The region must be acyclic once its single back edge is removed; otherwise an
// inner cycle could keep the loop from ever re-testing its exit condition.
[[nodiscard]] bool region_is_acyclic(
    const luisa::vector<BasicBlock *> &blocks,
    const luisa::unordered_set<BasicBlock *> &region,
    BasicBlock *back_edge_source, BasicBlock *back_edge_target) noexcept {
    luisa::unordered_map<BasicBlock *, size_t> in_degree;
    luisa::unordered_map<BasicBlock *, luisa::vector<BasicBlock *>> edges;
    for (auto *block : blocks) { in_degree.emplace(block, 0u); }
    for (auto *block : blocks) {
        auto &local_edges = edges[block];
        block->traverse_successors(false, [&](BasicBlock *successor) noexcept {
            if (successor == nullptr || !region.contains(successor)) { return; }
            if (block == back_edge_source && successor == back_edge_target) { return; }
            local_edges.emplace_back(successor);
            in_degree[successor] += 1u;
        });
    }
    luisa::vector<BasicBlock *> ready;
    for (auto *block : blocks) {
        auto iter = in_degree.find(block);
        if (iter != in_degree.end() && iter->second == 0u) {
            ready.emplace_back(block);
        }
    }
    auto visited = size_t{0u};
    while (!ready.empty()) {
        auto *block = ready.back();
        ready.pop_back();
        visited++;
        auto iter = edges.find(block);
        if (iter == edges.end()) { continue; }
        for (auto *successor : iter->second) {
            auto degree_iter = in_degree.find(successor);
            if (degree_iter == in_degree.end() || degree_iter->second == 0u) {
                continue;
            }
            degree_iter->second -= 1u;
            if (degree_iter->second == 0u) { ready.emplace_back(successor); }
        }
    }
    return visited == blocks.size();
}

// Reject terminators that leave the function or the loop without a successor
// inside the region.
[[nodiscard]] bool region_has_no_function_exit(
    const luisa::unordered_set<BasicBlock *> &region,
    BasicBlock *merge) noexcept {
    for (auto *block : region) {
        if (!block->is_terminated()) { return false; }
        auto *terminator = block->terminator();
        switch (terminator->derived_instruction_tag()) {
            case DerivedInstructionTag::RETURN:
            case DerivedInstructionTag::UNREACHABLE:
            case DerivedInstructionTag::RASTER_DISCARD:
            case DerivedInstructionTag::AWAIT:
            case DerivedInstructionTag::ASYNC:
            case DerivedInstructionTag::SPAWN:
            case DerivedInstructionTag::JOIN:
            case DerivedInstructionTag::CORO_SUSPEND:
            case DerivedInstructionTag::CORO_RESUME:
            case DerivedInstructionTag::CORO_TERMINATE:
            case DerivedInstructionTag::LOOP:
            case DerivedInstructionTag::SIMPLE_LOOP:
                return false;
            case DerivedInstructionTag::BREAK: {
                auto *break_inst = static_cast<BreakInst *>(terminator);
                if (break_inst->target_block() != merge) { return false; }
                break;
            }
            case DerivedInstructionTag::CONTINUE: return false;
            default: break;
        }
    }
    return true;
}

// Count the region blocks whose terminator transfers to `target`.
[[nodiscard]] size_t count_region_targets(
    const luisa::unordered_set<BasicBlock *> &region,
    BasicBlock *target) noexcept {
    auto count = size_t{0u};
    for (auto *block : region) {
        if (!block->is_terminated()) { continue; }
        block->traverse_successors(false, [&](BasicBlock *successor) noexcept {
            if (successor == target) { count++; }
        });
    }
    return count;
}

// Resolve the value a merge PHI receives along the loop edge once the loop is
// gone.
enum struct LoopEdgeValueMode {
    ZERO_TRIP,// the loop never runs, so the entry PHI holds its preheader value
    ONE_TRIP, // exactly one iteration runs, so the entry PHI holds its update value
    DEAD,     // only a loop-invariant value may be observed after the loop
};

[[nodiscard]] bool resolve_loop_edge_value(
    Value *value, BasicBlock *entry, BasicBlock *owner, BasicBlock *update,
    const luisa::unordered_set<BasicBlock *> &region,
    LoopEdgeValueMode mode, Value *&resolved) noexcept {
    if (value == nullptr) { return false; }
    if (value->isa<PhiInst>() &&
        static_cast<PhiInst *>(value)->parent_block() == entry) {
        auto *phi = static_cast<PhiInst *>(value);
        Value *preheader_value = nullptr;
        Value *update_value = nullptr;
        for (auto i = 0u; i < phi->incoming_count(); ++i) {
            auto incoming = phi->incoming(i);
            if (incoming.block == owner) {
                preheader_value = incoming.value;
            } else if (incoming.block == update) {
                update_value = incoming.value;
            }
        }
        if (preheader_value == nullptr) { return false; }
        switch (mode) {
            case LoopEdgeValueMode::ZERO_TRIP:
                resolved = preheader_value;
                return true;
            case LoopEdgeValueMode::ONE_TRIP:
                if (update_value == nullptr) { return false; }
                resolved = update_value;
                return true;
            case LoopEdgeValueMode::DEAD:
                // A self-referential recurrence never changes its value.
                if (update_value != nullptr && update_value != phi) { return false; }
                resolved = preheader_value;
                return true;
        }
        return false;
    }
    if (!value->isa<Instruction>()) {
        resolved = value;
        return true;
    }
    auto *block = static_cast<Instruction *>(value)->parent_block();
    if (block == nullptr || !region.contains(block)) {
        resolved = value;
        return true;
    }
    return false;
}

struct LoopRemovalPlan {
    LoopInst *loop_inst{nullptr};
    SimpleLoopInst *simple_loop_inst{nullptr};
    BasicBlock *owner{nullptr};
    BasicBlock *entry{nullptr};
    BasicBlock *update{nullptr};
    BasicBlock *merge{nullptr};
    // Block that branches to `merge` after the rewrite.
    BasicBlock *new_edge_block{nullptr};
    // Non-null for the one-trip rewrite: `owner` branches to this block instead.
    BasicBlock *new_entry_target{nullptr};
    bool replace_update_terminator{false};
    luisa::unordered_set<BasicBlock *> region;
    luisa::vector<BasicBlock *> removed_blocks;
    luisa::vector<PhiInst *> merge_phis;
    luisa::vector<Value *> merge_values;
    luisa::vector<PhiInst *> entry_phis;
    luisa::vector<Value *> entry_phi_values;
};

// Detach every instruction of the removed blocks and then the blocks
// themselves. All detached objects are retained until every use list is empty,
// matching the detach order used by DCE and CFG simplification.
void remove_region_blocks(FunctionDefinition *def, LoopRemovalPlan &plan) noexcept {
    if (plan.removed_blocks.empty()) { return; }
    luisa::unordered_set<BasicBlock *> removed;
    for (auto *block : plan.removed_blocks) { removed.emplace(block); }
    for (auto *block : def->basic_blocks()) {
        if (removed.contains(block) || !block->is_terminated()) { continue; }
        block->traverse_instructions([&](Instruction *inst) noexcept {
            if (!inst->isa<PhiInst>()) { return; }
            auto *phi = static_cast<PhiInst *>(inst);
            for (auto i = phi->incoming_count(); i-- > 0u;) {
                if (removed.contains(phi->incoming(i).block)) {
                    phi->remove_incoming(i);
                }
            }
        });
    }
    luisa::vector<ManagedPtr<Instruction>> removed_instructions;
    removed_instructions.reserve(64u);
    for (auto *block : plan.removed_blocks) {
        while (!block->instructions().empty()) {
            removed_instructions.emplace_back(
                block->instructions().back()->remove_self());
        }
    }
    luisa::vector<ManagedPtr<BasicBlock>> removed_block_handles;
    removed_block_handles.reserve(plan.removed_blocks.size());
    for (auto *block : plan.removed_blocks) {
        removed_block_handles.emplace_back(block->remove_self());
    }
}

void apply_loop_removal(FunctionDefinition *def, LoopRemovalPlan &plan) noexcept {
    auto *owner = plan.owner;
    auto *merge = plan.merge;
    // Replace the loop instruction with the rewritten structured branches.
    auto removed_loop = plan.loop_inst != nullptr ?
                            plan.loop_inst->remove_self() :
                            plan.simple_loop_inst->remove_self();
    XIRBuilder builder;
    builder.set_insertion_point(owner);
    if (plan.new_entry_target != nullptr) {
        builder.br(plan.new_entry_target);
    } else {
        builder.br(merge);
    }
    if (plan.replace_update_terminator && plan.update != nullptr &&
        plan.update->is_terminated()) {
        auto removed_terminator = plan.update->terminator()->remove_self();
        builder.set_insertion_point(plan.update);
        builder.br(merge);
    }
    // Rewrite merge PHIs: drop every loop edge and add the resolved value.
    for (auto i = 0u; i < plan.merge_phis.size(); ++i) {
        auto *phi = plan.merge_phis[i];
        if (phi == nullptr) { continue; }
        for (auto j = phi->incoming_count(); j-- > 0u;) {
            auto incoming = phi->incoming(j);
            if (incoming.block != nullptr && plan.region.contains(incoming.block)) {
                phi->remove_incoming(j);
            }
        }
        if (auto *value = plan.merge_values[i]; value != nullptr) {
            phi->add_incoming(value, plan.new_edge_block);
        }
    }
    // Replace the entry PHIs with their first-iteration values.
    for (auto i = 0u; i < plan.entry_phis.size(); ++i) {
        auto *phi = plan.entry_phis[i];
        auto *value = plan.entry_phi_values[i];
        if (phi == nullptr || value == nullptr) { continue; }
        luisa::vector<Use *> uses;
        for (auto *use : phi->use_list()) { uses.emplace_back(use); }
        for (auto *use : uses) {
            auto *user = use->user();
            if (user == nullptr || !user->isa<Instruction>()) { continue; }
            auto *user_block = static_cast<Instruction *>(user)->parent_block();
            if (user_block == nullptr || !plan.region.contains(user_block) ||
                user_block == plan.entry) {
                continue;
            }
            auto owned_use = use->remove_self();
            owned_use->set_value(value);
            value->use_list().push_front(std::move(owned_use));
        }
    }
    remove_region_blocks(def, plan);
}

// Collect the merge PHIs and resolve their loop-edge values.
[[nodiscard]] bool plan_merge_phi_rewrites(
    LoopRemovalPlan &plan, LoopEdgeValueMode mode) noexcept {
    if (plan.merge == nullptr) { return true; }
    luisa::vector<PhiInst *> phis;
    for (auto *inst : plan.merge->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        phis.emplace_back(static_cast<PhiInst *>(inst));
    }
    for (auto *phi : phis) {
        Value *loop_value = nullptr;
        auto has_loop_edge = false;
        for (auto i = 0u; i < phi->incoming_count(); ++i) {
            auto incoming = phi->incoming(i);
            if (incoming.block == nullptr || !plan.region.contains(incoming.block)) {
                continue;
            }
            if (has_loop_edge) {
                // Several loop edges into one PHI would need per-edge values
                // that the removal cannot preserve.
                return false;
            }
            has_loop_edge = true;
            if (!resolve_loop_edge_value(
                    incoming.value, plan.entry, plan.owner, plan.update,
                    plan.region, mode, loop_value)) {
                return false;
            }
            // The resolved value must outlive the removal: a value defined in a
            // removed block (for example the recurrence of a one-trip loop
            // computed in the header) would dangle.
            if (loop_value != nullptr && loop_value->isa<Instruction>()) {
                auto *value_block =
                    static_cast<Instruction *>(loop_value)->parent_block();
                if (value_block == nullptr) { return false; }
                for (auto *removed : plan.removed_blocks) {
                    if (value_block == removed) { return false; }
                }
            }
        }
        if (!has_loop_edge) { continue; }
        plan.merge_phis.emplace_back(phi);
        plan.merge_values.emplace_back(loop_value);
    }
    return true;
}

// Prove the exact trip count of a canonical counted structured loop.
[[nodiscard]] bool prove_symbolic_trip_count(
    BasicBlock *prepare, BasicBlock *update, BasicBlock *owner,
    Value *condition, bool continues_on_true,
    uint64_t &trip_count) noexcept {
    if (condition == nullptr) { return false; }
    Value *current = condition;
    auto negated = false;
    for (auto depth = 0u; depth < 8u; ++depth) {
        if (current == nullptr || !current->isa<ArithmeticInst>()) { break; }
        auto *arith = static_cast<ArithmeticInst *>(current);
        if (arith->op() != ArithmeticOp::UNARY_BIT_NOT ||
            arith->operand_count() != 1u ||
            arith->type() == nullptr || !arith->type()->is_bool()) {
            break;
        }
        auto *operand = arith->operand(0u);
        if (operand == nullptr || operand->type() == nullptr ||
            !operand->type()->is_bool()) {
            break;
        }
        current = operand;
        negated = !negated;
    }
    if (current == nullptr || !current->isa<ArithmeticInst>()) { return false; }
    auto *comparison = static_cast<ArithmeticInst *>(current);
    if (comparison->operand_count() != 2u) { return false; }
    LoopExitOp exit_op;
    switch (comparison->op()) {
        case ArithmeticOp::BINARY_LESS: exit_op = LoopExitOp::LESS; break;
        case ArithmeticOp::BINARY_LESS_EQUAL: exit_op = LoopExitOp::LESS_EQUAL; break;
        case ArithmeticOp::BINARY_GREATER: exit_op = LoopExitOp::GREATER; break;
        case ArithmeticOp::BINARY_GREATER_EQUAL: exit_op = LoopExitOp::GREATER_EQUAL; break;
        case ArithmeticOp::BINARY_EQUAL: exit_op = LoopExitOp::EQUAL; break;
        case ArithmeticOp::BINARY_NOT_EQUAL: exit_op = LoopExitOp::NOT_EQUAL; break;
        default: return false;
    }
    PhiInst *induction_phi = nullptr;
    Value *bound = nullptr;
    auto induction_is_lhs = true;
    for (auto i = 0u; i < 2u; ++i) {
        auto *operand = comparison->operand(i);
        if (operand == nullptr || !operand->isa<PhiInst>()) { continue; }
        auto *phi = static_cast<PhiInst *>(operand);
        if (phi->parent_block() != prepare) { continue; }
        induction_phi = phi;
        bound = comparison->operand(1u - i);
        induction_is_lhs = i == 0u;
        break;
    }
    if (induction_phi == nullptr || bound == nullptr) { return false; }
    if (!induction_is_lhs) { exit_op = swap_exit_op(exit_op); }
    auto continues_on_comparison_true =
        negated ? !continues_on_true : continues_on_true;
    if (!continues_on_comparison_true) { exit_op = invert_exit_op(exit_op); }
    int64_t start = 0;
    int64_t bound_value = 0;
    if (!resolve_static_int(induction_phi, prepare, owner, start) ||
        !decode_constant_int(bound, bound_value)) {
        return false;
    }
    Value *recurrence = nullptr;
    for (auto i = 0u; i < induction_phi->incoming_count(); ++i) {
        auto incoming = induction_phi->incoming(i);
        if (incoming.block == update) {
            recurrence = incoming.value;
            break;
        }
    }
    if (recurrence == nullptr || !recurrence->isa<ArithmeticInst>()) {
        return false;
    }
    auto *recurrence_inst = static_cast<ArithmeticInst *>(recurrence);
    if (recurrence_inst->operand_count() != 2u || recurrence_inst->type() != induction_phi->type()) {
        return false;
    }
    Value *stride_value = nullptr;
    auto negate = false;
    if (recurrence_inst->op() == ArithmeticOp::BINARY_ADD) {
        if (recurrence_inst->operand(0u) == induction_phi) {
            stride_value = recurrence_inst->operand(1u);
        } else if (recurrence_inst->operand(1u) == induction_phi) {
            stride_value = recurrence_inst->operand(0u);
        }
    } else if (recurrence_inst->op() == ArithmeticOp::BINARY_SUB &&
               recurrence_inst->operand(0u) == induction_phi) {
        stride_value = recurrence_inst->operand(1u);
        negate = true;
    }
    int64_t stride = 0;
    if (stride_value == nullptr || !decode_constant_int(stride_value, stride)) {
        return false;
    }
    if (negate) {
        if (stride == std::numeric_limits<int64_t>::min()) { return false; }
        stride = -stride;
    }
    return prove_trip_count(induction_phi->type(), start, bound_value, stride,
                            exit_op, trip_count);
}

[[nodiscard]] bool prove_structured_trip_count(
    LoopInst *loop, uint64_t &trip_count) noexcept {
    auto *owner = loop->parent_block();
    auto *prepare = loop->prepare_block();
    auto *body = loop->body_block();
    auto *update = loop->update_block();
    auto *merge = loop->merge_block();
    if (owner == nullptr || prepare == nullptr || body == nullptr ||
        update == nullptr || merge == nullptr || !prepare->is_terminated()) {
        return false;
    }
    auto *terminator = prepare->terminator();
    if (terminator->isa<BranchInst>()) {
        // An unconditional header branch either exits on the first check or
        // never exits at all.
        if (static_cast<BranchInst *>(terminator)->target_block() != merge) {
            return false;
        }
        trip_count = 0u;
        return true;
    }
    if (!terminator->isa<ConditionalBranchInst>()) { return false; }
    auto *branch = static_cast<ConditionalBranchInst *>(terminator);
    auto *true_target = branch->true_block();
    auto *false_target = branch->false_block();
    if (!((true_target == body && false_target == merge) ||
          (true_target == merge && false_target == body))) {
        return false;
    }
    auto continues_on_true = true_target == body;
    if (prove_symbolic_trip_count(prepare, update, owner, branch->condition(),
                                  continues_on_true, trip_count)) {
        return true;
    }
    // A statically decided first check still proves that the loop never runs.
    bool condition_value = false;
    if (evaluate_static_bool(branch->condition(), prepare, owner, condition_value)) {
        auto *taken = condition_value ? true_target : false_target;
        if (taken == merge) {
            trip_count = 0u;
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool process_loop_inst(
    FunctionDefinition *def, LoopInst *loop,
    LoopDeletionInfo &info) noexcept {
    if (loop == nullptr) { return false; }
    auto *owner = loop->parent_block();
    auto *prepare = loop->prepare_block();
    auto *body = loop->body_block();
    auto *update = loop->update_block();
    auto *merge = loop->merge_block();
    if (owner == nullptr || prepare == nullptr || body == nullptr ||
        update == nullptr || merge == nullptr || owner == merge ||
        body == update || !loop->metadata_list().empty()) {
        return false;
    }
    LoopRemovalPlan plan;
    plan.loop_inst = loop;
    plan.owner = owner;
    plan.entry = prepare;
    plan.update = update;
    plan.merge = merge;
    if (!collect_loop_region(prepare, merge, plan.region, plan.removed_blocks)) {
        return false;
    }
    if (!plan.region.contains(body) || !plan.region.contains(update)) {
        return false;
    }
    if (!verify_region_containment(plan.region, prepare, owner, merge)) {
        return false;
    }
    if (!region_values_are_contained(plan.region)) { return false; }
    uint64_t trip_count = 0u;
    if (!prove_structured_trip_count(loop, trip_count)) { return false; }
    if (trip_count == 0u) {
        // The header runs its own pure instructions once, then exits; nothing
        // else in the region executes.
        for (auto *inst : prepare->instructions()) {
            if (inst->isa<PhiInst>() || inst->is_terminator()) { continue; }
            if (!is_side_effect_free(inst)) { return false; }
        }
        plan.new_edge_block = owner;
        if (!plan_merge_phi_rewrites(plan, LoopEdgeValueMode::ZERO_TRIP)) {
            return false;
        }
        apply_loop_removal(def, plan);
        info.deleted_zero_trip_loop_count++;
        return true;
    }
    // Every remaining rewrite executes the body, so the induction recurrence
    // must be the single back edge and the update block must return to the
    // header unconditionally.
    if (count_region_targets(plan.region, prepare) != 1u ||
        !update->is_terminated()) {
        return false;
    }
    auto *update_terminator = update->terminator();
    if (!update_terminator->isa<BranchInst>() ||
        static_cast<BranchInst *>(update_terminator)->target_block() != prepare) {
        return false;
    }
    if (!region_is_acyclic(plan.removed_blocks, plan.region, update, prepare)) {
        return false;
    }
    if (!region_has_no_function_exit(plan.region, merge)) { return false; }
    if (count_region_targets(plan.region, merge) != 1u) { return false; }
    if (trip_count == 1u) {
        // The body executes exactly once, so it is kept verbatim and only the
        // header block disappears.
        for (auto *inst : prepare->instructions()) {
            if (inst->isa<PhiInst>() || inst->is_terminator()) { continue; }
            if (!is_side_effect_free(inst)) { return false; }
        }
        // PHIs in surviving blocks must not observe an edge from the removed
        // header.
        for (auto *block : plan.removed_blocks) {
            if (block == prepare) { continue; }
            for (auto *inst : block->instructions()) {
                if (!inst->isa<PhiInst>()) { break; }
                auto *phi = static_cast<PhiInst *>(inst);
                for (auto i = 0u; i < phi->incoming_count(); ++i) {
                    if (phi->incoming(i).block == prepare) { return false; }
                }
            }
        }
        for (auto *inst : prepare->instructions()) {
            if (!inst->isa<PhiInst>()) { break; }
            auto *phi = static_cast<PhiInst *>(inst);
            Value *preheader_value = nullptr;
            for (auto i = 0u; i < phi->incoming_count(); ++i) {
                auto incoming = phi->incoming(i);
                if (incoming.block == owner) {
                    preheader_value = incoming.value;
                    break;
                }
            }
            if (preheader_value == nullptr || !phi->metadata_list().empty()) {
                return false;
            }
            plan.entry_phis.emplace_back(phi);
            plan.entry_phi_values.emplace_back(preheader_value);
        }
        plan.new_entry_target = body;
        plan.new_edge_block = update;
        plan.replace_update_terminator = true;
        plan.removed_blocks.clear();
        plan.removed_blocks.emplace_back(prepare);
        if (!plan_merge_phi_rewrites(plan, LoopEdgeValueMode::ONE_TRIP)) {
            return false;
        }
        apply_loop_removal(def, plan);
        info.simplified_one_trip_loop_count++;
        return true;
    }
    // Dead finite loop: nothing inside the loop is observable.
    for (auto *block : plan.removed_blocks) {
        for (auto *inst : block->instructions()) {
            if (inst->isa<PhiInst>() || inst->is_terminator()) { continue; }
            if (!is_side_effect_free(inst)) { return false; }
        }
    }
    plan.new_edge_block = owner;
    if (!plan_merge_phi_rewrites(plan, LoopEdgeValueMode::DEAD)) {
        return false;
    }
    apply_loop_removal(def, plan);
    info.deleted_dead_loop_count++;
    return true;
}

[[nodiscard]] bool block_is_pure_until_terminator(BasicBlock *block) noexcept {
    if (block == nullptr) { return false; }
    for (auto *inst : block->instructions()) {
        if (inst->is_terminator()) { return true; }
        if (!is_side_effect_free(inst)) { return false; }
    }
    return false;
}

[[nodiscard]] bool block_breaks_to(BasicBlock *block, BasicBlock *merge) noexcept {
    if (block == nullptr || !block->is_terminated()) { return false; }
    auto *terminator = block->terminator();
    return terminator->isa<BreakInst>() &&
           static_cast<BreakInst *>(terminator)->target_block() == merge;
}

[[nodiscard]] bool process_simple_loop_inst(
    FunctionDefinition *def, SimpleLoopInst *loop,
    LoopDeletionInfo &info) noexcept {
    if (loop == nullptr) { return false; }
    auto *owner = loop->parent_block();
    auto *body = loop->body_block();
    auto *merge = loop->merge_block();
    if (owner == nullptr || body == nullptr || merge == nullptr ||
        owner == merge || !loop->metadata_list().empty()) {
        return false;
    }
    LoopRemovalPlan plan;
    plan.simple_loop_inst = loop;
    plan.owner = owner;
    plan.entry = body;
    plan.merge = merge;
    if (!collect_loop_region(body, merge, plan.region, plan.removed_blocks)) {
        return false;
    }
    if (!verify_region_containment(plan.region, body, owner, merge)) {
        return false;
    }
    if (!region_values_are_contained(plan.region)) { return false; }
    // The body executes once and then leaves the loop, so its pure prefix has
    // no observable effect.
    if (!block_is_pure_until_terminator(body)) { return false; }
    auto *terminator = body->terminator();
    if (terminator->isa<ContinueInst>()) { return false; }
    if (block_breaks_to(body, merge)) {
        // Straight-line exit on the first iteration.
    } else if (terminator->isa<ConditionalBranchInst>()) {
        auto *branch = static_cast<ConditionalBranchInst *>(terminator);
        bool condition = false;
        if (!evaluate_static_bool(branch->condition(), body, owner, condition)) {
            return false;
        }
        auto *taken = condition ? branch->true_block() : branch->false_block();
        if (taken == merge) {
            // Exits immediately.
        } else if (taken != nullptr && plan.region.contains(taken) &&
                   block_is_pure_until_terminator(taken) &&
                   block_breaks_to(taken, merge)) {
            // The taken arm only computes values and breaks.
        } else {
            return false;
        }
    } else if (terminator->isa<IfInst>()) {
        auto *if_inst = static_cast<IfInst *>(terminator);
        bool condition = false;
        if (!evaluate_static_bool(if_inst->condition(), body, owner, condition)) {
            return false;
        }
        auto *taken = condition ? if_inst->true_block() : if_inst->false_block();
        if (taken == nullptr || !plan.region.contains(taken) ||
            !block_is_pure_until_terminator(taken) ||
            !block_breaks_to(taken, merge)) {
            return false;
        }
    } else {
        return false;
    }
    // Reject any outer-loop continue/break or coroutine terminator inside the
    // region. A ContinueInst that targets a block inside `plan.region` (such as
    // the unreachable back-edge of `$while (false)`) is dead on 0-trip and
    // safely removed with the region.
    for (auto *block : plan.removed_blocks) {
        if (!block->is_terminated()) { return false; }
        auto *block_terminator = block->terminator();
        switch (block_terminator->derived_instruction_tag()) {
            case DerivedInstructionTag::CONTINUE: {
                auto *continue_inst = static_cast<ContinueInst *>(block_terminator);
                if (continue_inst->target_block() == nullptr ||
                    !plan.region.contains(continue_inst->target_block())) {
                    return false;
                }
                break;
            }
            case DerivedInstructionTag::AWAIT:
            case DerivedInstructionTag::ASYNC:
            case DerivedInstructionTag::SPAWN:
            case DerivedInstructionTag::JOIN:
            case DerivedInstructionTag::CORO_SUSPEND:
            case DerivedInstructionTag::CORO_RESUME:
            case DerivedInstructionTag::CORO_TERMINATE:
                return false;
            case DerivedInstructionTag::BREAK: {
                auto *break_inst = static_cast<BreakInst *>(block_terminator);
                if (break_inst->target_block() != merge) { return false; }
                break;
            }
            default: break;
        }
    }
    plan.new_edge_block = owner;
    if (!plan_merge_phi_rewrites(plan, LoopEdgeValueMode::ZERO_TRIP)) {
        return false;
    }
    apply_loop_removal(def, plan);
    info.deleted_zero_trip_loop_count++;
    return true;
}

void run_on_definition(FunctionDefinition *def, LoopDeletionInfo &info) noexcept {
    if (def == nullptr || def->body_block() == nullptr) { return; }
    // Deleting an inner loop can expose an outer dead loop, so restart the scan
    // after every successful rewrite. Each rewrite removes at least one loop, so
    // the bound is only a safety net against a pathological input.
    for (auto iteration = 0u; iteration < 64u; ++iteration) {
        luisa::vector<Instruction *> loops;
        def->traverse_instructions([&](Instruction *inst) noexcept {
            if (inst->isa<LoopInst>() || inst->isa<SimpleLoopInst>()) {
                loops.emplace_back(inst);
            }
        });
        auto changed = false;
        // Inner loops are discovered after their parents in physical order, so
        // walk the list backwards.
        for (auto i = loops.size(); i-- > 0u;) {
            auto *inst = loops[i];
            auto simplified = false;
            if (inst->isa<LoopInst>()) {
                simplified = process_loop_inst(
                    def, static_cast<LoopInst *>(inst), info);
            } else {
                simplified = process_simple_loop_inst(
                    def, static_cast<SimpleLoopInst *>(inst), info);
            }
            if (simplified) {
                changed = true;
                break;
            }
        }
        if (!changed) { break; }
    }
}

}// namespace

}// namespace detail

LoopDeletionInfo loop_deletion_pass_run_on_function(FunctionDefinition *def) noexcept {
    LoopDeletionInfo info;
    detail::run_on_definition(def, info);
    return info;
}

LoopDeletionInfo loop_deletion_pass_run_on_module(Module *module, PassReport *report) noexcept {
    LoopDeletionInfo info;
    if (module != nullptr) {
        for (auto *function : module->function_list()) {
            if (auto *def = function == nullptr ? nullptr : function->definition()) {
                detail::run_on_definition(def, info);
            }
        }
    }
    if (report != nullptr) {
        report->set("deleted_zero_trip_loop", info.deleted_zero_trip_loop_count);
        report->set("simplified_one_trip_loop", info.simplified_one_trip_loop_count);
        report->set("deleted_dead_loop", info.deleted_dead_loop_count);
    }
    return info;
}

}// namespace luisa::compute::xir
