#include <luisa/xir/passes/loop_predication.h>

#include <luisa/ast/type.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/clock.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/function_attrs.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/scalar_evolution.h>
#include <luisa/xir/passes/uniformity_analysis.h>
#include <luisa/xir/undefined.h>

#include <limits>
#include <utility>

#include "helpers.h"
#include "natural_loop.h"

namespace luisa::compute::xir {

namespace loop_predication_detail {

// ---------------------------------------------------------------------------
// Generic helpers
// ---------------------------------------------------------------------------

[[nodiscard]] bool contains_coro_ops(FunctionDefinition *def) noexcept {
    if (def == nullptr) { return false; }
    for (auto *block : def->basic_blocks()) {
        if (block == nullptr) { continue; }
        for (auto *inst : block->instructions()) {
            switch (inst->derived_instruction_tag()) {
                case DerivedInstructionTag::CORO_SUSPEND:
                case DerivedInstructionTag::CORO_RESUME:
                case DerivedInstructionTag::CORO_TERMINATE: return true;
                default: break;
            }
        }
    }
    return false;
}

[[nodiscard]] bool is_supported_integer_type(const Type *type) noexcept {
    return type != nullptr && (type->is_int() || type->is_uint()) &&
           !type->is_quantized() && type->size() >= 1u &&
           type->size() <= 8u;
}

[[nodiscard]] bool is_signed_type(const Type *type) noexcept {
    return type != nullptr && type->is_int() && !type->is_quantized();
}

[[nodiscard]] bool decode_constant_bits(
    const Value *value, uint64_t &bits) noexcept {
    if (value == nullptr || !value->isa<Constant>()) { return false; }
    auto *constant = static_cast<const Constant *>(value);
    auto *type = constant->type();
    if (type == nullptr) { return false; }
    if (type->is_int8()) {
        bits = static_cast<uint8_t>(constant->as<int8_t>());
    } else if (type->is_uint8()) {
        bits = constant->as<uint8_t>();
    } else if (type->is_int16()) {
        bits = static_cast<uint16_t>(constant->as<int16_t>());
    } else if (type->is_uint16()) {
        bits = constant->as<uint16_t>();
    } else if (type->is_int32()) {
        bits = static_cast<uint32_t>(constant->as<int32_t>());
    } else if (type->is_uint32()) {
        bits = constant->as<uint32_t>();
    } else if (type->is_int64()) {
        bits = static_cast<uint64_t>(constant->as<int64_t>());
    } else if (type->is_uint64()) {
        bits = constant->as<uint64_t>();
    } else {
        return false;
    }
    return true;
}

[[nodiscard]] bool decode_constant_int64(
    const Value *value, int64_t &out) noexcept {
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
        if (unsigned_value >
            static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return false;
        }
        out = static_cast<int64_t>(unsigned_value);
    } else {
        return false;
    }
    return true;
}

[[nodiscard]] Constant *create_constant_bits(
    Module *module, const Type *type, uint64_t bits) noexcept {
    if (module == nullptr || type == nullptr) { return nullptr; }
    if (type->is_int8()) {
        auto value = static_cast<int8_t>(static_cast<uint8_t>(bits));
        return module->create_constant(type, &value);
    }
    if (type->is_uint8()) {
        auto value = static_cast<uint8_t>(bits);
        return module->create_constant(type, &value);
    }
    if (type->is_int16()) {
        auto value = static_cast<int16_t>(static_cast<uint16_t>(bits));
        return module->create_constant(type, &value);
    }
    if (type->is_uint16()) {
        auto value = static_cast<uint16_t>(bits);
        return module->create_constant(type, &value);
    }
    if (type->is_int32()) {
        auto value = static_cast<int32_t>(static_cast<uint32_t>(bits));
        return module->create_constant(type, &value);
    }
    if (type->is_uint32()) {
        auto value = static_cast<uint32_t>(bits);
        return module->create_constant(type, &value);
    }
    if (type->is_int64()) {
        auto value = static_cast<int64_t>(bits);
        return module->create_constant(type, &value);
    }
    if (type->is_uint64()) {
        auto value = bits;
        return module->create_constant(type, &value);
    }
    return nullptr;
}

[[nodiscard]] bool constant_is_zero(
    const Value *value, const Type *type) noexcept {
    if (value == nullptr || type == nullptr || !value->isa<Constant>()) {
        return false;
    }
    auto *constant = static_cast<const Constant *>(value);
    if (constant->type() != type) { return false; }
    auto *data = static_cast<const uint8_t *>(constant->data());
    if (data == nullptr) { return false; }
    for (auto i = size_t{0u}; i < type->size(); i++) {
        if (data[i] != 0u) { return false; }
    }
    return true;
}

[[nodiscard]] Value *strip_boolean_not(Value *value, bool &negated) noexcept {
    negated = false;
    auto *current = value;
    for (auto depth = 0u; depth < 8u; depth++) {
        if (current == nullptr || !current->isa<ArithmeticInst>()) { break; }
        auto *arithmetic = static_cast<ArithmeticInst *>(current);
        if (arithmetic->op() != ArithmeticOp::UNARY_BIT_NOT ||
            arithmetic->operand_count() != 1u ||
            arithmetic->type() == nullptr ||
            !arithmetic->type()->is_bool()) {
            break;
        }
        auto *operand = arithmetic->operand(0u);
        if (operand == nullptr || operand->type() == nullptr ||
            !operand->type()->is_bool()) {
            break;
        }
        current = operand;
        negated = !negated;
    }
    return current;
}

[[nodiscard]] ArithmeticOp swap_comparison(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_LESS: return ArithmeticOp::BINARY_GREATER;
        case ArithmeticOp::BINARY_GREATER: return ArithmeticOp::BINARY_LESS;
        case ArithmeticOp::BINARY_LESS_EQUAL:
            return ArithmeticOp::BINARY_GREATER_EQUAL;
        case ArithmeticOp::BINARY_GREATER_EQUAL:
            return ArithmeticOp::BINARY_LESS_EQUAL;
        case ArithmeticOp::BINARY_EQUAL: return ArithmeticOp::BINARY_EQUAL;
        case ArithmeticOp::BINARY_NOT_EQUAL:
            return ArithmeticOp::BINARY_NOT_EQUAL;
        default: return op;
    }
}

[[nodiscard]] bool is_comparison_op(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_LESS:
        case ArithmeticOp::BINARY_GREATER:
        case ArithmeticOp::BINARY_LESS_EQUAL:
        case ArithmeticOp::BINARY_GREATER_EQUAL:
        case ArithmeticOp::BINARY_EQUAL:
        case ArithmeticOp::BINARY_NOT_EQUAL: return true;
        default: return false;
    }
}

[[nodiscard]] bool value_is_loop_invariant_at_preheader(
    Value *value, const NaturalLoop &loop,
    const DomTree &dom_tree, BasicBlock *preheader) noexcept {
    if (value == nullptr) { return false; }
    switch (value->derived_value_tag()) {
        case DerivedValueTag::CONSTANT:
        case DerivedValueTag::ARGUMENT:
        case DerivedValueTag::SPECIAL_REGISTER: return true;
        case DerivedValueTag::UNDEFINED:
        case DerivedValueTag::BASIC_BLOCK:
        case DerivedValueTag::FUNCTION: return false;
        case DerivedValueTag::INSTRUCTION: {
            auto *inst = static_cast<Instruction *>(value);
            auto *block = inst->parent_block();
            return block != nullptr && !loop.contains(block) &&
                   (block == preheader ||
                    dom_tree.dominates(block, preheader));
        }
    }
    return false;
}

[[nodiscard]] bool block_prefix_is_side_effect_free(
    BasicBlock *block, TerminatorInstruction *term) noexcept {
    if (block == nullptr || term == nullptr) { return false; }
    for (auto *inst : block->instructions()) {
        if (inst == term) { break; }
        if (inst->isa<PhiInst>()) { continue; }
        if (inst->is_terminator()) { return false; }
        auto memory = get_memory_info(inst);
        if (!memory.is_pure() || inst->isa<ClockInst>()) { return false; }
        switch (inst->derived_instruction_tag()) {
            case DerivedInstructionTag::ARITHMETIC:
            case DerivedInstructionTag::CAST:
            case DerivedInstructionTag::GEP: break;
            default: return false;
        }
    }
    return true;
}

[[nodiscard]] bool has_unique_predecessor(
    BasicBlock *block, BasicBlock *expected) noexcept {
    if (block == nullptr || expected == nullptr) { return false; }
    auto count = size_t{0u};
    auto only_expected = true;
    block->traverse_predecessors(
        false, [&](BasicBlock *pred) noexcept {
            count++;
            if (pred != expected) { only_expected = false; }
        });
    return only_expected && count == 1u;
}

[[nodiscard]] luisa::vector<BasicBlock *> block_predecessors(
    BasicBlock *block) noexcept {
    luisa::vector<BasicBlock *> predecessors;
    if (block == nullptr) { return predecessors; }
    block->traverse_predecessors(
        false, [&](BasicBlock *pred) noexcept {
            predecessors.emplace_back(pred);
        });
    return predecessors;
}

void erase_block(BasicBlock *block) noexcept {
    if (block == nullptr) { return; }
    auto block_owner = block->remove_self();
    luisa::vector<ManagedPtr<Instruction>> dead_instructions;
    while (!block->instructions().empty()) {
        auto *front = block->instructions().front();
        dead_instructions.emplace_back(front->remove_self());
    }
}

void erase_dead_pure_condition_chain(Value *root) noexcept {
    if (root == nullptr) { return; }
    luisa::vector<Instruction *> chain;
    auto *current = root;
    for (auto depth = 0u; depth < 16u; depth++) {
        if (current == nullptr || !current->isa<Instruction>()) { break; }
        auto *inst = static_cast<Instruction *>(current);
        if (inst->parent_block() == nullptr || inst->is_terminator()) {
            break;
        }
        auto tag = inst->derived_instruction_tag();
        if (tag != DerivedInstructionTag::ARITHMETIC &&
            tag != DerivedInstructionTag::CAST) {
            break;
        }
        auto memory = get_memory_info(inst);
        if (!memory.is_pure() || inst->isa<ClockInst>()) { break; }
        chain.emplace_back(inst);
        if (tag == DerivedInstructionTag::ARITHMETIC) {
            auto *arithmetic = static_cast<ArithmeticInst *>(inst);
            if (arithmetic->op() == ArithmeticOp::UNARY_BIT_NOT &&
                arithmetic->operand_count() == 1u) {
                current = arithmetic->operand(0u);
                continue;
            }
        }
        break;
    }
    for (auto *inst : chain) {
        if (inst->parent_block() != nullptr &&
            inst->use_list().empty()) {
            static_cast<void>(inst->remove_self());
        }
    }
}

struct LoopConvergenceInfo {
    enum class Requirement : uint8_t {
        NONE,
        SUBGROUP,
        WORKGROUP,
    };
    Requirement requirement{Requirement::NONE};
};

[[nodiscard]] bool is_warp_thread_group_op(ThreadGroupOp op) noexcept {
    switch (op) {
        case ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE:
        case ThreadGroupOp::WARP_FIRST_ACTIVE_LANE:
        case ThreadGroupOp::WARP_ACTIVE_ALL_EQUAL:
        case ThreadGroupOp::WARP_ACTIVE_BIT_AND:
        case ThreadGroupOp::WARP_ACTIVE_BIT_OR:
        case ThreadGroupOp::WARP_ACTIVE_BIT_XOR:
        case ThreadGroupOp::WARP_ACTIVE_COUNT_BITS:
        case ThreadGroupOp::WARP_ACTIVE_MAX:
        case ThreadGroupOp::WARP_ACTIVE_MIN:
        case ThreadGroupOp::WARP_ACTIVE_PRODUCT:
        case ThreadGroupOp::WARP_ACTIVE_SUM:
        case ThreadGroupOp::WARP_ACTIVE_ALL:
        case ThreadGroupOp::WARP_ACTIVE_ANY:
        case ThreadGroupOp::WARP_ACTIVE_BIT_MASK:
        case ThreadGroupOp::WARP_PREFIX_COUNT_BITS:
        case ThreadGroupOp::WARP_PREFIX_SUM:
        case ThreadGroupOp::WARP_PREFIX_PRODUCT:
        case ThreadGroupOp::WARP_READ_LANE:
        case ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE:
        case ThreadGroupOp::WARP_BROADCAST:
        case ThreadGroupOp::WARP_SHUFFLE_XOR:
        case ThreadGroupOp::WARP_SHUFFLE_UP:
        case ThreadGroupOp::WARP_SHUFFLE_DOWN:
        case ThreadGroupOp::WARP_PREFIX_COUNT_BITS_INCLUSIVE:
        case ThreadGroupOp::WARP_PREFIX_SUM_INCLUSIVE:
        case ThreadGroupOp::WARP_PREFIX_PRODUCT_INCLUSIVE:
        case ThreadGroupOp::WARP_LAST_ACTIVE_LANE:
        case ThreadGroupOp::WARP_BALLOT_FIND_MSB:
        case ThreadGroupOp::WARP_BALLOT_BIT_EXTRACT:
        case ThreadGroupOp::WARP_INVERSE_BALLOT:
        case ThreadGroupOp::SYNCHRONIZE_SUBGROUP:
        case ThreadGroupOp::WARP_MATCH_ANY:
        case ThreadGroupOp::WARP_MULTI_PREFIX_SUM:
        case ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT:
        case ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND:
        case ThreadGroupOp::WARP_MULTI_PREFIX_BIT_OR:
        case ThreadGroupOp::WARP_MULTI_PREFIX_BIT_XOR:
        case ThreadGroupOp::WARP_MULTI_PREFIX_COUNT_BITS:
        case ThreadGroupOp::WARP_CLUSTERED_SUM:
        case ThreadGroupOp::WARP_CLUSTERED_PRODUCT:
        case ThreadGroupOp::WARP_CLUSTERED_MIN:
        case ThreadGroupOp::WARP_CLUSTERED_MAX:
        case ThreadGroupOp::WARP_CLUSTERED_BIT_AND:
        case ThreadGroupOp::WARP_CLUSTERED_BIT_OR:
        case ThreadGroupOp::WARP_CLUSTERED_BIT_XOR:
        case ThreadGroupOp::QUAD_READ_LANE_AT:
        case ThreadGroupOp::QUAD_SWAP_X:
        case ThreadGroupOp::QUAD_SWAP_Y:
        case ThreadGroupOp::QUAD_SWAP_DIAGONAL:
        case ThreadGroupOp::QUAD_ALL:
        case ThreadGroupOp::QUAD_ANY:
        case ThreadGroupOp::WARP_ROTATE:
            return true;
        default: return false;
    }
}

[[nodiscard]] bool is_implicit_lod_sample_query(ResourceQueryOp op) noexcept {
    switch (op) {
        case ResourceQueryOp::TEXTURE2D_SAMPLE:
        case ResourceQueryOp::TEXTURE3D_SAMPLE:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_SAMPLER:
            return true;
        default: return false;
    }
}

[[nodiscard]] LoopConvergenceInfo::Requirement loop_convergence_requirement(
    const NaturalLoop &loop, const FunctionAttrsAnalysis *attrs) noexcept {
    using Requirement = LoopConvergenceInfo::Requirement;
    auto requirement = Requirement::NONE;
    auto raise = [&](Requirement value) noexcept {
        if (static_cast<uint8_t>(value) >
            static_cast<uint8_t>(requirement)) {
            requirement = value;
        }
    };
    auto scan_block = [&](BasicBlock *block) noexcept {
        if (block == nullptr) { return; }
        for (auto *inst : block->instructions()) {
            if (inst == nullptr) { continue; }
            if (inst->isa<ThreadGroupInst>()) {
                auto *thread_group = static_cast<ThreadGroupInst *>(inst);
                switch (thread_group->op()) {
                    case ThreadGroupOp::SYNCHRONIZE_BLOCK:
                    case ThreadGroupOp::SPLIT_BARRIER_ARRIVE:
                    case ThreadGroupOp::SPLIT_BARRIER_WAIT:
                        raise(Requirement::WORKGROUP);
                        break;
                    // setmaxnreg operates on a warpgroup; prefetch_l2 needs no convergence.
                    case ThreadGroupOp::SET_MAX_NREG:
                        raise(Requirement::WORKGROUP);
                        break;
                    case ThreadGroupOp::PREFETCH_L2:
                        break;
                    case ThreadGroupOp::RASTER_QUAD_DDX:
                    case ThreadGroupOp::RASTER_QUAD_DDY:
                    case ThreadGroupOp::SHADER_EXECUTION_REORDER:
                        raise(Requirement::SUBGROUP);
                        break;
                    default:
                        if (is_warp_thread_group_op(thread_group->op())) {
                            raise(Requirement::SUBGROUP);
                        }
                        break;
                }
            } else if (inst->isa<ResourceQueryInst>()) {
                auto *query = static_cast<ResourceQueryInst *>(inst);
                if (is_implicit_lod_sample_query(query->op())) {
                    raise(Requirement::SUBGROUP);
                }
            } else if (inst->isa<CallInst>()) {
                auto *call = static_cast<CallInst *>(inst);
                if (attrs != nullptr) {
                    if (auto *effects = attrs->get(call->callee());
                        effects != nullptr) {
                        if (effects->is_convergent ||
                            effects->is_volatile_or_sync) {
                            raise(Requirement::WORKGROUP);
                        }
                    } else {
                        raise(Requirement::WORKGROUP);
                    }
                } else {
                    raise(Requirement::WORKGROUP);
                }
            }
        }
    };
    scan_block(loop.header);
    for (auto *block : loop.body_blocks) { scan_block(block); }
    return requirement;
}

// ---------------------------------------------------------------------------
// Canonical counted loop matcher
// ---------------------------------------------------------------------------

struct CountedLoopShape {
    NaturalLoop loop;
    BasicBlock *header{nullptr};
    PhiInst *induction_phi{nullptr};
    Value *start{nullptr};
    Value *bound{nullptr};
    ArithmeticInst *comparison{nullptr};
    ConditionalBranchInst *header_branch{nullptr};
    BasicBlock *body_entry{nullptr};
    BasicBlock *exit_block{nullptr};
    ArithmeticInst *increment{nullptr};
    size_t comparison_bound_operand_index{0u};
    bool normalized_strict_less{false};
    bool condition_negated{false};
};

[[nodiscard]] bool match_counted_loop(
    const NaturalLoop &loop, const DomTree &dom_tree,
    CountedLoopShape &shape) noexcept {
    shape = {};
    if (loop.header == nullptr || loop.preheader == nullptr ||
        loop.latches.size() != 1u ||
        loop.exit_blocks.size() != 1u) {
        return false;
    }
    auto *header = loop.header;
    auto *preheader = loop.preheader;
    auto *latch = loop.latches.front();
    if (latch == nullptr || !header->is_terminated() ||
        !preheader->is_terminated() || !latch->is_terminated()) {
        return false;
    }
    auto *preheader_term = preheader->terminator();
    if (!preheader_term->isa<BranchInst>() ||
        static_cast<BranchInst *>(preheader_term)->target_block() != header) {
        return false;
    }
    auto *header_term = header->terminator();
    if (!header_term->isa<ConditionalBranchInst>()) { return false; }
    auto *branch = static_cast<ConditionalBranchInst *>(header_term);
    auto *true_target = branch->true_block();
    auto *false_target = branch->false_block();
    if (true_target == nullptr || false_target == nullptr ||
        true_target == false_target) {
        return false;
    }
    auto true_inside = loop.contains(true_target);
    auto false_inside = loop.contains(false_target);
    if (true_inside == false_inside) { return false; }
    auto *exit_block = loop.exit_blocks.front();
    if (exit_block == nullptr || loop.contains(exit_block)) { return false; }
    auto *body_entry = true_inside ? true_target : false_target;
    auto *exit_target = true_inside ? false_target : true_target;
    if (exit_target != exit_block || body_entry == header) {
        return false;
    }
    bool negated = false;
    auto *condition = strip_boolean_not(branch->condition(), negated);
    if (condition == nullptr || !condition->isa<ArithmeticInst>()) {
        return false;
    }
    auto *comparison = static_cast<ArithmeticInst *>(condition);
    if (comparison->parent_block() != header ||
        comparison->operand_count() != 2u ||
        !is_comparison_op(comparison->op())) {
        return false;
    }
    auto *lhs = comparison->operand(0u);
    auto *rhs = comparison->operand(1u);
    if (lhs == nullptr || rhs == nullptr) { return false; }
    auto continue_when_cmp_true =
        negated ? false_inside : true_inside;

    for (auto *inst : header->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(inst);
        auto *type = phi->type();
        if (!is_supported_integer_type(type)) { continue; }
        if (phi->incoming_count() != 2u) { continue; }
        Value *start = nullptr;
        Value *recurrence = nullptr;
        for (auto i = size_t{0u}; i < 2u; i++) {
            auto incoming = phi->incoming(i);
            if (incoming.block == preheader) {
                start = incoming.value;
            } else if (incoming.block == latch) {
                recurrence = incoming.value;
            }
        }
        if (start == nullptr || recurrence == nullptr ||
            !recurrence->isa<ArithmeticInst>()) {
            continue;
        }
        auto *add = static_cast<ArithmeticInst *>(recurrence);
        if (add->op() != ArithmeticOp::BINARY_ADD ||
            add->operand_count() != 2u || add->type() != type) {
            continue;
        }
        Value *stride_value = nullptr;
        if (add->operand(0u) == phi) {
            stride_value = add->operand(1u);
        } else if (add->operand(1u) == phi) {
            stride_value = add->operand(0u);
        } else {
            continue;
        }
        uint64_t stride_bits = 0u;
        if (!decode_constant_bits(stride_value, stride_bits) ||
            stride_bits != 1u) {
            continue;
        }
        auto *increment_block = add->parent_block();
        if (increment_block == nullptr || !loop.contains(increment_block)) {
            continue;
        }
        Value *bound = nullptr;
        auto lhs_is_induction = false;
        if (lhs == phi) {
            bound = rhs;
            lhs_is_induction = true;
        } else if (rhs == phi) {
            bound = lhs;
            lhs_is_induction = false;
        } else {
            continue;
        }
        if (bound == nullptr || bound->type() != type ||
            !value_is_loop_invariant_at_preheader(
                bound, loop, dom_tree, preheader)) {
            continue;
        }
        auto normalized_op = lhs_is_induction ?
                                 comparison->op() :
                                 swap_comparison(comparison->op());
        auto normalized_strict_less = false;
        if (lhs_is_induction) {
            normalized_strict_less =
                (continue_when_cmp_true &&
                 normalized_op == ArithmeticOp::BINARY_LESS) ||
                (!continue_when_cmp_true &&
                 normalized_op == ArithmeticOp::BINARY_GREATER_EQUAL);
        } else {
            normalized_strict_less =
                (continue_when_cmp_true &&
                 normalized_op == ArithmeticOp::BINARY_GREATER) ||
                (!continue_when_cmp_true &&
                 normalized_op == ArithmeticOp::BINARY_LESS_EQUAL);
        }
        if (!normalized_strict_less) { continue; }
        shape.loop = loop;
        shape.header = header;
        shape.induction_phi = phi;
        shape.start = start;
        shape.bound = bound;
        shape.comparison = comparison;
        shape.header_branch = branch;
        shape.body_entry = body_entry;
        shape.exit_block = exit_block;
        shape.increment = add;
        shape.comparison_bound_operand_index =
            lhs_is_induction ? 1u : 0u;
        shape.normalized_strict_less = true;
        shape.condition_negated = negated;
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Break-guard folding
// ---------------------------------------------------------------------------

[[nodiscard]] bool exit_phi_values_match_break_guard(
    BasicBlock *exit_block, BasicBlock *header,
    BasicBlock *guard_block) noexcept {
    for (auto *inst : exit_block->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(inst);
        Value *header_value = nullptr;
        Value *guard_value = nullptr;
        auto header_count = size_t{0u};
        auto guard_count = size_t{0u};
        for (auto i = size_t{0u}; i < phi->incoming_count(); i++) {
            auto incoming = phi->incoming(i);
            if (incoming.block == header) {
                header_value = incoming.value;
                header_count++;
            } else if (incoming.block == guard_block) {
                guard_value = incoming.value;
                guard_count++;
            }
        }
        if (header_count != 1u || guard_count != 1u ||
            header_value == nullptr || guard_value == nullptr ||
            header_value != guard_value) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool header_condition_chain_is_exclusive(
    ConditionalBranchInst *branch, ArithmeticInst *comparison) noexcept {
    if (branch == nullptr || comparison == nullptr) { return false; }
    if (!has_single_use(comparison)) { return false; }
    auto *root = branch->condition();
    auto *current = root;
    for (auto depth = 0u; depth < 8u; depth++) {
        if (current == comparison) { return true; }
        if (current == nullptr || !current->isa<ArithmeticInst>()) {
            return false;
        }
        auto *arithmetic = static_cast<ArithmeticInst *>(current);
        if (arithmetic->op() != ArithmeticOp::UNARY_BIT_NOT ||
            arithmetic->operand_count() != 1u) {
            return false;
        }
        if (!has_single_use(arithmetic)) { return false; }
        current = arithmetic->operand(0u);
    }
    return current == comparison;
}

[[nodiscard]] bool try_fold_break_guard(
    FunctionDefinition *definition, const NaturalLoop &loop,
    const DomTree &dom_tree, const UniformityAnalysis *uniformity,
    const FunctionAttrsAnalysis *attrs,
    LoopPredicationInfo &info) noexcept {
    CountedLoopShape shape;
    if (!match_counted_loop(loop, dom_tree, shape)) { return false; }
    if (loop.exit_edges.size() != 2u) { return false; }
    BasicBlock *header_exit = nullptr;
    BasicBlock *guard_block = nullptr;
    for (auto &&edge : loop.exit_edges) {
        if (edge.second != shape.exit_block) { return false; }
        if (edge.first == shape.header) {
            if (header_exit != nullptr) { return false; }
            header_exit = edge.first;
        } else {
            if (guard_block != nullptr) { return false; }
            guard_block = edge.first;
        }
    }
    if (header_exit != shape.header || guard_block == nullptr ||
        guard_block == shape.header || !loop.contains(guard_block)) {
        return false;
    }
    // The guard must be reached from the header's body edge through a chain
    // of unconditionally executed, side-effect-free blocks.
    if (!has_unique_predecessor(shape.body_entry, shape.header)) {
        return false;
    }
    auto *current = shape.body_entry;
    auto found_guard = false;
    auto chain_limit = loop.body_blocks.size() + 2u;
    for (auto step = size_t{0u}; step <= chain_limit; step++) {
        if (current == nullptr || !loop.contains(current) ||
            !current->is_terminated()) {
            return false;
        }
        if (current == guard_block) {
            found_guard = true;
            break;
        }
        auto *term = current->terminator();
        if (!term->isa<BranchInst>()) {
            // A conditional/exit block before the guard is not a trivial
            // straight-line entry.
            return false;
        }
        if (!block_prefix_is_side_effect_free(current, term)) {
            return false;
        }
        auto *next = static_cast<BranchInst *>(term)->target_block();
        if (next == nullptr || !loop.contains(next) || next == shape.header) {
            return false;
        }
        if (!has_unique_predecessor(next, current)) { return false; }
        current = next;
    }
    if (!found_guard) { return false; }
    auto *guard_term = guard_block->is_terminated() ?
                           guard_block->terminator() :
                           nullptr;
    if (guard_term == nullptr ||
        !guard_term->isa<ConditionalBranchInst>()) {
        return false;
    }
    if (!block_prefix_is_side_effect_free(guard_block, guard_term)) {
        return false;
    }
    auto *guard_branch = static_cast<ConditionalBranchInst *>(guard_term);
    auto *true_target = guard_branch->true_block();
    auto *false_target = guard_branch->false_block();
    if (true_target == nullptr || false_target == nullptr ||
        true_target == false_target) {
        return false;
    }
    auto true_exits = true_target == shape.exit_block;
    auto false_exits = false_target == shape.exit_block;
    if (true_exits == false_exits) { return false; }
    auto *continue_target = true_exits ? false_target : true_target;
    if (!loop.contains(continue_target)) { return false; }
    bool guard_negated = false;
    auto *guard_condition =
        strip_boolean_not(guard_branch->condition(), guard_negated);
    if (guard_condition == nullptr ||
        !guard_condition->isa<ArithmeticInst>()) {
        return false;
    }
    auto *guard_comparison =
        static_cast<ArithmeticInst *>(guard_condition);
    if (guard_comparison->operand_count() != 2u ||
        !is_comparison_op(guard_comparison->op())) {
        return false;
    }
    auto *guard_lhs = guard_comparison->operand(0u);
    auto *guard_rhs = guard_comparison->operand(1u);
    if (guard_lhs == nullptr || guard_rhs == nullptr) { return false; }
    Value *limit = nullptr;
    auto lhs_is_induction = false;
    if (guard_lhs == shape.induction_phi) {
        limit = guard_rhs;
        lhs_is_induction = true;
    } else if (guard_rhs == shape.induction_phi) {
        limit = guard_lhs;
        lhs_is_induction = false;
    } else {
        return false;
    }
    auto *induction_type = shape.induction_phi->type();
    if (limit == nullptr || limit->type() != induction_type ||
        !value_is_loop_invariant_at_preheader(
            limit, loop, dom_tree, shape.loop.preheader)) {
        return false;
    }
    auto guard_exit_on_true = true_exits;
    auto exit_when_cmp_true = guard_negated ?
                                  !guard_exit_on_true :
                                  guard_exit_on_true;
    auto guard_op = lhs_is_induction ?
                        guard_comparison->op() :
                        swap_comparison(guard_comparison->op());
    // Exit predicate must be `induction >= limit`.
    auto exit_is_ge_limit =
        (exit_when_cmp_true &&
         guard_op == ArithmeticOp::BINARY_GREATER_EQUAL) ||
        (!exit_when_cmp_true &&
         guard_op == ArithmeticOp::BINARY_LESS);
    if (!exit_is_ge_limit) { return false; }
    if (!exit_phi_values_match_break_guard(
            shape.exit_block, shape.header, guard_block)) {
        return false;
    }
    if (!header_condition_chain_is_exclusive(
            shape.header_branch, shape.comparison)) {
        return false;
    }
    // Do not change a uniform barrier trip count into a divergent one.
    auto requirement = loop_convergence_requirement(loop, attrs);
    if (requirement != LoopConvergenceInfo::Requirement::NONE &&
        uniformity != nullptr) {
        auto scope = requirement == LoopConvergenceInfo::Requirement::WORKGROUP ?
                         UniformityScope::WORKGROUP :
                         UniformityScope::SUBGROUP;
        if (uniformity->is_uniform(shape.bound, scope) &&
            !uniformity->is_uniform(limit, scope)) {
            return false;
        }
    }

    // Insert min(N, limit) into the preheader.
    auto *preheader = shape.loop.preheader;
    auto *preheader_term = preheader->terminator();
    XIRBuilder builder;
    builder.set_insertion_point(preheader_term->prev());
    auto *less = builder.call(
        Type::of<bool>(), ArithmeticOp::BINARY_LESS,
        {shape.bound, limit});
    auto *new_bound = builder.call(
        induction_type, ArithmeticOp::SELECT,
        {limit, shape.bound, less});
    shape.comparison->set_operand(
        shape.comparison_bound_operand_index, new_bound);

      // Fold the internal guard to an unconditional continue.
      builder.set_insertion_point(guard_branch->prev());
      static_cast<void>(builder.br(continue_target));
      auto *guard_condition_value = guard_branch->condition();
      static_cast<void>(guard_branch->remove_self());
      erase_dead_pure_condition_chain(guard_condition_value);
    for (auto *inst : shape.exit_block->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(inst);
        for (auto i = phi->incoming_count(); i-- > 0u;) {
            if (phi->incoming(i).block == guard_block) {
                phi->remove_incoming(i);
            }
        }
    }
    info.folded_break_guard_count++;
    return true;
}

// ---------------------------------------------------------------------------
// IRCE
// ---------------------------------------------------------------------------

struct RangeCheckDiamond {
    BasicBlock *guard_block{nullptr};
    BasicBlock *then_arm{nullptr};
    BasicBlock *else_arm{nullptr};
    BasicBlock *merge_block{nullptr};
    BasicBlock *continue_block{nullptr};
    Value *hi{nullptr};
};

class PredicationCloneValueResolver final : public InstructionCloneValueResolver {
private:
    luisa::unordered_map<const Value *, Value *> _values;

public:
    void map(const Value *source, Value *clone) noexcept {
        if (source != nullptr && clone != nullptr) {
            _values.emplace(source, clone);
        }
    }

    [[nodiscard]] Value *resolve(const Value *value) noexcept override {
        if (value == nullptr) { return nullptr; }
        if (auto iter = _values.find(value); iter != _values.end()) {
            return iter->second;
        }
        return const_cast<Value *>(value);
    }
};

void clone_block_metadata(
    const BasicBlock *source, BasicBlock *destination) noexcept {
    for (auto *metadata : source->metadata_list()) {
        destination->metadata_list().push_front(metadata->clone());
    }
}

[[nodiscard]] bool instruction_has_outside_uses(
    Instruction *inst, const NaturalLoop &loop,
    bool require_phi_use_from_block = false,
    BasicBlock *expected_phi_edge_block = nullptr) noexcept {
    if (inst == nullptr || inst->use_list().empty()) { return false; }
    for (auto *use : inst->use_list()) {
        auto *user = use == nullptr ? nullptr : use->user();
        if (user == nullptr || !user->isa<Instruction>()) { return true; }
        auto *user_inst = static_cast<Instruction *>(user);
        auto *user_block = user_inst->parent_block();
        if (require_phi_use_from_block) {
            if (!user_inst->isa<PhiInst>()) { return true; }
            auto *phi = static_cast<PhiInst *>(user_inst);
            auto matched = false;
            for (auto i = size_t{0u}; i < phi->incoming_count(); i++) {
                if (phi->incoming_use(i).value == use) {
                    matched = phi->incoming(i).block ==
                              expected_phi_edge_block;
                    break;
                }
            }
            if (!matched) { return true; }
            continue;
        }
        if (user_block == nullptr || !loop.contains(user_block)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool find_range_check_diamond(
    const NaturalLoop &loop, const DomTree &dom_tree,
    const luisa::vector<BasicBlock *> &loop_blocks,
    CountedLoopShape &shape, RangeCheckDiamond &diamond) noexcept {
    diamond = {};
    for (auto *block : loop_blocks) {
        if (block == nullptr || block == shape.header ||
            !block->is_terminated()) {
            continue;
        }
        auto *term = block->terminator();
        if (!term->isa<ConditionalBranchInst>()) { continue; }
        auto *branch = static_cast<ConditionalBranchInst *>(term);
        auto *true_target = branch->true_block();
        auto *false_target = branch->false_block();
        if (true_target == nullptr || false_target == nullptr ||
            true_target == false_target) {
            continue;
        }
        if (!loop.contains(true_target) ||
            !loop.contains(false_target)) {
            continue;
        }
        bool negated = false;
        auto *condition =
            strip_boolean_not(branch->condition(), negated);
        if (condition == nullptr || !condition->isa<ArithmeticInst>()) {
            continue;
        }
        auto *comparison = static_cast<ArithmeticInst *>(condition);
        if (comparison->operand_count() != 2u ||
            !is_comparison_op(comparison->op())) {
            continue;
        }
        auto *lhs = comparison->operand(0u);
        auto *rhs = comparison->operand(1u);
        if (lhs == nullptr || rhs == nullptr) { continue; }
        Value *hi = nullptr;
        auto lhs_is_induction = false;
        if (lhs == shape.induction_phi) {
            hi = rhs;
            lhs_is_induction = true;
        } else if (rhs == shape.induction_phi) {
            hi = lhs;
            lhs_is_induction = false;
        } else {
            continue;
        }
        auto *induction_type = shape.induction_phi->type();
        if (hi == nullptr || hi->type() != induction_type ||
            !value_is_loop_invariant_at_preheader(
                hi, loop, dom_tree, shape.loop.preheader)) {
            continue;
        }
        auto normalized_op = lhs_is_induction ?
                                 comparison->op() :
                                 swap_comparison(comparison->op());
        auto cmp_true_on_branch_true = !negated;
        bool less_on_branch_true = false;
        if (normalized_op == ArithmeticOp::BINARY_LESS) {
            less_on_branch_true = cmp_true_on_branch_true;
        } else if (normalized_op == ArithmeticOp::BINARY_GREATER_EQUAL) {
            less_on_branch_true = !cmp_true_on_branch_true;
        } else {
            continue;
        }
        auto *then_arm = less_on_branch_true ?
                             true_target :
                             false_target;
        auto *else_arm = less_on_branch_true ?
                             false_target :
                             true_target;
        if (then_arm == else_arm || then_arm == block ||
            else_arm == block) {
            continue;
        }
        if (!then_arm->is_terminated() ||
            !else_arm->is_terminated()) {
            continue;
        }
        auto *then_term = then_arm->terminator();
        auto *else_term = else_arm->terminator();
        if (!then_term->isa<BranchInst>() ||
            !else_term->isa<BranchInst>()) {
            continue;
        }
        auto *merge = static_cast<BranchInst *>(then_term)->target_block();
        if (merge == nullptr || merge == block ||
            merge == then_arm || merge == else_arm ||
            !loop.contains(merge) ||
            static_cast<BranchInst *>(else_term)->target_block() != merge) {
            continue;
        }
        if (!has_unique_predecessor(then_arm, block) ||
            !has_unique_predecessor(else_arm, block)) {
            continue;
        }
        auto merge_preds = block_predecessors(merge);
        if (merge_preds.size() != 2u) { continue; }
        auto saw_then = false;
        auto saw_else = false;
        for (auto *pred : merge_preds) {
            if (pred == then_arm) {
                saw_then = true;
            } else if (pred == else_arm) {
                saw_else = true;
            }
        }
        if (!saw_then || !saw_else) { continue; }
        diamond.guard_block = block;
        diamond.then_arm = then_arm;
        diamond.else_arm = else_arm;
        diamond.merge_block = merge;
        diamond.continue_block = merge;
        diamond.hi = hi;
        return true;
    }
    return false;
}

[[nodiscard]] bool try_irce(
    FunctionDefinition *definition, const NaturalLoop &loop,
    const luisa::vector<NaturalLoop> &all_loops,
    const DomTree &dom_tree, const SCEVAnalysis &scev,
    const UniformityAnalysis *uniformity,
    const FunctionAttrsAnalysis *attrs,
    const LoopPredicationOptions &options,
    LoopPredicationInfo &info) noexcept {
    CountedLoopShape shape;
    if (!match_counted_loop(loop, dom_tree, shape)) { return false; }
    if (loop.exit_edges.size() != 1u ||
        loop.exit_edges.front().first != shape.header ||
        loop.exit_edges.front().second != shape.exit_block) {
        return false;
    }
    auto *induction_type = shape.induction_phi->type();
    if (!constant_is_zero(shape.start, induction_type)) {
        return false;
    }
    for (auto &&other : all_loops) {
        if (other.header != loop.header &&
            loop.contains(other.header)) {
            return false; // No nested loops.
        }
    }
    if (definition->parent_module() == nullptr) { return false; }
    auto exit_preds = block_predecessors(shape.exit_block);
    if (exit_preds.size() != 1u ||
        exit_preds.front() != shape.header) {
        return false;
    }
    size_t loop_inst_count = 0u;
    luisa::vector<BasicBlock *> loop_blocks;
    definition->traverse_basic_blocks(
        BasicBlockTraversalOrder::REVERSE_POST_ORDER,
        [&](BasicBlock *block) noexcept {
            if (loop.contains(block)) {
                loop_blocks.emplace_back(block);
                loop_inst_count += block->instructions().count_size();
            }
        });
    if (loop_inst_count > options.max_irce_body_insts) {
        return false;
    }
    // SCEV proof that the induction recurrence is affine with start 0,
    // stride +1, and no wrap in its own signedness.
    auto *scev_iv = scev.get(static_cast<const Value *>(shape.induction_phi));
    if (scev_iv == nullptr ||
        scev_iv->kind() != SCEV::Kind::ADD_REC) {
        return false;
    }
    auto *add_rec = static_cast<const SCEVAddRec *>(scev_iv);
    if (add_rec->type() != induction_type ||
        !((is_signed_type(induction_type) && add_rec->has_nsw()) ||
          (!is_signed_type(induction_type) && add_rec->has_nuw()))) {
        return false;
    }
    RangeCheckDiamond diamond;
    if (!find_range_check_diamond(
            loop, dom_tree, loop_blocks, shape, diamond)) {
        return false;
    }
    // No outside uses of non-header loop instructions; header instructions may
    // be used outside (exit block / dominated blocks) and are mapped to the
    // cloned post-header values.
    for (auto *block : loop_blocks) {
        if (block == shape.header) { continue; }
        for (auto *inst : block->instructions()) {
            if (inst == nullptr || inst->type() == nullptr ||
                inst->use_list().empty()) {
                continue;
            }
            if (instruction_has_outside_uses(inst, loop)) {
                return false;
            }
        }
    }
    // Every outside use of an else-arm value must be a phi edge from the
    // else arm (removed when the else arm is deleted from the main loop).
    for (auto *inst : diamond.else_arm->instructions()) {
        if (inst == nullptr || inst->use_list().empty()) { continue; }
        if (instruction_has_outside_uses(
                inst, loop, true, diamond.else_arm)) {
            return false;
        }
    }
    // Barrier/convergence safety: main_bound derivation combines N and hi;
    // both must be uniform at the loop's required scope.
    auto requirement = loop_convergence_requirement(loop, attrs);
    if (requirement != LoopConvergenceInfo::Requirement::NONE &&
        uniformity != nullptr) {
        auto scope = requirement == LoopConvergenceInfo::Requirement::WORKGROUP ?
                         UniformityScope::WORKGROUP :
                         UniformityScope::SUBGROUP;
        if (!uniformity->is_uniform(shape.bound, scope) ||
            !uniformity->is_uniform(diamond.hi, scope)) {
            return false;
        }
    }

    auto *module = definition->parent_module();
    auto *preheader = shape.loop.preheader;
    auto *header = shape.header;
    auto *header_branch = shape.header_branch;
    auto *exit_block = shape.exit_block;
    auto *preheader_term = preheader->terminator();

    // Create the post-loop preheader block (main loop exit block).
    auto *main_exit = definition->create_basic_block();
    main_exit->set_name("irce_main_exit");

    PredicationCloneValueResolver resolver;
    luisa::vector<BasicBlock *> cloned_blocks;
    luisa::vector<BasicBlock *> new_blocks;
    new_blocks.emplace_back(main_exit);
    for (auto *block : loop_blocks) {
        if (block == diamond.then_arm) { continue; }
        auto *clone = definition->create_basic_block();
        clone_block_metadata(block, clone);
        resolver.map(block, clone);
        cloned_blocks.emplace_back(block);
        new_blocks.emplace_back(clone);
    }

    // Create cloned phis first so cyclic/backedge values resolve to clones.
    luisa::vector<std::pair<PhiInst *, PhiInst *>> cloned_phis;
    for (auto *block : cloned_blocks) {
        auto *clone_block = static_cast<BasicBlock *>(resolver.resolve(block));
        XIRBuilder builder;
        builder.set_insertion_point(clone_block);
        for (auto *inst : block->instructions()) {
            if (!inst->isa<PhiInst>()) { break; }
            auto *phi = static_cast<PhiInst *>(inst);
            auto *clone_phi = builder.phi(phi->type());
            for (auto *metadata : phi->metadata_list()) {
                clone_phi->metadata_list().push_front(metadata->clone());
            }
            resolver.map(phi, clone_phi);
            cloned_phis.emplace_back(phi, clone_phi);
        }
    }

    // Clone ordinary instructions. The internal range-check branch is folded
    // to the else arm in the post loop.
    auto *guard_branch = static_cast<ConditionalBranchInst *>(
        diamond.guard_block->terminator());
    for (auto *block : cloned_blocks) {
        auto *clone_block = static_cast<BasicBlock *>(resolver.resolve(block));
        XIRBuilder builder;
        builder.set_insertion_point(clone_block);
        for (auto *inst : block->instructions()) {
            if (inst->isa<PhiInst>()) { continue; }
            Instruction *cloned = nullptr;
            if (inst == guard_branch) {
                auto *else_clone = static_cast<BasicBlock *>(
                    resolver.resolve(diamond.else_arm));
                cloned = builder.br(else_clone);
            } else {
                cloned = inst->clone_with_metadata(builder, resolver);
            }
            LUISA_ASSERT(cloned != nullptr,
                         "Loop predication failed to clone an instruction.");
            resolver.map(inst, cloned);
        }
    }
    auto *guard_condition_value_original = guard_branch->condition();
    auto *cloned_condition_value =
        resolver.resolve(guard_condition_value_original);

    // Fill cloned phi incomings.
    for (auto &&[source_phi, clone_phi] : cloned_phis) {
        auto *source_block = source_phi->parent_block();
        for (auto i = size_t{0u}; i < source_phi->incoming_count(); i++) {
            auto incoming = source_phi->incoming(i);
            if (incoming.block == diamond.then_arm) {
                continue; // Not cloned into the post loop.
            }
            if (source_block == header &&
                incoming.block == preheader) {
                // The post loop starts from the main loop's final header phi
                // values. Main header phi holds the value on the header exit
                // edge, which is passed through main_exit.
                clone_phi->add_incoming(source_phi, main_exit);
                continue;
            }
            auto *resolved_value = resolver.resolve(incoming.value);
            auto *resolved_block = static_cast<BasicBlock *>(
                resolver.resolve(incoming.block));
            clone_phi->add_incoming(resolved_value, resolved_block);
        }
    }

    auto *post_header_clone = static_cast<BasicBlock *>(
        resolver.resolve(header));
    XIRBuilder builder;
    builder.set_insertion_point(main_exit);
    static_cast<void>(builder.br(post_header_clone));

    // Compute main_bound in the original preheader and mutate the main header
    // comparison's bound.
    builder.set_insertion_point(preheader_term->prev());
    auto *less = builder.call(
        Type::of<bool>(), ArithmeticOp::BINARY_LESS,
        {shape.bound, diamond.hi});
    auto *min_bound = builder.call(
        induction_type, ArithmeticOp::SELECT,
        {diamond.hi, shape.bound, less});
    Value *main_bound = min_bound;
    if (is_signed_type(induction_type)) {
        auto *zero = module->create_constant_zero(induction_type);
        LUISA_ASSERT(zero != nullptr,
                     "IRCE failed to create a signed zero constant.");
        auto *less_zero = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS,
            {min_bound, zero});
        main_bound = builder.call(
            induction_type, ArithmeticOp::SELECT,
            {min_bound, zero, less_zero});
    }
    if (header_condition_chain_is_exclusive(
            shape.header_branch, shape.comparison)) {
        shape.comparison->set_operand(
            shape.comparison_bound_operand_index, main_bound);
    } else {
        // The header comparison has other users (or is shared through a
        // non-exclusive boolean chain); keep it intact and branch on a fresh
        // comparison against main_bound.
        Value *operands[2] = {
            shape.comparison->operand(0u),
            shape.comparison->operand(1u)};
        operands[shape.comparison_bound_operand_index] = main_bound;
        builder.set_insertion_point(header_branch->prev());
        auto *main_cmp = builder.call(
            Type::of<bool>(), shape.comparison->op(),
            {operands[0], operands[1]});
        if (shape.condition_negated) {
            auto *negated = builder.call(
                Type::of<bool>(), ArithmeticOp::UNARY_BIT_NOT, {main_cmp});
            shape.header_branch->set_condition(negated);
        } else {
            shape.header_branch->set_condition(main_cmp);
        }
    }

    // Retarget the original header exit edge to the main_exit block.
    if (header_branch->true_block() == exit_block) {
        header_branch->set_true_target(main_exit);
    } else if (header_branch->false_block() == exit_block) {
        header_branch->set_false_target(main_exit);
    } else {
        LUISA_ASSERT(false,
                     "IRCE header branch exit target disappeared.");
    }

    // Fold the internal guard to the then arm in the main loop and delete the
    // else arm from the main loop.
    auto *main_guard_block = diamond.guard_block;
    builder.set_insertion_point(guard_branch->prev());
    static_cast<void>(builder.br(diamond.then_arm));
    auto *guard_condition_value = guard_branch->condition();
    static_cast<void>(guard_branch->remove_self());
    erase_dead_pure_condition_chain(guard_condition_value);
    // Remove phi incomings from the deleted else arm everywhere.
    for (auto *block : definition->basic_blocks()) {
        if (block == diamond.else_arm) { continue; }
        for (auto *inst : block->instructions()) {
            if (!inst->isa<PhiInst>()) { break; }
            auto *phi = static_cast<PhiInst *>(inst);
            for (auto i = phi->incoming_count(); i-- > 0u;) {
                if (phi->incoming(i).block == diamond.else_arm) {
                    phi->remove_incoming(i);
                }
            }
        }
    }
    erase_block(diamond.else_arm);

    // Erase the dead cloned guard condition chain in the post loop.
    static_cast<void>(main_guard_block);
    if (cloned_condition_value != guard_condition_value_original) {
        erase_dead_pure_condition_chain(cloned_condition_value);
    }

    // Rewire exit-block PHIs: replace the original header predecessor edge
    // with the cloned post header edge.
    for (auto *inst : exit_block->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(inst);
        Value *old_value = nullptr;
        auto found = false;
        for (auto i = size_t{0u}; i < phi->incoming_count(); i++) {
            auto incoming = phi->incoming(i);
            if (incoming.block == header) {
                old_value = incoming.value;
                found = true;
                break;
            }
        }
        if (!found || old_value == nullptr) {
            LUISA_ASSERT(false, "IRCE exit phi is missing the header edge.");
        }
        for (auto i = phi->incoming_count(); i-- > 0u;) {
            if (phi->incoming(i).block == header) {
                phi->remove_incoming(i);
            }
        }
        auto *rewired = resolver.resolve(old_value);
        phi->add_incoming(rewired, post_header_clone);
    }

    // Replace outside uses of original header instructions with their cloned
    // post-header equivalents.
    for (auto *inst : header->instructions()) {
        if (inst == nullptr || inst->type() == nullptr ||
            inst->use_list().empty()) {
            continue;
        }
        luisa::vector<Use *> outside_uses;
        for (auto *use : inst->use_list()) {
            auto *user = use == nullptr ? nullptr : use->user();
            if (user == nullptr || !user->isa<Instruction>()) { continue; }
            auto *user_inst = static_cast<Instruction *>(user);
            auto *user_block = user_inst->parent_block();
            if (user_block != nullptr && loop.contains(user_block)) {
                continue;
            }
            auto is_new_block = false;
            for (auto *new_block : new_blocks) {
                if (new_block == user_block) {
                    is_new_block = true;
                    break;
                }
            }
            if (is_new_block) { continue; }
            outside_uses.emplace_back(use);
        }
        if (outside_uses.empty()) { continue; }
        auto *replacement = resolver.resolve(inst);
        if (replacement == nullptr || replacement == inst) {
            LUISA_ASSERT(false,
                         "IRCE failed to map an escaping header value.");
        }
        for (auto *use : outside_uses) {
            User::set_operand_use_value(use, replacement);
        }
    }

    info.irce_split_loop_count++;
    return true;
}

// ---------------------------------------------------------------------------
// Guard widening
// ---------------------------------------------------------------------------

struct GuardPairInfo {
    ConditionalBranchInst *first_branch{nullptr};
    ConditionalBranchInst *second_branch{nullptr};
    BasicBlock *guard_block{nullptr};
    BasicBlock *next_block{nullptr};
    BasicBlock *fail_block{nullptr};
    BasicBlock *continue_block{nullptr};
    Value *iv{nullptr};
    Value *limit{nullptr};
    ArithmeticInst *add_inst{nullptr};
    Value *constant_operand{nullptr};
    ArithmeticInst *first_comparison{nullptr};
    ArithmeticInst *second_comparison{nullptr};
    Value *first_condition_root{nullptr};
    Value *second_condition_root{nullptr};
    bool first_less_on_branch_true{false};
    uint64_t constant_step{0u};
};

[[nodiscard]] bool constant_step_for_add(
    ArithmeticInst *add, Value *iv, Value *&constant_operand,
    uint64_t &step) noexcept {
    if (add == nullptr || add->op() != ArithmeticOp::BINARY_ADD ||
        add->operand_count() != 2u || add->type() == nullptr ||
        iv == nullptr || add->type() != iv->type()) {
        return false;
    }
    Value *candidate = nullptr;
    if (add->operand(0u) == iv) {
        candidate = add->operand(1u);
    } else if (add->operand(1u) == iv) {
        candidate = add->operand(0u);
    } else {
        return false;
    }
    if (candidate == nullptr || !candidate->isa<Constant>() ||
        candidate->type() != add->type()) {
        return false;
    }
    uint64_t bits = 0u;
    if (!decode_constant_bits(candidate, bits)) { return false; }
    int64_t signed_step = 0;
    if (is_signed_type(add->type())) {
        if (!decode_constant_int64(candidate, signed_step) ||
            signed_step <= 0) {
            return false;
        }
        step = static_cast<uint64_t>(signed_step);
    } else {
        if (bits == 0u) { return false; }
        step = bits;
    }
    if (step == 0u) { return false; }
    constant_operand = candidate;
    return true;
}

[[nodiscard]] bool normalize_strict_less_predicate(
    Value *condition, Value *iv, Value *limit,
    ArithmeticOp &normalized_op, bool &less_on_branch_true,
    bool &negated) noexcept {
    auto *peeled = strip_boolean_not(condition, negated);
    if (peeled == nullptr || !peeled->isa<ArithmeticInst>()) {
        return false;
    }
    auto *comparison = static_cast<ArithmeticInst *>(peeled);
    if (comparison->operand_count() != 2u ||
        !is_comparison_op(comparison->op())) {
        return false;
    }
    auto *lhs = comparison->operand(0u);
    auto *rhs = comparison->operand(1u);
    auto lhs_is_iv = false;
    if (lhs == iv && rhs == limit) {
        lhs_is_iv = true;
    } else if (lhs == limit && rhs == iv) {
        lhs_is_iv = false;
    } else {
        return false;
    }
    normalized_op = lhs_is_iv ?
                        comparison->op() :
                        swap_comparison(comparison->op());
    auto cmp_true_on_branch_true = !negated;
    if (normalized_op == ArithmeticOp::BINARY_LESS) {
        less_on_branch_true = cmp_true_on_branch_true;
    } else if (normalized_op == ArithmeticOp::BINARY_GREATER_EQUAL) {
        less_on_branch_true = !cmp_true_on_branch_true;
    } else {
        return false;
    }
    return true;
}

[[nodiscard]] bool fail_block_phis_compatible(
    BasicBlock *fail_block, BasicBlock *guard_block,
    BasicBlock *next_block) noexcept {
    if (fail_block == nullptr) { return false; }
    for (auto *inst : fail_block->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(inst);
        Value *guard_value = nullptr;
        Value *next_value = nullptr;
        auto guard_count = size_t{0u};
        auto next_count = size_t{0u};
        for (auto i = size_t{0u}; i < phi->incoming_count(); i++) {
            auto incoming = phi->incoming(i);
            if (incoming.block == guard_block) {
                guard_value = incoming.value;
                guard_count++;
            } else if (incoming.block == next_block) {
                next_value = incoming.value;
                next_count++;
            }
        }
        if (guard_count != 1u || next_count != 1u ||
            guard_value == nullptr || next_value == nullptr ||
            guard_value != next_value) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool constant_guard_can_be_rewritten(
    const Type *type, Value *limit, uint64_t step,
    Constant *&new_bound) noexcept {
    if (type == nullptr || limit == nullptr ||
        !limit->isa<Constant>() || limit->type() != type) {
        return false;
    }
    auto *module = static_cast<Constant *>(limit)->parent_module();
    if (module == nullptr) { return false; }
    auto width = static_cast<uint32_t>(type->size() * 8u);
    if (width == 0u || width > 64u) { return false; }
    uint64_t limit_bits = 0u;
    if (!decode_constant_bits(limit, limit_bits)) { return false; }
    if (is_signed_type(type)) {
        int64_t limit_signed = 0;
        if (!decode_constant_int64(limit, limit_signed)) {
            return false;
        }
        // step is positive; compare in signed range.
        if (step > static_cast<uint64_t>(
                       std::numeric_limits<int64_t>::max())) {
            return false;
        }
        auto step_val = static_cast<int64_t>(step);
        auto max_positive = width == 64u ?
                                std::numeric_limits<int64_t>::max() :
                                static_cast<int64_t>(
                                    (uint64_t{1u} << (width - 1u)) - 1u);
        if (limit_signed < step_val ||
            limit_signed > max_positive - (step_val - 1)) {
            return false;
        }
        auto new_bits = limit_bits - step;
        new_bound = create_constant_bits(module, type, new_bits);
        return new_bound != nullptr;
    }
    auto max_unsigned = width == 64u ?
                            std::numeric_limits<uint64_t>::max() :
                            (uint64_t{1u} << width) - 1u;
    if (limit_bits < step ||
        step - 1u > max_unsigned ||
        limit_bits > max_unsigned - (step - 1u)) {
        return false;
    }
    auto new_bits = limit_bits - step;
    new_bound = create_constant_bits(module, type, new_bits);
    return new_bound != nullptr;
}

[[nodiscard]] bool guard_step_addition_cannot_wrap(
    const NaturalLoop &loop, const DomTree &dom_tree,
    Value *iv, const Type *type, uint64_t step) noexcept {
    if (iv == nullptr || type == nullptr ||
        !is_supported_integer_type(type) || step == 0u) {
        return false;
    }
    CountedLoopShape loop_shape;
    if (!match_counted_loop(loop, dom_tree, loop_shape) ||
        loop_shape.induction_phi != iv ||
        !loop_shape.normalized_strict_less) {
        return false;
    }
    // Entering the loop body guarantees `iv < loop_bound`. For step +1 that
    // strict-less predicate directly proves iv <= max-1, so iv + 1 cannot
    // overflow in either signed or unsigned two's-complement semantics.
    if (step == 1u) { return true; }
    // Larger positive steps need a constant loop bound that leaves enough room
    // for the whole step before the type's upper limit.
    auto *bound = loop_shape.bound;
    if (bound == nullptr || !bound->isa<Constant>() ||
        bound->type() != type) {
        return false;
    }
    uint64_t bound_bits = 0u;
    if (!decode_constant_bits(bound, bound_bits)) { return false; }
    auto width = static_cast<uint32_t>(type->size() * 8u);
    if (width == 0u || width > 64u) { return false; }
    if (is_signed_type(type)) {
        auto max_value = width == 64u ?
                             std::numeric_limits<int64_t>::max() :
                             static_cast<int64_t>(
                                 (uint64_t{1u} << (width - 1u)) - 1u);
        int64_t bound_signed = 0;
        if (!decode_constant_int64(bound, bound_signed)) { return false; }
        if (step > static_cast<uint64_t>(max_value)) { return false; }
        if (bound_signed <= 0) {
            // `iv < bound <= 0` implies the body only runs for negative iv;
            // adding a positive representable step cannot overflow upward.
            return true;
        }
        if (bound_signed > max_value) { return false; }
        auto room = static_cast<uint64_t>(max_value - bound_signed) + 1u;
        return step <= room;
    }
    auto max_value = width == 64u ?
                         std::numeric_limits<uint64_t>::max() :
                         (uint64_t{1u} << width) - 1u;
    if (bound_bits == 0u) { return true; }
    if (bound_bits > max_value) { return false; }
    auto room = max_value - bound_bits + 1u;
    return step <= room;
}

[[nodiscard]] bool try_widen_guard(
    FunctionDefinition *definition, const NaturalLoop &loop,
    const DomTree &dom_tree, const SCEVAnalysis &scev,
    const luisa::unordered_map<BasicBlock *, uint32_t> &block_depth,
    LoopPredicationInfo &info) noexcept {
    static_cast<void>(scev);
    auto header_depth_iter = block_depth.find(loop.header);
    if (header_depth_iter == block_depth.end()) { return false; }
    auto header_depth = header_depth_iter->second;
    luisa::vector<BasicBlock *> loop_blocks;
    definition->traverse_basic_blocks(
        BasicBlockTraversalOrder::REVERSE_POST_ORDER,
        [&](BasicBlock *block) noexcept {
            if (loop.contains(block)) { loop_blocks.emplace_back(block); }
        });
    for (auto *guard_block : loop_blocks) {
        if (guard_block == nullptr || guard_block == loop.header ||
            !guard_block->is_terminated()) {
            continue;
        }
        auto depth_iter = block_depth.find(guard_block);
        if (depth_iter == block_depth.end() ||
            depth_iter->second != header_depth) {
            continue;
        }
        auto *term = guard_block->terminator();
        if (!term->isa<ConditionalBranchInst>()) { continue; }
        auto *first_branch = static_cast<ConditionalBranchInst *>(term);
        if (!block_prefix_is_side_effect_free(guard_block, first_branch)) {
            continue;
        }
        auto *first_true = first_branch->true_block();
        auto *first_false = first_branch->false_block();
        if (first_true == nullptr || first_false == nullptr ||
            first_true == first_false) {
            continue;
        }
        auto *first_condition = first_branch->condition();
        if (first_condition == nullptr) { continue; }
        bool first_negated = false;
        auto *first_peeled =
            strip_boolean_not(first_condition, first_negated);
        if (first_peeled == nullptr || !first_peeled->isa<ArithmeticInst>()) {
            continue;
        }
        auto *first_cmp = static_cast<ArithmeticInst *>(first_peeled);
        if (first_cmp->operand_count() != 2u) { continue; }
        auto *first_lhs = first_cmp->operand(0u);
        auto *first_rhs = first_cmp->operand(1u);
        if (first_lhs == nullptr || first_rhs == nullptr) { continue; }
        // The induction variable must be a header phi; the other operand is
        // the shared limit M.
        Value *iv = nullptr;
        Value *limit = nullptr;
        if (first_lhs->isa<PhiInst>() &&
            static_cast<PhiInst *>(first_lhs)->parent_block() == loop.header) {
            iv = first_lhs;
            limit = first_rhs;
        } else if (first_rhs->isa<PhiInst>() &&
                   static_cast<PhiInst *>(first_rhs)->parent_block() ==
                       loop.header) {
            iv = first_rhs;
            limit = first_lhs;
        } else {
            continue;
        }
        if (limit == nullptr || iv == nullptr ||
            iv->type() == nullptr || !is_supported_integer_type(iv->type()) ||
            limit->type() != iv->type()) {
            continue;
        }
        ArithmeticOp first_op;
        bool first_less_on_true = false;
        bool first_negated_check = false;
        if (!normalize_strict_less_predicate(
                first_condition, iv, limit, first_op,
                first_less_on_true, first_negated_check)) {
            continue;
        }
        auto *next_block = first_less_on_true ?
                               first_true :
                               first_false;
        auto *fail_block = first_less_on_true ?
                               first_false :
                               first_true;
        if (next_block == nullptr || fail_block == nullptr ||
            next_block == guard_block || !loop.contains(next_block)) {
            continue;
        }
        auto next_depth_iter = block_depth.find(next_block);
        if (next_depth_iter == block_depth.end() ||
            next_depth_iter->second != header_depth) {
            continue;
        }
        if (!has_unique_predecessor(next_block, guard_block)) {
            continue;
        }
        if (!next_block->is_terminated()) { continue; }
        auto *next_term = next_block->terminator();
        if (!next_term->isa<ConditionalBranchInst>()) { continue; }
        if (!block_prefix_is_side_effect_free(next_block, next_term)) {
            continue;
        }
        auto *second_branch = static_cast<ConditionalBranchInst *>(next_term);
        auto *second_true = second_branch->true_block();
        auto *second_false = second_branch->false_block();
        if (second_true == nullptr || second_false == nullptr ||
            second_true == second_false) {
            continue;
        }
        auto *second_condition = second_branch->condition();
        if (second_condition == nullptr) { continue; }
        bool second_negated = false;
        auto *second_peeled =
            strip_boolean_not(second_condition, second_negated);
        if (second_peeled == nullptr ||
            !second_peeled->isa<ArithmeticInst>()) {
            continue;
        }
        auto *second_cmp = static_cast<ArithmeticInst *>(second_peeled);
        if (second_cmp->operand_count() != 2u) { continue; }
        auto *second_lhs = second_cmp->operand(0u);
        auto *second_rhs = second_cmp->operand(1u);
        if (second_lhs == nullptr || second_rhs == nullptr) { continue; }
        Value *add_value = nullptr;
        if (second_lhs == limit &&
            second_rhs->isa<ArithmeticInst>()) {
            add_value = second_rhs;
        } else if (second_rhs == limit &&
                   second_lhs->isa<ArithmeticInst>()) {
            add_value = second_lhs;
        } else {
            continue;
        }
        auto *add_inst = static_cast<ArithmeticInst *>(add_value);
        Value *constant_operand = nullptr;
        uint64_t step = 0u;
        if (!constant_step_for_add(
                add_inst, iv, constant_operand, step)) {
            continue;
        }
        ArithmeticOp second_op;
        bool second_less_on_true = false;
        bool second_negated_check = false;
        if (!normalize_strict_less_predicate(
                second_condition, add_value, limit, second_op,
                second_less_on_true, second_negated_check)) {
            continue;
        }
        static_cast<void>(second_op);
        static_cast<void>(second_negated_check);
        auto *continue_block = second_less_on_true ?
                                   second_true :
                                   second_false;
        auto *second_fail = second_less_on_true ?
                                second_false :
                                second_true;
        if (second_fail != fail_block || continue_block == nullptr ||
            continue_block == fail_block ||
            continue_block == next_block) {
            continue;
        }
        if (!fail_block_phis_compatible(
                fail_block, guard_block, next_block)) {
            continue;
        }
        // The addition can be materialized at the guard from its operands
        // (the induction phi and the positive constant step).
        auto *add_block = add_inst->parent_block();
        if (add_block == nullptr) { continue; }
        Constant *new_bound = nullptr;
        auto use_constant_rewrite =
            constant_guard_can_be_rewritten(
                iv->type(), limit, step, new_bound);
        auto use_scev_rewrite = false;
        if (!use_constant_rewrite) {
            // SCEV intentionally clears nsw/nuw on recurrence expressions;
            // prove the materialized `iv + step` cannot wrap directly from the
            // counted-loop predicate instead.
            use_scev_rewrite = guard_step_addition_cannot_wrap(
                loop, dom_tree, iv, iv->type(), step);
            if (!use_scev_rewrite) { continue; }
        }
        // Rewrite the first guard.
        XIRBuilder builder;
        builder.set_insertion_point(first_branch->prev());
        Value *new_condition = nullptr;
        if (use_constant_rewrite) {
            new_condition = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                {iv, new_bound});
        } else {
            Value *new_add = nullptr;
            if (add_block == guard_block) {
                new_add = add_inst;
            } else {
                new_add = builder.call(
                    iv->type(), ArithmeticOp::BINARY_ADD,
                    {iv, constant_operand});
            }
            new_condition = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                {new_add, limit});
        }
        auto *old_first_condition = first_branch->condition();
        first_branch->set_condition(new_condition);
        first_branch->set_true_target(next_block);
        first_branch->set_false_target(fail_block);
        erase_dead_pure_condition_chain(old_first_condition);

        // Fold the second guard to an unconditional continue.
        builder.set_insertion_point(second_branch->prev());
        static_cast<void>(builder.br(continue_block));
        auto *old_second_condition = second_branch->condition();
        static_cast<void>(second_branch->remove_self());
        erase_dead_pure_condition_chain(old_second_condition);
        for (auto *inst : fail_block->instructions()) {
            if (!inst->isa<PhiInst>()) { break; }
            auto *phi = static_cast<PhiInst *>(inst);
            for (auto i = phi->incoming_count(); i-- > 0u;) {
                if (phi->incoming(i).block == next_block) {
                    phi->remove_incoming(i);
                }
            }
        }
        info.widened_guard_count++;
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Function driver
// ---------------------------------------------------------------------------

void run_on_definition(
    FunctionDefinition *definition,
    const FunctionAttrsAnalysis *attrs,
    const LoopPredicationOptions &options,
    LoopPredicationInfo &info) noexcept {
    if (definition == nullptr) { return; }
    if (contains_structured_control_flow(definition)) {
        LUISA_WARNING_WITH_LOCATION(
            "Loop predication rejected structured CFG; run destructure_cfg "
            "first. IR was left unchanged.");
        return;
    }
    if (contains_coro_ops(definition)) {
        LUISA_WARNING_WITH_LOCATION(
            "Loop predication rejected coroutine control flow; IR was left "
            "unchanged.");
        return;
    }
    if (!function_may_have_loops(definition)) { return; }
    for (auto iteration = 0u; iteration < 128u; iteration++) {
        auto dom_tree = compute_dom_tree(definition);
        auto loops = discover_natural_loops(definition, dom_tree);
        if (loops.empty()) { break; }
        SCEVAnalysis scev;
        scev.analyze(definition);
        // Uniformity facts are only consulted for loops containing convergent
        // or implicit-LOD operations (see loop_convergence_requirement); avoid
        // building the analysis for purely scalar/control loops.
        auto may_need_uniformity = false;
        for (auto *block : definition->basic_blocks()) {
            if (block == nullptr) { continue; }
            for (auto *inst : block->instructions()) {
                if (inst == nullptr) { continue; }
                if (inst->isa<ThreadGroupInst>() ||
                    inst->isa<CallInst>()) {
                    may_need_uniformity = true;
                    break;
                }
                if (inst->isa<ResourceQueryInst>() &&
                    is_implicit_lod_sample_query(
                        static_cast<ResourceQueryInst *>(inst)->op())) {
                    may_need_uniformity = true;
                    break;
                }
            }
            if (may_need_uniformity) { break; }
        }
        UniformityAnalysis uniformity;
        const UniformityAnalysis *uniformity_ptr = nullptr;
        if (may_need_uniformity) {
            uniformity.analyze(definition);
            uniformity_ptr = &uniformity;
        }
        luisa::unordered_map<BasicBlock *, uint32_t> block_depth;
        for (auto *block : definition->basic_blocks()) {
            uint32_t depth = 0u;
            for (auto &&loop : loops) {
                if (loop.contains(block)) { depth++; }
            }
            block_depth.emplace(block, depth);
        }
        auto transformed = false;
        for (auto &&loop : loops) {
            if (options.enable_break_guard_folding &&
                try_fold_break_guard(
                    definition, loop, dom_tree, uniformity_ptr,
                    attrs, info)) {
                transformed = true;
                break;
            }
            if (options.enable_irce &&
                try_irce(
                    definition, loop, loops, dom_tree, scev,
                    uniformity_ptr, attrs, options, info)) {
                transformed = true;
                break;
            }
            if (options.enable_guard_widening &&
                try_widen_guard(
                    definition, loop, dom_tree, scev,
                    block_depth, info)) {
                transformed = true;
                break;
            }
        }
        if (!transformed) { break; }
    }
}

[[nodiscard]] bool preflight_module(Module *module) noexcept {
    if (module == nullptr) { return true; }
    for (auto *function : module->function_list()) {
        auto *definition = function == nullptr ? nullptr : function->definition();
        if (definition == nullptr) { continue; }
        if (contains_structured_control_flow(definition)) {
            LUISA_WARNING_WITH_LOCATION(
                "Loop predication rejected a module containing structured "
                "CFG; the entire module was left unchanged.");
            return false;
        }
        if (contains_coro_ops(definition)) {
            LUISA_WARNING_WITH_LOCATION(
                "Loop predication rejected a module containing coroutine "
                "control flow; the entire module was left unchanged.");
            return false;
        }
    }
    return true;
}

}// namespace loop_predication_detail

LoopPredicationInfo loop_predication_pass_run_on_function(
    Function *function, LoopPredicationOptions options,
    PassReport *report) noexcept {
    LoopPredicationInfo info;
    auto *def = function == nullptr ? nullptr : function->definition();
    FunctionAttrsAnalysis local_attrs;
    const FunctionAttrsAnalysis *attrs = nullptr;
    if (def != nullptr && def->parent_module() != nullptr &&
        function_has_any_call(def)) {
        local_attrs.analyze(def->parent_module());
        attrs = &local_attrs;
    }
    loop_predication_detail::run_on_definition(
        def, attrs, options, info);
    if (report != nullptr) {
        report->set("widened_guard", info.widened_guard_count);
        report->set("folded_break_guard", info.folded_break_guard_count);
        report->set("irce_split_loop", info.irce_split_loop_count);
    }
    return info;
}

LoopPredicationInfo loop_predication_pass_run_on_module(
    Module *module, LoopPredicationOptions options,
    PassReport *report) noexcept {
    LoopPredicationInfo info;
    if (loop_predication_detail::preflight_module(module) &&
        module != nullptr) {
        FunctionAttrsAnalysis attrs;
        const FunctionAttrsAnalysis *attrs_ptr = nullptr;
        if (module_has_any_call(module)) {
            attrs.analyze(module);
            attrs_ptr = &attrs;
        }
        for (auto *function : module->function_list()) {
            loop_predication_detail::run_on_definition(
                function == nullptr ? nullptr : function->definition(),
                attrs_ptr, options, info);
        }
    }
    if (report != nullptr) {
        report->set("widened_guard", info.widened_guard_count);
        report->set("folded_break_guard", info.folded_break_guard_count);
        report->set("irce_split_loop", info.irce_split_loop_count);
    }
    return info;
}

}// namespace luisa::compute::xir
