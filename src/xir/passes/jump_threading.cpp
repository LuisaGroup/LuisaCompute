#include <luisa/xir/passes/jump_threading.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <utility>

#include <luisa/ast/type.h>
#include <luisa/ast/type_registry.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>

#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/raster_discard.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/instructions/unreachable.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/phi_cleanup.h>
#include <luisa/xir/passes/post_dom_tree.h>
#include <luisa/xir/passes/uniformity_analysis.h>
#include <luisa/xir/undefined.h>
#include <luisa/xir/value.h>

#include "../pointer_containers.h"
#include "helpers.h"
#include "natural_loop.h"

namespace luisa::compute::xir {

namespace jump_threading_detail {

[[nodiscard]] bool contains_coro_control_flow(FunctionDefinition *def) noexcept {
    if (def == nullptr) { return true; }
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

void clone_metadata_to(const Instruction *source, Instruction *destination) noexcept {
    if (source == nullptr || destination == nullptr) { return; }
    for (auto *metadata : source->metadata_list()) {
        destination->metadata_list().push_front(metadata->clone());
    }
}

[[nodiscard]] luisa::vector<BasicBlock *> distinct_successors_of(Instruction *term) noexcept {
    luisa::vector<BasicBlock *> result;
    if (term == nullptr) { return result; }
    auto add_target = [&](BasicBlock *target) noexcept {
        if (target == nullptr) { return; }
        if (std::find(result.begin(), result.end(), target) == result.end()) {
            result.emplace_back(target);
        }
    };
    switch (term->derived_instruction_tag()) {
        case DerivedInstructionTag::BRANCH:
            add_target(static_cast<BranchInst *>(term)->target_block());
            break;
        case DerivedInstructionTag::CONDITIONAL_BRANCH: {
            auto *branch = static_cast<ConditionalBranchInst *>(term);
            add_target(branch->true_block());
            add_target(branch->false_block());
            break;
        }
        case DerivedInstructionTag::INDEXED_BRANCH: {
            auto *branch = static_cast<IndexedBranchInst *>(term);
            add_target(branch->default_block());
            for (size_t i = 0u; i < branch->case_count(); ++i) {
                add_target(branch->case_block(i));
            }
            break;
        }
        default: break;
    }
    return result;
}

[[nodiscard]] bool terminator_targets_block(Instruction *term, BasicBlock *target) noexcept {
    if (term == nullptr || target == nullptr) { return false; }
    auto successors = distinct_successors_of(term);
    return std::find(successors.begin(), successors.end(), target) != successors.end();
}

void retarget_terminator_slots(
    Instruction *term, BasicBlock *from, BasicBlock *to) noexcept {
    if (term == nullptr || from == nullptr || to == nullptr) { return; }
    if (term->isa<BranchInst>()) {
        auto *branch = static_cast<BranchInst *>(term);
        if (branch->target_block() == from) {
            branch->set_target_block(to);
        }
    } else if (term->isa<ConditionalBranchInst>()) {
        auto *branch = static_cast<ConditionalBranchInst *>(term);
        if (branch->true_block() == from) {
            branch->set_true_target(to);
        }
        if (branch->false_block() == from) {
            branch->set_false_target(to);
        }
    } else if (term->isa<IndexedBranchInst>()) {
        auto *branch = static_cast<IndexedBranchInst *>(term);
        if (branch->default_block() == from) {
            branch->set_default_block(to);
        }
        for (size_t i = 0u; i < branch->case_count(); ++i) {
            if (branch->case_block(i) == from) {
                branch->set_case_block(i, to);
            }
        }
    }
}

[[nodiscard]] bool find_phi_incoming(
    PhiInst *phi, BasicBlock *block, Value *&value_out, size_t *index_out = nullptr) noexcept {
    if (phi == nullptr || block == nullptr) { return false; }
    for (size_t i = 0u; i < phi->incoming_count(); ++i) {
        auto incoming = phi->incoming(i);
        if (incoming.block == block) {
            value_out = incoming.value;
            if (index_out != nullptr) { *index_out = i; }
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool find_phi_use_index(PhiInst *phi, const Use *use, size_t &index_out) noexcept {
    if (phi == nullptr || use == nullptr) { return false; }
    for (size_t i = 0u; i < phi->incoming_count(); ++i) {
        if (phi->operand_use(i) == use) {
            index_out = i;
            return true;
        }
    }
    return false;
}

void remove_phi_incoming_for_block(BasicBlock *block, BasicBlock *pred) noexcept {
    if (block == nullptr || pred == nullptr) { return; }
    for (auto *inst : block->instructions()) {
        if (!inst->isa<PhiInst>()) { continue; }
        auto *phi = static_cast<PhiInst *>(inst);
        for (size_t i = phi->incoming_count(); i-- > 0u;) {
            if (phi->incoming(i).block == pred) {
                phi->remove_incoming(i);
            }
        }
    }
}

[[nodiscard]] size_t count_distinct_predecessors(BasicBlock *block) noexcept {
    if (block == nullptr) { return 0u; }
    size_t count = 0u;
    block->traverse_predecessors(false, [&](BasicBlock *) noexcept { ++count; });
    return count;
}

// ---------------------------------------------------------------------------
// Scalar constants, domains, and comparison folding
// ---------------------------------------------------------------------------

[[nodiscard]] bool is_comparison_op(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_LESS:
        case ArithmeticOp::BINARY_LESS_EQUAL:
        case ArithmeticOp::BINARY_GREATER:
        case ArithmeticOp::BINARY_GREATER_EQUAL:
        case ArithmeticOp::BINARY_EQUAL:
        case ArithmeticOp::BINARY_NOT_EQUAL: return true;
        default: return false;
    }
}

[[nodiscard]] ArithmeticOp swap_comparison(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_LESS: return ArithmeticOp::BINARY_GREATER;
        case ArithmeticOp::BINARY_LESS_EQUAL: return ArithmeticOp::BINARY_GREATER_EQUAL;
        case ArithmeticOp::BINARY_GREATER: return ArithmeticOp::BINARY_LESS;
        case ArithmeticOp::BINARY_GREATER_EQUAL: return ArithmeticOp::BINARY_LESS_EQUAL;
        default: return op;
    }
}

[[nodiscard]] ArithmeticOp negate_comparison(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_LESS: return ArithmeticOp::BINARY_GREATER_EQUAL;
        case ArithmeticOp::BINARY_LESS_EQUAL: return ArithmeticOp::BINARY_GREATER;
        case ArithmeticOp::BINARY_GREATER: return ArithmeticOp::BINARY_LESS_EQUAL;
        case ArithmeticOp::BINARY_GREATER_EQUAL: return ArithmeticOp::BINARY_LESS;
        case ArithmeticOp::BINARY_EQUAL: return ArithmeticOp::BINARY_NOT_EQUAL;
        case ArithmeticOp::BINARY_NOT_EQUAL: return ArithmeticOp::BINARY_EQUAL;
        default: return op;
    }
}

[[nodiscard]] bool is_scalar_int_or_bool_type(const Type *type) noexcept {
    if (type == nullptr || !type->is_scalar()) { return false; }
    switch (type->tag()) {
        case Type::Tag::BOOL:
        case Type::Tag::INT8:
        case Type::Tag::UINT8:
        case Type::Tag::INT16:
        case Type::Tag::UINT16:
        case Type::Tag::INT32:
        case Type::Tag::UINT32:
        case Type::Tag::INT64:
        case Type::Tag::UINT64: return true;
        default: return false;
    }
}

[[nodiscard]] Constant *make_bool_constant(Module *module, bool value) noexcept {
    if (module == nullptr) { return nullptr; }
    return module->create_constant(Type::of<bool>(), &value);
}

[[nodiscard]] Constant *make_scalar_constant_from_bits(
    Module *module, const Type *type, uint64_t bits) noexcept {
    if (module == nullptr || type == nullptr) { return nullptr; }
    switch (type->tag()) {
        case Type::Tag::BOOL: {
            auto value = (bits & 1u) != 0u;
            return module->create_constant(type, &value);
        }
        case Type::Tag::INT8: {
            auto value = static_cast<int8_t>(static_cast<uint8_t>(bits));
            return module->create_constant(type, &value);
        }
        case Type::Tag::UINT8: {
            auto value = static_cast<uint8_t>(bits);
            return module->create_constant(type, &value);
        }
        case Type::Tag::INT16: {
            auto value = luisa::bit_cast<int16_t>(static_cast<uint16_t>(bits));
            return module->create_constant(type, &value);
        }
        case Type::Tag::UINT16: {
            auto value = static_cast<uint16_t>(bits);
            return module->create_constant(type, &value);
        }
        case Type::Tag::INT32: {
            auto value = luisa::bit_cast<int32_t>(static_cast<uint32_t>(bits));
            return module->create_constant(type, &value);
        }
        case Type::Tag::UINT32: {
            auto value = static_cast<uint32_t>(bits);
            return module->create_constant(type, &value);
        }
        case Type::Tag::INT64: {
            auto value = luisa::bit_cast<int64_t>(bits);
            return module->create_constant(type, &value);
        }
        case Type::Tag::UINT64: {
            auto value = bits;
            return module->create_constant(type, &value);
        }
        default: return nullptr;
    }
}

[[nodiscard]] bool decode_scalar_constant_bits(const Constant *constant, uint64_t &bits) noexcept {
    if (constant == nullptr || constant->type() == nullptr) { return false; }
    switch (constant->type()->tag()) {
        case Type::Tag::BOOL:
            bits = constant->as<bool>() ? 1u : 0u;
            return true;
        case Type::Tag::INT8:
            bits = luisa::bit_cast<uint8_t>(constant->as<int8_t>());
            return true;
        case Type::Tag::UINT8:
            bits = constant->as<uint8_t>();
            return true;
        case Type::Tag::INT16:
            bits = luisa::bit_cast<uint16_t>(constant->as<int16_t>());
            return true;
        case Type::Tag::UINT16:
            bits = constant->as<uint16_t>();
            return true;
        case Type::Tag::INT32:
            bits = luisa::bit_cast<uint32_t>(constant->as<int32_t>());
            return true;
        case Type::Tag::UINT32:
            bits = constant->as<uint32_t>();
            return true;
        case Type::Tag::INT64:
            bits = luisa::bit_cast<uint64_t>(constant->as<int64_t>());
            return true;
        case Type::Tag::UINT64:
            bits = constant->as<uint64_t>();
            return true;
        default: return false;
    }
}

[[nodiscard]] Constant *fold_scalar_comparison(
    Module *module, ArithmeticOp op, const Constant *lhs, const Constant *rhs) noexcept {
    if (module == nullptr || lhs == nullptr || rhs == nullptr ||
        lhs->type() == nullptr || lhs->type() != rhs->type() ||
        !is_comparison_op(op)) {
        return nullptr;
    }
    auto *type = lhs->type();
    auto compare = [op](auto a, auto b) noexcept -> bool {
        switch (op) {
            case ArithmeticOp::BINARY_LESS: return a < b;
            case ArithmeticOp::BINARY_GREATER: return a > b;
            case ArithmeticOp::BINARY_LESS_EQUAL: return a <= b;
            case ArithmeticOp::BINARY_GREATER_EQUAL: return a >= b;
            case ArithmeticOp::BINARY_EQUAL: return a == b;
            case ArithmeticOp::BINARY_NOT_EQUAL: return a != b;
            default: return false;
        }
    };
    auto result = false;
    switch (type->tag()) {
        case Type::Tag::BOOL: result = compare(lhs->as<bool>(), rhs->as<bool>()); break;
        case Type::Tag::INT8: result = compare(lhs->as<int8_t>(), rhs->as<int8_t>()); break;
        case Type::Tag::UINT8: result = compare(lhs->as<uint8_t>(), rhs->as<uint8_t>()); break;
        case Type::Tag::INT16: result = compare(lhs->as<int16_t>(), rhs->as<int16_t>()); break;
        case Type::Tag::UINT16: result = compare(lhs->as<uint16_t>(), rhs->as<uint16_t>()); break;
        case Type::Tag::INT32: result = compare(lhs->as<int32_t>(), rhs->as<int32_t>()); break;
        case Type::Tag::UINT32: result = compare(lhs->as<uint32_t>(), rhs->as<uint32_t>()); break;
        case Type::Tag::INT64: result = compare(lhs->as<int64_t>(), rhs->as<int64_t>()); break;
        case Type::Tag::UINT64: result = compare(lhs->as<uint64_t>(), rhs->as<uint64_t>()); break;
        default: return nullptr;
    }
    return make_bool_constant(module, result);
}

[[nodiscard]] Constant *fold_arithmetic_on_constants(
    Module *module, ArithmeticInst *inst,
    luisa::span<Constant *const> operands) noexcept {
    if (module == nullptr || inst == nullptr || inst->type() == nullptr ||
        operands.empty() || operands.size() > 3u) {
        return nullptr;
    }
    for (auto *operand : operands) {
        if (operand == nullptr) { return nullptr; }
    }
    auto op = inst->op();
    if (is_comparison_op(op)) {
        if (operands.size() != 2u) { return nullptr; }
        return fold_scalar_comparison(module, op, operands[0], operands[1]);
    }
    auto *type = inst->type();
    if (!type->is_scalar()) { return nullptr; }
    switch (type->tag()) {
        case Type::Tag::BOOL:
        case Type::Tag::INT32:
        case Type::Tag::UINT32: break;
        default: return nullptr;
    }
    auto size = type->size();
    if (size == 0u || size > 16u) { return nullptr; }
    std::array<std::byte, 16> result{};
    auto data_at = [&](size_t index) noexcept -> const void * {
        return index < operands.size() ? operands[index]->data() : nullptr;
    };
    auto op1_type = operands.size() > 1u ? operands[1]->type() : nullptr;
    auto ok = eval_scalar_op(
        type, op, result.data(),
        data_at(0u), op1_type, data_at(1u), data_at(2u));
    if (!ok) { return nullptr; }
    return module->create_constant(type, result.data());
}

// ---------------------------------------------------------------------------
// Uniformity gate
// ---------------------------------------------------------------------------

struct ThreadUniformity {
    const UniformityAnalysis &uniformity;
    const PostDomTree &post_dom_tree;
    detail::DensePointerMap<const Value *, bool> memo;
    detail::DensePointerSet<const Value *> visiting;
    detail::DensePointerMap<const BasicBlock *, bool> block_memo;
    detail::DensePointerSet<const BasicBlock *> visiting_blocks;

    ThreadUniformity(const UniformityAnalysis &u, const PostDomTree &pdt) noexcept
        : uniformity{u}, post_dom_tree{pdt} {}

    [[nodiscard]] bool is_uniform_value(const Value *value, uint32_t depth = 0u) noexcept {
        if (value == nullptr || depth > 64u) { return false; }
        if (uniformity.is_uniform(value)) { return true; }
        if (auto iter = memo.find(value); iter != memo.end()) {
            return iter->second;
        }
        if (!value->isa<Instruction>()) { return false; }
        if (!visiting.emplace(value).second) { return false; }
        auto *inst = static_cast<const Instruction *>(value);
        auto result = false;
        switch (inst->derived_instruction_tag()) {
            case DerivedInstructionTag::PHI: {
                auto *phi = static_cast<const PhiInst *>(inst);
                auto *block = phi->parent_block();
                if (block == nullptr || phi->incoming_count() == 0u) { break; }
                result = true;
                for (size_t i = 0u; i < phi->incoming_count(); ++i) {
                    auto incoming = phi->incoming(i);
                    if (incoming.block == nullptr || incoming.value == nullptr ||
                        !is_uniform_value(incoming.value, depth + 1u)) {
                        result = false;
                        break;
                    }
                }
                if (result && !is_block_control_uniform(block, depth + 1u)) {
                    result = false;
                }
                if (result) {
                    block->traverse_predecessors(false, [&](const BasicBlock *pred) noexcept {
                        if (result && !is_edge_control_uniform(pred, depth + 1u)) {
                            result = false;
                        }
                    });
                }
                break;
            }
            case DerivedInstructionTag::ARITHMETIC:
            case DerivedInstructionTag::CAST:
            case DerivedInstructionTag::GEP: {
                auto memory = get_memory_info(const_cast<Instruction *>(inst));
                if (!memory.is_pure()) { break; }
                result = true;
                for (size_t i = 0u; i < inst->operand_count(); ++i) {
                    auto *operand = inst->operand(i);
                    if (operand == nullptr || operand->isa<BasicBlock>() ||
                        operand->isa<Function>() ||
                        !is_uniform_value(operand, depth + 1u)) {
                        result = false;
                        break;
                    }
                }
                break;
            }
            default: break;
        }
        visiting.erase(value);
        memo.emplace(value, result);
        return result;
    }

    [[nodiscard]] bool is_block_branch_uniform(
        const BasicBlock *controller, uint32_t depth) noexcept {
        if (controller == nullptr || !controller->is_terminated() ||
            depth > 64u) {
            return false;
        }
        auto *term = controller->terminator();
        if (term->isa<BranchInst>()) { return true; }
        if (term->isa<ConditionalBranchInst>()) {
            return is_uniform_value(
                static_cast<const ConditionalBranchInst *>(term)->condition(),
                depth + 1u);
        }
        if (term->isa<IndexedBranchInst>()) {
            return is_uniform_value(
                static_cast<const IndexedBranchInst *>(term)->value(),
                depth + 1u);
        }
        return term->isa<ReturnInst>() || term->isa<UnreachableInst>() ||
               term->isa<RasterDiscardInst>();
    }

    [[nodiscard]] bool is_block_control_uniform(
        const BasicBlock *block, uint32_t depth) noexcept {
        if (block == nullptr || depth > 64u) { return false; }
        if (auto iter = block_memo.find(block); iter != block_memo.end()) {
            return iter->second;
        }
        if (!visiting_blocks.emplace(block).second) { return false; }
        auto *node = post_dom_tree.node_or_null(
            const_cast<BasicBlock *>(block));
        auto result = node != nullptr;
        if (result) {
            for (auto *frontier_node : node->frontiers()) {
                if (frontier_node == nullptr) {
                    result = false;
                    break;
                }
                auto *controller = frontier_node->block();
                if (!is_block_branch_uniform(controller, depth + 1u) ||
                    !is_block_control_uniform(controller, depth + 1u)) {
                    result = false;
                    break;
                }
            }
        }
        visiting_blocks.erase(block);
        block_memo.emplace(block, result);
        return result;
    }

    [[nodiscard]] bool is_edge_control_uniform(
        const BasicBlock *pred, uint32_t depth) noexcept {
        if (pred == nullptr || !pred->is_terminated() || depth > 64u) {
            return false;
        }
        auto *term = pred->terminator();
        if (term->isa<ConditionalBranchInst>()) {
            if (!is_uniform_value(
                    static_cast<const ConditionalBranchInst *>(term)->condition(),
                    depth + 1u)) {
                return false;
            }
        } else if (term->isa<IndexedBranchInst>()) {
            if (!is_uniform_value(
                    static_cast<const IndexedBranchInst *>(term)->value(),
                    depth + 1u)) {
                return false;
            }
        } else if (!term->isa<BranchInst>()) {
            return false;
        }
        return is_block_control_uniform(pred, depth + 1u);
    }
};

// ---------------------------------------------------------------------------
// Edge value evaluation (PHI-of-constants and correlated comparisons)
// ---------------------------------------------------------------------------

struct EdgeFact {
    bool has_cond_truth{false};
    Value *branch_cond{nullptr};
    bool branch_cond_value{false};
    bool has_indexed_eq{false};
    Value *indexed_selector{nullptr};
    uint64_t indexed_case_bits{0u};
};

[[nodiscard]] EdgeFact extract_edge_fact(
    BasicBlock *pred, BasicBlock *block) noexcept {
    EdgeFact fact;
    if (pred == nullptr || !pred->is_terminated()) { return fact; }
    auto *term = pred->terminator();
    if (term->isa<ConditionalBranchInst>()) {
        auto *branch = static_cast<ConditionalBranchInst *>(term);
        if (branch->true_block() != branch->false_block()) {
            if (branch->true_block() == block) {
                fact.has_cond_truth = true;
                fact.branch_cond = branch->condition();
                fact.branch_cond_value = true;
            } else if (branch->false_block() == block) {
                fact.has_cond_truth = true;
                fact.branch_cond = branch->condition();
                fact.branch_cond_value = false;
            }
        }
    } else if (term->isa<IndexedBranchInst>()) {
        auto *branch = static_cast<IndexedBranchInst *>(term);
        if (branch->default_block() != block) {
            auto found = false;
            auto multiple = false;
            uint64_t matched = 0u;
            for (size_t i = 0u; i < branch->case_count(); ++i) {
                if (branch->case_block(i) != block) { continue; }
                if (!found) {
                    found = true;
                    matched = branch->case_value(i);
                } else if (matched != branch->case_value(i)) {
                    multiple = true;
                    break;
                }
            }
            if (found && !multiple) {
                fact.has_indexed_eq = true;
                fact.indexed_selector = branch->value();
                fact.indexed_case_bits = matched;
            }
        }
    }
    return fact;
}

[[nodiscard]] Constant *eval_local_constant_on_edge(
    Value *value, BasicBlock *pred, BasicBlock *block, Module *module,
    uint32_t depth) noexcept {
    if (value == nullptr || module == nullptr || depth > 64u) {
        return nullptr;
    }
    if (value->isa<Constant>()) {
        return static_cast<Constant *>(value);
    }
    if (!value->isa<Instruction>()) { return nullptr; }
    auto *inst = static_cast<Instruction *>(value);
    if (inst->parent_block() != block) { return nullptr; }
    if (inst->isa<PhiInst>()) {
        auto *phi = static_cast<PhiInst *>(inst);
        Value *incoming_value = nullptr;
        if (!find_phi_incoming(phi, pred, incoming_value) ||
            incoming_value == nullptr || !incoming_value->isa<Constant>()) {
            return nullptr;
        }
        return static_cast<Constant *>(incoming_value);
    }
    if (inst->isa<ArithmeticInst>()) {
        auto *arith = static_cast<ArithmeticInst *>(inst);
        if (arith->operand_count() == 0u || arith->operand_count() > 3u) {
            return nullptr;
        }
        std::array<Constant *, 3> operands{nullptr, nullptr, nullptr};
        for (size_t i = 0u; i < arith->operand_count(); ++i) {
            operands[i] = eval_local_constant_on_edge(
                arith->operand(i), pred, block, module, depth + 1u);
            if (operands[i] == nullptr) { return nullptr; }
        }
        return fold_arithmetic_on_constants(
            module, arith,
            luisa::span<Constant *const>{operands.data(), arith->operand_count()});
    }
    return nullptr;
}

[[nodiscard]] Value *resolve_value_through_phi_on_edge(
    Value *value, BasicBlock *pred, BasicBlock *block) noexcept {
    for (uint32_t depth = 0u; depth < 8u && value != nullptr; ++depth) {
        if (!value->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(value);
        if (phi->parent_block() != block) { break; }
        Value *incoming = nullptr;
        if (!find_phi_incoming(phi, pred, incoming) ||
            incoming == nullptr || incoming == value) {
            return nullptr;
        }
        value = incoming;
    }
    return value;
}

struct ComparisonFact {
    bool valid{false};
    Value *value{nullptr};
    Constant *constant{nullptr};
    ArithmeticOp op{ArithmeticOp::BINARY_EQUAL};
    bool truth{false};
};

[[nodiscard]] bool extract_cond_comparison_fact(
    Value *cond, bool truth, ComparisonFact &out) noexcept {
    if (cond == nullptr) { return false; }
    auto *current = cond;
    auto current_truth = truth;
    for (uint32_t depth = 0u; depth < 8u; ++depth) {
        if (!current->isa<ArithmeticInst>()) { return false; }
        auto *arith = static_cast<ArithmeticInst *>(current);
        if (arith->op() == ArithmeticOp::UNARY_BIT_NOT &&
            arith->operand_count() == 1u) {
            current = arith->operand(0u);
            current_truth = !current_truth;
            continue;
        }
        break;
    }
    if (current == nullptr || !current->isa<ArithmeticInst>()) {
        return false;
    }
    auto *cmp = static_cast<ArithmeticInst *>(current);
    if (cmp->operand_count() != 2u || !is_comparison_op(cmp->op())) {
        return false;
    }
    auto *lhs = cmp->operand(0u);
    auto *rhs = cmp->operand(1u);
    if (lhs == nullptr || rhs == nullptr) { return false; }
    Value *value = nullptr;
    Constant *constant = nullptr;
    ArithmeticOp op = cmp->op();
    if (rhs->isa<Constant>() && !lhs->isa<Constant>()) {
        value = lhs;
        constant = static_cast<Constant *>(rhs);
    } else if (lhs->isa<Constant>() && !rhs->isa<Constant>()) {
        value = rhs;
        constant = static_cast<Constant *>(lhs);
        op = swap_comparison(op);
    } else {
        return false;
    }
    if (value->type() == nullptr || constant->type() != value->type() ||
        !is_scalar_int_or_bool_type(value->type())) {
        return false;
    }
    out.valid = true;
    out.value = value;
    out.constant = constant;
    out.op = op;
    out.truth = current_truth;
    return true;
}

struct ScalarBounds {
    bool is_unsigned{false};
    int64_t s_min{0};
    int64_t s_max{0};
    uint64_t u_min{0};
    uint64_t u_max{0};
};

[[nodiscard]] bool get_scalar_bounds(const Type *type, ScalarBounds &out) noexcept {
    if (type == nullptr || !type->is_scalar()) { return false; }
    switch (type->tag()) {
        case Type::Tag::BOOL:
            out.is_unsigned = true;
            out.u_min = 0u;
            out.u_max = 1u;
            return true;
        case Type::Tag::INT8:
            out.is_unsigned = false;
            out.s_min = -128;
            out.s_max = 127;
            return true;
        case Type::Tag::UINT8:
            out.is_unsigned = true;
            out.u_min = 0u;
            out.u_max = 255u;
            return true;
        case Type::Tag::INT16:
            out.is_unsigned = false;
            out.s_min = -32768;
            out.s_max = 32767;
            return true;
        case Type::Tag::UINT16:
            out.is_unsigned = true;
            out.u_min = 0u;
            out.u_max = 65535u;
            return true;
        case Type::Tag::INT32:
            out.is_unsigned = false;
            out.s_min = std::numeric_limits<int32_t>::min();
            out.s_max = std::numeric_limits<int32_t>::max();
            return true;
        case Type::Tag::UINT32:
            out.is_unsigned = true;
            out.u_min = 0u;
            out.u_max = std::numeric_limits<uint32_t>::max();
            return true;
        case Type::Tag::INT64:
            out.is_unsigned = false;
            out.s_min = std::numeric_limits<int64_t>::min();
            out.s_max = std::numeric_limits<int64_t>::max();
            return true;
        case Type::Tag::UINT64:
            out.is_unsigned = true;
            out.u_min = 0u;
            out.u_max = std::numeric_limits<uint64_t>::max();
            return true;
        default: return false;
    }
}

[[nodiscard]] bool decode_signed_value(const Constant *constant, int64_t &out) noexcept {
    if (constant == nullptr || constant->type() == nullptr) { return false; }
    switch (constant->type()->tag()) {
        case Type::Tag::INT8: out = constant->as<int8_t>(); return true;
        case Type::Tag::UINT8: out = constant->as<uint8_t>(); return true;
        case Type::Tag::INT16: out = constant->as<int16_t>(); return true;
        case Type::Tag::UINT16: out = constant->as<uint16_t>(); return true;
        case Type::Tag::INT32: out = constant->as<int32_t>(); return true;
        case Type::Tag::UINT32: out = constant->as<uint32_t>(); return true;
        case Type::Tag::INT64: out = constant->as<int64_t>(); return true;
        case Type::Tag::UINT64: {
            auto value = constant->as<uint64_t>();
            if (value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                return false;
            }
            out = static_cast<int64_t>(value);
            return true;
        }
        default: return false;
    }
}

[[nodiscard]] bool decode_unsigned_value(const Constant *constant, uint64_t &out) noexcept {
    if (constant == nullptr || constant->type() == nullptr) { return false; }
    switch (constant->type()->tag()) {
        case Type::Tag::BOOL: out = constant->as<bool>() ? 1u : 0u; return true;
        case Type::Tag::INT8: out = static_cast<uint8_t>(constant->as<int8_t>()); return true;
        case Type::Tag::UINT8: out = constant->as<uint8_t>(); return true;
        case Type::Tag::INT16: out = static_cast<uint16_t>(constant->as<int16_t>()); return true;
        case Type::Tag::UINT16: out = constant->as<uint16_t>(); return true;
        case Type::Tag::INT32: out = static_cast<uint32_t>(constant->as<int32_t>()); return true;
        case Type::Tag::UINT32: out = constant->as<uint32_t>(); return true;
        case Type::Tag::INT64: out = static_cast<uint64_t>(constant->as<int64_t>()); return true;
        case Type::Tag::UINT64: out = constant->as<uint64_t>(); return true;
        default: return false;
    }
}

struct DomainSet {
    bool is_unsigned{false};
    int64_t s_lo[2]{0, 0};
    int64_t s_hi[2]{0, 0};
    uint64_t u_lo[2]{0u, 0u};
    uint64_t u_hi[2]{0u, 0u};
    uint32_t count{0u};
};

[[nodiscard]] bool make_fact_domain(
    const Type *type, ArithmeticOp op, bool truth,
    const Constant *constant, DomainSet &out) noexcept {
    out = {};
    ScalarBounds bounds;
    if (!get_scalar_bounds(type, bounds) || constant == nullptr ||
        constant->type() != type) {
        return false;
    }
    out.is_unsigned = bounds.is_unsigned;
    auto effective_op = truth ? op : negate_comparison(op);
    if (!is_comparison_op(effective_op)) { return false; }
    if (bounds.is_unsigned) {
        uint64_t k = 0u;
        if (!decode_unsigned_value(constant, k)) { return false; }
        auto push = [&](uint64_t lo, uint64_t hi) noexcept {
            if (lo <= hi && out.count < 2u) {
                out.u_lo[out.count] = lo;
                out.u_hi[out.count] = hi;
                ++out.count;
            }
        };
        switch (effective_op) {
            case ArithmeticOp::BINARY_LESS:
                if (k > bounds.u_min) { push(bounds.u_min, k - 1u); }
                break;
            case ArithmeticOp::BINARY_LESS_EQUAL:
                push(bounds.u_min, k);
                break;
            case ArithmeticOp::BINARY_GREATER:
                if (k < bounds.u_max) { push(k + 1u, bounds.u_max); }
                break;
            case ArithmeticOp::BINARY_GREATER_EQUAL:
                push(k, bounds.u_max);
                break;
            case ArithmeticOp::BINARY_EQUAL:
                push(k, k);
                break;
            case ArithmeticOp::BINARY_NOT_EQUAL:
                if (k > bounds.u_min) { push(bounds.u_min, k - 1u); }
                if (k < bounds.u_max) { push(k + 1u, bounds.u_max); }
                break;
            default: return false;
        }
    } else {
        int64_t k = 0;
        if (!decode_signed_value(constant, k)) { return false; }
        auto push = [&](int64_t lo, int64_t hi) noexcept {
            if (lo <= hi && out.count < 2u) {
                out.s_lo[out.count] = lo;
                out.s_hi[out.count] = hi;
                ++out.count;
            }
        };
        switch (effective_op) {
            case ArithmeticOp::BINARY_LESS:
                if (k > bounds.s_min) { push(bounds.s_min, k - 1); }
                break;
            case ArithmeticOp::BINARY_LESS_EQUAL:
                push(bounds.s_min, k);
                break;
            case ArithmeticOp::BINARY_GREATER:
                if (k < bounds.s_max) { push(k + 1, bounds.s_max); }
                break;
            case ArithmeticOp::BINARY_GREATER_EQUAL:
                push(k, bounds.s_max);
                break;
            case ArithmeticOp::BINARY_EQUAL:
                push(k, k);
                break;
            case ArithmeticOp::BINARY_NOT_EQUAL:
                if (k > bounds.s_min) { push(bounds.s_min, k - 1); }
                if (k < bounds.s_max) { push(k + 1, bounds.s_max); }
                break;
            default: return false;
        }
    }
    return true;
}

[[nodiscard]] luisa::optional<bool> imply_domain_query(
    const DomainSet &domain, ArithmeticOp query, const Constant *constant) noexcept {
    if (domain.count == 0u || !is_comparison_op(query) ||
        constant == nullptr) {
        return luisa::nullopt;
    }
    if (domain.is_unsigned) {
        uint64_t k = 0u;
        if (!decode_unsigned_value(constant, k)) { return luisa::nullopt; }
        auto all_true = true;
        auto all_false = true;
        for (uint32_t i = 0u; i < domain.count; ++i) {
            auto lo = domain.u_lo[i];
            auto hi = domain.u_hi[i];
            int cls = -1;
            switch (query) {
                case ArithmeticOp::BINARY_LESS:
                    cls = hi < k ? 1 : (lo >= k ? 0 : -1);
                    break;
                case ArithmeticOp::BINARY_LESS_EQUAL:
                    cls = hi <= k ? 1 : (lo > k ? 0 : -1);
                    break;
                case ArithmeticOp::BINARY_GREATER:
                    cls = lo > k ? 1 : (hi <= k ? 0 : -1);
                    break;
                case ArithmeticOp::BINARY_GREATER_EQUAL:
                    cls = lo >= k ? 1 : (hi < k ? 0 : -1);
                    break;
                case ArithmeticOp::BINARY_EQUAL:
                    cls = (lo == hi && lo == k) ? 1 :
                          ((k < lo || k > hi) ? 0 : -1);
                    break;
                case ArithmeticOp::BINARY_NOT_EQUAL:
                    cls = (k < lo || k > hi) ? 1 :
                          ((lo == hi && lo == k) ? 0 : -1);
                    break;
                default: return luisa::nullopt;
            }
            if (cls < 0) { return luisa::nullopt; }
            all_true &= (cls == 1);
            all_false &= (cls == 0);
        }
        if (all_true) { return true; }
        if (all_false) { return false; }
        return luisa::nullopt;
    }
    int64_t k = 0;
    if (!decode_signed_value(constant, k)) { return luisa::nullopt; }
    auto all_true = true;
    auto all_false = true;
    for (uint32_t i = 0u; i < domain.count; ++i) {
        auto lo = domain.s_lo[i];
        auto hi = domain.s_hi[i];
        int cls = -1;
        switch (query) {
            case ArithmeticOp::BINARY_LESS:
                cls = hi < k ? 1 : (lo >= k ? 0 : -1);
                break;
            case ArithmeticOp::BINARY_LESS_EQUAL:
                cls = hi <= k ? 1 : (lo > k ? 0 : -1);
                break;
            case ArithmeticOp::BINARY_GREATER:
                cls = lo > k ? 1 : (hi <= k ? 0 : -1);
                break;
            case ArithmeticOp::BINARY_GREATER_EQUAL:
                cls = lo >= k ? 1 : (hi < k ? 0 : -1);
                break;
            case ArithmeticOp::BINARY_EQUAL:
                cls = (lo == hi && lo == k) ? 1 :
                      ((k < lo || k > hi) ? 0 : -1);
                break;
            case ArithmeticOp::BINARY_NOT_EQUAL:
                cls = (k < lo || k > hi) ? 1 :
                      ((lo == hi && lo == k) ? 0 : -1);
                break;
            default: return luisa::nullopt;
        }
        if (cls < 0) { return luisa::nullopt; }
        all_true &= (cls == 1);
        all_false &= (cls == 0);
    }
    if (all_true) { return true; }
    if (all_false) { return false; }
    return luisa::nullopt;
}

[[nodiscard]] Constant *domain_extract_point(
    Module *module, const Type *type, const DomainSet &domain) noexcept {
    if (module == nullptr || type == nullptr || domain.count != 1u) {
        return nullptr;
    }
    if (domain.is_unsigned) {
        if (domain.u_lo[0] != domain.u_hi[0]) { return nullptr; }
        return make_scalar_constant_from_bits(module, type, domain.u_lo[0]);
    }
    if (domain.s_lo[0] != domain.s_hi[0]) { return nullptr; }
    return make_scalar_constant_from_bits(
        module, type, static_cast<uint64_t>(domain.s_lo[0]));
}

[[nodiscard]] luisa::optional<bool> eval_bool_value_on_edge(
    Value *value, BasicBlock *pred, BasicBlock *block,
    const EdgeFact &fact, Module *module, uint32_t depth) noexcept {
    if (value == nullptr || module == nullptr || depth > 64u) {
        return luisa::nullopt;
    }
    if (value->isa<Constant>()) {
        auto *constant = static_cast<Constant *>(value);
        if (constant->type() != nullptr && constant->type()->is_bool()) {
            return constant->as<bool>();
        }
        return luisa::nullopt;
    }
    if (auto *local = eval_local_constant_on_edge(
            value, pred, block, module, depth + 1u)) {
        if (local->type() != nullptr && local->type()->is_bool()) {
            return local->as<bool>();
        }
        return luisa::nullopt;
    }
    if (fact.has_cond_truth && value == fact.branch_cond) {
        return fact.branch_cond_value;
    }
    if (!value->isa<Instruction>()) { return luisa::nullopt; }
    auto *inst = static_cast<Instruction *>(value);
    if (inst->isa<PhiInst>()) {
        auto *phi = static_cast<PhiInst *>(inst);
        if (phi->parent_block() == block) {
            Value *incoming = nullptr;
            if (find_phi_incoming(phi, pred, incoming) &&
                incoming != nullptr && incoming != value) {
                return eval_bool_value_on_edge(
                    incoming, pred, block, fact, module, depth + 1u);
            }
        }
        return luisa::nullopt;
    }
    if (!inst->isa<ArithmeticInst>()) { return luisa::nullopt; }
    auto *arith = static_cast<ArithmeticInst *>(inst);
    if (arith->op() == ArithmeticOp::UNARY_BIT_NOT &&
        arith->operand_count() == 1u) {
        if (auto operand = eval_bool_value_on_edge(
                arith->operand(0u), pred, block, fact, module, depth + 1u)) {
            return !*operand;
        }
        return luisa::nullopt;
    }
    if (!is_comparison_op(arith->op()) || arith->operand_count() != 2u) {
        return luisa::nullopt;
    }
    auto *lhs = arith->operand(0u);
    auto *rhs = arith->operand(1u);
    if (lhs == nullptr || rhs == nullptr) { return luisa::nullopt; }
    auto eval_operand_constant = [&](Value *operand) noexcept -> Constant * {
        if (operand == nullptr) { return nullptr; }
        if (operand->isa<Constant>()) { return static_cast<Constant *>(operand); }
        return eval_local_constant_on_edge(
            operand, pred, block, module, depth + 1u);
    };
    auto *lhs_const = eval_operand_constant(lhs);
    auto *rhs_const = eval_operand_constant(rhs);
    if (lhs_const != nullptr && rhs_const != nullptr) {
        if (auto *folded = fold_scalar_comparison(
                module, arith->op(), lhs_const, rhs_const)) {
            return folded->as<bool>();
        }
        return luisa::nullopt;
    }
    Value *lhs_value = lhs;
    Value *rhs_value = rhs;
    ArithmeticOp op = arith->op();
    Value *candidate_value = nullptr;
    Constant *constant = nullptr;
    if (rhs_const != nullptr && lhs_const == nullptr) {
        candidate_value = lhs_value;
        constant = rhs_const;
    } else if (lhs_const != nullptr && rhs_const == nullptr) {
        candidate_value = rhs_value;
        constant = lhs_const;
        op = swap_comparison(op);
    } else {
        return luisa::nullopt;
    }
    if (candidate_value == nullptr || constant == nullptr ||
        constant->type() == nullptr) {
        return luisa::nullopt;
    }
    auto *resolved = resolve_value_through_phi_on_edge(
        candidate_value, pred, block);
    if (resolved == nullptr || resolved->type() == nullptr) {
        return luisa::nullopt;
    }
    if (resolved->isa<Constant>()) {
        if (auto *folded = fold_scalar_comparison(
                module, op, static_cast<Constant *>(resolved), constant)) {
            return folded->as<bool>();
        }
        return luisa::nullopt;
    }
    if (resolved->type() != constant->type()) { return luisa::nullopt; }
    if (fact.has_indexed_eq && resolved == fact.indexed_selector &&
        resolved->type() != nullptr) {
        if (auto *k1 = make_scalar_constant_from_bits(
                module, resolved->type(), fact.indexed_case_bits)) {
            if (auto *folded = fold_scalar_comparison(module, op, k1, constant)) {
                return folded->as<bool>();
            }
        }
    }
    if (fact.has_cond_truth) {
        if (fact.branch_cond == resolved &&
            resolved->type()->is_bool()) {
            if (auto *k1 = make_bool_constant(module, fact.branch_cond_value)) {
                if (auto *folded = fold_scalar_comparison(module, op, k1, constant)) {
                    return folded->as<bool>();
                }
            }
        }
        ComparisonFact comparison_fact;
        if (extract_cond_comparison_fact(
                fact.branch_cond, fact.branch_cond_value, comparison_fact) &&
            comparison_fact.valid &&
            resolved == comparison_fact.value &&
            comparison_fact.value->type() == resolved->type() &&
            constant->type() == resolved->type()) {
            DomainSet domain;
            if (make_fact_domain(resolved->type(), comparison_fact.op,
                                 comparison_fact.truth,
                                 comparison_fact.constant, domain)) {
                if (auto implied = imply_domain_query(domain, op, constant)) {
                    return *implied;
                }
            }
        }
    }
    return luisa::nullopt;
}

[[nodiscard]] Constant *eval_selector_value_on_edge(
    Value *selector, BasicBlock *pred, BasicBlock *block,
    const EdgeFact &fact, Module *module, uint32_t depth) noexcept {
    if (selector == nullptr || module == nullptr || depth > 64u) {
        return nullptr;
    }
    if (selector->isa<Constant>()) {
        return static_cast<Constant *>(selector);
    }
    if (auto *local = eval_local_constant_on_edge(
            selector, pred, block, module, depth + 1u)) {
        return local;
    }
    Value *resolved = selector;
    for (uint32_t i = 0u; i < 8u && resolved != nullptr; ++i) {
        if (resolved->isa<Constant>()) {
            return static_cast<Constant *>(resolved);
        }
        if (!resolved->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(resolved);
        if (phi->parent_block() != block) { break; }
        Value *incoming = nullptr;
        if (!find_phi_incoming(phi, pred, incoming) ||
            incoming == nullptr || incoming == resolved) {
            return nullptr;
        }
        resolved = incoming;
    }
    if (resolved == nullptr || resolved->type() == nullptr ||
        selector->type() == nullptr ||
        resolved->type() != selector->type()) {
        return nullptr;
    }
    if (fact.has_indexed_eq && resolved == fact.indexed_selector) {
        return make_scalar_constant_from_bits(
            module, selector->type(), fact.indexed_case_bits);
    }
    if (fact.has_cond_truth && fact.branch_cond == resolved &&
        selector->type()->is_bool()) {
        return make_bool_constant(module, fact.branch_cond_value);
    }
    if (fact.has_cond_truth) {
        ComparisonFact comparison_fact;
        if (extract_cond_comparison_fact(
                fact.branch_cond, fact.branch_cond_value, comparison_fact) &&
            comparison_fact.valid &&
            resolved == comparison_fact.value &&
            comparison_fact.value->type() == selector->type()) {
            DomainSet domain;
            if (make_fact_domain(selector->type(), comparison_fact.op,
                                 comparison_fact.truth,
                                 comparison_fact.constant, domain)) {
                if (auto *point = domain_extract_point(
                        module, selector->type(), domain)) {
                    return point;
                }
            }
        }
    }
    return nullptr;
}

[[nodiscard]] BasicBlock *indexed_branch_target_for_constant(
    IndexedBranchInst *branch, const Constant *selector) noexcept {
    if (branch == nullptr || selector == nullptr) { return nullptr; }
    uint64_t bits = 0u;
    if (!decode_scalar_constant_bits(selector, bits)) { return nullptr; }
    auto *selector_type = branch->value() != nullptr ?
                              branch->value()->type() :
                              nullptr;
    auto key = IndexedBranchTerminatorInstruction::canonicalize_case_value(
        selector_type, bits);
    for (size_t i = 0u; i < branch->case_count(); ++i) {
        if (branch->case_value(i) == key) {
            return branch->case_block(i);
        }
    }
    return branch->default_block();
}

[[nodiscard]] bool evaluate_branch_edge(
    BasicBlock *block, BasicBlock *pred,
    Instruction *term, Module *module, BasicBlock *&known_successor) noexcept {
    known_successor = nullptr;
    if (block == nullptr || pred == nullptr || term == nullptr) {
        return false;
    }
    auto fact = extract_edge_fact(pred, block);
    if (term->isa<ConditionalBranchInst>()) {
        auto *branch = static_cast<ConditionalBranchInst *>(term);
        auto condition = eval_bool_value_on_edge(
            branch->condition(), pred, block, fact, module, 0u);
        if (!condition) { return false; }
        known_successor = *condition ? branch->true_block() :
                                       branch->false_block();
        return known_successor != nullptr;
    }
    if (term->isa<IndexedBranchInst>()) {
        auto *branch = static_cast<IndexedBranchInst *>(term);
        auto *constant = eval_selector_value_on_edge(
            branch->value(), pred, block, fact, module, 0u);
        if (constant == nullptr) { return false; }
        known_successor = indexed_branch_target_for_constant(branch, constant);
        return known_successor != nullptr;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Plan preparation, execution, and SSA repair
// ---------------------------------------------------------------------------

[[nodiscard]] bool value_available_at_block_exit(
    Value *value, BasicBlock *block, const DomTree &dom) noexcept {
    if (value == nullptr || block == nullptr) { return false; }
    if (!value->isa<Instruction>()) { return true; }
    auto *inst = static_cast<Instruction *>(value);
    if (inst->is_terminator()) { return false; }
    auto *def_block = inst->parent_block();
    if (def_block == nullptr) { return false; }
    if (def_block == block) { return true; }
    return dom.contains(def_block) && dom.contains(block) &&
           dom.dominates(def_block, block);
}

[[nodiscard]] bool is_value_valid_for_repair_phi(Value *value) noexcept {
    if (value == nullptr || value->is_lvalue() || value->type() == nullptr) {
        return false;
    }
    if (value->type()->is_resource() || value->type()->is_custom()) {
        return false;
    }
    if (value->isa<BasicBlock>() || value->isa<Function>()) {
        return false;
    }
    return true;
}

enum class ThreadKind {
    FOLD_TERMINATOR,
    DIRECT_REDIRECT,
    CLONE_BLOCK,
};

struct PhiReplacement {
    PhiInst *phi{nullptr};
    size_t index{0u};
    Value *value{nullptr};
};

struct ThreadPlan {
    ThreadKind kind{ThreadKind::FOLD_TERMINATOR};
    BasicBlock *block{nullptr};
    BasicBlock *pred{nullptr};
    BasicBlock *known_succ{nullptr};
    Instruction *old_terminator{nullptr};
    luisa::vector<BasicBlock *> old_successors;
    luisa::vector<PhiReplacement> direct_phi_replacements;
    luisa::vector<std::pair<PhiInst *, Value *>> known_succ_phi_entries;
    detail::DensePointerMap<const Value *, Value *> phi_map;
    luisa::vector<Value *> repair_values;
};

[[nodiscard]] bool prepare_thread_plan(
    BasicBlock *block, BasicBlock *pred, BasicBlock *known_succ,
    const DomTree &dom, const luisa::vector<NaturalLoop> &loops,
    ThreadPlan &plan) noexcept {
    plan = {};
    if (block == nullptr || pred == nullptr || known_succ == nullptr ||
        !block->is_terminated()) {
        return false;
    }
    auto *old_term = block->terminator();
    auto old_successors = distinct_successors_of(old_term);
    if (old_successors.empty() ||
        std::find(old_successors.begin(), old_successors.end(), known_succ) ==
            old_successors.end()) {
        return false;
    }
    plan.block = block;
    plan.pred = pred;
    plan.known_succ = known_succ;
    plan.old_terminator = old_term;
    plan.old_successors = old_successors;

    auto pred_count = count_distinct_predecessors(block);
    if (pred_count == 0u) { return false; }
    if (pred_count == 1u) {
        // Single-predecessor block: fold its terminator directly without
        // duplicating any instruction.
        plan.kind = ThreadKind::FOLD_TERMINATOR;
        return true;
    }

    luisa::vector<PhiInst *> phis;
    luisa::vector<Instruction *> non_phis;
    for (auto *inst : block->instructions()) {
        if (inst->isa<PhiInst>()) {
            phis.emplace_back(static_cast<PhiInst *>(inst));
        } else if (!inst->is_terminator()) {
            non_phis.emplace_back(inst);
        }
    }
    for (auto *phi : phis) {
        Value *incoming = nullptr;
        if (!find_phi_incoming(phi, pred, incoming) || incoming == nullptr) {
            return false;
        }
        if (incoming->isa<Instruction>()) {
            auto *incoming_inst = static_cast<Instruction *>(incoming);
            if (incoming_inst->parent_block() == block) {
                // Loop-carried PHI incoming from the block itself is not
                // supported by the cloning-only remap.
                return false;
            }
            if (!value_available_at_block_exit(incoming, pred, dom)) {
                return false;
            }
        }
        plan.phi_map.emplace(phi, incoming);
    }

    auto direct_ok = non_phis.empty();
    if (direct_ok &&
        terminator_targets_block(pred->terminator(), known_succ)) {
        direct_ok = false;
    }

    detail::DensePointerSet<const Value *> repair_values_seen;
    auto register_repair_value = [&](Value *value) noexcept -> bool {
        if (!is_value_valid_for_repair_phi(value)) { return false; }
        if (repair_values_seen.emplace(value).second) {
            plan.repair_values.emplace_back(value);
        }
        return true;
    };

    auto inspect_block_defined_users = [&](Value *value) noexcept -> bool {
        for (auto *use : value->use_list()) {
            auto *user = use->user();
            if (user == nullptr || !user->isa<Instruction>()) { continue; }
            auto *user_inst = static_cast<Instruction *>(user);
            if (user_inst->isa<PhiInst>()) {
                auto *phi_user = static_cast<PhiInst *>(user_inst);
                size_t incoming_index = 0u;
                if (!find_phi_use_index(phi_user, use, incoming_index)) {
                    continue;
                }
                auto *incoming_block =
                    phi_user->incoming(incoming_index).block;
                if (incoming_block == block) {
                    // Edge use on the original B path; clone path handles
                    // successor PHIs explicitly.
                    continue;
                }
                if (incoming_block == nullptr ||
                    !dom.contains(incoming_block)) {
                    continue;
                }
                direct_ok = false;
                if (!register_repair_value(value)) { return false; }
            } else {
                auto *use_block = user_inst->parent_block();
                if (use_block == block) { continue; }
                if (use_block == nullptr || !dom.contains(use_block)) {
                    continue;
                }
                direct_ok = false;
                if (!register_repair_value(value)) { return false; }
            }
        }
        return true;
    };

    for (auto *phi : phis) {
        if (!inspect_block_defined_users(phi)) { return false; }
    }
    for (auto *inst : non_phis) {
        if (!inspect_block_defined_users(inst)) { return false; }
    }

    // Validate successor PHIs and prepare direct redirects.
    for (auto *inst : known_succ->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(inst);
        Value *value_from_block = nullptr;
        size_t incoming_index = 0u;
        if (!find_phi_incoming(
                phi, block, value_from_block, &incoming_index) ||
            value_from_block == nullptr) {
            return false;
        }
        Value *mapped = value_from_block;
        if (value_from_block->isa<Instruction>()) {
            auto *value_inst =
                static_cast<Instruction *>(value_from_block);
            if (value_inst->parent_block() == block) {
                if (auto iter = plan.phi_map.find(value_from_block);
                    iter != plan.phi_map.end()) {
                    mapped = iter->second;
                } else if (value_inst->isa<PhiInst>()) {
                    return false;
                }
                // Non-PHI block values are cloned when cloning; direct
                // redirect requires them to be available at pred.
                if (auto *mapped_inst = mapped->isa<Instruction>() ?
                                            static_cast<Instruction *>(mapped) :
                                            nullptr;
                    mapped_inst != nullptr &&
                    mapped_inst->parent_block() == block) {
                    direct_ok = false;
                    // Clone will define the mapped value inside clone block.
                } else if (mapped->isa<Instruction>() &&
                           !value_available_at_block_exit(mapped, pred, dom)) {
                    return false;
                }
            } else if (!value_available_at_block_exit(
                           value_from_block, pred, dom)) {
                return false;
            }
        }
        plan.known_succ_phi_entries.emplace_back(phi, value_from_block);
        if (direct_ok) {
            if (!value_available_at_block_exit(mapped, pred, dom)) {
                direct_ok = false;
            } else {
                plan.direct_phi_replacements.emplace_back(
                    PhiReplacement{phi, incoming_index, mapped});
            }
        }
    }

    // SSA repair inside loops is intentionally rejected: loop-carried
    // definitions need a more conservative repair than the acyclic IDF
    // construction implemented here.
    if (!plan.repair_values.empty()) {
        for (const auto &loop : loops) {
            if (loop.contains(block)) { return false; }
        }
    }

    if (direct_ok) {
        plan.kind = ThreadKind::DIRECT_REDIRECT;
    } else {
        plan.kind = ThreadKind::CLONE_BLOCK;
    }
    return true;
}

class ThreadCloneResolver final : public InstructionCloneValueResolver {
private:
    const detail::DensePointerMap<const Value *, Value *> *_map;
public:
    explicit ThreadCloneResolver(
        const detail::DensePointerMap<const Value *, Value *> &map) noexcept
        : _map{&map} {}

    [[nodiscard]] Value *resolve(const Value *value) noexcept override {
        if (value == nullptr) { return nullptr; }
        if (auto iter = _map->find(value); iter != _map->end()) {
            return iter->second;
        }
        return const_cast<Value *>(value);
    }
};

struct SsaUseSite {
    Instruction *user{nullptr};
    bool is_phi_incoming{false};
    size_t index{0u};
    BasicBlock *use_block{nullptr};
};

[[nodiscard]] bool repair_ssa_value(
    FunctionDefinition *def,
    Value *value,
    Value *mapped_at_clone,
    BasicBlock *definition_block,
    BasicBlock *clone_block,
    const DomTree &new_dom,
    size_t &inserted_phi_count) noexcept {
    if (def == nullptr || value == nullptr || mapped_at_clone == nullptr ||
        definition_block == nullptr || clone_block == nullptr ||
        !new_dom.contains(definition_block) ||
        !new_dom.contains(clone_block)) {
        return false;
    }
    luisa::vector<SsaUseSite> sites;
    for (auto *use : value->use_list()) {
        auto *user = use->user();
        if (user == nullptr || !user->isa<Instruction>()) { continue; }
        auto *user_inst = static_cast<Instruction *>(user);
        if (user_inst->isa<PhiInst>()) {
            auto *phi_user = static_cast<PhiInst *>(user_inst);
            size_t incoming_index = 0u;
            if (!find_phi_use_index(phi_user, use, incoming_index)) {
                continue;
            }
            auto *incoming_block =
                phi_user->incoming(incoming_index).block;
            if (incoming_block == nullptr ||
                incoming_block == definition_block ||
                incoming_block == clone_block ||
                !new_dom.contains(incoming_block)) {
                continue;
            }
            sites.emplace_back(SsaUseSite{
                .user = user_inst,
                .is_phi_incoming = true,
                .index = incoming_index,
                .use_block = incoming_block,
            });
        } else {
            auto *use_block = user_inst->parent_block();
            if (use_block == nullptr || use_block == definition_block ||
                use_block == clone_block || !new_dom.contains(use_block)) {
                continue;
            }
            size_t operand_index = 0u;
            auto found = false;
            for (size_t i = 0u; i < user_inst->operand_count(); ++i) {
                if (user_inst->operand_use(i) == use) {
                    operand_index = i;
                    found = true;
                    break;
                }
            }
            if (!found) { continue; }
            sites.emplace_back(SsaUseSite{
                .user = user_inst,
                .is_phi_incoming = false,
                .index = operand_index,
                .use_block = use_block,
            });
        }
    }
    if (sites.empty()) { return true; }

    // Blocks that can reach a use without crossing a definition block.
    detail::DensePointerSet<BasicBlock *> needed;
    luisa::vector<BasicBlock *> worklist;
    for (auto &site : sites) {
        if (site.use_block != nullptr &&
            needed.emplace(site.use_block).second) {
            worklist.emplace_back(site.use_block);
        }
    }
    while (!worklist.empty()) {
        auto *block = worklist.back();
        worklist.pop_back();
        block->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
            if (pred == nullptr || pred == definition_block ||
                pred == clone_block || !new_dom.contains(pred)) {
                return;
            }
            if (needed.emplace(pred).second) {
                worklist.emplace_back(pred);
            }
        });
    }

    // Iterated dominance frontier of {definition_block, clone_block} pruned to
    // live-in blocks.
    detail::DensePointerSet<BasicBlock *> phi_blocks;
    detail::DensePointerSet<BasicBlock *> frontier_work;
    worklist.clear();
    auto push_frontier_block = [&](BasicBlock *block) noexcept {
        if (block != nullptr && new_dom.contains(block) &&
            frontier_work.emplace(block).second) {
            worklist.emplace_back(block);
        }
    };
    push_frontier_block(definition_block);
    push_frontier_block(clone_block);
    while (!worklist.empty()) {
        auto *block = worklist.back();
        worklist.pop_back();
        auto *node = new_dom.node_or_null(block);
        if (node == nullptr) { continue; }
        for (auto *frontier_node : node->frontiers()) {
            if (frontier_node == nullptr) { continue; }
            auto *frontier = frontier_node->block();
            if (frontier == nullptr || !new_dom.contains(frontier) ||
                !needed.contains(frontier) ||
                frontier == definition_block || frontier == clone_block) {
                continue;
            }
            if (phi_blocks.emplace(frontier).second) {
                push_frontier_block(frontier);
            }
        }
    }

    detail::DensePointerMap<BasicBlock *, PhiInst *> new_phis;
    for (auto *block : phi_blocks) {
        XIRBuilder builder;
        builder.set_insertion_point(block->instructions().head_sentinel());
        auto *phi = builder.phi(value->type());
        new_phis.emplace(block, phi);
        ++inserted_phi_count;
    }

    auto definition_at = [&](BasicBlock *block) noexcept -> Value * {
        auto *current = block;
        for (size_t depth = 0u; depth < 4096u && current != nullptr;
             ++depth) {
            if (current == definition_block) { return value; }
            if (current == clone_block) { return mapped_at_clone; }
            if (auto iter = new_phis.find(current); iter != new_phis.end()) {
                return iter->second;
            }
            current = new_dom.immediate_dominator(current);
        }
        return nullptr;
    };

    for (auto &[block, phi] : new_phis) {
        luisa::vector<BasicBlock *> predecessors;
        block->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
            if (pred != nullptr) {
                predecessors.emplace_back(pred);
            }
        });
        for (auto *pred : predecessors) {
            auto *incoming = definition_at(pred);
            if (incoming == nullptr) {
                // Unreachable predecessors are not part of new_dom; the
                // verifier accepts any type-compatible value for them.
                if (!new_dom.contains(pred)) {
                    phi->add_incoming(value, pred);
                    continue;
                }
                return false;
            }
            phi->add_incoming(incoming, pred);
        }
    }

    for (auto &site : sites) {
        auto *replacement = definition_at(site.use_block);
        if (replacement == nullptr) { return false; }
        if (replacement == value) { continue; }
        if (site.is_phi_incoming) {
            auto *phi = static_cast<PhiInst *>(site.user);
            if (site.index < phi->incoming_count() &&
                phi->incoming(site.index).value == value) {
                phi->set_incoming(
                    site.index, replacement,
                    phi->incoming(site.index).block);
            }
        } else {
            if (site.index < site.user->operand_count() &&
                site.user->operand(site.index) == value) {
                site.user->set_operand(site.index, replacement);
            }
        }
    }
    return true;
}

void execute_thread_plan(
    FunctionDefinition *def,
    ThreadPlan &plan,
    JumpThreadingInfo &info,
    luisa::vector<ManagedPtr<Instruction>> &removed_instructions) noexcept {
    auto *block = plan.block;
    auto *pred = plan.pred;
    auto *known_succ = plan.known_succ;
    switch (plan.kind) {
        case ThreadKind::FOLD_TERMINATOR: {
            for (auto *succ : plan.old_successors) {
                if (succ == nullptr || succ == known_succ) { continue; }
                remove_phi_incoming_for_block(succ, block);
            }
            auto removed = plan.old_terminator->remove_self();
            XIRBuilder builder;
            builder.set_insertion_point(block);
            auto *branch = builder.br(known_succ);
            clone_metadata_to(removed.get(), branch);
            removed_instructions.emplace_back(std::move(removed));
            break;
        }
        case ThreadKind::DIRECT_REDIRECT: {
            retarget_terminator_slots(pred->terminator(), block, known_succ);
            remove_phi_incoming_for_block(block, pred);
            for (auto &replacement : plan.direct_phi_replacements) {
                auto *phi = replacement.phi;
                phi->add_incoming(replacement.value, pred);
            }
            break;
        }
        case ThreadKind::CLONE_BLOCK: {
            auto *clone_block = def->create_basic_block();
            auto map = plan.phi_map;
            XIRBuilder builder;
            builder.set_insertion_point(clone_block);
            for (auto *inst : block->instructions()) {
                if (inst->isa<PhiInst>() || inst->is_terminator()) {
                    continue;
                }
                ThreadCloneResolver resolver{map};
                auto *cloned = inst->clone_with_metadata(builder, resolver);
                LUISA_ASSERT(cloned != nullptr,
                             "jump threading failed to clone a block instruction.");
                map.emplace(inst, cloned);
                ++info.cloned_inst_count;
            }
            auto *branch = builder.br(known_succ);
            clone_metadata_to(plan.old_terminator, branch);
            retarget_terminator_slots(pred->terminator(), block, clone_block);
            remove_phi_incoming_for_block(block, pred);
            for (auto &[phi, original_value] : plan.known_succ_phi_entries) {
                Value *mapped = original_value;
                if (auto iter = map.find(original_value); iter != map.end()) {
                    mapped = iter->second;
                }
                phi->add_incoming(mapped, clone_block);
            }
            if (!plan.repair_values.empty()) {
                auto new_dom = compute_dom_tree(def);
                size_t inserted_phis = 0u;
                for (auto *value : plan.repair_values) {
                    auto iter = map.find(value);
                    if (iter == map.end()) { continue; }
                    auto repaired = repair_ssa_value(
                        def, value, iter->second, block, clone_block,
                        new_dom, inserted_phis);
                    LUISA_DEBUG_ASSERT(
                        repaired,
                        "jump threading SSA repair failed after validation.");
                    static_cast<void>(repaired);
                }
            }
            break;
        }
    }
    ++info.threaded_edge_count;
}

void remove_unreachable_blocks(
    FunctionDefinition *def,
    luisa::vector<ManagedPtr<Instruction>> &removed_instructions,
    luisa::vector<ManagedPtr<BasicBlock>> &removed_blocks) noexcept {
    auto *entry = def->body_block();
    if (entry == nullptr) { return; }
    detail::DensePointerSet<BasicBlock *> reachable;
    def->traverse_basic_blocks([&](BasicBlock *block) noexcept {
        if (block != nullptr) { reachable.emplace(block); }
    });
    luisa::vector<BasicBlock *> dead;
    for (auto *block : def->basic_blocks()) {
        if (block != nullptr && block != entry &&
            !reachable.contains(block)) {
            dead.emplace_back(block);
        }
    }
    if (dead.empty()) { return; }
    detail::DensePointerSet<BasicBlock *> dead_set;
    for (auto *block : dead) { dead_set.emplace(block); }
    for (auto *block : def->basic_blocks()) {
        if (block == nullptr || dead_set.contains(block)) { continue; }
        for (auto *inst : block->instructions()) {
            if (!inst->isa<PhiInst>()) { continue; }
            auto *phi = static_cast<PhiInst *>(inst);
            for (size_t i = phi->incoming_count(); i-- > 0u;) {
                if (dead_set.contains(phi->incoming(i).block)) {
                    phi->remove_incoming(i);
                }
            }
        }
    }
    for (auto *block : dead) {
        while (!block->instructions().empty()) {
            removed_instructions.emplace_back(
                block->instructions().front()->remove_self());
        }
    }
    for (auto *block : dead) {
        removed_blocks.emplace_back(block->remove_self());
    }
}

void run_jump_threading_on_definition(
    FunctionDefinition *def,
    JumpThreadingOptions options,
    JumpThreadingInfo &info) noexcept {
    auto *module = def->parent_module();
    if (module == nullptr || options.max_threads_per_function == 0u) {
        return;
    }
    luisa::vector<ManagedPtr<Instruction>> removed_instructions;
    luisa::vector<ManagedPtr<BasicBlock>> removed_blocks;

    for (size_t threaded = 0u;
         threaded < options.max_threads_per_function; ++threaded) {
        luisa::vector<BasicBlock *> reachable_order;
        detail::DensePointerSet<BasicBlock *> reachable;
        def->traverse_basic_blocks([&](BasicBlock *block) noexcept {
            if (block != nullptr && reachable.emplace(block).second) {
                reachable_order.emplace_back(block);
            }
        });
        auto post_dom_tree = compute_post_dom_tree(
            def, PostDomTreeOptions{.account_for_infinite_paths = true,
                                    .ignore_unreachable = false});
        auto dom_tree = compute_dom_tree(def);
        if (dom_tree.root() == nullptr) { break; }
        auto loops = discover_natural_loops(def, dom_tree);
        // Build UniformityAnalysis lazily: functions without a structurally
        // eligible conditional block never need it.
        luisa::optional<UniformityAnalysis> uniformity;

        auto threaded_this_round = false;
        for (auto *block : reachable_order) {
            if (block == nullptr || !block->is_terminated() ||
                block == def->body_block()) {
                continue;
            }
            auto *term = block->terminator();
            if (!term->isa<ConditionalBranchInst>() &&
                !term->isa<IndexedBranchInst>()) {
                continue;
            }
            auto is_loop_header = false;
            for (const auto &loop : loops) {
                if (loop.header == block) {
                    is_loop_header = true;
                    break;
                }
            }
            if (is_loop_header) { continue; }

            auto *branch_value = term->isa<ConditionalBranchInst>() ?
                                     static_cast<ConditionalBranchInst *>(term)->condition() :
                                     static_cast<IndexedBranchInst *>(term)->value();

            // Duplication and side-effect budget.
            size_t non_phi_count = 0u;
            auto block_is_duplicable = true;
            for (auto *inst : block->instructions()) {
                if (inst->isa<PhiInst>() || inst->is_terminator()) {
                    continue;
                }
                ++non_phi_count;
                if (non_phi_count > options.max_duplication_insts) {
                    block_is_duplicable = false;
                    break;
                }
                switch (inst->derived_instruction_tag()) {
                    case DerivedInstructionTag::ARITHMETIC:
                    case DerivedInstructionTag::CAST:
                    case DerivedInstructionTag::GEP:
                        break;
                    default:
                        block_is_duplicable = false;
                        break;
                }
                if (!block_is_duplicable ||
                    !get_memory_info(inst).is_pure()) {
                    block_is_duplicable = false;
                    break;
                }
            }
            if (!block_is_duplicable) { continue; }
            if (!uniformity.has_value()) {
                uniformity.emplace();
                uniformity->analyze(def);
            }
            ThreadUniformity thread_uniformity{*uniformity, post_dom_tree};
            if (!thread_uniformity.is_uniform_value(branch_value)) {
                continue;
            }

            luisa::vector<BasicBlock *> predecessors;
            block->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
                if (pred != nullptr && reachable.contains(pred)) {
                    predecessors.emplace_back(pred);
                }
            });
            for (auto *pred : predecessors) {
                if (pred == block || !pred->is_terminated()) { continue; }
                auto *pred_term = pred->terminator();
                if (pred_term->isa<BranchInst>()) {
                    // Unconditional predecessor edge: uniform.
                } else if (pred_term->isa<ConditionalBranchInst>()) {
                    if (!uniformity->is_uniform(
                            static_cast<ConditionalBranchInst *>(pred_term)
                                ->condition())) {
                        continue;
                    }
                } else if (pred_term->isa<IndexedBranchInst>()) {
                    if (!uniformity->is_uniform(
                            static_cast<IndexedBranchInst *>(pred_term)
                                ->value())) {
                        continue;
                    }
                } else {
                    continue;
                }
                BasicBlock *known_succ = nullptr;
                if (!evaluate_branch_edge(
                        block, pred, term, module, known_succ)) {
                    continue;
                }
                if (known_succ == nullptr || known_succ == block ||
                    known_succ == pred || known_succ == def->body_block()) {
                    continue;
                }
                auto reducible = true;
                for (const auto &loop : loops) {
                    if (loop.header == known_succ) {
                        reducible = false;
                        break;
                    }
                    if (loop.contains(known_succ) && !loop.contains(pred)) {
                        reducible = false;
                        break;
                    }
                }
                if (!reducible) { continue; }

                ThreadPlan plan;
                if (!prepare_thread_plan(
                        block, pred, known_succ, dom_tree, loops, plan)) {
                    continue;
                }
                execute_thread_plan(
                    def, plan, info, removed_instructions);
                threaded_this_round = true;
                break;
            }
            if (threaded_this_round) { break; }
        }
        if (!threaded_this_round) { break; }
        // If no conditional/indexed branch remains anywhere in the function,
        // threading cannot produce another candidate; skip the full analysis
        // rebuild.
        auto any_branch = false;
        for (auto *block : def->basic_blocks()) {
            if (block == nullptr || !block->is_terminated()) { continue; }
            auto *term = block->terminator();
            if (term->isa<ConditionalBranchInst>() ||
                term->isa<IndexedBranchInst>()) {
                any_branch = true;
                break;
            }
        }
        if (!any_branch) { break; }
    }

    if (info.threaded_edge_count != 0u) {
        remove_unreachable_blocks(
            def, removed_instructions, removed_blocks);
        static_cast<void>(phi_cleanup_pass_run_on_function(
            static_cast<Function *>(def)));
    }
}

}// namespace jump_threading_detail

JumpThreadingInfo jump_threading_pass_run_on_function(
    Function *function, JumpThreadingOptions options) noexcept {
    JumpThreadingInfo info;
    if (function == nullptr || !function->is_definition()) { return info; }
    auto *def = static_cast<FunctionDefinition *>(function);
    if (def->body_block() == nullptr) { return info; }
    if (contains_structured_control_flow(def) ||
        jump_threading_detail::contains_coro_control_flow(def)) {
        return info;
    }
    for (auto *block : def->basic_blocks()) {
        if (block == nullptr || !block->is_terminated()) { return info; }
    }
    jump_threading_detail::run_jump_threading_on_definition(
        def, options, info);
    return info;
}

JumpThreadingInfo jump_threading_pass_run_on_module(
    Module *module, PassReport *report) noexcept {
    return jump_threading_pass_run_on_module(
        module, JumpThreadingOptions{}, report);
}

JumpThreadingInfo jump_threading_pass_run_on_module(
    Module *module, JumpThreadingOptions options,
    PassReport *report) noexcept {
    JumpThreadingInfo info;
    if (module != nullptr) {
        for (auto *function : module->function_list()) {
            if (function == nullptr) { continue; }
            auto sub = jump_threading_pass_run_on_function(function, options);
            info.threaded_edge_count += sub.threaded_edge_count;
            info.cloned_inst_count += sub.cloned_inst_count;
        }
    }
    if (report != nullptr) {
        report->set("threaded_edge", info.threaded_edge_count);
        report->set("cloned_inst", info.cloned_inst_count);
    }
    return info;
}

}// namespace luisa::compute::xir
