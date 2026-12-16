#include <luisa/xir/passes/separate_const_offset_from_gep.h>

#include <cstdint>
#include <cstring>

#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/demanded_bits.h>
#include <luisa/xir/passes/pass_pipeline.h>

#include "helpers.h"

namespace luisa::compute::xir {
namespace separate_const_offset_detail {

static constexpr uint32_t kInvalidPlan = 0xFFFFFFFFu;
static constexpr uint32_t kMaxExtractDepth = 8u;

struct IntTypeInfo {
    const Type *type{nullptr};
    uint32_t width{0u};
    bool is_signed{false};
};

[[nodiscard]] constexpr uint64_t mask_for_width(uint32_t width) noexcept {
    if (width == 0u) { return 0u; }
    if (width >= 64u) { return ~uint64_t{0u}; }
    return (uint64_t{1u} << width) - 1u;
}

[[nodiscard]] bool get_scalar_int_info(const Type *type, IntTypeInfo &info) noexcept {
    info = {};
    if (type == nullptr || !type->is_scalar()) { return false; }
    uint32_t width = 0u;
    bool is_signed = false;
    switch (type->tag()) {
        case Type::Tag::INT8:
            width = 8u;
            is_signed = true;
            break;
        case Type::Tag::UINT8:
            width = 8u;
            break;
        case Type::Tag::INT16:
            width = 16u;
            is_signed = true;
            break;
        case Type::Tag::UINT16:
            width = 16u;
            break;
        case Type::Tag::INT32:
            width = 32u;
            is_signed = true;
            break;
        case Type::Tag::UINT32:
            width = 32u;
            break;
        case Type::Tag::INT64:
            width = 64u;
            is_signed = true;
            break;
        case Type::Tag::UINT64:
            width = 64u;
            break;
        default: return false;
    }
    info.type = type;
    info.width = width;
    info.is_signed = is_signed;
    return true;
}

[[nodiscard]] bool decode_constant_bits(const Value *value,
                                        const IntTypeInfo &info,
                                        uint64_t &bits) noexcept {
    if (value == nullptr || !value->isa<Constant>() ||
        info.type == nullptr || value->type() != info.type) {
        return false;
    }
    auto *constant = static_cast<const Constant *>(value);
    auto *data = constant->data();
    if (data == nullptr) { return false; }
    uint64_t raw = 0u;
    switch (info.width) {
        case 8u: {
            uint8_t v = 0u;
            std::memcpy(&v, data, sizeof(v));
            raw = v;
            break;
        }
        case 16u: {
            uint16_t v = 0u;
            std::memcpy(&v, data, sizeof(v));
            raw = v;
            break;
        }
        case 32u: {
            uint32_t v = 0u;
            std::memcpy(&v, data, sizeof(v));
            raw = v;
            break;
        }
        case 64u: {
            uint64_t v = 0u;
            std::memcpy(&v, data, sizeof(v));
            raw = v;
            break;
        }
        default: return false;
    }
    bits = raw & mask_for_width(info.width);
    return true;
}

[[nodiscard]] bool decode_any_scalar_int_constant(const Value *value,
                                                  uint32_t &width,
                                                  uint64_t &bits) noexcept {
    if (value == nullptr || !value->isa<Constant>() ||
        value->type() == nullptr || !value->type()->is_scalar()) {
        return false;
    }
    IntTypeInfo info{};
    if (!get_scalar_int_info(value->type(), info)) { return false; }
    width = info.width;
    return decode_constant_bits(value, info, bits);
}

[[nodiscard]] Constant *create_int_constant(Module *module,
                                            const IntTypeInfo &info,
                                            uint64_t bits) noexcept {
    if (module == nullptr || info.type == nullptr) { return nullptr; }
    bits &= mask_for_width(info.width);
    switch (info.width) {
        case 8u: {
            uint8_t v = static_cast<uint8_t>(bits);
            return module->create_constant(info.type, &v);
        }
        case 16u: {
            uint16_t v = static_cast<uint16_t>(bits);
            return module->create_constant(info.type, &v);
        }
        case 32u: {
            uint32_t v = static_cast<uint32_t>(bits);
            return module->create_constant(info.type, &v);
        }
        case 64u: {
            uint64_t v = bits;
            return module->create_constant(info.type, &v);
        }
        default: return nullptr;
    }
}

struct PlanNode {
    enum class Kind : uint8_t {
        LEAF,
        CONST,
        ADD,
        SUB,
        MUL,
        SHL,
    };
    Kind kind{Kind::LEAF};
    const Type *type{nullptr};
    uint32_t lhs{kInvalidPlan};
    uint32_t rhs{kInvalidPlan};
    Value *leaf{nullptr};
    uint64_t bits{0u};
};

struct PlanArena {
    luisa::vector<PlanNode> nodes;

    [[nodiscard]] uint32_t add(PlanNode node) noexcept {
        nodes.emplace_back(node);
        return static_cast<uint32_t>(nodes.size() - 1u);
    }
    [[nodiscard]] uint32_t make_leaf(Value *value, const Type *type) noexcept {
        return add(PlanNode{.kind = PlanNode::Kind::LEAF,
                            .type = type,
                            .leaf = value});
    }
    [[nodiscard]] uint32_t make_const(const Type *type, uint64_t bits) noexcept {
        return add(PlanNode{.kind = PlanNode::Kind::CONST,
                            .type = type,
                            .bits = bits});
    }
    [[nodiscard]] uint32_t make_binary(PlanNode::Kind kind, const Type *type,
                                       uint32_t lhs, uint32_t rhs) noexcept {
        return add(PlanNode{.kind = kind,
                            .type = type,
                            .lhs = lhs,
                            .rhs = rhs});
    }
    [[nodiscard]] uint32_t make_shl(const Type *type, uint32_t lhs,
                                    uint64_t shift) noexcept {
        return add(PlanNode{.kind = PlanNode::Kind::SHL,
                            .type = type,
                            .lhs = lhs,
                            .bits = shift});
    }
    [[nodiscard]] bool is_leaf(uint32_t plan) const noexcept {
        return plan != kInvalidPlan &&
               nodes[plan].kind == PlanNode::Kind::LEAF;
    }
};

struct ExtractResult {
    uint32_t plan{kInvalidPlan};
    uint64_t offset{0u};
    bool changed{false};
};

[[nodiscard]] bool is_disjoint_or(const Value *a, const Value *b,
                                  const IntTypeInfo &info,
                                  uint64_t mask) noexcept {
    auto ka = compute_known_bits(a);
    auto kb = compute_known_bits(b);
    if (ka.bit_width != info.width || kb.bit_width != info.width ||
        ka.has_conflict() || kb.has_conflict()) {
        return false;
    }
    return ((ka.zero | kb.zero) & mask) == mask;
}

[[nodiscard]] ExtractResult extract_recursive(
    Value *value, const IntTypeInfo &info, uint64_t mask,
    uint32_t depth, PlanArena &arena) noexcept {
    auto make_leaf_result = [&](Value *v) noexcept -> ExtractResult {
        return ExtractResult{.plan = arena.make_leaf(v, info.type),
                             .offset = 0u,
                             .changed = false};
    };
    auto make_const_result = [&](uint64_t bits, bool changed) noexcept -> ExtractResult {
        return ExtractResult{.plan = kInvalidPlan,
                             .offset = bits & mask,
                             .changed = changed};
    };
    if (value == nullptr || value->type() != info.type) {
        return ExtractResult{};
    }
    uint64_t const_bits = 0u;
    if (decode_constant_bits(value, info, const_bits)) {
        return make_const_result(const_bits, false);
    }
    if (depth >= kMaxExtractDepth || !value->isa<ArithmeticInst>()) {
        // Casts and non-arithmetic values are opaque leaves: distributing
        // offsets across a cast would be unsound without wrap proofs.
        return make_leaf_result(value);
    }
    auto *inst = static_cast<ArithmeticInst *>(value);
    if (!inst->is_linked() || inst->type() != info.type ||
        inst->operand_count() != 2u || !inst->metadata_list().empty()) {
        return make_leaf_result(value);
    }
    auto *op0 = inst->operand(0u);
    auto *op1 = inst->operand(1u);
    if (op0 == nullptr || op1 == nullptr) { return make_leaf_result(value); }

    auto op = inst->op();
    if (op == ArithmeticOp::BINARY_ADD || op == ArithmeticOp::BINARY_BIT_OR) {
        if (op0->type() != info.type || op1->type() != info.type) {
            return make_leaf_result(value);
        }
        auto from_or = op == ArithmeticOp::BINARY_BIT_OR;
        if (from_or && !is_disjoint_or(op0, op1, info, mask)) {
            return make_leaf_result(value);
        }
        auto ra = extract_recursive(op0, info, mask, depth + 1u, arena);
        auto rb = extract_recursive(op1, info, mask, depth + 1u, arena);
        auto a_pure = ra.plan == kInvalidPlan;
        auto b_pure = rb.plan == kInvalidPlan;
        if (a_pure && b_pure) {
            return make_const_result((ra.offset + rb.offset) & mask, true);
        }
        if (a_pure || b_pure) {
            auto c = a_pure ? ra.offset : rb.offset;
            auto &other = a_pure ? rb : ra;
            auto other_is_leaf = other.offset == 0u && !other.changed &&
                                 arena.is_leaf(other.plan);
            bool changed = false;
            if (other_is_leaf) {
                if (c == 0u) {
                    changed = true;
                } else if (from_or) {
                    // Convert disjoint OR into canonical ADD.
                    changed = true;
                } else {
                    changed = false;
                }
            } else {
                changed = true;
            }
            return ExtractResult{.plan = other.plan,
                                 .offset = (c + other.offset) & mask,
                                 .changed = changed};
        }
        if (ra.offset == 0u && !ra.changed &&
            rb.offset == 0u && !rb.changed) {
            // No constant offset inside either side: keep the expression as
            // an opaque leaf (also avoids churning plain disjoint ORs).
            return make_leaf_result(value);
        }
        auto plan = arena.make_binary(PlanNode::Kind::ADD, info.type,
                                      ra.plan, rb.plan);
        return ExtractResult{.plan = plan,
                             .offset = (ra.offset + rb.offset) & mask,
                             .changed = true};
    }

    if (op == ArithmeticOp::BINARY_SUB) {
        if (op0->type() != info.type || op1->type() != info.type) {
            return make_leaf_result(value);
        }
        auto ra = extract_recursive(op0, info, mask, depth + 1u, arena);
        auto rb = extract_recursive(op1, info, mask, depth + 1u, arena);
        auto a_pure = ra.plan == kInvalidPlan;
        auto b_pure = rb.plan == kInvalidPlan;
        if (a_pure && b_pure) {
            return make_const_result((ra.offset - rb.offset) & mask, true);
        }
        if (b_pure) {
            return ExtractResult{.plan = ra.plan,
                                 .offset = (ra.offset - rb.offset) & mask,
                                 .changed = true};
        }
        if (a_pure) {
            // c - (var + off) is not decomposed without negating the base.
            return make_leaf_result(value);
        }
        if (ra.offset == 0u && !ra.changed &&
            rb.offset == 0u && !rb.changed) {
            return make_leaf_result(value);
        }
        auto plan = arena.make_binary(PlanNode::Kind::SUB, info.type,
                                      ra.plan, rb.plan);
        return ExtractResult{.plan = plan,
                             .offset = (ra.offset - rb.offset) & mask,
                             .changed = true};
    }

    if (op == ArithmeticOp::BINARY_MUL) {
        if (op0->type() != info.type || op1->type() != info.type) {
            return make_leaf_result(value);
        }
        auto ra = extract_recursive(op0, info, mask, depth + 1u, arena);
        auto rb = extract_recursive(op1, info, mask, depth + 1u, arena);
        auto a_pure = ra.plan == kInvalidPlan;
        auto b_pure = rb.plan == kInvalidPlan;
        if (a_pure && b_pure) {
            return make_const_result((ra.offset * rb.offset) & mask, true);
        }
        if (!a_pure && !b_pure) {
            return make_leaf_result(value);
        }
        auto scale = a_pure ? ra.offset : rb.offset;
        auto &var_side = a_pure ? rb : ra;
        if (scale == 0u) {
            return make_const_result(0u, true);
        }
        if (var_side.offset == 0u && !var_side.changed &&
            arena.is_leaf(var_side.plan)) {
            // Nothing extracted from the variable side; keep the multiply.
            return make_leaf_result(value);
        }
        if (scale == 1u) {
            return ExtractResult{.plan = var_side.plan,
                                 .offset = var_side.offset,
                                 .changed = true};
        }
        auto const_plan = arena.make_const(info.type, scale);
        auto mul_plan = arena.make_binary(PlanNode::Kind::MUL, info.type,
                                          const_plan, var_side.plan);
        return ExtractResult{.plan = mul_plan,
                             .offset = (var_side.offset * scale) & mask,
                             .changed = true};
    }

    if (op == ArithmeticOp::BINARY_SHIFT_LEFT) {
        if (op0->type() != info.type) { return make_leaf_result(value); }
        uint32_t shift_width = 0u;
        uint64_t shift_bits = 0u;
        if (!decode_any_scalar_int_constant(op1, shift_width, shift_bits) ||
            shift_bits >= info.width || shift_bits >= 64u) {
            return make_leaf_result(value);
        }
        auto shift = static_cast<uint32_t>(shift_bits);
        auto ra = extract_recursive(op0, info, mask, depth + 1u, arena);
        if (ra.plan == kInvalidPlan) {
            return make_const_result((ra.offset << shift) & mask, true);
        }
        if (ra.offset == 0u && !ra.changed && arena.is_leaf(ra.plan)) {
            return make_leaf_result(value);
        }
        if (shift == 0u) {
            return ExtractResult{.plan = ra.plan,
                                 .offset = ra.offset,
                                 .changed = true};
        }
        auto plan = arena.make_shl(info.type, ra.plan, shift);
        return ExtractResult{.plan = plan,
                             .offset = (ra.offset << shift) & mask,
                             .changed = true};
    }

    return make_leaf_result(value);
}

struct Materializer {
    Module *module{nullptr};
    const IntTypeInfo &info;
    PlanArena &arena;
    XIRBuilder &builder;

    [[nodiscard]] Value *materialize(uint32_t plan_id) noexcept {
        if (plan_id == kInvalidPlan || plan_id >= arena.nodes.size()) {
            return nullptr;
        }
        auto &node = arena.nodes[plan_id];
        switch (node.kind) {
            case PlanNode::Kind::LEAF: return node.leaf;
            case PlanNode::Kind::CONST:
                return create_int_constant(module, info, node.bits);
            case PlanNode::Kind::ADD:
            case PlanNode::Kind::SUB:
            case PlanNode::Kind::MUL: {
                auto *lhs = materialize(node.lhs);
                auto *rhs = materialize(node.rhs);
                if (lhs == nullptr || rhs == nullptr) { return nullptr; }
                auto arith_op = node.kind == PlanNode::Kind::ADD ?
                                    ArithmeticOp::BINARY_ADD :
                                node.kind == PlanNode::Kind::SUB ?
                                    ArithmeticOp::BINARY_SUB :
                                    ArithmeticOp::BINARY_MUL;
                return builder.call(info.type, arith_op, {lhs, rhs});
            }
            case PlanNode::Kind::SHL: {
                auto *lhs = materialize(node.lhs);
                if (lhs == nullptr) { return nullptr; }
                auto *amount = create_int_constant(module, info, node.bits);
                if (amount == nullptr) { return nullptr; }
                return builder.call(info.type, ArithmeticOp::BINARY_SHIFT_LEFT,
                                    {lhs, amount});
            }
        }
        return nullptr;
    }
};

void cleanup_dead_arithmetic(luisa::vector<Value *> &worklist) noexcept {
    // Track erased raw pointers so duplicate worklist entries are never
    // dereferenced after `remove_self()` destroys the instruction.
    luisa::unordered_set<const Value *> erased;
    while (!worklist.empty()) {
        auto *value = worklist.back();
        worklist.pop_back();
        if (value == nullptr || erased.contains(value)) { continue; }
        if (!value->isa<Instruction>()) { continue; }
        auto *inst = static_cast<Instruction *>(value);
        if (!inst->is_linked() || !inst->isa<ArithmeticInst>() ||
            !inst->metadata_list().empty() || !inst->use_list().empty() ||
            !get_memory_info(inst).is_removable_if_unused()) {
            continue;
        }
        luisa::vector<Value *> operands;
        operands.reserve(inst->operand_count());
        for (size_t i = 0u; i < inst->operand_count(); ++i) {
            if (auto *operand = inst->operand(i);
                operand != nullptr && !erased.contains(operand)) {
                operands.emplace_back(operand);
            }
        }
        erased.emplace(inst);
        static_cast<void>(inst->remove_self());
        for (auto *operand : operands) {
            if (operand != nullptr && !erased.contains(operand) &&
                operand->isa<Instruction>()) {
                worklist.emplace_back(operand);
            }
        }
    }
}

[[nodiscard]] bool try_rewrite_operand(
    Instruction *user, size_t operand_index, Module *module,
    XIRBuilder &builder, luisa::vector<Value *> &dead_worklist) noexcept {
    if (user == nullptr || !user->is_linked() ||
        operand_index >= user->operand_count()) {
        return false;
    }
    auto *old_value = user->operand(operand_index);
    if (old_value == nullptr) { return false; }
    IntTypeInfo info{};
    if (!get_scalar_int_info(old_value->type(), info)) { return false; }
    auto mask = mask_for_width(info.width);
    PlanArena arena;
    auto result = extract_recursive(old_value, info, mask, 0u, arena);
    if (!result.changed) { return false; }

    auto anchor = user->prev();
    if (anchor == nullptr) { return false; }
    builder.set_insertion_point(anchor);
    Materializer materializer{.module = module,
                              .info = info,
                              .arena = arena,
                              .builder = builder};
    Value *base_value = nullptr;
    if (result.plan != kInvalidPlan) {
        base_value = materializer.materialize(result.plan);
        if (base_value == nullptr) { return false; }
    }
    Value *replacement = nullptr;
    if (base_value == nullptr) {
        replacement = create_int_constant(module, info, result.offset);
    } else if (result.offset == 0u) {
        replacement = base_value;
    } else {
        auto *offset_const = create_int_constant(module, info, result.offset);
        if (offset_const == nullptr) { return false; }
        replacement = builder.call(info.type, ArithmeticOp::BINARY_ADD,
                                   {base_value, offset_const});
    }
    if (replacement == nullptr || replacement == old_value) { return false; }
    user->set_operand(operand_index, replacement);
    if (old_value->isa<Instruction>()) {
        dead_worklist.emplace_back(old_value);
    }
    return true;
}

[[nodiscard]] bool resource_read_index_operand(ResourceReadOp op,
                                               size_t &operand_index) noexcept {
    switch (op) {
        case ResourceReadOp::BUFFER_READ:
        case ResourceReadOp::BUFFER_VOLATILE_READ:
        case ResourceReadOp::BYTE_BUFFER_READ:
        case ResourceReadOp::BYTE_BUFFER_VOLATILE_READ:
            operand_index = 1u;
            return true;
        case ResourceReadOp::BINDLESS_BUFFER_READ:
        case ResourceReadOp::BINDLESS_BYTE_BUFFER_READ:
            operand_index = 2u;
            return true;
        case ResourceReadOp::DEVICE_ADDRESS_READ:
            operand_index = 0u;
            return true;
        default: return false;
    }
}

[[nodiscard]] bool resource_write_index_operand(ResourceWriteOp op,
                                                size_t &operand_index) noexcept {
    switch (op) {
        case ResourceWriteOp::BUFFER_WRITE:
        case ResourceWriteOp::BUFFER_VOLATILE_WRITE:
        case ResourceWriteOp::BYTE_BUFFER_WRITE:
        case ResourceWriteOp::BYTE_BUFFER_VOLATILE_WRITE:
            operand_index = 1u;
            return true;
        case ResourceWriteOp::BINDLESS_BUFFER_WRITE:
        case ResourceWriteOp::BINDLESS_BYTE_BUFFER_WRITE:
            operand_index = 2u;
            return true;
        case ResourceWriteOp::DEVICE_ADDRESS_WRITE:
            operand_index = 0u;
            return true;
        default: return false;
    }
}

[[nodiscard]] const Type *advance_sequential_aggregate(const Type *current) noexcept {
    if (current == nullptr) { return nullptr; }
    switch (current->tag()) {
        case Type::Tag::ARRAY:
        case Type::Tag::VECTOR:
        case Type::Tag::COOPERATIVE_VECTOR: return current->element();
        case Type::Tag::MATRIX:
            return Type::vector(current->element(), current->dimension());
        default: return nullptr;
    }
}

[[nodiscard]] const Type *advance_struct_aggregate(const Type *current,
                                                   const Value *index) noexcept {
    if (current == nullptr || !current->is_structure()) { return nullptr; }
    uint64_t member_index = 0u;
    if (!try_decode_constant_nonnegative_integer(index, member_index) ||
        member_index >= current->members().size()) {
        return nullptr;
    }
    return current->members()[member_index];
}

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

void process_function(Function *function, SeparateConstOffsetFromGEPInfo &info) noexcept {
    if (function == nullptr || !function->is_definition()) { return; }
    auto *definition = function->definition();
    if (definition == nullptr || definition->body_block() == nullptr) { return; }
    if (contains_coro_control_flow(definition)) { return; }
    auto *module = definition->parent_module();
    if (module == nullptr) { return; }
    XIRBuilder builder;
    luisa::vector<Value *> dead_worklist;

    luisa::vector<BasicBlock *> blocks;
    definition->traverse_basic_blocks([&](BasicBlock *block) noexcept {
        blocks.emplace_back(block);
    });

    for (auto *block : blocks) {
        luisa::vector<Instruction *> instructions;
        for (auto *inst : block->instructions()) {
            instructions.emplace_back(inst);
        }
        for (auto *inst : instructions) {
            if (inst == nullptr || !inst->is_linked()) {
                continue;
            }
            if (inst->isa<ResourceReadInst>()) {
                auto *read = static_cast<ResourceReadInst *>(inst);
                size_t index_operand = 0u;
                if (resource_read_index_operand(read->op(), index_operand) &&
                    try_rewrite_operand(read, index_operand, module, builder,
                                        dead_worklist)) {
                    ++info.separated_index_count;
                }
            } else if (inst->isa<ResourceWriteInst>()) {
                auto *write = static_cast<ResourceWriteInst *>(inst);
                size_t index_operand = 0u;
                if (resource_write_index_operand(write->op(), index_operand) &&
                    try_rewrite_operand(write, index_operand, module, builder,
                                        dead_worklist)) {
                    ++info.separated_index_count;
                }
            } else if (inst->isa<AtomicInst>()) {
                auto *atomic = static_cast<AtomicInst *>(inst);
                auto *base = atomic->base();
                const Type *current = base == nullptr ? nullptr : base->type();
                if (current == nullptr) { continue; }
                auto index_count = atomic->index_count();
                for (size_t i = 0u; i < index_count && current != nullptr; ++i) {
                    auto operand_index = 1u + i;
                    if (operand_index >= atomic->operand_count()) { break; }
                    auto *index_value = atomic->operand(operand_index);
                    switch (current->tag()) {
                        case Type::Tag::BUFFER:
                        case Type::Tag::ARRAY:
                        case Type::Tag::VECTOR:
                        case Type::Tag::MATRIX:
                        case Type::Tag::COOPERATIVE_VECTOR: {
                            if (try_rewrite_operand(atomic, operand_index, module,
                                                    builder, dead_worklist)) {
                                ++info.separated_index_count;
                            }
                            current = current->tag() == Type::Tag::BUFFER ?
                                          current->element() :
                                          advance_sequential_aggregate(current);
                            break;
                        }
                        case Type::Tag::STRUCTURE:
                            current = advance_struct_aggregate(current, index_value);
                            break;
                        default: current = nullptr; break;
                    }
                }
            } else if (inst->isa<GEPInst>()) {
                // Respect trace_gep annotated-GEP boundaries.
                if (!inst->metadata_list().empty()) { continue; }
                auto *gep = static_cast<GEPInst *>(inst);
                auto *base = gep->base();
                const Type *current = base == nullptr ? nullptr : base->type();
                auto gep_changed = false;
                for (size_t i = 0u; i < gep->index_count() && current != nullptr; ++i) {
                    auto *index_value = gep->index(i);
                    switch (current->tag()) {
                        case Type::Tag::ARRAY:
                        case Type::Tag::VECTOR:
                        case Type::Tag::MATRIX:
                        case Type::Tag::COOPERATIVE_VECTOR: {
                            if (try_rewrite_operand(gep,
                                                    GEPInst::operand_index_index_offset + i,
                                                    module, builder, dead_worklist)) {
                                ++info.separated_index_count;
                                gep_changed = true;
                            }
                            current = advance_sequential_aggregate(current);
                            break;
                        }
                        case Type::Tag::STRUCTURE:
                            // Struct field indices must stay constant.
                            current = advance_struct_aggregate(current, index_value);
                            break;
                        default: current = nullptr; break;
                    }
                }
                if (gep_changed) { ++info.separated_gep_count; }
            }
        }
    }
    cleanup_dead_arithmetic(dead_worklist);
}

}// namespace separate_const_offset_detail

SeparateConstOffsetFromGEPInfo separate_const_offset_from_gep_pass_run_on_function(
    Function *function) noexcept {
    SeparateConstOffsetFromGEPInfo info;
    separate_const_offset_detail::process_function(function, info);
    return info;
}

SeparateConstOffsetFromGEPInfo separate_const_offset_from_gep_pass_run_on_module(
    Module *module, PassReport *report) noexcept {
    SeparateConstOffsetFromGEPInfo total;
    if (module != nullptr) {
        for (auto *function : module->function_list()) {
            auto info = separate_const_offset_from_gep_pass_run_on_function(function);
            total.separated_index_count += info.separated_index_count;
            total.separated_gep_count += info.separated_gep_count;
        }
    }
    if (report != nullptr) {
        report->set("separated_index", total.separated_index_count);
        report->set("separated_gep", total.separated_gep_count);
    }
    return total;
}

}// namespace luisa::compute::xir
