#include <luisa/xir/passes/loop_idiom.h>

#include <luisa/ast/type.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/clock.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/undefined.h>

#include <limits>
#include <utility>

#include "helpers.h"
#include "natural_loop.h"

namespace luisa::compute::xir {

namespace loop_idiom_detail {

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
    return type != nullptr &&
           (type->is_int32() || type->is_uint32() ||
            type->is_int64() || type->is_uint64());
}

[[nodiscard]] bool is_unsigned_integer_type(const Type *type) noexcept {
    return type != nullptr && (type->is_uint32() || type->is_uint64());
}

[[nodiscard]] bool is_signed_integer_type(const Type *type) noexcept {
    return type != nullptr && (type->is_int32() || type->is_int64());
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

[[nodiscard]] bool constant_is_small_int(
    const Value *value, const Type *type, uint64_t expected) noexcept {
    if (value == nullptr || type == nullptr || !value->isa<Constant>()) {
        return false;
    }
    auto *constant = static_cast<const Constant *>(value);
    if (constant->type() != type) { return false; }
    uint64_t bits = 0u;
    if (!decode_constant_bits(value, bits)) { return false; }
    return bits == expected;
}

[[nodiscard]] Value *strip_boolean_not(Value *value, bool &negated) noexcept {
    negated = false;
    auto *current = value;
    for (auto depth = 0u; depth < 8u; depth++) {
        if (current == nullptr || !current->isa<ArithmeticInst>()) {
            return current;
        }
        auto *arith = static_cast<ArithmeticInst *>(current);
        if (arith->op() != ArithmeticOp::UNARY_BIT_NOT ||
            arith->operand_count() != 1u || arith->type() == nullptr ||
            !arith->type()->is_bool()) {
            return current;
        }
        auto *operand = arith->operand(0u);
        if (operand == nullptr || operand->type() == nullptr ||
            !operand->type()->is_bool()) {
            return current;
        }
        current = operand;
        negated = !negated;
    }
    return current;
}

[[nodiscard]] luisa::vector<BasicBlock *> block_predecessors(
    BasicBlock *block) noexcept {
    luisa::vector<BasicBlock *> predecessors;
    if (block == nullptr) { return predecessors; }
    block->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
        predecessors.emplace_back(pred);
    });
    return predecessors;
}

void erase_blocks(luisa::span<BasicBlock *const> blocks) noexcept {
    // Detach every instruction from every removed block before releasing any of
    // them so cyclic loop PHI use-def edges stay valid while unlinking.
    luisa::vector<ManagedPtr<Instruction>> dead_instructions;
    for (auto *block : blocks) {
        if (block == nullptr) { continue; }
        while (!block->instructions().empty()) {
            auto *back = block->instructions().back();
            dead_instructions.emplace_back(back->remove_self());
        }
    }
    luisa::vector<ManagedPtr<BasicBlock>> dead_blocks;
    dead_blocks.reserve(blocks.size());
    for (auto *block : blocks) {
        if (block != nullptr) {
            dead_blocks.emplace_back(block->remove_self());
        }
    }
}

class IdiomCloneValueResolver final : public InstructionCloneValueResolver {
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

// ---------------------------------------------------------------------------
// Loop region matching
// ---------------------------------------------------------------------------

struct LoopRegion {
    NaturalLoop loop;
    BasicBlock *preheader{nullptr};
    BasicBlock *header{nullptr};
    BasicBlock *latch{nullptr};
    BasicBlock *exit_source{nullptr};
    BasicBlock *exit_block{nullptr};
    luisa::vector<BasicBlock *> blocks;
};

[[nodiscard]] bool region_contains_block(
    const LoopRegion &region, const BasicBlock *block) noexcept {
    if (block == nullptr) { return false; }
    for (auto *candidate : region.blocks) {
        if (candidate == block) { return true; }
    }
    return false;
}

[[nodiscard]] bool is_loop_defined_value(
    const LoopRegion &region, const Value *value) noexcept {
    if (value == nullptr || !value->isa<Instruction>()) { return false; }
    auto *inst = const_cast<Instruction *>(
        static_cast<const Instruction *>(value));
    return region_contains_block(region, inst->parent_block());
}

[[nodiscard]] bool is_pure_loop_instruction(
    Instruction *inst) noexcept {
    if (inst == nullptr) { return false; }
    if (inst->isa<PhiInst>()) { return true; }
    if (inst->is_terminator()) {
        return inst->isa<BranchInst>() ||
               inst->isa<ConditionalBranchInst>();
    }
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::ALLOCA:
        case DerivedInstructionTag::LOAD:
        case DerivedInstructionTag::STORE:
        case DerivedInstructionTag::ATOMIC:
        case DerivedInstructionTag::THREAD_GROUP:
        case DerivedInstructionTag::RESOURCE_READ:
        case DerivedInstructionTag::RESOURCE_WRITE:
        case DerivedInstructionTag::RESOURCE_QUERY:
        case DerivedInstructionTag::RAY_QUERY_LOOP:
        case DerivedInstructionTag::RAY_QUERY_DISPATCH:
        case DerivedInstructionTag::RAY_QUERY_OBJECT_READ:
        case DerivedInstructionTag::RAY_QUERY_OBJECT_WRITE:
        case DerivedInstructionTag::RAY_QUERY_PIPELINE:
        case DerivedInstructionTag::AUTODIFF_SCOPE:
        case DerivedInstructionTag::AUTODIFF_INTRINSIC:
        case DerivedInstructionTag::CALL:
        case DerivedInstructionTag::PRINT:
        case DerivedInstructionTag::CLOCK:
        case DerivedInstructionTag::DEBUG_BREAK:
        case DerivedInstructionTag::ASSERT:
        case DerivedInstructionTag::OUTLINE:
        case DerivedInstructionTag::CORO_SUSPEND:
        case DerivedInstructionTag::CORO_RESUME:
        case DerivedInstructionTag::CORO_TERMINATE: return false;
        default: break;
    }
    auto memory = get_memory_info(inst);
    return memory.is_pure() && !inst->isa<ClockInst>();
}

[[nodiscard]] bool loop_blocks_are_pure(const LoopRegion &region) noexcept {
    for (auto *block : region.blocks) {
        if (block == nullptr || !block->is_terminated()) { return false; }
        for (auto *inst : block->instructions()) {
            if (!is_pure_loop_instruction(inst)) { return false; }
        }
    }
    return true;
}

[[nodiscard]] bool match_loop_region(
    const NaturalLoop &loop, LoopRegion &region) noexcept {
    region = {};
    if (loop.header == nullptr || loop.preheader == nullptr ||
        loop.latches.size() != 1u || loop.exit_edges.size() != 1u ||
        loop.exit_blocks.size() != 1u) {
        return false;
    }
    auto *header = loop.header;
    auto *preheader = loop.preheader;
    auto *latch = loop.latches.front();
    if (header == nullptr || preheader == nullptr || latch == nullptr ||
        !header->is_terminated() || !preheader->is_terminated() ||
        !latch->is_terminated()) {
        return false;
    }
    auto *preheader_term = preheader->terminator();
    if (!preheader_term->isa<BranchInst>() ||
        static_cast<BranchInst *>(preheader_term)->target_block() != header) {
        return false;
    }
    auto exit_edge = loop.exit_edges.front();
    if (exit_edge.first == nullptr || exit_edge.second == nullptr ||
        exit_edge.second != loop.exit_blocks.front()) {
        return false;
    }
    auto *exit_block = exit_edge.second;
    if (loop.contains(exit_block) || exit_block == preheader) { return false; }
    auto exit_preds = block_predecessors(exit_block);
    if (exit_preds.size() != 1u || exit_preds.front() != exit_edge.first) {
        return false; // Require a dedicated exit block.
    }
    region.loop = loop;
    region.preheader = preheader;
    region.header = header;
    region.latch = latch;
    region.exit_source = exit_edge.first;
    region.exit_block = exit_block;
    region.blocks.emplace_back(header);
    for (auto *block : loop.body_blocks) {
        if (block == nullptr || block == preheader || block == exit_block) {
            return false;
        }
        region.blocks.emplace_back(block);
    }
    return true;
}

[[nodiscard]] bool has_nested_loop(
    const LoopRegion &region,
    const luisa::vector<NaturalLoop> &all_loops) noexcept {
    for (auto &&other : all_loops) {
        if (other.header == region.header) { continue; }
        if (region_contains_block(region, other.header)) { return true; }
    }
    return false;
}

[[nodiscard]] bool has_phi_in_non_header_blocks(
    const LoopRegion &region) noexcept {
    for (auto *block : region.blocks) {
        if (block == region.header) { continue; }
        for (auto *inst : block->instructions()) {
            if (inst->isa<PhiInst>()) { return true; }
            if (!inst->isa<PhiInst>()) { break; }
        }
    }
    return false;
}

void collect_header_phis(
    BasicBlock *header, luisa::vector<PhiInst *> &phis) noexcept {
    phis.clear();
    if (header == nullptr) { return; }
    for (auto *inst : header->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        phis.emplace_back(static_cast<PhiInst *>(inst));
    }
}

// Matches a branch whose continuation arm is taken exactly when `tested`
// compares not-equal to zero (or the equivalent equal-with-inverted-arm).
[[nodiscard]] bool match_continue_when_ne_zero(
    ConditionalBranchInst *branch, Value *tested,
    BasicBlock *continue_target) noexcept {
    if (branch == nullptr || tested == nullptr ||
        continue_target == nullptr) {
        return false;
    }
    auto *true_target = branch->true_block();
    auto *false_target = branch->false_block();
    if (true_target == nullptr || false_target == nullptr ||
        (true_target != continue_target && false_target != continue_target)) {
        return false;
    }
    bool negated = false;
    auto *condition = strip_boolean_not(branch->condition(), negated);
    if (condition == nullptr || !condition->isa<ArithmeticInst>()) {
        return false;
    }
    auto *cmp = static_cast<ArithmeticInst *>(condition);
    if (cmp->operand_count() != 2u) { return false; }
    if (cmp->op() != ArithmeticOp::BINARY_NOT_EQUAL &&
        cmp->op() != ArithmeticOp::BINARY_EQUAL) {
        return false;
    }
    auto *lhs = cmp->operand(0u);
    auto *rhs = cmp->operand(1u);
    if (lhs == nullptr || rhs == nullptr) { return false; }
    auto *tested_type = tested->type();
    if (tested_type == nullptr) { return false; }
    auto *zero = static_cast<Value *>(nullptr);
    if (lhs == tested && rhs->isa<Constant>() &&
        constant_is_zero(rhs, tested_type)) {
        zero = rhs;
    } else if (rhs == tested && lhs->isa<Constant>() &&
               constant_is_zero(lhs, tested_type)) {
        zero = lhs;
    }
    if (zero == nullptr) { return false; }
    auto continue_on_true = true_target == continue_target;
    auto effective = continue_on_true ^ negated ^
                     (cmp->op() == ArithmeticOp::BINARY_EQUAL);
    return effective;
}

// ---------------------------------------------------------------------------
// Collapse support
// ---------------------------------------------------------------------------

struct ExitPhiUpdate {
    PhiInst *phi{nullptr};
    size_t incoming_index{0u};
    Value *old_value{nullptr};
};

struct DirectUseUpdate {
    Use *use{nullptr};
    Value *replacement{nullptr};
};

[[nodiscard]] bool validate_collapse_live_outs(
    const LoopRegion &region,
    const luisa::vector<Value *> &replaceable,
    luisa::vector<ExitPhiUpdate> &exit_updates,
    luisa::vector<DirectUseUpdate> &direct_updates) noexcept {
    auto is_replaceable = [&](const Value *value) noexcept {
        for (auto *candidate : replaceable) {
            if (candidate == value) { return true; }
        }
        return false;
    };
    exit_updates.clear();
    direct_updates.clear();
    if (region.exit_block == nullptr || region.exit_source == nullptr) {
        return false;
    }
    // Exit PHIs must all take the unique exit-source edge.
    for (auto *inst : region.exit_block->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(inst);
        if (phi->incoming_count() != 1u) { return false; }
        auto incoming = phi->incoming(0u);
        if (incoming.block != region.exit_source) { return false; }
        if (is_loop_defined_value(region, incoming.value) &&
            !is_replaceable(incoming.value)) {
            return false;
        }
        exit_updates.emplace_back(ExitPhiUpdate{
            .phi = phi,
            .incoming_index = 0u,
            .old_value = incoming.value});
    }
    // Every other use of a loop-defined value must be replaceable and must not
    // live on the exit-source edge (already handled above).
    for (auto *block : region.blocks) {
        for (auto *inst : block->instructions()) {
            if (inst == nullptr || inst->use_list().empty()) { continue; }
            for (auto *use : inst->use_list()) {
                auto *user = use == nullptr ? nullptr : use->user();
                if (user == nullptr || !user->isa<Instruction>()) {
                    return false;
                }
                auto *user_inst = static_cast<Instruction *>(user);
                auto *user_block = user_inst->parent_block();
                if (user_block != nullptr &&
                    region_contains_block(region, user_block)) {
                    continue;
                }
                if (user_inst->isa<PhiInst>() &&
                    user_block == region.exit_block) {
                    // Handled in the exit-PHI sweep above.
                    continue;
                }
                if (!is_replaceable(inst)) { return false; }
                direct_updates.emplace_back(
                    DirectUseUpdate{.use = use, .replacement = nullptr});
            }
        }
    }
    return true;
}

void apply_collapse(
    const LoopRegion &region,
    const luisa::unordered_map<const Value *, Value *> &replacements,
    luisa::vector<ExitPhiUpdate> &exit_updates,
    luisa::vector<DirectUseUpdate> &direct_updates) noexcept {
    auto mapped = [&](Value *value) noexcept -> Value * {
        if (auto iter = replacements.find(value);
            iter != replacements.end()) {
            return iter->second;
        }
        return value;
    };
    // Rewire exit PHIs onto the preheader edge with the replacement values.
    for (auto &&update : exit_updates) {
        auto *new_value = mapped(update.old_value);
        update.phi->set_incoming(update.incoming_index, new_value,
                                 region.preheader);
    }
    // Retarget the preheader branch to the exit block.
    auto *preheader_term = region.preheader->terminator();
    LUISA_ASSERT(preheader_term != nullptr &&
                     preheader_term->isa<BranchInst>(),
                 "Loop idiom collapse expects a preheader branch.");
    static_cast<BranchInst *>(preheader_term)
        ->set_target_block(region.exit_block);
    // Replace direct outside uses.
    for (auto *block : region.blocks) {
        for (auto *inst : block->instructions()) {
            if (inst == nullptr || inst->use_list().empty()) { continue; }
            luisa::vector<Use *> uses;
            for (auto *use : inst->use_list()) { uses.emplace_back(use); }
            for (auto *use : uses) {
                auto *user = use == nullptr ? nullptr : use->user();
                if (user == nullptr || !user->isa<Instruction>()) {
                    continue;
                }
                auto *user_block =
                    static_cast<Instruction *>(user)->parent_block();
                if (user_block != nullptr &&
                    region_contains_block(region, user_block)) {
                    continue;
                }
                if (static_cast<Instruction *>(user)->isa<PhiInst>() &&
                    user_block == region.exit_block) {
                    continue;
                }
                if (auto iter = replacements.find(inst);
                    iter != replacements.end()) {
                    User::set_operand_use_value(use, iter->second);
                }
            }
        }
    }
    // Erase the dead loop blocks.
    erase_blocks(region.blocks);
}

// ---------------------------------------------------------------------------
// Bit-scan helpers
// ---------------------------------------------------------------------------

[[nodiscard]] Value *emit_bitcast_u32(
    XIRBuilder &builder, Value *value, const Type *value_type) noexcept {
    if (value_type->is_uint32()) { return value; }
    if (value_type->is_int32()) {
        return builder.cast_(Type::of<uint32_t>(),
                             CastOp::BITWISE_CAST, value);
    }
    return nullptr;
}

[[nodiscard]] Value *emit_bitcast_u64(
    XIRBuilder &builder, Value *value, const Type *value_type) noexcept {
    if (value_type->is_uint64()) { return value; }
    if (value_type->is_int64()) {
        return builder.cast_(Type::of<uint64_t>(),
                             CastOp::BITWISE_CAST, value);
    }
    return nullptr;
}

[[nodiscard]] Value *emit_popcount_u32_value(
    XIRBuilder &builder, Module *module, Value *x,
    const Type *x_type) noexcept {
    auto *u32 = Type::of<uint32_t>();
    if (x_type->is_uint32() || x_type->is_int32()) {
        auto *xb = emit_bitcast_u32(builder, x, x_type);
        if (xb == nullptr) { return nullptr; }
        return builder.call(u32, ArithmeticOp::POPCOUNT, {xb});
    }
    if (x_type->is_uint64() || x_type->is_int64()) {
        auto *xb = emit_bitcast_u64(builder, x, x_type);
        if (xb == nullptr) { return nullptr; }
        auto *shift_amount = create_constant_bits(module, xb->type(), 32u);
        if (shift_amount == nullptr) { return nullptr; }
        auto *hi64 = builder.call(xb->type(), ArithmeticOp::BINARY_SHIFT_RIGHT,
                                  {xb, shift_amount});
        auto *lo = builder.cast_(u32, CastOp::STATIC_CAST, xb);
        auto *hi = builder.cast_(u32, CastOp::STATIC_CAST, hi64);
        auto *pop_lo = builder.call(u32, ArithmeticOp::POPCOUNT, {lo});
        auto *pop_hi = builder.call(u32, ArithmeticOp::POPCOUNT, {hi});
        return builder.call(u32, ArithmeticOp::BINARY_ADD, {pop_lo, pop_hi});
    }
    return nullptr;
}

[[nodiscard]] Value *emit_ctz_u32_value(
    XIRBuilder &builder, Module *module, Value *x,
    const Type *x_type) noexcept {
    auto *u32 = Type::of<uint32_t>();
    auto *zero_u32 = module->create_constant_zero(u32);
    if (zero_u32 == nullptr) { return nullptr; }
    if (x_type->is_uint32()) {
        auto *ctz = builder.call(u32, ArithmeticOp::CTZ, {x});
        auto *is_zero = builder.call(Type::of<bool>(),
                                     ArithmeticOp::BINARY_EQUAL,
                                     {x, zero_u32});
        // SELECT(false_val, true_val, cond)
        return builder.call(u32, ArithmeticOp::SELECT,
                            {ctz, zero_u32, is_zero});
    }
    if (x_type->is_uint64()) {
        auto *shift_amount = create_constant_bits(module, x_type, 32u);
        auto *zero_u64 = module->create_constant_zero(x_type);
        if (shift_amount == nullptr || zero_u64 == nullptr) {
            return nullptr;
        }
        auto *lo = builder.cast_(u32, CastOp::STATIC_CAST, x);
        auto *hi64 = builder.call(x_type, ArithmeticOp::BINARY_SHIFT_RIGHT,
                                  {x, shift_amount});
        auto *hi = builder.cast_(u32, CastOp::STATIC_CAST, hi64);
        auto *ctz_lo = builder.call(u32, ArithmeticOp::CTZ, {lo});
        auto *ctz_hi = builder.call(u32, ArithmeticOp::CTZ, {hi});
        auto *thirty_two = create_constant_bits(module, u32, 32u);
        if (thirty_two == nullptr) { return nullptr; }
        auto *hi_offset = builder.call(u32, ArithmeticOp::BINARY_ADD,
                                       {ctz_hi, thirty_two});
        auto *lo_is_zero = builder.call(Type::of<bool>(),
                                        ArithmeticOp::BINARY_EQUAL,
                                        {lo, zero_u32});
        // When the low word is zero, use 32 + ctz(high word).
        auto *combined = builder.call(u32, ArithmeticOp::SELECT,
                                      {ctz_lo, hi_offset, lo_is_zero});
        auto *x_is_zero = builder.call(Type::of<bool>(),
                                       ArithmeticOp::BINARY_EQUAL,
                                       {x, zero_u64});
        return builder.call(u32, ArithmeticOp::SELECT,
                            {combined, zero_u32, x_is_zero});
    }
    return nullptr;
}

[[nodiscard]] Value *cast_integer_to(
    XIRBuilder &builder, Value *value, const Type *target) noexcept {
    if (value == nullptr || target == nullptr) { return nullptr; }
    if (value->type() == target) { return value; }
    return builder.cast_(target, CastOp::STATIC_CAST, value);
}

// ---------------------------------------------------------------------------
// Popcount idiom
// ---------------------------------------------------------------------------

[[nodiscard]] bool match_kernighan_update(
    Value *recurrence, PhiInst *x_phi, const LoopRegion &region) noexcept {
    if (recurrence == nullptr || !recurrence->isa<ArithmeticInst>()) {
        return false;
    }
    auto *bit_and = static_cast<ArithmeticInst *>(recurrence);
    if (bit_and->op() != ArithmeticOp::BINARY_BIT_AND ||
        bit_and->operand_count() != 2u ||
        bit_and->type() != x_phi->type()) {
        return false;
    }
    Value *other = nullptr;
    if (bit_and->operand(0u) == x_phi) {
        other = bit_and->operand(1u);
    } else if (bit_and->operand(1u) == x_phi) {
        other = bit_and->operand(0u);
    } else {
        return false;
    }
    if (other == nullptr || !other->isa<ArithmeticInst>()) { return false; }
    auto *decrement = static_cast<ArithmeticInst *>(other);
    if (decrement->op() != ArithmeticOp::BINARY_SUB ||
        decrement->operand_count() != 2u ||
        decrement->operand(0u) != x_phi ||
        decrement->type() != x_phi->type()) {
        return false;
    }
    if (!constant_is_small_int(decrement->operand(1u),
                               x_phi->type(), 1u)) {
        return false;
    }
    auto *decrement_block = decrement->parent_block();
    return decrement_block != nullptr &&
           region_contains_block(region, decrement_block);
}

[[nodiscard]] bool match_increment_one(
    Value *recurrence, PhiInst *phi) noexcept {
    if (recurrence == nullptr || !recurrence->isa<ArithmeticInst>()) {
        return false;
    }
    auto *add = static_cast<ArithmeticInst *>(recurrence);
    if (add->op() != ArithmeticOp::BINARY_ADD ||
        add->operand_count() != 2u || add->type() != phi->type()) {
        return false;
    }
    Value *stride = nullptr;
    if (add->operand(0u) == phi) {
        stride = add->operand(1u);
    } else if (add->operand(1u) == phi) {
        stride = add->operand(0u);
    } else {
        return false;
    }
    return constant_is_small_int(stride, phi->type(), 1u);
}

[[nodiscard]] bool preheader_is_guarded_nonzero(
    const LoopRegion &region, Value *x_init) noexcept {
    auto preds = block_predecessors(region.preheader);
    if (preds.size() != 1u) { return false; }
    auto *guard = preds.front();
    if (guard == nullptr || !guard->is_terminated()) { return false; }
    auto *term = guard->terminator();
    if (!term->isa<ConditionalBranchInst>()) { return false; }
    return match_continue_when_ne_zero(
        static_cast<ConditionalBranchInst *>(term), x_init,
        region.preheader);
}

[[nodiscard]] bool try_popcount(
    FunctionDefinition *definition, const LoopRegion &region,
    const luisa::vector<NaturalLoop> &all_loops,
    LoopIdiomOptions options, LoopIdiomInfo &info) noexcept {
    static_cast<void>(options);
    if (definition->parent_module() == nullptr) { return false; }
    if (!loop_blocks_are_pure(region) ||
        has_nested_loop(region, all_loops) ||
        has_phi_in_non_header_blocks(region)) {
        return false;
    }
    luisa::vector<PhiInst *> phis;
    collect_header_phis(region.header, phis);
    if (phis.size() != 2u) { return false; }
    // Every phi must have exactly the preheader and latch incoming edges.
    for (auto *phi : phis) {
        if (phi->incoming_count() != 2u) { return false; }
        auto *init_block = static_cast<BasicBlock *>(nullptr);
        auto *latch_block = static_cast<BasicBlock *>(nullptr);
        for (auto i = size_t{0u}; i < 2u; i++) {
            auto incoming = phi->incoming(i);
            if (incoming.block == region.preheader) {
                init_block = incoming.block;
            } else if (incoming.block == region.latch) {
                latch_block = incoming.block;
            } else {
                return false;
            }
        }
        if (init_block == nullptr || latch_block == nullptr) {
            return false;
        }
    }
    auto incoming_from = [](PhiInst *phi, BasicBlock *block) noexcept -> Value * {
        for (auto i = size_t{0u}; i < phi->incoming_count(); i++) {
            auto incoming = phi->incoming(i);
            if (incoming.block == block) { return incoming.value; }
        }
        return nullptr;
    };
    PhiInst *x_phi = nullptr;
    PhiInst *c_phi = nullptr;
    // Identify the popcount pair by update shape.
    for (auto i = 0u; i < 2u; i++) {
        auto *candidate = phis[i];
        auto *recurrence = incoming_from(candidate, region.latch);
        if (!is_supported_integer_type(candidate->type())) { return false; }
        if (match_kernighan_update(recurrence, candidate, region)) {
            x_phi = candidate;
        }
    }
    if (x_phi == nullptr) { return false; }
    for (auto *phi : phis) {
        if (phi != x_phi) { c_phi = phi; }
    }
    if (c_phi == nullptr || !is_supported_integer_type(c_phi->type())) {
        return false;
    }
    auto *x_init = incoming_from(x_phi, region.preheader);
    auto *x_recur = incoming_from(x_phi, region.latch);
    auto *c_init = incoming_from(c_phi, region.preheader);
    auto *c_recur = incoming_from(c_phi, region.latch);
    if (!match_increment_one(c_recur, c_phi)) { return false; }
    // Match the loop continuation condition.
    if (region.exit_source == region.header) {
        auto *header_term = region.header->terminator();
        if (!header_term->isa<ConditionalBranchInst>()) { return false; }
        auto *branch = static_cast<ConditionalBranchInst *>(header_term);
        auto *true_target = branch->true_block();
        auto *false_target = branch->false_block();
        auto true_inside = region_contains_block(region, true_target);
        auto false_inside = region_contains_block(region, false_target);
        if (true_inside == false_inside) { return false; }
        auto *body_target = true_inside ? true_target : false_target;
        auto *exit_target = true_inside ? false_target : true_target;
        if (exit_target != region.exit_block) { return false; }
        if (!match_continue_when_ne_zero(branch, x_phi, body_target)) {
            return false;
        }
        // The latch must branch unconditionally back to the header.
        auto *latch_term = region.latch->terminator();
        if (!latch_term->isa<BranchInst>() ||
            static_cast<BranchInst *>(latch_term)->target_block() !=
                region.header) {
            return false;
        }
    } else if (region.exit_source == region.latch) {
        auto *header_term = region.header->terminator();
        if (!header_term->isa<BranchInst>() ||
            static_cast<BranchInst *>(header_term)->target_block() ==
                region.exit_block) {
            return false;
        }
        auto *latch_term = region.latch->terminator();
        if (!latch_term->isa<ConditionalBranchInst>()) { return false; }
        auto *branch = static_cast<ConditionalBranchInst *>(latch_term);
        auto *true_target = branch->true_block();
        auto *false_target = branch->false_block();
        if (true_target == region.header && false_target == region.exit_block) {
            // ok
        } else if (false_target == region.header &&
                   true_target == region.exit_block) {
            // ok
        } else {
            return false;
        }
        if (!match_continue_when_ne_zero(branch, x_recur, region.header)) {
            return false;
        }
        // A rotated loop executes the body at least once, so entry must be
        // guarded by `x_init != 0` to preserve zero-input semantics.
        if (!preheader_is_guarded_nonzero(region, x_init)) {
            return false;
        }
    } else {
        return false;
    }
    // Validate live-outs before mutating anything. For a rotated (latch-tested)
    // loop the exit values are the latch recurrences, not the header PHIs:
    //   c_recur == c_init + popcount(x_init), x_recur == 0
    // while c_phi is one less and x_phi is the highest set bit.
    const bool is_rotated = region.exit_source == region.latch;
    Value *count_exit_val = is_rotated ? static_cast<Value *>(c_recur) :
                                         static_cast<Value *>(c_phi);
    Value *x_exit_val = is_rotated ? static_cast<Value *>(x_recur) :
                                     static_cast<Value *>(x_phi);
    luisa::vector<Value *> replaceable{count_exit_val, x_exit_val};
    luisa::vector<ExitPhiUpdate> exit_updates;
    luisa::vector<DirectUseUpdate> direct_updates;
    if (!validate_collapse_live_outs(region, replaceable,
                                     exit_updates, direct_updates)) {
        return false;
    }
    // Require the count accumulator to be live out.
    auto c_live_out = false;
    for (auto &&update : exit_updates) {
        if (update.old_value == count_exit_val) { c_live_out = true; }
    }
    for (auto *use : count_exit_val->use_list()) {
        auto *user = use == nullptr ? nullptr : use->user();
        if (user != nullptr && user->isa<Instruction>()) {
            auto *block = static_cast<Instruction *>(user)->parent_block();
            if (block == nullptr ||
                !region_contains_block(region, block)) {
                c_live_out = true;
            }
        }
    }
    if (!c_live_out) { return false; }

    auto *module = definition->parent_module();
    auto *preheader_term = region.preheader->terminator();
    XIRBuilder builder;
    builder.set_insertion_point(preheader_term->prev());
    auto *pop_u32 = emit_popcount_u32_value(
        builder, module, x_init, x_phi->type());
    if (pop_u32 == nullptr) { return false; }
    auto *pop_count = cast_integer_to(builder, pop_u32, c_phi->type());
    if (pop_count == nullptr) { return false; }
    Value *c_result = pop_count;
    if (!constant_is_zero(c_init, c_phi->type())) {
        c_result = builder.call(c_phi->type(), ArithmeticOp::BINARY_ADD,
                                {c_init, pop_count});
    }
    auto *zero_x = module->create_constant_zero(x_phi->type());
    if (zero_x == nullptr) { return false; }
    luisa::unordered_map<const Value *, Value *> replacements;
    replacements.emplace(count_exit_val, c_result);
    replacements.emplace(x_exit_val, zero_x);
    apply_collapse(region, replacements, exit_updates, direct_updates);
    info.popcount_idiom_count++;
    return true;
}

// ---------------------------------------------------------------------------
// CTZ idiom
// ---------------------------------------------------------------------------

[[nodiscard]] bool match_x_and_one(
    Value *value, Value *x) noexcept {
    if (value == nullptr || !value->isa<ArithmeticInst>() ||
        x == nullptr) {
        return false;
    }
    auto *bit_and = static_cast<ArithmeticInst *>(value);
    if (bit_and->op() != ArithmeticOp::BINARY_BIT_AND ||
        bit_and->operand_count() != 2u ||
        bit_and->type() != x->type()) {
        return false;
    }
    Value *other = nullptr;
    if (bit_and->operand(0u) == x) {
        other = bit_and->operand(1u);
    } else if (bit_and->operand(1u) == x) {
        other = bit_and->operand(0u);
    } else {
        return false;
    }
    return constant_is_small_int(other, x->type(), 1u);
}

enum class CtzAtom : uint8_t {
    UNKNOWN,
    NONZERO,      // x != 0
    ZERO,         // x == 0
    ODD,          // (x & 1) != 0
    EVEN,         // (x & 1) == 0
    TRUE_CONST,
    FALSE_CONST,
};

[[nodiscard]] CtzAtom match_ctz_atom(
    Value *value, Value *x) noexcept {
    if (value == nullptr) { return CtzAtom::UNKNOWN; }
    if (value->isa<Constant>()) {
        auto *constant = static_cast<Constant *>(value);
        if (constant->type() != nullptr && constant->type()->is_bool()) {
            return constant->as<bool>() ? CtzAtom::TRUE_CONST :
                                          CtzAtom::FALSE_CONST;
        }
        return CtzAtom::UNKNOWN;
    }
    if (!value->isa<ArithmeticInst>()) { return CtzAtom::UNKNOWN; }
    auto *arith = static_cast<ArithmeticInst *>(value);
    if ((arith->op() != ArithmeticOp::BINARY_NOT_EQUAL &&
         arith->op() != ArithmeticOp::BINARY_EQUAL) ||
        arith->operand_count() != 2u) {
        return CtzAtom::UNKNOWN;
    }
    auto *lhs = arith->operand(0u);
    auto *rhs = arith->operand(1u);
    auto is_equal = arith->op() == ArithmeticOp::BINARY_EQUAL;
    auto make_pair = [&](Value *a, Value *b) noexcept -> CtzAtom {
        // (x == 0) / (x != 0)
        if (a == x && b->isa<Constant>() &&
            constant_is_zero(b, x->type())) {
            return is_equal ? CtzAtom::ZERO : CtzAtom::NONZERO;
        }
        if (b == x && a->isa<Constant>() &&
            constant_is_zero(a, x->type())) {
            return is_equal ? CtzAtom::ZERO : CtzAtom::NONZERO;
        }
        // (x & 1) == 0 / != 0
        if (match_x_and_one(a, x) && b->isa<Constant>() &&
            constant_is_zero(b, x->type())) {
            return is_equal ? CtzAtom::EVEN : CtzAtom::ODD;
        }
        if (match_x_and_one(b, x) && a->isa<Constant>() &&
            constant_is_zero(a, x->type())) {
            return is_equal ? CtzAtom::EVEN : CtzAtom::ODD;
        }
        // (x & 1) == 1 / != 1
        if (match_x_and_one(a, x) && b->isa<Constant>() &&
            constant_is_small_int(b, x->type(), 1u)) {
            return is_equal ? CtzAtom::ODD : CtzAtom::EVEN;
        }
        if (match_x_and_one(b, x) && a->isa<Constant>() &&
            constant_is_small_int(a, x->type(), 1u)) {
            return is_equal ? CtzAtom::ODD : CtzAtom::EVEN;
        }
        // (x == 1) / (x != 1) treated as a boolean atom not expressible in
        // P/Q; fail closed.
        return CtzAtom::UNKNOWN;
    };
    return make_pair(lhs, rhs);
}

// Truth table over (P = x != 0, Q = (x & 1) != 0). Bit index = (P << 1) | Q.
struct BoolTable {
    uint8_t bits{0u};// bit i set when table(i) is true

    [[nodiscard]] bool get(uint32_t index) const noexcept {
        return (bits >> index) & 1u;
    }
    void set(uint32_t index, bool value) noexcept {
        if (value) {
            bits |= static_cast<uint8_t>(1u << index);
        } else {
            bits &= static_cast<uint8_t>(~(1u << index));
        }
    }
};

[[nodiscard]] bool eval_ctz_condition(
    Value *value, Value *x, BoolTable &table,
    uint32_t depth = 0u) noexcept {
    if (value == nullptr || depth > 16u) { return false; }
    auto atom = match_ctz_atom(value, x);
    if (atom != CtzAtom::UNKNOWN) {
        table.bits = 0u;
        for (uint32_t p = 0u; p < 2u; p++) {
            for (uint32_t q = 0u; q < 2u; q++) {
                auto index = (p << 1) | q;
                auto result = [&] {
                    switch (atom) {
                        case CtzAtom::NONZERO: return p != 0u;
                        case CtzAtom::ZERO: return p == 0u;
                        case CtzAtom::ODD: return q != 0u;
                        case CtzAtom::EVEN: return q == 0u;
                        case CtzAtom::TRUE_CONST: return true;
                        case CtzAtom::FALSE_CONST: return false;
                        default: return false;
                    }
                }();
                table.set(index, result);
            }
        }
        return true;
    }
    if (!value->isa<ArithmeticInst>()) { return false; }
    auto *arith = static_cast<ArithmeticInst *>(value);
    if (arith->op() == ArithmeticOp::UNARY_BIT_NOT &&
        arith->operand_count() == 1u &&
        arith->type() != nullptr && arith->type()->is_bool()) {
        BoolTable child;
        if (!eval_ctz_condition(arith->operand(0u), x, child, depth + 1u)) {
            return false;
        }
        table.bits = static_cast<uint8_t>(~child.bits & 0x0Fu);
        return true;
    }
    if ((arith->op() == ArithmeticOp::BINARY_BIT_AND ||
         arith->op() == ArithmeticOp::BINARY_BIT_OR ||
         arith->op() == ArithmeticOp::BINARY_BIT_XOR) &&
        arith->operand_count() == 2u &&
        arith->type() != nullptr && arith->type()->is_bool()) {
        BoolTable lhs;
        BoolTable rhs;
        if (!eval_ctz_condition(arith->operand(0u), x, lhs, depth + 1u) ||
            !eval_ctz_condition(arith->operand(1u), x, rhs, depth + 1u)) {
            return false;
        }
        if (arith->op() == ArithmeticOp::BINARY_BIT_AND) {
            table.bits = static_cast<uint8_t>(lhs.bits & rhs.bits);
        } else if (arith->op() == ArithmeticOp::BINARY_BIT_OR) {
            table.bits = static_cast<uint8_t>(lhs.bits | rhs.bits);
        } else {
            table.bits = static_cast<uint8_t>(lhs.bits ^ rhs.bits);
        }
        return true;
    }
    return false;
}

[[nodiscard]] bool try_ctz(
    FunctionDefinition *definition, const LoopRegion &region,
    const luisa::vector<NaturalLoop> &all_loops,
    LoopIdiomOptions options, LoopIdiomInfo &info) noexcept {
    static_cast<void>(options);
    if (definition->parent_module() == nullptr) { return false; }
    if (!loop_blocks_are_pure(region) ||
        has_nested_loop(region, all_loops) ||
        has_phi_in_non_header_blocks(region)) {
        return false;
    }
    if (region.exit_source != region.header) {
        return false; // Header-tested shape only.
    }
    luisa::vector<PhiInst *> phis;
    collect_header_phis(region.header, phis);
    if (phis.size() != 2u) { return false; }
    auto incoming_from = [](PhiInst *phi, BasicBlock *block) noexcept -> Value * {
        for (auto i = size_t{0u}; i < phi->incoming_count(); i++) {
            auto incoming = phi->incoming(i);
            if (incoming.block == block) { return incoming.value; }
        }
        return nullptr;
    };
    for (auto *phi : phis) {
        if (phi->incoming_count() != 2u) { return false; }
        if (incoming_from(phi, region.preheader) == nullptr ||
            incoming_from(phi, region.latch) == nullptr) {
            return false;
        }
    }
    // Find x_phi whose recurrence is `x >> 1` (logical, unsigned type only).
    PhiInst *x_phi = nullptr;
    for (auto *candidate : phis) {
        auto *recurrence = incoming_from(candidate, region.latch);
        if (!is_unsigned_integer_type(candidate->type())) { continue; }
        if (recurrence == nullptr || !recurrence->isa<ArithmeticInst>()) {
            continue;
        }
        auto *shift = static_cast<ArithmeticInst *>(recurrence);
        if (shift->op() != ArithmeticOp::BINARY_SHIFT_RIGHT ||
            shift->operand_count() != 2u ||
            shift->type() != candidate->type() ||
            shift->operand(0u) != candidate ||
            !constant_is_small_int(shift->operand(1u),
                                   candidate->type(), 1u)) {
            continue;
        }
        x_phi = candidate;
    }
    if (x_phi == nullptr) { return false; }
    PhiInst *c_phi = nullptr;
    for (auto *phi : phis) {
        if (phi != x_phi) { c_phi = phi; }
    }
    if (c_phi == nullptr || !is_supported_integer_type(c_phi->type())) {
        return false;
    }
    auto *x_init = incoming_from(x_phi, region.preheader);
    auto *c_init = incoming_from(c_phi, region.preheader);
    auto *c_recur = incoming_from(c_phi, region.latch);
    if (!match_increment_one(c_recur, c_phi)) { return false; }
    // Match the header continuation condition.
    auto *header_term = region.header->terminator();
    if (!header_term->isa<ConditionalBranchInst>()) { return false; }
    auto *branch = static_cast<ConditionalBranchInst *>(header_term);
    auto *true_target = branch->true_block();
    auto *false_target = branch->false_block();
    auto true_inside = region_contains_block(region, true_target);
    auto false_inside = region_contains_block(region, false_target);
    if (true_inside == false_inside) { return false; }
    auto *body_target = true_inside ? true_target : false_target;
    auto *exit_target = true_inside ? false_target : true_target;
    if (exit_target != region.exit_block) { return false; }
    auto continue_on_true = branch->true_block() == body_target;
    BoolTable condition_table;
    if (!eval_ctz_condition(branch->condition(), x_phi, condition_table)) {
        return false;
    }
    // Effective continue table: taken when condition == continue_on_true.
    auto continue_bits = continue_on_true ?
                             condition_table.bits :
                             static_cast<uint8_t>(~condition_table.bits & 0x0Fu);
    // Feasible inputs:
    //   x == 0:       P = 0, Q = 0 -> index 0 -> must not continue
    //   x even, != 0: P = 1, Q = 0 -> index 2 -> must continue
    //   x odd:        P = 1, Q = 1 -> index 3 -> must not continue
    auto bit_at = [&](uint32_t index) noexcept {
        return (continue_bits >> index) & 1u;
    };
    auto combined_matches =
        bit_at(0u) == 0u && bit_at(2u) != 0u && bit_at(3u) == 0u;
    if (!combined_matches) {
        // Guarded `(x & 1) == 0` form: only feasible if loop entry is guarded
        // by `x_init != 0`, so the x == 0 iteration is never entered.
        auto even_only_matches =
            bit_at(0u) != 0u && bit_at(2u) != 0u && bit_at(3u) == 0u;
        if (!even_only_matches ||
            !preheader_is_guarded_nonzero(region, x_init)) {
            return false;
        }
    }
    // Latch must branch unconditionally back to the header.
    auto *latch_term = region.latch->terminator();
    if (!latch_term->isa<BranchInst>() ||
        static_cast<BranchInst *>(latch_term)->target_block() !=
            region.header) {
        return false;
    }
    // Validate live-outs before mutating anything.
    luisa::vector<Value *> replaceable{
        static_cast<Value *>(x_phi), static_cast<Value *>(c_phi)};
    luisa::vector<ExitPhiUpdate> exit_updates;
    luisa::vector<DirectUseUpdate> direct_updates;
    if (!validate_collapse_live_outs(region, replaceable,
                                     exit_updates, direct_updates)) {
        return false;
    }
    auto c_live_out = false;
    for (auto &&update : exit_updates) {
        if (update.old_value == c_phi) { c_live_out = true; }
    }
    for (auto *use : c_phi->use_list()) {
        auto *user = use == nullptr ? nullptr : use->user();
        if (user != nullptr && user->isa<Instruction>()) {
            auto *block = static_cast<Instruction *>(user)->parent_block();
            if (block == nullptr ||
                !region_contains_block(region, block)) {
                c_live_out = true;
            }
        }
    }
    if (!c_live_out) { return false; }

    auto *module = definition->parent_module();
    auto *preheader_term = region.preheader->terminator();
    XIRBuilder builder;
    builder.set_insertion_point(preheader_term->prev());
    auto *ctz_u32 = emit_ctz_u32_value(
        builder, module, x_init, x_phi->type());
    if (ctz_u32 == nullptr) { return false; }
    auto *ctz_count = cast_integer_to(builder, ctz_u32, c_phi->type());
    if (ctz_count == nullptr) { return false; }
    Value *c_result = ctz_count;
    if (!constant_is_zero(c_init, c_phi->type())) {
        c_result = builder.call(c_phi->type(), ArithmeticOp::BINARY_ADD,
                                {c_init, ctz_count});
    }
    auto x_live_out = false;
    for (auto &&update : exit_updates) {
        if (update.old_value == x_phi) { x_live_out = true; }
    }
    for (auto *use : x_phi->use_list()) {
        auto *user = use == nullptr ? nullptr : use->user();
        if (user != nullptr && user->isa<Instruction>()) {
            auto *block = static_cast<Instruction *>(user)->parent_block();
            if (block == nullptr ||
                !region_contains_block(region, block)) {
                x_live_out = true;
            }
        }
    }
    luisa::unordered_map<const Value *, Value *> replacements;
    replacements.emplace(c_phi, c_result);
    if (x_live_out) {
        auto *zero_x = module->create_constant_zero(x_phi->type());
        if (zero_x == nullptr) { return false; }
        auto *shift_amount = cast_integer_to(builder, ctz_u32, x_phi->type());
        if (shift_amount == nullptr) { return false; }
        auto *odd_part = builder.call(
            x_phi->type(), ArithmeticOp::BINARY_SHIFT_RIGHT,
            {x_init, shift_amount});
        auto *x_is_zero = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
            {x_init, zero_x});
        // SELECT(false_val, true_val, cond): x_init == 0 selects zero.
        auto *x_exit = builder.call(
            x_phi->type(), ArithmeticOp::SELECT,
            {odd_part, zero_x, x_is_zero});
        replacements.emplace(x_phi, x_exit);
    }
    apply_collapse(region, replacements, exit_updates, direct_updates);
    info.ctz_idiom_count++;
    return true;
}

// ---------------------------------------------------------------------------
// Affine constant-step reduction collapse
// ---------------------------------------------------------------------------

[[nodiscard]] bool value_is_loop_invariant_at_preheader(
    const Value *value, const LoopRegion &region,
    const DomTree &dom_tree) noexcept {
    if (value == nullptr) { return false; }
    if (value->isa<Constant>() || value->isa<Argument>() ||
        value->isa<Undefined>()) {
        return true;
    }
    if (!value->isa<Instruction>()) { return false; }
    auto *inst = const_cast<Instruction *>(
        static_cast<const Instruction *>(value));
    auto *block = inst->parent_block();
    if (block == nullptr || region_contains_block(region, block)) {
        return false;
    }
    return block == region.preheader ||
           dom_tree.dominates(block, region.preheader);
}

struct ReductionCandidate {
    PhiInst *phi{nullptr};
    Value *init{nullptr};
    ArithmeticInst *add{nullptr};
    Value *constant_step{nullptr};
};

[[nodiscard]] bool try_affine_reduction(
    FunctionDefinition *definition, const LoopRegion &region,
    const luisa::vector<NaturalLoop> &all_loops,
    const DomTree &dom_tree, LoopIdiomOptions options,
    LoopIdiomInfo &info) noexcept {
    auto *module = definition->parent_module();
    if (module == nullptr) { return false; }
    if (!loop_blocks_are_pure(region) ||
        has_nested_loop(region, all_loops) ||
        has_phi_in_non_header_blocks(region)) {
        return false;
    }
    auto bounds = analyze_loop_bounds(region.loop);
    if (!bounds.is_valid() || !bounds.normalized_strict_less ||
        !bounds.stride_is_constant || bounds.stride != 1 ||
        bounds.induction_phi == nullptr) {
        return false;
    }
    if (region.exit_source != region.header) { return false; }
    auto *induction_phi = bounds.induction_phi;
    auto *induction_type = induction_phi->type();
    if (!is_supported_integer_type(induction_type)) { return false; }
    if (!constant_is_zero(bounds.start_value, induction_type)) {
        return false;
    }
    if (!value_is_loop_invariant_at_preheader(
            bounds.bound_value, region, dom_tree)) {
        return false;
    }
    luisa::vector<PhiInst *> phis;
    collect_header_phis(region.header, phis);
    if (phis.empty()) { return false; }
    luisa::vector<ReductionCandidate> candidates;
    for (auto *phi : phis) {
        if (phi == induction_phi) { continue; }
        auto *phi_type = phi->type();
        if (phi_type == nullptr) { return false; }
        auto integer_candidate = is_supported_integer_type(phi_type);
        auto float_candidate = options.enable_fast_math &&
                               phi_type->is_float32();
        if (!integer_candidate && !float_candidate) { return false; }
        if (integer_candidate && phi_type != induction_type) {
            return false; // Keep integer step type identical to the IV type.
        }
        if (phi->incoming_count() != 2u) { return false; }
        Value *init = nullptr;
        Value *recurrence = nullptr;
        for (auto i = size_t{0u}; i < 2u; i++) {
            auto incoming = phi->incoming(i);
            if (incoming.block == region.preheader) {
                init = incoming.value;
            } else if (incoming.block == region.latch) {
                recurrence = incoming.value;
            } else {
                return false;
            }
        }
        if (init == nullptr || recurrence == nullptr ||
            !recurrence->isa<ArithmeticInst>()) {
            return false;
        }
        auto *add = static_cast<ArithmeticInst *>(recurrence);
        if (add->op() != ArithmeticOp::BINARY_ADD ||
            add->operand_count() != 2u || add->type() != phi_type) {
            return false;
        }
        Value *step = nullptr;
        if (add->operand(0u) == phi) {
            step = add->operand(1u);
        } else if (add->operand(1u) == phi) {
            step = add->operand(0u);
        } else {
            return false;
        }
        if (step == nullptr || step->type() != phi_type ||
            !value_is_loop_invariant_at_preheader(step, region, dom_tree)) {
            return false;
        }
        auto *add_block = add->parent_block();
        if (add_block == nullptr ||
            !region_contains_block(region, add_block)) {
            return false;
        }
        // The accumulator phi may only be used by its own recurrence add
        // inside the loop; the add may only feed the phi's latch edge.
        for (auto *use : phi->use_list()) {
            auto *user = use == nullptr ? nullptr : use->user();
            if (user == nullptr || !user->isa<Instruction>()) { return false; }
            auto *user_inst = static_cast<Instruction *>(user);
            auto *user_block = user_inst->parent_block();
            if (user_block != nullptr &&
                region_contains_block(region, user_block) &&
                user_inst != add) {
                return false;
            }
        }
        for (auto *use : add->use_list()) {
            auto *user = use == nullptr ? nullptr : use->user();
            if (user == nullptr || !user->isa<Instruction>() ||
                static_cast<Instruction *>(user) != phi) {
                return false;
            }
        }
        candidates.emplace_back(ReductionCandidate{
            .phi = phi,
            .init = init,
            .add = add,
            .constant_step = step});
    }
    if (candidates.empty()) { return false; }
    // Require at least one candidate to be live out.
    auto has_live_out = false;
    for (auto &&candidate : candidates) {
        if (!candidate.phi->use_list().empty()) {
            for (auto *use : candidate.phi->use_list()) {
                auto *user = use == nullptr ? nullptr : use->user();
                if (user == nullptr || !user->isa<Instruction>()) {
                    return false;
                }
                auto *block =
                    static_cast<Instruction *>(user)->parent_block();
                if (block == nullptr ||
                    !region_contains_block(region, block)) {
                    has_live_out = true;
                }
            }
        }
    }
    if (!has_live_out) { return false; }
    luisa::vector<Value *> replaceable;
    replaceable.emplace_back(induction_phi);
    for (auto &&candidate : candidates) {
        replaceable.emplace_back(candidate.phi);
    }
    luisa::vector<ExitPhiUpdate> exit_updates;
    luisa::vector<DirectUseUpdate> direct_updates;
    if (!validate_collapse_live_outs(region, replaceable,
                                     exit_updates, direct_updates)) {
        return false;
    }
    // Build the closed-form computations in the preheader.
    auto *preheader_term = region.preheader->terminator();
    XIRBuilder builder;
    builder.set_insertion_point(preheader_term->prev());
    Value *trip_count = bounds.bound_value;
    if (is_signed_integer_type(induction_type)) {
        auto *zero = module->create_constant_zero(induction_type);
        if (zero == nullptr) { return false; }
        auto *positive = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_GREATER,
            {bounds.bound_value, zero});
        // SELECT(false_val = 0, true_val = N, cond = N > 0)
        trip_count = builder.call(
            induction_type, ArithmeticOp::SELECT,
            {zero, bounds.bound_value, positive});
    }
    luisa::unordered_map<const Value *, Value *> replacements;
    replacements.emplace(induction_phi, trip_count);
    for (auto &&candidate : candidates) {
        auto *phi_type = candidate.phi->type();
        Value *result = nullptr;
        if (is_supported_integer_type(phi_type)) {
            auto *product = builder.call(
                phi_type, ArithmeticOp::BINARY_MUL,
                {trip_count, candidate.constant_step});
            if (constant_is_zero(candidate.init, phi_type)) {
                result = product;
            } else {
                result = builder.call(
                    phi_type, ArithmeticOp::BINARY_ADD,
                    {candidate.init, product});
            }
        } else {
            auto *float_type = Type::of<float>();
            auto *trip_float = builder.cast_(
                float_type, CastOp::STATIC_CAST, trip_count);
            auto *product = builder.call(
                float_type, ArithmeticOp::BINARY_MUL,
                {trip_float, candidate.constant_step});
            if (constant_is_zero(candidate.init, phi_type)) {
                result = product;
            } else {
                result = builder.call(
                    float_type, ArithmeticOp::BINARY_ADD,
                    {candidate.init, product});
            }
        }
        replacements.emplace(candidate.phi, result);
        info.collapsed_reduction_count++;
    }
    apply_collapse(region, replacements, exit_updates, direct_updates);
    return true;
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

void run_on_definition(
    FunctionDefinition *definition,
    const LoopIdiomOptions &options,
    LoopIdiomInfo &info) noexcept {
    if (definition == nullptr) { return; }
    if (contains_structured_control_flow(definition)) {
        LUISA_WARNING_WITH_LOCATION(
            "Loop idiom recognition rejected structured CFG; run "
            "destructure_cfg first. IR was left unchanged.");
        return;
    }
    if (contains_coro_ops(definition)) {
        LUISA_WARNING_WITH_LOCATION(
            "Loop idiom recognition rejected coroutine control flow; IR was "
            "left unchanged.");
        return;
    }
    if (!function_may_have_loops(definition)) { return; }
    for (auto iteration = 0u; iteration < 128u; iteration++) {
        auto dom_tree = compute_dom_tree(definition);
        auto loops = discover_natural_loops(definition, dom_tree);
        if (loops.empty()) { break; }
        auto transformed = false;
        for (auto &&loop : loops) {
            LoopRegion region;
            if (!match_loop_region(loop, region)) { continue; }
            if (options.enable_bit_scan_idioms &&
                try_popcount(definition, region, loops, options, info)) {
                transformed = true;
                break;
            }
            if (options.enable_bit_scan_idioms &&
                try_ctz(definition, region, loops, options, info)) {
                transformed = true;
                break;
            }
            if (options.enable_affine_reduction_collapse &&
                try_affine_reduction(definition, region, loops, dom_tree,
                                     options, info)) {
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
                "Loop idiom recognition rejected a module containing "
                "structured CFG; the entire module was left unchanged.");
            return false;
        }
        if (contains_coro_ops(definition)) {
            LUISA_WARNING_WITH_LOCATION(
                "Loop idiom recognition rejected a module containing "
                "coroutine control flow; the entire module was left "
                "unchanged.");
            return false;
        }
    }
    return true;
}

}// namespace loop_idiom_detail

LoopIdiomInfo loop_idiom_pass_run_on_function(
    Function *function, LoopIdiomOptions options,
    PassReport *report) noexcept {
    LoopIdiomInfo info;
    loop_idiom_detail::run_on_definition(
        function == nullptr ? nullptr : function->definition(),
        options, info);
    if (report != nullptr) {
        report->set("popcount_idiom", info.popcount_idiom_count);
        report->set("ctz_idiom", info.ctz_idiom_count);
        report->set("collapsed_reduction", info.collapsed_reduction_count);
    }
    return info;
}

LoopIdiomInfo loop_idiom_pass_run_on_module(
    Module *module, LoopIdiomOptions options,
    PassReport *report) noexcept {
    LoopIdiomInfo info;
    if (loop_idiom_detail::preflight_module(module) && module != nullptr) {
        for (auto *function : module->function_list()) {
            loop_idiom_detail::run_on_definition(
                function == nullptr ? nullptr : function->definition(),
                options, info);
        }
    }
    if (report != nullptr) {
        report->set("popcount_idiom", info.popcount_idiom_count);
        report->set("ctz_idiom", info.ctz_idiom_count);
        report->set("collapsed_reduction", info.collapsed_reduction_count);
    }
    return info;
}

}// namespace luisa::compute::xir
