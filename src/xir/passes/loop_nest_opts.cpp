#include <luisa/xir/passes/loop_nest_opts.h>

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
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/alias_analysis.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/undefined.h>

#include <limits>
#include <numeric>
#include <utility>

#include "helpers.h"
#include "natural_loop.h"

namespace luisa::compute::xir {

namespace loop_nest_opts_detail {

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

[[nodiscard]] bool constant_is_zero_any(const Value *value) noexcept {
    if (value == nullptr || !value->isa<Constant>()) { return false; }
    auto *constant = static_cast<const Constant *>(value);
    auto *type = constant->type();
    if (type == nullptr || type->is_resource() || type->is_custom() ||
        type->is_cooperative_vector_ref() ||
        type->is_cooperative_matrix_ref()) {
        return false;
    }
    auto *data = static_cast<const uint8_t *>(constant->data());
    if (data == nullptr) { return false; }
    for (auto i = size_t{0u}; i < type->size(); i++) {
        if (data[i] != 0u) { return false; }
    }
    return true;
}

[[nodiscard]] bool constant_is_zero(
    const Value *value, const Type *type) noexcept {
    return value != nullptr && value->isa<Constant>() &&
           value->type() == type && constant_is_zero_any(value);
}

[[nodiscard]] bool constant_is_small_int(
    const Value *value, const Type *type, uint64_t expected) noexcept {
    if (value == nullptr || type == nullptr || !value->isa<Constant>()) {
        return false;
    }
    auto *constant = static_cast<const Constant *>(value);
    if (constant->type() != type) { return false; }
    if (type->is_uint32()) { return constant->as<uint32_t>() == expected; }
    if (type->is_int32()) {
        return static_cast<uint64_t>(
                   static_cast<uint32_t>(constant->as<int32_t>())) ==
               expected;
    }
    if (type->is_uint64()) { return constant->as<uint64_t>() == expected; }
    if (type->is_int64()) {
        return static_cast<uint64_t>(constant->as<int64_t>()) == expected;
    }
    return false;
}

[[nodiscard]] Constant *create_integer_constant(
    Module *module, const Type *type, uint64_t bits) noexcept {
    if (module == nullptr || type == nullptr) { return nullptr; }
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

[[nodiscard]] bool loop_contains_block(
    const NaturalLoop &loop, const BasicBlock *block) noexcept {
    if (block == nullptr) { return false; }
    return loop.contains(const_cast<BasicBlock *>(block));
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

[[nodiscard]] Value *incoming_from(
    PhiInst *phi, BasicBlock *block) noexcept {
    if (phi == nullptr || block == nullptr) { return nullptr; }
    for (auto i = size_t{0u}; i < phi->incoming_count(); i++) {
        auto incoming = phi->incoming(i);
        if (incoming.block == block) { return incoming.value; }
    }
    return nullptr;
}

[[nodiscard]] bool block_is_pure_arithmetic(
    BasicBlock *block) noexcept {
    if (block == nullptr || !block->is_terminated()) { return false; }
    for (auto *inst : block->instructions()) {
        if (inst == nullptr) { return false; }
        if (inst->isa<PhiInst>()) { continue; }
        if (inst->is_terminator()) {
            if (!inst->isa<BranchInst>() &&
                !inst->isa<ConditionalBranchInst>()) {
                return false;
            }
            continue;
        }
        switch (inst->derived_instruction_tag()) {
            case DerivedInstructionTag::ARITHMETIC:
            case DerivedInstructionTag::CAST:
                if (!get_memory_info(inst).is_pure()) { return false; }
                break;
            default: return false;
        }
    }
    return true;
}

[[nodiscard]] bool is_increment_by_one(
    ArithmeticInst *add, PhiInst *phi, const Type *type) noexcept {
    if (add == nullptr || phi == nullptr || type == nullptr ||
        add->op() != ArithmeticOp::BINARY_ADD ||
        add->operand_count() != 2u || add->type() != type ||
        phi->type() != type) {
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
    return constant_is_small_int(stride, type, 1u);
}

[[nodiscard]] bool is_live_in_candidate(const Value *value) noexcept {
    if (value == nullptr) { return false; }
    switch (value->derived_value_tag()) {
        case DerivedValueTag::CONSTANT:
        case DerivedValueTag::UNDEFINED:
        case DerivedValueTag::BASIC_BLOCK:
        case DerivedValueTag::FUNCTION: return false;
        case DerivedValueTag::INSTRUCTION:
        case DerivedValueTag::ARGUMENT:
        case DerivedValueTag::SPECIAL_REGISTER: break;
        default: return false;
    }
    auto *type = value->type();
    if (type == nullptr || type->is_resource() || type->is_custom() ||
        type->is_cooperative_vector_ref() ||
        type->is_cooperative_matrix_ref()) {
        return false;
    }
    return type->size() != 0u;
}

[[nodiscard]] uint32_t register_units(const Type *type) noexcept {
    if (type == nullptr) { return 0u; }
    return std::max<uint32_t>(
        1u, static_cast<uint32_t>(
                (type->size() + sizeof(uint32_t) - 1u) /
                sizeof(uint32_t)));
}

[[nodiscard]] uint64_t loop_live_in_regs(
    const NaturalLoop &loop) noexcept {
    luisa::unordered_map<const Value *, bool> seen;
    uint64_t total = 0u;
    auto scan_block = [&](BasicBlock *block) noexcept {
        if (block == nullptr) { return; }
        for (auto *inst : block->instructions()) {
            if (inst == nullptr) { continue; }
            for (auto i = size_t{0u}; i < inst->operand_count(); i++) {
                auto *operand = inst->operand(i);
                if (!is_live_in_candidate(operand)) { continue; }
                if (operand->isa<Instruction>()) {
                    auto *definition = const_cast<Instruction *>(
                        static_cast<const Instruction *>(operand));
                    auto *definition_block = definition->parent_block();
                    if (definition_block != nullptr &&
                        loop_contains_block(loop, definition_block)) {
                        continue;
                    }
                }
                if (seen.emplace(operand, true).second) {
                    total += register_units(operand->type());
                }
            }
        }
    };
    scan_block(loop.header);
    for (auto *block : loop.body_blocks) { scan_block(block); }
    return total;
}

class NestCloneValueResolver final : public InstructionCloneValueResolver {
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

[[nodiscard]] size_t operand_use_index(
    Instruction *inst, Use *use) noexcept {
    if (inst == nullptr || use == nullptr) { return SIZE_MAX; }
    auto uses = inst->operand_uses();
    for (auto i = size_t{0u}; i < uses.size(); i++) {
        if (uses[i] == use) { return i; }
    }
    return SIZE_MAX;
}

[[nodiscard]] uint64_t uint64_abs(int64_t value) noexcept {
    return value >= 0 ?
               static_cast<uint64_t>(value) :
               static_cast<uint64_t>(-(value + 1)) + 1u;
}

// ---------------------------------------------------------------------------
// Nested loop matcher
// ---------------------------------------------------------------------------

struct NestedLoopInfo {
    NaturalLoop outer;
    NaturalLoop inner;
    BasicBlock *outer_preheader{nullptr};
    BasicBlock *outer_header{nullptr};
    BasicBlock *inner_preheader{nullptr};
    BasicBlock *inner_header{nullptr};
    BasicBlock *inner_body{nullptr};
    BasicBlock *inner_latch{nullptr};
    BasicBlock *outer_latch{nullptr};
    BasicBlock *outer_exit{nullptr};
    PhiInst *outer_phi{nullptr};
    Value *outer_start{nullptr};
    Value *outer_bound{nullptr};
    ArithmeticInst *outer_cmp{nullptr};
    ArithmeticInst *outer_inc{nullptr};
    uint32_t outer_bound_operand_index{0u};
    PhiInst *inner_phi{nullptr};
    Value *inner_start{nullptr};
    Value *inner_bound{nullptr};
    ArithmeticInst *inner_cmp{nullptr};
    ArithmeticInst *inner_inc{nullptr};
    uint32_t inner_bound_operand_index{0u};
};

[[nodiscard]] bool match_nested_loop_pair(
    const NaturalLoop &outer, const NaturalLoop &inner,
    const DomTree &dom_tree, NestedLoopInfo &nest) noexcept {
    nest = {};
    auto outer_bounds = analyze_loop_bounds(outer);
    auto inner_bounds = analyze_loop_bounds(inner);
    if (!outer_bounds.is_valid() || !inner_bounds.is_valid()) {
        return false;
    }
    if (!outer_bounds.normalized_strict_less ||
        !inner_bounds.normalized_strict_less) {
        return false;
    }
    if (!outer_bounds.stride_is_constant || outer_bounds.stride != 1 ||
        !inner_bounds.stride_is_constant || inner_bounds.stride != 1) {
        return false;
    }
    auto *outer_phi = outer_bounds.induction_phi;
    auto *inner_phi = inner_bounds.induction_phi;
    auto *itype = outer_phi->type();
    if (!is_supported_integer_type(itype) ||
        inner_phi->type() != itype) {
        return false;
    }
    if (!constant_is_zero(outer_bounds.start_value, itype) ||
        !constant_is_zero(inner_bounds.start_value, itype)) {
        return false;
    }
    auto *outer_header = outer.header;
    auto *outer_preheader = outer.preheader;
    auto *inner_header = inner.header;
    auto *inner_preheader = inner.preheader;
    if (outer_header == nullptr || outer_preheader == nullptr ||
        inner_header == nullptr || inner_preheader == nullptr ||
        outer.latches.size() != 1u || inner.latches.size() != 1u) {
        return false;
    }
    auto *outer_body_entry = outer_bounds.body_entry;
    auto *outer_exit = outer_bounds.exit_block;
    auto *outer_latch = outer.latches.front();
    auto *inner_body = inner_bounds.body_entry;
    auto *inner_exit = inner_bounds.exit_block;
    auto *inner_latch = inner.latches.front();
    if (outer_body_entry != inner_preheader) { return false; }
    if (outer_latch != inner_exit) { return false; }
    if (inner_body == inner_header || inner_body == inner_latch ||
        inner_body == outer_header || inner_body == outer_latch ||
        inner_latch == inner_header || inner_latch == outer_header ||
        inner_latch == outer_latch || outer_latch == outer_header ||
        inner_preheader == inner_header ||
        inner_preheader == outer_header) {
        return false;
    }
    // Exact block shapes: inner loop has {header, body, latch}; outer loop has
    // {outer_header, inner_preheader, inner_header, inner_body, inner_latch,
    //  outer_latch}.
    if (inner.body_blocks.size() != 2u || outer.body_blocks.size() != 5u) {
        return false;
    }
    {
        auto saw_body = false;
        auto saw_latch = false;
        for (auto *block : inner.body_blocks) {
            if (block == inner_body) {
                saw_body = true;
            } else if (block == inner_latch) {
                saw_latch = true;
            } else {
                return false;
            }
        }
        if (!saw_body || !saw_latch) { return false; }
    }
    {
        auto saw_ip = false;
        auto saw_ih = false;
        auto saw_ib = false;
        auto saw_il = false;
        auto saw_ol = false;
        for (auto *block : outer.body_blocks) {
            if (block == inner_preheader) {
                saw_ip = true;
            } else if (block == inner_header) {
                saw_ih = true;
            } else if (block == inner_body) {
                saw_ib = true;
            } else if (block == inner_latch) {
                saw_il = true;
            } else if (block == outer_latch) {
                saw_ol = true;
            } else {
                return false;
            }
        }
        if (!(saw_ip && saw_ih && saw_ib && saw_il && saw_ol)) {
            return false;
        }
    }
    if (outer_preheader == inner_preheader || outer_exit == nullptr ||
        outer_exit == outer_header || outer_exit == inner_preheader ||
        loop_contains_block(outer, outer_exit)) {
        return false;
    }
    // inner_preheader: single branch to inner_header, preds == {outer_header}.
    {
        auto *term = inner_preheader->terminator();
        auto &preheader_insts = inner_preheader->instructions();
        if (preheader_insts.empty() ||
            preheader_insts.front() != preheader_insts.back() ||
            !term->isa<BranchInst>() ||
            static_cast<BranchInst *>(term)->target_block() != inner_header) {
            return false;
        }
        auto preds = block_predecessors(inner_preheader);
        if (preds.size() != 1u || preds.front() != outer_header) {
            return false;
        }
    }
    // inner_body: branch to inner_latch, preds == {inner_header}, no phis.
    {
        if (!inner_body->is_terminated()) { return false; }
        auto *term = inner_body->terminator();
        if (!term->isa<BranchInst>() ||
            static_cast<BranchInst *>(term)->target_block() != inner_latch) {
            return false;
        }
        auto preds = block_predecessors(inner_body);
        if (preds.size() != 1u || preds.front() != inner_header) {
            return false;
        }
        for (auto *inst : inner_body->instructions()) {
            if (inst->isa<PhiInst>()) { return false; }
            if (!inst->isa<PhiInst>()) { break; }
        }
    }
    // inner_latch: exactly increment + br inner_header, preds == {inner_body}.
    auto *inner_inc_value = incoming_from(inner_phi, inner_latch);
    if (inner_inc_value == nullptr ||
        !inner_inc_value->isa<ArithmeticInst>()) {
        return false;
    }
    auto *inner_inc = static_cast<ArithmeticInst *>(inner_inc_value);
    {
        auto &latch_insts = inner_latch->instructions();
        if (!inner_latch->is_terminated() ||
            latch_insts.empty() ||
            latch_insts.front() == latch_insts.back() ||
            latch_insts.front()->next() != latch_insts.back() ||
            inner_inc->parent_block() != inner_latch ||
            !is_increment_by_one(inner_inc, inner_phi, itype)) {
            return false;
        }
        auto *term = inner_latch->terminator();
        if (!term->isa<BranchInst>() ||
            static_cast<BranchInst *>(term)->target_block() != inner_header) {
            return false;
        }
        auto preds = block_predecessors(inner_latch);
        if (preds.size() != 1u || preds.front() != inner_body) {
            return false;
        }
    }
    // outer_latch: exactly increment + br outer_header, preds == {inner_header}.
    auto *outer_inc_value = incoming_from(outer_phi, outer_latch);
    if (outer_inc_value == nullptr ||
        !outer_inc_value->isa<ArithmeticInst>()) {
        return false;
    }
    auto *outer_inc = static_cast<ArithmeticInst *>(outer_inc_value);
    {
        auto &latch_insts = outer_latch->instructions();
        if (!outer_latch->is_terminated() ||
            latch_insts.empty() ||
            latch_insts.front() == latch_insts.back() ||
            latch_insts.front()->next() != latch_insts.back() ||
            outer_inc->parent_block() != outer_latch ||
            !is_increment_by_one(outer_inc, outer_phi, itype)) {
            return false;
        }
        auto *term = outer_latch->terminator();
        if (!term->isa<BranchInst>() ||
            static_cast<BranchInst *>(term)->target_block() != outer_header) {
            return false;
        }
        auto preds = block_predecessors(outer_latch);
        if (preds.size() != 1u || preds.front() != inner_header) {
            return false;
        }
    }
    // Header phis and purity.
    {
        luisa::vector<PhiInst *> phis;
        collect_header_phis(outer_header, phis);
        if (phis.size() != 1u || phis.front() != outer_phi) {
            return false;
        }
        collect_header_phis(inner_header, phis);
        if (phis.size() != 1u || phis.front() != inner_phi) {
            return false;
        }
        if (!block_is_pure_arithmetic(outer_header) ||
            !block_is_pure_arithmetic(inner_header)) {
            return false;
        }
        auto *outer_cmp = outer_bounds.comparison_inst;
        auto *inner_cmp = inner_bounds.comparison_inst;
        if (outer_cmp == nullptr || inner_cmp == nullptr ||
            outer_cmp->parent_block() != outer_header ||
            inner_cmp->parent_block() != inner_header) {
            return false;
        }
        auto outer_bound_index = outer_bounds.induction_is_lhs ? 1u : 0u;
        auto inner_bound_index = inner_bounds.induction_is_lhs ? 1u : 0u;
        auto *outer_bound = outer_cmp->operand(outer_bound_index);
        auto *inner_bound = inner_cmp->operand(inner_bound_index);
        if (outer_bound == nullptr || inner_bound == nullptr ||
            outer_bound->type() != itype ||
            inner_bound->type() != itype) {
            return false;
        }
        // Phi incoming edges must match the immediate preheader/latch.
        if (incoming_from(outer_phi, outer_preheader) == nullptr ||
            incoming_from(outer_phi, outer_latch) != outer_inc ||
            incoming_from(inner_phi, inner_preheader) == nullptr ||
            incoming_from(inner_phi, inner_latch) != inner_inc) {
            return false;
        }
        nest.outer = outer;
        nest.inner = inner;
        nest.outer_preheader = outer_preheader;
        nest.outer_header = outer_header;
        nest.inner_preheader = inner_preheader;
        nest.inner_header = inner_header;
        nest.inner_body = inner_body;
        nest.inner_latch = inner_latch;
        nest.outer_latch = outer_latch;
        nest.outer_exit = outer_exit;
        nest.outer_phi = outer_phi;
        nest.outer_start = outer_bounds.start_value;
        nest.outer_bound = outer_bound;
        nest.outer_cmp = outer_cmp;
        nest.outer_inc = outer_inc;
        nest.outer_bound_operand_index = outer_bound_index;
        nest.inner_phi = inner_phi;
        nest.inner_start = inner_bounds.start_value;
        nest.inner_bound = inner_bound;
        nest.inner_cmp = inner_cmp;
        nest.inner_inc = inner_inc;
        nest.inner_bound_operand_index = inner_bound_index;
    }
    static_cast<void>(dom_tree);
    return true;
}

// Finds the smallest natural loop that strictly contains `inner`.
[[nodiscard]] const NaturalLoop *find_enclosing_loop(
    const luisa::vector<NaturalLoop> &loops,
    const NaturalLoop &inner) noexcept {
    const NaturalLoop *best = nullptr;
    for (auto &&candidate : loops) {
        if (candidate.header == inner.header ||
            candidate.header == nullptr) {
            continue;
        }
        if (!loop_contains_block(candidate, inner.header)) { continue; }
        if (best == nullptr ||
            candidate.body_blocks.size() < best->body_blocks.size()) {
            best = &candidate;
        }
    }
    return best;
}

[[nodiscard]] bool loop_has_nested_loop(
    const luisa::vector<NaturalLoop> &loops,
    const NaturalLoop &loop) noexcept {
    for (auto &&other : loops) {
        if (other.header == loop.header || other.header == nullptr) {
            continue;
        }
        if (loop_contains_block(loop, other.header)) { return true; }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Affine index and memory-access analysis over the inner body block
// ---------------------------------------------------------------------------

struct AffineForm {
    int64_t a{0};// coefficient of the outer induction variable
    int64_t b{0};// coefficient of the inner induction variable
    int64_t c{0};// constant term
};

struct WideUInt128 {
    uint64_t lo{0};
    uint64_t hi{0};
};

struct WideSigned128 {
    bool negative{false};
    WideUInt128 magnitude{};
};

[[nodiscard]] WideUInt128 wide_mul_u64(uint64_t a, uint64_t b) noexcept {
    auto a_lo = a & 0xFFFFFFFFu;
    auto a_hi = a >> 32u;
    auto b_lo = b & 0xFFFFFFFFu;
    auto b_hi = b >> 32u;
    auto p00 = a_lo * b_lo;
    auto p01 = a_lo * b_hi;
    auto p10 = a_hi * b_lo;
    auto p11 = a_hi * b_hi;
    auto mid = (p00 >> 32u) + (p01 & 0xFFFFFFFFu) + (p10 & 0xFFFFFFFFu);
    auto lo = (p00 & 0xFFFFFFFFu) | (mid << 32u);
    auto hi = p11 + (p01 >> 32u) + (p10 >> 32u) + (mid >> 32u);
    return {lo, hi};
}

[[nodiscard]] bool wide_uint_is_zero(const WideUInt128 &x) noexcept {
    return x.lo == 0u && x.hi == 0u;
}

[[nodiscard]] int wide_uint_cmp(const WideUInt128 &a,
                                const WideUInt128 &b) noexcept {
    if (a.hi != b.hi) { return a.hi < b.hi ? -1 : 1; }
    if (a.lo != b.lo) { return a.lo < b.lo ? -1 : 1; }
    return 0;
}

[[nodiscard]] WideUInt128 wide_uint_add(const WideUInt128 &a,
                                        const WideUInt128 &b) noexcept {
    auto lo = a.lo + b.lo;
    auto carry = lo < a.lo ? 1u : 0u;
    return {lo, a.hi + b.hi + carry};
}

[[nodiscard]] WideUInt128 wide_uint_sub(const WideUInt128 &a,
                                        const WideUInt128 &b) noexcept {
    // Requires a >= b.
    auto borrow = a.lo < b.lo ? 1u : 0u;
    return {a.lo - b.lo, a.hi - b.hi - borrow};
}

[[nodiscard]] WideSigned128 wide_from_int64(int64_t value) noexcept {
    if (value == 0) { return {}; }
    auto negative = value < 0;
    auto magnitude = negative ?
                         static_cast<uint64_t>(-(value + 1)) + 1u :
                         static_cast<uint64_t>(value);
    return {negative, {magnitude, 0u}};
}

[[nodiscard]] WideSigned128 wide_add(const WideSigned128 &a,
                                     const WideSigned128 &b) noexcept {
    if (a.negative == b.negative) {
        auto magnitude = wide_uint_add(a.magnitude, b.magnitude);
        return {a.negative && !wide_uint_is_zero(magnitude), magnitude};
    }
    auto cmp = wide_uint_cmp(a.magnitude, b.magnitude);
    if (cmp == 0) { return {}; }
    if (cmp > 0) {
        auto magnitude = wide_uint_sub(a.magnitude, b.magnitude);
        return {a.negative, magnitude};
    }
    auto magnitude = wide_uint_sub(b.magnitude, a.magnitude);
    return {b.negative, magnitude};
}

[[nodiscard]] WideSigned128 wide_mul_int64(int64_t a, int64_t b) noexcept {
    auto a_negative = a < 0;
    auto b_negative = b < 0;
    auto a_mag = a_negative ?
                     static_cast<uint64_t>(-(a + 1)) + 1u :
                     static_cast<uint64_t>(a);
    auto b_mag = b_negative ?
                     static_cast<uint64_t>(-(b + 1)) + 1u :
                     static_cast<uint64_t>(b);
    auto mag = wide_mul_u64(a_mag, b_mag);
    return {(a_negative != b_negative) && !wide_uint_is_zero(mag), mag};
}

[[nodiscard]] bool wide_fits_in_integer_type(const WideSigned128 &value,
                                             uint32_t width,
                                             bool is_signed) noexcept {
    if (width == 0u || width > 64u) { return false; }
    if (wide_uint_is_zero(value.magnitude)) { return true; }
    if (!is_signed) {
        if (value.negative || value.magnitude.hi != 0u) { return false; }
        if (width == 64u) { return true; }
        auto max_value = (uint64_t{1u} << width) - 1u;
        return value.magnitude.lo <= max_value;
    }
    if (value.magnitude.hi != 0u) { return false; }
    auto limit = width == 64u ?
                     (uint64_t{1u} << 63u) :
                     (uint64_t{1u} << (width - 1u));
    if (value.negative) { return value.magnitude.lo <= limit; }
    return value.magnitude.lo <= limit - 1u;
}

[[nodiscard]] bool affine_expr_cannot_wrap(const AffineForm &expr,
                                           uint32_t width,
                                           bool is_signed,
                                           int64_t outer_bound,
                                           int64_t inner_bound) noexcept {
    if (outer_bound <= 0 || inner_bound <= 0) { return false; }
    auto min_value = wide_from_int64(expr.c);
    auto max_value = wide_from_int64(expr.c);
    if (expr.a < 0) {
        min_value = wide_add(min_value,
                             wide_mul_int64(expr.a, outer_bound - 1));
    } else if (expr.a > 0) {
        max_value = wide_add(max_value,
                             wide_mul_int64(expr.a, outer_bound - 1));
    }
    if (expr.b < 0) {
        min_value = wide_add(min_value,
                             wide_mul_int64(expr.b, inner_bound - 1));
    } else if (expr.b > 0) {
        max_value = wide_add(max_value,
                             wide_mul_int64(expr.b, inner_bound - 1));
    }
    return wide_fits_in_integer_type(min_value, width, is_signed) &&
           wide_fits_in_integer_type(max_value, width, is_signed);
}

[[nodiscard]] bool checked_add64(
    int64_t x, int64_t y, int64_t &out) noexcept {
    if (y > 0 && x > std::numeric_limits<int64_t>::max() - y) {
        return false;
    }
    if (y < 0 && x < std::numeric_limits<int64_t>::min() - y) {
        return false;
    }
    out = x + y;
    return true;
}

[[nodiscard]] bool checked_mul64(
    int64_t x, int64_t y, int64_t &out) noexcept {
    constexpr auto max_value = std::numeric_limits<int64_t>::max();
    constexpr auto min_value = std::numeric_limits<int64_t>::min();
    if (x == 0 || y == 0) {
        out = 0;
        return true;
    }
    if (x == min_value || y == min_value) {
        if (x == 1) {
            out = y;
            return true;
        }
        if (y == 1) {
            out = x;
            return true;
        }
        return false;
    }
    if (x > 0) {
        if (y > 0) {
            if (x > max_value / y) { return false; }
        } else {
            if (y < min_value / x) { return false; }
        }
    } else {
        if (y > 0) {
            if (x < min_value / y) { return false; }
        } else {
            if (x < max_value / y) { return false; }
        }
    }
    out = x * y;
    return true;
}

[[nodiscard]] bool add_affine(
    const AffineForm &x, const AffineForm &y, AffineForm &out) noexcept {
    return checked_add64(x.a, y.a, out.a) &&
           checked_add64(x.b, y.b, out.b) &&
           checked_add64(x.c, y.c, out.c);
}

[[nodiscard]] bool negate_affine(
    const AffineForm &x, AffineForm &out) noexcept {
    if (x.a == std::numeric_limits<int64_t>::min() ||
        x.b == std::numeric_limits<int64_t>::min() ||
        x.c == std::numeric_limits<int64_t>::min()) {
        return false;
    }
    out = {-x.a, -x.b, -x.c};
    return true;
}

[[nodiscard]] bool scale_affine(
    const AffineForm &x, int64_t factor, AffineForm &out) noexcept {
    return checked_mul64(x.a, factor, out.a) &&
           checked_mul64(x.b, factor, out.b) &&
           checked_mul64(x.c, factor, out.c);
}

[[nodiscard]] bool multiply_affine(
    const AffineForm &x, const AffineForm &y, AffineForm &out) noexcept {
    auto x_constant = x.a == 0 && x.b == 0;
    auto y_constant = y.a == 0 && y.b == 0;
    if (x_constant) { return scale_affine(y, x.c, out); }
    if (y_constant) { return scale_affine(x, y.c, out); }
    return false;
}

struct AffineParser {
    PhiInst *outer_phi{nullptr};
    PhiInst *inner_phi{nullptr};
    BasicBlock *body{nullptr};
    const Type *type{nullptr};
    luisa::unordered_map<const Instruction *, bool> nodes;
    luisa::vector<AffineForm> node_affines;

    [[nodiscard]] bool parse(Value *value, AffineForm &out,
                             uint32_t depth = 0u) noexcept {
        if (value == nullptr || depth > 32u) { return false; }
        if (value == outer_phi) {
            out = {1, 0, 0};
            return true;
        }
        if (value == inner_phi) {
            out = {0, 1, 0};
            return true;
        }
        if (value->isa<Constant>()) {
            int64_t constant = 0;
            if (!decode_constant_int64(value, constant)) { return false; }
            out = {0, 0, constant};
            return true;
        }
        if (!value->isa<ArithmeticInst>()) { return false; }
        auto *inst = static_cast<ArithmeticInst *>(value);
        if (inst->parent_block() != body || inst->type() != type) {
            return false;
        }
        AffineForm lhs;
        AffineForm rhs;
        switch (inst->op()) {
            case ArithmeticOp::BINARY_ADD: {
                if (inst->operand_count() != 2u ||
                    !parse(inst->operand(0u), lhs, depth + 1u) ||
                    !parse(inst->operand(1u), rhs, depth + 1u) ||
                    !add_affine(lhs, rhs, out)) {
                    return false;
                }
                break;
            }
            case ArithmeticOp::BINARY_SUB: {
                AffineForm negated;
                if (inst->operand_count() != 2u ||
                    !parse(inst->operand(0u), lhs, depth + 1u) ||
                    !parse(inst->operand(1u), rhs, depth + 1u) ||
                    !negate_affine(rhs, negated) ||
                    !add_affine(lhs, negated, out)) {
                    return false;
                }
                break;
            }
            case ArithmeticOp::BINARY_MUL: {
                if (inst->operand_count() != 2u ||
                    !parse(inst->operand(0u), lhs, depth + 1u) ||
                    !parse(inst->operand(1u), rhs, depth + 1u) ||
                    !multiply_affine(lhs, rhs, out)) {
                    return false;
                }
                break;
            }
            case ArithmeticOp::UNARY_MINUS: {
                if (inst->operand_count() != 1u ||
                    !parse(inst->operand(0u), lhs, depth + 1u) ||
                    !negate_affine(lhs, out)) {
                    return false;
                }
                break;
            }
            default: return false;
        }
        if (nodes.emplace(inst, true).second) {
            node_affines.emplace_back(out);
        }
        return true;
    }
};

struct MemoryAccessInfo {
    Instruction *inst{nullptr};
    Value *base{nullptr};
    bool is_write{false};
    AffineForm affine;
    uint32_t element_size{0u};
};

struct AffineBodyInfo {
    AffineParser parser;
    uint32_t index_width{0u};
    bool index_signed{false};
    luisa::vector<AffineForm> checked_affines;
    luisa::vector<MemoryAccessInfo> accesses;
    luisa::vector<Instruction *> geps;
    luisa::vector<Instruction *> memory_insts;
    luisa::unordered_map<const Instruction *, bool> address_nodes;
};

[[nodiscard]] bool parse_local_gep_address(
    Value *pointer, BasicBlock *body, AffineParser &parser,
    Value *&base_out, AffineForm &affine_out,
    Instruction *&gep_out) noexcept {
    if (pointer == nullptr || !pointer->isa<GEPInst>()) { return false; }
    auto *gep = static_cast<GEPInst *>(pointer);
    if (gep->parent_block() != body) { return false; }
    auto *base = gep->base();
    if (base == nullptr || !base->isa<AllocaInst>()) { return false; }
    Value *index = nullptr;
    if (gep->index_count() == 1u) {
        index = gep->index(0u);
    } else if (gep->index_count() == 2u &&
               constant_is_zero_any(gep->index(0u))) {
        index = gep->index(1u);
    } else {
        return false;
    }
    if (!parser.parse(index, affine_out)) { return false; }
    base_out = base;
    gep_out = gep;
    return true;
}

[[nodiscard]] bool analyze_affine_body(
    const NestedLoopInfo &nest, bool restrict_phi_uses,
    AffineBodyInfo &out) noexcept {
    out = {};
    auto *outer_phi = nest.outer_phi;
    auto *inner_phi = nest.inner_phi;
    auto *body = nest.inner_body;
    auto *type = outer_phi->type();
    out.parser.outer_phi = outer_phi;
    out.parser.inner_phi = inner_phi;
    out.parser.body = body;
    out.parser.type = type;
    out.index_width = static_cast<uint32_t>(type->size() * 8u);
    out.index_signed = type->is_int();
    auto *term = body->terminator();
    if (term == nullptr || !term->isa<BranchInst>()) { return false; }
    luisa::unordered_map<const Instruction *, bool> seen_geps;
    for (auto *inst : body->instructions()) {
        if (inst == nullptr) { return false; }
        if (inst == term) { continue; }
        if (inst->isa<PhiInst>()) { return false; }
        switch (inst->derived_instruction_tag()) {
            case DerivedInstructionTag::RESOURCE_READ: {
                auto *read = static_cast<ResourceReadInst *>(inst);
                if (read->op() != ResourceReadOp::BUFFER_READ ||
                    read->operand_count() != 2u ||
                    read->type() == nullptr ||
                    read->type()->size() == 0u) {
                    return false;
                }
                AffineForm affine;
                if (!out.parser.parse(read->operand(1u), affine)) {
                    return false;
                }
                out.accesses.emplace_back(MemoryAccessInfo{
                    .inst = read,
                    .base = read->operand(0u),
                    .is_write = false,
                    .affine = affine,
                    .element_size = static_cast<uint32_t>(
                        read->type()->size())});
                out.memory_insts.emplace_back(read);
                break;
            }
            case DerivedInstructionTag::RESOURCE_WRITE: {
                auto *write = static_cast<ResourceWriteInst *>(inst);
                if (write->op() != ResourceWriteOp::BUFFER_WRITE ||
                    write->operand_count() != 3u) {
                    return false;
                }
                auto *value = write->operand(2u);
                if (value == nullptr || value->type() == nullptr ||
                    value->type()->size() == 0u) {
                    return false;
                }
                AffineForm affine;
                if (!out.parser.parse(write->operand(1u), affine)) {
                    return false;
                }
                out.accesses.emplace_back(MemoryAccessInfo{
                    .inst = write,
                    .base = write->operand(0u),
                    .is_write = true,
                    .affine = affine,
                    .element_size = static_cast<uint32_t>(
                        value->type()->size())});
                out.memory_insts.emplace_back(write);
                break;
            }
            case DerivedInstructionTag::LOAD: {
                auto *load = static_cast<LoadInst *>(inst);
                if (load->type() == nullptr || load->type()->size() == 0u) {
                    return false;
                }
                Value *base = nullptr;
                AffineForm affine;
                Instruction *gep = nullptr;
                if (!parse_local_gep_address(load->variable(), body,
                                             out.parser, base, affine, gep)) {
                    return false;
                }
                if (seen_geps.emplace(gep, true).second) {
                    out.geps.emplace_back(gep);
                }
                out.accesses.emplace_back(MemoryAccessInfo{
                    .inst = load,
                    .base = base,
                    .is_write = false,
                    .affine = affine,
                    .element_size = static_cast<uint32_t>(
                        load->type()->size())});
                out.memory_insts.emplace_back(load);
                break;
            }
            case DerivedInstructionTag::STORE: {
                auto *store = static_cast<StoreInst *>(inst);
                auto *value = store->value();
                if (value == nullptr || value->type() == nullptr ||
                    value->type()->size() == 0u) {
                    return false;
                }
                Value *base = nullptr;
                AffineForm affine;
                Instruction *gep = nullptr;
                if (!parse_local_gep_address(store->variable(), body,
                                             out.parser, base, affine, gep)) {
                    return false;
                }
                if (seen_geps.emplace(gep, true).second) {
                    out.geps.emplace_back(gep);
                }
                out.accesses.emplace_back(MemoryAccessInfo{
                    .inst = store,
                    .base = base,
                    .is_write = true,
                    .affine = affine,
                    .element_size = static_cast<uint32_t>(
                        value->type()->size())});
                out.memory_insts.emplace_back(store);
                break;
            }
            case DerivedInstructionTag::GEP:
                break;// Validated against consumed address GEPs below.
            case DerivedInstructionTag::ARITHMETIC:
            case DerivedInstructionTag::CAST:
                if (!get_memory_info(inst).is_pure()) { return false; }
                break;
            default: return false;
        }
    }
    // Every GEP in the body must be exactly a consumed memory address.
    for (auto *inst : body->instructions()) {
        if (inst == term) { continue; }
        if (inst->isa<GEPInst>()) {
            if (seen_geps.find(inst) == seen_geps.end()) { return false; }
        }
    }
    for (auto &&[node, _] : out.parser.nodes) {
        out.address_nodes.emplace(node, true);
    }
    for (auto &&form : out.parser.node_affines) {
        out.checked_affines.emplace_back(form);
    }
    for (auto &&access : out.accesses) {
        out.checked_affines.emplace_back(access.affine);
    }
    // Validate uses of address arithmetic nodes: only address arithmetic,
    // memory index operands, or GEP indices.
    for (auto &&[node_value, _] : out.parser.nodes) {
        auto *node = const_cast<Instruction *>(node_value);
        for (auto *use : node->use_list()) {
            auto *user = use == nullptr ? nullptr : use->user();
            if (user == nullptr || !user->isa<Instruction>()) {
                return false;
            }
            auto *user_inst = static_cast<Instruction *>(user);
            if (out.parser.nodes.find(user_inst) !=
                out.parser.nodes.end()) {
                continue;
            }
            auto index = operand_use_index(user_inst, use);
            if (user_inst->isa<ResourceReadInst>()) {
                if (index == 1u) { continue; }
                return false;
            }
            if (user_inst->isa<ResourceWriteInst>()) {
                if (index == 1u) { continue; }
                return false;
            }
            if (user_inst->isa<GEPInst>()) {
                if (index >= 1u) { continue; }
                return false;
            }
            return false;
        }
    }
    // Validate GEP uses: only as the variable of a load/store.
    for (auto *gep : out.geps) {
        for (auto *use : gep->use_list()) {
            auto *user = use == nullptr ? nullptr : use->user();
            if (user == nullptr || !user->isa<Instruction>()) {
                return false;
            }
            auto *user_inst = static_cast<Instruction *>(user);
            if (operand_use_index(user_inst, use) != 0u) { return false; }
            if (!user_inst->isa<LoadInst>() &&
                !user_inst->isa<StoreInst>()) {
                return false;
            }
        }
    }
    // Body-defined values must not escape the body block.
    for (auto *inst : body->instructions()) {
        if (inst == term || inst->type() == nullptr ||
            inst->use_list().empty()) {
            continue;
        }
        for (auto *use : inst->use_list()) {
            auto *user = use == nullptr ? nullptr : use->user();
            if (user == nullptr || !user->isa<Instruction>()) {
                return false;
            }
            auto *user_inst = static_cast<Instruction *>(user);
            if (user_inst->parent_block() != body) { return false; }
        }
    }
    auto validate_phi_uses = [&](PhiInst *phi,
                                 bool allow_affine_only) noexcept {
        for (auto *use : phi->use_list()) {
            auto *user = use == nullptr ? nullptr : use->user();
            if (user == nullptr || !user->isa<Instruction>()) {
                return false;
            }
            auto *user_inst = static_cast<Instruction *>(user);
            if (user_inst == nest.outer_cmp ||
                user_inst == nest.outer_inc ||
                user_inst == nest.inner_cmp ||
                user_inst == nest.inner_inc) {
                continue;
            }
            if (out.parser.nodes.find(user_inst) !=
                out.parser.nodes.end()) {
                continue;
            }
            if (!allow_affine_only) {
                // Unroll-and-jam clones arbitrary body expressions; only uses
                // outside the body/control are invalid.
                auto *user_block = user_inst->parent_block();
                if (user_block == body) { continue; }
                return false;
            }
            auto index = operand_use_index(user_inst, use);
            if (user_inst->isa<ResourceReadInst>() && index == 1u) {
                continue;
            }
            if (user_inst->isa<ResourceWriteInst>() && index == 1u) {
                continue;
            }
            if (user_inst->isa<GEPInst>() && index >= 1u) {
                continue;
            }
            return false;
        }
        return true;
    };
    if (!validate_phi_uses(outer_phi, restrict_phi_uses) ||
        !validate_phi_uses(inner_phi, restrict_phi_uses)) {
        return false;
    }
    return true;
}

[[nodiscard]] bool affine_body_cannot_wrap(
    const AffineBodyInfo &info,
    int64_t outer_bound, int64_t inner_bound) noexcept {
    if (info.index_width == 0u || info.index_width > 64u) { return false; }
    for (auto &&form : info.checked_affines) {
        if (!affine_expr_cannot_wrap(form, info.index_width,
                                     info.index_signed,
                                     outer_bound, inner_bound)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool header_comparison_is_exclusive(
    ConditionalBranchInst *branch, ArithmeticInst *comparison) noexcept {
    if (branch == nullptr || comparison == nullptr) { return false; }
    auto *current = branch->condition();
    for (auto depth = 0u; depth < 8u; depth++) {
        if (current == comparison) { return has_single_use(comparison); }
        if (current == nullptr || !current->isa<ArithmeticInst>()) {
            return false;
        }
        auto *arithmetic = static_cast<ArithmeticInst *>(current);
        if (arithmetic->op() != ArithmeticOp::UNARY_BIT_NOT ||
            arithmetic->operand_count() != 1u ||
            arithmetic->type() == nullptr ||
            !arithmetic->type()->is_bool() ||
            !has_single_use(arithmetic)) {
            return false;
        }
        current = arithmetic->operand(0u);
    }
    return current == comparison && has_single_use(comparison);
}

// ---------------------------------------------------------------------------
// loop_flatten
// ---------------------------------------------------------------------------

[[nodiscard]] bool try_flatten(
    FunctionDefinition *definition, const NestedLoopInfo &nest,
    LoopNestOptsInfo &info) noexcept {
    auto *module = definition->parent_module();
    if (module == nullptr) { return false; }
    auto *itype = nest.outer_phi->type();
    int64_t outer_bound = 0;
    int64_t inner_bound = 0;
    if (!decode_constant_int64(nest.outer_bound, outer_bound) ||
        !decode_constant_int64(nest.inner_bound, inner_bound) ||
        outer_bound < 0 || inner_bound < 0) {
        return false;
    }
    {
        auto *outer_branch = nest.outer_header->is_terminated() ?
                                 nest.outer_header->terminator() : nullptr;
        auto *inner_branch = nest.inner_header->is_terminated() ?
                                 nest.inner_header->terminator() : nullptr;
        if (outer_branch == nullptr ||
            !outer_branch->isa<ConditionalBranchInst>() ||
            inner_branch == nullptr ||
            !inner_branch->isa<ConditionalBranchInst>() ||
            !header_comparison_is_exclusive(
                static_cast<ConditionalBranchInst *>(outer_branch),
                nest.outer_cmp) ||
            !header_comparison_is_exclusive(
                static_cast<ConditionalBranchInst *>(inner_branch),
                nest.inner_cmp)) {
            return false;
        }
    }
    auto width = static_cast<uint32_t>(itype->size() * 8u);
    uint64_t limit = 0u;
    if (is_unsigned_integer_type(itype)) {
        limit = width >= 64u ?
                    std::numeric_limits<uint64_t>::max() :
                    (uint64_t{1u} << width) - 1u;
    } else {
        limit = width >= 64u ?
                    static_cast<uint64_t>(
                        std::numeric_limits<int64_t>::max()) :
                    (uint64_t{1u} << (width - 1u)) - 1u;
    }
    auto um = static_cast<uint64_t>(outer_bound);
    auto un = static_cast<uint64_t>(inner_bound);
    uint64_t product = 0u;
    if (um != 0u) {
        if (un > limit / um) { return false; }
        product = um * un;
    }
    auto *body = nest.inner_body;
    auto *term = body->terminator();
    if (term == nullptr || !term->isa<BranchInst>()) { return false; }
    auto inner_bound_matches = [&](Value *value) noexcept {
        int64_t decoded = 0;
        return decode_constant_int64(value, decoded) &&
               decoded == inner_bound;
    };
    // Discover `i * N` multiplications and `i * N + j` linear roots.
    luisa::unordered_map<const Instruction *, bool> mul_set;
    luisa::unordered_map<const Instruction *, bool> root_set;
    luisa::vector<ArithmeticInst *> muls;
    luisa::vector<ArithmeticInst *> roots;
    for (auto *inst : body->instructions()) {
        if (inst == term || !inst->isa<ArithmeticInst>()) { continue; }
        auto *arith = static_cast<ArithmeticInst *>(inst);
        if (arith->op() != ArithmeticOp::BINARY_MUL ||
            arith->operand_count() != 2u || arith->type() != itype) {
            continue;
        }
        auto left_matches =
            arith->operand(0u) == nest.outer_phi &&
            inner_bound_matches(arith->operand(1u));
        auto right_matches =
            arith->operand(1u) == nest.outer_phi &&
            inner_bound_matches(arith->operand(0u));
        if (left_matches || right_matches) {
            mul_set.emplace(arith, true);
            muls.emplace_back(arith);
        }
    }
    auto is_outer_factor = [&](Value *value) noexcept {
        if (value == nest.outer_phi) { return inner_bound == 1; }
        if (value == nullptr || !value->isa<ArithmeticInst>()) {
            return false;
        }
        return mul_set.find(static_cast<ArithmeticInst *>(value)) !=
               mul_set.end();
    };
    for (auto *inst : body->instructions()) {
        if (inst == term || !inst->isa<ArithmeticInst>()) { continue; }
        auto *arith = static_cast<ArithmeticInst *>(inst);
        if (arith->op() != ArithmeticOp::BINARY_ADD ||
            arith->operand_count() != 2u || arith->type() != itype) {
            continue;
        }
        auto first_is_factor = is_outer_factor(arith->operand(0u)) &&
                               arith->operand(1u) == nest.inner_phi;
        auto second_is_factor = is_outer_factor(arith->operand(1u)) &&
                                arith->operand(0u) == nest.inner_phi;
        if (first_is_factor || second_is_factor) {
            root_set.emplace(arith, true);
            roots.emplace_back(arith);
        }
    }
    // Every use of the outer induction must be control or the linear
    // multiplication / add.
    for (auto *use : nest.outer_phi->use_list()) {
        auto *user = use == nullptr ? nullptr : use->user();
        if (user == nullptr || !user->isa<Instruction>()) { return false; }
        auto *user_inst = static_cast<Instruction *>(user);
        if (user_inst == nest.outer_cmp || user_inst == nest.outer_inc) {
            continue;
        }
        if (mul_set.find(user_inst) != mul_set.end()) { continue; }
        if (inner_bound == 1 && root_set.find(user_inst) != root_set.end() &&
            user_inst->parent_block() == body) {
            continue;
        }
        return false;
    }
    // Every use of the inner induction must be control or a linear root.
    for (auto *use : nest.inner_phi->use_list()) {
        auto *user = use == nullptr ? nullptr : use->user();
        if (user == nullptr || !user->isa<Instruction>()) { return false; }
        auto *user_inst = static_cast<Instruction *>(user);
        if (user_inst == nest.inner_cmp || user_inst == nest.inner_inc) {
            continue;
        }
        if (root_set.find(user_inst) != root_set.end() &&
            user_inst->parent_block() == body) {
            continue;
        }
        return false;
    }
    // Each multiplication may only feed linear roots.
    for (auto *mul : muls) {
        for (auto *use : mul->use_list()) {
            auto *user = use == nullptr ? nullptr : use->user();
            if (user == nullptr || !user->isa<Instruction>()) {
                return false;
            }
            auto *user_inst = static_cast<Instruction *>(user);
            if (root_set.find(user_inst) == root_set.end()) {
                return false;
            }
        }
    }
    // Linear roots may not escape the outer loop.
    for (auto *root : roots) {
        for (auto *use : root->use_list()) {
            auto *user = use == nullptr ? nullptr : use->user();
            if (user == nullptr || !user->isa<Instruction>()) {
                return false;
            }
            auto *user_inst = static_cast<Instruction *>(user);
            auto *user_block = user_inst->parent_block();
            if (!loop_contains_block(nest.outer, user_block)) {
                return false;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Mutation
    // -----------------------------------------------------------------------
    auto *product_const = create_integer_constant(module, itype, product);
    if (product_const == nullptr) { return false; }
    luisa::vector<ManagedPtr<Instruction>> dead;
    for (auto *root : roots) {
        luisa::vector<Use *> uses;
        for (auto *use : root->use_list()) { uses.emplace_back(use); }
        for (auto *use : uses) {
            User::set_operand_use_value(use, nest.outer_phi);
        }
    }
    for (auto *root : roots) {
        if (root->use_list().empty()) {
            dead.emplace_back(root->remove_self());
        }
    }
    for (auto *mul : muls) {
        if (mul->use_list().empty()) {
            dead.emplace_back(mul->remove_self());
        }
    }
    nest.outer_cmp->set_operand(nest.outer_bound_operand_index,
                                product_const);
    // Retarget the inner latch increment onto the outer induction.
    auto *inner_inc = nest.inner_inc;
    for (auto i = size_t{0u}; i < inner_inc->operand_count(); i++) {
        if (inner_inc->operand(i) == nest.inner_phi) {
            inner_inc->set_operand(i, nest.outer_phi);
        }
    }
    auto *outer_phi = nest.outer_phi;
    for (auto i = outer_phi->incoming_count(); i-- > 0u;) {
        if (outer_phi->incoming(i).block == nest.outer_latch) {
            outer_phi->remove_incoming(i);
        }
    }
    outer_phi->add_incoming(inner_inc, nest.inner_latch);
    auto *header_branch = static_cast<ConditionalBranchInst *>(
        nest.outer_header->terminator());
    if (header_branch->true_block() == nest.inner_preheader) {
        header_branch->set_true_target(nest.inner_body);
    } else if (header_branch->false_block() == nest.inner_preheader) {
        header_branch->set_false_target(nest.inner_body);
    } else {
        return false;
    }
    static_cast<BranchInst *>(nest.inner_latch->terminator())
        ->set_target_block(nest.outer_header);
    luisa::vector<BasicBlock *> dead_blocks{
        nest.inner_preheader, nest.inner_header, nest.outer_latch};
    erase_blocks(dead_blocks);
    info.flattened_loop_nest_count++;
    return true;
}

// ---------------------------------------------------------------------------
// loop_interchange
// ---------------------------------------------------------------------------

[[nodiscard]] bool memory_base_scale_compatible(
    const MemoryAccessInfo &a, const MemoryAccessInfo &b) noexcept {
    if (a.element_size != b.element_size) { return false; }
    return a.base == b.base;
}

[[nodiscard]] bool try_interchange(
    FunctionDefinition *definition, NestedLoopInfo &nest,
    LoopNestOptsInfo &info) noexcept {
    static_cast<void>(definition);
    auto *itype = nest.outer_phi->type();
    int64_t outer_bound = 0;
    int64_t inner_bound = 0;
    if (!decode_constant_int64(nest.outer_bound, outer_bound) ||
        !decode_constant_int64(nest.inner_bound, inner_bound) ||
        outer_bound <= 0 || inner_bound <= 0) {
        return false;
    }
    {
        auto *outer_branch = nest.outer_header->is_terminated() ?
                                 nest.outer_header->terminator() : nullptr;
        auto *inner_branch = nest.inner_header->is_terminated() ?
                                 nest.inner_header->terminator() : nullptr;
        if (outer_branch == nullptr ||
            !outer_branch->isa<ConditionalBranchInst>() ||
            inner_branch == nullptr ||
            !inner_branch->isa<ConditionalBranchInst>() ||
            !header_comparison_is_exclusive(
                static_cast<ConditionalBranchInst *>(outer_branch),
                nest.outer_cmp) ||
            !header_comparison_is_exclusive(
                static_cast<ConditionalBranchInst *>(inner_branch),
                nest.inner_cmp)) {
            return false;
        }
    }
    AffineBodyInfo body_info;
    if (!analyze_affine_body(nest, true, body_info)) { return false; }
    if (body_info.accesses.empty()) { return false; }
    if (!affine_body_cannot_wrap(body_info, outer_bound, inner_bound)) {
        return false;
    }
    auto M = static_cast<uint64_t>(outer_bound);
    auto N = static_cast<uint64_t>(inner_bound);
    for (auto &&access : body_info.accesses) {
        auto &f = access.affine;
        if (uint64_abs(f.a) != 1u || uint64_abs(f.b) <= 1u) {
            return false; // Storefront stride must drop from > 1 to 1.
        }
        auto g = std::gcd(uint64_abs(f.a), uint64_abs(f.b));
        if (g == 0u) { return false; }
        auto injective =
            (uint64_abs(f.b) / g >= M) ||
            (uint64_abs(f.a) / g >= N);
        if (!injective) { return false; }
    }
    for (size_t u = 0u; u < body_info.accesses.size(); u++) {
        for (size_t v = u + 1u; v < body_info.accesses.size(); v++) {
            auto &&a = body_info.accesses[u];
            auto &&b = body_info.accesses[v];
            if (alias_analysis_query(a.inst, b.inst) ==
                AliasResult::NoAlias) {
                continue;
            }
            if (a.affine.a != b.affine.a ||
                a.affine.b != b.affine.b ||
                a.affine.c != b.affine.c ||
                !memory_base_scale_compatible(a, b)) {
                return false;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Mutation
    // -----------------------------------------------------------------------
    // Swap loop bounds.
    nest.outer_cmp->set_operand(nest.outer_bound_operand_index,
                                nest.inner_bound);
    nest.inner_cmp->set_operand(nest.inner_bound_operand_index,
                                nest.outer_bound);
    // Swap induction-variable leaves in every address computation operand.
    luisa::vector<Instruction *> swap_insts;
    for (auto &&[node, _] : body_info.parser.nodes) {
        swap_insts.emplace_back(const_cast<Instruction *>(node));
    }
    for (auto *gep : body_info.geps) { swap_insts.emplace_back(gep); }
    for (auto *mem : body_info.memory_insts) { swap_insts.emplace_back(mem); }
    for (auto *inst : swap_insts) {
        luisa::vector<Value *> old_values;
        old_values.reserve(inst->operand_count());
        for (auto i = size_t{0u}; i < inst->operand_count(); i++) {
            old_values.emplace_back(inst->operand(i));
        }
        for (auto i = size_t{0u}; i < old_values.size(); i++) {
            auto *old = old_values[i];
            if (old == nest.outer_phi) {
                inst->set_operand(i, nest.inner_phi);
            } else if (old == nest.inner_phi) {
                inst->set_operand(i, nest.outer_phi);
            }
        }
    }
    static_cast<void>(itype);
    info.interchanged_loop_nest_count++;
    return true;
}

// ---------------------------------------------------------------------------
// loop_unroll_and_jam
// ---------------------------------------------------------------------------

[[nodiscard]] bool loop_has_only_supported_unroll_ops(
    const NaturalLoop &loop) noexcept {
    auto scan_block = [&](BasicBlock *block) noexcept {
        if (block == nullptr || !block->is_terminated()) { return false; }
        for (auto *inst : block->instructions()) {
            if (inst == nullptr) { return false; }
            switch (inst->derived_instruction_tag()) {
                case DerivedInstructionTag::PHI:
                case DerivedInstructionTag::ARITHMETIC:
                case DerivedInstructionTag::CAST:
                case DerivedInstructionTag::GEP:
                case DerivedInstructionTag::LOAD:
                case DerivedInstructionTag::STORE:
                    break;
                case DerivedInstructionTag::RESOURCE_READ: {
                    auto op = static_cast<ResourceReadInst *>(inst)->op();
                    if (op == ResourceReadOp::BUFFER_VOLATILE_READ ||
                        op == ResourceReadOp::BYTE_BUFFER_VOLATILE_READ) {
                        return false;
                    }
                    break;
                }
                case DerivedInstructionTag::RESOURCE_WRITE: {
                    auto op = static_cast<ResourceWriteInst *>(inst)->op();
                    if (op == ResourceWriteOp::BUFFER_VOLATILE_WRITE ||
                        op == ResourceWriteOp::BYTE_BUFFER_VOLATILE_WRITE) {
                        return false;
                    }
                    break;
                }
                case DerivedInstructionTag::BRANCH:
                case DerivedInstructionTag::CONDITIONAL_BRANCH:
                    break;
                default:
                    return false;
            }
        }
        return true;
    };
    if (!scan_block(loop.header)) { return false; }
    for (auto *block : loop.body_blocks) {
        if (!scan_block(block)) { return false; }
    }
    return true;
}

[[nodiscard]] bool outer_iteration_memory_independent(
    const MemoryAccessInfo &a, const MemoryAccessInfo &b,
    uint64_t outer_trips, uint64_t inner_trips) noexcept {
    if (alias_analysis_query(a.inst, b.inst) == AliasResult::NoAlias) {
        return true;
    }
    if (a.affine.a != b.affine.a || a.affine.b != b.affine.b ||
        a.affine.c != b.affine.c) {
        return false;
    }
    if (a.element_size != b.element_size) { return false; }
    if (a.base != b.base) { return false; }
    if (a.affine.a == 0) {
        return false;// Address does not change with the outer iteration.
    }
    if (a.affine.b == 0) {
        return true;// Address only changes with the outer iteration.
    }
    auto g = std::gcd(uint64_abs(a.affine.a), uint64_abs(a.affine.b));
    if (g == 0u) { return false; }
    auto no_outer_collision =
        (uint64_abs(a.affine.b) / g >= outer_trips) ||
        (uint64_abs(a.affine.a) / g >= inner_trips);
    return no_outer_collision;
}

[[nodiscard]] bool try_unroll_and_jam(
    FunctionDefinition *definition, const NestedLoopInfo &nest,
    const LoopNestOptsOptions &options, LoopNestOptsInfo &info) noexcept {
    auto *module = definition->parent_module();
    if (module == nullptr) { return false; }
    uint32_t factor = options.unroll_and_jam_factor;
    if (factor < 2u || factor > 8u) { return false; }
    auto *itype = nest.outer_phi->type();
    int64_t outer_bound = 0;
    int64_t inner_bound = 0;
    if (!decode_constant_int64(nest.outer_bound, outer_bound) ||
        !decode_constant_int64(nest.inner_bound, inner_bound) ||
        outer_bound <= 0 || inner_bound <= 0) {
        return false;
    }
    auto outer_trips = static_cast<uint64_t>(outer_bound);
    auto inner_trips = static_cast<uint64_t>(inner_bound);
    if (outer_trips % factor != 0u) { return false; }
    if (!loop_has_only_supported_unroll_ops(nest.outer)) {
        return false;
    }
    AffineBodyInfo body_info;
    if (!analyze_affine_body(nest, false, body_info)) { return false; }
    if (!affine_body_cannot_wrap(body_info, outer_bound, inner_bound)) {
        return false;
    }
    for (size_t u = 0u; u < body_info.accesses.size(); u++) {
        for (size_t v = u; v < body_info.accesses.size(); v++) {
            auto &&a = body_info.accesses[u];
            auto &&b = body_info.accesses[v];
            if (!a.is_write && !b.is_write) { continue; }
            if (!outer_iteration_memory_independent(
                    a, b, outer_trips, inner_trips)) {
                return false;
            }
        }
    }
    if (loop_live_in_regs(nest.outer) >
        static_cast<uint64_t>(options.max_live_in_32b_regs)) {
        return false;
    }
    auto *body = nest.inner_body;
    auto *term = body->terminator();
    if (term == nullptr || !term->isa<BranchInst>()) { return false; }
    luisa::vector<Instruction *> original_insts;
    for (auto *inst : body->instructions()) {
        if (inst == nullptr) { return false; }
        if (inst == term) { continue; }
        original_insts.emplace_back(inst);
    }
    if (original_insts.empty()) { return false; }
    // Pre-create every constant needed by the unrolled copies.
    luisa::vector<Constant *> offset_constants(factor, nullptr);
    for (uint32_t r = 1u; r < factor; r++) {
        offset_constants[r] = create_integer_constant(module, itype, r);
        if (offset_constants[r] == nullptr) { return false; }
    }
    auto *factor_const = create_integer_constant(module, itype, factor);
    if (factor_const == nullptr) { return false; }

    // -----------------------------------------------------------------------
    // Mutation
    // -----------------------------------------------------------------------
    XIRBuilder builder;
    Instruction *insertion = term->prev();
    for (uint32_t r = 1u; r < factor; r++) {
        builder.set_insertion_point(insertion);
        auto *offset = builder.call(
            itype, ArithmeticOp::BINARY_ADD,
            {nest.outer_phi, offset_constants[r]});
        insertion = offset;
        NestCloneValueResolver resolver;
        resolver.map(nest.outer_phi, offset);
        for (auto *inst : original_insts) {
            builder.set_insertion_point(insertion);
            auto *cloned = inst->clone_with_metadata(builder, resolver);
            LUISA_ASSERT(cloned != nullptr,
                         "Unroll-and-jam failed to clone a body instruction.");
            resolver.map(inst, cloned);
            insertion = cloned;
        }
    }
    // Step the outer increment by `factor`.
    auto *outer_inc = nest.outer_inc;
    for (auto i = size_t{0u}; i < outer_inc->operand_count(); i++) {
        if (outer_inc->operand(i) != nest.outer_phi) {
            outer_inc->set_operand(i, factor_const);
        }
    }
    info.unroll_and_jammed_loop_count++;
    return true;
}

// ---------------------------------------------------------------------------
// loop_distribute
// ---------------------------------------------------------------------------

struct SingleLoopInfo {
    NaturalLoop loop;
    BasicBlock *preheader{nullptr};
    BasicBlock *header{nullptr};
    BasicBlock *body{nullptr};
    BasicBlock *latch{nullptr};
    BasicBlock *exit_block{nullptr};
    PhiInst *phi{nullptr};
    Value *start{nullptr};
    Value *bound{nullptr};
    ArithmeticInst *cmp{nullptr};
    ArithmeticInst *inc{nullptr};
    uint32_t bound_operand_index{0u};
};

[[nodiscard]] bool match_single_counted_loop(
    const NaturalLoop &loop, SingleLoopInfo &out) noexcept {
    out = {};
    auto bounds = analyze_loop_bounds(loop);
    if (!bounds.is_valid() || !bounds.normalized_strict_less ||
        !bounds.stride_is_constant || bounds.stride != 1) {
        return false;
    }
    auto *phi = bounds.induction_phi;
    auto *itype = phi->type();
    if (!is_supported_integer_type(itype)) { return false; }
    if (!constant_is_zero(bounds.start_value, itype)) { return false; }
    if (loop.header == nullptr || loop.preheader == nullptr ||
        loop.latches.size() != 1u || loop.exit_edges.size() != 1u) {
        return false;
    }
    auto *header = loop.header;
    auto *preheader = loop.preheader;
    auto *latch = loop.latches.front();
    auto *body = bounds.body_entry;
    auto *exit_block = bounds.exit_block;
    if (body == nullptr || latch == nullptr || exit_block == nullptr ||
        body == header || body == latch || latch == header ||
        exit_block == header || exit_block == body ||
        exit_block == latch) {
        return false;
    }
    if (loop.exit_edges.front().first != header ||
        loop.exit_edges.front().second != exit_block) {
        return false;
    }
    auto exit_preds = block_predecessors(exit_block);
    if (exit_preds.size() != 1u || exit_preds.front() != header) {
        return false;
    }
    if (loop.body_blocks.size() != 2u) { return false; }
    {
        auto saw_body = false;
        auto saw_latch = false;
        for (auto *block : loop.body_blocks) {
            if (block == body) {
                saw_body = true;
            } else if (block == latch) {
                saw_latch = true;
            } else {
                return false;
            }
        }
        if (!saw_body || !saw_latch) { return false; }
    }
    luisa::vector<PhiInst *> phis;
    collect_header_phis(header, phis);
    if (phis.size() != 1u || phis.front() != phi) { return false; }
    if (!block_is_pure_arithmetic(header)) { return false; }
    if (bounds.comparison_inst == nullptr ||
        bounds.comparison_inst->parent_block() != header) {
        return false;
    }
    auto bound_index = bounds.induction_is_lhs ? 1u : 0u;
    auto *bound = bounds.comparison_inst->operand(bound_index);
    if (bound == nullptr || bound->type() != itype) { return false; }
    auto *header_term = header->terminator();
    if (!header_term->isa<ConditionalBranchInst>()) { return false; }
    auto *header_branch = static_cast<ConditionalBranchInst *>(header_term);
    auto true_is_body = header_branch->true_block() == body;
    auto false_is_body = header_branch->false_block() == body;
    auto true_is_exit = header_branch->true_block() == exit_block;
    auto false_is_exit = header_branch->false_block() == exit_block;
    if (!((true_is_body && false_is_exit) ||
          (false_is_body && true_is_exit))) {
        return false;
    }
    if (!body->is_terminated()) { return false; }
    auto *body_term = body->terminator();
    if (!body_term->isa<BranchInst>() ||
        static_cast<BranchInst *>(body_term)->target_block() != latch) {
        return false;
    }
    auto body_preds = block_predecessors(body);
    if (body_preds.size() != 1u || body_preds.front() != header) {
        return false;
    }
    for (auto *inst : body->instructions()) {
        if (inst->isa<PhiInst>()) { return false; }
        if (!inst->isa<PhiInst>()) { break; }
    }
    auto *inc_value = incoming_from(phi, latch);
    if (inc_value == nullptr || !inc_value->isa<ArithmeticInst>()) {
        return false;
    }
    auto *inc = static_cast<ArithmeticInst *>(inc_value);
    auto &latch_insts = latch->instructions();
    if (!latch->is_terminated() ||
        latch_insts.empty() ||
        latch_insts.front() == latch_insts.back() ||
        latch_insts.front()->next() != latch_insts.back() ||
        inc->parent_block() != latch ||
        !is_increment_by_one(inc, phi, itype)) {
        return false;
    }
    auto *latch_term = latch->terminator();
    if (!latch_term->isa<BranchInst>() ||
        static_cast<BranchInst *>(latch_term)->target_block() != header) {
        return false;
    }
    auto latch_preds = block_predecessors(latch);
    if (latch_preds.size() != 1u || latch_preds.front() != body) {
        return false;
    }
    out.loop = loop;
    out.preheader = preheader;
    out.header = header;
    out.body = body;
    out.latch = latch;
    out.exit_block = exit_block;
    out.phi = phi;
    out.start = bounds.start_value;
    out.bound = bound;
    out.cmp = bounds.comparison_inst;
    out.inc = inc;
    out.bound_operand_index = bound_index;
    return true;
}

[[nodiscard]] bool try_distribute(
    FunctionDefinition *definition, const SingleLoopInfo &shape,
    const LoopNestOptsOptions &options, LoopNestOptsInfo &info) noexcept {
    static_cast<void>(definition);
    auto live_in = loop_live_in_regs(shape.loop);
    if (live_in <=
        static_cast<uint64_t>(options.distribute_reg_pressure_threshold_32b)) {
        return false;
    }
    auto *body = shape.body;
    auto *term = body->terminator();
    if (term == nullptr || !term->isa<BranchInst>()) { return false; }
    luisa::vector<Instruction *> body_insts;
    for (auto *inst : body->instructions()) {
        if (inst == nullptr) { return false; }
        if (inst == term) { continue; }
        if (get_memory_info(inst).is_volatile) { return false; }
        switch (inst->derived_instruction_tag()) {
            case DerivedInstructionTag::ARITHMETIC:
            case DerivedInstructionTag::CAST:
            case DerivedInstructionTag::GEP:
                if (!get_memory_info(inst).is_pure()) { return false; }
                break;
            case DerivedInstructionTag::LOAD:
            case DerivedInstructionTag::STORE:
            case DerivedInstructionTag::RESOURCE_READ:
            case DerivedInstructionTag::RESOURCE_WRITE:
                break;
            default: return false;
        }
        body_insts.emplace_back(inst);
    }
    if (body_insts.size() < 2u) { return false; }
    // Body-defined values must stay inside the body.
    for (auto *inst : body_insts) {
        if (inst->type() == nullptr || inst->use_list().empty()) { continue; }
        for (auto *use : inst->use_list()) {
            auto *user = use == nullptr ? nullptr : use->user();
            if (user == nullptr || !user->isa<Instruction>()) {
                return false;
            }
            if (static_cast<Instruction *>(user)->parent_block() != body) {
                return false;
            }
        }
    }
    // The increment may only feed the induction phi.
    for (auto *use : shape.inc->use_list()) {
        auto *user = use == nullptr ? nullptr : use->user();
        if (user == nullptr || !user->isa<Instruction>() ||
            static_cast<Instruction *>(user) != shape.phi) {
            return false;
        }
    }
    // Validate exit PHIs before mutation.
    for (auto *inst : shape.exit_block->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(inst);
        if (phi->incoming_count() != 1u ||
            phi->incoming(0u).block != shape.header) {
            return false;
        }
        auto *old = phi->incoming(0u).value;
        if (old != nullptr && old->isa<Instruction>()) {
            auto *old_inst = static_cast<Instruction *>(old);
            auto *old_block = old_inst->parent_block();
            if (old_block != nullptr &&
                (old_block == shape.header ||
                 loop_contains_block(shape.loop, old_block))) {
                if (old_inst != shape.phi) { return false; }
            }
        }
    }
    // No loop instruction other than the induction phi may have outside uses.
    for (auto *block : {shape.header, shape.body, shape.latch}) {
        for (auto *inst : block->instructions()) {
            if (inst == shape.phi || inst->use_list().empty()) { continue; }
            for (auto *use : inst->use_list()) {
                auto *user = use == nullptr ? nullptr : use->user();
                if (user == nullptr || !user->isa<Instruction>()) {
                    return false;
                }
                auto *user_block =
                    static_cast<Instruction *>(user)->parent_block();
                if (!loop_contains_block(shape.loop, user_block)) {
                    return false;
                }
            }
        }
    }

    // SSA connected components within the body.
    auto n = body_insts.size();
    luisa::unordered_map<const Instruction *, size_t> index_of;
    index_of.reserve(n * 2u + 1u);
    for (auto i = size_t{0u}; i < n; i++) {
        index_of.emplace(body_insts[i], i);
    }
    luisa::vector<size_t> parent(n);
    for (auto i = size_t{0u}; i < n; i++) { parent[i] = i; }
    auto find_root = [&](size_t x) noexcept {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    auto unite = [&](size_t a, size_t b) noexcept {
        a = find_root(a);
        b = find_root(b);
        if (a != b) { parent[b] = a; }
    };
    for (auto i = size_t{0u}; i < n; i++) {
        auto *inst = body_insts[i];
        for (auto k = size_t{0u}; k < inst->operand_count(); k++) {
            auto *operand = inst->operand(k);
            if (operand == nullptr || !operand->isa<Instruction>()) {
                continue;
            }
            auto iter = index_of.find(
                static_cast<const Instruction *>(operand));
            if (iter != index_of.end() && iter->second != i) {
                unite(i, iter->second);
            }
        }
    }
    luisa::unordered_map<size_t, size_t> root_to_component;
    luisa::vector<size_t> component_of(n, SIZE_MAX);
    size_t component_count = 0u;
    for (auto i = size_t{0u}; i < n; i++) {
        auto root = find_root(i);
        auto iter = root_to_component.find(root);
        if (iter == root_to_component.end()) {
            auto component = component_count++;
            root_to_component.emplace(root, component);
            component_of[i] = component;
        } else {
            component_of[i] = iter->second;
        }
    }
    luisa::vector<luisa::vector<Instruction *>> component_memory(
        component_count);
    for (auto i = size_t{0u}; i < n; i++) {
        auto *inst = body_insts[i];
        switch (inst->derived_instruction_tag()) {
            case DerivedInstructionTag::LOAD:
            case DerivedInstructionTag::STORE:
            case DerivedInstructionTag::RESOURCE_READ:
            case DerivedInstructionTag::RESOURCE_WRITE:
                component_memory[component_of[i]].emplace_back(inst);
                break;
            default: break;
        }
    }
    // Components whose memory accesses may alias must stay in the same unit.
    luisa::vector<size_t> component_parent(component_count);
    for (auto i = size_t{0u}; i < component_count; i++) {
        component_parent[i] = i;
    }
    auto find_component = [&](size_t x) noexcept {
        while (component_parent[x] != x) {
            component_parent[x] = component_parent[component_parent[x]];
            x = component_parent[x];
        }
        return x;
    };
    auto unite_component = [&](size_t a, size_t b) noexcept {
        a = find_component(a);
        b = find_component(b);
        if (a != b) { component_parent[b] = a; }
    };
    for (auto a = size_t{0u}; a < component_count; a++) {
        for (auto b = a + 1u; b < component_count; b++) {
            auto conflict = false;
            for (auto *mem_a : component_memory[a]) {
                for (auto *mem_b : component_memory[b]) {
                    if (alias_analysis_query(mem_a, mem_b) !=
                        AliasResult::NoAlias) {
                        conflict = true;
                        break;
                    }
                }
                if (conflict) { break; }
            }
            if (conflict) { unite_component(a, b); }
        }
    }
    luisa::unordered_map<size_t, size_t> root_to_unit;
    luisa::vector<size_t> unit_of_component(component_count, SIZE_MAX);
    size_t unit_count = 0u;
    for (auto i = size_t{0u}; i < component_count; i++) {
        auto root = find_component(i);
        auto iter = root_to_unit.find(root);
        if (iter == root_to_unit.end()) {
            auto unit = unit_count++;
            root_to_unit.emplace(root, unit);
            unit_of_component[i] = unit;
        } else {
            unit_of_component[i] = iter->second;
        }
    }
    luisa::vector<bool> unit_has_memory(unit_count, false);
    for (auto i = size_t{0u}; i < component_count; i++) {
        if (!component_memory[i].empty()) {
            unit_has_memory[unit_of_component[i]] = true;
        }
    }
    size_t first_memory_unit = SIZE_MAX;
    size_t memory_unit_count = 0u;
    for (auto u = size_t{0u}; u < unit_count; u++) {
        if (unit_has_memory[u]) {
            if (first_memory_unit == SIZE_MAX) { first_memory_unit = u; }
            memory_unit_count++;
        }
    }
    if (memory_unit_count < 2u) { return false; }
    luisa::vector<bool> unit_in_s2(unit_count, false);
    for (auto u = size_t{0u}; u < unit_count; u++) {
        if (unit_has_memory[u] && u != first_memory_unit) {
            unit_in_s2[u] = true;
        }
    }
    luisa::vector<Instruction *> s2_insts;
    for (auto i = size_t{0u}; i < n; i++) {
        auto unit = unit_of_component[component_of[i]];
        if (unit_in_s2[unit]) {
            s2_insts.emplace_back(body_insts[i]);
        }
    }
    if (s2_insts.empty() || s2_insts.size() == n) { return false; }

    // -----------------------------------------------------------------------
    // Mutation: split into two sequential loops.
    // -----------------------------------------------------------------------
    auto *ph2 = definition->create_basic_block();
    ph2->set_name("loop_distribute_ph");
    auto *h2 = definition->create_basic_block();
    h2->set_name("loop_distribute_header");
    auto *b2 = definition->create_basic_block();
    b2->set_name("loop_distribute_body");
    auto *l2 = definition->create_basic_block();
    l2->set_name("loop_distribute_latch");
    auto *itype = shape.phi->type();
    XIRBuilder builder;
    builder.set_insertion_point(h2);
    auto *i2 = builder.phi(itype);
    NestCloneValueResolver resolver;
    resolver.map(shape.phi, i2);
    resolver.map(shape.body, b2);
    auto *original_header_term = shape.header->terminator();
    for (auto *inst : shape.header->instructions()) {
        if (inst->isa<PhiInst>()) { continue; }
        auto *cloned = inst->clone_with_metadata(builder, resolver);
        LUISA_ASSERT(cloned != nullptr,
                     "Loop distribution failed to clone the header.");
        if (inst != original_header_term) {
            resolver.map(inst, cloned);
        }
    }
    builder.set_insertion_point(b2);
    for (auto *inst : s2_insts) {
        auto *cloned = inst->clone_with_metadata(builder, resolver);
        LUISA_ASSERT(cloned != nullptr,
                     "Loop distribution failed to clone body instructions.");
        resolver.map(inst, cloned);
    }
    auto *b2_term = builder.br(l2);
    static_cast<void>(b2_term);
    builder.set_insertion_point(l2);
    auto *inc2 = shape.inc->clone_with_metadata(builder, resolver);
    LUISA_ASSERT(inc2 != nullptr,
                 "Loop distribution failed to clone the increment.");
    builder.br(h2);
    builder.set_insertion_point(ph2);
    builder.br(h2);
    i2->add_incoming(shape.start, ph2);
    i2->add_incoming(inc2, l2);
    // Retarget the original loop's exit edge to the second loop's preheader.
    auto *original_header_branch =
        static_cast<ConditionalBranchInst *>(original_header_term);
    if (original_header_branch->true_block() == shape.exit_block) {
        original_header_branch->set_true_target(ph2);
    } else {
        original_header_branch->set_false_target(ph2);
    }
    // Merge exit PHIs from the second loop header.
    for (auto *inst : shape.exit_block->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(inst);
        auto *old = phi->incoming(0u).value;
        auto *new_value = old == shape.phi ?
                              static_cast<Value *>(i2) :
                              old;
        phi->set_incoming(0u, new_value, h2);
    }
    // Replace remaining outside uses of the original induction phi.
    {
        luisa::vector<Use *> outside_uses;
        for (auto *use : shape.phi->use_list()) {
            auto *user = use == nullptr ? nullptr : use->user();
            if (user == nullptr || !user->isa<Instruction>()) {
                continue;
            }
            auto *user_block =
                static_cast<Instruction *>(user)->parent_block();
            if (!loop_contains_block(shape.loop, user_block)) {
                outside_uses.emplace_back(use);
            }
        }
        for (auto *use : outside_uses) {
            User::set_operand_use_value(use, i2);
        }
    }
    // Remove the cloned-from second-chain instructions from the first body.
    luisa::vector<ManagedPtr<Instruction>> dead;
    for (auto *inst : s2_insts) {
        if (inst->parent_block() == shape.body) {
            dead.emplace_back(inst->remove_self());
        }
    }
    info.distributed_loop_count++;
    return true;
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

void run_on_definition(
    FunctionDefinition *definition,
    const LoopNestOptsOptions &options,
    LoopNestOptsInfo &info) noexcept {
    if (definition == nullptr) { return; }
    if (contains_structured_control_flow(definition)) {
        LUISA_WARNING_WITH_LOCATION(
            "Loop nest transforms rejected structured CFG; run "
            "destructure_cfg first. IR was left unchanged.");
        return;
    }
    if (contains_coro_ops(definition)) {
        LUISA_WARNING_WITH_LOCATION(
            "Loop nest transforms rejected coroutine control flow; IR was "
            "left unchanged.");
        return;
    }
    if (!function_may_have_loops(definition)) { return; }
    for (auto iteration = 0u; iteration < 64u; iteration++) {
        auto dom_tree = compute_dom_tree(definition);
        auto loops = discover_natural_loops(definition, dom_tree);
        if (loops.empty()) { break; }
        auto transformed = false;
        for (auto &inner : loops) {
            if (inner.header == nullptr ||
                loop_has_nested_loop(loops, inner)) {
                continue;
            }
            if (options.enable_flatten || options.enable_interchange ||
                options.enable_unroll_and_jam) {
                auto *enclosing = find_enclosing_loop(loops, inner);
                if (enclosing != nullptr) {
                    NestedLoopInfo nest;
                    if (match_nested_loop_pair(*enclosing, inner,
                                               dom_tree, nest)) {
                        if (options.enable_flatten &&
                            try_flatten(definition, nest, info)) {
                            transformed = true;
                            break;
                        }
                        if (options.enable_interchange &&
                            try_interchange(definition, nest, info)) {
                            transformed = true;
                            break;
                        }
                        if (options.enable_unroll_and_jam &&
                            try_unroll_and_jam(definition, nest,
                                               options, info)) {
                            transformed = true;
                            break;
                        }
                    }
                }
            }
            if (options.enable_distribute) {
                SingleLoopInfo shape;
                if (match_single_counted_loop(inner, shape) &&
                    try_distribute(definition, shape, options, info)) {
                    transformed = true;
                    break;
                }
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
                "Loop nest transforms rejected a module containing structured "
                "CFG; the entire module was left unchanged.");
            return false;
        }
        if (contains_coro_ops(definition)) {
            LUISA_WARNING_WITH_LOCATION(
                "Loop nest transforms rejected a module containing coroutine "
                "control flow; the entire module was left unchanged.");
            return false;
        }
    }
    return true;
}

}// namespace loop_nest_opts_detail

LoopNestOptsInfo loop_nest_opts_pass_run_on_function(
    Function *function, LoopNestOptsOptions options,
    PassReport *report) noexcept {
    LoopNestOptsInfo info;
    loop_nest_opts_detail::run_on_definition(
        function == nullptr ? nullptr : function->definition(),
        options, info);
    if (report != nullptr) {
        report->set("flattened_loop_nest",
                    info.flattened_loop_nest_count);
        report->set("interchanged_loop_nest",
                    info.interchanged_loop_nest_count);
        report->set("unroll_and_jammed_loop",
                    info.unroll_and_jammed_loop_count);
        report->set("distributed_loop", info.distributed_loop_count);
    }
    return info;
}

LoopNestOptsInfo loop_nest_opts_pass_run_on_module(
    Module *module, LoopNestOptsOptions options,
    PassReport *report) noexcept {
    LoopNestOptsInfo info;
    if (loop_nest_opts_detail::preflight_module(module) &&
        module != nullptr) {
        for (auto *function : module->function_list()) {
            loop_nest_opts_detail::run_on_definition(
                function == nullptr ? nullptr : function->definition(),
                options, info);
        }
    }
    if (report != nullptr) {
        report->set("flattened_loop_nest",
                    info.flattened_loop_nest_count);
        report->set("interchanged_loop_nest",
                    info.interchanged_loop_nest_count);
        report->set("unroll_and_jammed_loop",
                    info.unroll_and_jammed_loop_count);
        report->set("distributed_loop", info.distributed_loop_count);
    }
    return info;
}

}// namespace luisa::compute::xir
