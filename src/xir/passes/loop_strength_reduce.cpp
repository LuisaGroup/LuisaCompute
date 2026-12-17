#include <luisa/xir/passes/loop_strength_reduce.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/scalar_evolution.h>
#include <luisa/xir/passes/dom_tree.h>

#include <algorithm>

#include <luisa/core/stl/format.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/core/logging.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/module.h>
#include <luisa/xir/special_register.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/undefined.h>

#include "helpers.h"
#include "natural_loop.h"

namespace luisa::compute::xir {

namespace loop_strength_reduce_detail {

// ---------------------------------------------------------------------------
// Small scalar helpers
// ---------------------------------------------------------------------------

[[nodiscard]] bool is_scalar_integer_type(const Type *type) noexcept {
    return type != nullptr && (type->is_int() || type->is_uint());
}

[[nodiscard]] uint32_t integer_bit_width(const Type *type) noexcept {
    if (!is_scalar_integer_type(type)) { return 0u; }
    return static_cast<uint32_t>(type->size() * 8u);
}

[[nodiscard]] uint64_t width_mask(uint32_t width) noexcept {
    if (width >= 64u) { return ~uint64_t{0u}; }
    return (uint64_t{1u} << width) - 1u;
}

[[nodiscard]] bool decode_constant_bits(const Value *value, uint64_t &bits) noexcept {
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

[[nodiscard]] bool decode_scev_constant_bits(const SCEV *scev, uint64_t &bits) noexcept {
    if (scev == nullptr || scev->kind() != SCEV::Kind::CONSTANT) { return false; }
    auto *constant = static_cast<const SCEVConstant *>(scev)->constant();
    return decode_constant_bits(constant, bits);
}

[[nodiscard]] Constant *make_integer_constant(Module *module, const Type *type,
                                              uint64_t bits) noexcept {
    if (module == nullptr || type == nullptr) { return nullptr; }
    switch (type->tag()) {
        case Type::Tag::INT8: {
            auto v = static_cast<int8_t>(bits);
            return module->create_constant(type, &v);
        }
        case Type::Tag::UINT8: {
            auto v = static_cast<uint8_t>(bits);
            return module->create_constant(type, &v);
        }
        case Type::Tag::INT16: {
            auto v = static_cast<int16_t>(bits);
            return module->create_constant(type, &v);
        }
        case Type::Tag::UINT16: {
            auto v = static_cast<uint16_t>(bits);
            return module->create_constant(type, &v);
        }
        case Type::Tag::INT32: {
            auto v = static_cast<int32_t>(bits);
            return module->create_constant(type, &v);
        }
        case Type::Tag::UINT32: {
            auto v = static_cast<uint32_t>(bits);
            return module->create_constant(type, &v);
        }
        case Type::Tag::INT64: {
            auto v = static_cast<int64_t>(bits);
            return module->create_constant(type, &v);
        }
        case Type::Tag::UINT64: {
            auto v = bits;
            return module->create_constant(type, &v);
        }
        default: return nullptr;
    }
}

[[nodiscard]] bool contains_coro_control_flow(FunctionDefinition *def) noexcept {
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

[[nodiscard]] luisa::string type_key(const Type *type) noexcept {
    if (type == nullptr) { return "?"; }
    auto sign = type->is_int() ? "i" : type->is_uint() ? "u" : "x";
    return luisa::format("{}{}", sign, type->size() * 8u);
}

// Deterministic structural key for an arbitrary scalar SCEV. Operand order of
// commutative ADD/MUL nodes is normalized so two syntactically different but
// algebraically identical base expressions share one LSR group.
void append_scev_key(const SCEV *scev, luisa::string &out, uint32_t depth = 0u) noexcept {
    if (depth > 24u) {
        out.append("?");
        return;
    }
    if (scev == nullptr) {
        out.append("0");
        return;
    }
    switch (scev->kind()) {
        case SCEV::Kind::UNKNOWN: {
            auto *value = static_cast<const SCEVUnknown *>(scev)->value();
            out.append(luisa::format("u{:x}", reinterpret_cast<uintptr_t>(value)));
            return;
        }
        case SCEV::Kind::CONSTANT: {
            uint64_t bits = 0u;
            static_cast<void>(decode_scev_constant_bits(scev, bits));
            out.append(luisa::format("{}:{}", type_key(scev->type()), bits));
            return;
        }
        case SCEV::Kind::ADD:
        case SCEV::Kind::MUL: {
            auto is_add = scev->kind() == SCEV::Kind::ADD;
            auto span = is_add ?
                            static_cast<const SCEVAddExpr *>(scev)->operands() :
                            static_cast<const SCEVMulExpr *>(scev)->operands();
            luisa::vector<luisa::string> child_keys;
            child_keys.reserve(span.size());
            for (auto *child : span) {
                luisa::string key;
                append_scev_key(child, key, depth + 1u);
                child_keys.emplace_back(std::move(key));
            }
            std::sort(child_keys.begin(), child_keys.end());
            out.append(is_add ? "(+:" : "(*:");
            for (size_t i = 0u; i < child_keys.size(); ++i) {
                if (i != 0u) { out.append(","); }
                out.append(child_keys[i]);
            }
            out.append(")");
            return;
        }
        default: {
            out.append(luisa::format("op{}", static_cast<int>(scev->kind())));
            return;
        }
    }
}

// ---------------------------------------------------------------------------
// SCEV decomposition / preheader materialization
// ---------------------------------------------------------------------------

struct SCEVMaterializeContext {
    Module *module{nullptr};
    BasicBlock *preheader{nullptr};
    const DomTree *dom{nullptr};
    const NaturalLoop *loop{nullptr};
    const Type *type{nullptr};
    XIRBuilder *builder{nullptr};
};

[[nodiscard]] bool value_dominates_preheader(Value *value,
                                             const SCEVMaterializeContext &ctx) noexcept {
    if (value == nullptr) { return false; }
    if (value->isa<Constant>() || value->isa<Argument>() ||
        value->isa<SpecialRegister>()) {
        return true;
    }
    if (!value->isa<Instruction>()) { return false; }
    auto *inst = static_cast<Instruction *>(value);
    auto *block = inst->parent_block();
    if (block == nullptr || ctx.loop == nullptr || ctx.loop->contains(block)) {
        return false;
    }
    if (block == ctx.preheader) { return true; }
    return ctx.dom != nullptr && ctx.dom->dominates(block, ctx.preheader);
}

[[nodiscard]] bool can_materialize_in_preheader(const SCEV *scev,
                                                const SCEVMaterializeContext &ctx,
                                                uint32_t depth = 0u) noexcept {
    if (scev == nullptr || depth > 24u || ctx.type == nullptr) { return false; }
    if (scev->type() != ctx.type) { return false; }
    switch (scev->kind()) {
        case SCEV::Kind::CONSTANT: {
            auto *constant = static_cast<const SCEVConstant *>(scev)->constant();
            uint64_t bits = 0u;
            return constant != nullptr && constant->type() == ctx.type &&
                   decode_constant_bits(constant, bits);
        }
        case SCEV::Kind::UNKNOWN: {
            auto *value = static_cast<const SCEVUnknown *>(scev)->value();
            return value_dominates_preheader(value, ctx) &&
                   value->type() == ctx.type;
        }
        case SCEV::Kind::ADD: {
            auto ops = static_cast<const SCEVAddExpr *>(scev)->operands();
            if (ops.empty()) { return false; }
            for (auto *op : ops) {
                if (!can_materialize_in_preheader(op, ctx, depth + 1u)) {
                    return false;
                }
            }
            return true;
        }
        case SCEV::Kind::MUL: {
            auto ops = static_cast<const SCEVMulExpr *>(scev)->operands();
            if (ops.empty()) { return false; }
            for (auto *op : ops) {
                if (!can_materialize_in_preheader(op, ctx, depth + 1u)) {
                    return false;
                }
            }
            return true;
        }
        default: return false;
    }
}

[[nodiscard]] Value *materialize_in_preheader(const SCEV *scev,
                                              const SCEVMaterializeContext &ctx,
                                              uint32_t depth = 0u) noexcept {
    if (scev == nullptr || ctx.builder == nullptr || depth > 24u) {
        return nullptr;
    }
    if (scev->type() != ctx.type) { return nullptr; }
    switch (scev->kind()) {
        case SCEV::Kind::CONSTANT: {
            // Re-intern the constant through the module: SCEV synthesis may
            // hold analysis-owned detached constants that die with the
            // SCEVAnalysis and must never be leaked into the IR as operands.
            uint64_t bits = 0u;
            if (!decode_scev_constant_bits(scev, bits)) { return nullptr; }
            auto *constant = make_integer_constant(ctx.module, ctx.type, bits);
            if (constant == nullptr || constant->type() != ctx.type) { return nullptr; }
            return constant;
        }
        case SCEV::Kind::UNKNOWN: {
            auto *value = static_cast<const SCEVUnknown *>(scev)->value();
            if (!value_dominates_preheader(value, ctx) ||
                value->type() != ctx.type) {
                return nullptr;
            }
            return value;
        }
        case SCEV::Kind::ADD: {
            auto ops = static_cast<const SCEVAddExpr *>(scev)->operands();
            if (ops.empty()) { return nullptr; }
            Value *acc = nullptr;
            for (auto *op : ops) {
                auto *value = materialize_in_preheader(op, ctx, depth + 1u);
                if (value == nullptr) { return nullptr; }
                if (acc == nullptr) {
                    acc = value;
                } else {
                    acc = ctx.builder->call(ctx.type, ArithmeticOp::BINARY_ADD,
                                            {acc, value});
                }
            }
            return acc;
        }
        case SCEV::Kind::MUL: {
            auto ops = static_cast<const SCEVMulExpr *>(scev)->operands();
            if (ops.empty()) { return nullptr; }
            Value *acc = nullptr;
            for (auto *op : ops) {
                auto *value = materialize_in_preheader(op, ctx, depth + 1u);
                if (value == nullptr) { return nullptr; }
                if (acc == nullptr) {
                    acc = value;
                } else {
                    acc = ctx.builder->call(ctx.type, ArithmeticOp::BINARY_MUL,
                                            {acc, value});
                }
            }
            return acc;
        }
        default: return nullptr;
    }
}

struct StartDecomposition {
    luisa::vector<const SCEV *> base_terms;
    uint64_t offset_bits{0u};
};

// Flattens additive constants out of the recurrence start expression.
[[nodiscard]] bool decompose_start(const SCEV *start, const Type *type,
                                   StartDecomposition &out) noexcept {
    if (start == nullptr || type == nullptr) { return false; }
    auto width = integer_bit_width(type);
    if (width == 0u) { return false; }
    auto mask = width_mask(width);
    out = {};
    luisa::vector<const SCEV *> pending{start};
    auto guard = 0u;
    while (!pending.empty()) {
        if (guard++ > 256u) { return false; }
        auto *scev = pending.back();
        pending.pop_back();
        if (scev == nullptr) { return false; }
        if (scev->kind() == SCEV::Kind::ADD) {
            auto ops = static_cast<const SCEVAddExpr *>(scev)->operands();
            for (auto *op : ops) { pending.emplace_back(op); }
            continue;
        }
        if (scev->kind() == SCEV::Kind::CONSTANT) {
            uint64_t bits = 0u;
            if (!decode_scev_constant_bits(scev, bits)) { return false; }
            out.offset_bits = (out.offset_bits + bits) & mask;
            continue;
        }
        if (scev->type() != type) { return false; }
        out.base_terms.emplace_back(scev);
    }
    return true;
}

[[nodiscard]] luisa::string build_group_key(const Type *type,
                                            const luisa::vector<const SCEV *> &base_terms,
                                            const SCEV *stride) noexcept {
    luisa::vector<luisa::string> term_keys;
    term_keys.reserve(base_terms.size());
    for (auto *term : base_terms) {
        luisa::string key;
        append_scev_key(term, key);
        term_keys.emplace_back(std::move(key));
    }
    std::sort(term_keys.begin(), term_keys.end());
    luisa::string result = type_key(type);
    result.append("|b:");
    for (size_t i = 0u; i < term_keys.size(); ++i) {
        if (i != 0u) { result.append(","); }
        result.append(term_keys[i]);
    }
    result.append("|s:");
    append_scev_key(stride, result);
    return result;
}

// ---------------------------------------------------------------------------
// Expression analysis
// ---------------------------------------------------------------------------

[[nodiscard]] bool is_loop_variant(Value *value, const NaturalLoop &loop,
                                   luisa::unordered_map<const Value *, bool> &memo) noexcept {
    if (value == nullptr) { return false; }
    if (auto iter = memo.find(value); iter != memo.end()) {
        return iter->second;
    }
    auto result = false;
    if (value->isa<Constant>() || value->isa<Argument>() ||
        value->isa<SpecialRegister>() || value->isa<Undefined>()) {
        result = false;
    } else if (value->isa<BasicBlock>() || value->isa<Function>()) {
        result = false;
    } else if (value->isa<Instruction>()) {
        auto *inst = static_cast<Instruction *>(value);
        auto *block = inst->parent_block();
        if (block == nullptr || !loop.contains(block)) {
            result = false;
        } else if (inst->isa<PhiInst>()) {
            result = true;
        } else if (inst->isa<ArithmeticInst>() || inst->isa<CastInst>()) {
            for (auto i = 0u; i < inst->operand_count(); ++i) {
                if (is_loop_variant(inst->operand(i), loop, memo)) {
                    result = true;
                    break;
                }
            }
        } else if (inst->isa<GEPInst>()) {
            auto *gep = static_cast<GEPInst *>(inst);
            result = is_loop_variant(gep->base(), loop, memo);
            for (auto i = 0u; !result && i < gep->index_count(); ++i) {
                result = is_loop_variant(gep->index(i), loop, memo);
            }
        } else {
            // Loads, atomics, calls, and other effects are conservatively
            // considered loop-variant.
            result = true;
        }
    }
    memo.emplace(value, result);
    return result;
}

void collect_expression_nodes(Value *root, const NaturalLoop &loop,
                              luisa::vector<Instruction *> &nodes,
                              luisa::unordered_set<Instruction *> &visited) noexcept {
    if (root == nullptr || !root->isa<Instruction>()) { return; }
    auto *inst = static_cast<Instruction *>(root);
    auto *block = inst->parent_block();
    if (block == nullptr || !loop.contains(block)) { return; }
    if (inst->isa<PhiInst>()) { return; }
    if (!inst->isa<ArithmeticInst>() && !inst->isa<CastInst>()) { return; }
    if (!visited.emplace(inst).second) { return; }
    nodes.emplace_back(inst);
    for (auto i = 0u; i < inst->operand_count(); ++i) {
        collect_expression_nodes(inst->operand(i), loop, nodes, visited);
    }
}

[[nodiscard]] bool is_simple_header_phi_plus_const(Value *value,
                                                   const NaturalLoop &loop) noexcept {
    if (value == nullptr || !value->isa<Instruction>()) { return false; }
    auto *inst = static_cast<Instruction *>(value);
    if (inst->isa<PhiInst>() && inst->parent_block() == loop.header) {
        return true;
    }
    if (!inst->isa<ArithmeticInst>()) { return false; }
    auto *arith = static_cast<ArithmeticInst *>(inst);
    if (arith->operand_count() != 2u) { return false; }
    if (arith->op() != ArithmeticOp::BINARY_ADD &&
        arith->op() != ArithmeticOp::BINARY_SUB) {
        return false;
    }
    auto is_header_phi = [&](Value *v) noexcept {
        return v != nullptr && v->isa<PhiInst>() &&
               static_cast<Instruction *>(v)->parent_block() == loop.header;
    };
    auto is_constant = [&](Value *v) noexcept {
        return v != nullptr && v->isa<Constant>();
    };
    if (is_header_phi(arith->operand(0u)) && is_constant(arith->operand(1u))) {
        return true;
    }
    if (arith->op() == ArithmeticOp::BINARY_ADD &&
        is_header_phi(arith->operand(1u)) && is_constant(arith->operand(0u))) {
        return true;
    }
    return false;
}

// Collects index-like scalar integer operand uses of memory/addressing
// instructions inside the loop.
void collect_index_uses(Instruction *inst, luisa::vector<Use *> &out) noexcept {
    auto add_if_scalar_integer = [&](Use *use) noexcept {
        auto *value = use == nullptr ? nullptr : use->value();
        if (value == nullptr || value->type() == nullptr) { return; }
        auto *type = value->type();
        if (!is_scalar_integer_type(type)) { return; }
        auto size = type->size();
        if (size != 1u && size != 2u && size != 4u && size != 8u) { return; }
        out.emplace_back(use);
    };
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::GEP: {
            auto *gep = static_cast<GEPInst *>(inst);
            for (auto *use : gep->index_uses()) { add_if_scalar_integer(use); }
            break;
        }
        case DerivedInstructionTag::ATOMIC: {
            auto *atomic = static_cast<AtomicInst *>(inst);
            for (auto *use : atomic->index_uses()) { add_if_scalar_integer(use); }
            break;
        }
        case DerivedInstructionTag::RESOURCE_READ: {
            for (auto i = 0u; i < inst->operand_count(); ++i) {
                add_if_scalar_integer(inst->operand_use(i));
            }
            break;
        }
        case DerivedInstructionTag::RESOURCE_WRITE: {
            auto count = inst->operand_count();
            if (count == 0u) { break; }
            // The trailing operand is the stored value for buffer/texture/
            // bindless/device-address writes.
            for (auto i = 0u; i + 1u < count; ++i) {
                add_if_scalar_integer(inst->operand_use(i));
            }
            break;
        }
        default: break;
    }
}

// Deterministic reverse post-order of the blocks contained in the loop.
[[nodiscard]] luisa::vector<BasicBlock *> ordered_loop_blocks(
    const NaturalLoop &loop) noexcept {
    luisa::vector<BasicBlock *> post;
    luisa::unordered_set<BasicBlock *> visited;
    auto visit = [&](auto &&self, BasicBlock *block) noexcept -> void {
        if (block == nullptr || !loop.contains(block)) { return; }
        if (!visited.emplace(block).second) { return; }
        block->traverse_successors(false, [&](BasicBlock *successor) noexcept {
            if (successor != nullptr && loop.contains(successor)) {
                self(self, successor);
            }
        });
        post.emplace_back(block);
    };
    visit(visit, loop.header);
    std::reverse(post.begin(), post.end());
    return post;
}

// ---------------------------------------------------------------------------
// Candidate collection / grouping
// ---------------------------------------------------------------------------

struct Candidate {
    Use *use{nullptr};
    Instruction *user{nullptr};
    BasicBlock *user_block{nullptr};
    Value *index_value{nullptr};
    uint64_t offset_bits{0u};
    size_t order{0u};
    luisa::vector<Instruction *> expr_nodes;
};

struct Group {
    const Type *type{nullptr};
    luisa::vector<const SCEV *> base_terms;
    const SCEV *stride{nullptr};
    luisa::string key;
    luisa::vector<size_t> candidates;
    uint32_t eliminated_mul{0u};
    uint32_t eliminated_shift{0u};
    uint32_t eliminated_add{0u};
    size_t score{0u};
    size_t first_order{0u};
    bool profitable{false};
};

[[nodiscard]] bool evaluate_group_profitability(
    Group &group, const luisa::vector<Candidate> &candidates,
    const NaturalLoop &loop,
    luisa::unordered_map<const Value *, bool> &variant_memo) noexcept {
    luisa::unordered_set<Use *> candidate_uses;
    luisa::unordered_set<Instruction *> node_set;
    luisa::vector<Instruction *> nodes;
    for (auto candidate_index : group.candidates) {
        auto &candidate = candidates[candidate_index];
        candidate_uses.emplace(candidate.use);
        for (auto *node : candidate.expr_nodes) {
            if (node_set.emplace(node).second) { nodes.emplace_back(node); }
        }
    }
    luisa::unordered_set<Instruction *> dead;
    for (auto *node : node_set) { dead.emplace(node); }
    auto changed = true;
    luisa::vector<Instruction *> to_remove;
    while (changed) {
        changed = false;
        to_remove.clear();
        for (auto *node : dead) {
            auto live = false;
            for (auto *use : node->use_list()) {
                if (candidate_uses.contains(use)) { continue; }
                auto *user = use->user();
                if (user != nullptr && user->isa<Instruction>()) {
                    auto *user_inst = static_cast<Instruction *>(user);
                    if (dead.contains(user_inst)) { continue; }
                }
                live = true;
                break;
            }
            if (live) { to_remove.emplace_back(node); }
        }
        for (auto *node : to_remove) {
            if (dead.erase(node) != 0u) { changed = true; }
        }
    }
    group.eliminated_mul = 0u;
    group.eliminated_shift = 0u;
    group.eliminated_add = 0u;
    for (auto *node : dead) {
        if (!is_loop_variant(node, loop, variant_memo)) { continue; }
        if (!node->isa<ArithmeticInst>()) { continue; }
        auto *arith = static_cast<ArithmeticInst *>(node);
        switch (arith->op()) {
            case ArithmeticOp::BINARY_MUL: ++group.eliminated_mul; break;
            case ArithmeticOp::BINARY_SHIFT_LEFT: ++group.eliminated_shift; break;
            case ArithmeticOp::BINARY_ADD:
            case ArithmeticOp::BINARY_SUB: ++group.eliminated_add; break;
            default: break;
        }
    }
    group.profitable = group.eliminated_mul >= 1u ||
                       group.eliminated_add >= 2u ||
                       (group.eliminated_shift >= 1u && group.eliminated_add >= 1u);
    group.score = static_cast<size_t>(group.eliminated_mul) * 8u +
                  static_cast<size_t>(group.eliminated_shift) * 4u +
                  static_cast<size_t>(group.eliminated_add);
    return group.profitable;
}

struct BlockRewritePlan {
    BasicBlock *block{nullptr};
    Instruction *anchor{nullptr};
    luisa::vector<size_t> candidate_indices;
};

[[nodiscard]] bool try_strength_reduce_loop(
    FunctionDefinition *def, const NaturalLoop &loop,
    const DomTree &dom, SCEVAnalysis &analysis,
    LoopStrengthReduceOptions options, LoopStrengthReduceInfo &info) noexcept {
    if (def == nullptr || loop.header == nullptr || loop.preheader == nullptr ||
        loop.latches.size() != 1u) {
        return false;
    }
    auto *header = loop.header;
    auto *preheader = loop.preheader;
    auto *latch = loop.latches.front();
    if (latch == nullptr || preheader->parent_function() != def ||
        latch->parent_function() != def) {
        return false;
    }
    if (!preheader->is_terminated() || !latch->is_terminated()) {
        return false;
    }
    auto *preheader_terminator = preheader->terminator();
    if (preheader_terminator == nullptr ||
        !preheader_terminator->isa<BranchInst>() ||
        static_cast<BranchInst *>(preheader_terminator)->target_block() != header) {
        return false;
    }
    // The header must have exactly the canonical predecessors: the dedicated
    // preheader and the single inside-loop latch (or itself for a single-block
    // loop) so a newly created header PHI has an exact CFG predecessor set.
    luisa::unordered_set<BasicBlock *> predecessors;
    header->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
        if (pred != nullptr) { predecessors.emplace(pred); }
    });
    if (predecessors.size() != 2u ||
        !predecessors.contains(preheader) ||
        !predecessors.contains(latch)) {
        return false;
    }
    auto *module = def->parent_module();
    if (module == nullptr) { return false; }
    auto existing_phi_count = uint32_t{0u};
    for (auto *inst : header->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        ++existing_phi_count;
    }
    if (existing_phi_count >= options.max_loop_iv_phis ||
        options.max_new_iv_phis_per_loop == 0u ||
        options.max_loop_iv_phis == 0u) {
        return false;
    }

    auto blocks = ordered_loop_blocks(loop);
    luisa::unordered_map<const Value *, const SCEV *> scev_cache;
    auto query_scev = [&](const Value *value) noexcept -> const SCEV * {
        if (value == nullptr) { return nullptr; }
        if (auto iter = scev_cache.find(value); iter != scev_cache.end()) {
            return iter->second;
        }
        auto *scev = analysis.get(value);
        scev_cache.emplace(value, scev);
        return scev;
    };

    luisa::unordered_map<const Value *, bool> variant_memo;
    luisa::vector<Candidate> candidates;
    luisa::vector<Group> groups;
    size_t instruction_order = 0u;

    for (auto *block : blocks) {
        if (block == nullptr) { continue; }
        for (auto *inst : block->instructions()) {
            if (inst == nullptr || inst->isa<PhiInst>()) { continue; }
            auto order = instruction_order++;
            if (inst->is_terminator()) { continue; }
            // Do not rewrite indices of a local-array GEP into separate IV
            // PHIs: downstream scalarization patterns expect the original
            // `iv * C + k` index expression to stay in place.
            if (inst->isa<GEPInst>()) {
                auto *gep = static_cast<GEPInst *>(inst);
                auto *base = trace_pointer_base_value(gep);
                if (base != nullptr && base->isa<AllocaInst>() &&
                    static_cast<AllocaInst *>(base)->is_local()) {
                    continue;
                }
            }
            luisa::vector<Use *> index_uses;
            collect_index_uses(inst, index_uses);
            for (auto *use : index_uses) {
                auto *index_value = use->value();
                if (index_value == nullptr || index_value->type() == nullptr) {
                    continue;
                }
                auto *type = index_value->type();
                if (!is_scalar_integer_type(type)) { continue; }
                if (is_simple_header_phi_plus_const(index_value, loop)) {
                    continue;
                }
                auto *scev = query_scev(index_value);
                if (scev == nullptr || scev->kind() != SCEV::Kind::ADD_REC) {
                    continue;
                }
                auto *recurrence = static_cast<const SCEVAddRec *>(scev);
                if (recurrence->loop_header() != header ||
                    recurrence->loop() != nullptr ||
                    recurrence->type() != type ||
                    recurrence->start() == nullptr ||
                    recurrence->stride() == nullptr ||
                    recurrence->start()->type() != type ||
                    recurrence->stride()->type() != type) {
                    continue;
                }
                StartDecomposition decomposition;
                if (!decompose_start(recurrence->start(), type, decomposition)) {
                    continue;
                }
                SCEVMaterializeContext materialize_context{
                    .module = module,
                    .preheader = preheader,
                    .dom = &dom,
                    .loop = &loop,
                    .type = type,
                    .builder = nullptr};
                auto materializable = can_materialize_in_preheader(
                    recurrence->stride(), materialize_context);
                for (auto *term : decomposition.base_terms) {
                    materializable = materializable &&
                                     can_materialize_in_preheader(term, materialize_context);
                    if (!materializable) { break; }
                }
                if (!materializable) { continue; }

                // Reject expressions that do not compute at least one
                // loop-variant multiply / shift+add / two arithmetic ops.
                luisa::vector<Instruction *> expr_nodes;
                luisa::unordered_set<Instruction *> visited_nodes;
                collect_expression_nodes(index_value, loop, expr_nodes, visited_nodes);
                uint32_t candidate_mul = 0u;
                uint32_t candidate_shift = 0u;
                uint32_t candidate_add = 0u;
                uint32_t candidate_arith = 0u;
                for (auto *node : expr_nodes) {
                    if (!node->isa<ArithmeticInst>() ||
                        !is_loop_variant(node, loop, variant_memo)) {
                        continue;
                    }
                    ++candidate_arith;
                    auto op = static_cast<ArithmeticInst *>(node)->op();
                    if (op == ArithmeticOp::BINARY_MUL) { ++candidate_mul; }
                    if (op == ArithmeticOp::BINARY_SHIFT_LEFT) { ++candidate_shift; }
                    if (op == ArithmeticOp::BINARY_ADD ||
                        op == ArithmeticOp::BINARY_SUB) {
                        ++candidate_add;
                    }
                }
                if (!(candidate_mul >= 1u ||
                      (candidate_shift >= 1u && candidate_add >= 1u) ||
                      candidate_arith >= 2u)) {
                    continue;
                }

                auto key = build_group_key(type, decomposition.base_terms,
                                           recurrence->stride());
                size_t group_index = groups.size();
                for (size_t i = 0u; i < groups.size(); ++i) {
                    if (groups[i].key == key) {
                        group_index = i;
                        break;
                    }
                }
                if (group_index == groups.size()) {
                    Group group;
                    group.type = type;
                    group.base_terms = decomposition.base_terms;
                    group.stride = recurrence->stride();
                    group.key = std::move(key);
                    group.first_order = order;
                    groups.emplace_back(std::move(group));
                }
                Candidate candidate;
                candidate.use = use;
                candidate.user = inst;
                candidate.user_block = block;
                candidate.index_value = index_value;
                candidate.offset_bits = decomposition.offset_bits;
                candidate.order = order;
                candidate.expr_nodes = std::move(expr_nodes);
                candidates.emplace_back(std::move(candidate));
                groups[group_index].candidates.emplace_back(candidates.size() - 1u);
            }
        }
    }

    if (groups.empty()) { return false; }

    luisa::vector<size_t> chosen_groups;
    for (size_t i = 0u; i < groups.size(); ++i) {
        if (evaluate_group_profitability(groups[i], candidates, loop, variant_memo)) {
            chosen_groups.emplace_back(i);
        }
    }
    if (chosen_groups.empty()) { return false; }
    std::stable_sort(chosen_groups.begin(), chosen_groups.end(),
                     [&](size_t a, size_t b) noexcept {
                         if (groups[a].score != groups[b].score) {
                             return groups[a].score > groups[b].score;
                         }
                         if (groups[a].first_order != groups[b].first_order) {
                             return groups[a].first_order < groups[b].first_order;
                         }
                         return groups[a].key < groups[b].key;
                     });

    // Materialization builders: preheader insertions go before the terminator,
    // header PHIs go after the existing PHI prefix.
    XIRBuilder preheader_builder;
    preheader_builder.set_insertion_point(preheader_terminator->prev());

    Instruction *first_non_phi = nullptr;
    for (auto *inst : header->instructions()) {
        if (!inst->isa<PhiInst>()) {
            first_non_phi = inst;
            break;
        }
    }
    if (first_non_phi == nullptr) { return false; }
    XIRBuilder header_builder;
    header_builder.set_insertion_point(first_non_phi->prev());

    luisa::vector<Instruction *> cleanup_nodes;
    luisa::unordered_set<Instruction *> cleanup_set;
    uint32_t created = 0u;
    for (auto group_index : chosen_groups) {
        if (created >= options.max_new_iv_phis_per_loop ||
            existing_phi_count + created >= options.max_loop_iv_phis) {
            break;
        }
        auto &group = groups[group_index];
        auto *type = group.type;
        SCEVMaterializeContext dry_run_context{
            .module = module,
            .preheader = preheader,
            .dom = &dom,
            .loop = &loop,
            .type = type,
            .builder = nullptr};
        auto group_materializable = can_materialize_in_preheader(
            group.stride, dry_run_context);
        for (auto *term : group.base_terms) {
            group_materializable = group_materializable &&
                                   can_materialize_in_preheader(term, dry_run_context);
            if (!group_materializable) { break; }
        }
        if (!group_materializable) { continue; }
        SCEVMaterializeContext materialize_context{
            .module = module,
            .preheader = preheader,
            .dom = &dom,
            .loop = &loop,
            .type = type,
            .builder = &preheader_builder};

        Value *initial_value = nullptr;
        for (auto *term : group.base_terms) {
            auto *value = materialize_in_preheader(term, materialize_context);
            if (value == nullptr || value->type() != type) {
                return info.changed();
            }
            if (initial_value == nullptr) {
                initial_value = value;
            } else {
                initial_value = preheader_builder.call(
                    type, ArithmeticOp::BINARY_ADD,
                    {initial_value, value});
            }
        }
        if (initial_value == nullptr) {
            initial_value = make_integer_constant(module, type, 0u);
            if (initial_value == nullptr) { return info.changed(); }
        }
        auto *step_value = materialize_in_preheader(group.stride, materialize_context);
        if (step_value == nullptr || step_value->type() != type) {
            return info.changed();
        }

        auto *iv_phi = header_builder.phi(type);
        XIRBuilder latch_builder;
        latch_builder.set_insertion_point(latch->terminator()->prev());
        auto *iv_next = latch_builder.call(
            type, ArithmeticOp::BINARY_ADD, {iv_phi, step_value});
        iv_phi->add_incoming(initial_value, preheader);
        iv_phi->add_incoming(iv_next, latch);

        // Plan per-block offset additions before rewriting uses so all
        // generated `iv_phi + offset` values are placed before the earliest
        // user in each block and are directly visible to vectorization.
        luisa::vector<BlockRewritePlan> block_plans;
        for (auto candidate_index : group.candidates) {
            auto &candidate = candidates[candidate_index];
            BlockRewritePlan *plan = nullptr;
            for (auto &existing : block_plans) {
                if (existing.block == candidate.user_block) {
                    plan = &existing;
                    break;
                }
            }
            if (plan == nullptr) {
                block_plans.emplace_back(BlockRewritePlan{
                    .block = candidate.user_block,
                    .anchor = candidate.user,
                    .candidate_indices = {}});
                plan = &block_plans.back();
            }
            plan->candidate_indices.emplace_back(candidate_index);
        }
        for (auto &plan : block_plans) {
            XIRBuilder offset_builder;
            offset_builder.set_insertion_point(plan.anchor->prev());
            luisa::unordered_map<uint64_t, Value *> offset_values;
            for (auto candidate_index : plan.candidate_indices) {
                auto &candidate = candidates[candidate_index];
                if (candidate.offset_bits == 0u) { continue; }
                if (offset_values.contains(candidate.offset_bits)) { continue; }
                auto *offset_constant = make_integer_constant(
                    module, type, candidate.offset_bits);
                if (offset_constant == nullptr) { return info.changed(); }
                auto *offset_value = offset_builder.call(
                    type, ArithmeticOp::BINARY_ADD, {iv_phi, offset_constant});
                offset_values.emplace(candidate.offset_bits, offset_value);
            }
            for (auto candidate_index : plan.candidate_indices) {
                auto &candidate = candidates[candidate_index];
                Value *replacement = nullptr;
                if (candidate.offset_bits == 0u) {
                    replacement = iv_phi;
                } else {
                    replacement = offset_values[candidate.offset_bits];
                }
                User::set_operand_use_value(candidate.use, replacement);
                ++info.reduced_user_count;
            }
        }
        ++created;
        ++info.created_iv_phi_count;
        for (auto candidate_index : group.candidates) {
            for (auto *node : candidates[candidate_index].expr_nodes) {
                if (cleanup_set.emplace(node).second) {
                    cleanup_nodes.emplace_back(node);
                }
            }
        }
    }

    // Remove expression nodes that became dead from the rewrite. Any node
    // with remaining users or metadata is left for the general DCE pass.
    luisa::vector<ManagedPtr<Instruction>> removed_instructions;
    auto removed_any = created != 0u;
    while (removed_any) {
        removed_any = false;
        for (auto *node : cleanup_nodes) {
            if (node == nullptr || !node->is_linked() ||
                !node->use_list().empty() || node->type() == nullptr ||
                !node->metadata_list().empty() ||
                (!node->isa<ArithmeticInst>() && !node->isa<CastInst>())) {
                continue;
            }
            if (!get_memory_info(node).is_pure()) { continue; }
            removed_instructions.emplace_back(node->remove_self());
            removed_any = true;
        }
    }
    return info.changed();
}

[[nodiscard]] LoopStrengthReduceInfo run_on_definition(
    FunctionDefinition *def, LoopStrengthReduceOptions options) noexcept {
    LoopStrengthReduceInfo info;
    if (def == nullptr || def->body_block() == nullptr) { return info; }
    if (contains_structured_control_flow(def) ||
        contains_coro_control_flow(def)) {
        return info;
    }
    if (!function_may_have_loops(def)) { return info; }
    auto dom = compute_dom_tree(def);
    if (dom.root() == nullptr) { return info; }
    auto loops = discover_natural_loops(def, dom);
    if (loops.empty()) { return info; }

    luisa::vector<const NaturalLoop *> innermost_loops;
    innermost_loops.reserve(loops.size());
    for (auto &loop : loops) {
        auto has_nested = false;
        for (auto &other : loops) {
            if (&other == &loop) { continue; }
            if (other.header != loop.header && loop.contains(other.header)) {
                has_nested = true;
                break;
            }
        }
        if (!has_nested) { innermost_loops.emplace_back(&loop); }
    }

    // LSR only inserts instructions into existing blocks and never changes the
    // CFG, so the loop list and dominator tree stay valid across loops.
    for (auto *loop : innermost_loops) {
        SCEVAnalysis analysis;
        auto analysis_info = analysis.analyze(def);
        if (analysis_info.invalid_function_count != 0u) { break; }
        static_cast<void>(try_strength_reduce_loop(
            def, *loop, dom, analysis, options, info));
    }
    return info;
}

}// namespace loop_strength_reduce_detail

LoopStrengthReduceInfo loop_strength_reduce_pass_run_on_function(
    Function *function, LoopStrengthReduceOptions options) noexcept {
    if (function == nullptr) { return {}; }
    return loop_strength_reduce_detail::run_on_definition(function->definition(), options);
}

LoopStrengthReduceInfo loop_strength_reduce_pass_run_on_module(
    Module *module, LoopStrengthReduceOptions options, PassReport *report) noexcept {
    LoopStrengthReduceInfo info;
    if (module != nullptr) {
        for (auto *function : module->function_list()) {
            if (function == nullptr) { continue; }
            auto function_info = loop_strength_reduce_pass_run_on_function(
                function, options);
            info.reduced_user_count += function_info.reduced_user_count;
            info.created_iv_phi_count += function_info.created_iv_phi_count;
        }
    }
    if (report != nullptr) {
        report->set("reduced_user_count", info.reduced_user_count);
        report->set("created_iv_phi_count", info.created_iv_phi_count);
    }
    return info;
}

}// namespace luisa::compute::xir
