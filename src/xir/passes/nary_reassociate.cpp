#include <luisa/xir/passes/nary_reassociate.h>

#include <cstdint>
#include <cstring>
#include <utility>

#include <luisa/core/stl/hash.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/pass_pipeline.h>

#include "helpers.h"

namespace luisa::compute::xir {
namespace nary_reassociate_detail {

struct ArithTypeInfo {
    const Type *type{nullptr};
    uint32_t width{0u};
    bool is_integer{false};
    bool is_float{false};
    bool is_scalar{false};
    bool is_signed{false};
};

[[nodiscard]] bool classify_arith_type(const Type *type, bool enable_fast_math,
                                       ArithTypeInfo &out) noexcept {
    out = {};
    if (type == nullptr) { return false; }
    if (!type->is_scalar() && !type->is_vector()) { return false; }
    auto *element = type->is_vector() ? type->element() : type;
    if (element == nullptr || !element->is_scalar()) { return false; }
    out.type = type;
    out.is_scalar = !type->is_vector();
    switch (element->tag()) {
        case Type::Tag::INT8:
            out.width = 8u;
            out.is_integer = true;
            out.is_signed = true;
            return true;
        case Type::Tag::UINT8:
            out.width = 8u;
            out.is_integer = true;
            return true;
        case Type::Tag::INT16:
            out.width = 16u;
            out.is_integer = true;
            out.is_signed = true;
            return true;
        case Type::Tag::UINT16:
            out.width = 16u;
            out.is_integer = true;
            return true;
        case Type::Tag::INT32:
            out.width = 32u;
            out.is_integer = true;
            out.is_signed = true;
            return true;
        case Type::Tag::UINT32:
            out.width = 32u;
            out.is_integer = true;
            return true;
        case Type::Tag::INT64:
            out.width = 64u;
            out.is_integer = true;
            out.is_signed = true;
            return true;
        case Type::Tag::UINT64:
            out.width = 64u;
            out.is_integer = true;
            return true;
        case Type::Tag::FLOAT16:
        case Type::Tag::BFLOAT16:
            if (!enable_fast_math) { return false; }
            out.width = 16u;
            out.is_float = true;
            return true;
        case Type::Tag::FLOAT32:
            if (!enable_fast_math) { return false; }
            out.width = 32u;
            out.is_float = true;
            return true;
        case Type::Tag::FLOAT64:
            if (!enable_fast_math) { return false; }
            out.width = 64u;
            out.is_float = true;
            return true;
        default: return false;
    }
}

[[nodiscard]] constexpr uint64_t mask_for_width(uint32_t width) noexcept {
    if (width == 0u) { return 0u; }
    if (width >= 64u) { return ~uint64_t{0u}; }
    return (uint64_t{1u} << width) - 1u;
}

[[nodiscard]] bool decode_constant_bits(const Value *value, const Type *type,
                                        uint32_t width, uint64_t &bits) noexcept {
    if (value == nullptr || !value->isa<Constant>() ||
        type == nullptr || value->type() != type || !type->is_scalar()) {
        return false;
    }
    auto *constant = static_cast<const Constant *>(value);
    auto *data = constant->data();
    if (data == nullptr) { return false; }
    uint64_t raw = 0u;
    switch (type->tag()) {
        case Type::Tag::INT8:
        case Type::Tag::UINT8: {
            uint8_t v = 0u;
            std::memcpy(&v, data, sizeof(v));
            raw = v;
            break;
        }
        case Type::Tag::INT16:
        case Type::Tag::UINT16: {
            uint16_t v = 0u;
            std::memcpy(&v, data, sizeof(v));
            raw = v;
            break;
        }
        case Type::Tag::INT32:
        case Type::Tag::UINT32: {
            uint32_t v = 0u;
            std::memcpy(&v, data, sizeof(v));
            raw = v;
            break;
        }
        case Type::Tag::INT64:
        case Type::Tag::UINT64: {
            uint64_t v = 0u;
            std::memcpy(&v, data, sizeof(v));
            raw = v;
            break;
        }
        default: return false;
    }
    bits = raw & mask_for_width(width);
    return true;
}

struct ExprKey {
    ArithmeticOp op;
    const Type *type;
    const Value *lhs;
    const Value *rhs;

    [[nodiscard]] bool operator==(const ExprKey &other) const noexcept {
        return op == other.op && type == other.type &&
               lhs == other.lhs && rhs == other.rhs;
    }
};

struct ExprKeyHash {
    [[nodiscard]] size_t operator()(const ExprKey &key) const noexcept {
        uint64_t h = static_cast<uint64_t>(key.op);
        h = luisa::hash_combine({h, reinterpret_cast<uint64_t>(key.type)});
        h = luisa::hash_combine({h, reinterpret_cast<uint64_t>(key.lhs)});
        h = luisa::hash_combine({h, reinterpret_cast<uint64_t>(key.rhs)});
        return static_cast<size_t>(h);
    }
};

[[nodiscard]] uintptr_t value_address(const Value *value) noexcept {
    return reinterpret_cast<uintptr_t>(value);
}

[[nodiscard]] ExprKey make_expr_key(ArithmeticOp op, const Type *type,
                                    const Value *a, const Value *b) noexcept {
    if (value_address(a) > value_address(b)) { std::swap(a, b); }
    return ExprKey{.op = op, .type = type, .lhs = a, .rhs = b};
}

struct SeenEntry {
    Instruction *inst{nullptr};
    uint32_t epoch{0u};
};

using SeenTable = luisa::unordered_map<ExprKey, luisa::vector<SeenEntry>, ExprKeyHash>;

[[nodiscard]] Instruction *find_dominating_expr(
    const SeenTable &seen, const ExprKey &key, uint32_t epoch,
    const Instruction *exclude_a, const Instruction *exclude_b = nullptr) noexcept {
    auto iter = seen.find(key);
    if (iter == seen.end()) { return nullptr; }
    auto &entries = iter->second;
    for (auto i = entries.size(); i > 0u; --i) {
        auto &entry = entries[i - 1u];
        if (entry.epoch != epoch) { continue; }
        if (entry.inst == nullptr || entry.inst == exclude_a ||
            entry.inst == exclude_b || !entry.inst->is_linked()) {
            continue;
        }
        return entry.inst;
    }
    return nullptr;
}

using ValueRank = uint64_t;

struct PairRank {
    ValueRank low{0u};
    ValueRank high{0u};
};

[[nodiscard]] int compare_rank(ValueRank a, ValueRank b) noexcept {
    if (a == b) { return 0; }
    return a < b ? -1 : 1;
}

[[nodiscard]] int compare_pair(const PairRank &a, const PairRank &b) noexcept {
    if (auto c = compare_rank(a.high, b.high); c != 0) { return c; }
    return compare_rank(a.low, b.low);
}

struct ModuleRankTable {
    luisa::unordered_map<const Value *, uint64_t> ranks;
};

struct RankMap {
    luisa::unordered_map<const Value *, uint64_t> ranks;
    const ModuleRankTable *module_ranks{nullptr};
    uint64_t module_rank_offset{0u};
};

[[nodiscard]] bool lookup_value_rank(
    const Value *value, const RankMap &ranks, ValueRank &out) noexcept {
    if (value == nullptr) { return false; }
    auto iter = ranks.ranks.find(value);
    if (iter != ranks.ranks.end()) {
        out = iter->second;
        return true;
    }
    if (ranks.module_ranks != nullptr) {
        auto module_iter = ranks.module_ranks->ranks.find(value);
        if (module_iter != ranks.module_ranks->ranks.end()) {
            out = ranks.module_rank_offset + module_iter->second;
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool make_pair_rank(const Value *a, const Value *b,
                                  const RankMap &ranks, PairRank &out) noexcept {
    ValueRank ra = 0u;
    ValueRank rb = 0u;
    if (!lookup_value_rank(a, ranks, ra) ||
        !lookup_value_rank(b, ranks, rb)) {
        return false;
    }
    if (ra > rb) { std::swap(ra, rb); }
    out = PairRank{.low = ra, .high = rb};
    return true;
}

[[nodiscard]] bool same_operand_multiset(Value *a0, Value *a1,
                                         Value *b0, Value *b1) noexcept {
    return (a0 == b0 && a1 == b1) || (a0 == b1 && a1 == b0);
}

void enqueue_dead_arithmetic(Instruction *inst,
                             luisa::vector<Instruction *> &dead) noexcept {
    if (inst == nullptr || !inst->is_linked() || !inst->isa<ArithmeticInst>() ||
        !inst->metadata_list().empty()) {
        return;
    }
    if (!inst->use_list().empty()) { return; }
    dead.emplace_back(inst);
}

void cleanup_dead_arithmetic(luisa::vector<Instruction *> &dead) noexcept {
    while (!dead.empty()) {
        auto *inst = dead.back();
        dead.pop_back();
        if (inst == nullptr || !inst->is_linked() ||
            !inst->isa<ArithmeticInst>() || !inst->metadata_list().empty() ||
            !inst->use_list().empty() ||
            !get_memory_info(inst).is_removable_if_unused()) {
            continue;
        }
        luisa::vector<Value *> operands;
        operands.reserve(inst->operand_count());
        for (size_t i = 0u; i < inst->operand_count(); ++i) {
            if (auto *operand = inst->operand(i); operand != nullptr) {
                operands.emplace_back(operand);
            }
        }
        static_cast<void>(inst->remove_self());
        for (auto *operand : operands) {
            if (operand != nullptr && operand->isa<Instruction>()) {
                enqueue_dead_arithmetic(static_cast<Instruction *>(operand), dead);
            }
        }
    }
}

struct IterationState {
    SeenTable seen;
    const RankMap *ranks{nullptr};
    NaryReassociateOptions options{};
    NaryReassociateInfo *info{nullptr};
    luisa::vector<Instruction *> *dead{nullptr};
    uint32_t current_epoch{0u};
    uint32_t next_epoch{1u};
    bool changed{false};
};

void register_expression(ArithmeticInst *inst, uint32_t epoch,
                         luisa::vector<std::pair<ExprKey, Instruction *>> &pushed,
                         IterationState &state) noexcept {
    if (inst == nullptr || !inst->is_linked() || !inst->metadata_list().empty()) {
        return;
    }
    auto op = inst->op();
    if (op != ArithmeticOp::BINARY_ADD && op != ArithmeticOp::BINARY_MUL) {
        return;
    }
    ArithTypeInfo type_info{};
    if (!classify_arith_type(inst->type(), state.options.enable_fast_math, type_info)) {
        return;
    }
    if (inst->operand_count() != 2u) { return; }
    auto *lhs = inst->operand(0u);
    auto *rhs = inst->operand(1u);
    if (lhs == nullptr || rhs == nullptr ||
        lhs->type() != inst->type() || rhs->type() != inst->type()) {
        return;
    }
    auto key = make_expr_key(op, inst->type(), lhs, rhs);
    state.seen[key].emplace_back(SeenEntry{.inst = inst, .epoch = epoch});
    pushed.emplace_back(key, inst);
}

[[nodiscard]] bool try_core_reassociation(
    ArithmeticInst *inst, uint32_t epoch, IterationState &state) noexcept {
    auto op = inst->op();
    auto *type = inst->type();
    auto *old_lhs = inst->operand(0u);
    auto *old_rhs = inst->operand(1u);

    // Potential of the current instruction: the maximum pair rank among its
    // direct same-op unannotated arithmetic operands. Every accepted rewrite
    // must strictly increase this potential, guaranteeing convergence.
    bool has_old_potential = false;
    PairRank old_potential{};
    for (auto *operand : {old_lhs, old_rhs}) {
        if (operand == nullptr || !operand->isa<ArithmeticInst>()) { continue; }
        auto *candidate = static_cast<ArithmeticInst *>(operand);
        if (!candidate->is_linked() || candidate->op() != op ||
            candidate->type() != type || candidate->operand_count() != 2u ||
            !candidate->metadata_list().empty()) {
            continue;
        }
        PairRank pair{};
        if (!make_pair_rank(candidate->operand(0u), candidate->operand(1u),
                            *state.ranks, pair)) {
            continue;
        }
        if (!has_old_potential || compare_pair(pair, old_potential) > 0) {
            old_potential = pair;
            has_old_potential = true;
        }
    }

    auto try_inner = [&](Value *inner_value, Value *other) noexcept -> bool {
        if (inner_value == nullptr || other == nullptr ||
            !inner_value->isa<ArithmeticInst>() ||
            inner_value == inst || other == inst) {
            return false;
        }
        auto *inner = static_cast<ArithmeticInst *>(inner_value);
        if (!inner->is_linked() || inner->op() != op || inner->type() != type ||
            inner->operand_count() != 2u || !inner->metadata_list().empty()) {
            return false;
        }
        auto *a = inner->operand(0u);
        auto *b = inner->operand(1u);
        if (a == nullptr || b == nullptr || other->type() != type ||
            a->type() != type || b->type() != type) {
            return false;
        }
        // Try (A op other) op B and (B op other) op A.
        for (int variant = 0; variant < 2; ++variant) {
            auto *pair_lhs = variant == 0 ? a : b;
            auto *pair_rhs = variant == 0 ? b : a;
            auto key = make_expr_key(op, type, pair_lhs, other);
            auto *dominating = find_dominating_expr(
                state.seen, key, epoch, inst, inner);
            if (dominating == nullptr || dominating == old_lhs ||
                dominating == old_rhs || !dominating->isa<ArithmeticInst>()) {
                continue;
            }
            // The dominating expression must itself be an unannotated
            // arithmetic instruction of the same op/type.
            auto *dom_inst = static_cast<ArithmeticInst *>(dominating);
            if (!dom_inst->is_linked() || dom_inst->op() != op ||
                dom_inst->type() != type || dom_inst->operand_count() != 2u ||
                !dom_inst->metadata_list().empty()) {
                continue;
            }
            // Strictly increase the expression potential.
            PairRank new_potential{};
            if (!make_pair_rank(dom_inst->operand(0u), dom_inst->operand(1u),
                                *state.ranks, new_potential)) {
                continue;
            }
            if (!has_old_potential ||
                compare_pair(new_potential, old_potential) <= 0) {
                continue;
            }
            // (A op B) op other == (A op other) op B
            auto *new_lhs = dominating;
            auto *new_rhs = pair_rhs;
            if (same_operand_multiset(new_lhs, new_rhs, old_lhs, old_rhs)) {
                continue;
            }
            // Also avoid creating a direct self-cycle.
            if (dominating == inst || new_rhs == inst) { continue; }
            inst->set_operand(0u, new_lhs);
            inst->set_operand(1u, new_rhs);
            ++state.info->reassociated_inst_count;
            state.changed = true;
            enqueue_dead_arithmetic(inner, *state.dead);
            return true;
        }
        return false;
    };

    if (try_inner(old_lhs, old_rhs)) { return true; }
    if (old_rhs != old_lhs && try_inner(old_rhs, old_lhs)) { return true; }
    return false;
}

[[nodiscard]] bool try_distribute_add_over_mul(
    ArithmeticInst *inst, uint32_t epoch, IterationState &state) noexcept {
    if (inst->op() != ArithmeticOp::BINARY_MUL) { return false; }
    auto *type = inst->type();
    ArithTypeInfo type_info{};
    if (!classify_arith_type(type, false, type_info) ||
        !type_info.is_integer) {
        return false;
    }
    auto mask = mask_for_width(type_info.width);
    auto *old_lhs = inst->operand(0u);
    auto *old_rhs = inst->operand(1u);
    if (old_lhs == nullptr || old_rhs == nullptr ||
        old_lhs->type() != type || old_rhs->type() != type) {
        return false;
    }

    for (int orientation = 0; orientation < 2; ++orientation) {
        auto *inner_value = orientation == 0 ? old_lhs : old_rhs;
        auto *c = orientation == 0 ? old_rhs : old_lhs;
        if (inner_value == nullptr || c == nullptr ||
            !inner_value->isa<ArithmeticInst>()) {
            continue;
        }
        auto *inner = static_cast<ArithmeticInst *>(inner_value);
        if (!inner->is_linked() || inner->op() != ArithmeticOp::BINARY_ADD ||
            inner->type() != type || inner->operand_count() != 2u ||
            !inner->metadata_list().empty()) {
            continue;
        }
        auto *inner_a = inner->operand(0u);
        auto *inner_b = inner->operand(1u);
        if (inner_a == nullptr || inner_b == nullptr ||
            inner_a->type() != type || inner_b->type() != type) {
            continue;
        }

        // Case 1: both A*C and B*C already dominate -> replace with D1 + D2.
        for (int swap = 0; swap < 2; ++swap) {
            auto *a = swap == 0 ? inner_a : inner_b;
            auto *b = swap == 0 ? inner_b : inner_a;
            auto *d1 = find_dominating_expr(
                state.seen, make_expr_key(ArithmeticOp::BINARY_MUL, type, a, c),
                epoch, inst, inner);
            if (d1 == nullptr) { continue; }
            auto *d2 = find_dominating_expr(
                state.seen, make_expr_key(ArithmeticOp::BINARY_MUL, type, b, c),
                epoch, inst, inner);
            if (d2 != nullptr) {
                if (d1 == inst || d2 == inst || !d1->isa<Instruction>() ||
                    !d2->isa<Instruction>()) {
                    continue;
                }
                inst->set_op(ArithmeticOp::BINARY_ADD);
                inst->set_operand(0u, d1);
                inst->set_operand(1u, d2);
                ++state.info->reassociated_inst_count;
                state.changed = true;
                enqueue_dead_arithmetic(inner, *state.dead);
                return true;
            }
        }

        // Case 2: B is a constant +-1 and (A + B) is single-use:
        //   (A + 1) * C -> D1 + C
        //   (A - 1) * C -> D1 - C
        if (!has_single_use(inner)) { continue; }
        for (int swap = 0; swap < 2; ++swap) {
            auto *a = swap == 0 ? inner_a : inner_b;
            auto *b = swap == 0 ? inner_b : inner_a;
            uint64_t b_bits = 0u;
            if (!decode_constant_bits(b, type, type_info.width, b_bits)) {
                continue;
            }
            auto *d1 = find_dominating_expr(
                state.seen, make_expr_key(ArithmeticOp::BINARY_MUL, type, a, c),
                epoch, inst, inner);
            if (d1 == nullptr || d1 == inst || !d1->isa<Instruction>()) {
                continue;
            }
            if (b_bits == 1u) {
                inst->set_op(ArithmeticOp::BINARY_ADD);
                inst->set_operand(0u, d1);
                inst->set_operand(1u, c);
            } else if (b_bits == mask) {
                inst->set_op(ArithmeticOp::BINARY_SUB);
                inst->set_operand(0u, d1);
                inst->set_operand(1u, c);
            } else {
                continue;
            }
            ++state.info->reassociated_inst_count;
            state.changed = true;
            enqueue_dead_arithmetic(inner, *state.dead);
            return true;
        }
    }
    return false;
}

void process_block(const DomTreeNode *node, IterationState &state) noexcept {
    if (node == nullptr || node->block() == nullptr) { return; }
    auto *block = node->block();
    auto saved_epoch = state.current_epoch;
    luisa::vector<std::pair<ExprKey, Instruction *>> pushed;
    luisa::vector<Instruction *> instructions;
    for (auto *inst : block->instructions()) {
        instructions.emplace_back(inst);
    }
    for (auto *inst : instructions) {
        if (inst == nullptr || !inst->is_linked()) { continue; }
        auto tag = inst->derived_instruction_tag();
        if (tag == DerivedInstructionTag::CORO_RESUME ||
            tag == DerivedInstructionTag::CORO_SUSPEND ||
            tag == DerivedInstructionTag::CORO_TERMINATE) {
            state.current_epoch = state.next_epoch++;
            continue;
        }
        if (!inst->isa<ArithmeticInst>()) { continue; }
        auto *arith = static_cast<ArithmeticInst *>(inst);
        auto op = arith->op();
        if (op != ArithmeticOp::BINARY_ADD && op != ArithmeticOp::BINARY_MUL) {
            continue;
        }
        ArithTypeInfo type_info{};
        if (!classify_arith_type(arith->type(), state.options.enable_fast_math,
                                 type_info)) {
            continue;
        }
        if (arith->operand_count() != 2u) { continue; }
        auto *lhs = arith->operand(0u);
        auto *rhs = arith->operand(1u);
        if (lhs == nullptr || rhs == nullptr ||
            lhs->type() != arith->type() || rhs->type() != arith->type()) {
            continue;
        }
        // Core reassociation first, then integer add-of-mul distribution.
        if (!try_core_reassociation(arith, state.current_epoch, state)) {
            (void)try_distribute_add_over_mul(arith, state.current_epoch, state);
        }
        register_expression(arith, state.current_epoch, pushed, state);
    }
    for (auto *child : node->children()) {
        process_block(child, state);
    }
    // Pop entries pushed by this block in reverse insertion order.
    for (auto i = pushed.size(); i > 0u; --i) {
        auto &key = pushed[i - 1u].first;
        auto *inst = pushed[i - 1u].second;
        static_cast<void>(inst);
        auto iter = state.seen.find(key);
        if (iter != state.seen.end()) {
            auto &entries = iter->second;
            if (!entries.empty()) { entries.pop_back(); }
            if (entries.empty()) { state.seen.erase(iter); }
        }
    }
    state.current_epoch = saved_epoch;
}

void assign_ranks(const DomTreeNode *node, RankMap &ranks,
                  uint64_t &next_rank) noexcept {
    if (node == nullptr || node->block() == nullptr) { return; }
    for (auto *inst : node->block()->instructions()) {
        ranks.ranks.emplace(inst, next_rank++);
    }
    for (auto *child : node->children()) {
        assign_ranks(child, ranks, next_rank);
    }
}

void build_module_rank_table(Module *module, ModuleRankTable &table) noexcept {
    if (module == nullptr) { return; }
    uint64_t next_rank = 0u;
    auto add = [&](const Value *value) noexcept {
        if (value != nullptr && !table.ranks.contains(value)) {
            table.ranks.emplace(value, next_rank++);
        }
    };
    for (auto *constant : module->constant_list()) { add(constant); }
    for (auto *undefined : module->undefined_list()) { add(undefined); }
    for (auto *special_register : module->special_register_list()) {
        add(special_register);
    }
}

void assign_argument_ranks(FunctionDefinition *definition,
                           RankMap &ranks) noexcept {
    uint64_t next_rank = 0u;
    for (auto *argument : definition->arguments()) {
        if (argument != nullptr && ranks.ranks.emplace(
                                      argument, next_rank).second) {
            ++next_rank;
        }
    }
    ranks.module_rank_offset = next_rank;
}

void nary_reassociate_on_function(Function *function,
                                  NaryReassociateOptions options,
                                  NaryReassociateInfo &info,
                                  const ModuleRankTable *module_ranks) noexcept {
    if (function == nullptr || !function->is_definition()) { return; }
    auto *definition = function->definition();
    if (definition == nullptr || definition->body_block() == nullptr) { return; }
    auto dom = compute_dom_tree(function);
    if (dom.root() == nullptr) { return; }

    RankMap ranks;
    ranks.module_ranks = module_ranks;
    assign_argument_ranks(definition, ranks);
    // Instructions are ranked in dominator-tree preorder after all
    // non-instruction values so every instruction operand ranks before its
    // user and all ranks remain deterministic across runs.
    uint64_t next_rank = uint64_t{1u} << 60u;
    assign_ranks(dom.root(), ranks, next_rank);

    luisa::vector<Instruction *> dead;
    // The potential-based guard strictly increases a well-founded ordering on
    // every rewrite, so the outer loop always converges. The bound is a
    // defensive limit for malformed/hostile input.
    constexpr auto max_iterations = size_t{64u};
    for (auto iteration = size_t{0u}; iteration < max_iterations; ++iteration) {
        dead.clear();
        IterationState state{};
        state.ranks = &ranks;
        state.options = options;
        state.info = &info;
        state.dead = &dead;
        process_block(dom.root(), state);
        if (!state.changed) { break; }
        cleanup_dead_arithmetic(dead);
    }
}

}// namespace nary_reassociate_detail

NaryReassociateInfo nary_reassociate_pass_run_on_function(
    Function *function, NaryReassociateOptions options) noexcept {
    NaryReassociateInfo info;
    nary_reassociate_detail::ModuleRankTable module_ranks;
    if (function != nullptr && function->parent_module() != nullptr) {
        nary_reassociate_detail::build_module_rank_table(
            function->parent_module(), module_ranks);
    }
    nary_reassociate_detail::nary_reassociate_on_function(
        function, options, info,
        function != nullptr && function->parent_module() != nullptr ?
            &module_ranks : nullptr);
    return info;
}

NaryReassociateInfo nary_reassociate_pass_run_on_module(
    Module *module, PassReport *report) noexcept {
    return nary_reassociate_pass_run_on_module(module, NaryReassociateOptions{}, report);
}

NaryReassociateInfo nary_reassociate_pass_run_on_module(
    Module *module, NaryReassociateOptions options, PassReport *report) noexcept {
    NaryReassociateInfo total;
    if (module != nullptr) {
        nary_reassociate_detail::ModuleRankTable module_ranks;
        nary_reassociate_detail::build_module_rank_table(module, module_ranks);
        for (auto *function : module->function_list()) {
            NaryReassociateInfo info;
            nary_reassociate_detail::nary_reassociate_on_function(
                function, options, info, &module_ranks);
            total.reassociated_inst_count += info.reassociated_inst_count;
        }
    }
    if (report != nullptr) {
        report->set("nary_reassociated_inst", total.reassociated_inst_count);
    }
    return total;
}

}// namespace luisa::compute::xir
