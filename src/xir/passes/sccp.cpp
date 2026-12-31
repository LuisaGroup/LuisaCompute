#include <luisa/xir/passes/sccp.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/ast/type.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/undefined.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/assume.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/metadata/signature_constraint.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/user.h>
#include <luisa/core/stl/hash.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>

#include <cstring>
#include <utility>

#include "coro_semantic_graph.h"
#include "helpers.h"

namespace luisa::compute::xir {

namespace detail {

enum class LatticeState : uint8_t {
    TOP,
    CONSTANT,
    BOTTOM,
};

struct LatticeValue {
    LatticeState state{LatticeState::TOP};
    Constant *constant{nullptr};

    [[nodiscard]] bool is_top() const noexcept { return state == LatticeState::TOP; }
    [[nodiscard]] bool is_constant() const noexcept { return state == LatticeState::CONSTANT; }
    [[nodiscard]] bool is_bottom() const noexcept { return state == LatticeState::BOTTOM; }

    static LatticeValue make_top() noexcept { return {LatticeState::TOP, nullptr}; }
    static LatticeValue make_bottom() noexcept { return {LatticeState::BOTTOM, nullptr}; }
    static LatticeValue make_constant(Constant *c) noexcept { return {LatticeState::CONSTANT, c}; }

    [[nodiscard]] LatticeValue meet(const LatticeValue &other) const noexcept {
        if (is_top()) return other;
        if (other.is_top()) return *this;
        if (is_bottom() || other.is_bottom()) return make_bottom();
        if (constant == other.constant) return *this;
        return make_bottom();
    }
};

// Forward declaration of the evaluator used by const_fold
extern Constant *try_fold_arithmetic_for_sccp(Module *module, ArithmeticOp op,
                                              const Type *type,
                                              luisa::span<Constant *const> operands) noexcept;

struct EdgeHash {
    [[nodiscard]] uint64_t operator()(const std::pair<BasicBlock *, BasicBlock *> &e) const noexcept {
        return luisa::hash_combine({
            luisa::hash_value(reinterpret_cast<uint64_t>(e.first)),
            luisa::hash_value(reinterpret_cast<uint64_t>(e.second)),
        });
    }
};

struct EdgeEqual {
    [[nodiscard]] bool operator()(const std::pair<BasicBlock *, BasicBlock *> &a,
                                  const std::pair<BasicBlock *, BasicBlock *> &b) const noexcept {
        return a.first == b.first && a.second == b.second;
    }
};

[[nodiscard]] luisa::optional<
    IndexedBranchTerminatorInstruction::case_value_type>
decode_indexed_branch_constant(const Constant *constant) noexcept {
    if (constant == nullptr || constant->type() == nullptr) {
        return luisa::nullopt;
    }
    switch (constant->type()->tag()) {
        case Type::Tag::BOOL: return constant->as<bool>();
        case Type::Tag::INT8:
            return luisa::bit_cast<uint8_t>(constant->as<int8_t>());
        case Type::Tag::UINT8: return constant->as<uint8_t>();
        case Type::Tag::INT16:
            return luisa::bit_cast<uint16_t>(constant->as<int16_t>());
        case Type::Tag::UINT16: return constant->as<uint16_t>();
        case Type::Tag::INT32:
            return luisa::bit_cast<uint32_t>(constant->as<int32_t>());
        case Type::Tag::UINT32: return constant->as<uint32_t>();
        case Type::Tag::INT64:
            return luisa::bit_cast<uint64_t>(constant->as<int64_t>());
        case Type::Tag::UINT64: return constant->as<uint64_t>();
        default: return luisa::nullopt;
    }
}

namespace sccp_assume_detail {

struct AssumeFact {
    const Value *subject{nullptr};
    Constant *replacement{nullptr};
    const Instruction *assume{nullptr};
    BasicBlock *assume_block{nullptr};
    uint32_t assume_position{0u};
};

[[nodiscard]] static bool is_scalar_bool_value(const Value *value) noexcept {
    return value != nullptr && value->type() != nullptr &&
           value->type()->is_scalar() && value->type()->is_bool();
}

[[nodiscard]] static bool is_scalar_int_or_bool_type(
    const Type *type) noexcept {
    if (type == nullptr || !type->is_scalar()) { return false; }
    return type->is_bool() ||
           type->is_int8() || type->is_uint8() ||
           type->is_int16() || type->is_uint16() ||
           type->is_int32() || type->is_uint32() ||
           type->is_int64() || type->is_uint64();
}

[[nodiscard]] static bool is_comparison_op(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_LESS:
        case ArithmeticOp::BINARY_GREATER:
        case ArithmeticOp::BINARY_LESS_EQUAL:
        case ArithmeticOp::BINARY_GREATER_EQUAL:
        case ArithmeticOp::BINARY_EQUAL:
        case ArithmeticOp::BINARY_NOT_EQUAL:
            return true;
        default:
            return false;
    }
}

[[nodiscard]] static ArithmeticOp negate_comparison(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_LESS:
            return ArithmeticOp::BINARY_GREATER_EQUAL;
        case ArithmeticOp::BINARY_LESS_EQUAL:
            return ArithmeticOp::BINARY_GREATER;
        case ArithmeticOp::BINARY_GREATER:
            return ArithmeticOp::BINARY_LESS_EQUAL;
        case ArithmeticOp::BINARY_GREATER_EQUAL:
            return ArithmeticOp::BINARY_LESS;
        case ArithmeticOp::BINARY_EQUAL:
            return ArithmeticOp::BINARY_NOT_EQUAL;
        case ArithmeticOp::BINARY_NOT_EQUAL:
            return ArithmeticOp::BINARY_EQUAL;
        default:
            return op;
    }
}

[[nodiscard]] static ArithmeticOp swap_comparison(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_LESS:
            return ArithmeticOp::BINARY_GREATER;
        case ArithmeticOp::BINARY_LESS_EQUAL:
            return ArithmeticOp::BINARY_GREATER_EQUAL;
        case ArithmeticOp::BINARY_GREATER:
            return ArithmeticOp::BINARY_LESS;
        case ArithmeticOp::BINARY_GREATER_EQUAL:
            return ArithmeticOp::BINARY_LESS_EQUAL;
        default:
            return op;
    }
}

[[nodiscard]] static bool constants_equal(
    const Constant *a, const Constant *b) noexcept {
    if (a == b) { return true; }
    if (a == nullptr || b == nullptr ||
        a->type() == nullptr || b->type() == nullptr ||
        a->type() != b->type()) {
        return false;
    }
    if (a->data() == nullptr || b->data() == nullptr) {
        return false;
    }
    return std::memcmp(a->data(), b->data(), a->type()->size()) == 0;
}

static void record_fact(
    luisa::vector<AssumeFact> &facts, const Value *subject,
    Constant *replacement, const Instruction *assume,
    BasicBlock *block, uint32_t position) noexcept {
    if (subject == nullptr || replacement == nullptr) { return; }
    if (subject->isa<Constant>() || !replacement->isa<Constant>()) {
        return;
    }
    if (subject->type() == nullptr ||
        replacement->type() != subject->type() ||
        !is_scalar_int_or_bool_type(subject->type())) {
        return;
    }
    facts.emplace_back(AssumeFact{.subject = subject,
                                  .replacement = replacement,
                                  .assume = assume,
                                  .assume_block = block,
                                  .assume_position = position});
}

static void collect_condition_facts(
    Module *module, const Instruction *assume, BasicBlock *block,
    uint32_t position, const Value *value, bool truth, int depth,
    luisa::vector<AssumeFact> &facts) noexcept {
    if (module == nullptr || value == nullptr || depth > 16) { return; }
    if (!is_scalar_bool_value(value)) { return; }
    if (!value->isa<Constant>()) {
        bool bool_value = truth;
        auto *replacement =
            module->create_constant(Type::of<bool>(), &bool_value);
        record_fact(facts, value, replacement, assume, block, position);
    }
    if (!value->isa<Instruction>()) { return; }
    auto *inst = static_cast<const Instruction *>(value);
    if (!inst->isa<ArithmeticInst>()) { return; }
    auto *arith = static_cast<const ArithmeticInst *>(inst);
    auto op = arith->op();
    auto count = arith->operand_count();
    if ((truth && op == ArithmeticOp::BINARY_BIT_AND) ||
        (!truth && op == ArithmeticOp::BINARY_BIT_OR)) {
        if (count != 2u) { return; }
        if (!is_scalar_bool_value(arith->operand(0u)) ||
            !is_scalar_bool_value(arith->operand(1u))) {
            return;
        }
        collect_condition_facts(
            module, assume, block, position, arith->operand(0u),
            truth, depth + 1, facts);
        collect_condition_facts(
            module, assume, block, position, arith->operand(1u),
            truth, depth + 1, facts);
        return;
    }
    if (op == ArithmeticOp::UNARY_BIT_NOT && count == 1u &&
        is_scalar_bool_value(arith->operand(0u))) {
        collect_condition_facts(
            module, assume, block, position, arith->operand(0u),
            !truth, depth + 1, facts);
        return;
    }
    if (!is_comparison_op(op) || count != 2u) { return; }
    auto *lhs = arith->operand(0u);
    auto *rhs = arith->operand(1u);
    if (lhs == nullptr || rhs == nullptr) { return; }
    auto *operand_type = lhs->type();
    if (operand_type == nullptr || operand_type != rhs->type()) {
        return;
    }
    // Never propagate floating-point equalities: `+0.0` compares equal to
    // `-0.0`, and replacing one with the other changes operations like
    // `rcp`/`copysign`.
    if (!is_scalar_int_or_bool_type(operand_type)) { return; }
    auto effective_op = truth ? op : negate_comparison(op);
    auto try_equality = [&](const Value *subject, ArithmeticOp cmp_op,
                            const Value *constant_side) noexcept {
        if (subject == nullptr || subject->isa<Constant>() ||
            constant_side == nullptr || !constant_side->isa<Constant>() ||
            subject->type() != constant_side->type()) {
            return;
        }
        auto *constant =
            static_cast<Constant *>(const_cast<Value *>(constant_side));
        if (cmp_op == ArithmeticOp::BINARY_EQUAL) {
            record_fact(facts, subject, constant, assume, block, position);
        } else if (cmp_op == ArithmeticOp::BINARY_NOT_EQUAL &&
                   operand_type->is_bool()) {
            bool value = constant->as<bool>();
            value = !value;
            auto *replacement =
                module->create_constant(Type::of<bool>(), &value);
            record_fact(facts, subject, replacement, assume, block, position);
        }
    };
    if (rhs->isa<Constant>() && !lhs->isa<Constant>()) {
        try_equality(lhs, effective_op, rhs);
    } else if (lhs->isa<Constant>() && !rhs->isa<Constant>()) {
        try_equality(rhs, swap_comparison(effective_op), lhs);
    }
}

// Applies equality and boolean facts implied by executing `AssumeInst`s to
// operand uses they dominate. Returns the number of replaced operand uses.
[[nodiscard]] static size_t apply_assume_facts(
    Module *module, FunctionDefinition *def,
    const luisa::unordered_set<BasicBlock *> &executable_blocks) noexcept {
    if (module == nullptr || def == nullptr || def->body_block() == nullptr) {
        return 0u;
    }
    auto has_executable_assume = false;
    for (auto *block : def->basic_blocks()) {
        if (block == nullptr || !executable_blocks.contains(block)) {
            continue;
        }
        for (auto *inst : block->instructions()) {
            if (inst != nullptr && inst->isa<AssumeInst>()) {
                has_executable_assume = true;
                break;
            }
        }
        if (has_executable_assume) { break; }
    }
    if (!has_executable_assume) { return 0u; }
    if (contains_structured_control_flow(def) ||
        function_has_coro_ops(def)) {
        return 0u;
    }
    auto dom_tree = compute_dom_tree(def);
    if (dom_tree.root() == nullptr ||
        dom_tree.root()->block() == nullptr) {
        return 0u;
    }
    luisa::unordered_map<const Instruction *, uint32_t> positions;
    for (auto *block : def->basic_blocks()) {
        if (block == nullptr || !dom_tree.contains(block)) { continue; }
        uint32_t position = 0u;
        for (auto *inst : block->instructions()) {
            if (inst != nullptr) {
                positions.emplace(inst, position++);
            }
        }
    }
    luisa::vector<AssumeFact> facts;
    for (auto *block : def->basic_blocks()) {
        if (block == nullptr || !dom_tree.contains(block) ||
            !executable_blocks.contains(block)) {
            continue;
        }
        for (auto *inst : block->instructions()) {
            if (inst == nullptr || !inst->isa<AssumeInst>()) { continue; }
            auto *assume = static_cast<const AssumeInst *>(inst);
            if (assume->condition() == nullptr) { continue; }
            auto pos_iter = positions.find(inst);
            if (pos_iter == positions.end()) { continue; }
            collect_condition_facts(
                module, assume, block, pos_iter->second,
                assume->condition(), true, 0, facts);
        }
    }
    if (facts.empty()) { return 0u; }
    luisa::unordered_map<const Value *, luisa::vector<const AssumeFact *>>
        facts_by_subject;
    for (auto &fact : facts) {
        facts_by_subject[fact.subject].emplace_back(&fact);
    }
    auto select_constant = [](Constant *&chosen, Constant *candidate) noexcept {
        if (candidate == nullptr) { return true; }
        if (chosen == nullptr) {
            chosen = candidate;
            return true;
        }
        return constants_equal(chosen, candidate);
    };
    auto substitutions = size_t{0u};
    for (auto *block : def->basic_blocks()) {
        if (block == nullptr || !dom_tree.contains(block) ||
            !executable_blocks.contains(block)) {
            continue;
        }
        for (auto *user : block->instructions()) {
            if (user == nullptr) { continue; }
            auto user_iter = positions.find(user);
            if (user_iter == positions.end()) { continue; }
            auto user_position = user_iter->second;
            if (auto *phi = user->isa<PhiInst>() ?
                                static_cast<PhiInst *>(user) :
                                nullptr) {
                for (size_t i = 0u; i < phi->incoming_count(); ++i) {
                    auto incoming = phi->incoming_use(i);
                    auto *use = incoming.value;
                    if (use == nullptr || incoming.block == nullptr) {
                        continue;
                    }
                    auto *subject = use->value();
                    if (subject == nullptr || subject->isa<Constant>()) {
                        continue;
                    }
                    auto iter = facts_by_subject.find(subject);
                    if (iter == facts_by_subject.end()) { continue; }
                    Constant *chosen = nullptr;
                    auto conflict = false;
                    for (auto *fact : iter->second) {
                        if (!dom_tree.dominates(
                                fact->assume_block, incoming.block)) {
                            continue;
                        }
                        if (!select_constant(chosen, fact->replacement)) {
                            conflict = true;
                            break;
                        }
                    }
                    if (!conflict && chosen != nullptr &&
                        chosen != subject &&
                        chosen->type() == subject->type()) {
                        User::set_operand_use_value(use, chosen);
                        ++substitutions;
                    }
                }
                continue;
            }
            auto uses = user->operand_uses();
            for (auto *use : uses) {
                if (use == nullptr) { continue; }
                auto *subject = use->value();
                if (subject == nullptr || subject->isa<Constant>()) {
                    continue;
                }
                auto iter = facts_by_subject.find(subject);
                if (iter == facts_by_subject.end()) { continue; }
                Constant *chosen = nullptr;
                auto conflict = false;
                for (auto *fact : iter->second) {
                    auto applies = false;
                    if (fact->assume_block == block) {
                        applies = fact->assume_position < user_position;
                    } else {
                        applies = dom_tree.dominates(fact->assume_block, block);
                    }
                    if (!applies) { continue; }
                    if (!select_constant(chosen, fact->replacement)) {
                        conflict = true;
                        break;
                    }
                }
                if (!conflict && chosen != nullptr &&
                    chosen != subject &&
                    chosen->type() == subject->type()) {
                    User::set_operand_use_value(use, chosen);
                    ++substitutions;
                }
            }
        }
    }
    return substitutions;
}

}// namespace sccp_assume_detail

struct SCCPSolver {

    Module *module{nullptr};
    // Intraprocedural runs keep the historical single-function semantics: every
    // argument is opaque and every call result is unknown. Interprocedural runs
    // build one module-wide lattice where closed internal callables receive the
    // meet of their call-site arguments and propagate their return lattice back
    // into the caller.
    bool interprocedural{false};
    luisa::unordered_map<Value *, LatticeValue> value_lattice;
    luisa::unordered_set<BasicBlock *> executable_blocks;
    luisa::unordered_set<std::pair<BasicBlock *, BasicBlock *>, EdgeHash, EdgeEqual> executable_edges;
    luisa::vector<Instruction *> ssa_worklist;
    luisa::vector<BasicBlock *> cfg_worklist;
    // One semantic coroutine graph per function domain. Blocks belong to
    // different functions in an interprocedural solve, so the executable-block
    // discovery has to select the graph of the block's own function.
    luisa::unordered_map<FunctionDefinition *, luisa::unique_ptr<CoroSemanticGraph>> coro_graphs;
    // Callables whose every use is an ordinary call site with a matching arity.
    // Only these may receive call-site argument lattices; everything else keeps
    // an externally fixed ABI and is treated as a root with opaque arguments.
    luisa::unordered_set<FunctionDefinition *> closed_internal_callables;
    // Meet of all reachable return values per function. Absent means TOP.
    luisa::unordered_map<FunctionDefinition *, LatticeValue> return_lattice;

    void prepare_coro_graph(FunctionDefinition *def) noexcept {
        if (def == nullptr || def->body_block() == nullptr) { return; }
        auto graph = luisa::make_unique<CoroSemanticGraph>(def);
        if (graph->valid()) {
            coro_graphs.emplace(def, std::move(graph));
        }
    }

    [[nodiscard]] const CoroSemanticGraph *coro_graph_for(FunctionDefinition *def) const noexcept {
        if (def == nullptr) { return nullptr; }
        auto iter = coro_graphs.find(def);
        return iter == coro_graphs.end() ? nullptr : iter->second.get();
    }

    [[nodiscard]] static FunctionDefinition *definition_of(Function *function) noexcept {
        return function == nullptr ? nullptr : function->definition();
    }

    template<typename Visit>
    void traverse_domain_blocks(FunctionDefinition *def,
                                Visit &&visit) noexcept {
        if (auto graph = coro_graph_for(def)) {
            for (size_t i = 0u; i < graph->block_count(); ++i) {
                visit(graph->block(i));
            }
        } else {
            def->traverse_basic_blocks(
                std::forward<Visit>(visit));
        }
    }

    template<typename Visit>
    void traverse_domain_instructions(FunctionDefinition *def,
                                      Visit &&visit) noexcept {
        traverse_domain_blocks(
            def, [&](BasicBlock *block) noexcept {
                block->traverse_instructions(visit);
            });
    }

    void mark_all_successors_executable(BasicBlock *block) noexcept {
        if (block == nullptr) { return; }
        if (auto graph = coro_graph_for(definition_of(block->parent_function()))) {
            auto id = graph->block_id(block);
            for (auto successor : graph->successors(id)) {
                mark_edge_executable(block,
                                     graph->block(successor));
            }
        } else {
            block->traverse_successors(
                true, [&](BasicBlock *successor) noexcept {
                    mark_edge_executable(block, successor);
                });
        }
    }

    [[nodiscard]] LatticeValue get_lattice(Value *v) noexcept {
        if (v == nullptr) return LatticeValue::make_bottom();
        switch (v->derived_value_tag()) {
            case DerivedValueTag::CONSTANT:
                return LatticeValue::make_constant(static_cast<Constant *>(v));
            case DerivedValueTag::UNDEFINED:
                return LatticeValue::make_bottom();
            case DerivedValueTag::ARGUMENT: {
                if (!interprocedural) {
                    // Intraprocedural runs cannot see call sites: every formal
                    // argument is a runtime value and therefore unknown.
                    return LatticeValue::make_bottom();
                }
                auto argument = static_cast<Argument *>(v);
                if (!argument->is_value() || argument->type() == nullptr) {
                    // References and resources are memory identities, never
                    // compile-time constants.
                    return LatticeValue::make_bottom();
                }
                if (auto iter = value_lattice.find(v); iter != value_lattice.end()) {
                    return iter->second;
                }
                // An unseeded value argument of a closed internal callable starts
                // at TOP so that call sites can meet into it. Arguments of root
                // functions are seeded to BOTTOM instead.
                if (closed_internal_callables.contains(definition_of(argument->parent_function()))) {
                    return LatticeValue::make_top();
                }
                return LatticeValue::make_bottom();
            }
            // Special registers (dispatch_id, thread_id, ...) and other
            // non-instruction runtime values are not statically known.
            // Treating them as TOP would let phi meets and arithmetic folds collapse
            // to a wrong constant; they must start at BOTTOM so the lattice stays sound.
            case DerivedValueTag::SPECIAL_REGISTER: [[fallthrough]];
            case DerivedValueTag::FUNCTION: [[fallthrough]];
            case DerivedValueTag::BASIC_BLOCK:
                return LatticeValue::make_bottom();
            default:
                break;
        }
        auto it = value_lattice.find(v);
        if (it != value_lattice.end()) return it->second;
        return LatticeValue::make_top();
    }

    bool update_lattice(Value *v, LatticeValue new_val) noexcept {
        auto &current = value_lattice[v];
        auto merged = current.meet(new_val);
        if (merged.state != current.state || merged.constant != current.constant) {
            current = merged;
            return true;
        }
        return false;
    }

    bool is_edge_executable(BasicBlock *from, BasicBlock *to) noexcept {
        return executable_edges.contains({from, to});
    }

    void mark_edge_executable(BasicBlock *from, BasicBlock *to) noexcept {
        if (executable_edges.emplace(from, to).second) {
            if (executable_blocks.emplace(to).second) {
                cfg_worklist.push_back(to);
            } else {
                for (auto inst : to->instructions()) {
                    if (inst->isa<PhiInst>()) {
                        ssa_worklist.push_back(inst);
                    }
                }
            }
        }
    }

    void mark_block_executable(BasicBlock *block) noexcept {
        if (executable_blocks.emplace(block).second) {
            cfg_worklist.push_back(block);
        }
    }

    void enqueue_users(Value *v) noexcept {
        if (v == nullptr) { return; }
        for (auto &&use : v->use_list()) {
            auto user = use->user();
            if (user == nullptr || !user->isa<Instruction>()) { continue; }
            auto user_inst = static_cast<Instruction *>(user);
            if (executable_blocks.contains(user_inst->parent_block())) {
                ssa_worklist.push_back(user_inst);
            }
        }
    }

    void visit_phi(PhiInst *phi) noexcept {
        auto result = LatticeValue::make_top();
        for (size_t i = 0; i < phi->incoming_count(); ++i) {
            auto inc = phi->incoming(i);
            if (!is_edge_executable(inc.block, phi->parent_block())) continue;
            auto val = get_lattice(inc.value);
            result = result.meet(val);
            if (result.is_bottom()) break;
        }
        if (update_lattice(phi, result)) {
            enqueue_users(phi);
        }
    }

      void visit_arithmetic(ArithmeticInst *inst) noexcept {
          if (inst->op() == ArithmeticOp::EXPECT) {
              // EXPECT is a pure copy of operand(0); propagate that lattice only,
              // never the expected value in operand(1).
              auto result = inst->operand_count() >= 1u ?
                                get_lattice(inst->operand(0u)) :
                                LatticeValue::make_bottom();
              if (result.is_constant() &&
                  (result.constant == nullptr ||
                   inst->type() == nullptr ||
                   result.constant->type() != inst->type())) {
                  result = LatticeValue::make_bottom();
              }
              if (update_lattice(inst, result)) {
                  enqueue_users(inst);
              }
              return;
          }
          luisa::vector<Constant *> const_operands;
        bool all_const = true;
        bool any_bottom = false;
        for (size_t i = 0; i < inst->operand_count(); ++i) {
            auto lat = get_lattice(inst->operand(i));
            if (lat.is_bottom()) {
                any_bottom = true;
            } else if (lat.is_top()) {
                all_const = false;
            } else {
                const_operands.push_back(lat.constant);
            }
        }

        LatticeValue result;
        if (any_bottom) {
            result = LatticeValue::make_bottom();
        } else if (!all_const) {
            result = LatticeValue::make_top();
        } else {
            auto folded = try_fold_arithmetic_for_sccp(
                module, inst->op(), inst->type(),
                luisa::span<Constant *const>{const_operands.data(), const_operands.size()});
            result = folded ? LatticeValue::make_constant(folded) : LatticeValue::make_bottom();
        }

        if (update_lattice(inst, result)) {
            enqueue_users(inst);
        }
    }

    void visit_call(CallInst *call) noexcept {
        if (!interprocedural) {
            // Single-function semantics: the result of a call is never known.
            if (call->type() != nullptr) {
                update_lattice(call, LatticeValue::make_bottom());
            }
            return;
        }
        auto callee = definition_of(call->callee());
        if (callee == nullptr || callee->body_block() == nullptr) {
            // External declaration or opaque callee: the result is unknown.
            if (call->type() != nullptr &&
                update_lattice(call, LatticeValue::make_bottom())) {
                enqueue_users(call);
            }
            return;
        }
        // Reaching an executable call makes the callee body executable. Every
        // block of that body is then visited exactly like a root body.
        mark_block_executable(callee->body_block());
        if (closed_internal_callables.contains(callee)) {
            // Meet every actual argument into the matching formal argument.
            size_t index = 0u;
            for (auto argument : callee->arguments()) {
                if (index >= call->argument_count()) { break; }
                if (argument->is_value() && argument->type() != nullptr &&
                    update_lattice(argument, get_lattice(call->argument(index)))) {
                    enqueue_users(argument);
                }
                ++index;
            }
        }
        if (call->type() != nullptr) {
            auto iter = return_lattice.find(callee);
            auto result = iter != return_lattice.end() ?
                              iter->second :
                              LatticeValue::make_top();
            // A constant kept across a return-type mismatch cannot be
            // substituted into the caller; degrade it instead of folding.
            if (result.is_constant() &&
                (result.constant == nullptr ||
                 result.constant->type() != call->type())) {
                result = LatticeValue::make_bottom();
            }
            if (update_lattice(call, result)) {
                enqueue_users(call);
            }
        }
    }

    void visit_return(ReturnInst *ret) noexcept {
        auto block = ret->parent_block();
        if (block == nullptr) { return; }
        auto def = definition_of(block->parent_function());
        if (def == nullptr || def->type() == nullptr) { return; }
        auto value = ret->return_value();
        auto value_lattice = value != nullptr ?
                                 get_lattice(value) :
                                 LatticeValue::make_bottom();
        auto &slot = return_lattice[def];
        auto merged = slot.meet(value_lattice);
        if (merged.state == slot.state && merged.constant == slot.constant) {
            return;
        }
        slot = merged;
        // The callee's return lattice changed: every executable call site has to
        // be re-visited so that the new value propagates into the caller.
        for (auto &&use : def->use_list()) {
            auto user = use->user();
            if (user == nullptr || !user->isa<CallInst>()) { continue; }
            auto call = static_cast<CallInst *>(user);
            if (call->callee() != def ||
                use != call->operand_use(CallInst::operand_index_callee)) {
                continue;
            }
            if (executable_blocks.contains(call->parent_block())) {
                ssa_worklist.push_back(call);
            }
        }
    }

    void visit_terminator(Instruction *term) noexcept {
        auto block = term->parent_block();
        switch (term->derived_instruction_tag()) {
            case DerivedInstructionTag::BRANCH: {
                auto br = static_cast<BranchInst *>(term);
                if (auto target = br->target_block()) {
                    mark_edge_executable(block, target);
                }
                break;
            }
            case DerivedInstructionTag::CONDITIONAL_BRANCH: {
                auto cond_br = static_cast<ConditionalBranchTerminatorInstruction *>(term);
                auto cond_lat = get_lattice(cond_br->condition());
                if (cond_lat.is_constant() && cond_lat.constant->type()->is_bool()) {
                    bool val = cond_lat.constant->as<bool>();
                    if (val) {
                        if (auto tb = cond_br->true_block()) mark_edge_executable(block, tb);
                    } else {
                        if (auto fb = cond_br->false_block()) mark_edge_executable(block, fb);
                    }
                } else {
                    if (auto tb = cond_br->true_block()) mark_edge_executable(block, tb);
                    if (auto fb = cond_br->false_block()) mark_edge_executable(block, fb);
                }
                break;
            }
            case DerivedInstructionTag::IF: {
                // Structured IF: rewrite() does not flatten this terminator (the
                // structural frame must be preserved for destructure_cfg). Both
                // successor edges remain reachable at runtime regardless of the
                // condition's lattice value, so conservatively mark both
                // executable to keep downstream phi lattices sound.
                auto cond_br = static_cast<ConditionalBranchTerminatorInstruction *>(term);
                if (auto tb = cond_br->true_block()) mark_edge_executable(block, tb);
                if (auto fb = cond_br->false_block()) mark_edge_executable(block, fb);
                break;
            }
            case DerivedInstructionTag::INDEXED_BRANCH: {
                auto *indexed_branch =
                    static_cast<IndexedBranchInst *>(term);
                auto selector = get_lattice(indexed_branch->value());
                if (selector.is_constant()) {
                    if (auto case_value =
                            decode_indexed_branch_constant(
                                selector.constant)) {
                        auto *target = indexed_branch->default_block();
                        for (auto i = 0u;
                             i < indexed_branch->case_count(); i++) {
                            if (indexed_branch->case_value(i) ==
                                *case_value) {
                                target =
                                    indexed_branch->case_block(i);
                                break;
                            }
                        }
                        if (target != nullptr) {
                            mark_edge_executable(block, target);
                        }
                        break;
                    }
                }
                if (auto *target =
                        indexed_branch->default_block()) {
                    mark_edge_executable(block, target);
                }
                for (auto i = 0u;
                     i < indexed_branch->case_count(); i++) {
                    if (auto *target =
                            indexed_branch->case_block(i)) {
                        mark_edge_executable(block, target);
                    }
                }
                break;
            }
            case DerivedInstructionTag::RETURN: {
                if (interprocedural) {
                    visit_return(static_cast<ReturnInst *>(term));
                }
                mark_all_successors_executable(block);
                break;
            }
            default: {
                mark_all_successors_executable(block);
                break;
            }
        }
    }

    void visit_instruction(Instruction *inst) noexcept {
        if (inst->isa<PhiInst>()) {
            visit_phi(static_cast<PhiInst *>(inst));
        } else if (inst->isa<ArithmeticInst>()) {
            visit_arithmetic(static_cast<ArithmeticInst *>(inst));
        } else if (inst->isa<CallInst>()) {
            visit_call(static_cast<CallInst *>(inst));
        } else if (inst->is_terminator()) {
            visit_terminator(inst);
        } else {
            if (inst->type() != nullptr) {
                update_lattice(inst, LatticeValue::make_bottom());
            }
        }
    }

    void visit_block(BasicBlock *block) noexcept {
        for (auto inst : block->instructions()) {
            visit_instruction(inst);
        }
    }

    void run_worklist() noexcept {
        while (!cfg_worklist.empty() || !ssa_worklist.empty()) {
            while (!cfg_worklist.empty()) {
                auto block = cfg_worklist.back();
                cfg_worklist.pop_back();
                visit_block(block);
            }
            while (!ssa_worklist.empty()) {
                auto inst = ssa_worklist.back();
                ssa_worklist.pop_back();
                if (executable_blocks.contains(inst->parent_block())) {
                    visit_instruction(inst);
                }
            }
        }
    }

    void solve(FunctionDefinition *def) noexcept {
        prepare_coro_graph(def);
        mark_block_executable(def->body_block());
        run_worklist();
    }

    // A callable is a closed internal callable when every use of it is an
    // ordinary call site with a matching arity. Such a callable has no address
    // taken, no externally fixed ABI and no signature constraint, so its formal
    // arguments describe exactly the values passed by its call sites.
    [[nodiscard]] static bool is_closed_internal_callable(FunctionDefinition *def) noexcept {
        if (def == nullptr || def->body_block() == nullptr) { return false; }
        if (def->derived_function_tag() != DerivedFunctionTag::CALLABLE) {
            return false;
        }
        if (def->find_metadata<SignatureConstraintMD>() != nullptr) {
            return false;
        }
        auto argument_count = def->arguments().count_size();
        for (auto &&use : def->use_list()) {
            auto user = use->user();
            if (user == nullptr || !user->isa<CallInst>()) { return false; }
            auto call = static_cast<CallInst *>(user);
            // Passing the function as an ordinary argument, or calling it with
            // a malformed arity, fixes its ABI from the outside.
            if (call->callee() != def ||
                use != call->operand_use(CallInst::operand_index_callee) ||
                call->argument_count() != argument_count) {
                return false;
            }
        }
        return true;
    }

    void solve_module() noexcept {
        // Detect whether the module owns any shader entry point. In a
        // standalone callable-library module (no kernel or raster stage), an
        // uncalled callable is an external library root rather than dead code.
        bool has_entry_point = false;
        for (auto function : module->function_list()) {
            auto def = function->definition();
            if (def == nullptr || def->body_block() == nullptr) { continue; }
            auto tag = def->derived_function_tag();
            if (tag == DerivedFunctionTag::KERNEL ||
                tag == DerivedFunctionTag::RASTER_STAGE) {
                has_entry_point = true;
                break;
            }
        }
        // Classification must precede seeding: it never depends on the lattice.
        for (auto function : module->function_list()) {
            auto def = function->definition();
            if (def == nullptr || def->body_block() == nullptr) { continue; }
            prepare_coro_graph(def);
            if (is_closed_internal_callable(def) &&
                (has_entry_point || !def->use_list().empty())) {
                closed_internal_callables.emplace(def);
            }
        }
        for (auto function : module->function_list()) {
            auto def = function->definition();
            if (def == nullptr || def->body_block() == nullptr) { continue; }
            if (closed_internal_callables.contains(def)) {
                // Closed callables are reached only through executable calls.
                // References and resources are memory identities and opaque even
                // when the callable is closed; value arguments stay at TOP so
                // that call sites can meet into them.
                for (auto argument : def->arguments()) {
                    if (!argument->is_value() || argument->type() == nullptr) {
                        update_lattice(argument, LatticeValue::make_bottom());
                    }
                }
            } else {
                // Root / external-entry function: it runs with unknown arguments.
                mark_block_executable(def->body_block());
                for (auto argument : def->arguments()) {
                    update_lattice(argument, LatticeValue::make_bottom());
                }
            }
        }
        run_worklist();
    }

    [[nodiscard]] size_t propagate_assumes(FunctionDefinition *def) noexcept {
        return sccp_assume_detail::apply_assume_facts(
            module, def, executable_blocks);
    }

    SCCPInfo rewrite(FunctionDefinition *def) noexcept {
        SCCPInfo info;
        if (def == nullptr || def->body_block() == nullptr) { return info; }
        if (interprocedural && !executable_blocks.contains(def->body_block())) {
            // Unreachable callables are never rewritten: their bodies may still
            // be re-entered from an unknown entry point.
            return info;
        }
        luisa::vector<Instruction *> to_replace;
        luisa::unordered_map<BasicBlock *, LoopInst *> loop_prepares;
        traverse_domain_blocks(def, [&](BasicBlock *block) noexcept {
            if (block != nullptr && block->is_terminated() &&
                block->terminator()->isa<LoopInst>()) {
                auto *loop = static_cast<LoopInst *>(
                    block->terminator());
                if (loop->prepare_block() != nullptr) {
                    loop_prepares.emplace(loop->prepare_block(), loop);
                }
            }
        });

        // 1. Constant formal value arguments of closed internal callables. The
        // signature itself is not mutated here: dead_arg_elim owns that, and an
        // annotated argument keeps its uses because the replacement constant
        // cannot own argument-local metadata.
        if (interprocedural && closed_internal_callables.contains(def)) {
            for (auto argument : def->arguments()) {
                if (!argument->is_value() || argument->type() == nullptr ||
                    !argument->metadata_list().empty() ||
                    argument->use_list().empty()) {
                    continue;
                }
                auto lat = get_lattice(argument);
                if (lat.is_constant() && lat.constant != nullptr &&
                    lat.constant->type() == argument->type()) {
                    argument->replace_all_uses_with(lat.constant);
                    info.folded_inst_count++;
                }
            }
        }

        traverse_domain_instructions(def, [&](Instruction *inst) noexcept {
            if (inst->is_terminator()) return;
            if (inst->isa<PhiInst>() || inst->isa<ArithmeticInst>()) {
                auto lat = get_lattice(inst);
                if (lat.is_constant()) {
                    to_replace.push_back(inst);
                }
            }
        });

        for (auto inst : to_replace) {
            // SCCP constants are module-uniqued and cannot be the unique owner
            // of metadata from one source instruction.
            if (!inst->metadata_list().empty()) { continue; }
            auto lat = get_lattice(inst);
            inst->replace_all_uses_with(lat.constant);
            inst->remove_self();
            info.folded_inst_count++;
        }

        // 2. Constant call results. A call is never removed even when its result
        // is a known constant: the callee may still perform memory, resource,
        // atomic or print side effects. Only its result uses are folded.
        if (interprocedural) {
            luisa::vector<CallInst *> calls;
            traverse_domain_instructions(def, [&](Instruction *inst) noexcept {
                if (inst->isa<CallInst>()) {
                    calls.emplace_back(static_cast<CallInst *>(inst));
                }
            });
            for (auto call : calls) {
                if (call->type() == nullptr ||
                    !call->metadata_list().empty() ||
                    call->use_list().empty()) {
                    continue;
                }
                auto lat = get_lattice(call);
                if (lat.is_constant() && lat.constant != nullptr &&
                    lat.constant->type() == call->type()) {
                    call->replace_all_uses_with(lat.constant);
                    info.folded_inst_count++;
                }
            }
        }

        traverse_domain_blocks(def, [&](BasicBlock *block) noexcept {
            if (!executable_blocks.contains(block)) return;
            auto term = block->terminator();
            // Only flatten plain conditional branches. Structured terminators (IF,
            // LOOP, SWITCH, ...) carry a merge_block and structural semantics that
            // destructure_cfg relies on; collapsing them here would corrupt the
            // structured CFG frame.
            if (term->derived_instruction_tag() != DerivedInstructionTag::CONDITIONAL_BRANCH) return;
            auto cond_br = static_cast<ConditionalBranchTerminatorInstruction *>(term);
            auto cond_lat = get_lattice(cond_br->condition());
            if (!cond_lat.is_constant() || !cond_lat.constant->type()->is_bool()) return;
            bool val = cond_lat.constant->as<bool>();
            auto kept = val ? cond_br->true_block() : cond_br->false_block();
            auto dropped = val ? cond_br->false_block() : cond_br->true_block();
            if (kept == nullptr) return;
            if (!val) {
                auto prepare = loop_prepares.find(block);
                if (prepare != loop_prepares.end() &&
                    cond_br->true_block() ==
                        prepare->second->body_block() &&
                    cond_br->false_block() ==
                        prepare->second->merge_block()) {
                    // Keep the canonical zero-trip structured-loop prepare.
                    // Replacing it with Branch(merge) while retaining the
                    // owning LoopInst breaks the role contract.
                    return;
                }
            }
            // The block is no longer a predecessor of `dropped`. Strip stale phi
            // incomings now so downstream passes don't observe dangling references.
            // Skipped if both edges go to the same block (dropping would also strip
            // the surviving incoming).
            if (dropped != nullptr && dropped != kept) {
                for (auto inst : dropped->instructions()) {
                    if (!inst->isa<PhiInst>()) continue;
                    auto phi = static_cast<PhiInst *>(inst);
                    for (size_t i = phi->incoming_count(); i-- > 0;) {
                        if (phi->incoming(i).block == block) {
                            phi->remove_incoming(i);
                        }
                    }
                }
            }
            auto removed = term->remove_self();
            XIRBuilder builder;
            builder.set_insertion_point(block);
            auto *branch = builder.br(kept);
            for (auto *metadata : removed->metadata_list()) {
                branch->metadata_list().push_front(metadata->clone());
            }
            info.removed_branch_count++;
        });

        traverse_domain_blocks(def, [&](BasicBlock *block) noexcept {
            if (!executable_blocks.contains(block)) { return; }
            auto *term = block->terminator();
            if (!term->isa<IndexedBranchInst>()) { return; }
            auto *indexed_branch =
                static_cast<IndexedBranchInst *>(term);
            auto selector = get_lattice(indexed_branch->value());
            if (!selector.is_constant()) { return; }
            auto case_value =
                decode_indexed_branch_constant(selector.constant);
            if (!case_value) { return; }
            auto *kept = indexed_branch->default_block();
            for (auto i = 0u;
                 i < indexed_branch->case_count(); i++) {
                if (indexed_branch->case_value(i) == *case_value) {
                    kept = indexed_branch->case_block(i);
                    break;
                }
            }
            if (kept == nullptr) { return; }
            luisa::unordered_set<BasicBlock *> dropped;
            if (auto *target = indexed_branch->default_block();
                target != nullptr && target != kept) {
                dropped.emplace(target);
            }
            for (auto i = 0u;
                 i < indexed_branch->case_count(); i++) {
                if (auto *target =
                        indexed_branch->case_block(i);
                    target != nullptr && target != kept) {
                    dropped.emplace(target);
                }
            }
            for (auto *target : dropped) {
                for (auto *inst : target->instructions()) {
                    if (!inst->isa<PhiInst>()) { continue; }
                    auto *phi = static_cast<PhiInst *>(inst);
                    for (auto i = phi->incoming_count();
                         i-- > 0u;) {
                        if (phi->incoming(i).block == block) {
                            phi->remove_incoming(i);
                        }
                    }
                }
            }
            auto removed = term->remove_self();
            XIRBuilder builder;
            builder.set_insertion_point(block);
            auto *branch = builder.br(kept);
            for (auto *metadata : removed->metadata_list()) {
                branch->metadata_list().push_front(metadata->clone());
            }
            info.removed_branch_count++;
        });

        return info;
    }
};

[[nodiscard]] static bool is_scalar_comparison(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_LESS:
        case ArithmeticOp::BINARY_GREATER:
        case ArithmeticOp::BINARY_LESS_EQUAL:
        case ArithmeticOp::BINARY_GREATER_EQUAL:
        case ArithmeticOp::BINARY_EQUAL:
        case ArithmeticOp::BINARY_NOT_EQUAL:
            return true;
        default:
            return false;
    }
}

// Scalar comparisons produce a boolean result while their operands keep the
// integer type, so `eval_scalar_op` (which derives the operand type from the
// result type) cannot evaluate them. Folding exact integer comparisons is what
// makes interprocedural constant arguments and returns pay off as pruned
// branches. Float comparisons stay unfolded: reproducing IEEE NaN semantics
// exactly is the const-fold pass' contract, not this one's.
[[nodiscard]] static Constant *try_fold_scalar_comparison_for_sccp(
    Module *module, ArithmeticOp op, const Type *type,
    luisa::span<Constant *const> operands) noexcept {
    if (module == nullptr || type == nullptr ||
        type->tag() != Type::Tag::BOOL ||
        operands.size() < 2u || operands[0] == nullptr ||
        operands[1] == nullptr) {
        return nullptr;
    }
    auto operand_type = operands[0]->type();
    if (operand_type == nullptr || operands[1]->type() != operand_type) {
        return nullptr;
    }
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
    bool result = false;
    switch (operand_type->tag()) {
        case Type::Tag::BOOL:
            result = compare(operands[0]->as<bool>(), operands[1]->as<bool>());
            break;
        case Type::Tag::INT8:
            result = compare(operands[0]->as<int8_t>(), operands[1]->as<int8_t>());
            break;
        case Type::Tag::UINT8:
            result = compare(operands[0]->as<uint8_t>(), operands[1]->as<uint8_t>());
            break;
        case Type::Tag::INT16:
            result = compare(operands[0]->as<int16_t>(), operands[1]->as<int16_t>());
            break;
        case Type::Tag::UINT16:
            result = compare(operands[0]->as<uint16_t>(), operands[1]->as<uint16_t>());
            break;
        case Type::Tag::INT32:
            result = compare(operands[0]->as<int32_t>(), operands[1]->as<int32_t>());
            break;
        case Type::Tag::UINT32:
            result = compare(operands[0]->as<uint32_t>(), operands[1]->as<uint32_t>());
            break;
        case Type::Tag::INT64:
            result = compare(operands[0]->as<int64_t>(), operands[1]->as<int64_t>());
            break;
        case Type::Tag::UINT64:
            result = compare(operands[0]->as<uint64_t>(), operands[1]->as<uint64_t>());
            break;
        default:
            return nullptr;
    }
    return module->create_constant(type, &result);
}

// Minimal constant folder for SCCP — evaluates pure arithmetic on constant operands.
Constant *try_fold_arithmetic_for_sccp(Module *module, ArithmeticOp op,
                                       const Type *type,
                                       luisa::span<Constant *const> operands) noexcept {
    if (type == nullptr || operands.empty()) return nullptr;
    switch (op) {
        case ArithmeticOp::AGGREGATE:
        case ArithmeticOp::SHUFFLE:
        case ArithmeticOp::INSERT:
        case ArithmeticOp::EXTRACT:
        case ArithmeticOp::ALL:
        case ArithmeticOp::ANY:
        case ArithmeticOp::REDUCE_SUM:
        case ArithmeticOp::REDUCE_PRODUCT:
        case ArithmeticOp::REDUCE_MIN:
        case ArithmeticOp::REDUCE_MAX:
        case ArithmeticOp::OUTER_PRODUCT:
        case ArithmeticOp::MATRIX_COMP_NEG:
        case ArithmeticOp::MATRIX_COMP_ADD:
        case ArithmeticOp::MATRIX_COMP_SUB:
        case ArithmeticOp::MATRIX_COMP_MUL:
        case ArithmeticOp::MATRIX_COMP_DIV:
        case ArithmeticOp::MATRIX_LINALG_MUL:
        case ArithmeticOp::MATRIX_DETERMINANT:
        case ArithmeticOp::MATRIX_TRANSPOSE:
        case ArithmeticOp::MATRIX_INVERSE:
        case ArithmeticOp::CROSS:
        case ArithmeticOp::DOT:
        // DOT2ADD's fused/unfused rounding is target-dependent; never fold it
        // with host numerics (same boundary as the const-fold pass).
        case ArithmeticOp::DOT2ADD:
        // The DP4A family is exact integer arithmetic, but folding it here
        // would erase the one opcode a target can still lower to
        // OpSDot/OpUDot/OpSDotSU (or __dp4a); the const-fold pass owns it.
        case ArithmeticOp::DOT4X8:
        case ArithmeticOp::DOT4X8_U:
        case ArithmeticOp::DOT4X8_SU:
        // Cyclic trig: target-dependent semantics (native 2pi form or the
        // never fold them with host numerics.
          case ArithmeticOp::SIN_2PI:
          case ArithmeticOp::COS_2PI:
          case ArithmeticOp::SINCOS_2PI:
          case ArithmeticOp::EXPECT:
          case ArithmeticOp::LENGTH:
        case ArithmeticOp::LENGTH_SQUARED:
        case ArithmeticOp::NORMALIZE:
        case ArithmeticOp::FACEFORWARD:
        case ArithmeticOp::REFLECT:
        case ArithmeticOp::SELECT:
            return nullptr;
        default:
            break;
    }

    if (is_scalar_comparison(op)) {
        return try_fold_scalar_comparison_for_sccp(
            module, op, type, operands);
    }

    if (!type->is_scalar()) return nullptr;

    auto size = type->size();
    luisa::vector<std::byte> result_data(size);
    std::memset(result_data.data(), 0, size);

    auto get_data = [&](size_t i) -> const void * {
        return i < operands.size() ? operands[i]->data() : nullptr;
    };

    auto ok = op == ArithmeticOp::POW_INT && operands.size() > 1u ?
                  eval_pow_int_op(
                      type, operands[1]->type(), result_data.data(),
                      get_data(0), get_data(1)) :
                  eval_scalar_op(type, op, result_data.data(),
                                 get_data(0),
                                 operands.size() > 1u ?
                                     operands[1u]->type() :
                                     nullptr,
                                 get_data(1), get_data(2));
    if (!ok) return nullptr;
    return module->create_constant(type, result_data.data());
}

static void run_sccp_on_function(Function *function, SCCPInfo &info) noexcept {
    if (function == nullptr) { return; }
    auto def = function->definition();
    if (def == nullptr || def->body_block() == nullptr) return;
    auto *module = function->parent_module();
    constexpr uint32_t kMaxAssumeRounds = 8u;
    for (uint32_t round = 0u; round < kMaxAssumeRounds; ++round) {
        SCCPSolver solver;
        solver.module = module;
        solver.interprocedural = false;
        solver.solve(def);
        auto propagated = solver.propagate_assumes(def);
        if (propagated == 0u) {
            auto result = solver.rewrite(def);
            info.folded_inst_count += result.folded_inst_count;
            info.removed_branch_count += result.removed_branch_count;
            return;
        }
        info.folded_inst_count += propagated;
    }
    SCCPSolver solver;
    solver.module = module;
    solver.interprocedural = false;
    solver.solve(def);
    auto result = solver.rewrite(def);
    info.folded_inst_count += result.folded_inst_count;
    info.removed_branch_count += result.removed_branch_count;
}

static void run_sccp_on_module(Module *module, SCCPInfo &info) noexcept {
    constexpr uint32_t kMaxAssumeRounds = 8u;
    for (uint32_t round = 0u; round < kMaxAssumeRounds; ++round) {
        SCCPSolver solver;
        solver.module = module;
        solver.interprocedural = true;
        solver.solve_module();
        auto propagated = size_t{0u};
        for (auto function : module->function_list()) {
            auto def = function == nullptr ? nullptr : function->definition();
            if (def == nullptr || def->body_block() == nullptr) { continue; }
            if (!solver.executable_blocks.contains(def->body_block())) {
                continue;
            }
            propagated += solver.propagate_assumes(def);
        }
        if (propagated == 0u) {
            for (auto function : module->function_list()) {
                auto def = function == nullptr ? nullptr : function->definition();
                if (def == nullptr || def->body_block() == nullptr) { continue; }
                auto result = solver.rewrite(def);
                info.folded_inst_count += result.folded_inst_count;
                info.removed_branch_count += result.removed_branch_count;
            }
            return;
        }
        info.folded_inst_count += propagated;
    }
    SCCPSolver solver;
    solver.module = module;
    solver.interprocedural = true;
    solver.solve_module();
    for (auto function : module->function_list()) {
        auto def = function == nullptr ? nullptr : function->definition();
        if (def == nullptr || def->body_block() == nullptr) { continue; }
        auto result = solver.rewrite(def);
        info.folded_inst_count += result.folded_inst_count;
        info.removed_branch_count += result.removed_branch_count;
    }
}

}// namespace detail

SCCPInfo sccp_pass_run_on_function(Function *function) noexcept {
    SCCPInfo info;
    detail::run_sccp_on_function(function, info);
    return info;
}

SCCPInfo sccp_pass_run_on_module(Module *module, PassReport *report) noexcept {
    SCCPInfo info;
    if (module == nullptr) {
        if (report != nullptr) {
            report->set("folded_inst", 0u);
            report->set("removed_branch", 0u);
        }
        return info;
    }
    detail::run_sccp_on_module(module, info);
    if (report != nullptr) {
        report->set("folded_inst", info.folded_inst_count);
        report->set("removed_branch", info.removed_branch_count);
    }
    return info;
}

}// namespace luisa::compute::xir
