#include <luisa/xir/passes/reassociate.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/constant.h>

#include "helpers.h"

namespace luisa::compute::xir {

namespace detail {

[[nodiscard]] static bool has_single_non_assume_use(const Value *value) noexcept {
    return count_non_assume_uses(value) == 1u;
}

[[nodiscard]] static int get_operand_rank(const Value *value,
                                          const luisa::unordered_map<const Value *, size_t> &inst_ranks) noexcept {
    if (value->isa<Constant>()) return 0;
    if (!value->isa<Instruction>()) return 1;
    auto it = inst_ranks.find(value);
    return it != inst_ranks.end() ? static_cast<int>(2 + it->second) : 1;
}

static void linearize_add_mul_operands(Value *value, ArithmeticOp op,
                                       luisa::vector<Value *> &operands,
                                       luisa::vector<ArithmeticInst *> &internal_nodes) noexcept {
    if (value->isa<ArithmeticInst>()) {
        auto inst = static_cast<ArithmeticInst *>(value);
        // Flattening removes the expression-tree identity of this internal
        // node. An annotated node therefore remains an opaque leaf: after
        // reassociation there is no canonical new operation to own its
        // instruction-local metadata.
        if (inst->op() == op && inst->operand_count() == 2 &&
            has_single_non_assume_use(inst) && inst->metadata_list().empty()) {
            linearize_add_mul_operands(inst->operand(0), op, operands, internal_nodes);
            linearize_add_mul_operands(inst->operand(1), op, operands, internal_nodes);
            // Post-order so reverse cleanup removes the outer node before its
            // flattened children lose their remaining uses.
            internal_nodes.emplace_back(inst);
            return;
        }
    }
    operands.push_back(value);
}

static void cleanup_flattened_nodes(luisa::vector<ArithmeticInst *> &internal_nodes) noexcept {
    for (auto it = internal_nodes.rbegin(); it != internal_nodes.rend(); ++it) {
        auto *node = *it;
        if (node != nullptr && node->is_linked() &&
            node->use_list().empty() && node->metadata_list().empty()) {
            node->remove_self();
        }
    }
}

static Value *rebuild_left_associative(const Type *type, ArithmeticOp op,
                                       luisa::span<Value *const> operands,
                                       XIRBuilder &builder) noexcept {
    if (operands.empty()) return nullptr;
    if (operands.size() == 1) return operands[0];
    auto lhs = operands[0];
    for (size_t i = 1; i < operands.size(); ++i) {
        lhs = builder.call(type, op, {lhs, operands[i]});
    }
    return lhs;
}

[[nodiscard]] static bool is_canonical_left_associative(
    ArithmeticInst *root, ArithmeticOp op,
    luisa::span<Value *const> operands) noexcept {
    if (root == nullptr || operands.size() < 2u) { return false; }
    Value *cursor = root;
    for (auto remaining = operands.size(); remaining > 1u; --remaining) {
        if (!cursor->isa<ArithmeticInst>()) { return false; }
        auto *node = static_cast<ArithmeticInst *>(cursor);
        if (node->op() != op || node->operand_count() != 2u ||
            node->operand(1u) != operands[remaining - 1u]) {
            return false;
        }
        if (remaining == 2u) {
            return node->operand(0u) == operands[0u];
        }
        cursor = node->operand(0u);
        // The linearizer only flattens single-use internal nodes. Requiring
        // the same property here makes this predicate exactly describe the
        // expression tree from which `operands` was collected.
        if (!has_single_non_assume_use(cursor)) { return false; }
    }
    return false;
}

static void clone_replacement_metadata(
    const Instruction *source, Value *replacement) noexcept {
    if (replacement == nullptr || !replacement->isa<Instruction>()) { return; }
    auto *replacement_inst = static_cast<Instruction *>(replacement);
    for (auto *metadata : source->metadata_list()) {
        replacement_inst->metadata_list().push_front(metadata->clone());
    }
}

static void process_add_or_mul(ArithmeticInst *inst, ArithmeticOp op,
                               const luisa::unordered_map<const Value *, size_t> &inst_ranks,
                               const ReassociateOptions &options,
                               XIRBuilder &builder,
                               ReassociateInfo &info) noexcept {
    // Phase 1: Linearize operands
    luisa::vector<Value *> operands;
    luisa::vector<ArithmeticInst *> internal_nodes;
    linearize_add_mul_operands(inst->operand(0), op, operands, internal_nodes);
    linearize_add_mul_operands(inst->operand(1), op, operands, internal_nodes);

    // Preserve the pass's existing scope: a standalone binary operation does
    // not need reassociation. Only an actually flattened chain is canonicalized.
    if (operands.size() == 2u &&
        operands[0u] == inst->operand(0u) &&
        operands[1u] == inst->operand(1u)) {
        return;
    }

    std::stable_sort(operands.begin(), operands.end(),
                     [&inst_ranks](Value *a, Value *b) noexcept {
                         return get_operand_rank(a, inst_ranks) < get_operand_rank(b, inst_ranks);
                     });

    if (options.require_simplification_opportunity) {
        size_t constant_count = 0u;
        auto has_duplicate = false;
        for (size_t i = 0u; i < operands.size(); ++i) {
            if (operands[i]->isa<Constant>()) { ++constant_count; }
            if (i > 0u && operands[i] == operands[i - 1u]) {
                has_duplicate = true;
            }
        }
        if (constant_count < 2u && !has_duplicate) { return; }
    }

    // Rebuilding an already canonical tree used to report a change forever
    // and continuously grow dead arithmetic chains. The canonical form is a
    // left-associated tree over the stable rank-sorted leaf sequence.
    if (is_canonical_left_associative(inst, op, operands)) { return; }

    // Phase 3: Rebuild
    builder.set_insertion_point(inst);
    auto replacement = rebuild_left_associative(inst->type(), op, operands, builder);
    if (replacement == nullptr) return;

    clone_replacement_metadata(inst, replacement);
    inst->replace_all_uses_with(replacement);
    inst->remove_self();
    cleanup_flattened_nodes(internal_nodes);
    info.reassociated_inst_count++;
}

static void process_sub(ArithmeticInst *inst,
                        const luisa::unordered_map<const Value *, size_t> &inst_ranks,
                        const ReassociateOptions &options,
                        XIRBuilder &builder,
                        ReassociateInfo &info) noexcept {
    // Linearize: lhs (flatten if single-use BINARY_ADD) + neg_rhs
    luisa::vector<Value *> operands;
    luisa::vector<ArithmeticInst *> internal_nodes;
    linearize_add_mul_operands(inst->operand(0), ArithmeticOp::BINARY_ADD, operands, internal_nodes);

    if (!options.enable_sub_to_add_neg) {
        // Never turn a plain `a - b` into `a + (-b)`: only rewrite an add
        // chain when constants can fold or the rhs cancels an lhs term.
        if (operands.size() < 2u) { return; }
        auto *rhs = inst->operand(1);
        auto rhs_is_constant = rhs->isa<Constant>();
        auto has_constant_on_lhs = false;
        auto has_cancellation = false;
        for (auto *operand : operands) {
            if (rhs_is_constant && operand->isa<Constant>()) {
                has_constant_on_lhs = true;
            }
            if (operand == rhs) {
                has_cancellation = true;
            }
        }
        if (!has_constant_on_lhs && !has_cancellation) { return; }
    }

    builder.set_insertion_point(inst);
    auto neg_rhs = builder.call(inst->type(), ArithmeticOp::UNARY_MINUS, {inst->operand(1)});
    operands.push_back(neg_rhs);

    std::stable_sort(operands.begin(), operands.end(),
                     [&inst_ranks](Value *a, Value *b) noexcept {
                         return get_operand_rank(a, inst_ranks) < get_operand_rank(b, inst_ranks);
                     });

    // Rebuild as add chain
    auto replacement = rebuild_left_associative(inst->type(), ArithmeticOp::BINARY_ADD, operands, builder);
    if (replacement == nullptr) return;

    clone_replacement_metadata(inst, replacement);
    inst->replace_all_uses_with(replacement);
    inst->remove_self();
    cleanup_flattened_nodes(internal_nodes);
    info.reassociated_inst_count++;
}

static void reassociate_on_function(FunctionDefinition *def,
                                    const ReassociateOptions &options,
                                    ReassociateInfo &info) noexcept {
    if (def == nullptr || def->body_block() == nullptr) { return; }
    XIRBuilder builder;

    // Assign ranks to all instructions in traversal order
    luisa::unordered_map<const Value *, size_t> inst_ranks;
    size_t next_rank = 0;
    def->traverse_instructions([&](Instruction *inst) noexcept {
        inst_ranks[inst] = next_rank++;
    });

    // Collect worklist
    luisa::vector<ArithmeticInst *> worklist;
    def->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst->isa<ArithmeticInst>()) {
            auto arith = static_cast<ArithmeticInst *>(inst);
            auto op = arith->op();
            auto *type = arith->type();
            auto *element = type != nullptr && type->is_vector() ? type->element() : type;
            auto exact_integer = type != nullptr &&
                                 (type->is_scalar() || type->is_vector()) &&
                                 element != nullptr &&
                                 (element->is_int() || element->is_uint());
            if (exact_integer &&
                (op == ArithmeticOp::BINARY_ADD ||
                 op == ArithmeticOp::BINARY_MUL ||
                 op == ArithmeticOp::BINARY_SUB)) {
                worklist.push_back(arith);
            }
        }
    });

    // Process each instruction
    for (auto inst : worklist) {
        if (!inst->is_linked()) { continue; }
        auto op = inst->op();
        if (op == ArithmeticOp::BINARY_ADD || op == ArithmeticOp::BINARY_MUL) {
            process_add_or_mul(inst, op, inst_ranks, options, builder, info);
        } else if (op == ArithmeticOp::BINARY_SUB) {
            process_sub(inst, inst_ranks, options, builder, info);
        }
    }
}

}// namespace detail

ReassociateInfo reassociate_pass_run_on_function(
    FunctionDefinition *def, ReassociateOptions options) noexcept {
    ReassociateInfo info;
    detail::reassociate_on_function(def, options, info);
    return info;
}

ReassociateInfo reassociate_pass_run_on_function(FunctionDefinition *def) noexcept {
    return reassociate_pass_run_on_function(def, ReassociateOptions{});
}

ReassociateInfo reassociate_pass_run_on_module(
    Module *module, ReassociateOptions options, PassReport *report) noexcept {
    ReassociateInfo info;
    if (module != nullptr) {
        for (auto f : module->function_list()) {
            if (auto def = f->definition()) {
                detail::reassociate_on_function(def, options, info);
            }
        }
    }
    if (report != nullptr) {
        report->set("reassociated_inst", info.reassociated_inst_count);
    }
    return info;
}

ReassociateInfo reassociate_pass_run_on_module(Module *module, PassReport *report) noexcept {
    return reassociate_pass_run_on_module(module, ReassociateOptions{}, report);
}

}// namespace luisa::compute::xir
