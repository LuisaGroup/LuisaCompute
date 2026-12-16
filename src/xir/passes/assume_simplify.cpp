// Assume simplification and ephemeral value hygiene for XIR.

#include <luisa/xir/passes/assume_simplify.h>

#include <cstring>

#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/assume.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/unreachable.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/pass_pipeline.h>

#include "helpers.h"

namespace luisa::compute::xir {

namespace assume_simplify_detail {

[[nodiscard]] static bool is_scalar_bool_value(const Value *value) noexcept {
    if (value == nullptr || value->type() == nullptr) { return false; }
    auto *type = value->type();
    return type->is_scalar() && type->is_bool();
}

[[nodiscard]] static bool read_bool_constant(
    const Value *value, bool &result) noexcept {
    if (value == nullptr || !value->isa<Constant>()) { return false; }
    auto *constant = static_cast<const Constant *>(value);
    if (!is_scalar_bool_value(constant) || constant->data() == nullptr) {
        return false;
    }
    std::memcpy(&result, constant->data(), sizeof(result));
    return true;
}

[[nodiscard]] static bool function_has_coro_control_flow(
    FunctionDefinition *def) noexcept {
    if (def == nullptr) { return true; }
    for (auto *block : def->basic_blocks()) {
        if (block == nullptr) { continue; }
        for (auto *inst : block->instructions()) {
            switch (inst->derived_instruction_tag()) {
                case DerivedInstructionTag::CORO_SUSPEND:
                case DerivedInstructionTag::CORO_RESUME:
                case DerivedInstructionTag::CORO_TERMINATE:
                    return true;
                default:
                    break;
            }
        }
    }
    return false;
}

// Bounded iterative cleanup of newly-unused pure value chains that only fed
// erased / decomposed assumes.
class EphemeralCleanup {

private:
    luisa::vector<Instruction *> _worklist;
    // Track erased raw pointers so duplicate worklist entries are never
    // dereferenced after `remove_self()` destroys the instruction.
    luisa::unordered_set<const Instruction *> _erased;

public:
    size_t removed_count{0u};

    void enqueue(Instruction *inst) noexcept {
        if (inst != nullptr && !_erased.contains(inst)) {
            _worklist.emplace_back(inst);
        }
    }

    void run() noexcept {
        while (!_worklist.empty()) {
            auto *inst = _worklist.back();
            _worklist.pop_back();
            if (inst == nullptr || _erased.contains(inst) || !inst->is_linked()) {
                continue;
            }
            if (inst->is_terminator()) { continue; }
            if (inst->isa<AllocaInst>() || inst->isa<PhiInst>()) { continue; }
            if (!inst->use_list().empty()) { continue; }
            if (!inst->metadata_list().empty()) { continue; }
            if (!get_memory_info(inst).is_pure()) { continue; }
            luisa::vector<Instruction *> operands;
            for (auto *use : inst->operand_uses()) {
                if (use == nullptr) { continue; }
                auto *operand = use->value();
                if (operand == nullptr || !operand->isa<Instruction>()) { continue; }
                auto *operand_inst = static_cast<Instruction *>(operand);
                if (_erased.contains(operand_inst)) { continue; }
                auto duplicate = false;
                for (auto *existing : operands) {
                    if (existing == operand_inst) {
                        duplicate = true;
                        break;
                    }
                }
                if (!duplicate) { operands.emplace_back(operand_inst); }
            }
            _erased.emplace(inst);
            inst->remove_self();
            ++removed_count;
            for (auto *operand : operands) { enqueue(operand); }
        }
    }
};

[[nodiscard]] static void collect_conjunction_leaves(
    Value *condition, luisa::vector<Value *> &leaves, int depth) noexcept {
    if (condition == nullptr) { return; }
    static constexpr int kMaxConjunctionDepth = 16;
    if (depth < kMaxConjunctionDepth &&
        is_scalar_bool_value(condition) &&
        condition->isa<ArithmeticInst>()) {
        auto *arith = static_cast<ArithmeticInst *>(condition);
        if (arith->op() == ArithmeticOp::BINARY_BIT_AND &&
            arith->operand_count() == 2u &&
            is_scalar_bool_value(arith->operand(0u)) &&
            is_scalar_bool_value(arith->operand(1u))) {
            collect_conjunction_leaves(
                arith->operand(0u), leaves, depth + 1);
            collect_conjunction_leaves(
                arith->operand(1u), leaves, depth + 1);
            return;
        }
    }
    leaves.emplace_back(condition);
}

static void decompose_conjunctions(
    FunctionDefinition *def, AssumeSimplifyInfo &info,
    EphemeralCleanup &cleanup) noexcept {
    if (def == nullptr) { return; }
    for (auto *block : def->basic_blocks()) {
        if (block == nullptr) { continue; }
        luisa::vector<AssumeInst *> assumes;
        for (auto *inst : block->instructions()) {
            if (inst->isa<AssumeInst>()) {
                assumes.emplace_back(static_cast<AssumeInst *>(inst));
            }
        }
        for (auto *assume : assumes) {
            if (assume == nullptr || !assume->is_linked()) { continue; }
            if (!assume->metadata_list().empty()) { continue; }
            auto *condition = assume->condition();
            if (!is_scalar_bool_value(condition) ||
                !condition->isa<ArithmeticInst>()) {
                continue;
            }
            auto *arith = static_cast<ArithmeticInst *>(condition);
            if (arith->op() != ArithmeticOp::BINARY_BIT_AND ||
                arith->operand_count() != 2u) {
                continue;
            }
            luisa::vector<Value *> leaves;
            collect_conjunction_leaves(condition, leaves, 0);
            if (leaves.size() <= 1u) { continue; }
            auto valid = true;
            for (auto *leaf : leaves) {
                if (!is_scalar_bool_value(leaf)) {
                    valid = false;
                    break;
                }
            }
            if (!valid) { continue; }
            auto message = luisa::string{assume->message()};
            XIRBuilder builder;
            builder.set_insertion_point(assume->prev());
            for (auto *leaf : leaves) {
                builder.assume_(leaf, message);
            }
            auto *old_condition = condition;
            assume->remove_self();
            ++info.decomposed_assume_count;
            if (old_condition->isa<Instruction>()) {
                cleanup.enqueue(static_cast<Instruction *>(old_condition));
            }
        }
    }
    cleanup.run();
}

static void remove_trivial_assumes(
    FunctionDefinition *def, AssumeSimplifyInfo &info) noexcept {
    if (def == nullptr) { return; }
    for (auto *block : def->basic_blocks()) {
        if (block == nullptr) { continue; }
        luisa::vector<AssumeInst *> assumes;
        for (auto *inst : block->instructions()) {
            if (inst->isa<AssumeInst>()) {
                assumes.emplace_back(static_cast<AssumeInst *>(inst));
            }
        }
        for (auto *assume : assumes) {
            if (assume == nullptr || !assume->is_linked()) { continue; }
            if (!assume->metadata_list().empty()) { continue; }
            auto value = false;
            if (read_bool_constant(assume->condition(), value) && value) {
                assume->remove_self();
                ++info.removed_trivial_assume_count;
            }
        }
    }
}

static void remove_duplicate_assumes_in_block(
    BasicBlock *block, luisa::unordered_set<const Value *> &seen,
    luisa::vector<const Value *> *inserted,
    AssumeSimplifyInfo &info) noexcept {
    if (block == nullptr) { return; }
    luisa::vector<AssumeInst *> assumes;
    for (auto *inst : block->instructions()) {
        if (inst->isa<AssumeInst>()) {
            assumes.emplace_back(static_cast<AssumeInst *>(inst));
        }
    }
    for (auto *assume : assumes) {
        if (assume == nullptr || !assume->is_linked()) { continue; }
        if (!assume->metadata_list().empty()) { continue; }
        auto *condition = assume->condition();
        if (!is_scalar_bool_value(condition)) { continue; }
        if (!seen.emplace(condition).second) {
            assume->remove_self();
            ++info.removed_redundant_assume_count;
        } else if (inserted != nullptr) {
            inserted->emplace_back(condition);
        }
    }
}

static void remove_duplicate_assumes(
    FunctionDefinition *def, bool has_structured_control_flow,
    AssumeSimplifyInfo &info) noexcept {
    if (def == nullptr) { return; }
    if (has_structured_control_flow) {
        for (auto *block : def->basic_blocks()) {
            luisa::unordered_set<const Value *> seen;
            remove_duplicate_assumes_in_block(
                block, seen, nullptr, info);
        }
        return;
    }
    auto dom_tree = compute_dom_tree(def);
    auto *root = dom_tree.root();
    if (root == nullptr || root->block() == nullptr) { return; }
    luisa::unordered_set<const Value *> seen;
    luisa::vector<const Value *> inserted;
    struct Frame {
        const DomTreeNode *node{nullptr};
        size_t next_child{0u};
        size_t seen_mark{0u};
    };
    luisa::vector<Frame> stack;
    auto push_frame = [&](const DomTreeNode *node) noexcept {
        Frame frame;
        frame.node = node;
        frame.seen_mark = inserted.size();
        remove_duplicate_assumes_in_block(
            node->block(), seen, &inserted, info);
        stack.emplace_back(frame);
    };
    push_frame(root);
    while (!stack.empty()) {
        auto &frame = stack.back();
        auto children = frame.node->children();
        if (frame.next_child < children.size()) {
            auto *child = children[frame.next_child++];
            if (child != nullptr && child->block() != nullptr &&
                dom_tree.contains(child->block())) {
                push_frame(child);
            }
        } else {
            while (inserted.size() > frame.seen_mark) {
                seen.erase(inserted.back());
                inserted.pop_back();
            }
            stack.pop_back();
        }
    }
}

static void fold_false_assumes(
    FunctionDefinition *def, AssumeSimplifyInfo &info) noexcept {
    if (def == nullptr) { return; }
    for (auto *block : def->basic_blocks()) {
        if (block == nullptr || !block->is_terminated()) { continue; }
        AssumeInst *false_assume = nullptr;
        for (auto *inst : block->instructions()) {
            if (!inst->isa<AssumeInst>()) { continue; }
            auto *assume = static_cast<AssumeInst *>(inst);
            if (!assume->metadata_list().empty()) { continue; }
            auto value = false;
            if (read_bool_constant(assume->condition(), value) && !value) {
                false_assume = assume;
                break;
            }
        }
        if (false_assume == nullptr) { continue; }

        // Collect the instructions after the assume(false) (including the
        // assume itself and the old terminator).
        luisa::vector<Instruction *> to_erase;
        auto collecting = false;
        for (auto *inst : block->instructions()) {
            if (collecting) {
                to_erase.emplace_back(inst);
            } else if (inst == false_assume) {
                collecting = true;
                to_erase.emplace_back(inst);
            }
        }
        if (to_erase.empty()) { continue; }
        luisa::unordered_set<Instruction *> erase_set;
        for (auto *inst : to_erase) { erase_set.emplace(inst); }

        // Collect successor PHI incoming uses that become stale when this
        // block's terminator is replaced by `unreachable`.
        luisa::vector<BasicBlock *> successors;
        block->traverse_successors(false, [&](BasicBlock *succ) noexcept {
            if (succ == nullptr) { return; }
            auto duplicate = false;
            for (auto *existing : successors) {
                if (existing == succ) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) { successors.emplace_back(succ); }
        });
        luisa::unordered_set<const Use *> removable_phi_uses;
        for (auto *succ : successors) {
            for (auto *inst : succ->instructions()) {
                if (!inst->isa<PhiInst>()) { continue; }
                auto *phi = static_cast<PhiInst *>(inst);
                for (size_t i = 0u; i < phi->incoming_count(); ++i) {
                    auto incoming = phi->incoming(i);
                    if (incoming.block == block) {
                        removable_phi_uses.emplace(
                            phi->incoming_use(i).value);
                    }
                }
            }
        }

        // Only erase trailing instructions when every use is either inside
        // the erased trailing set or a successor PHI incoming that is
        // removed with the edge. Otherwise keep the block untouched.
        auto safe = true;
        for (auto *inst : to_erase) {
            if (inst->is_terminator()) { continue; }
            for (auto &&use : inst->use_list()) {
                if (use == nullptr) {
                    safe = false;
                    break;
                }
                if (removable_phi_uses.contains(use)) { continue; }
                auto *user = use->user();
                if (user == nullptr || !user->isa<Instruction>()) {
                    safe = false;
                    break;
                }
                auto *user_inst =
                    const_cast<Instruction *>(
                        static_cast<const Instruction *>(user));
                if (!erase_set.contains(user_inst)) {
                    safe = false;
                    break;
                }
            }
            if (!safe) { break; }
        }
        if (!safe) { continue; }

        // Drop the stale PHI incoming edges from this block.
        for (auto *succ : successors) {
            for (auto *inst : succ->instructions()) {
                if (!inst->isa<PhiInst>()) { continue; }
                auto *phi = static_cast<PhiInst *>(inst);
                for (size_t i = phi->incoming_count(); i-- > 0u;) {
                    if (phi->incoming(i).block == block) {
                        phi->remove_incoming(i);
                    }
                }
            }
        }

        // Erase trailing instructions in reverse order, then install an
        // unreachable terminator.
        for (auto it = to_erase.rbegin(); it != to_erase.rend(); ++it) {
            auto *inst = *it;
            if (inst != nullptr && inst->is_linked()) {
                inst->remove_self();
            }
        }
        XIRBuilder builder;
        builder.set_insertion_point(block);
        builder.unreachable_("assume(false)");
        ++info.folded_unreachable_count;
    }
}

static void strip_all_assumes(
    FunctionDefinition *def, AssumeSimplifyInfo &info,
    EphemeralCleanup &cleanup) noexcept {
    if (def == nullptr) { return; }
    for (auto *block : def->basic_blocks()) {
        if (block == nullptr) { continue; }
        luisa::vector<AssumeInst *> assumes;
        for (auto *inst : block->instructions()) {
            if (inst->isa<AssumeInst>()) {
                assumes.emplace_back(static_cast<AssumeInst *>(inst));
            }
        }
        for (auto *assume : assumes) {
            if (assume == nullptr || !assume->is_linked()) { continue; }
            auto *condition = assume->condition();
            if (condition != nullptr && condition->isa<Instruction>()) {
                cleanup.enqueue(static_cast<Instruction *>(condition));
            }
            assume->remove_self();
            ++info.stripped_assume_count;
        }
    }
    cleanup.run();
}

} // namespace assume_simplify_detail

static AssumeSimplifyInfo assume_simplify_pass_on_function(
    FunctionDefinition *def, AssumeSimplifyOptions options) noexcept {
    AssumeSimplifyInfo info;
    if (def == nullptr || !def->is_definition() || def->body_block() == nullptr) {
        return info;
    }
    auto has_structured = contains_structured_control_flow(def);
    auto has_coro = assume_simplify_detail::function_has_coro_control_flow(def);
    auto cleanup = assume_simplify_detail::EphemeralCleanup{};

    if (options.decompose_conjunctions) {
        assume_simplify_detail::decompose_conjunctions(def, info, cleanup);
    }
    if (options.remove_redundant) {
        assume_simplify_detail::remove_trivial_assumes(def, info);
        assume_simplify_detail::remove_duplicate_assumes(
            def, has_structured, info);
        cleanup.run();
    }
    if (options.fold_assume_false_to_unreachable &&
        !has_coro && !has_structured) {
        assume_simplify_detail::fold_false_assumes(def, info);
        cleanup.run();
    }
    if (options.strip_assumes && !has_coro) {
        assume_simplify_detail::strip_all_assumes(def, info, cleanup);
    }
    info.removed_ephemeral_inst_count += cleanup.removed_count;
    return info;
}

AssumeSimplifyInfo assume_simplify_pass_run_on_function(
    FunctionDefinition *def, AssumeSimplifyOptions options) noexcept {
    return assume_simplify_pass_on_function(def, options);
}

AssumeSimplifyInfo assume_simplify_pass_run_on_module(
    Module *module, AssumeSimplifyOptions options,
    PassReport *report) noexcept {
    AssumeSimplifyInfo info;
    if (module != nullptr) {
        for (auto *function : module->function_list()) {
            if (function == nullptr) { continue; }
            auto sub = assume_simplify_pass_on_function(
                function->definition(), options);
            info.decomposed_assume_count += sub.decomposed_assume_count;
            info.removed_trivial_assume_count += sub.removed_trivial_assume_count;
            info.removed_redundant_assume_count += sub.removed_redundant_assume_count;
            info.folded_unreachable_count += sub.folded_unreachable_count;
            info.stripped_assume_count += sub.stripped_assume_count;
            info.removed_ephemeral_inst_count += sub.removed_ephemeral_inst_count;
        }
    }
    if (report != nullptr) {
        report->set("decomposed_assume", info.decomposed_assume_count);
        report->set("removed_trivial_assume", info.removed_trivial_assume_count);
        report->set("removed_redundant_assume", info.removed_redundant_assume_count);
        report->set("folded_unreachable", info.folded_unreachable_count);
        report->set("stripped_assume", info.stripped_assume_count);
        report->set("removed_ephemeral_inst", info.removed_ephemeral_inst_count);
    }
    return info;
}

}// namespace luisa::compute::xir

