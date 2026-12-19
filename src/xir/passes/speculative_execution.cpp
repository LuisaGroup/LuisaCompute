#include <luisa/xir/passes/speculative_execution.h>

#include <luisa/ast/type.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/cvp.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/uniformity_analysis.h>

#include "helpers.h"
#include "natural_loop.h"

namespace luisa::compute::xir {

namespace speculative_execution_detail {

[[nodiscard]] bool contains_coro_control_flow(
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
                default: break;
            }
        }
    }
    return false;
}

[[nodiscard]] bool is_transcendental_op(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::SIN:
        case ArithmeticOp::COS:
        case ArithmeticOp::TAN:
        case ArithmeticOp::ASIN:
        case ArithmeticOp::ACOS:
        case ArithmeticOp::ATAN:
        case ArithmeticOp::ATAN2:
        case ArithmeticOp::SINH:
        case ArithmeticOp::COSH:
        case ArithmeticOp::TANH:
        case ArithmeticOp::ASINH:
        case ArithmeticOp::ACOSH:
        case ArithmeticOp::ATANH:
        case ArithmeticOp::EXP:
        case ArithmeticOp::EXP2:
        case ArithmeticOp::EXP10:
        case ArithmeticOp::LOG:
        case ArithmeticOp::LOG2:
        case ArithmeticOp::LOG10:
        case ArithmeticOp::POW:
        case ArithmeticOp::POW_INT:
        case ArithmeticOp::ERF:
        case ArithmeticOp::ERFC:
        case ArithmeticOp::EXPM1:
        case ArithmeticOp::SIN_2PI:
        case ArithmeticOp::COS_2PI:
        case ArithmeticOp::SINCOS_2PI:
        case ArithmeticOp::LDEXP: return true;
        default: return false;
    }
}

[[nodiscard]] uint32_t arithmetic_speculation_cost(
    ArithmeticOp op) noexcept {
    if (is_transcendental_op(op)) { return 5u; }
    switch (op) {
        case ArithmeticOp::BINARY_DIV:
        case ArithmeticOp::SQRT:
        case ArithmeticOp::RSQRT:
        case ArithmeticOp::NORMALIZE:
        case ArithmeticOp::MATRIX_COMP_DIV:
        case ArithmeticOp::MATRIX_DETERMINANT:
        case ArithmeticOp::MATRIX_INVERSE:
            return 3u;
        case ArithmeticOp::CLAMP:
        case ArithmeticOp::LERP:
        case ArithmeticOp::SMOOTHSTEP:
        case ArithmeticOp::CROSS:
        case ArithmeticOp::DOT:
        case ArithmeticOp::DOT2ADD:
        case ArithmeticOp::DOT4X8:
        case ArithmeticOp::DOT4X8_U:
        case ArithmeticOp::DOT4X8_SU:
        case ArithmeticOp::LENGTH:
        case ArithmeticOp::LENGTH_SQUARED:
        case ArithmeticOp::FACEFORWARD:
        case ArithmeticOp::REFLECT:
        case ArithmeticOp::REDUCE_SUM:
        case ArithmeticOp::REDUCE_PRODUCT:
        case ArithmeticOp::REDUCE_MIN:
        case ArithmeticOp::REDUCE_MAX:
        case ArithmeticOp::OUTER_PRODUCT:
        case ArithmeticOp::MATRIX_COMP_NEG:
        case ArithmeticOp::MATRIX_COMP_ADD:
        case ArithmeticOp::MATRIX_COMP_SUB:
        case ArithmeticOp::MATRIX_COMP_MUL:
        case ArithmeticOp::MATRIX_LINALG_MUL:
        case ArithmeticOp::MATRIX_TRANSPOSE:
            return 2u;
        default: return 1u;
    }
}

[[nodiscard]] bool is_hoistable_instruction(
    Instruction *inst, const SpeculativeExecutionOptions &options,
    const CVPAnalysis &cvp_analysis, BasicBlock *header,
    uint32_t &out_cost) noexcept {
    if (inst == nullptr || inst->is_terminator()) { return false; }
    if (!get_memory_info(inst).is_pure()) { return false; }
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::ARITHMETIC: {
            auto *arithmetic = static_cast<ArithmeticInst *>(inst);
            auto op = arithmetic->op();
            if (op == ArithmeticOp::BINARY_DIV ||
                op == ArithmeticOp::BINARY_MOD) {
                auto *type = arithmetic->type();
                if (type == nullptr) { return false; }
                if (type->is_float_or_float_vector()) {
                    if (op != ArithmeticOp::BINARY_DIV ||
                        !options.allow_float_div) {
                        return false;
                    }
                    out_cost = 3u;
                    return true;
                }
                // Integer division/modulo is not generally speculatable, but
                // a dominating assume / edge fact at the header can prove the
                // divisor non-zero (and not INT_MIN / -1 for signed).
                if (arithmetic->operand_count() == 2u &&
                    cvp_analysis.is_safe_integer_div_or_mod(
                        arithmetic->operand(0u),
                        arithmetic->operand(1u), header)) {
                    out_cost = 3u;
                    return true;
                }
                return false;
            }
            if (!is_arithmetic_op_safe_to_speculate(op)) { return false; }
            out_cost = arithmetic_speculation_cost(op);
            return true;
        }
        case DerivedInstructionTag::CAST: {
            auto *cast = static_cast<CastInst *>(inst);
            if (cast->op() == CastOp::BITWISE_CAST) {
                out_cost = 1u;
                return true;
            }
            if (cast->op() != CastOp::STATIC_CAST) { return false; }
            auto *source = cast->value() == nullptr ?
                               nullptr :
                               cast->value()->type();
            auto *target = cast->type();
            if (source == nullptr || target == nullptr) { return false; }
            auto source_is_float = source->is_float_or_float_vector();
            auto target_is_integer =
                target->is_int_or_int_vector() ||
                target->is_uint_or_uint_vector();
            if (source_is_float && target_is_integer) { return false; }
            out_cost = 1u;
            return true;
        }
        case DerivedInstructionTag::GEP: {
            out_cost = 1u;
            return true;
        }
        default: return false;
    }
}

[[nodiscard]] bool all_operands_dominate_header(
    Instruction *inst, BasicBlock *header, const DomTree &dom_tree) noexcept {
    if (header == nullptr || !dom_tree.contains(header)) { return false; }
    for (size_t i = 0u, n = inst->operand_count(); i < n; ++i) {
        auto *operand = inst->operand(i);
        if (operand == nullptr) { return false; }
        if (operand->isa<BasicBlock>() || operand->isa<Function>()) {
            return false;
        }
        if (!operand->isa<Instruction>()) { continue; }
        auto *operand_inst = static_cast<Instruction *>(operand);
        auto *operand_block = operand_inst->parent_block();
        if (operand_block == nullptr ||
            !dom_tree.contains(operand_block) ||
            !dom_tree.dominates(operand_block, header)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool has_unique_predecessor(
    BasicBlock *block, BasicBlock *predecessor) noexcept {
    if (block == nullptr || predecessor == nullptr) { return false; }
    BasicBlock *only = nullptr;
    size_t count = 0u;
    block->traverse_predecessors(false, [&](BasicBlock *pred) noexcept {
        only = pred;
        ++count;
    });
    return count == 1u && only == predecessor;
}

[[nodiscard]] bool block_has_phi(const BasicBlock *block) noexcept {
    if (block == nullptr) { return true; }
    for (auto *inst : block->instructions()) {
        if (inst->isa<PhiInst>()) { return true; }
    }
    return false;
}

[[nodiscard]] bool hoist_from_arm(
    BasicBlock *header, BasicBlock *arm, const DomTree &dom_tree,
    const SpeculativeExecutionOptions &options,
    const CVPAnalysis &cvp_analysis,
    SpeculativeExecutionInfo &info, bool &became_empty_branch) noexcept {
    became_empty_branch = false;
    if (header == nullptr || arm == nullptr || arm == header ||
        !arm->is_terminated() || header->terminator() == nullptr) {
        return false;
    }
    luisa::vector<Instruction *> arm_insts;
    auto *arm_term = arm->terminator();
    for (auto *inst : arm->instructions()) {
        if (inst == arm_term) { break; }
        arm_insts.emplace_back(inst);
    }
    if (arm_insts.empty()) { return false; }

    if (options.require_empty_arm) {
        if (!arm_term->isa<BranchInst>() ||
            arm_insts.size() > options.max_hoist_count) {
            return false;
        }
        // Dry-run validation: only mutate when every instruction in the arm
        // can be hoisted and the total cost stays within budget.
        luisa::unordered_set<const Value *> will_hoist;
        uint32_t total_cost = 0u;
        for (auto *inst : arm_insts) {
            uint32_t inst_cost = 0u;
            if (!is_hoistable_instruction(
                    inst, options, cvp_analysis, header, inst_cost)) {
                return false;
            }
            if (inst_cost > options.max_hoist_cost - total_cost) {
                return false;
            }
            for (size_t i = 0u, n = inst->operand_count(); i < n; ++i) {
                auto *operand = inst->operand(i);
                if (operand == nullptr) { return false; }
                if (operand->isa<BasicBlock>() || operand->isa<Function>()) {
                    return false;
                }
                if (!operand->isa<Instruction>()) { continue; }
                if (will_hoist.contains(operand)) { continue; }
                auto *operand_inst = static_cast<Instruction *>(operand);
                auto *operand_block = operand_inst->parent_block();
                if (operand_block == nullptr ||
                    !dom_tree.contains(operand_block) ||
                    !dom_tree.dominates(operand_block, header)) {
                    return false;
                }
            }
            total_cost += inst_cost;
            will_hoist.emplace(inst);
        }
        auto *anchor = header->terminator();
        for (auto *inst : arm_insts) {
            auto owned = inst->remove_self();
            anchor->insert_before_self(std::move(owned));
            ++info.hoisted_inst_count;
        }
        became_empty_branch = true;
        return true;
    }

    auto *anchor = header->terminator();
    uint32_t not_hoisted_count = 0u;
    uint32_t hoisted_cost = 0u;
    uint32_t hoisted_count = 0u;
    auto hoisted_any = false;
    for (auto *inst : arm_insts) {
        uint32_t inst_cost = 0u;
        auto speculatable =
            is_hoistable_instruction(
                inst, options, cvp_analysis, header, inst_cost) &&
            all_operands_dominate_header(inst, header, dom_tree);
        if (!speculatable) {
            ++not_hoisted_count;
            if (not_hoisted_count >= options.max_not_hoisted) { break; }
            continue;
        }
        if (hoisted_count >= options.max_hoist_count ||
            hoisted_cost > options.max_hoist_cost ||
            inst_cost > options.max_hoist_cost - hoisted_cost) {
            break;
        }
        auto owned = inst->remove_self();
        anchor->insert_before_self(std::move(owned));
        hoisted_cost += inst_cost;
        ++hoisted_count;
        ++info.hoisted_inst_count;
        hoisted_any = true;
    }
    if (hoisted_any &&
        static_cast<size_t>(hoisted_count) == arm_insts.size() &&
        arm_term->isa<BranchInst>()) {
        became_empty_branch = true;
    }
    return hoisted_any;
}

void run_on_definition(FunctionDefinition *def,
                       const SpeculativeExecutionOptions &options,
                       SpeculativeExecutionInfo &info) noexcept {
    if (def == nullptr || def->body_block() == nullptr) { return; }
    if (contains_structured_control_flow(def) ||
        contains_coro_control_flow(def)) {
        return;
    }
    for (auto *block : def->basic_blocks()) {
        if (block == nullptr || !block->is_terminated()) {
            return;
        }
    }
    auto dom_tree = compute_dom_tree(def);
    if (dom_tree.root() == nullptr) { return; }
    // Lazily construct expensive analyses only when a candidate conditional
    // branch with a hoistable arm is actually encountered.
    luisa::unique_ptr<UniformityAnalysis> uniformity;
    luisa::unique_ptr<CVPAnalysis> cvp_analysis;
    auto ensure_uniformity = [&]() noexcept -> UniformityAnalysis & {
        if (uniformity == nullptr) {
            uniformity = luisa::make_unique<UniformityAnalysis>();
            uniformity->analyze(def);
        }
        return *uniformity;
    };
    auto ensure_cvp = [&]() noexcept -> CVPAnalysis & {
        if (cvp_analysis == nullptr) {
            cvp_analysis = luisa::make_unique<CVPAnalysis>();
            cvp_analysis->analyze(def);
        }
        return *cvp_analysis;
    };
    auto loops = discover_natural_loops(def, dom_tree);
    luisa::unordered_set<BasicBlock *> loop_headers;
    for (auto &loop : loops) {
        if (loop.header != nullptr) {
            loop_headers.emplace(loop.header);
        }
    }
    luisa::vector<BasicBlock *> blocks;
    def->traverse_basic_blocks([&](BasicBlock *block) noexcept {
        if (block != nullptr) { blocks.emplace_back(block); }
    });
    auto *entry = def->body_block();
    for (auto *header : blocks) {
        if (header == nullptr || !header->is_terminated()) { continue; }
        auto *term = header->terminator();
        if (!term->isa<ConditionalBranchInst>()) { continue; }
        auto *branch = static_cast<ConditionalBranchInst *>(term);
        auto *condition = branch->condition();
        if (condition == nullptr) { continue; }
        auto *true_arm = branch->true_block();
        auto *false_arm = branch->false_block();
        if (true_arm == nullptr || false_arm == nullptr ||
            true_arm == false_arm || true_arm == header ||
            false_arm == header) {
            continue;
        }
        if (options.only_divergent_branches &&
            ensure_uniformity().is_uniform(
                condition, UniformityScope::SUBGROUP)) {
            continue;
        }
        // Never hoist instructions from outside a natural loop into a block
        // inside that loop: moving a unique-predecessor loop-exit block's pure
        // instructions into the loop header would execute post-loop work on
        // every iteration (and place non-PHI header values consumed after the
        // loop where a backend unroller cannot remap them).
        auto hoists_into_loop = [&](BasicBlock *arm) noexcept -> bool {
            for (auto &&loop : loops) {
                if (loop.contains(header) && !loop.contains(arm)) {
                    return true;
                }
            }
            return false;
        };
        // Check whether any arm has a provisional hoist candidate before
        // building CVPAnalysis.
        auto any_candidate_arm = false;
        for (auto *arm : {true_arm, false_arm}) {
            if (arm == entry || loop_headers.contains(arm)) { continue; }
            if (hoists_into_loop(arm)) { continue; }
            if (!has_unique_predecessor(arm, header)) { continue; }
            if (block_has_phi(arm)) { continue; }
            if (!arm->is_terminated()) { continue; }
            any_candidate_arm = true;
            break;
        }
        if (!any_candidate_arm) { continue; }
        auto header_simplified = false;
        for (auto *arm : {true_arm, false_arm}) {
            if (arm == entry || loop_headers.contains(arm)) { continue; }
            if (hoists_into_loop(arm)) { continue; }
            if (!has_unique_predecessor(arm, header)) { continue; }
            if (block_has_phi(arm)) { continue; }
            if (!arm->is_terminated()) { continue; }
            auto became_empty = false;
            if (hoist_from_arm(header, arm, dom_tree, options,
                               ensure_cvp(), info, became_empty) &&
                became_empty) {
                header_simplified = true;
            }
        }
        if (header_simplified) {
            ++info.simplified_branch_count;
        }
    }
}

}// namespace speculative_execution_detail

SpeculativeExecutionInfo speculative_execution_pass_run_on_function(
    Function *function, SpeculativeExecutionOptions options) noexcept {
    SpeculativeExecutionInfo info;
    if (function == nullptr || !function->is_definition()) { return info; }
    speculative_execution_detail::run_on_definition(
        function->definition(), options, info);
    return info;
}

SpeculativeExecutionInfo speculative_execution_pass_run_on_module(
    Module *module, PassReport *report) noexcept {
    return speculative_execution_pass_run_on_module(
        module, SpeculativeExecutionOptions{}, report);
}

SpeculativeExecutionInfo speculative_execution_pass_run_on_module(
    Module *module, SpeculativeExecutionOptions options,
    PassReport *report) noexcept {
    SpeculativeExecutionInfo info;
    if (module != nullptr) {
        for (auto *function : module->function_list()) {
            if (function == nullptr) { continue; }
            auto sub = speculative_execution_pass_run_on_function(
                function, options);
            info.hoisted_inst_count += sub.hoisted_inst_count;
            info.simplified_branch_count += sub.simplified_branch_count;
        }
    }
    if (report != nullptr) {
        report->set("hoisted_inst", info.hoisted_inst_count);
        report->set("simplified_branch", info.simplified_branch_count);
    }
    return info;
}

}// namespace luisa::compute::xir
