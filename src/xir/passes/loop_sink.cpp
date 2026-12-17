#include <luisa/xir/passes/loop_sink.h>

#include <luisa/ast/type.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/undefined.h>

#include <algorithm>

#include "../pointer_containers.h"
#include "helpers.h"
#include "natural_loop.h"

namespace luisa::compute::xir {

namespace loop_sink_detail {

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

[[nodiscard]] bool has_only_location_metadata(
    const Instruction *inst) noexcept {
    if (inst == nullptr) { return false; }
    for (auto *metadata : inst->metadata_list()) {
        if (metadata == nullptr ||
            metadata->derived_metadata_tag() !=
                DerivedMetadataTag::LOCATION) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool is_sinkable_arithmetic_op(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::UNARY_MINUS:
        case ArithmeticOp::UNARY_BIT_NOT:
        case ArithmeticOp::BINARY_ADD:
        case ArithmeticOp::BINARY_SUB:
        case ArithmeticOp::BINARY_BIT_AND:
        case ArithmeticOp::BINARY_BIT_OR:
        case ArithmeticOp::BINARY_BIT_XOR:
        case ArithmeticOp::BINARY_SHIFT_LEFT:
        case ArithmeticOp::BINARY_SHIFT_RIGHT: return true;
        default: return false;
    }
}

[[nodiscard]] bool is_sink_candidate(Instruction *inst) noexcept {
    if (inst == nullptr || inst->is_terminator() ||
        inst->isa<PhiInst>() || inst->type() == nullptr ||
        !has_only_location_metadata(inst)) {
        return false;
    }
    auto memory = get_memory_info(inst);
    if (!memory.is_pure()) { return false; }
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::ARITHMETIC: {
            auto *arithmetic = static_cast<ArithmeticInst *>(inst);
            return is_sinkable_arithmetic_op(arithmetic->op());
        }
        case DerivedInstructionTag::CAST: {
            auto *cast = static_cast<CastInst *>(inst);
            return cast->op() == CastOp::STATIC_CAST ||
                   cast->op() == CastOp::BITWISE_CAST;
        }
        case DerivedInstructionTag::GEP: return true;
        default: return false;
    }
}

[[nodiscard]] bool is_live_in_value(Value *value) noexcept {
    if (value == nullptr) { return false; }
    switch (value->derived_value_tag()) {
        case DerivedValueTag::CONSTANT:
        case DerivedValueTag::UNDEFINED:
        case DerivedValueTag::BASIC_BLOCK:
        case DerivedValueTag::FUNCTION: return false;
        case DerivedValueTag::INSTRUCTION:
        case DerivedValueTag::ARGUMENT:
        case DerivedValueTag::SPECIAL_REGISTER: break;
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

struct LiveInTracker {
    detail::DensePointerSet<const Value *> values;
    uint64_t regs{0u};

    [[nodiscard]] bool contains(const Value *value) const noexcept {
        return values.contains(value);
    }

    void add(const Value *value) noexcept {
        if (value == nullptr || !values.emplace(value).second) { return; }
        regs += register_units(value->type());
    }

    void remove(const Value *value) noexcept {
        if (values.erase(value) != 0u) {
            regs -= register_units(value->type());
        }
    }
};

[[nodiscard]] bool value_defined_in_loop(
    const Value *value, const NaturalLoop &loop) noexcept {
    if (value == nullptr || !value->isa<Instruction>()) { return false; }
    auto *instruction = const_cast<Instruction *>(
        static_cast<const Instruction *>(value));
    auto *block = instruction->parent_block();
    return block != nullptr && loop.contains(block);
}

void compute_live_in(
    const NaturalLoop &loop,
    const luisa::vector<BasicBlock *> &blocks,
    LiveInTracker &tracker) noexcept {
    for (auto *block : blocks) {
        if (block == nullptr) { continue; }
        for (auto *inst : block->instructions()) {
            if (inst == nullptr) { continue; }
            for (auto *use : inst->operand_uses()) {
                auto *value = use == nullptr ? nullptr : use->value();
                if (!is_live_in_value(value)) { continue; }
                if (value_defined_in_loop(value, loop)) { continue; }
                tracker.add(value);
            }
        }
    }
}

[[nodiscard]] bool collect_use_points(
    Instruction *inst, const NaturalLoop &loop,
    luisa::vector<BasicBlock *> &points) noexcept {
    points.clear();
    if (inst == nullptr || inst->use_list().empty()) { return false; }
    for (auto *use : inst->use_list()) {
        auto *user = use == nullptr ? nullptr : use->user();
        if (user == nullptr || !user->isa<Instruction>()) { return false; }
        auto *user_inst = static_cast<Instruction *>(user);
        auto *user_block = user_inst->parent_block();
        if (user_block == nullptr) { return false; }
        auto *point = user_block;
        if (user_inst->isa<PhiInst>()) {
            auto *phi = static_cast<PhiInst *>(user_inst);
            auto found = false;
            for (auto i = size_t{0u}; i < phi->incoming_count(); i++) {
                if (phi->incoming_use(i).value == use) {
                    point = phi->incoming(i).block;
                    found = true;
                    break;
                }
            }
            if (!found || point == nullptr) { return false; }
        }
        if (point == nullptr || !loop.contains(point)) { return false; }
        points.emplace_back(point);
    }
    return !points.empty();
}

[[nodiscard]] BasicBlock *nearest_common_dominator(
    const DomTree &dom_tree,
    const luisa::vector<BasicBlock *> &blocks) noexcept {
    if (blocks.empty()) { return nullptr; }
    auto *candidate = blocks.front();
    for (auto i = size_t{1u}; i < blocks.size(); i++) {
        auto *block = blocks[i];
        auto steps = size_t{0u};
        while (!dom_tree.dominates(candidate, block)) {
            auto *parent = dom_tree.immediate_dominator(candidate);
            if (parent == nullptr || ++steps > 4096u) { return nullptr; }
            candidate = parent;
        }
    }
    return candidate;
}

[[nodiscard]] bool operands_dominate(
    Instruction *inst, BasicBlock *target,
    const DomTree &dom_tree) noexcept {
    for (auto i = size_t{0u}; i < inst->operand_count(); i++) {
        auto *operand = inst->operand(i);
        if (operand == nullptr) { return false; }
        if (operand->isa<BasicBlock>() || operand->isa<Function>()) {
            return false;
        }
        if (operand->isa<Instruction>()) {
            auto *operand_inst = static_cast<Instruction *>(operand);
            auto *operand_block = operand_inst->parent_block();
            if (operand_block == nullptr || operand_block == target ||
                !dom_tree.dominates(operand_block, target)) {
                return false;
            }
        }
    }
    return true;
}

void move_instruction_to_block_start(
    Instruction *inst, BasicBlock *target) noexcept {
    Instruction *first_non_phi = nullptr;
    for (auto *candidate : target->instructions()) {
        if (!candidate->isa<PhiInst>()) {
            first_non_phi = candidate;
            break;
        }
    }
    LUISA_ASSERT(first_non_phi != nullptr,
                 "Loop sinking target block has no terminator.");
    auto owner = inst->remove_self();
    first_non_phi->insert_before_self(std::move(owner));
}

void update_live_in_after_move(
    Instruction *inst, const NaturalLoop &loop,
    LiveInTracker &tracker) noexcept {
    tracker.remove(inst);
    for (auto *use : inst->operand_uses()) {
        auto *operand = use == nullptr ? nullptr : use->value();
        if (!is_live_in_value(operand)) { continue; }
        if (value_defined_in_loop(operand, loop)) { continue; }
        tracker.add(operand);
    }
}

void run_on_definition(
    FunctionDefinition *definition,
    const LoopSinkOptions &options,
    LoopSinkInfo &info) noexcept {
    if (definition == nullptr) { return; }
    if (contains_structured_control_flow(definition)) {
        LUISA_WARNING_WITH_LOCATION(
            "Loop sinking rejected structured CFG; run destructure_cfg "
            "first. IR was left unchanged.");
        return;
    }
    if (contains_coro_ops(definition)) {
        LUISA_WARNING_WITH_LOCATION(
            "Loop sinking rejected coroutine control flow; IR was left "
            "unchanged.");
        return;
    }
    if (!function_may_have_loops(definition)) { return; }
    auto dom_tree = compute_dom_tree(definition);
    auto loops = discover_natural_loops(definition, dom_tree);
    if (loops.empty()) { return; }

    luisa::unordered_map<BasicBlock *, uint32_t> block_depth;
    for (auto *block : definition->basic_blocks()) {
        uint32_t depth = 0u;
        for (auto &&loop : loops) {
            if (loop.contains(block)) { depth++; }
        }
        block_depth.emplace(block, depth);
    }

    for (auto &&loop : loops) {
        if (loop.header == nullptr || loop.preheader == nullptr) { continue; }
        auto *preheader = loop.preheader;
        if (!preheader->is_terminated()) { continue; }
        auto *preheader_term = preheader->terminator();
        if (!preheader_term->isa<BranchInst>() ||
            static_cast<BranchInst *>(preheader_term)->target_block() !=
                loop.header) {
            continue;
        }
        luisa::vector<BasicBlock *> blocks;
        blocks.reserve(loop.body_blocks.size() + 1u);
        blocks.emplace_back(loop.header);
        for (auto *block : loop.body_blocks) { blocks.emplace_back(block); }

        LiveInTracker tracker;
        compute_live_in(loop, blocks, tracker);

        auto header_depth_iter = block_depth.find(loop.header);
        auto header_depth = header_depth_iter == block_depth.end() ?
                                0u :
                                header_depth_iter->second;

        luisa::vector<Instruction *> candidates;
        for (auto *inst : preheader->instructions()) {
            if (inst == preheader_term || inst->isa<PhiInst>()) { continue; }
            if (is_sink_candidate(inst)) { candidates.emplace_back(inst); }
        }
        for (auto index = candidates.size(); index-- > 0u;) {
            auto *inst = candidates[index];
            if (inst->parent_block() != preheader) { continue; }
            luisa::vector<BasicBlock *> use_points;
            if (!collect_use_points(inst, loop, use_points)) { continue; }
            auto *target = nearest_common_dominator(dom_tree, use_points);
            if (target == nullptr || !loop.contains(target)) { continue; }
            auto target_depth_iter = block_depth.find(target);
            auto target_depth = target_depth_iter == block_depth.end() ?
                                    0u :
                                    target_depth_iter->second;
            if (target_depth != header_depth) { continue; }
            if (!operands_dominate(inst, target, dom_tree)) { continue; }

            auto dominates_all_latches = !loop.latches.empty();
            for (auto *latch : loop.latches) {
                if (!dom_tree.dominates(target, latch)) {
                    dominates_all_latches = false;
                    break;
                }
            }
            auto is_cold_target =
                target != loop.header && !dominates_all_latches;
            if (is_cold_target) {
                if (!options.enable_cold_path_sinking) { continue; }
                move_instruction_to_block_start(inst, target);
                update_live_in_after_move(inst, loop, tracker);
                info.sunk_cold_inst_count++;
                continue;
            }
            if (!options.enable_pressure_sinking ||
                options.reg_pressure_threshold_32b == 0u ||
                tracker.regs <= options.reg_pressure_threshold_32b ||
                !tracker.contains(inst)) {
                continue;
            }
            if (options.pressure_sink_single_use_only) {
                if (!has_single_use(inst)) { continue; }
                if (inst->isa<ArithmeticInst>()) {
                    auto *arith = static_cast<ArithmeticInst *>(inst);
                    auto is_unary =
                        arith->op() == ArithmeticOp::UNARY_MINUS ||
                        arith->op() == ArithmeticOp::UNARY_BIT_NOT;
                    auto has_constant_operand = false;
                    for (size_t i = 0u; i < arith->operand_count(); i++) {
                        auto *operand = arith->operand(i);
                        if (operand != nullptr && operand->isa<Constant>()) {
                            has_constant_operand = true;
                            break;
                        }
                    }
                    if (!is_unary && !has_constant_operand) { continue; }
                }
            }
            auto operands_already_live_in = true;
            for (auto i = size_t{0u}; i < inst->operand_count(); i++) {
                auto *operand = inst->operand(i);
                if (operand == nullptr) {
                    operands_already_live_in = false;
                    break;
                }
                if (operand->isa<Constant>()) { continue; }
                if (!is_live_in_value(operand) ||
                    value_defined_in_loop(operand, loop) ||
                    !tracker.contains(operand)) {
                    operands_already_live_in = false;
                    break;
                }
            }
            if (!operands_already_live_in) { continue; }
            move_instruction_to_block_start(inst, target);
            update_live_in_after_move(inst, loop, tracker);
            info.sunk_pressure_inst_count++;
        }
    }
}

[[nodiscard]] bool preflight_module(Module *module) noexcept {
    if (module == nullptr) { return true; }
    for (auto *function : module->function_list()) {
        auto *definition = function == nullptr ? nullptr : function->definition();
        if (definition == nullptr) { continue; }
        if (contains_structured_control_flow(definition)) {
            LUISA_WARNING_WITH_LOCATION(
                "Loop sinking rejected a module containing structured CFG; "
                "the entire module was left unchanged.");
            return false;
        }
        if (contains_coro_ops(definition)) {
            LUISA_WARNING_WITH_LOCATION(
                "Loop sinking rejected a module containing coroutine control "
                "flow; the entire module was left unchanged.");
            return false;
        }
    }
    return true;
}

}// namespace loop_sink_detail

LoopSinkInfo loop_sink_pass_run_on_function(
    Function *function, LoopSinkOptions options,
    PassReport *report) noexcept {
    LoopSinkInfo info;
    loop_sink_detail::run_on_definition(
        function == nullptr ? nullptr : function->definition(),
        options, info);
    if (report != nullptr) {
        report->set("sunk_cold_inst", info.sunk_cold_inst_count);
        report->set("sunk_pressure_inst", info.sunk_pressure_inst_count);
    }
    return info;
}

LoopSinkInfo loop_sink_pass_run_on_module(
    Module *module, LoopSinkOptions options,
    PassReport *report) noexcept {
    LoopSinkInfo info;
    if (loop_sink_detail::preflight_module(module) && module != nullptr) {
        for (auto *function : module->function_list()) {
            loop_sink_detail::run_on_definition(
                function == nullptr ? nullptr : function->definition(),
                options, info);
        }
    }
    if (report != nullptr) {
        report->set("sunk_cold_inst", info.sunk_cold_inst_count);
        report->set("sunk_pressure_inst", info.sunk_pressure_inst_count);
    }
    return info;
}

}// namespace luisa::compute::xir
