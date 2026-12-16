#include <luisa/xir/passes/wave_atomic_optimizer.h>

#include <luisa/ast/type_registry.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/uniformity_analysis.h>
#include <luisa/xir/use.h>
#include <luisa/xir/user.h>
#include <luisa/xir/value.h>

#include "helpers.h"

namespace luisa::compute::xir {

namespace wave_atomic_optimizer_detail {

enum class CandidateKind : uint8_t {
    INTEGER,
    FLOAT_ADD,
};

struct Candidate {
    AtomicInst *atomic{nullptr};
    CandidateKind kind{CandidateKind::INTEGER};
    bool has_uses{false};
    bool const_one{false};
};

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

[[nodiscard]] bool is_supported_integer_type(const Type *type) noexcept {
    return type != nullptr &&
           (type->is_int32() || type->is_uint32() ||
            type->is_int64() || type->is_uint64());
}

[[nodiscard]] bool is_single_lane_guarded(
    const DomTree &dom_tree, BasicBlock *block) noexcept {
    if (block == nullptr) { return false; }
    auto *node = dom_tree.node_or_null(block);
    if (node == nullptr) { return false; }
    // Walk strictly dominating blocks from the immediate dominator up to the
    // entry. A dominating conditional branch whose single-lane arm dominates
    // `block` and whose other arm does not means the original code already
    // executes the atomic under `WARP_IS_FIRST_ACTIVE_LANE()`.
    for (auto *dominator = node->parent();
         dominator != nullptr; dominator = dominator->parent()) {
        auto *dominator_block = dominator->block();
        if (dominator_block == nullptr ||
            !dominator_block->is_terminated()) {
            continue;
        }
        auto *terminator = dominator_block->terminator();
        if (!terminator->isa<ConditionalBranchInst>()) { continue; }
        auto *branch = static_cast<ConditionalBranchInst *>(terminator);
        auto *condition = branch->condition();
        auto *true_target = branch->true_block();
        auto *false_target = branch->false_block();
        if (condition == nullptr || true_target == nullptr ||
            false_target == nullptr || true_target == false_target) {
            continue;
        }
        auto is_first_lane_flag = [](const Value *value) noexcept {
            return value != nullptr && value->isa<ThreadGroupInst>() &&
                   static_cast<const ThreadGroupInst *>(value)->op() ==
                       ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE;
        };
        auto guarded = false;
        auto negated = false;
        if (is_first_lane_flag(condition)) {
            guarded = true;
        } else if (condition->isa<ArithmeticInst>()) {
            auto *arithmetic = static_cast<const ArithmeticInst *>(condition);
            if (arithmetic->op() == ArithmeticOp::UNARY_BIT_NOT &&
                arithmetic->operand_count() == 1u &&
                is_first_lane_flag(arithmetic->operand(0u))) {
                guarded = true;
                negated = true;
            }
        }
        if (!guarded) { continue; }
        auto *single_lane_arm = negated ? false_target : true_target;
        auto *other_arm = negated ? true_target : false_target;
        if (dom_tree.dominates(single_lane_arm, block) &&
            !dom_tree.dominates(other_arm, block)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool address_is_subgroup_uniform(
    AtomicInst *atomic, const UniformityAnalysis &uniformity) noexcept {
    auto *base = atomic->base();
    if (base == nullptr ||
        !uniformity.is_uniform(base, UniformityScope::SUBGROUP)) {
        return false;
    }
    for (auto *index_use : atomic->index_uses()) {
        auto *index = index_use != nullptr ? index_use->value() : nullptr;
        if (index == nullptr ||
            !uniformity.is_uniform(index, UniformityScope::SUBGROUP)) {
            return false;
        }
    }
    // Every intermediate GEP index in the base chain must also be uniform.
    auto *current = base;
    auto depth = size_t{0u};
    while (current != nullptr && current->isa<GEPInst>()) {
        if (++depth > 64u) { return false; }
        auto *gep = static_cast<GEPInst *>(current);
        for (auto *index_use : gep->index_uses()) {
            auto *index = index_use != nullptr ? index_use->value() : nullptr;
            if (index == nullptr ||
                !uniformity.is_uniform(index, UniformityScope::SUBGROUP)) {
                return false;
            }
        }
        current = gep->base();
    }
    return current != nullptr;
}

[[nodiscard]] Value *cast_count_to_type(
    XIRBuilder &builder, Value *count, const Type *type) noexcept {
    if (type->is_uint32()) { return count; }
    if (type->is_int32()) {
        return builder.bit_cast_(Type::of<int32_t>(), count);
    }
    // int64 / uint64
    return builder.static_cast_(type, count);
}

[[nodiscard]] bool is_safe_base_scope(
    AtomicInst *atomic, const WaveAtomicOptimizerOptions &options,
    bool &is_local_private) noexcept {
    is_local_private = false;
    auto *root = atomic->base();
    while (root != nullptr && root->isa<GEPInst>()) {
        root = static_cast<GEPInst *>(root)->base();
    }
    if (root == nullptr) { return false; }
    if (root->isa<AllocaInst>()) {
        auto *alloca = static_cast<AllocaInst *>(root);
        if (alloca->is_local()) {
            // Private per-thread memory must never be aggregated across lanes.
            is_local_private = true;
            return false;
        }
        return options.allow_shared_memory_atomics;
    }
    return options.allow_global_memory_atomics;
}

void collect_candidates(
    BasicBlock *block, const DomTree &dom_tree,
    const UniformityAnalysis &uniformity,
    const WaveAtomicOptimizerOptions &options,
    luisa::vector<Candidate> &candidates,
    WaveAtomicOptimizerInfo &info) noexcept {
    if (block == nullptr) { return; }
    for (auto *inst : block->instructions()) {
        if (inst == nullptr || !inst->isa<AtomicInst>()) { continue; }
        auto *atomic = static_cast<AtomicInst *>(inst);
        auto op = atomic->op();
        if (op == AtomicOp::EXCHANGE || op == AtomicOp::COMPARE_EXCHANGE) {
            continue;
        }
        if (atomic->value_count() != 1u) { continue; }
        auto value_uses = atomic->value_uses();
        if (value_uses.size() != 1u || value_uses[0] == nullptr) { continue; }
        auto *val = value_uses[0]->value();
        if (val == nullptr) { continue; }
        auto *type = atomic->type();
        if (type == nullptr || !type->is_scalar() ||
            val->type() != type) {
            continue;
        }

        auto is_local_private = false;
        if (!is_safe_base_scope(atomic, options, is_local_private)) {
            continue;
        }

        if (is_single_lane_guarded(dom_tree, block)) { continue; }

        if (!address_is_subgroup_uniform(atomic, uniformity)) {
            ++info.skipped_divergent_addr_count;
            continue;
        }

        auto has_uses = !atomic->use_list().empty();
        if (is_supported_integer_type(type)) {
            if ((type->is_int64() || type->is_uint64()) &&
                !options.allow_int64_atomics) {
                continue;
            }
            if (op == AtomicOp::FETCH_ADD || op == AtomicOp::FETCH_SUB) {
                uint64_t decoded = 0u;
                auto const_one =
                    try_decode_constant_nonnegative_integer(val, decoded) &&
                    decoded == 1u;
                candidates.emplace_back(Candidate{
                    .atomic = atomic,
                    .kind = CandidateKind::INTEGER,
                    .has_uses = has_uses,
                    .const_one = const_one,
                });
            } else if (op == AtomicOp::FETCH_MIN ||
                       op == AtomicOp::FETCH_MAX ||
                       op == AtomicOp::FETCH_AND ||
                       op == AtomicOp::FETCH_OR ||
                       op == AtomicOp::FETCH_XOR) {
                if (has_uses) { continue; }
                candidates.emplace_back(Candidate{
                    .atomic = atomic,
                    .kind = CandidateKind::INTEGER,
                    .has_uses = false,
                    .const_one = false,
                });
            }
        } else if (type->is_float32()) {
            if (op != AtomicOp::FETCH_ADD || has_uses) { continue; }
            if (!options.enable_fast_math ||
                !options.allow_float_atomic_add) {
                continue;
            }
            candidates.emplace_back(Candidate{
                .atomic = atomic,
                .kind = CandidateKind::FLOAT_ADD,
                .has_uses = false,
                .const_one = false,
            });
        }
    }
}

void rewrite_candidate(Module *module, const Candidate &candidate,
                       WaveAtomicOptimizerInfo &info) noexcept {
    auto *atomic = candidate.atomic;
    if (atomic == nullptr || module == nullptr) { return; }
    auto *block = atomic->parent_block();
    if (block == nullptr || !block->is_terminated()) { return; }
    auto *function = block->parent_function();
    auto *definition = function != nullptr ? function->definition() : nullptr;
    if (definition == nullptr) { return; }
    auto *type = atomic->type();
    auto value_uses = atomic->value_uses();
    if (type == nullptr || value_uses.empty()) { return; }
    auto *val = value_uses[0]->value();
    if (val == nullptr) { return; }
    auto op = atomic->op();
    auto is_float_add = candidate.kind == CandidateKind::FLOAT_ADD;
    auto is_const_one = candidate.const_one;
    auto has_uses = candidate.has_uses;
    if (has_uses && is_float_add) { return; }
    auto total_group_op = ThreadGroupOp::WARP_ACTIVE_SUM;
    if (!is_const_one && !is_float_add &&
        op != AtomicOp::FETCH_ADD && op != AtomicOp::FETCH_SUB) {
        switch (op) {
            case AtomicOp::FETCH_MIN:
                total_group_op = ThreadGroupOp::WARP_ACTIVE_MIN;
                break;
            case AtomicOp::FETCH_MAX:
                total_group_op = ThreadGroupOp::WARP_ACTIVE_MAX;
                break;
            case AtomicOp::FETCH_AND:
                total_group_op = ThreadGroupOp::WARP_ACTIVE_BIT_AND;
                break;
            case AtomicOp::FETCH_OR:
                total_group_op = ThreadGroupOp::WARP_ACTIVE_BIT_OR;
                break;
            case AtomicOp::FETCH_XOR:
                total_group_op = ThreadGroupOp::WARP_ACTIVE_BIT_XOR;
                break;
            default: return;
        }
    }

    auto *post_block = definition->create_basic_block();
    auto *leader_block = definition->create_basic_block();

    // Move every instruction strictly after the atomic, including the
    // original terminator, into the continuation block.
    luisa::vector<Instruction *> moved_tail;
    auto *tail_sentinel = block->instructions().tail_sentinel();
    for (auto *inst = atomic->next();
         inst != nullptr && inst != tail_sentinel;
         inst = inst->next()) {
        moved_tail.emplace_back(inst);
    }
    for (auto *inst : moved_tail) {
        post_block->instructions().push_back(inst->remove_self());
    }

    // Any successor PHI whose incoming edge named `block` now receives that
    // edge from the continuation block.
    luisa::vector<BasicBlock *> successors;
    post_block->traverse_successors(false, [&](BasicBlock *successor) noexcept {
        if (successor != nullptr) { successors.emplace_back(successor); }
    });
    for (auto *successor : successors) {
        for (auto *inst : successor->instructions()) {
            if (inst == nullptr || !inst->isa<PhiInst>()) { continue; }
            auto *phi = static_cast<PhiInst *>(inst);
            for (size_t i = 0u; i < phi->incoming_count(); ++i) {
                auto incoming = phi->incoming(i);
                if (incoming.block == block) {
                    phi->set_incoming(i, incoming.value, post_block);
                }
            }
        }
    }

    // Emit the cross-lane aggregation at the end of the pre-split block.
    XIRBuilder builder;
    builder.set_insertion_point(atomic);
    auto *bool_true = module->create_constant_one(Type::of<bool>());
    Value *lane_off = nullptr;
    Value *total = nullptr;
    if (has_uses) {
        if (is_const_one) {
            auto *prefix = builder.call(
                Type::of<uint32_t>(), ThreadGroupOp::WARP_PREFIX_COUNT_BITS,
                std::initializer_list<Value *>{bool_true});
            lane_off = cast_count_to_type(builder, prefix, type);
        } else {
            lane_off = builder.call(
                type, ThreadGroupOp::WARP_PREFIX_SUM,
                std::initializer_list<Value *>{val});
        }
    }
    if (is_const_one) {
        auto *count = builder.call(
            Type::of<uint32_t>(), ThreadGroupOp::WARP_ACTIVE_COUNT_BITS,
            std::initializer_list<Value *>{bool_true});
        total = cast_count_to_type(builder, count, type);
    } else {
        total = builder.call(
            type, total_group_op, std::initializer_list<Value *>{val});
    }
    auto *is_first = builder.call(
        Type::of<bool>(), ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE,
        luisa::span<Value *const>{});

    // Move the original atomic into the single-lane leader block and replace
    // its value operand with the aggregated contribution.
    auto owned_atomic = atomic->remove_self();
    leader_block->instructions().push_back(std::move(owned_atomic));
    auto value_index = atomic->operand_count() - 1u;
    atomic->set_operand(value_index, total);
    {
        XIRBuilder leader_builder;
        leader_builder.set_insertion_point(leader_block);
        leader_builder.br(post_block);
    }

    builder.set_insertion_point(is_first);
    builder.cond_br(is_first, leader_block, post_block);

    if (has_uses) {
        // Snapshot the original result uses before the new PHI adds one.
        luisa::vector<Use *> old_uses;
        for (auto *use : atomic->use_list()) {
            old_uses.emplace_back(use);
        }
        auto *zero = module->create_constant_zero(type);
        XIRBuilder post_builder;
        post_builder.set_insertion_point(
            post_block->instructions().head_sentinel());
        auto *phi = post_builder.phi(
            type, {{atomic, leader_block}, {zero, block}});
        auto *wave_old = post_builder.call(
            type, ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE,
            std::initializer_list<Value *>{phi});
        auto arithmetic_op = op == AtomicOp::FETCH_SUB ?
                                 ArithmeticOp::BINARY_SUB :
                                 ArithmeticOp::BINARY_ADD;
        auto *my_old = post_builder.call(
            type, arithmetic_op,
            std::initializer_list<Value *>{wave_old, lane_off});
        for (auto *use : old_uses) {
            User::set_operand_use_value(use, my_old);
        }
    }

    ++info.optimized_atomic_count;
    if (is_const_one) { ++info.optimized_const_inc_count; }
    if (is_float_add) { ++info.optimized_float_add_count; }
}

void run_on_definition(
    FunctionDefinition *definition, Module *module,
    const UniformityAnalysis &uniformity,
    WaveAtomicOptimizerOptions options,
    WaveAtomicOptimizerInfo &info) noexcept {
    if (definition == nullptr || module == nullptr ||
        definition->body_block() == nullptr) {
        return;
    }
    if (contains_structured_control_flow(definition) ||
        contains_coro_control_flow(definition)) {
        return;
    }
    for (auto *block : definition->basic_blocks()) {
        if (block == nullptr || !block->is_terminated()) { return; }
    }
    auto dom_tree = compute_dom_tree(definition);
    if (dom_tree.root() == nullptr) { return; }

    luisa::vector<BasicBlock *> reachable_blocks;
    definition->traverse_basic_blocks([&](BasicBlock *block) noexcept {
        if (block != nullptr) { reachable_blocks.emplace_back(block); }
    });

    luisa::vector<Candidate> candidates;
    for (auto *block : reachable_blocks) {
        collect_candidates(block, dom_tree, uniformity, options,
                           candidates, info);
    }
    for (auto &candidate : candidates) {
        rewrite_candidate(module, candidate, info);
    }
}

void set_report(PassReport *report, const WaveAtomicOptimizerInfo &info) noexcept {
    if (report == nullptr) { return; }
    report->set("optimized_atomic", info.optimized_atomic_count);
    report->set("optimized_const_inc", info.optimized_const_inc_count);
    report->set("optimized_float_add", info.optimized_float_add_count);
    report->set("skipped_divergent_addr", info.skipped_divergent_addr_count);
}

}// namespace wave_atomic_optimizer_detail

WaveAtomicOptimizerInfo wave_atomic_optimizer_pass_run_on_function(
    Function *function, WaveAtomicOptimizerOptions options,
    PassReport *report) noexcept {
    WaveAtomicOptimizerInfo info;
    if (function != nullptr && function->definition() != nullptr) {
        UniformityAnalysis uniformity;
        uniformity.analyze(function);
        wave_atomic_optimizer_detail::run_on_definition(
            function->definition(), function->parent_module(),
            uniformity, options, info);
    }
    wave_atomic_optimizer_detail::set_report(report, info);
    return info;
}

WaveAtomicOptimizerInfo wave_atomic_optimizer_pass_run_on_module(
    Module *module, WaveAtomicOptimizerOptions options,
    PassReport *report) noexcept {
    WaveAtomicOptimizerInfo info;
    if (module != nullptr) {
        UniformityAnalysis uniformity;
        uniformity.analyze_module(module);
        for (auto *function : module->function_list()) {
            if (function == nullptr) { continue; }
            auto *definition = function->definition();
            if (definition == nullptr) { continue; }
            wave_atomic_optimizer_detail::run_on_definition(
                definition, module, uniformity, options, info);
        }
    }
    wave_atomic_optimizer_detail::set_report(report, info);
    return info;
}

}// namespace luisa::compute::xir
