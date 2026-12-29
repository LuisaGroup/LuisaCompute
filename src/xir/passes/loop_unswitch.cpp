#include <luisa/xir/passes/loop_unswitch.h>

#include <luisa/core/logging.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/clock.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/function_attrs.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/uniformity_analysis.h>
#include <luisa/xir/undefined.h>

#include "helpers.h"
#include "natural_loop.h"

namespace luisa::compute::xir {

namespace loop_unswitch_detail {

enum class ConvergenceRequirement : uint8_t {
    NONE,
    SUBGROUP,
    WORKGROUP,
};

[[nodiscard]] bool is_warp_thread_group_op(ThreadGroupOp op) noexcept {
    switch (op) {
        case ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE:
        case ThreadGroupOp::WARP_FIRST_ACTIVE_LANE:
        case ThreadGroupOp::WARP_ACTIVE_ALL_EQUAL:
        case ThreadGroupOp::WARP_ACTIVE_BIT_AND:
        case ThreadGroupOp::WARP_ACTIVE_BIT_OR:
        case ThreadGroupOp::WARP_ACTIVE_BIT_XOR:
        case ThreadGroupOp::WARP_ACTIVE_COUNT_BITS:
        case ThreadGroupOp::WARP_ACTIVE_MAX:
        case ThreadGroupOp::WARP_ACTIVE_MIN:
        case ThreadGroupOp::WARP_ACTIVE_PRODUCT:
        case ThreadGroupOp::WARP_ACTIVE_SUM:
        case ThreadGroupOp::WARP_ACTIVE_ALL:
        case ThreadGroupOp::WARP_ACTIVE_ANY:
        case ThreadGroupOp::WARP_ACTIVE_BIT_MASK:
        case ThreadGroupOp::WARP_PREFIX_COUNT_BITS:
        case ThreadGroupOp::WARP_PREFIX_SUM:
        case ThreadGroupOp::WARP_PREFIX_PRODUCT:
        case ThreadGroupOp::WARP_READ_LANE:
        case ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE:
        case ThreadGroupOp::WARP_BROADCAST:
        case ThreadGroupOp::WARP_SHUFFLE_XOR:
        case ThreadGroupOp::WARP_SHUFFLE_UP:
        case ThreadGroupOp::WARP_SHUFFLE_DOWN:
        case ThreadGroupOp::WARP_PREFIX_COUNT_BITS_INCLUSIVE:
        case ThreadGroupOp::WARP_PREFIX_SUM_INCLUSIVE:
        case ThreadGroupOp::WARP_PREFIX_PRODUCT_INCLUSIVE:
        case ThreadGroupOp::WARP_LAST_ACTIVE_LANE:
        case ThreadGroupOp::WARP_BALLOT_FIND_MSB:
        case ThreadGroupOp::WARP_BALLOT_BIT_EXTRACT:
        case ThreadGroupOp::WARP_INVERSE_BALLOT:
        case ThreadGroupOp::SYNCHRONIZE_SUBGROUP:
        case ThreadGroupOp::WARP_MATCH_ANY:
        case ThreadGroupOp::WARP_MULTI_PREFIX_SUM:
        case ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT:
        case ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND:
        case ThreadGroupOp::WARP_MULTI_PREFIX_BIT_OR:
        case ThreadGroupOp::WARP_MULTI_PREFIX_BIT_XOR:
        case ThreadGroupOp::WARP_MULTI_PREFIX_COUNT_BITS:
        case ThreadGroupOp::WARP_CLUSTERED_SUM:
        case ThreadGroupOp::WARP_CLUSTERED_PRODUCT:
        case ThreadGroupOp::WARP_CLUSTERED_MIN:
        case ThreadGroupOp::WARP_CLUSTERED_MAX:
        case ThreadGroupOp::WARP_CLUSTERED_BIT_AND:
        case ThreadGroupOp::WARP_CLUSTERED_BIT_OR:
        case ThreadGroupOp::WARP_CLUSTERED_BIT_XOR:
        case ThreadGroupOp::QUAD_READ_LANE_AT:
        case ThreadGroupOp::QUAD_SWAP_X:
        case ThreadGroupOp::QUAD_SWAP_Y:
        case ThreadGroupOp::QUAD_SWAP_DIAGONAL:
        case ThreadGroupOp::QUAD_ALL:
        case ThreadGroupOp::QUAD_ANY:
        case ThreadGroupOp::WARP_ROTATE:
            return true;
        default: return false;
    }
}

[[nodiscard]] bool is_implicit_lod_sample_query(ResourceQueryOp op) noexcept {
    switch (op) {
        case ResourceQueryOp::TEXTURE2D_SAMPLE:
        case ResourceQueryOp::TEXTURE3D_SAMPLE:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE:
        case ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER:
        case ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_SAMPLER:
            return true;
        default: return false;
    }
}

[[nodiscard]] ConvergenceRequirement required_convergence_scope(
    const luisa::vector<BasicBlock *> &blocks,
    const FunctionAttrsAnalysis *attrs) noexcept {
    auto requirement = ConvergenceRequirement::NONE;
    auto raise = [&](ConvergenceRequirement value) noexcept {
        if (static_cast<uint8_t>(value) >
            static_cast<uint8_t>(requirement)) {
            requirement = value;
        }
    };
    for (auto *block : blocks) {
        if (block == nullptr) { continue; }
        for (auto *inst : block->instructions()) {
            if (inst == nullptr) { continue; }
            if (inst->isa<ThreadGroupInst>()) {
                auto *thread_group = static_cast<ThreadGroupInst *>(inst);
                switch (thread_group->op()) {
                    case ThreadGroupOp::SYNCHRONIZE_BLOCK:
                    case ThreadGroupOp::SPLIT_BARRIER_ARRIVE:
                    case ThreadGroupOp::SPLIT_BARRIER_WAIT:
                        raise(ConvergenceRequirement::WORKGROUP);
                        break;
                    // setmaxnreg operates on a warpgroup; prefetch_l2 needs no convergence.
                    case ThreadGroupOp::SET_MAX_NREG:
                        raise(ConvergenceRequirement::WORKGROUP);
                        break;
                    case ThreadGroupOp::PREFETCH_L2:
                        break;
                    case ThreadGroupOp::RASTER_QUAD_DDX:
                    case ThreadGroupOp::RASTER_QUAD_DDY:
                    case ThreadGroupOp::SHADER_EXECUTION_REORDER:
                        raise(ConvergenceRequirement::SUBGROUP);
                        break;
                    default:
                        if (is_warp_thread_group_op(thread_group->op())) {
                            raise(ConvergenceRequirement::SUBGROUP);
                        }
                        break;
                }
            } else if (inst->isa<ResourceQueryInst>()) {
                auto *query = static_cast<ResourceQueryInst *>(inst);
                if (is_implicit_lod_sample_query(query->op())) {
                    raise(ConvergenceRequirement::SUBGROUP);
                }
            } else if (inst->isa<CallInst>()) {
                auto *call = static_cast<CallInst *>(inst);
                if (attrs != nullptr) {
                    if (auto *effects = attrs->get(call->callee());
                        effects != nullptr) {
                        if (effects->is_convergent ||
                            effects->is_volatile_or_sync) {
                            raise(ConvergenceRequirement::WORKGROUP);
                        }
                    } else {
                        raise(ConvergenceRequirement::WORKGROUP);
                    }
                } else {
                    raise(ConvergenceRequirement::WORKGROUP);
                }
            }
        }
    }
    return requirement;
}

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

}// namespace loop_unswitch_detail

namespace detail {

namespace {

class LoopCloneValueResolver final : public InstructionCloneValueResolver {

private:
    luisa::unordered_map<const Value *, Value *> _values;

public:
    void map(const Value *source, Value *clone) noexcept {
        _values.emplace(source, clone);
    }

    [[nodiscard]] Value *resolve(const Value *value) noexcept override {
        if (value == nullptr) { return nullptr; }
        if (auto iter = _values.find(value); iter != _values.end()) {
            return iter->second;
        }
        return const_cast<Value *>(value);
    }
};

struct LiveOutPlan {
    Instruction *value{nullptr};
    luisa::vector<Use *> ordinary_uses;
};

struct UnswitchPlan {
    NaturalLoop loop;
    ConditionalBranchInst *candidate{nullptr};
    luisa::vector<BasicBlock *> blocks;
    luisa::vector<LiveOutPlan> live_outs;
    size_t instruction_count{0u};
    bool guarded_dynamic_trip{false};
    ConditionalBranchInst *guard_source{nullptr};
    BasicBlock *guard_exit{nullptr};
    bool guard_body_is_true_target{false};
    luisa::unordered_map<PhiInst *, Value *> guard_substitution;
};

namespace clone_metadata_unswitch_detail {
template<typename Destination>
[[nodiscard]] bool has_metadata_tag(const Destination &destination,
                                    DerivedMetadataTag tag) noexcept {
    for (auto *metadata : destination.metadata_list()) {
        if (metadata != nullptr && metadata->derived_metadata_tag() == tag) {
            return true;
        }
    }
    return false;
}

template<typename Source, typename Destination>
void clone_metadata(const Source &source, Destination &destination) noexcept {
    for (auto *metadata : source.metadata_list()) {
        if (metadata == nullptr) { continue; }
        auto tag = metadata->derived_metadata_tag();
        if (has_metadata_tag(destination, tag)) { continue; }
        destination.metadata_list().push_front(metadata->clone());
    }
}

}  // namespace clone_metadata_unswitch_detail
[[nodiscard]] bool is_exit_phi_edge_use(
    Use *use, PhiInst *phi, BasicBlock *exit_source) noexcept {
    if (use == nullptr || phi == nullptr) { return false; }
    for (auto i = size_t{0u}; i < phi->incoming_count(); i++) {
        auto incoming = phi->incoming_use(i);
        if (incoming.value == use && incoming.block == exit_source) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] luisa::vector<BasicBlock *> ordered_loop_blocks(
    FunctionDefinition *definition, const NaturalLoop &loop) noexcept {
    luisa::vector<BasicBlock *> blocks;
    definition->traverse_basic_blocks(
        BasicBlockTraversalOrder::REVERSE_POST_ORDER,
        [&](BasicBlock *block) noexcept {
            if (loop.contains(block)) { blocks.emplace_back(block); }
        });
    return blocks;
}

[[nodiscard]] bool loop_contains_nested_header(
    const NaturalLoop &loop,
    const luisa::vector<NaturalLoop> &all_loops) noexcept {
    for (auto &&other : all_loops) {
        if (other.header != loop.header && loop.contains(other.header)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool guard_value_is_clonable(
    Value *value, BasicBlock *header,
    const luisa::unordered_map<PhiInst *, Value *> &substitution) noexcept {
    if (value == nullptr) { return false; }
    if (!value->isa<Instruction>()) { return true; }
    auto *instruction = static_cast<Instruction *>(value);
    if (instruction->parent_block() != header) { return true; }
    if (instruction->isa<PhiInst>()) {
        return substitution.contains(
            static_cast<PhiInst *>(instruction));
    }
    if (!instruction->isa<ArithmeticInst>()) { return false; }
    for (auto *use : instruction->operand_uses()) {
        auto *operand = use->value();
        if (!guard_value_is_clonable(
                operand, header, substitution)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] Value *materialize_guard_value(
    XIRBuilder &builder, LoopCloneValueResolver &resolver,
    Value *value, BasicBlock *header) noexcept {
    if (value == nullptr || !value->isa<Instruction>()) {
        return value;
    }
    auto *instruction = static_cast<Instruction *>(value);
    if (instruction->parent_block() != header ||
        instruction->isa<PhiInst>()) {
        return resolver.resolve(value);
    }
    if (auto *resolved = resolver.resolve(value);
        resolved != value) {
        return resolved;
    }
    for (auto *use : instruction->operand_uses()) {
        static_cast<void>(materialize_guard_value(
            builder, resolver, use->value(), header));
    }
    auto *clone = instruction->clone_with_metadata(builder, resolver);
    LUISA_ASSERT(clone != nullptr,
                 "Loop unswitching failed to clone a guard value.");
    resolver.map(instruction, clone);
    return clone;
}

[[nodiscard]] bool loop_is_read_only_and_cohort_insensitive(
    const luisa::vector<BasicBlock *> &blocks,
    bool allow_side_effects) noexcept {
    for (auto *block : blocks) {
        auto *terminator = block->terminator();
        if (terminator == nullptr ||
            !(terminator->isa<BranchInst>() ||
              terminator->isa<ConditionalBranchInst>())) {
            return false;
        }
        if (allow_side_effects) { continue; }
        for (auto *instruction : block->instructions()) {
            if (instruction->is_terminator() ||
                instruction->isa<PhiInst>()) {
                continue;
            }
            auto memory = get_memory_info(instruction);
            if (memory.is_volatile || memory.writes_memory() ||
                instruction->isa<ClockInst>()) {
                return false;
            }
        }
    }
    return true;
}

[[nodiscard]] bool collect_live_outs(
    UnswitchPlan &plan, const DomTree &dom_tree) noexcept {
    auto *exit_source = plan.loop.exit_edges.front().first;
    auto *exit_block = plan.loop.exit_edges.front().second;
    for (auto *block : plan.blocks) {
        for (auto *instruction : block->instructions()) {
            if (instruction->type() == nullptr ||
                instruction->use_list().empty()) {
                continue;
            }
            LiveOutPlan live_out{.value = instruction};
            for (auto *use : instruction->use_list()) {
                auto *user = use->user();
                if (user == nullptr || !user->isa<Instruction>()) {
                    return false;
                }
                auto *user_instruction =
                    static_cast<Instruction *>(user);
                auto *user_block = user_instruction->parent_block();
                if (user_block != nullptr &&
                    plan.loop.contains(user_block)) {
                    continue;
                }
                if (user_instruction->isa<PhiInst>() &&
                    user_block == exit_block &&
                    is_exit_phi_edge_use(
                        use, static_cast<PhiInst *>(user_instruction),
                        exit_source)) {
                    continue;
                }
                // A Phi in the exit consumes values on predecessor edges; a
                // newly inserted exit Phi cannot dominate such an operand.
                if (user_block == nullptr ||
                    (user_block == exit_block &&
                     user_instruction->isa<PhiInst>()) ||
                    instruction->is_lvalue() ||
                    !dom_tree.dominates(exit_block, user_block)) {
                    return false;
                }
                live_out.ordinary_uses.emplace_back(use);
            }
            if (!live_out.ordinary_uses.empty()) {
                plan.live_outs.emplace_back(std::move(live_out));
            }
        }
    }
    return true;
}

[[nodiscard]] bool make_plan(
    FunctionDefinition *definition, const NaturalLoop &loop,
    const luisa::vector<NaturalLoop> &all_loops,
    const DomTree &dom_tree, const LoopUnswitchOptions &options,
    const UniformityAnalysis *uniformity,
    const FunctionAttrsAnalysis *attrs,
    UnswitchPlan &plan) noexcept {
    if (definition == nullptr || loop.header == nullptr ||
        loop.preheader == nullptr || loop.latches.size() != 1u ||
        loop.exit_edges.size() != 1u ||
        loop.exit_blocks.size() != 1u ||
        loop_contains_nested_header(loop, all_loops)) {
        return false;
    }
    const auto allow_side_effects =
        options.allow_side_effects_in_loop ||
        options.allow_writes_in_loop;
    const auto allow_symbolic_trip =
        allow_side_effects || options.allow_symbolic_trip_count;
    auto *exit_block = loop.exit_edges.front().second;
    if (exit_block == nullptr || !exit_block->is_terminated()) {
        return false;
    }
    auto *exit_source = loop.exit_edges.front().first;
    for (auto *instruction : exit_block->instructions()) {
        if (!instruction->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(instruction);
        auto incoming_count = size_t{0u};
        for (auto i = size_t{0u}; i < phi->incoming_count(); i++) {
            incoming_count += phi->incoming(i).block == exit_source;
        }
        if (incoming_count != 1u) {
            return false;
        }
    }
    auto *preheader_terminator = loop.preheader->terminator();
    if (preheader_terminator == nullptr ||
        !preheader_terminator->isa<BranchInst>() ||
        static_cast<BranchInst *>(preheader_terminator)
                ->target_block() != loop.header) {
        return false;
    }
    auto bounds = analyze_loop_bounds(loop);
    auto guarded_dynamic_trip = false;
    if (!bounds.trip_count_is_constant) {
        if (options.enable_guarded_dynamic_trip) {
            guarded_dynamic_trip = true;
        } else if (!allow_symbolic_trip) {
            return false;
        }
    } else if (bounds.constant_trip_count <= 1u) {
        // A guard would be semantically valid here, but cannot amortize the
        // cloned loop and selector dispatch over repeated iterations.
        return false;
    }
    plan = {};
    plan.loop = loop;
    plan.guarded_dynamic_trip = guarded_dynamic_trip;
    plan.blocks = ordered_loop_blocks(definition, loop);
    if (plan.blocks.size() != loop.body_blocks.size() + 1u ||
        !loop_is_read_only_and_cohort_insensitive(
            plan.blocks, allow_side_effects)) {
        return false;
    }
    for (auto *block : plan.blocks) {
        for (auto *instruction : block->instructions()) {
            plan.instruction_count++;
            if (plan.instruction_count >
                options.max_loop_instruction_count) {
                return false;
            }
        }
    }

    if (guarded_dynamic_trip) {
        // Guarded unswitching handles the canonical top-tested shape. The
        // cloned guard evaluates only the source header condition with every
        // header Phi replaced by its preheader input. A false guard therefore
        // preserves the zero-trip path without evaluating the invariant
        // selector early.
        if (exit_source != loop.header ||
            !loop.header->terminator()->isa<ConditionalBranchInst>()) {
            return false;
        }
        auto *header_branch = static_cast<ConditionalBranchInst *>(
            loop.header->terminator());
        auto *header_condition = header_branch->condition();
        auto *true_target = header_branch->true_block();
        auto *false_target = header_branch->false_block();
        auto true_is_body = true_target != exit_block &&
                            loop.contains(true_target);
        auto false_is_body = false_target != exit_block &&
                             loop.contains(false_target);
        if (true_is_body == false_is_body ||
            (true_is_body ? false_target : true_target) != exit_block ||
            header_condition == nullptr ||
            header_condition->isa<Undefined>()) {
            return false;
        }
        for (auto *instruction : loop.header->instructions()) {
            if (!instruction->isa<PhiInst>()) { break; }
            auto *phi = static_cast<PhiInst *>(instruction);
            Value *initial = nullptr;
            for (auto i = size_t{0u}; i < phi->incoming_count(); i++) {
                auto incoming = phi->incoming(i);
                if (incoming.block == loop.preheader) {
                    initial = incoming.value;
                    break;
                }
            }
            if (initial == nullptr) { return false; }
            plan.guard_substitution.emplace(phi, initial);
        }
        if (!guard_value_is_clonable(
                header_condition, loop.header,
                plan.guard_substitution)) {
            return false;
        }
        for (auto *instruction : exit_block->instructions()) {
            if (!instruction->isa<PhiInst>()) { break; }
            auto *phi = static_cast<PhiInst *>(instruction);
            Value *exit_value = nullptr;
            for (auto i = size_t{0u}; i < phi->incoming_count(); i++) {
                auto incoming = phi->incoming(i);
                if (incoming.block == exit_source) {
                    exit_value = incoming.value;
                    break;
                }
            }
            if (!guard_value_is_clonable(
                    exit_value, loop.header,
                    plan.guard_substitution)) {
                return false;
            }
        }
        plan.guard_source = header_branch;
        plan.guard_exit = exit_block;
        plan.guard_body_is_true_target = true_is_body;
    }

    auto *latch = loop.latches.front();
    for (auto *block : plan.blocks) {
        auto *terminator = block->terminator();
        if (!terminator->isa<ConditionalBranchInst>()) { continue; }
        auto *branch = static_cast<ConditionalBranchInst *>(terminator);
        auto *condition = branch->condition();
        auto *condition_instruction =
            condition != nullptr && condition->isa<Instruction>() ?
                static_cast<Instruction *>(condition) :
                nullptr;
        if (condition == nullptr || condition->type() == nullptr ||
            !condition->type()->is_bool() || condition->isa<Constant>() ||
            condition->isa<Undefined>() ||
            branch->true_block() == nullptr ||
            branch->false_block() == nullptr ||
            branch->true_block() == branch->false_block() ||
            branch->true_block() == loop.header ||
            branch->false_block() == loop.header ||
            !loop.contains(branch->true_block()) ||
            !loop.contains(branch->false_block()) ||
            (condition_instruction != nullptr &&
             loop.contains(condition_instruction->parent_block())) ||
            !dom_tree.dominates(block, latch) ||
            (options.require_uniform_condition &&
             (uniformity == nullptr ||
              !uniformity->is_uniform(
                  condition, UniformityScope::SUBGROUP))) ||
            (options.candidate_filter != nullptr &&
             !options.candidate_filter(
                 branch, options.candidate_filter_context))) {
            continue;
        }
        plan.candidate = branch;
        break;
    }
    if (plan.candidate == nullptr) { return false; }
    // GPU barrier / convergence safety: cloning a loop whose body executes a
    // workgroup barrier or subgroup-convergent operation requires the invariant
    // guard to be uniform at the matching scope, otherwise threads may run
    // different cloned copies of the synchronization operation.
    if (auto requirement = loop_unswitch_detail::required_convergence_scope(
            plan.blocks, attrs);
        requirement != loop_unswitch_detail::ConvergenceRequirement::NONE) {
        auto scope = requirement == loop_unswitch_detail::ConvergenceRequirement::WORKGROUP ?
                         UniformityScope::WORKGROUP :
                         UniformityScope::SUBGROUP;
        if (uniformity == nullptr ||
            !uniformity->is_uniform(plan.candidate->condition(), scope)) {
            return false;
        }
    }
    if (!collect_live_outs(plan, dom_tree)) {
        return false;
    }
    if (guarded_dynamic_trip) {
        for (auto &&live_out : plan.live_outs) {
            if (!guard_value_is_clonable(
                    live_out.value, loop.header,
                    plan.guard_substitution)) {
                return false;
            }
        }
    }
    return true;
}

void retarget_header_phi_predecessor(
    BasicBlock *header, BasicBlock *from,
    BasicBlock *to) noexcept {
    for (auto *instruction : header->instructions()) {
        if (!instruction->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(instruction);
        for (auto i = size_t{0u}; i < phi->incoming_count(); i++) {
            auto incoming = phi->incoming(i);
            if (incoming.block == from) {
                phi->set_incoming(i, incoming.value, to);
            }
        }
    }
}

void remove_phi_predecessor(
    BasicBlock *block, BasicBlock *predecessor) noexcept {
    if (block == nullptr || predecessor == nullptr) { return; }
    for (auto *instruction : block->instructions()) {
        if (!instruction->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(instruction);
        for (auto i = phi->incoming_count(); i-- > 0u;) {
            if (phi->incoming(i).block == predecessor) {
                phi->remove_incoming(i);
            }
        }
    }
}

namespace trivial_unswitch_detail {

struct TrivialUsePlan {
    Use *use{nullptr};
    Instruction *value_inst{nullptr};
};

struct TrivialUnswitchPlan {
    NaturalLoop loop;
    ConditionalBranchInst *candidate{nullptr};
    BasicBlock *preheader{nullptr};
    BasicBlock *exit_block{nullptr};
    BasicBlock *body_target{nullptr};
    bool exit_on_true{false};
    bool exit_has_other_predecessors{false};
    luisa::vector<BasicBlock *> exit_other_predecessors;
    luisa::vector<BasicBlock *> entry_chain;
    luisa::unordered_map<const Instruction *, Value *> substitutions;
    luisa::vector<PhiInst *> exit_phis;
    luisa::vector<Value *> exit_phi_values;
    luisa::vector<TrivialUsePlan> outside_uses;
};

[[nodiscard]] bool is_trivial_cloneable_tag(
    DerivedInstructionTag tag) noexcept {
    switch (tag) {
        case DerivedInstructionTag::ARITHMETIC:
        case DerivedInstructionTag::CAST:
        case DerivedInstructionTag::GEP: return true;
        default: return false;
    }
}

[[nodiscard]] bool is_trivial_cloneable_instruction(
    Instruction *inst) noexcept {
    if (inst == nullptr || inst->isa<PhiInst>() ||
        inst->is_terminator() || inst->type() == nullptr ||
        !is_trivial_cloneable_tag(inst->derived_instruction_tag())) {
        return false;
    }
    auto memory = get_memory_info(inst);
    return memory.is_pure() && !inst->isa<ClockInst>();
}

[[nodiscard]] bool trivial_block_prefix_is_cloneable(
    BasicBlock *block, TerminatorInstruction *term) noexcept {
    for (auto *inst : block->instructions()) {
        if (inst == term) { break; }
        if (inst->isa<PhiInst>()) { continue; }
        if (!is_trivial_cloneable_instruction(inst)) { return false; }
    }
    return true;
}

[[nodiscard]] bool trivial_chain_contains(
    const TrivialUnswitchPlan &plan, BasicBlock *block) noexcept {
    for (auto *candidate : plan.entry_chain) {
        if (candidate == block) { return true; }
    }
    return false;
}

[[nodiscard]] bool trivial_value_available_in_preheader(
    Value *value, const NaturalLoop &loop, const DomTree &dom_tree,
    BasicBlock *preheader) noexcept {
    if (value == nullptr) { return false; }
    switch (value->derived_value_tag()) {
        case DerivedValueTag::CONSTANT:
        case DerivedValueTag::ARGUMENT:
        case DerivedValueTag::SPECIAL_REGISTER: return true;
        case DerivedValueTag::UNDEFINED:
        case DerivedValueTag::BASIC_BLOCK:
        case DerivedValueTag::FUNCTION: return false;
        case DerivedValueTag::INSTRUCTION: {
            auto *inst = static_cast<Instruction *>(value);
            auto *block = inst->parent_block();
            return block != nullptr && !loop.contains(block) &&
                   (block == preheader || dom_tree.dominates(block, preheader));
        }
    }
    return false;
}

[[nodiscard]] bool trivial_value_materializable(
    Value *value, const TrivialUnswitchPlan &plan, const DomTree &dom_tree,
    luisa::vector<const Instruction *> &visiting) noexcept {
    if (value == nullptr) { return false; }
    if (!value->isa<Instruction>()) {
        switch (value->derived_value_tag()) {
            case DerivedValueTag::CONSTANT:
            case DerivedValueTag::ARGUMENT:
            case DerivedValueTag::SPECIAL_REGISTER: return true;
            default: return false;
        }
    }
    auto *inst = static_cast<Instruction *>(value);
    auto *block = inst->parent_block();
    if (block == nullptr) { return false; }
    if (trivial_chain_contains(plan, block)) {
        if (inst->isa<PhiInst>()) {
            auto iter = plan.substitutions.find(inst);
            if (iter == plan.substitutions.end()) { return false; }
            for (auto *active : visiting) {
                if (active == inst) { return false; }
            }
            visiting.emplace_back(inst);
            auto ok = trivial_value_materializable(
                iter->second, plan, dom_tree, visiting);
            visiting.pop_back();
            return ok;
        }
        if (!is_trivial_cloneable_instruction(inst)) { return false; }
        for (auto *use : inst->operand_uses()) {
            if (!trivial_value_materializable(
                    use->value(), plan, dom_tree, visiting)) {
                return false;
            }
        }
        return true;
    }
    if (plan.loop.contains(block)) { return false; }
    return block == plan.preheader ||
           dom_tree.dominates(block, plan.preheader);
}

[[nodiscard]] Value *materialize_trivial_value(
    XIRBuilder &builder, LoopCloneValueResolver &resolver, Value *value,
    const TrivialUnswitchPlan &plan) noexcept {
    if (value == nullptr) { return nullptr; }
    if (!value->isa<Instruction>()) { return value; }
    auto *inst = static_cast<Instruction *>(value);
    auto *block = inst->parent_block();
    if (!trivial_chain_contains(plan, block)) { return value; }
    auto *existing = resolver.resolve(inst);
    if (existing != inst) { return existing; }
    if (inst->isa<PhiInst>()) {
        auto iter = plan.substitutions.find(inst);
        if (iter == plan.substitutions.end()) { return nullptr; }
        auto *resolved = materialize_trivial_value(
            builder, resolver, iter->second, plan);
        if (resolved != nullptr) { resolver.map(inst, resolved); }
        return resolved;
    }
    for (auto *use : inst->operand_uses()) {
        if (materialize_trivial_value(
                builder, resolver, use->value(), plan) == nullptr) {
            return nullptr;
        }
    }
    auto *clone = inst->clone_with_metadata(builder, resolver);
    if (clone == nullptr) { return nullptr; }
    resolver.map(inst, clone);
    return clone;
}

[[nodiscard]] bool make_trivial_plan(
    FunctionDefinition *definition, const NaturalLoop &loop,
    const DomTree &dom_tree, const LoopUnswitchOptions &options,
    const UniformityAnalysis *uniformity,
    TrivialUnswitchPlan &plan) noexcept {
    if (definition == nullptr || loop.header == nullptr ||
        loop.preheader == nullptr || loop.latches.size() != 1u) {
        return false;
    }
    auto *preheader = loop.preheader;
    auto *preheader_term = preheader->is_terminated() ?
                               preheader->terminator() :
                               nullptr;
    if (preheader_term == nullptr || !preheader_term->isa<BranchInst>() ||
        static_cast<BranchInst *>(preheader_term)->target_block() != loop.header) {
        return false;
    }
    luisa::vector<BasicBlock *> chain;
    auto *current = loop.header;
    ConditionalBranchInst *candidate = nullptr;
    BasicBlock *exit_block = nullptr;
    BasicBlock *body_target = nullptr;
    auto exit_on_true = false;
    auto chain_limit = loop.body_blocks.size() + 2u;
    while (true) {
        if (current == nullptr || !loop.contains(current) ||
            !current->is_terminated()) {
            return false;
        }
        auto *term = current->terminator();
        if (!term->isa<BranchInst>() &&
            !term->isa<ConditionalBranchInst>()) {
            return false;
        }
        if (!trivial_block_prefix_is_cloneable(current, term)) {
            return false;
        }
        chain.emplace_back(current);
        if (chain.size() > chain_limit) { return false; }
        if (term->isa<ConditionalBranchInst>()) {
            auto *branch = static_cast<ConditionalBranchInst *>(term);
            auto *true_target = branch->true_block();
            auto *false_target = branch->false_block();
            if (true_target == nullptr || false_target == nullptr ||
                true_target == false_target) {
                return false;
            }
            auto true_inside = loop.contains(true_target);
            auto false_inside = loop.contains(false_target);
            if (true_inside == false_inside) { return false; }
            exit_block = true_inside ? false_target : true_target;
            body_target = true_inside ? true_target : false_target;
            exit_on_true = !true_inside;
            if (loop.contains(exit_block) || exit_block == preheader ||
                body_target == loop.header) {
                return false;
            }
            auto *condition = branch->condition();
            if (condition == nullptr || condition->type() == nullptr ||
                !condition->type()->is_bool() ||
                condition->isa<Constant>() || condition->isa<Undefined>() ||
                !trivial_value_available_in_preheader(
                    condition, loop, dom_tree, preheader) ||
                (options.candidate_filter != nullptr &&
                 !options.candidate_filter(
                     branch, options.candidate_filter_context)) ||
                (options.require_uniform_condition &&
                 (uniformity == nullptr ||
                  !uniformity->is_uniform(
                      condition, UniformityScope::SUBGROUP)))) {
                return false;
            }
            candidate = branch;
            break;
        }
        auto *next = static_cast<BranchInst *>(term)->target_block();
        if (next == nullptr || !loop.contains(next) || next == loop.header) {
            return false;
        }
        auto predecessor_count = size_t{0u};
        auto predecessor_ok = true;
        next->traverse_predecessors(
            false, [&](BasicBlock *pred) noexcept {
                predecessor_count++;
                if (pred != current) { predecessor_ok = false; }
            });
        if (!predecessor_ok || predecessor_count != 1u) { return false; }
        for (auto *visited : chain) {
            if (visited == next) { return false; }
        }
        current = next;
    }
    if (candidate == nullptr) { return false; }

    plan = {};
    plan.loop = loop;
    plan.candidate = candidate;
    plan.preheader = preheader;
    plan.exit_block = exit_block;
    plan.body_target = body_target;
    plan.exit_on_true = exit_on_true;
    plan.entry_chain = std::move(chain);

    for (auto i = size_t{0u}; i < plan.entry_chain.size(); i++) {
        auto *block = plan.entry_chain[i];
        auto *predecessor = block == loop.header ?
                                preheader :
                                plan.entry_chain[i - 1u];
        for (auto *inst : block->instructions()) {
            if (!inst->isa<PhiInst>()) { break; }
            auto *phi = static_cast<PhiInst *>(inst);
            Value *incoming_value = nullptr;
            auto incoming_count = size_t{0u};
            for (auto j = size_t{0u}; j < phi->incoming_count(); j++) {
                auto incoming = phi->incoming(j);
                if (incoming.block == predecessor) {
                    incoming_value = incoming.value;
                    incoming_count++;
                }
            }
            if (incoming_count != 1u || incoming_value == nullptr) {
                return false;
            }
            plan.substitutions.emplace(phi, incoming_value);
        }
    }

    auto *branch_block = candidate->parent_block();
    auto found_branch_predecessor = false;
    exit_block->traverse_predecessors(
        false, [&](BasicBlock *pred) noexcept {
            if (pred == branch_block) {
                found_branch_predecessor = true;
            } else if (pred != nullptr) {
                plan.exit_other_predecessors.emplace_back(pred);
            }
        });
    if (!found_branch_predecessor) { return false; }
    plan.exit_has_other_predecessors =
        !plan.exit_other_predecessors.empty();
    for (auto *inst : exit_block->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(inst);
        Value *break_value = nullptr;
        auto incoming_count = size_t{0u};
        for (auto j = size_t{0u}; j < phi->incoming_count(); j++) {
            auto incoming = phi->incoming(j);
            if (incoming.block == branch_block) {
                break_value = incoming.value;
                incoming_count++;
            }
        }
        if (incoming_count != 1u || break_value == nullptr) { return false; }
        luisa::vector<const Instruction *> visiting;
        if (!trivial_value_materializable(
                break_value, plan, dom_tree, visiting)) {
            return false;
        }
        plan.exit_phis.emplace_back(phi);
        plan.exit_phi_values.emplace_back(break_value);
    }
    // Values defined in the skipped entry chain may also escape directly into
    // the exit block (or blocks dominated by it). Materialize them in the
    // preheader (and merge with other exit predecessors through a phi when
    // needed) and rewrite those uses.
    for (auto *block : plan.entry_chain) {
        for (auto *inst : block->instructions()) {
            if (inst == branch_block->terminator()) { continue; }
            if (inst->use_list().empty()) { continue; }
            for (auto *use : inst->use_list()) {
                auto *user = use == nullptr ? nullptr : use->user();
                if (user == nullptr || !user->isa<Instruction>()) {
                    return false;
                }
                auto *user_inst = static_cast<Instruction *>(user);
                auto *user_block = user_inst->parent_block();
                if (user_block == nullptr) { return false; }
                auto *use_point = user_block;
                if (user_inst->isa<PhiInst>()) {
                    auto *phi = static_cast<PhiInst *>(user_inst);
                    auto matched = false;
                    for (auto j = size_t{0u}; j < phi->incoming_count(); j++) {
                        if (phi->incoming_use(j).value == use) {
                            use_point = phi->incoming(j).block;
                            matched = true;
                            break;
                        }
                    }
                    if (!matched || use_point == nullptr) { return false; }
                    if (user_block == exit_block &&
                        use_point == branch_block) {
                        continue; // Handled by exit phi rewiring below.
                    }
                }
                if (use_point != nullptr && loop.contains(use_point)) {
                    continue;
                }
                if (use_point == exit_block ||
                    (use_point != nullptr &&
                     dom_tree.dominates(exit_block, use_point))) {
                    luisa::vector<const Instruction *> visiting;
                    if (!trivial_value_materializable(
                            inst, plan, dom_tree, visiting)) {
                        return false;
                    }
                    plan.outside_uses.emplace_back(
                        TrivialUsePlan{use, inst});
                }
            }
        }
    }
    return true;
}

void transform_trivial_plan(
    FunctionDefinition *, TrivialUnswitchPlan &plan,
    LoopUnswitchInfo &info) noexcept {
    auto *preheader = plan.preheader;
    auto *old_term = preheader->terminator();
    XIRBuilder builder;
    builder.set_insertion_point(old_term->prev());
    LoopCloneValueResolver resolver;
    luisa::vector<Value *> materialized;
    materialized.reserve(plan.exit_phis.size());
    for (auto *value : plan.exit_phi_values) {
        auto *materialized_value = materialize_trivial_value(
            builder, resolver, value, plan);
        LUISA_ASSERT(materialized_value != nullptr,
                     "Loop unswitching failed to materialize an exit value.");
        materialized.emplace_back(materialized_value);
    }
    luisa::vector<Value *> outside_replacements;
    outside_replacements.reserve(plan.outside_uses.size());
    luisa::vector<std::pair<Instruction *, Value *>> merged_values;
    if (plan.exit_has_other_predecessors) {
        Instruction *first_non_phi = nullptr;
        for (auto *inst : plan.exit_block->instructions()) {
            if (!inst->isa<PhiInst>()) {
                first_non_phi = inst;
                break;
            }
        }
        if (first_non_phi == nullptr) { return; }
        for (auto &&outside : plan.outside_uses) {
            auto *materialized_value = materialize_trivial_value(
                builder, resolver, outside.value_inst, plan);
            LUISA_ASSERT(materialized_value != nullptr,
                         "Loop unswitching failed to materialize an exit use.");
            Value *replacement = materialized_value;
            auto merged_iter = merged_values.end();
            for (auto iter = merged_values.begin();
                 iter != merged_values.end(); ++iter) {
                if (iter->first == outside.value_inst) {
                    merged_iter = iter;
                    break;
                }
            }
            if (merged_iter == merged_values.end()) {
                XIRBuilder exit_builder;
                exit_builder.set_insertion_point(first_non_phi->prev());
                auto *merged = exit_builder.phi(
                    outside.value_inst->type());
                merged->add_incoming(materialized_value, preheader);
                for (auto *predecessor : plan.exit_other_predecessors) {
                    merged->add_incoming(outside.value_inst, predecessor);
                }
                merged_values.emplace_back(outside.value_inst, merged);
                replacement = merged;
            } else {
                replacement = merged_iter->second;
            }
            outside_replacements.emplace_back(replacement);
        }
    } else {
        for (auto &&outside : plan.outside_uses) {
            auto *replacement = materialize_trivial_value(
                builder, resolver, outside.value_inst, plan);
            LUISA_ASSERT(replacement != nullptr,
                         "Loop unswitching failed to materialize an exit use.");
            outside_replacements.emplace_back(replacement);
        }
    }
    builder.set_insertion_point(old_term->prev());
    auto *condition = plan.candidate->condition();
    auto *hoisted = plan.exit_on_true ?
                        builder.cond_br(
                            condition, plan.exit_block, plan.loop.header) :
                        builder.cond_br(
                            condition, plan.loop.header, plan.exit_block);
    // Preserve the unswitched branch's metadata first, then merge any
    // non-conflicting metadata kinds from the old preheader terminator.
    clone_metadata_unswitch_detail::clone_metadata(*plan.candidate, *hoisted);
    clone_metadata_unswitch_detail::clone_metadata(*old_term, *hoisted);
    static_cast<void>(old_term->remove_self());

    auto *branch_block = plan.candidate->parent_block();
    builder.set_insertion_point(plan.candidate->prev());
    static_cast<void>(builder.br(plan.body_target));
    static_cast<void>(plan.candidate->remove_self());

    for (auto i = size_t{0u}; i < plan.exit_phis.size(); i++) {
        auto *phi = plan.exit_phis[i];
        for (auto j = phi->incoming_count(); j-- > 0u;) {
            if (phi->incoming(j).block == branch_block) {
                phi->remove_incoming(j);
            }
        }
        phi->add_incoming(materialized[i], preheader);
    }
    for (auto i = size_t{0u}; i < plan.outside_uses.size(); i++) {
        User::set_operand_use_value(
            plan.outside_uses[i].use, outside_replacements[i]);
    }
    info.trivial_unswitched_loop_count++;
}

}// namespace trivial_unswitch_detail

void transform_plan(
    FunctionDefinition *definition, UnswitchPlan &plan,
    LoopUnswitchInfo &info) noexcept {
    LoopCloneValueResolver resolver;
    for (auto *block : plan.blocks) {
        auto *clone = definition->create_basic_block();
        clone_metadata_unswitch_detail::clone_metadata(*block, *clone);
        resolver.map(block, clone);
    }

    // Materialize every Phi identity before cloning ordinary instructions so
    // loop-carried cycles and forward edge operands resolve to the clone.
    luisa::vector<std::pair<PhiInst *, PhiInst *>> phis;
    for (auto *block : plan.blocks) {
        auto *clone = static_cast<BasicBlock *>(resolver.resolve(block));
        XIRBuilder builder;
        builder.set_insertion_point(clone);
        for (auto *instruction : block->instructions()) {
            if (!instruction->isa<PhiInst>()) { break; }
            auto *source_phi = static_cast<PhiInst *>(instruction);
            auto *clone_phi = builder.phi(source_phi->type());
            clone_metadata_unswitch_detail::clone_metadata(*source_phi, *clone_phi);
            resolver.map(source_phi, clone_phi);
            phis.emplace_back(source_phi, clone_phi);
        }
    }

    for (auto *block : plan.blocks) {
        auto *clone = static_cast<BasicBlock *>(resolver.resolve(block));
        XIRBuilder builder;
        builder.set_insertion_point(clone);
        for (auto *instruction : block->instructions()) {
            if (instruction->isa<PhiInst>()) { continue; }
            Instruction *cloned = nullptr;
            if (instruction == plan.candidate) {
                auto *false_target = static_cast<BasicBlock *>(
                    resolver.resolve(plan.candidate->false_block()));
                cloned = builder.br(false_target);
            } else {
                cloned = instruction->clone_with_metadata(
                    builder, resolver);
            }
            LUISA_ASSERT(cloned != nullptr,
                         "Loop unswitching failed to clone an instruction.");
            resolver.map(instruction, cloned);
        }
    }
    for (auto &&[source, clone] : phis) {
        for (auto i = size_t{0u}; i < source->incoming_count(); i++) {
            auto incoming = source->incoming(i);
            auto *value = resolver.resolve(incoming.value);
            auto *block = static_cast<BasicBlock *>(
                resolver.resolve(incoming.block));
            clone->add_incoming(value, block);
        }
    }
    auto *cloned_candidate_block = static_cast<BasicBlock *>(
        resolver.resolve(plan.candidate->parent_block()));
    auto *cloned_true_target = static_cast<BasicBlock *>(
        resolver.resolve(plan.candidate->true_block()));
    remove_phi_predecessor(
        cloned_true_target, cloned_candidate_block);

    auto *original_header = plan.loop.header;
    auto *cloned_header = static_cast<BasicBlock *>(
        resolver.resolve(original_header));
    auto *old_preheader = plan.loop.preheader;
    auto *true_preheader = definition->create_basic_block();
    auto *false_preheader = definition->create_basic_block();
    true_preheader->set_name("unswitch_true_preheader");
    false_preheader->set_name("unswitch_false_preheader");
    XIRBuilder builder;
    builder.set_insertion_point(true_preheader);
    builder.br(original_header);
    builder.set_insertion_point(false_preheader);
    builder.br(cloned_header);
    retarget_header_phi_predecessor(
        original_header, old_preheader, true_preheader);
    retarget_header_phi_predecessor(
        cloned_header, old_preheader, false_preheader);

    auto *old_preheader_branch = old_preheader->terminator();
    BasicBlock *entry_guard = nullptr;
    LoopCloneValueResolver guard_resolver;
    if (plan.guarded_dynamic_trip) {
        entry_guard = definition->create_basic_block();
        auto *dispatch_block = definition->create_basic_block();
        entry_guard->set_name("unswitch_entry_guard");
        dispatch_block->set_name("unswitch_guarded_dispatch");
        for (auto &&[phi, initial] : plan.guard_substitution) {
            guard_resolver.map(phi, initial);
        }

        builder.set_insertion_point(entry_guard);
        auto *guard_condition = materialize_guard_value(
            builder, guard_resolver,
            plan.guard_source->condition(), original_header);
        // Materialize every value that the new zero-trip exit edge will need
        // before terminating the guard block. The resolver caches cloned
        // header arithmetic so shared exit/live-out expressions are emitted
        // only once.
        auto *exit_source = plan.loop.exit_edges.front().first;
        for (auto *instruction : plan.guard_exit->instructions()) {
            if (!instruction->isa<PhiInst>()) { break; }
            auto *phi = static_cast<PhiInst *>(instruction);
            for (auto i = size_t{0u}; i < phi->incoming_count(); i++) {
                auto incoming = phi->incoming(i);
                if (incoming.block == exit_source) {
                    static_cast<void>(materialize_guard_value(
                        builder, guard_resolver, incoming.value,
                        original_header));
                    break;
                }
            }
        }
        for (auto &&live_out : plan.live_outs) {
            static_cast<void>(materialize_guard_value(
                builder, guard_resolver, live_out.value,
                original_header));
        }
        ConditionalBranchInst *guard_branch = nullptr;
        if (plan.guard_body_is_true_target) {
            guard_branch = builder.cond_br(
                guard_condition, dispatch_block, plan.guard_exit);
        } else {
            guard_branch = builder.cond_br(
                guard_condition, plan.guard_exit, dispatch_block);
        }
        clone_metadata_unswitch_detail::clone_metadata(*plan.guard_source, *guard_branch);

        builder.set_insertion_point(dispatch_block);
        auto *dispatch = builder.cond_br(
            plan.candidate->condition(),
            true_preheader, false_preheader);
        clone_metadata_unswitch_detail::clone_metadata(*plan.candidate, *dispatch);

        static_cast<BranchInst *>(old_preheader_branch)
            ->set_target_block(entry_guard);
    } else {
        builder.set_insertion_point(old_preheader_branch);
        auto *dispatch = builder.cond_br(
            plan.candidate->condition(),
            true_preheader, false_preheader);
        clone_metadata_unswitch_detail::clone_metadata(*plan.candidate, *dispatch);
        clone_metadata_unswitch_detail::clone_metadata(*old_preheader_branch, *dispatch);
        static_cast<void>(old_preheader_branch->remove_self());
    }

    auto *original_candidate = plan.candidate;
    auto *original_candidate_block =
        original_candidate->parent_block();
    auto *dropped_false_target = original_candidate->false_block();
    builder.set_insertion_point(original_candidate);
    builder.br(original_candidate->true_block());
    static_cast<void>(original_candidate->remove_self());
    remove_phi_predecessor(
        dropped_false_target, original_candidate_block);

    auto *exit_source = plan.loop.exit_edges.front().first;
    auto *cloned_exit_source = static_cast<BasicBlock *>(
        resolver.resolve(exit_source));
    auto *exit_block = plan.loop.exit_edges.front().second;
    for (auto *instruction : exit_block->instructions()) {
        if (!instruction->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(instruction);
        auto original_incoming_count = phi->incoming_count();
        for (auto i = size_t{0u}; i < original_incoming_count; i++) {
            auto incoming = phi->incoming(i);
            if (incoming.block == exit_source) {
                phi->add_incoming(
                    resolver.resolve(incoming.value),
                    cloned_exit_source);
                if (entry_guard != nullptr) {
                    phi->add_incoming(
                        guard_resolver.resolve(incoming.value),
                        entry_guard);
                }
                break;
            }
        }
    }

    for (auto &live_out : plan.live_outs) {
        builder.set_insertion_point(
            exit_block->instructions().front()->prev());
        auto *merged = builder.phi(live_out.value->type());
        merged->add_incoming(live_out.value, exit_source);
        merged->add_incoming(
            resolver.resolve(live_out.value), cloned_exit_source);
        if (entry_guard != nullptr) {
            merged->add_incoming(
                guard_resolver.resolve(live_out.value), entry_guard);
        }
        for (auto *use : live_out.ordinary_uses) {
            User::set_operand_use_value(use, merged);
        }
        info.merged_live_out_count++;
    }

    info.unswitched_loop_count++;
    info.guarded_dynamic_loop_count += plan.guarded_dynamic_trip;
    info.cloned_block_count += plan.blocks.size();
    info.cloned_instruction_count += plan.instruction_count;
    info.created_preheader_count += 2u;
}

void run_on_definition(
    FunctionDefinition *definition,
    const LoopUnswitchOptions &options,
    LoopUnswitchInfo &info,
    const FunctionAttrsAnalysis *module_attrs = nullptr,
    bool has_module_attrs = false) noexcept {
    if (definition == nullptr || definition->body_block() == nullptr) {
        return;
    }
    if (contains_structured_control_flow(definition)) {
        info.structured_cfg_error_count++;
        LUISA_WARNING_WITH_LOCATION(
            "Loop unswitching rejected structured CFG; run "
            "destructure_cfg first. IR was left unchanged.");
        return;
    }
    if (loop_unswitch_detail::contains_coro_ops(definition)) {
        info.coroutine_cfg_error_count++;
        LUISA_WARNING_WITH_LOCATION(
            "Loop unswitching rejected coroutine control flow; "
            "IR was left unchanged.");
        return;
    }
    if (!function_may_have_loops(definition)) { return; }
    FunctionAttrsAnalysis attrs_storage;
    const FunctionAttrsAnalysis *attrs = module_attrs;
    if (!has_module_attrs && function_has_any_call(definition)) {
        if (auto *module = definition->parent_module(); module != nullptr) {
            attrs_storage.analyze(module);
            attrs = &attrs_storage;
        }
    }
    auto total_unswitched = [&]() noexcept {
        return info.unswitched_loop_count +
               info.trivial_unswitched_loop_count;
    };
    auto initial_count = total_unswitched();
    while (total_unswitched() - initial_count <
           options.max_unswitched_loop_count) {
        auto dom_tree = compute_dom_tree(definition);
        auto loops = discover_natural_loops(definition, dom_tree);
        if (loops.empty()) { break; }
        UniformityAnalysis uniformity;
        uniformity.analyze(definition);
        auto transformed = false;
        for (auto &loop : loops) {
            if (options.allow_trivial_unswitch) {
                trivial_unswitch_detail::TrivialUnswitchPlan trivial_plan;
                if (trivial_unswitch_detail::make_trivial_plan(
                        definition, loop, dom_tree, options,
                        &uniformity, trivial_plan)) {
                    trivial_unswitch_detail::transform_trivial_plan(
                        definition, trivial_plan, info);
                    transformed = true;
                    break;
                }
            }
            UnswitchPlan plan;
            if (make_plan(
                    definition, loop, loops, dom_tree,
                    options, &uniformity, attrs, plan)) {
                transform_plan(definition, plan, info);
                transformed = true;
                break;
            }
        }
        if (!transformed) { break; }
    }
}

[[nodiscard]] bool preflight_module(
    Module *module, LoopUnswitchInfo &info) noexcept {
    if (module == nullptr) { return true; }
    for (auto *function : module->function_list()) {
        auto *definition = function == nullptr ?
                               nullptr :
                               function->definition();
        if (definition == nullptr) { continue; }
        if (contains_structured_control_flow(definition)) {
            info.structured_cfg_error_count++;
        }
        if (loop_unswitch_detail::contains_coro_ops(definition)) {
            info.coroutine_cfg_error_count++;
        }
    }
    if (info.structured_cfg_error_count != 0u) {
        LUISA_WARNING_WITH_LOCATION(
            "Loop unswitching rejected a module containing structured CFG; "
            "run destructure_cfg first. The entire module was left unchanged.");
        return false;
    }
    if (info.coroutine_cfg_error_count != 0u) {
        LUISA_WARNING_WITH_LOCATION(
            "Loop unswitching rejected a module containing coroutine control "
            "flow; the entire module was left unchanged.");
        return false;
    }
    return true;
}

}

}// namespace detail

LoopUnswitchInfo loop_unswitch_pass_run_on_function(
    Function *function, LoopUnswitchOptions options) noexcept {
    LoopUnswitchInfo info;
    detail::run_on_definition(
        function == nullptr ? nullptr : function->definition(),
        options, info);
    return info;
}

LoopUnswitchInfo loop_unswitch_pass_run_on_module(
    Module *module, LoopUnswitchOptions options,
    PassReport *report) noexcept {
    LoopUnswitchInfo info;
    if (detail::preflight_module(module, info) && module != nullptr) {
        FunctionAttrsAnalysis attrs_storage;
        const FunctionAttrsAnalysis *attrs_ptr = nullptr;
        if (module_has_any_call(module)) {
            attrs_storage.analyze(module);
            attrs_ptr = &attrs_storage;
        }
        for (auto *function : module->function_list()) {
            detail::run_on_definition(
                function == nullptr ?
                    nullptr :
                    function->definition(),
                options, info, attrs_ptr, true);
        }
    }
    if (report != nullptr) {
        report->set("unswitched-loop", info.unswitched_loop_count);
        report->set(
            "guarded-dynamic-loop",
            info.guarded_dynamic_loop_count);
        report->set("cloned-block", info.cloned_block_count);
        report->set(
            "cloned-instruction", info.cloned_instruction_count);
        report->set(
            "created-preheader", info.created_preheader_count);
        report->set("merged-live-out", info.merged_live_out_count);
        report->set(
            "structured-cfg-error", info.structured_cfg_error_count);
        if (info.trivial_unswitched_loop_count != 0u) {
            report->set(
                "trivial-unswitched-loop",
                info.trivial_unswitched_loop_count);
        }
        if (info.coroutine_cfg_error_count != 0u) {
            report->set(
                "coroutine-cfg-error",
                info.coroutine_cfg_error_count);
        }
    }
    return info;
}

}// namespace luisa::compute::xir
