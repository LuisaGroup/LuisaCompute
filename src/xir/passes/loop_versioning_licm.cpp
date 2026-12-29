#include <luisa/xir/passes/loop_versioning_licm.h>

#include <luisa/ast/type.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/clock.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/scalar_evolution.h>
#include <luisa/xir/passes/uniformity_analysis.h>
#include <luisa/xir/undefined.h>

#include <utility>

#include "helpers.h"
#include "natural_loop.h"

namespace luisa::compute::xir {

namespace loop_versioning_licm_detail {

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

[[nodiscard]] bool decode_constant_bits(
    const Value *value, uint64_t &bits) noexcept {
    if (value == nullptr || !value->isa<Constant>()) { return false; }
    auto *constant = static_cast<const Constant *>(value);
    auto *type = constant->type();
    if (type == nullptr) { return false; }
    if (type->is_int32()) {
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

[[nodiscard]] bool constant_is_small_int(
    const Value *value, const Type *type, uint64_t expected) noexcept {
    if (value == nullptr || type == nullptr || !value->isa<Constant>()) {
        return false;
    }
    auto *constant = static_cast<const Constant *>(value);
    if (constant->type() != type) { return false; }
    uint64_t bits = 0u;
    if (!decode_constant_bits(value, bits)) { return false; }
    return bits == expected;
}

[[nodiscard]] Value *strip_boolean_not(Value *value, bool &negated) noexcept {
    negated = false;
    auto *current = value;
    for (auto depth = 0u; depth < 8u; depth++) {
        if (current == nullptr || !current->isa<ArithmeticInst>()) {
            return current;
        }
        auto *arith = static_cast<ArithmeticInst *>(current);
        if (arith->op() != ArithmeticOp::UNARY_BIT_NOT ||
            arith->operand_count() != 1u || arith->type() == nullptr ||
            !arith->type()->is_bool()) {
            return current;
        }
        auto *operand = arith->operand(0u);
        if (operand == nullptr || operand->type() == nullptr ||
            !operand->type()->is_bool()) {
            return current;
        }
        current = operand;
        negated = !negated;
    }
    return current;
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

[[nodiscard]] bool value_is_loop_invariant_at_preheader(
    const Value *value, const NaturalLoop &loop,
    const DomTree &dom_tree, BasicBlock *preheader) noexcept {
    if (value == nullptr) { return false; }
    if (value->isa<Constant>() || value->isa<Argument>() ||
        value->isa<Undefined>()) {
        return true;
    }
    if (!value->isa<Instruction>()) { return false; }
    auto *inst = const_cast<Instruction *>(
        static_cast<const Instruction *>(value));
    auto *block = inst->parent_block();
    if (block == nullptr || loop.contains(block)) { return false; }
    return block == preheader || dom_tree.dominates(block, preheader);
}

[[nodiscard]] bool loop_contains_block(
    const NaturalLoop &loop, const BasicBlock *block) noexcept {
    if (block == nullptr) { return false; }
    return block == loop.header || loop.contains(
                                      const_cast<BasicBlock *>(block));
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
        default:
            return false;
    }
}

enum class ConvergenceRequirement : uint8_t {
    NONE,
    SUBGROUP,
    WORKGROUP,
};

void raise_requirement(
    ConvergenceRequirement &current,
    ConvergenceRequirement value) noexcept {
    if (static_cast<uint8_t>(value) >
        static_cast<uint8_t>(current)) {
        current = value;
    }
}

[[nodiscard]] bool scev_values_equal(
    const SCEV *a, const SCEV *b) noexcept {
    if (a == b) { return true; }
    if (a == nullptr || b == nullptr) { return false; }
    if (a->kind() != b->kind()) { return false; }
    switch (a->kind()) {
        case SCEV::Kind::CONSTANT: {
            auto *ca = static_cast<const SCEVConstant *>(a);
            auto *cb = static_cast<const SCEVConstant *>(b);
            uint64_t bits_a = 0u;
            uint64_t bits_b = 0u;
            if (!decode_constant_bits(ca->constant(), bits_a) ||
                !decode_constant_bits(cb->constant(), bits_b)) {
                return ca->constant() == cb->constant();
            }
            return bits_a == bits_b;
        }
        case SCEV::Kind::UNKNOWN: {
            auto *ua = static_cast<const SCEVUnknown *>(a);
            auto *ub = static_cast<const SCEVUnknown *>(b);
            return ua->value() == ub->value();
        }
        case SCEV::Kind::ZERO_EXTEND:
        case SCEV::Kind::SIGN_EXTEND:
        case SCEV::Kind::TRUNCATE: {
            auto *ca = static_cast<const SCEVCastExpr *>(a);
            auto *cb = static_cast<const SCEVCastExpr *>(b);
            return ca->type() == cb->type() &&
                   scev_values_equal(ca->operand(), cb->operand());
        }
        default: return false;
    }
}

[[nodiscard]] bool scev_matches_induction(
    const SCEV *candidate, const SCEV *induction,
    BasicBlock *header, const Type *induction_type) noexcept {
    if (candidate == nullptr || induction == nullptr) { return false; }
    if (candidate->kind() != SCEV::Kind::ADD_REC ||
        induction->kind() != SCEV::Kind::ADD_REC) {
        return false;
    }
    auto *rec_candidate = static_cast<const SCEVAddRec *>(candidate);
    auto *rec_induction = static_cast<const SCEVAddRec *>(induction);
    if (rec_candidate->loop_header() != header ||
        rec_induction->loop_header() != header) {
        return false;
    }
    if (is_unsigned_integer_type(induction_type)) {
        if (!rec_candidate->has_nuw() || !rec_induction->has_nuw()) {
            return false;
        }
    } else if (!rec_candidate->has_nsw() || !rec_induction->has_nsw()) {
        return false;
    }
    if (!scev_values_equal(rec_candidate->start(),
                           rec_induction->start())) {
        return false;
    }
    return scev_values_equal(rec_candidate->stride(),
                             rec_induction->stride());
}

// ---------------------------------------------------------------------------
// Counted loop matcher
// ---------------------------------------------------------------------------

struct CountedLoopShape {
    NaturalLoop loop;
    BasicBlock *preheader{nullptr};
    BasicBlock *header{nullptr};
    BasicBlock *body_entry{nullptr};
    BasicBlock *latch{nullptr};
    BasicBlock *exit_block{nullptr};
    PhiInst *induction_phi{nullptr};
    Value *start{nullptr};
    Value *end{nullptr};
};

[[nodiscard]] bool match_counted_loop(
    const NaturalLoop &loop, const DomTree &dom_tree,
    CountedLoopShape &shape) noexcept {
    shape = {};
    if (loop.header == nullptr || loop.preheader == nullptr ||
        loop.latches.size() != 1u || loop.exit_edges.size() != 1u ||
        loop.exit_blocks.size() != 1u) {
        return false;
    }
    auto *header = loop.header;
    auto *preheader = loop.preheader;
    auto *latch = loop.latches.front();
    if (header == nullptr || preheader == nullptr || latch == nullptr ||
        !header->is_terminated() || !preheader->is_terminated() ||
        !latch->is_terminated()) {
        return false;
    }
    auto *preheader_term = preheader->terminator();
    if (!preheader_term->isa<BranchInst>() ||
        static_cast<BranchInst *>(preheader_term)->target_block() != header) {
        return false;
    }
    auto exit_edge = loop.exit_edges.front();
    if (exit_edge.first != header || exit_edge.second == nullptr ||
        exit_edge.second != loop.exit_blocks.front() ||
        loop.contains(exit_edge.second)) {
        return false;
    }
    auto *exit_block = exit_edge.second;
    auto exit_preds = block_predecessors(exit_block);
    if (exit_preds.size() != 1u || exit_preds.front() != header) {
        return false;
    }
    auto *header_term = header->terminator();
    if (!header_term->isa<ConditionalBranchInst>()) { return false; }
    auto *branch = static_cast<ConditionalBranchInst *>(header_term);
    auto *true_target = branch->true_block();
    auto *false_target = branch->false_block();
    auto true_inside = loop_contains_block(loop, true_target);
    auto false_inside = loop_contains_block(loop, false_target);
    if (true_inside == false_inside) { return false; }
    auto *body_entry = true_inside ? true_target : false_target;
    auto *exit_target = true_inside ? false_target : true_target;
    if (exit_target != exit_block || body_entry == header) {
        return false;
    }
    auto *latch_term = latch->terminator();
    if (!latch_term->isa<BranchInst>() ||
        static_cast<BranchInst *>(latch_term)->target_block() != header) {
        return false;
    }
    bool negated = false;
    auto *condition = strip_boolean_not(branch->condition(), negated);
    if (condition == nullptr || !condition->isa<ArithmeticInst>()) {
        return false;
    }
    auto *cmp = static_cast<ArithmeticInst *>(condition);
    if (cmp->parent_block() != header || cmp->operand_count() != 2u) {
        return false;
    }
    auto took_true = branch->true_block() == body_entry;
    auto continue_on_cmp_true = took_true ^ negated;
    // Find an induction phi compared by `cmp`.
    for (auto *inst : header->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(inst);
        auto *phi_type = phi->type();
        if (!is_supported_integer_type(phi_type)) { continue; }
        if (phi->incoming_count() != 2u) { continue; }
        Value *start = nullptr;
        Value *recurrence = nullptr;
        for (auto i = size_t{0u}; i < 2u; i++) {
            auto incoming = phi->incoming(i);
            if (incoming.block == preheader) {
                start = incoming.value;
            } else if (incoming.block == latch) {
                recurrence = incoming.value;
            }
        }
        if (start == nullptr || recurrence == nullptr) { continue; }
        if (!recurrence->isa<ArithmeticInst>()) { continue; }
        auto *add = static_cast<ArithmeticInst *>(recurrence);
        if (add->op() != ArithmeticOp::BINARY_ADD ||
            add->operand_count() != 2u || add->type() != phi_type) {
            continue;
        }
        Value *stride = nullptr;
        if (add->operand(0u) == phi) {
            stride = add->operand(1u);
        } else if (add->operand(1u) == phi) {
            stride = add->operand(0u);
        } else {
            continue;
        }
        if (!constant_is_small_int(stride, phi_type, 1u)) { continue; }
        Value *end = nullptr;
        auto lhs_is_phi = true;
        if (cmp->operand(0u) == phi &&
            cmp->operand(1u) != nullptr &&
            cmp->operand(1u)->type() == phi_type) {
            end = cmp->operand(1u);
            lhs_is_phi = true;
        } else if (cmp->operand(1u) == phi &&
                   cmp->operand(0u) != nullptr &&
                   cmp->operand(0u)->type() == phi_type) {
            end = cmp->operand(0u);
            lhs_is_phi = false;
        } else {
            continue;
        }
        auto is_strict_less = false;
        auto cmp_is_negated_less = false;
        if (lhs_is_phi) {
            if (cmp->op() == ArithmeticOp::BINARY_LESS) {
                is_strict_less = true;
                cmp_is_negated_less = false;
            } else if (cmp->op() == ArithmeticOp::BINARY_GREATER_EQUAL) {
                is_strict_less = true;
                cmp_is_negated_less = true;
            }
        } else {
            if (cmp->op() == ArithmeticOp::BINARY_GREATER) {
                is_strict_less = true;
                cmp_is_negated_less = false;
            } else if (cmp->op() == ArithmeticOp::BINARY_LESS_EQUAL) {
                is_strict_less = true;
                cmp_is_negated_less = true;
            }
        }
        if (!is_strict_less) { continue; }
        // Continue exactly when `i < end`.
        if ((continue_on_cmp_true ^ cmp_is_negated_less) != true) {
            continue;
        }
        if (!value_is_loop_invariant_at_preheader(
                end, loop, dom_tree, preheader) ||
            !value_is_loop_invariant_at_preheader(
                start, loop, dom_tree, preheader)) {
            continue;
        }
        shape.loop = loop;
        shape.preheader = preheader;
        shape.header = header;
        shape.body_entry = body_entry;
        shape.latch = latch;
        shape.exit_block = exit_block;
        shape.induction_phi = phi;
        shape.start = start;
        shape.end = end;
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Versioning clone resolver
// ---------------------------------------------------------------------------

class VersioningCloneResolver final : public InstructionCloneValueResolver {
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

class IdentityCloneResolver final : public InstructionCloneValueResolver {
public:
    [[nodiscard]] Value *resolve(const Value *value) noexcept override {
        return const_cast<Value *>(value);
    }
};

void clone_block_metadata(
    const BasicBlock *source, BasicBlock *destination) noexcept {
    for (auto *metadata : source->metadata_list()) {
        destination->metadata_list().push_front(metadata->clone());
    }
}

struct CandidateRead {
    ResourceReadInst *read{nullptr};
    Value *index{nullptr};
};

struct LoopVersioningLICMCache {
    luisa::optional<SCEVAnalysis> scev;
    luisa::optional<UniformityAnalysis> uniformity;
    void reset() noexcept {
        scev = luisa::nullopt;
        uniformity = luisa::nullopt;
    }
};

[[nodiscard]] bool try_version_loop(
    FunctionDefinition *definition, const NaturalLoop &loop,
    const luisa::vector<NaturalLoop> &all_loops,
    const DomTree &dom_tree,
    LoopVersioningLICMOptions options,
    LoopVersioningLICMInfo &info,
    LoopVersioningLICMCache &cache) noexcept {
    // Innermost canonical counted loop only.
    for (auto &&other : all_loops) {
        if (other.header != loop.header &&
            loop_contains_block(loop, other.header)) {
            return false;
        }
    }
    CountedLoopShape shape;
    if (!match_counted_loop(loop, dom_tree, shape)) { return false; }
    // Count loop body instructions.
    size_t loop_inst_count = 0u;
    luisa::vector<BasicBlock *> loop_blocks;
    loop_blocks.emplace_back(shape.header);
    for (auto *block : loop.body_blocks) {
        if (block == nullptr) { return false; }
        loop_blocks.emplace_back(block);
        loop_inst_count += block->instructions().count_size();
    }
    loop_inst_count += shape.header->instructions().count_size();
    if (loop_inst_count > options.max_versioned_body_insts) {
        return false;
    }
    if (!cache.scev.has_value()) {
        cache.scev.emplace();
        static_cast<void>(cache.scev->analyze(definition));
    }
    if (!cache.scev->is_current()) { return false; }
    auto &scev = *cache.scev;
    auto *induction = shape.induction_phi;
    auto *induction_type = induction->type();
    const SCEV *induction_scev = scev.get(
        static_cast<const Value *>(induction));

    ConvergenceRequirement requirement = ConvergenceRequirement::NONE;
    Value *buffer_handle = nullptr;
    auto saw_write = false;
    luisa::vector<CandidateRead> raw_reads;

    for (auto *block : loop_blocks) {
        if (block == nullptr || !block->is_terminated()) { return false; }
        for (auto *inst : block->instructions()) {
            if (inst == nullptr) { return false; }
            if (inst->is_terminator()) {
                if (!inst->isa<BranchInst>() &&
                    !inst->isa<ConditionalBranchInst>()) {
                    return false;
                }
                continue;
            }
            switch (inst->derived_instruction_tag()) {
                case DerivedInstructionTag::PHI:
                case DerivedInstructionTag::ARITHMETIC:
                case DerivedInstructionTag::CAST:
                case DerivedInstructionTag::GEP:
                    break;
                case DerivedInstructionTag::RESOURCE_READ: {
                    auto *read = static_cast<ResourceReadInst *>(inst);
                    if (read->op() == ResourceReadOp::BUFFER_READ &&
                        read->operand_count() == 2u) {
                        raw_reads.emplace_back(
                            CandidateRead{.read = read,
                                          .index = read->operand(1u)});
                    }
                    break;
                }
                case DerivedInstructionTag::RESOURCE_WRITE: {
                    auto *write = static_cast<ResourceWriteInst *>(inst);
                    if (write->op() != ResourceWriteOp::BUFFER_WRITE ||
                        write->operand_count() != 3u) {
                        return false;
                    }
                    auto *handle = write->operand(0u);
                    auto *index = write->operand(1u);
                    if (handle == nullptr || index == nullptr) {
                        return false;
                    }
                    if (buffer_handle == nullptr) {
                        buffer_handle = handle;
                    } else if (buffer_handle != handle) {
                        return false;
                    }
                    auto index_matches = index == induction;
                    if (!index_matches) {
                        auto *index_scev = scev.get(
                            static_cast<const Value *>(index));
                        index_matches = scev_matches_induction(
                            index_scev, induction_scev, shape.header,
                            induction_type);
                    }
                    if (!index_matches) { return false; }
                    saw_write = true;
                    break;
                }
                case DerivedInstructionTag::RESOURCE_QUERY: {
                    auto *query = static_cast<ResourceQueryInst *>(inst);
                    if (is_implicit_lod_sample_query(query->op())) {
                        return false;
                    }
                    break;
                }
                case DerivedInstructionTag::THREAD_GROUP: {
                    auto *thread_group = static_cast<ThreadGroupInst *>(inst);
                    switch (thread_group->op()) {
                        case ThreadGroupOp::SYNCHRONIZE_BLOCK:
                        case ThreadGroupOp::SPLIT_BARRIER_ARRIVE:
                        case ThreadGroupOp::SPLIT_BARRIER_WAIT:
                            raise_requirement(
                                requirement,
                                ConvergenceRequirement::WORKGROUP);
                            break;
                        case ThreadGroupOp::SET_MAX_NREG:
                            raise_requirement(
                                requirement,
                                ConvergenceRequirement::WORKGROUP);
                            break;
                        case ThreadGroupOp::PREFETCH_L2:
                            break;
                        case ThreadGroupOp::RASTER_QUAD_DDX:
                        case ThreadGroupOp::RASTER_QUAD_DDY:
                        case ThreadGroupOp::SHADER_EXECUTION_REORDER:
                            raise_requirement(
                                requirement,
                                ConvergenceRequirement::SUBGROUP);
                            break;
                        default:
                            if (is_warp_thread_group_op(thread_group->op())) {
                                raise_requirement(
                                    requirement,
                                    ConvergenceRequirement::SUBGROUP);
                            }
                            break;
                    }
                    break;
                }
                default:
                    // Store, atomic, call, alloca, print, assert, clock,
                    // ray-query, autodiff, coroutine, ... are rejected.
                    return false;
            }
        }
    }
    if (!saw_write || buffer_handle == nullptr) { return false; }
    // A nonempty loop enters its body once, but it need not take any
    // particular branch inside that body. Only hoist reads encountered before
    // the first conditional branch (the header itself is always executed).
    // The version check below also requires start < end, so zero-trip loops
    // never execute a hoisted read.
    luisa::unordered_set<const BasicBlock *> must_execute;
    must_execute.emplace(shape.header);
    for (auto *block = shape.body_entry;
         loop_contains_block(loop, block) && must_execute.emplace(block).second;) {
        auto *term = block->terminator();
        if (!term->isa<BranchInst>()) { break; }
        block = static_cast<BranchInst *>(term)->target_block();
    }
    // Filter candidate reads: same buffer, loop-invariant index, same integer
    // index type as the induction variable.
    luisa::vector<CandidateRead> candidates;
    for (auto &&candidate : raw_reads) {
        auto *read = candidate.read;
        auto *index = candidate.index;
        if (read == nullptr || index == nullptr ||
            !must_execute.contains(read->parent_block()) ||
            read->operand(0u) != buffer_handle ||
            index->type() != induction_type ||
            !is_supported_integer_type(index->type())) {
            continue;
        }
        if (!value_is_loop_invariant_at_preheader(
                index, loop, dom_tree, shape.preheader)) {
            continue;
        }
        candidates.emplace_back(candidate);
    }
    if (candidates.size() < options.min_hoistable_loads ||
        candidates.empty()) {
        return false;
    }
    // Convergence guard: requires all versioning inputs to be uniform at the
    // loop's required scope.
    if (requirement != ConvergenceRequirement::NONE) {
        if (!cache.uniformity.has_value()) {
            cache.uniformity.emplace();
            cache.uniformity->analyze(definition);
        }
        auto &uniformity = *cache.uniformity;
        auto scope = requirement == ConvergenceRequirement::WORKGROUP ?
                         UniformityScope::WORKGROUP :
                         UniformityScope::SUBGROUP;
        if (!uniformity.is_uniform(shape.start, scope) ||
            !uniformity.is_uniform(shape.end, scope)) {
            return false;
        }
        for (auto &&candidate : candidates) {
            if (!uniformity.is_uniform(candidate.index, scope)) {
                return false;
            }
        }
    }
    // Validate exit block PHIs: dedicated exit with a single incoming edge.
    for (auto *inst : shape.exit_block->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(inst);
        if (phi->incoming_count() != 1u ||
            phi->incoming(0u).block != shape.header) {
            return false;
        }
    }

    // Order loop blocks so that dominating blocks are cloned first using a DFS
    // preorder from the header that skips back edges into the header. Phis are
    // always cloned in a separate first pass, so sibling blocks never have
    // direct non-phi SSA dependencies on each other. This validation must run
    // before any IR mutation (creating version_preheader or hoisted reads).
    luisa::vector<BasicBlock *> ordered_blocks;
    {
        luisa::vector<BasicBlock *> worklist;
        luisa::unordered_map<BasicBlock *, bool> visited;
        worklist.emplace_back(shape.header);
        visited.emplace(shape.header, true);
        while (!worklist.empty()) {
            auto *block = worklist.back();
            worklist.pop_back();
            ordered_blocks.emplace_back(block);
            luisa::vector<BasicBlock *> successors;
            block->traverse_successors(false, [&](BasicBlock *succ) noexcept {
                if (succ != nullptr && succ != shape.header &&
                    loop_contains_block(loop, succ) &&
                    visited.find(succ) == visited.end()) {
                    successors.emplace_back(succ);
                }
            });
            for (auto it = successors.rbegin(); it != successors.rend(); ++it) {
                auto *succ = *it;
                if (visited.emplace(succ, true).second) {
                    worklist.emplace_back(succ);
                }
            }
        }
        if (ordered_blocks.size() != loop_blocks.size()) {
            return false;
        }
    }

    // -----------------------------------------------------------------------
    // Mutation
    // -----------------------------------------------------------------------
    auto *preheader = shape.preheader;
    auto *header = shape.header;
    auto *exit_block = shape.exit_block;
    auto *version_preheader = definition->create_basic_block();
    version_preheader->set_name("loop_version_preheader");

    XIRBuilder builder;
    builder.set_insertion_point(version_preheader);
    IdentityCloneResolver identity_resolver;
    luisa::unordered_map<const Value *, Value *> hoisted_reads;
    for (auto &&candidate : candidates) {
        auto *hoisted = candidate.read->clone_with_metadata(
            builder, identity_resolver);
        LUISA_ASSERT(hoisted != nullptr,
                     "Loop versioning failed to hoist a resource read.");
        hoisted_reads.emplace(candidate.read, hoisted);
    }

    VersioningCloneResolver resolver;
    resolver.map(preheader, version_preheader);
    for (auto &&[source, hoisted] : hoisted_reads) {
        resolver.map(source, hoisted);
    }
    luisa::vector<BasicBlock *> clone_blocks;
    clone_blocks.reserve(ordered_blocks.size());
    for (auto *block : ordered_blocks) {
        auto *clone = definition->create_basic_block();
        clone_block_metadata(block, clone);
        resolver.map(block, clone);
        clone_blocks.emplace_back(clone);
    }
    // Clone phis first across every block.
    luisa::vector<std::pair<PhiInst *, PhiInst *>> cloned_phis;
    for (auto i = size_t{0u}; i < ordered_blocks.size(); i++) {
        auto *source_block = ordered_blocks[i];
        auto *clone_block = clone_blocks[i];
        XIRBuilder block_builder;
        block_builder.set_insertion_point(clone_block);
        for (auto *inst : source_block->instructions()) {
            if (!inst->isa<PhiInst>()) { break; }
            auto *phi = static_cast<PhiInst *>(inst);
            auto *clone_phi = block_builder.phi(phi->type());
            for (auto *metadata : phi->metadata_list()) {
                clone_phi->metadata_list().push_front(metadata->clone());
            }
            resolver.map(phi, clone_phi);
            cloned_phis.emplace_back(phi, clone_phi);
        }
    }
    // Clone non-phi instructions.
    for (auto i = size_t{0u}; i < ordered_blocks.size(); i++) {
        auto *source_block = ordered_blocks[i];
        auto *clone_block = clone_blocks[i];
        builder.set_insertion_point(clone_block);
        for (auto *inst : source_block->instructions()) {
            if (inst->isa<PhiInst>()) { continue; }
            if (hoisted_reads.find(inst) != hoisted_reads.end()) {
                // The cloned read is replaced by the hoisted value.
                continue;
            }
            auto *cloned = inst->clone_with_metadata(builder, resolver);
            LUISA_ASSERT(cloned != nullptr,
                         "Loop versioning failed to clone an instruction.");
            resolver.map(inst, cloned);
        }
    }
    // Fill cloned phi incomings now that all values have been mapped.
    for (auto &&[source_phi, clone_phi] : cloned_phis) {
        for (auto k = size_t{0u}; k < source_phi->incoming_count(); k++) {
            auto incoming = source_phi->incoming(k);
            auto *resolved_value = resolver.resolve(incoming.value);
            auto *resolved_block = resolver.resolve(incoming.block);
            LUISA_ASSERT(resolved_block != nullptr &&
                             resolved_block->isa<BasicBlock>(),
                         "Loop versioning resolved an invalid PHI block.");
            clone_phi->add_incoming(
                resolved_value,
                static_cast<BasicBlock *>(resolved_block));
        }
    }
    auto *cloned_header = static_cast<BasicBlock *>(
        resolver.resolve(header));
    LUISA_ASSERT(cloned_header != nullptr,
                 "Loop versioning failed to map the cloned header.");
    // Terminate the versioned preheader after the hoisted reads.
    builder.set_insertion_point(version_preheader);
    static_cast<void>(builder.br(cloned_header));

    // Merge live-out values in the dedicated exit block.
    luisa::unordered_map<const Value *, PhiInst *> merged_exit_phis;
    for (auto *inst : exit_block->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        auto *phi = static_cast<PhiInst *>(inst);
        auto incoming = phi->incoming(0u);
        auto *cloned_value = resolver.resolve(incoming.value);
        phi->add_incoming(cloned_value, cloned_header);
        if (incoming.value != nullptr) {
            merged_exit_phis.emplace(incoming.value, phi);
        }
    }
    XIRBuilder phi_builder;
    phi_builder.set_insertion_point(exit_block->instructions().head_sentinel());
    for (auto *block : loop_blocks) {
        for (auto *inst : block->instructions()) {
            if (inst == nullptr || inst->type() == nullptr ||
                inst->use_list().empty()) {
                continue;
            }
            luisa::vector<Use *> outside_uses;
            for (auto *use : inst->use_list()) {
                auto *user = use == nullptr ? nullptr : use->user();
                if (user == nullptr || !user->isa<Instruction>()) {
                    continue; // Non-instruction users cannot carry values.
                }
                auto *user_inst = static_cast<Instruction *>(user);
                auto *user_block = user_inst->parent_block();
                if (user_block != nullptr &&
                    loop_contains_block(loop, user_block)) {
                    continue;
                }
                if (user_inst->isa<PhiInst>() &&
                    user_block == exit_block) {
                    continue;
                }
                outside_uses.emplace_back(use);
            }
            if (outside_uses.empty()) { continue; }
            PhiInst *merged = nullptr;
            if (auto iter = merged_exit_phis.find(inst);
                iter != merged_exit_phis.end()) {
                merged = iter->second;
            } else {
                auto *cloned_value = resolver.resolve(inst);
                merged = phi_builder.phi(inst->type());
                merged->add_incoming(inst, header);
                merged->add_incoming(cloned_value, cloned_header);
                merged_exit_phis.emplace(inst, merged);
            }
            for (auto *use : outside_uses) {
                User::set_operand_use_value(use, merged);
            }
        }
    }

    // Insert the runtime disjointness check and dispatch in the preheader.
    auto *preheader_term = preheader->terminator();
    builder.set_insertion_point(preheader_term->prev());
    auto *active = builder.call(
        Type::of<bool>(), ArithmeticOp::BINARY_LESS,
        {shape.start, shape.end});
    Value *no_alias = nullptr;
    for (auto &&candidate : candidates) {
        auto *less = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS,
            {candidate.index, shape.start});
        auto *greater_equal = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_GREATER_EQUAL,
            {candidate.index, shape.end});
        auto *outside = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_BIT_OR,
            {less, greater_equal});
        if (no_alias == nullptr) {
            no_alias = outside;
        } else {
            no_alias = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_BIT_AND,
                {no_alias, outside});
        }
    }
    auto *use_versioned = builder.call(
        Type::of<bool>(), ArithmeticOp::BINARY_BIT_AND,
        {no_alias, active});
    static_cast<void>(preheader_term->remove_self());
    builder.set_insertion_point(preheader);
    static_cast<void>(builder.cond_br(use_versioned,
                                      version_preheader, header));
    info.hoisted_load_count += candidates.size();
    info.versioned_loop_count++;
    return true;
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

void run_on_definition(
    FunctionDefinition *definition,
    const LoopVersioningLICMOptions &options,
    LoopVersioningLICMInfo &info) noexcept {
    if (definition == nullptr) { return; }
    if (contains_structured_control_flow(definition)) {
        LUISA_WARNING_WITH_LOCATION(
            "Loop versioning LICM rejected structured CFG; run "
            "destructure_cfg first. IR was left unchanged.");
        return;
    }
    if (contains_coro_ops(definition)) {
        LUISA_WARNING_WITH_LOCATION(
            "Loop versioning LICM rejected coroutine control flow; IR was "
            "left unchanged.");
        return;
    }
    if (!function_may_have_loops(definition)) { return; }
    LoopVersioningLICMCache cache;
    luisa::vector<BasicBlock *> attempted_headers;
    auto was_attempted = [&](BasicBlock *header) noexcept {
        for (auto *candidate : attempted_headers) {
            if (candidate == header) { return true; }
        }
        return false;
    };
    for (auto iteration = 0u; iteration < 64u; iteration++) {
        auto dom_tree = compute_dom_tree(definition);
        auto loops = discover_natural_loops(definition, dom_tree);
        if (loops.empty()) { break; }
        auto transformed = false;
        for (auto &&loop : loops) {
            if (loop.header == nullptr ||
                was_attempted(loop.header)) {
                continue;
            }
            attempted_headers.emplace_back(loop.header);
            if (try_version_loop(definition, loop, loops, dom_tree,
                                 options, info, cache)) {
                transformed = true;
                break;
            }
        }
        if (!transformed) { break; }
        cache.reset();
    }
}

[[nodiscard]] bool preflight_module(Module *module) noexcept {
    if (module == nullptr) { return true; }
    for (auto *function : module->function_list()) {
        auto *definition = function == nullptr ? nullptr : function->definition();
        if (definition == nullptr) { continue; }
        if (contains_structured_control_flow(definition)) {
            LUISA_WARNING_WITH_LOCATION(
                "Loop versioning LICM rejected a module containing structured "
                "CFG; the entire module was left unchanged.");
            return false;
        }
        if (contains_coro_ops(definition)) {
            LUISA_WARNING_WITH_LOCATION(
                "Loop versioning LICM rejected a module containing coroutine "
                "control flow; the entire module was left unchanged.");
            return false;
        }
    }
    return true;
}

}// namespace loop_versioning_licm_detail

LoopVersioningLICMInfo loop_versioning_licm_pass_run_on_function(
    Function *function, LoopVersioningLICMOptions options,
    PassReport *report) noexcept {
    LoopVersioningLICMInfo info;
    loop_versioning_licm_detail::run_on_definition(
        function == nullptr ? nullptr : function->definition(),
        options, info);
    if (report != nullptr) {
        report->set("versioned_loop", info.versioned_loop_count);
        report->set("hoisted_load", info.hoisted_load_count);
    }
    return info;
}

LoopVersioningLICMInfo loop_versioning_licm_pass_run_on_module(
    Module *module, LoopVersioningLICMOptions options,
    PassReport *report) noexcept {
    LoopVersioningLICMInfo info;
    if (loop_versioning_licm_detail::preflight_module(module) &&
        module != nullptr) {
        for (auto *function : module->function_list()) {
            loop_versioning_licm_detail::run_on_definition(
                function == nullptr ? nullptr : function->definition(),
                options, info);
        }
    }
    if (report != nullptr) {
        report->set("versioned_loop", info.versioned_loop_count);
        report->set("hoisted_load", info.hoisted_load_count);
    }
    return info;
}

}// namespace luisa::compute::xir
