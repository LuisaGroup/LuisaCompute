#include <luisa/xir/passes/vector_combine.h>

#include <algorithm>

#include <luisa/ast/type_registry.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/pass_pipeline.h>

#include "helpers.h"
#include "transform_cost.h"

namespace luisa::compute::xir::detail::vector_combine_detail {

namespace {

constexpr uint32_t kMaxFixedPointIterations = 8u;

struct Context {
    const VectorCombineOptions &options;
    TransformCostEstimator cost;
    VectorCombineInfo &info;
    XIRBuilder builder;
    Module *module{nullptr};
    luisa::vector<ManagedPtr<Instruction>> removed_storage;

    Context(const VectorCombineOptions &opts, VectorCombineInfo &i) noexcept
        : options{opts}, cost{opts.target_policy}, info{i} {}

    [[nodiscard]] bool erase_now(Instruction *inst) noexcept {
        if (inst == nullptr || !inst->is_linked()) { return false; }
        if (!inst->use_list().empty()) { return false; }
        if (!get_memory_info(inst).is_removable_if_unused()) { return false; }
        auto removed = inst->remove_self();
        if (removed != nullptr) {
            removed_storage.emplace_back(std::move(removed));
        }
        return true;
    }

    [[nodiscard]] bool erase_if_dead_unannotated(Instruction *inst) noexcept {
        if (inst == nullptr || !inst->is_linked()) { return false; }
        if (!inst->metadata_list().empty()) { return false; }
        return erase_now(inst);
    }
};

void clone_metadata(const Instruction *from, Instruction *to) noexcept {
    if (from == nullptr || to == nullptr) { return; }
    for (auto *metadata : from->metadata_list()) {
        if (metadata != nullptr) {
            to->metadata_list().push_front(metadata->clone());
        }
    }
}

[[nodiscard]] bool decode_index(const Value *value, uint64_t &out) noexcept {
    return value != nullptr &&
           try_decode_constant_nonnegative_integer(value, out);
}

[[nodiscard]] const Type *vector_element(const Type *type) noexcept {
    return type != nullptr && type->is_vector() ? type->element() : nullptr;
}

// Pure, total, lane-wise arithmetic operations. Cross-lane operations
// (ALL/ANY/DOT/LENGTH*/NORMALIZE/FACEFORWARD/REFLECT/REDUCE_*/OUTER_PRODUCT),
// matrices, aggregate ops, and potentially trapping DIV/MOD are excluded.
[[nodiscard]] bool is_lane_wise_pure_op(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::UNARY_MINUS:
        case ArithmeticOp::UNARY_BIT_NOT:
        case ArithmeticOp::BINARY_ADD:
        case ArithmeticOp::BINARY_SUB:
        case ArithmeticOp::BINARY_MUL:
        case ArithmeticOp::BINARY_BIT_AND:
        case ArithmeticOp::BINARY_BIT_OR:
        case ArithmeticOp::BINARY_BIT_XOR:
        case ArithmeticOp::BINARY_SHIFT_LEFT:
        case ArithmeticOp::BINARY_SHIFT_RIGHT:
        case ArithmeticOp::BINARY_ROTATE_LEFT:
        case ArithmeticOp::BINARY_ROTATE_RIGHT:
        case ArithmeticOp::BINARY_LESS:
        case ArithmeticOp::BINARY_GREATER:
        case ArithmeticOp::BINARY_LESS_EQUAL:
        case ArithmeticOp::BINARY_GREATER_EQUAL:
        case ArithmeticOp::BINARY_EQUAL:
        case ArithmeticOp::BINARY_NOT_EQUAL:
        case ArithmeticOp::SELECT:
        case ArithmeticOp::CLAMP:
        case ArithmeticOp::SATURATE:
        case ArithmeticOp::LERP:
        case ArithmeticOp::SMOOTHSTEP:
        case ArithmeticOp::STEP:
        case ArithmeticOp::ABS:
        case ArithmeticOp::MIN:
        case ArithmeticOp::MAX:
        case ArithmeticOp::CLZ:
        case ArithmeticOp::CTZ:
        case ArithmeticOp::POPCOUNT:
        case ArithmeticOp::REVERSE:
        case ArithmeticOp::ISINF:
        case ArithmeticOp::ISNAN:
        case ArithmeticOp::ACOS:
        case ArithmeticOp::ACOSH:
        case ArithmeticOp::ASIN:
        case ArithmeticOp::ASINH:
        case ArithmeticOp::ATAN:
        case ArithmeticOp::ATAN2:
        case ArithmeticOp::ATANH:
        case ArithmeticOp::COS:
        case ArithmeticOp::COSH:
        case ArithmeticOp::SIN:
        case ArithmeticOp::SINH:
        case ArithmeticOp::TAN:
        case ArithmeticOp::TANH:
        case ArithmeticOp::EXP:
        case ArithmeticOp::EXP2:
        case ArithmeticOp::EXP10:
        case ArithmeticOp::LOG:
        case ArithmeticOp::LOG2:
        case ArithmeticOp::LOG10:
        case ArithmeticOp::POW:
        case ArithmeticOp::POW_INT:
        case ArithmeticOp::SQRT:
        case ArithmeticOp::RSQRT:
        case ArithmeticOp::CEIL:
        case ArithmeticOp::FLOOR:
        case ArithmeticOp::FRACT:
        case ArithmeticOp::TRUNC:
        case ArithmeticOp::ROUND:
        case ArithmeticOp::RINT:
        case ArithmeticOp::ERF:
        case ArithmeticOp::ERFC:
        case ArithmeticOp::EXPM1:
        // CUDA-only cyclic trig: pure, total, lane-wise (SINCOS_2PI excluded:
        // its scalar -> float2 result shape is not lane-wise).
        case ArithmeticOp::SIN_2PI:
        case ArithmeticOp::COS_2PI:
        case ArithmeticOp::LDEXP:
        case ArithmeticOp::FMA:
        case ArithmeticOp::COPYSIGN:
            return true;
        default:
            return false;
    }
}

// Binary lane-wise operations that are safe to evaluate on all lanes before a
// shuffle (`shuffle(op(a, b), m)` reordering).
[[nodiscard]] bool is_shuffleable_binary_op(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_ADD:
        case ArithmeticOp::BINARY_SUB:
        case ArithmeticOp::BINARY_MUL:
        case ArithmeticOp::BINARY_BIT_AND:
        case ArithmeticOp::BINARY_BIT_OR:
        case ArithmeticOp::BINARY_BIT_XOR:
        case ArithmeticOp::BINARY_ROTATE_LEFT:
        case ArithmeticOp::BINARY_ROTATE_RIGHT:
        case ArithmeticOp::BINARY_LESS:
        case ArithmeticOp::BINARY_GREATER:
        case ArithmeticOp::BINARY_LESS_EQUAL:
        case ArithmeticOp::BINARY_GREATER_EQUAL:
        case ArithmeticOp::BINARY_EQUAL:
        case ArithmeticOp::BINARY_NOT_EQUAL:
        case ArithmeticOp::MIN:
        case ArithmeticOp::MAX:
        case ArithmeticOp::ATAN2:
        case ArithmeticOp::POW:
        case ArithmeticOp::COPYSIGN:
            return true;
        default:
            return false;
    }
}

// Matches the verifier's scalar-broadcast operand positions (`same_or_element`
// or scalar bool condition) when recombining scalar ops into a vector op.
[[nodiscard]] bool op_allows_scalar_broadcast(
    ArithmeticOp op, size_t operand_index,
    const Type *result_element_type, const Type *scalar_type) noexcept {
    if (scalar_type == nullptr) { return false; }
    switch (op) {
        case ArithmeticOp::SELECT:
            return operand_index == 2u && scalar_type->is_bool();
        case ArithmeticOp::LERP:
            return operand_index == 2u && scalar_type == result_element_type;
        case ArithmeticOp::SMOOTHSTEP:
            return (operand_index == 0u || operand_index == 1u) &&
                   scalar_type == result_element_type;
        case ArithmeticOp::STEP:
            return operand_index == 0u && scalar_type == result_element_type;
        case ArithmeticOp::POW_INT:
        case ArithmeticOp::LDEXP:
            return operand_index == 1u &&
                   (scalar_type->is_int() || scalar_type->is_uint());
        default:
            return false;
    }
}

// Collects constant shuffle indices `SHUFFLE(vec, idx0, ..., idx_{L-1})`.
[[nodiscard]] bool collect_shuffle_mask(
    ArithmeticInst *shuffle, luisa::vector<uint64_t> &mask) noexcept {
    if (shuffle == nullptr || !shuffle->is_linked() ||
        shuffle->op() != ArithmeticOp::SHUFFLE ||
        shuffle->type() == nullptr || !shuffle->type()->is_vector()) {
        return false;
    }
    auto dim = shuffle->type()->dimension();
    if (shuffle->operand_count() != dim + 1u) { return false; }
    mask.clear();
    mask.reserve(dim);
    for (uint32_t i = 0u; i < dim; ++i) {
        uint64_t index = 0u;
        if (!decode_index(shuffle->operand(1u + i), index)) {
            return false;
        }
        mask.emplace_back(index);
    }
    return true;
}

[[nodiscard]] bool has_static_local_pointer_path(Value *pointer) noexcept {
    while (pointer != nullptr && pointer->isa<Instruction>()) {
        auto *inst = static_cast<Instruction *>(pointer);
        if (inst->isa<AllocaInst>()) {
            return static_cast<AllocaInst *>(inst)->is_local();
        }
        if (!inst->isa<GEPInst>()) { return false; }
        auto *gep = static_cast<GEPInst *>(inst);
        for (auto *index_use : gep->index_uses()) {
            uint64_t index = 0u;
            if (!decode_index(index_use->value(), index)) {
                return false;
            }
        }
        pointer = gep->base();
    }
    return false;
}

// ---------------------------------------------------------------------------
// EXTRACT simplifications
// ---------------------------------------------------------------------------

[[nodiscard]] bool try_extract_fold(
    Context &ctx, ArithmeticInst *extract) noexcept {
    if (extract == nullptr || !extract->is_linked() ||
        extract->op() != ArithmeticOp::EXTRACT ||
        extract->operand_count() != 2u) {
        return false;
    }
    uint64_t lane = 0u;
    if (!decode_index(extract->operand(1), lane)) { return false; }
    auto *source = extract->operand(0);
    if (source == nullptr || !source->isa<ArithmeticInst>()) { return false; }
    auto *src = static_cast<ArithmeticInst *>(source);
    if (!src->is_linked() || src->type() == nullptr ||
        !src->type()->is_vector()) {
        return false;
    }
    auto dim = src->type()->dimension();
    if (lane >= dim || extract->type() != src->type()->element()) {
        return false;
    }

    // EXTRACT(AGGREGATE(e0, ..., e_{L-1}), const_k) -> e_k
    if (src->op() == ArithmeticOp::AGGREGATE) {
        if (src->operand_count() != dim || !extract->metadata_list().empty()) {
            return false;
        }
        auto *value = src->operand(lane);
        if (value == nullptr || value->type() != extract->type()) {
            return false;
        }
        extract->replace_all_uses_with(value);
        ctx.erase_now(extract);
        ctx.erase_if_dead_unannotated(src);
        ctx.info.simplified_shuffle_count += 1u;
        return true;
    }

    // EXTRACT(INSERT(base, val, const_j), const_k)
    if (src->op() == ArithmeticOp::INSERT && src->operand_count() == 3u) {
        uint64_t inserted_lane = 0u;
        if (!decode_index(src->operand(2), inserted_lane) ||
            inserted_lane >= dim) {
            return false;
        }
        if (inserted_lane == lane) {
            if (!extract->metadata_list().empty()) { return false; }
            auto *value = src->operand(1);
            if (value == nullptr || value->type() != extract->type()) {
                return false;
            }
            extract->replace_all_uses_with(value);
            ctx.erase_now(extract);
            ctx.erase_if_dead_unannotated(src);
            ctx.info.simplified_shuffle_count += 1u;
            return true;
        }
        // Lane not overwritten: read the original base in place, preserving
        // any metadata attached to the extract.
        extract->set_operand(0, src->operand(0));
        ctx.erase_if_dead_unannotated(src);
        ctx.info.simplified_shuffle_count += 1u;
        return true;
    }

    // EXTRACT(SHUFFLE(v, mask...), const_k) -> EXTRACT(v, mask[k])
    if (src->op() == ArithmeticOp::SHUFFLE &&
        src->operand_count() == dim + 1u) {
        auto *base = src->operand(0);
        auto *mask_operand = src->operand(1u + lane);
        if (base == nullptr || mask_operand == nullptr ||
            base->type() == nullptr || !base->type()->is_vector() ||
            base->type()->element() != extract->type()) {
            return false;
        }
        extract->set_operand(0, base);
        extract->set_operand(1, mask_operand);
        ctx.erase_if_dead_unannotated(src);
        ctx.info.simplified_shuffle_count += 1u;
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Dead-lane scalarization
// ---------------------------------------------------------------------------

struct LaneExtractUse {
    uint64_t lane{0u};
    ArithmeticInst *extract{nullptr};
};

[[nodiscard]] bool try_dead_lane_scalarize(
    Context &ctx, ArithmeticInst *extract) noexcept {
    if (extract == nullptr || !extract->is_linked() ||
        extract->op() != ArithmeticOp::EXTRACT ||
        extract->operand_count() != 2u) {
        return false;
    }
    uint64_t first_lane = 0u;
    if (!decode_index(extract->operand(1), first_lane)) { return false; }
    auto *source = extract->operand(0);
    if (source == nullptr || !source->isa<ArithmeticInst>()) { return false; }
    auto *vector_op = static_cast<ArithmeticInst *>(source);
    if (!vector_op->is_linked() || vector_op->type() == nullptr ||
        !vector_op->type()->is_vector() ||
        !is_lane_wise_pure_op(vector_op->op())) {
        return false;
    }
    auto lanes = vector_op->type()->dimension();
    if (lanes < 2u || lanes > 4u) { return false; }
    auto *element = vector_op->type()->element();
    if (element == nullptr || !element->is_scalar() ||
        extract->type() != element) {
        return false;
    }
    if (vector_op->operand_count() == 0u || vector_op->operand_count() > 3u) {
        return false;
    }

    uint32_t vector_operand_count = 0u;
    for (uint32_t p = 0u; p < vector_op->operand_count(); ++p) {
        auto *operand = vector_op->operand(p);
        if (operand == nullptr || operand->type() == nullptr) { return false; }
        if (operand->type()->is_vector()) {
            if (operand->type()->dimension() != lanes) { return false; }
            ++vector_operand_count;
        } else if (!operand->type()->is_scalar()) {
            return false;
        }
    }

    luisa::vector<LaneExtractUse> uses;
    luisa::vector<uint64_t> distinct_lanes;
    luisa::vector<Value *> distinct_index_values;
    for (auto *use : vector_op->use_list()) {
        auto *user = use == nullptr ? nullptr : use->user();
        if (user == nullptr || !user->isa<ArithmeticInst>()) { return false; }
        auto *u = static_cast<ArithmeticInst *>(user);
        if (!u->is_linked() || u->op() != ArithmeticOp::EXTRACT ||
            u->operand_count() != 2u || u->operand(0) != vector_op ||
            u->type() != element) {
            return false;
        }
        uint64_t lane = 0u;
        if (!decode_index(u->operand(1), lane) || lane >= lanes) {
            return false;
        }
        bool seen = false;
        for (auto known : distinct_lanes) {
            if (known == lane) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            distinct_lanes.emplace_back(lane);
            distinct_index_values.emplace_back(u->operand(1));
        }
        uses.emplace_back(LaneExtractUse{.lane = lane, .extract = u});
    }
    if (uses.empty() || distinct_lanes.size() >= lanes) { return false; }

    auto vector_op_annotated = !vector_op->metadata_list().empty();
    auto any_extract_annotated = false;
    for (auto &u : uses) {
        if (!u.extract->metadata_list().empty()) {
            any_extract_annotated = true;
            break;
        }
    }
    // Metadata can only be preserved on a 1-to-1 replacement.
    if ((vector_op_annotated || any_extract_annotated) && uses.size() != 1u) {
        return false;
    }

    if (distinct_lanes.size() > 1u) {
        // On SIMT GPUs a 32/64-bit vector ALU op is scalarized lane by lane,
        // so computing only the extracted subset (with zero-cost register
        // extracts) is profitable whenever at least one lane is dead. Packed
        // 16-bit ops and SIMD targets (prefer_vector_fp32_alu) need an
        // explicit cost win instead.
        auto gpu_scalarized_subset =
            !ctx.options.target_policy.prefer_vector_fp32_alu &&
            element->size() >= 4u;
        if (!gpu_scalarized_subset) {
            auto old_cost =
                ctx.cost.vector_op_cost(vector_op->op(), element, lanes) +
                static_cast<uint32_t>(distinct_lanes.size()) *
                    ctx.cost.extract_cost(1u);
            auto new_cost =
                static_cast<uint32_t>(distinct_lanes.size()) *
                (ctx.cost.scalar_op_cost(vector_op->op(), element) +
                 vector_operand_count * ctx.cost.extract_cost(1u));
            if (new_cost >= old_cost) { return false; }
        }
    }

    ctx.builder.set_insertion_point(vector_op);
    luisa::vector<Value *> lane_results;
    lane_results.reserve(distinct_lanes.size());
    for (auto i = 0u; i < distinct_lanes.size(); ++i) {
        auto *index_value = distinct_index_values[i];
        luisa::vector<Value *> scalar_operands;
        scalar_operands.reserve(vector_op->operand_count());
        for (uint32_t p = 0u; p < vector_op->operand_count(); ++p) {
            auto *operand = vector_op->operand(p);
            if (operand->type()->is_vector()) {
                auto *lane_extract = ctx.builder.call(
                    operand->type()->element(), ArithmeticOp::EXTRACT,
                    {operand, index_value});
                scalar_operands.emplace_back(lane_extract);
            } else {
                scalar_operands.emplace_back(operand);
            }
        }
        auto *scalar_op = ctx.builder.call(
            element, vector_op->op(), scalar_operands);
        if (uses.size() == 1u && distinct_lanes.size() == 1u) {
            clone_metadata(vector_op, scalar_op);
            clone_metadata(uses.front().extract, scalar_op);
        }
        lane_results.emplace_back(scalar_op);
    }

    for (auto &u : uses) {
        Value *replacement = nullptr;
        for (auto i = 0u; i < distinct_lanes.size(); ++i) {
            if (distinct_lanes[i] == u.lane) {
                replacement = lane_results[i];
                break;
            }
        }
        if (replacement == nullptr) { return false; }
        u.extract->replace_all_uses_with(replacement);
        ctx.erase_now(u.extract);
    }
    ctx.erase_now(vector_op);
    ctx.info.dead_lane_scalarized_count += 1u;
    return true;
}

// ---------------------------------------------------------------------------
// Extract-binop AGGREGATE / INSERT recombination
// ---------------------------------------------------------------------------

[[nodiscard]] bool collect_insert_chain_lanes(
    ArithmeticInst *root, const Type *result_type,
    luisa::vector<Value *> &lanes_out,
    luisa::vector<Instruction *> &insert_chain) noexcept {
    auto lanes = result_type->dimension();
    if (lanes < 2u || lanes > 4u) { return false; }
    lanes_out.clear();
    for (uint32_t i = 0u; i < lanes; ++i) {
        lanes_out.emplace_back(nullptr);
    }
    uint32_t filled = 0u;
    auto full = (1u << lanes) - 1u;
    Value *cursor = root;
    size_t steps = 0u;
    while (cursor != nullptr && cursor->isa<ArithmeticInst>() && steps < 8u) {
        auto *insert = static_cast<ArithmeticInst *>(cursor);
        if (!insert->is_linked() || insert->op() != ArithmeticOp::INSERT ||
            insert->type() != result_type || insert->operand_count() != 3u) {
            break;
        }
        uint64_t lane = 0u;
        if (!decode_index(insert->operand(2), lane) || lane >= lanes) {
            break;
        }
        ++steps;
        if ((filled & (1u << lane)) == 0u) {
            filled |= (1u << lane);
            lanes_out[lane] = insert->operand(1);
        }
        insert_chain.emplace_back(insert);
        if (filled == full) { return true; }
        cursor = insert->operand(0);
    }
    return false;
}

[[nodiscard]] bool try_recombine_vector_op(
    Context &ctx, ArithmeticInst *root, bool is_insert) noexcept {
    if (root == nullptr || !root->is_linked()) { return false; }
    auto *root_type = root->type();
    if (root_type == nullptr || !root_type->is_vector()) { return false; }
    auto lanes = root_type->dimension();
    if (lanes < 2u || lanes > 4u) { return false; }
    auto *element = root_type->element();
    if (element == nullptr || !element->is_scalar()) { return false; }

    luisa::vector<Value *> lane_values;
    luisa::vector<Instruction *> insert_chain;
    if (is_insert) {
        if (root->op() != ArithmeticOp::INSERT ||
            root->operand_count() != 3u) {
            return false;
        }
        if (!collect_insert_chain_lanes(root, root_type, lane_values,
                                        insert_chain)) {
            return false;
        }
    } else {
        if (root->op() != ArithmeticOp::AGGREGATE ||
            root->operand_count() != lanes) {
            return false;
        }
        lane_values.reserve(lanes);
        for (uint32_t i = 0u; i < lanes; ++i) {
            auto *value = root->operand(i);
            if (value == nullptr) { return false; }
            lane_values.emplace_back(value);
        }
    }

    auto *first_value = lane_values[0];
    if (first_value == nullptr || !first_value->isa<ArithmeticInst>()) {
        return false;
    }
    auto *first_op = static_cast<ArithmeticInst *>(first_value);
    if (!first_op->is_linked() || !is_lane_wise_pure_op(first_op->op())) {
        return false;
    }
    auto op = first_op->op();
    auto arity = first_op->operand_count();
    if (arity == 0u || arity > 3u || first_op->type() != element) {
        return false;
    }
    luisa::vector<ArithmeticInst *> lane_ops;
    lane_ops.reserve(lanes);
    for (uint32_t i = 0u; i < lanes; ++i) {
        auto *value = lane_values[i];
        if (value == nullptr || !value->isa<ArithmeticInst>()) { return false; }
        auto *lane_op = static_cast<ArithmeticInst *>(value);
        if (!lane_op->is_linked() || lane_op->op() != op ||
            lane_op->type() != element ||
            lane_op->operand_count() != arity) {
            return false;
        }
        lane_ops.emplace_back(lane_op);
    }

    struct PositionMatch {
        const Type *scalar_type{nullptr};
        Value *vector_value{nullptr};
        Value *scalar_value{nullptr};
        bool is_vector{false};
        bool direct_scalar{false};
        bool needs_splat{false};
    };
    luisa::vector<PositionMatch> positions;
    positions.reserve(arity);
    luisa::vector<ArithmeticInst *> matched_extracts;
    auto has_vector_input = false;
    for (uint32_t p = 0u; p < arity; ++p) {
        auto *first_operand = lane_ops[0]->operand(p);
        if (first_operand == nullptr || first_operand->type() == nullptr ||
            !first_operand->type()->is_scalar()) {
            return false;
        }
        auto *operand_type = first_operand->type();
        PositionMatch match;
        match.scalar_type = operand_type;

        // Try extracting lane i from the same vector for every lane.
        {
            Value *vector_value = nullptr;
            auto matches = true;
            luisa::vector<ArithmeticInst *> position_extracts;
            position_extracts.reserve(lanes);
            for (uint32_t i = 0u; i < lanes; ++i) {
                auto *operand = lane_ops[i]->operand(p);
                if (operand == nullptr || !operand->isa<ArithmeticInst>()) {
                    matches = false;
                    break;
                }
                auto *lane_extract = static_cast<ArithmeticInst *>(operand);
                if (!lane_extract->is_linked() ||
                    lane_extract->op() != ArithmeticOp::EXTRACT ||
                    lane_extract->operand_count() != 2u ||
                    lane_extract->type() != operand_type) {
                    matches = false;
                    break;
                }
                auto *src = lane_extract->operand(0);
                if (src == nullptr || src->type() == nullptr ||
                    !src->type()->is_vector() ||
                    src->type()->dimension() != lanes ||
                    src->type()->element() != operand_type) {
                    matches = false;
                    break;
                }
                uint64_t lane_index = 0u;
                if (!decode_index(lane_extract->operand(1), lane_index) ||
                    lane_index != i) {
                    matches = false;
                    break;
                }
                if (i == 0u) {
                    vector_value = src;
                } else if (src != vector_value) {
                    matches = false;
                    break;
                }
                position_extracts.emplace_back(lane_extract);
            }
            if (matches && vector_value != nullptr) {
                match.is_vector = true;
                match.vector_value = vector_value;
                has_vector_input = true;
                for (auto *extract : position_extracts) {
                    matched_extracts.emplace_back(extract);
                }
                positions.emplace_back(match);
                continue;
            }
        }

        // Otherwise every lane must use the same scalar splat operand.
        {
            auto *scalar_value = lane_ops[0]->operand(p);
            auto matches = scalar_value != nullptr &&
                           scalar_value->type() == operand_type;
            if (matches) {
                for (uint32_t i = 1u; i < lanes; ++i) {
                    if (lane_ops[i]->operand(p) != scalar_value) {
                        matches = false;
                        break;
                    }
                }
            }
            if (!matches) { return false; }
            match.is_vector = false;
            match.scalar_value = scalar_value;
            match.direct_scalar = op_allows_scalar_broadcast(
                op, p, element, operand_type);
            match.needs_splat = !match.direct_scalar;
            if (match.needs_splat &&
                !ctx.cost.is_legal_vector_type(operand_type, lanes)) {
                return false;
            }
            positions.emplace_back(match);
        }
    }
    if (!has_vector_input) { return false; }

    uint32_t vector_position_count = 0u;
    uint32_t splat_count = 0u;
    for (auto &position : positions) {
        if (position.is_vector) { ++vector_position_count; }
        if (position.needs_splat) { ++splat_count; }
    }
    auto old_cost =
        lanes * ctx.cost.scalar_op_cost(op, element) +
        vector_position_count * lanes * ctx.cost.extract_cost(1u);
    old_cost += is_insert
                    ? static_cast<uint32_t>(insert_chain.size()) *
                          ctx.cost.insert_cost(1u)
                    : ctx.cost.extract_cost(1u);
    auto new_cost =
        ctx.cost.vector_op_cost(op, element, lanes) +
        splat_count * ctx.cost.insert_cost(1u);
    if (new_cost >= old_cost) { return false; }

    ctx.builder.set_insertion_point(root);
    luisa::vector<Value *> vector_operands;
    vector_operands.reserve(arity);
    for (auto &position : positions) {
        if (position.is_vector) {
            vector_operands.emplace_back(position.vector_value);
        } else if (position.direct_scalar) {
            vector_operands.emplace_back(position.scalar_value);
        } else {
            auto *splat_type = Type::vector(position.scalar_type, lanes);
            luisa::vector<Value *> splat_elements(lanes, position.scalar_value);
            auto *splat = ctx.builder.call(
                splat_type, ArithmeticOp::AGGREGATE, splat_elements);
            vector_operands.emplace_back(splat);
        }
    }
    auto *vector_op = ctx.builder.call(root_type, op, vector_operands);
    clone_metadata(root, vector_op);
    root->replace_all_uses_with(vector_op);
    ctx.erase_now(root);

    if (is_insert) {
        // Intermediates must be released from the root outwards before their
        // lane operands and extracts can become dead.
        for (size_t i = 1u; i < insert_chain.size(); ++i) {
            ctx.erase_if_dead_unannotated(insert_chain[i]);
        }
    }
    for (auto *lane_op : lane_ops) {
        ctx.erase_if_dead_unannotated(lane_op);
    }
    for (auto *extract : matched_extracts) {
        ctx.erase_if_dead_unannotated(extract);
    }
    ctx.info.recombined_vector_op_count += 1u;
    return true;
}

// ---------------------------------------------------------------------------
// SHUFFLE simplifications
// ---------------------------------------------------------------------------

[[nodiscard]] bool try_identity_shuffle(
    Context &ctx, ArithmeticInst *shuffle) noexcept {
    if (shuffle == nullptr || !shuffle->is_linked() ||
        shuffle->op() != ArithmeticOp::SHUFFLE) {
        return false;
    }
    auto *source = shuffle->operand(0);
    if (source == nullptr || source->type() == nullptr ||
        !source->type()->is_vector() ||
        shuffle->type() != source->type()) {
        return false;
    }
    luisa::vector<uint64_t> mask;
    if (!collect_shuffle_mask(shuffle, mask)) { return false; }
    for (uint32_t i = 0u; i < mask.size(); ++i) {
        if (mask[i] != i) { return false; }
    }
    if (!shuffle->metadata_list().empty()) { return false; }
    shuffle->replace_all_uses_with(source);
    ctx.erase_now(shuffle);
    ctx.info.simplified_shuffle_count += 1u;
    return true;
}

[[nodiscard]] bool try_shuffle_of_aggregate(
    Context &ctx, ArithmeticInst *shuffle) noexcept {
    if (shuffle == nullptr || !shuffle->is_linked() ||
        shuffle->op() != ArithmeticOp::SHUFFLE) {
        return false;
    }
    auto *source = shuffle->operand(0);
    if (source == nullptr || !source->isa<ArithmeticInst>()) { return false; }
    auto *aggregate = static_cast<ArithmeticInst *>(source);
    if (!aggregate->is_linked() ||
        aggregate->op() != ArithmeticOp::AGGREGATE ||
        aggregate->type() == nullptr ||
        !aggregate->type()->is_vector() ||
        shuffle->type() == nullptr || !shuffle->type()->is_vector() ||
        shuffle->type()->dimension() < 2u ||
        shuffle->type()->dimension() > 4u ||
        shuffle->type()->element() != aggregate->type()->element()) {
        return false;
    }
    auto source_lanes = aggregate->type()->dimension();
    if (aggregate->operand_count() != source_lanes) { return false; }
    luisa::vector<uint64_t> mask;
    if (!collect_shuffle_mask(shuffle, mask)) { return false; }
    for (auto index : mask) {
        if (index >= source_lanes) { return false; }
    }
    luisa::vector<Value *> elements;
    elements.reserve(mask.size());
    for (auto index : mask) {
        auto *element = aggregate->operand(index);
        if (element == nullptr) { return false; }
        elements.emplace_back(element);
    }
    ctx.builder.set_insertion_point(shuffle);
    auto *new_aggregate = ctx.builder.call(
        shuffle->type(), ArithmeticOp::AGGREGATE, elements);
    clone_metadata(shuffle, new_aggregate);
    shuffle->replace_all_uses_with(new_aggregate);
    ctx.erase_now(shuffle);
    ctx.erase_if_dead_unannotated(aggregate);
    ctx.info.simplified_shuffle_count += 1u;
    return true;
}

[[nodiscard]] bool try_shuffle_of_shuffle(
    Context &ctx, ArithmeticInst *shuffle) noexcept {
    if (shuffle == nullptr || !shuffle->is_linked() ||
        shuffle->op() != ArithmeticOp::SHUFFLE) {
        return false;
    }
    auto *inner_value = shuffle->operand(0);
    if (inner_value == nullptr || !inner_value->isa<ArithmeticInst>()) {
        return false;
    }
    auto *inner = static_cast<ArithmeticInst *>(inner_value);
    if (!inner->is_linked() || inner->op() != ArithmeticOp::SHUFFLE ||
        inner->type() == nullptr || !inner->type()->is_vector()) {
        return false;
    }
    auto *base = inner->operand(0);
    if (base == nullptr || base->type() == nullptr ||
        !base->type()->is_vector()) {
        return false;
    }
    luisa::vector<uint64_t> inner_mask;
    luisa::vector<uint64_t> outer_mask;
    if (!collect_shuffle_mask(inner, inner_mask) ||
        !collect_shuffle_mask(shuffle, outer_mask)) {
        return false;
    }
    auto base_lanes = base->type()->dimension();
    luisa::vector<Value *> operands;
    operands.reserve(1u + outer_mask.size());
    operands.emplace_back(base);
    for (auto outer_index : outer_mask) {
        if (outer_index >= inner_mask.size()) { return false; }
        auto inner_index = inner_mask[outer_index];
        if (inner_index >= base_lanes) { return false; }
        // Reuse the inner shuffle's constant index operand at `outer_index`.
        auto *composed_index = inner->operand(1u + outer_index);
        if (composed_index == nullptr) { return false; }
        operands.emplace_back(composed_index);
    }
    ctx.builder.set_insertion_point(shuffle);
    auto *new_shuffle = ctx.builder.call(
        shuffle->type(), ArithmeticOp::SHUFFLE, operands);
    clone_metadata(shuffle, new_shuffle);
    shuffle->replace_all_uses_with(new_shuffle);
    ctx.erase_now(shuffle);
    ctx.erase_if_dead_unannotated(inner);
    ctx.info.simplified_shuffle_count += 1u;
    return true;
}

[[nodiscard]] bool try_shuffle_of_widening_cast(
    Context &ctx, ArithmeticInst *shuffle) noexcept {
    if (shuffle == nullptr || !shuffle->is_linked() ||
        shuffle->op() != ArithmeticOp::SHUFFLE) {
        return false;
    }
    auto *source = shuffle->operand(0);
    if (source == nullptr || !source->isa<CastInst>()) { return false; }
    auto *cast = static_cast<CastInst *>(source);
    if (!cast->is_linked() || cast->op() != CastOp::STATIC_CAST ||
        cast->type() == nullptr || !cast->type()->is_vector()) {
        return false;
    }
    auto *src = cast->value();
    if (src == nullptr || src->type() == nullptr ||
        !src->type()->is_vector() ||
        cast->type()->dimension() != src->type()->dimension()) {
        return false;
    }
    auto *src_element = src->type()->element();
    auto *dst_element = cast->type()->element();
    if (src_element == nullptr || dst_element == nullptr ||
        !src_element->is_scalar() || !dst_element->is_scalar() ||
        src_element->size() >= dst_element->size()) {
        return false;
    }
    if (!cast->metadata_list().empty() &&
        has_single_use(cast)) {
        return false;
    }
    luisa::vector<uint64_t> mask;
    if (!collect_shuffle_mask(shuffle, mask)) { return false; }
    auto src_lanes = src->type()->dimension();
    for (auto index : mask) {
        if (index >= src_lanes) { return false; }
    }
    auto result_lanes = shuffle->type()->dimension();
    if (result_lanes < 2u || result_lanes > 4u) { return false; }
    auto *narrow_result_type = Type::vector(src_element, result_lanes);
    luisa::vector<Value *> shuffle_operands;
    shuffle_operands.reserve(1u + result_lanes);
    shuffle_operands.emplace_back(src);
    for (uint32_t i = 0u; i < result_lanes; ++i) {
        auto *index = shuffle->operand(1u + i);
        if (index == nullptr) { return false; }
        shuffle_operands.emplace_back(index);
    }
    ctx.builder.set_insertion_point(shuffle);
    auto *narrow_shuffle = ctx.builder.call(
        narrow_result_type, ArithmeticOp::SHUFFLE, shuffle_operands);
    auto *new_cast = ctx.builder.cast_(
        shuffle->type(), CastOp::STATIC_CAST, narrow_shuffle);
    clone_metadata(shuffle, new_cast);
    shuffle->replace_all_uses_with(new_cast);
    ctx.erase_now(shuffle);
    ctx.erase_if_dead_unannotated(cast);
    ctx.info.simplified_shuffle_count += 1u;
    return true;
}

[[nodiscard]] bool try_fold_shuffle_of_binops(
    Context &ctx, ArithmeticInst *inst) noexcept {
    if (inst == nullptr || !inst->is_linked() ||
        inst->operand_count() != 2u ||
        !is_shuffleable_binary_op(inst->op())) {
        return false;
    }
    auto *lhs_value = inst->operand(0);
    auto *rhs_value = inst->operand(1);
    if (lhs_value == nullptr || rhs_value == nullptr ||
        !lhs_value->isa<ArithmeticInst>() ||
        !rhs_value->isa<ArithmeticInst>()) {
        return false;
    }
    auto *lhs = static_cast<ArithmeticInst *>(lhs_value);
    auto *rhs = static_cast<ArithmeticInst *>(rhs_value);
    if (lhs == rhs || !lhs->is_linked() || !rhs->is_linked() ||
        lhs->op() != ArithmeticOp::SHUFFLE ||
        rhs->op() != ArithmeticOp::SHUFFLE ||
        !lhs->metadata_list().empty() || !rhs->metadata_list().empty() ||
        !has_single_use(lhs) ||
        !has_single_use(rhs) ||
        lhs->type() != rhs->type() || lhs->type() == nullptr ||
        !lhs->type()->is_vector()) {
        return false;
    }
    auto *a = lhs->operand(0);
    auto *b = rhs->operand(0);
    if (a == nullptr || b == nullptr || a->type() == nullptr ||
        b->type() == nullptr || !a->type()->is_vector() ||
        a->type() != b->type() ||
        a->type()->element() != lhs->type()->element()) {
        return false;
    }
    luisa::vector<uint64_t> lhs_mask;
    luisa::vector<uint64_t> rhs_mask;
    if (!collect_shuffle_mask(lhs, lhs_mask) ||
        !collect_shuffle_mask(rhs, rhs_mask) ||
        lhs_mask.size() != rhs_mask.size()) {
        return false;
    }
    for (size_t i = 0u; i < lhs_mask.size(); ++i) {
        if (lhs_mask[i] != rhs_mask[i]) { return false; }
    }
    auto source_lanes = a->type()->dimension();
    for (auto index : lhs_mask) {
        if (index >= source_lanes) { return false; }
    }
    auto result_lanes = static_cast<uint32_t>(lhs_mask.size());
    if (source_lanes < 2u || source_lanes > 4u ||
        result_lanes < 2u || result_lanes > 4u ||
        inst->type() == nullptr || !inst->type()->is_vector()) {
        return false;
    }
    auto *result_element = inst->type()->element();
    if (result_element == nullptr) { return false; }
    auto *element = a->type()->element();
    if (result_element != element &&
        !(inst->op() == ArithmeticOp::BINARY_LESS ||
          inst->op() == ArithmeticOp::BINARY_GREATER ||
          inst->op() == ArithmeticOp::BINARY_LESS_EQUAL ||
          inst->op() == ArithmeticOp::BINARY_GREATER_EQUAL ||
          inst->op() == ArithmeticOp::BINARY_EQUAL ||
          inst->op() == ArithmeticOp::BINARY_NOT_EQUAL)) {
        return false;
    }
    auto old_cost = ctx.cost.vector_op_cost(inst->op(), element, result_lanes) +
                    2u * ctx.cost.shuffle_cost(result_lanes);
    auto new_cost = ctx.cost.vector_op_cost(inst->op(), element, source_lanes) +
                    ctx.cost.shuffle_cost(result_lanes);
    if (new_cost >= old_cost) { return false; }

    auto *vector_op_type = Type::vector(result_element, source_lanes);
    ctx.builder.set_insertion_point(inst);
    auto *vector_op = ctx.builder.call(vector_op_type, inst->op(), {a, b});
    luisa::vector<Value *> shuffle_operands;
    shuffle_operands.reserve(1u + result_lanes);
    shuffle_operands.emplace_back(vector_op);
    for (uint32_t i = 0u; i < result_lanes; ++i) {
        shuffle_operands.emplace_back(lhs->operand(1u + i));
    }
    auto *new_shuffle = ctx.builder.call(
        inst->type(), ArithmeticOp::SHUFFLE, shuffle_operands);
    clone_metadata(inst, new_shuffle);
    inst->replace_all_uses_with(new_shuffle);
    ctx.erase_now(inst);
    ctx.erase_now(lhs);
    ctx.erase_now(rhs);
    ctx.info.simplified_shuffle_count += 1u;
    return true;
}

// ---------------------------------------------------------------------------
// Vector bitcast-extract narrowing
// ---------------------------------------------------------------------------

[[nodiscard]] bool try_bitcast_extract_narrow(
    Context &ctx, ArithmeticInst *extract) noexcept {
    if (extract == nullptr || !extract->is_linked() ||
        extract->op() != ArithmeticOp::EXTRACT ||
        extract->operand_count() != 2u) {
        return false;
    }
    auto *source = extract->operand(0);
    if (source == nullptr || !source->isa<CastInst>()) { return false; }
    auto *cast = static_cast<CastInst *>(source);
    if (!cast->is_linked() || cast->op() != CastOp::BITWISE_CAST ||
        cast->type() == nullptr || !cast->type()->is_vector() ||
        !cast->metadata_list().empty()) {
        return false;
    }
    auto *src = cast->value();
    if (src == nullptr || src->type() == nullptr ||
        !src->type()->is_vector()) {
        return false;
    }
    auto lanes = cast->type()->dimension();
    if (src->type()->dimension() != lanes || lanes < 2u || lanes > 4u) {
        return false;
    }
    auto *src_element = src->type()->element();
    auto *dst_element = cast->type()->element();
    if (src_element == nullptr || dst_element == nullptr ||
        !src_element->is_scalar() || !dst_element->is_scalar() ||
        src_element->is_bool() || dst_element->is_bool() ||
        src_element->size() != dst_element->size() ||
        extract->type() != dst_element) {
        return false;
    }
    uint64_t extract_lane = 0u;
    if (!decode_index(extract->operand(1), extract_lane) ||
        extract_lane >= lanes) {
        return false;
    }

    luisa::vector<ArithmeticInst *> extract_uses;
    luisa::vector<uint64_t> distinct_lanes;
    for (auto *use : cast->use_list()) {
        auto *user = use == nullptr ? nullptr : use->user();
        if (user == nullptr || !user->isa<ArithmeticInst>()) { return false; }
        auto *u = static_cast<ArithmeticInst *>(user);
        if (!u->is_linked() || u->op() != ArithmeticOp::EXTRACT ||
            u->operand_count() != 2u || u->operand(0) != cast ||
            u->type() != dst_element) {
            return false;
        }
        uint64_t lane = 0u;
        if (!decode_index(u->operand(1), lane) || lane >= lanes) {
            return false;
        }
        auto seen = false;
        for (auto known : distinct_lanes) {
            if (known == lane) {
                seen = true;
                break;
            }
        }
        if (!seen) { distinct_lanes.emplace_back(lane); }
        extract_uses.emplace_back(u);
    }
    if (extract_uses.empty() || distinct_lanes.size() >= lanes) {
        return false;
    }

    for (auto *use_extract : extract_uses) {
        ctx.builder.set_insertion_point(use_extract);
        auto *lane_extract = ctx.builder.call(
            src_element, ArithmeticOp::EXTRACT,
            {src, use_extract->operand(1)});
        auto *scalar_cast = ctx.builder.cast_(
            dst_element, CastOp::BITWISE_CAST, lane_extract);
        clone_metadata(use_extract, scalar_cast);
        use_extract->replace_all_uses_with(scalar_cast);
        ctx.erase_now(use_extract);
    }
    ctx.erase_now(cast);
    ctx.info.narrowed_bitcast_count += 1u;
    return true;
}

// ---------------------------------------------------------------------------
// Single-lane local vector load narrowing
// ---------------------------------------------------------------------------

[[nodiscard]] bool try_narrow_local_load(
    Context &ctx, LoadInst *load) noexcept {
    if (load == nullptr || !load->is_linked() ||
        !load->metadata_list().empty() || load->type() == nullptr ||
        !load->type()->is_vector()) {
        return false;
    }
    auto lanes = load->type()->dimension();
    if (lanes < 2u || lanes > 4u) { return false; }
    auto *element = load->type()->element();
    if (element == nullptr || !element->is_scalar() ||
        load->use_list().empty()) {
        return false;
    }
    if (!has_static_local_pointer_path(load->variable())) { return false; }

    luisa::vector<ArithmeticInst *> extract_uses;
    auto have_lane = false;
    uint64_t lane = 0u;
    Value *index_value = nullptr;
    for (auto *use : load->use_list()) {
        auto *user = use == nullptr ? nullptr : use->user();
        if (user == nullptr || !user->isa<ArithmeticInst>()) { return false; }
        auto *u = static_cast<ArithmeticInst *>(user);
        if (!u->is_linked() || u->op() != ArithmeticOp::EXTRACT ||
            u->operand_count() != 2u || u->operand(0) != load ||
            u->type() != element) {
            return false;
        }
        uint64_t extracted_lane = 0u;
        if (!decode_index(u->operand(1), extracted_lane) ||
            extracted_lane >= lanes) {
            return false;
        }
        if (!have_lane) {
            have_lane = true;
            lane = extracted_lane;
            index_value = u->operand(1);
        } else if (extracted_lane != lane) {
            return false;
        }
        extract_uses.emplace_back(u);
    }
    if (extract_uses.empty() || !have_lane || index_value == nullptr) {
        return false;
    }
    auto annotated = false;
    for (auto *extract : extract_uses) {
        if (!extract->metadata_list().empty()) {
            annotated = true;
            break;
        }
    }
    if (annotated && extract_uses.size() != 1u) { return false; }

    ctx.builder.set_insertion_point(load);
    auto *element_pointer = ctx.builder.gep(
        element, load->variable(), {index_value});
    auto *element_load = ctx.builder.load(element, element_pointer);
    if (extract_uses.size() == 1u) {
        clone_metadata(extract_uses.front(), element_load);
    }
    for (auto *extract : extract_uses) {
        extract->replace_all_uses_with(element_load);
        ctx.erase_now(extract);
    }
    ctx.erase_now(load);
    ctx.info.narrowed_local_load_count += 1u;
    return true;
}

// ---------------------------------------------------------------------------
// DOT recognition (vec2/vec3/vec4 mul/add/FMA trees)
// ---------------------------------------------------------------------------

struct LaneExtract {
    Value *vector{nullptr};
    uint64_t lane{0u};
    ArithmeticInst *inst{nullptr};
};

[[nodiscard]] bool match_lane_extract(
    Value *value, LaneExtract &out) noexcept {
    if (value == nullptr || !value->isa<ArithmeticInst>()) { return false; }
    auto *inst = static_cast<ArithmeticInst *>(value);
    if (!inst->is_linked() || inst->op() != ArithmeticOp::EXTRACT ||
        inst->operand_count() != 2u) {
        return false;
    }
    auto *src = inst->operand(0);
    if (src == nullptr || src->type() == nullptr ||
        !src->type()->is_vector()) {
        return false;
    }
    uint64_t lane = 0u;
    if (!decode_index(inst->operand(1), lane) ||
        lane >= src->type()->dimension() ||
        inst->type() != src->type()->element()) {
        return false;
    }
    out = LaneExtract{.vector = src, .lane = lane, .inst = inst};
    return true;
}

struct DotState {
    const Type *vector_type{nullptr};
    Value *vec_a{nullptr};
    Value *vec_b{nullptr};
    uint32_t term_count{0u};
    uint64_t lane_mask{0u};
    uint32_t visited{0u};
    luisa::vector<Instruction *> internal_nodes;
    luisa::vector<ArithmeticInst *> extracts;
};

[[nodiscard]] bool record_dot_term(
    Value *factor_a, Value *factor_b, DotState &state) noexcept {
    LaneExtract a;
    LaneExtract b;
    if (!match_lane_extract(factor_a, a) ||
        !match_lane_extract(factor_b, b)) {
        return false;
    }
    if (a.lane != b.lane ||
        a.vector->type() != b.vector->type()) {
        return false;
    }
    if (state.vector_type == nullptr) {
        auto *vector_type = a.vector->type();
        if (!vector_type->is_vector() ||
            vector_type->dimension() < 2u ||
            vector_type->dimension() > 4u ||
            vector_type->element() == nullptr ||
            !vector_type->element()->is_float32()) {
            return false;
        }
        state.vector_type = vector_type;
    } else if (a.vector->type() != state.vector_type ||
               b.vector->type() != state.vector_type) {
        return false;
    }
    if (state.vec_a == nullptr) {
        state.vec_a = a.vector;
        state.vec_b = b.vector;
    } else if (!((a.vector == state.vec_a && b.vector == state.vec_b) ||
                 (a.vector == state.vec_b && b.vector == state.vec_a))) {
        return false;
    }
    if (a.lane >= 32u ||
        (state.lane_mask & (uint64_t{1u} << a.lane)) != 0u) {
        return false;
    }
    state.lane_mask |= (uint64_t{1u} << a.lane);
    state.term_count += 1u;
    state.extracts.emplace_back(a.inst);
    state.extracts.emplace_back(b.inst);
    return true;
}

[[nodiscard]] bool collect_dot_sum(
    Value *value, bool is_root, DotState &state) noexcept {
    if (value == nullptr || !value->isa<ArithmeticInst>()) { return false; }
    if (++state.visited > 16u || state.term_count > 4u) { return false; }
    auto *node = static_cast<ArithmeticInst *>(value);
    if (!is_root) {
        if (!node->is_linked() || !node->metadata_list().empty() ||
            !has_single_use(node)) {
            return false;
        }
    } else if (!node->is_linked()) {
        return false;
    }
    switch (node->op()) {
        case ArithmeticOp::BINARY_ADD:
            if (node->operand_count() != 2u) { return false; }
            state.internal_nodes.emplace_back(node);
            return collect_dot_sum(node->operand(0), false, state) &&
                   collect_dot_sum(node->operand(1), false, state);
        case ArithmeticOp::FMA:
            if (node->operand_count() != 3u) { return false; }
            state.internal_nodes.emplace_back(node);
            if (!record_dot_term(node->operand(0), node->operand(1), state)) {
                return false;
            }
            return collect_dot_sum(node->operand(2), false, state);
        case ArithmeticOp::BINARY_MUL:
            if (node->operand_count() != 2u) { return false; }
            state.internal_nodes.emplace_back(node);
            return record_dot_term(node->operand(0), node->operand(1), state);
        default:
            return false;
    }
}

[[nodiscard]] bool try_recognize_dot(
    Context &ctx, ArithmeticInst *root) noexcept {
    if (root == nullptr || !root->is_linked() ||
        root->type() == nullptr || !root->type()->is_float32() ||
        (root->op() != ArithmeticOp::BINARY_ADD &&
         root->op() != ArithmeticOp::FMA)) {
        return false;
    }
    DotState state;
    if (!collect_dot_sum(root, true, state)) { return false; }
    if (state.vector_type == nullptr ||
        state.vec_a == nullptr || state.vec_b == nullptr) {
        return false;
    }
    auto lanes = state.vector_type->dimension();
    if (state.term_count != lanes ||
        state.lane_mask != ((uint64_t{1u} << lanes) - 1u)) {
        return false;
    }
    ctx.builder.set_insertion_point(root);
    auto *dot = ctx.builder.call(
        root->type(), ArithmeticOp::DOT, {state.vec_a, state.vec_b});
    clone_metadata(root, dot);
    root->replace_all_uses_with(dot);
    ctx.erase_now(root);
    for (auto *node : state.internal_nodes) {
        if (node != root) { ctx.erase_if_dead_unannotated(node); }
    }
    for (auto *extract : state.extracts) {
        ctx.erase_if_dead_unannotated(extract);
    }
    ctx.info.dot_recognized_count += 1u;
    return true;
}

// ---------------------------------------------------------------------------
// DOT2ADD recognition (f32(half2.x) * f32(half2.x) + f32(half2.y) * ... + acc)
// ---------------------------------------------------------------------------

struct HalfCastFactor {
    Value *half_vector{nullptr};
    uint64_t lane{0u};
    CastInst *cast{nullptr};
    ArithmeticInst *extract{nullptr};
};

[[nodiscard]] bool match_half_cast_factor(
    Value *value, HalfCastFactor &out) noexcept {
    if (value == nullptr || !value->isa<CastInst>()) { return false; }
    auto *cast = static_cast<CastInst *>(value);
    if (!cast->is_linked() || cast->op() != CastOp::STATIC_CAST ||
        !cast->metadata_list().empty() ||
        !has_single_use(cast) ||
        cast->type() != Type::of<float>()) {
        return false;
    }
    auto *src = cast->value();
    if (src == nullptr || !src->isa<ArithmeticInst>()) { return false; }
    auto *extract = static_cast<ArithmeticInst *>(src);
    if (!extract->is_linked() || extract->op() != ArithmeticOp::EXTRACT ||
        extract->operand_count() != 2u ||
        extract->type() != Type::of<half>()) {
        return false;
    }
    auto *vector = extract->operand(0);
    if (vector == nullptr || vector->type() != Type::of<half2>()) {
        return false;
    }
    uint64_t lane = 0u;
    if (!decode_index(extract->operand(1), lane) || lane >= 2u) {
        return false;
    }
    out = HalfCastFactor{
        .half_vector = vector,
        .lane = lane,
        .cast = cast,
        .extract = extract};
    return true;
}

struct Dot2AddState {
    Value *h0{nullptr};
    Value *h1{nullptr};
    Value *acc{nullptr};
    uint32_t product_count{0u};
    uint64_t lane_mask{0u};
    uint32_t visited{0u};
    luisa::vector<Instruction *> internal_nodes;
    luisa::vector<Instruction *> casts;
    luisa::vector<ArithmeticInst *> extracts;
};

struct Dot2AddSnapshot {
    size_t internal_node_count;
    size_t cast_count;
    size_t extract_count;
    uint32_t product_count;
    uint64_t lane_mask;
    Value *h0;
    Value *h1;
    Value *acc;
};

[[nodiscard]] Dot2AddSnapshot snapshot_dot2add(
    const Dot2AddState &state) noexcept {
    return Dot2AddSnapshot{
        state.internal_nodes.size(),
        state.casts.size(),
        state.extracts.size(),
        state.product_count,
        state.lane_mask,
        state.h0,
        state.h1,
        state.acc};
}

void restore_dot2add(
    Dot2AddState &state, const Dot2AddSnapshot &snapshot) noexcept {
    state.internal_nodes.resize(snapshot.internal_node_count);
    state.casts.resize(snapshot.cast_count);
    state.extracts.resize(snapshot.extract_count);
    state.product_count = snapshot.product_count;
    state.lane_mask = snapshot.lane_mask;
    state.h0 = snapshot.h0;
    state.h1 = snapshot.h1;
    state.acc = snapshot.acc;
}

[[nodiscard]] bool record_dot2add_product(
    Value *factor_a, Value *factor_b, Dot2AddState &state) noexcept {
    if (state.product_count >= 2u) { return false; }
    HalfCastFactor a;
    HalfCastFactor b;
    if (!match_half_cast_factor(factor_a, a) ||
        !match_half_cast_factor(factor_b, b) ||
        a.lane != b.lane) {
        return false;
    }
    if (state.h0 == nullptr) {
        state.h0 = a.half_vector;
        state.h1 = b.half_vector;
    } else if (!((a.half_vector == state.h0 && b.half_vector == state.h1) ||
                 (a.half_vector == state.h1 && b.half_vector == state.h0))) {
        return false;
    }
    if ((state.lane_mask & (uint64_t{1u} << a.lane)) != 0u) {
        return false;
    }
    state.lane_mask |= (uint64_t{1u} << a.lane);
    state.product_count += 1u;
    state.casts.emplace_back(a.cast);
    state.casts.emplace_back(b.cast);
    state.extracts.emplace_back(a.extract);
    state.extracts.emplace_back(b.extract);
    return true;
}

[[nodiscard]] bool collect_dot2add_addends(
    Value *value, bool is_root, Dot2AddState &state) noexcept {
    if (value == nullptr || value->type() == nullptr ||
        value->type() != Type::of<float>()) {
        return false;
    }
    if (++state.visited > 20u) { return false; }
    auto *arith = value->isa<ArithmeticInst>() ?
                      static_cast<ArithmeticInst *>(value) :
                      nullptr;
    if (arith != nullptr && arith->op() == ArithmeticOp::BINARY_ADD &&
        arith->operand_count() == 2u &&
        (is_root ||
         (arith->is_linked() && arith->metadata_list().empty() &&
          has_single_use(arith)))) {
        auto snapshot = snapshot_dot2add(state);
        state.internal_nodes.emplace_back(arith);
        if (collect_dot2add_addends(arith->operand(0), false, state) &&
            collect_dot2add_addends(arith->operand(1), false, state)) {
            return true;
        }
        restore_dot2add(state, snapshot);
        if (is_root) { return false; }
    }
    if (arith != nullptr && arith->op() == ArithmeticOp::FMA &&
        arith->operand_count() == 3u &&
        (is_root ||
         (arith->is_linked() && arith->metadata_list().empty() &&
          has_single_use(arith)))) {
        auto snapshot = snapshot_dot2add(state);
        state.internal_nodes.emplace_back(arith);
        if (record_dot2add_product(arith->operand(0), arith->operand(1), state) &&
            collect_dot2add_addends(arith->operand(2), false, state)) {
            return true;
        }
        restore_dot2add(state, snapshot);
        if (is_root) { return false; }
    }
    if (arith != nullptr && arith->op() == ArithmeticOp::BINARY_MUL &&
        arith->operand_count() == 2u && arith->is_linked() &&
        arith->metadata_list().empty() &&
        has_single_use(arith)) {
        auto snapshot = snapshot_dot2add(state);
        if (record_dot2add_product(arith->operand(0), arith->operand(1), state)) {
            state.internal_nodes.emplace_back(arith);
            return true;
        }
        restore_dot2add(state, snapshot);
    }
    if (is_root || state.acc != nullptr) { return false; }
    state.acc = value;
    return true;
}

[[nodiscard]] bool try_recognize_dot2add(
    Context &ctx, ArithmeticInst *root) noexcept {
    if (root == nullptr || !root->is_linked() ||
        root->type() != Type::of<float>() ||
        (root->op() != ArithmeticOp::BINARY_ADD &&
         root->op() != ArithmeticOp::FMA)) {
        return false;
    }
    Dot2AddState state;
    if (!collect_dot2add_addends(root, true, state)) { return false; }
    if (state.product_count != 2u || state.lane_mask != 0x3u ||
        state.acc == nullptr || state.h0 == nullptr || state.h1 == nullptr ||
        state.h0->type() != Type::of<half2>() ||
        state.h1->type() != Type::of<half2>() ||
        state.acc->type() != Type::of<float>()) {
        return false;
    }
    ctx.builder.set_insertion_point(root);
    auto *dot2add = ctx.builder.call(
        root->type(), ArithmeticOp::DOT2ADD,
        {state.h0, state.h1, state.acc});
    clone_metadata(root, dot2add);
    root->replace_all_uses_with(dot2add);
    ctx.erase_now(root);
    for (auto *node : state.internal_nodes) {
        if (node != root) { ctx.erase_if_dead_unannotated(node); }
    }
    for (auto *cast : state.casts) {
        ctx.erase_if_dead_unannotated(cast);
    }
    for (auto *extract : state.extracts) {
        ctx.erase_if_dead_unannotated(extract);
    }
    ctx.info.dot_recognized_count += 1u;
    return true;
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

[[nodiscard]] bool process_instruction(
    Context &ctx, Instruction *inst) noexcept {
    if (inst == nullptr || !inst->is_linked()) { return false; }
    if (inst->isa<LoadInst>()) {
        return try_narrow_local_load(ctx, static_cast<LoadInst *>(inst));
    }
    if (!inst->isa<ArithmeticInst>()) { return false; }
    auto *arith = static_cast<ArithmeticInst *>(inst);
    switch (arith->op()) {
        case ArithmeticOp::EXTRACT:
            if (try_extract_fold(ctx, arith)) { return true; }
            if (try_bitcast_extract_narrow(ctx, arith)) { return true; }
            return try_dead_lane_scalarize(ctx, arith);
        case ArithmeticOp::AGGREGATE:
            return try_recombine_vector_op(ctx, arith, false);
        case ArithmeticOp::INSERT:
            return try_recombine_vector_op(ctx, arith, true);
        case ArithmeticOp::SHUFFLE:
            if (try_identity_shuffle(ctx, arith)) { return true; }
            if (try_shuffle_of_aggregate(ctx, arith)) { return true; }
            if (try_shuffle_of_shuffle(ctx, arith)) { return true; }
            if (try_shuffle_of_widening_cast(ctx, arith)) { return true; }
            return false;
        default:
            break;
    }
    if (try_fold_shuffle_of_binops(ctx, arith)) { return true; }
    if (ctx.options.enable_dot_recognition && ctx.options.enable_fast_math &&
        try_recognize_dot(ctx, arith)) {
        return true;
    }
    if (ctx.options.enable_dot2add_recognition &&
        ctx.options.enable_fast_math &&
        try_recognize_dot2add(ctx, arith)) {
        return true;
    }
    return false;
}

void run_on_function(
    Function *function, const VectorCombineOptions &options,
    VectorCombineInfo &info) noexcept {
    auto *definition = function == nullptr ? nullptr : function->definition();
    if (definition == nullptr || definition->body_block() == nullptr) {
        return;
    }
    Context ctx{options, info};
    ctx.module = function->parent_module();
    for (uint32_t iteration = 0u;
         iteration < kMaxFixedPointIterations; ++iteration) {
        auto iteration_changed = false;
        for (auto *block : definition->basic_blocks()) {
            if (block == nullptr) { continue; }
            luisa::vector<Instruction *> snapshot;
            for (auto *instruction : block->instructions()) {
                snapshot.emplace_back(instruction);
            }
            for (auto *instruction : snapshot) {
                if (instruction == nullptr || !instruction->is_linked() ||
                    instruction->use_list().empty()) {
                    continue;
                }
                if (process_instruction(ctx, instruction)) {
                    iteration_changed = true;
                }
            }
        }
        if (!iteration_changed) { break; }
    }
}

}// namespace

}// namespace luisa::compute::xir::detail::vector_combine_detail

namespace luisa::compute::xir {

VectorCombineInfo vector_combine_pass_run_on_function(
    Function *function, VectorCombineOptions options) noexcept {
    VectorCombineInfo info;
    detail::vector_combine_detail::run_on_function(function, options, info);
    return info;
}

VectorCombineInfo vector_combine_pass_run_on_module(
    Module *module, VectorCombineOptions options,
    PassReport *report) noexcept {
    VectorCombineInfo info;
    if (module != nullptr) {
        for (auto *function : module->function_list()) {
            if (function == nullptr || !function->is_definition()) {
                continue;
            }
            detail::vector_combine_detail::run_on_function(
                function, options, info);
        }
    }
    if (report != nullptr) {
        report->set("dead_lane_scalarized", info.dead_lane_scalarized_count);
        report->set("recombined_vector_op", info.recombined_vector_op_count);
        report->set("simplified_shuffle", info.simplified_shuffle_count);
        report->set("narrowed_bitcast", info.narrowed_bitcast_count);
        report->set("narrowed_local_load", info.narrowed_local_load_count);
        report->set("dot_recognized", info.dot_recognized_count);
    }
    return info;
}

}// namespace luisa::compute::xir
