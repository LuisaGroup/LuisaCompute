#include <luisa/xir/passes/slp_vectorization.h>

#include <cstring>
#include <limits>

#include <luisa/ast/type_registry.h>
#include <luisa/core/stl/memory.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/alias_analysis.h>
#include <luisa/xir/passes/integer_alignment.h>
#include <luisa/xir/passes/pass_pipeline.h>

#include "../pointer_containers.h"
#include "helpers.h"
#include "transform_cost.h"

namespace luisa::compute::xir {

namespace detail {

// ---------------------------------------------------------------------------
// Legacy local-alloca store-chain SLP (preserved for behavioral compatibility)
// ---------------------------------------------------------------------------

[[nodiscard]] static unsigned get_slp_vector_factor(const Type *elem_type) noexcept {
    auto size = elem_type->size();
    return size >= 8u ? 2u : 4u;
}

[[nodiscard]] static bool get_constant_int_value(Constant *constant, int64_t &value) noexcept {
    if (constant == nullptr || constant->type() == nullptr) { return false; }
    auto type = constant->type();
    if (type->is_int8()) {
        value = constant->as<int8_t>();
    } else if (type->is_uint8()) {
        value = constant->as<uint8_t>();
    } else if (type->is_int16()) {
        value = constant->as<int16_t>();
    } else if (type->is_uint16()) {
        value = constant->as<uint16_t>();
    } else if (type->is_int32()) {
        value = constant->as<int32_t>();
    } else if (type->is_uint32()) {
        value = constant->as<uint32_t>();
    } else if (type->is_int64()) {
        value = constant->as<int64_t>();
    } else if (type->is_uint64()) {
        auto unsigned_value = constant->as<uint64_t>();
        if (unsigned_value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) { return false; }
        value = static_cast<int64_t>(unsigned_value);
    } else {
        return false;
    }
    return true;
}

[[nodiscard]] static bool get_gep_constant_offset(GEPInst *gep, int64_t &out) noexcept {
    if (gep == nullptr || gep->index_count() != 1) return false;
    auto *index = gep->index(0);
    if (index == nullptr || !index->isa<Constant>()) return false;
    return get_constant_int_value(static_cast<Constant *>(index), out) && out >= 0;
}

[[nodiscard]] static luisa::vector<luisa::vector<StoreInst *>> collect_store_seeds(FunctionDefinition *def) noexcept {
    luisa::vector<luisa::vector<StoreInst *>> seeds;
    for (auto *bb : def->basic_blocks()) {
        luisa::vector<StoreInst *> run;
        const AllocaInst *current_alloca = nullptr;
        const Type *current_elem_type = nullptr;
        int64_t current_base_offset = 0;
        unsigned max_factor = 0;
        auto flush_run = [&]() noexcept {
            if (run.size() >= 2) {
                seeds.emplace_back(run.begin(), run.end());
            }
            run.clear();
            current_alloca = nullptr;
            current_elem_type = nullptr;
            current_base_offset = 0;
            max_factor = 0;
        };
        for (auto *inst : bb->instructions()) {
            StoreInst *store = nullptr;
            if (inst->isa<StoreInst>()) { store = static_cast<StoreInst *>(inst); }
            if (store != nullptr) {
                auto *value = store->value();
                auto *value_type = value != nullptr ? value->type() : nullptr;
                if (value_type != nullptr && value_type->is_scalar() && value_type->is_arithmetic()) {
                    auto *ptr = store->variable();
                    GEPInst *gep = nullptr;
                    if (ptr != nullptr && ptr->isa<GEPInst>()) { gep = static_cast<GEPInst *>(ptr); }
                    int64_t offset = 0;
                    if (gep != nullptr && get_gep_constant_offset(gep, offset)) {
                        // The immediate GEP index is only a complete address
                        // coordinate when the GEP projects directly from the
                        // allocation. For a nested GEP, equal root allocations
                        // and consecutive inner indices do not imply adjacent
                        // addresses: e.g. a[0][0] and a[1][1].
                        auto *base = gep->base();
                        auto *base_alloca =
                            base != nullptr && base->isa<AllocaInst>() ?
                                static_cast<AllocaInst *>(base) :
                                nullptr;
                        if (base_alloca != nullptr && base_alloca->is_local()) {
                            bool can_extend = !run.empty() &&
                                              base_alloca == current_alloca &&
                                              value_type == current_elem_type &&
                                              static_cast<uint64_t>(offset) ==
                                                  static_cast<uint64_t>(current_base_offset) + run.size() &&
                                              run.size() < max_factor;
                            if (!run.empty() && !can_extend) {
                                flush_run();
                            }
                            if (run.empty()) {
                                current_alloca = base_alloca;
                                current_elem_type = value_type;
                                current_base_offset = offset;
                                max_factor = get_slp_vector_factor(value_type);
                            }
                            run.emplace_back(store);
                            if (run.size() == max_factor) {
                                flush_run();
                            }
                            continue;
                        }
                    }
                }
            }
            if (!run.empty()) { flush_run(); }
        }
        if (!run.empty()) { flush_run(); }
    }
    return seeds;
}

[[nodiscard]] static size_t elementwise_arithmetic_operand_count(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::UNARY_MINUS:
        case ArithmeticOp::UNARY_BIT_NOT:
        case ArithmeticOp::SATURATE:
        case ArithmeticOp::ABS:
        case ArithmeticOp::CLZ:
        case ArithmeticOp::CTZ:
        case ArithmeticOp::POPCOUNT:
        case ArithmeticOp::REVERSE:
        case ArithmeticOp::ACOS:
        case ArithmeticOp::ACOSH:
        case ArithmeticOp::ASIN:
        case ArithmeticOp::ASINH:
        case ArithmeticOp::ATAN:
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
        case ArithmeticOp::SIN_2PI:
        case ArithmeticOp::COS_2PI:
        case ArithmeticOp::EXPM1: return 1u;
        case ArithmeticOp::BINARY_ADD:
        case ArithmeticOp::BINARY_SUB:
        case ArithmeticOp::BINARY_MUL:
        case ArithmeticOp::BINARY_DIV:
        case ArithmeticOp::BINARY_MOD:
        case ArithmeticOp::BINARY_BIT_AND:
        case ArithmeticOp::BINARY_BIT_OR:
        case ArithmeticOp::BINARY_BIT_XOR:
        case ArithmeticOp::BINARY_SHIFT_LEFT:
        case ArithmeticOp::BINARY_SHIFT_RIGHT:
        case ArithmeticOp::BINARY_ROTATE_LEFT:
        case ArithmeticOp::BINARY_ROTATE_RIGHT:
        case ArithmeticOp::STEP:
        case ArithmeticOp::MIN:
        case ArithmeticOp::MAX:
        case ArithmeticOp::ATAN2:
        case ArithmeticOp::POW:
        case ArithmeticOp::POW_INT:
        case ArithmeticOp::LDEXP:
        case ArithmeticOp::COPYSIGN: return 2u;
        case ArithmeticOp::SELECT:
        case ArithmeticOp::CLAMP:
        case ArithmeticOp::LERP:
        case ArithmeticOp::SMOOTHSTEP:
        case ArithmeticOp::FMA:
            return 3u;
        default: return 0u;
    }
}

[[nodiscard]] static bool has_single_store_use(Instruction *instruction, StoreInst *store) noexcept {
    size_t use_count = 0u;
    for (auto *use : instruction->use_list()) {
        if (use->user() != store) { return false; }
        use_count++;
    }
    return use_count == 1u;
}

[[nodiscard]] static bool collect_vectorizable_roots(
    FunctionDefinition *def,
    const luisa::vector<StoreInst *> &stores,
    luisa::vector<Instruction *> &roots) noexcept {
    if (stores.size() < 2u || stores.size() > 4u) { return false; }
    roots.clear();
    roots.reserve(stores.size());
    detail::DensePointerSet<Instruction *> unique_roots;
    for (auto *store : stores) {
        auto *value = store->value();
        if (value == nullptr || !value->isa<Instruction>()) { return false; }
        auto *root = static_cast<Instruction *>(value);
        if (!root->is_linked() || root->parent_function() != def ||
            !unique_roots.emplace(root).second ||
            !has_single_store_use(root, store)) {
            return false;
        }
        roots.emplace_back(root);
    }
    auto *first = roots.front();
    auto tag = first->derived_instruction_tag();
    if (tag != DerivedInstructionTag::ARITHMETIC && tag != DerivedInstructionTag::CAST) { return false; }
    auto *result_type = first->type();
    if (result_type == nullptr || !result_type->is_arithmetic()) { return false; }
    for (auto *root : roots) {
        if (root->derived_instruction_tag() != tag ||
            root->type() != result_type ||
            root->operand_count() != first->operand_count()) {
            return false;
        }
    }
    if (tag == DerivedInstructionTag::ARITHMETIC) {
        auto op = static_cast<ArithmeticInst *>(first)->op();
        auto operand_count = elementwise_arithmetic_operand_count(op);
        if (operand_count == 0u || first->operand_count() != operand_count) { return false; }
        for (auto *root : roots) {
            if (static_cast<ArithmeticInst *>(root)->op() != op) { return false; }
        }
    } else {
        if (first->operand_count() != 1u) { return false; }
        auto op = static_cast<CastInst *>(first)->op();
        if (op != CastOp::STATIC_CAST && op != CastOp::BITWISE_CAST) { return false; }
        for (auto *root : roots) {
            if (static_cast<CastInst *>(root)->op() != op) { return false; }
        }
    }
    for (size_t operand_index = 0u; operand_index < first->operand_count(); operand_index++) {
        auto *operand_type = first->operand(operand_index)->type();
        if (operand_type == nullptr || !operand_type->is_scalar()) { return false; }
        for (auto *root : roots) {
            auto *operand = root->operand(operand_index);
            if (operand == nullptr || operand->is_lvalue() || operand->type() != operand_type) { return false; }
        }
    }
    return true;
}

[[nodiscard]] static bool vectorize_store_seed(
    FunctionDefinition *def,
    const luisa::vector<StoreInst *> &stores) noexcept {
    luisa::vector<Instruction *> roots;
    if (!collect_vectorizable_roots(def, stores, roots)) { return false; }
    auto *first = roots.front();
    auto lane_count = stores.size();
    auto *vector_type = Type::vector(first->type(), lane_count);
    if (vector_type == nullptr) { return false; }
    luisa::vector<const Type *> operand_vector_types;
    operand_vector_types.reserve(first->operand_count());
    for (size_t operand_index = 0u; operand_index < first->operand_count(); operand_index++) {
        auto *operand_vector_type = Type::vector(first->operand(operand_index)->type(), lane_count);
        if (operand_vector_type == nullptr) { return false; }
        operand_vector_types.emplace_back(operand_vector_type);
    }
    XIRBuilder builder;
    builder.set_insertion_point(stores.front()->prev());
    luisa::vector<Value *> vector_operands;
    vector_operands.reserve(first->operand_count());
    for (size_t operand_index = 0u; operand_index < first->operand_count(); operand_index++) {
        luisa::vector<Value *> scalar_operands;
        scalar_operands.reserve(lane_count);
        for (auto *root : roots) {
            scalar_operands.emplace_back(root->operand(operand_index));
        }
        vector_operands.emplace_back(
            builder.call(operand_vector_types[operand_index], ArithmeticOp::AGGREGATE, scalar_operands));
    }
    Instruction *vectorized = nullptr;
    if (first->isa<ArithmeticInst>()) {
        vectorized = builder.call(
            vector_type, static_cast<ArithmeticInst *>(first)->op(), vector_operands);
    } else {
        vectorized = builder.cast_(
            vector_type, static_cast<CastInst *>(first)->op(), vector_operands.front());
    }
    auto *module = def->parent_module();
    for (size_t lane = 0u; lane < lane_count; lane++) {
        auto lane_index = static_cast<uint32_t>(lane);
        auto *index = module->create_constant(Type::of<uint32_t>(), &lane_index);
        auto *extract = builder.call(
            first->type(), ArithmeticOp::EXTRACT, {vectorized, index});
        // The extract is the semantic replacement of this lane's scalar
        // producer. Preserve lane-local source and transformation metadata
        // there instead of collapsing all metadata onto the vector operation.
        for (auto *metadata : roots[lane]->metadata_list()) {
            extract->metadata_list().push_front(metadata->clone());
        }
        stores[lane]->set_value(extract);
    }
    for (auto *root : roots) {
        static_cast<void>(root->remove_self());
    }
    return true;
}

// ---------------------------------------------------------------------------
// Upgraded bottom-up cost-gated SLP machinery
// ---------------------------------------------------------------------------

namespace slp_upgrade_detail {

[[nodiscard]] static bool instruction_has_metadata(const Instruction *inst) noexcept {
    return inst != nullptr && !inst->metadata_list().empty();
}

static void clone_metadata_onto(const Instruction *from, Instruction *to) noexcept {
    if (from == nullptr || to == nullptr) { return; }
    auto has_tag = [&](DerivedMetadataTag tag) noexcept {
        for (auto *existing : to->metadata_list()) {
            if (existing != nullptr &&
                existing->derived_metadata_tag() == tag) {
                return true;
            }
        }
        return false;
    };
    for (auto *md : from->metadata_list()) {
        if (md != nullptr && !has_tag(md->derived_metadata_tag())) {
            to->metadata_list().push_front(md->clone());
        }
    }
}

[[nodiscard]] static bool decode_integer_constant(Constant *constant, int64_t &value) noexcept {
    return get_constant_int_value(constant, value);
}

// Pure lane-wise arithmetic whitelist (same contract as vector-combine):
// cross-lane ops, matrices, aggregate ops, and trapping DIV/MOD are excluded.
[[nodiscard]] static bool is_lane_wise_pure_op(ArithmeticOp op) noexcept {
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
        case ArithmeticOp::LDEXP:
        case ArithmeticOp::FMA:
        case ArithmeticOp::COPYSIGN:
            return true;
        default:
            return false;
    }
}

[[nodiscard]] static bool op_allows_scalar_broadcast(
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

[[nodiscard]] static bool is_numeric_scalar_type(const Type *type) noexcept {
    if (type == nullptr || !type->is_scalar()) { return false; }
    if (!(type->is_int() || type->is_uint() || type->is_float())) { return false; }
    return !type->is_quantized();
}

[[nodiscard]] static bool is_packed_16bit_type(const Type *type) noexcept {
    return type != nullptr &&
           (type->is_float16() || type->is_int16() || type->is_uint16());
}

[[nodiscard]] static bool is_floating_type(const Type *type) noexcept {
    return type != nullptr && type->is_float();
}

[[nodiscard]] static bool can_make_constant_vector(const Type *vec_type, uint32_t lanes) noexcept {
    if (vec_type == nullptr || !vec_type->is_vector()) { return false; }
    auto *elem = vec_type->element();
    if (elem == nullptr || !elem->is_scalar() || elem->is_bool()) { return false; }
    if (vec_type->dimension() != lanes) { return false; }
    return vec_type->size() == elem->size() * static_cast<size_t>(lanes);
}

[[nodiscard]] static Constant *make_constant_vector(
    Module *module, const Type *vec_type,
    const luisa::vector<Value *> &lanes) noexcept {
    if (module == nullptr || !can_make_constant_vector(vec_type, static_cast<uint32_t>(lanes.size()))) {
        return nullptr;
    }
    auto *elem = vec_type->element();
    auto elem_size = elem->size();
    luisa::vector<std::byte> bytes(vec_type->size());
    for (size_t i = 0u; i < lanes.size(); ++i) {
        auto *value = lanes[i];
        if (value == nullptr || !value->isa<Constant>()) { return nullptr; }
        auto *c = static_cast<Constant *>(value);
        if (c->type() != elem) { return nullptr; }
        std::memcpy(bytes.data() + i * elem_size, c->data(), elem_size);
    }
    return module->create_constant(vec_type, bytes.data());
}

struct PassContext {
    Module *module{nullptr};
    FunctionDefinition *def{nullptr};
    const SLPVectorizationOptions &options;
    TransformCostEstimator cost;
    SLPVectorizationInfo &info;
    luisa::vector<ManagedPtr<Instruction>> removed_storage;

    PassContext(Module *mod, FunctionDefinition *definition,
                const SLPVectorizationOptions &opts,
                SLPVectorizationInfo &result) noexcept
        : module{mod}, def{definition}, options{opts},
          cost{opts.target_policy}, info{result} {}
};

// Instructions that split a basic block into independent scheduling
// segments: SLP trees and store chains never cross coroutine transitions,
// barriers/warp ops, atomics, calls, volatile/stateful resource ops, or any
// memory-effect instruction (memory hazards).
[[nodiscard]] static bool splits_scheduling_segment(Instruction *inst) noexcept {
    if (inst == nullptr) { return true; }
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::AWAIT:
        case DerivedInstructionTag::ASYNC:
        case DerivedInstructionTag::SPAWN:
        case DerivedInstructionTag::JOIN:
        case DerivedInstructionTag::CORO_SUSPEND:
        case DerivedInstructionTag::CORO_RESUME:
        case DerivedInstructionTag::CORO_TERMINATE:
        case DerivedInstructionTag::THREAD_GROUP:
        case DerivedInstructionTag::ATOMIC:
        case DerivedInstructionTag::CALL:
        case DerivedInstructionTag::PRINT:
        case DerivedInstructionTag::DEBUG_BREAK:
        case DerivedInstructionTag::ASSERT:
        case DerivedInstructionTag::ASSUME:
        case DerivedInstructionTag::AUTODIFF_SCOPE:
        case DerivedInstructionTag::AUTODIFF_INTRINSIC:
        case DerivedInstructionTag::RAY_QUERY_LOOP:
        case DerivedInstructionTag::RAY_QUERY_DISPATCH:
        case DerivedInstructionTag::RAY_QUERY_OBJECT_READ:
        case DerivedInstructionTag::RAY_QUERY_OBJECT_WRITE:
        case DerivedInstructionTag::RAY_QUERY_PIPELINE:
        case DerivedInstructionTag::RESOURCE_READ:
        case DerivedInstructionTag::RESOURCE_WRITE:
        case DerivedInstructionTag::RESOURCE_QUERY:
        case DerivedInstructionTag::CLOCK:
            return true;
        default:
            break;
    }
    // Ordinary pure lane-wise ALU may move across local/global loads and
    // stores (no aliasing or synchronization effect); only volatile or
    // otherwise stateful instructions split a scheduling segment.
    return get_memory_info(inst).is_volatile;
}

struct BlockSnapshot {
    BasicBlock *block{nullptr};
    luisa::vector<Instruction *> instructions;
    detail::DensePointerMap<const Instruction *, uint32_t> position;
    detail::DensePointerMap<const Instruction *, uint32_t> segment;
};

[[nodiscard]] static BlockSnapshot snapshot_block(BasicBlock *block) noexcept {
    BlockSnapshot snapshot;
    snapshot.block = block;
    uint32_t index = 0u;
    uint32_t segment = 0u;
    for (auto *inst : block->instructions()) {
        snapshot.instructions.emplace_back(inst);
        snapshot.position.emplace(inst, index++);
        snapshot.segment.emplace(inst, segment);
        if (splits_scheduling_segment(inst)) {
            ++segment;
        }
    }
    return snapshot;
}


enum class VecNodeKind : uint8_t {
    DIRECT_SCALAR,
    SPLAT,
    REUSE_VECTOR,
    CONSTANT_VECTOR,
    GATHER,
    OP,
};

struct VecNode {
    VecNodeKind kind{VecNodeKind::GATHER};
    const Type *vector_type{nullptr};
    Value *source{nullptr};
    bool constant_as_aggregate{false};
    ArithmeticOp op{ArithmeticOp::BINARY_ADD};
    bool mixed_add_sub{false};
    uint64_t sub_mask{0u};
    luisa::vector<VecNode *> operands;
    luisa::vector<Value *> lane_values;
    luisa::vector<Instruction *> absorbed_scalar_ops;
    luisa::vector<Instruction *> absorbed_extracts;
};

struct BuildContext {
    Module *module{nullptr};
    BasicBlock *block{nullptr};
    const TransformCostEstimator *cost{nullptr};
    uint32_t lanes{0u};
    uint32_t budget{256u};
    bool failed{false};
    luisa::vector<luisa::unique_ptr<VecNode>> pool;

    [[nodiscard]] VecNode *make_node() noexcept {
        if (budget == 0u) {
            failed = true;
            return nullptr;
        }
        --budget;
        pool.emplace_back(luisa::make_unique<VecNode>());
        return pool.back().get();
    }
};

[[nodiscard]] static bool is_linked_instruction(Value *value, BasicBlock *block) noexcept {
    if (value == nullptr || !value->isa<Instruction>()) { return false; }
    auto *inst = static_cast<Instruction *>(value);
    return inst->is_linked() && inst->parent_block() == block;
}

[[nodiscard]] static bool match_sequential_extracts(
    BuildContext &ctx, const luisa::vector<Value *> &lanes,
    Value *&source_out,
    luisa::vector<Instruction *> &extracts_out) noexcept {
    auto L = ctx.lanes;
    auto *scalar_type = lanes.front()->type();
    Value *source = nullptr;
    for (uint32_t i = 0u; i < L; ++i) {
        auto *value = lanes[i];
        if (!is_linked_instruction(value, ctx.block)) { return false; }
        auto *inst = static_cast<Instruction *>(value);
        if (!inst->isa<ArithmeticInst>()) { return false; }
        auto *arith = static_cast<ArithmeticInst *>(inst);
        if (arith->op() != ArithmeticOp::EXTRACT ||
            arith->operand_count() != 2u ||
            arith->type() != scalar_type) {
            return false;
        }
        auto *src = arith->operand(0u);
        if (src == nullptr || src->type() == nullptr ||
            !src->type()->is_vector() ||
            src->type()->dimension() != L ||
            src->type()->element() != scalar_type) {
            return false;
        }
        uint64_t lane = 0u;
        if (!try_decode_constant_nonnegative_integer(arith->operand(1u), lane) ||
            lane != i) {
            return false;
        }
        if (i == 0u) {
            source = src;
        } else if (src != source) {
            return false;
        }
        extracts_out.emplace_back(inst);
    }
    source_out = source;
    return source != nullptr;
}

[[nodiscard]] static VecNode *build_vector_node(
    BuildContext &ctx, const luisa::vector<Value *> &lanes, uint32_t depth) noexcept {
    if (ctx.failed || depth > 32u) {
        ctx.failed = true;
        return nullptr;
    }
    auto L = ctx.lanes;
    if (lanes.size() != L) { return nullptr; }
    for (auto *v : lanes) {
        if (v == nullptr || v->type() == nullptr || !v->type()->is_scalar()) {
            return nullptr;
        }
    }
    auto *scalar_type = lanes.front()->type();
    for (auto *v : lanes) {
        if (v->type() != scalar_type) { return nullptr; }
    }
    auto *vec_type = Type::vector(scalar_type, L);
    if (vec_type == nullptr ||
        !ctx.cost->is_legal_vector_type(scalar_type, L)) {
        return nullptr;
    }

    // 1. Splat: all lanes are the same scalar value.
    {
        auto all_same = true;
        for (uint32_t i = 1u; i < L; ++i) {
            if (lanes[i] != lanes[0]) {
                all_same = false;
                break;
            }
        }
        if (all_same) {
            auto *node = ctx.make_node();
            if (node == nullptr) { return nullptr; }
            node->vector_type = vec_type;
            node->lane_values = lanes;
            if (lanes[0]->isa<Constant>() &&
                can_make_constant_vector(vec_type, L)) {
                node->kind = VecNodeKind::CONSTANT_VECTOR;
                node->constant_as_aggregate = false;
                node->source = lanes[0];
            } else {
                node->kind = VecNodeKind::SPLAT;
                node->source = lanes[0];
            }
            return node;
        }
    }

    // 2. Reuse a vector when every lane is EXTRACT(v, lane).
    {
        Value *source = nullptr;
        luisa::vector<Instruction *> extracts;
        if (match_sequential_extracts(ctx, lanes, source, extracts)) {
            auto *node = ctx.make_node();
            if (node == nullptr) { return nullptr; }
            node->kind = VecNodeKind::REUSE_VECTOR;
            node->source = source;
            node->vector_type = vec_type;
            node->lane_values = lanes;
            node->absorbed_extracts = std::move(extracts);
            return node;
        }
    }

    // 3. Lane-wise op tree (including compatible ADD/SUB alternation).
    {
        auto all_arith = true;
        for (auto *v : lanes) {
            if (!is_linked_instruction(v, ctx.block) ||
                !static_cast<Instruction *>(v)->isa<ArithmeticInst>()) {
                all_arith = false;
                break;
            }
        }
        if (all_arith) {
            auto *first = static_cast<ArithmeticInst *>(lanes[0]);
            auto op = first->op();
            auto same_op = true;
            for (uint32_t i = 1u; i < L; ++i) {
                if (static_cast<ArithmeticInst *>(lanes[i])->op() != op) {
                    same_op = false;
                    break;
                }
            }
            auto mixed_add_sub = false;
            auto effective_op = op;
            if (!same_op) {
                auto all_add_sub = true;
                for (auto *v : lanes) {
                    auto lane_op = static_cast<ArithmeticInst *>(v)->op();
                    if (lane_op != ArithmeticOp::BINARY_ADD &&
                        lane_op != ArithmeticOp::BINARY_SUB) {
                        all_add_sub = false;
                        break;
                    }
                }
                if (all_add_sub) {
                    mixed_add_sub = true;
                    effective_op = ArithmeticOp::BINARY_ADD;
                }
            }
            auto op_ok = (same_op && is_lane_wise_pure_op(effective_op)) ||
                         (mixed_add_sub && !same_op);
            if (op_ok) {
                auto arity = first->operand_count();
                auto uniform = arity >= 1u && arity <= 3u;
                if (uniform && mixed_add_sub && arity != 2u) { uniform = false; }
                if (uniform) {
                    for (auto *v : lanes) {
                        auto *inst = static_cast<ArithmeticInst *>(v);
                        if (inst->type() != scalar_type ||
                            inst->operand_count() != arity) {
                            uniform = false;
                            break;
                        }
                        if (mixed_add_sub) {
                            if (inst->op() != ArithmeticOp::BINARY_ADD &&
                                inst->op() != ArithmeticOp::BINARY_SUB) {
                                uniform = false;
                                break;
                            }
                        } else if (inst->op() != op) {
                            uniform = false;
                            break;
                        }
                        for (size_t p = 0u; p < arity; ++p) {
                            auto *operand = inst->operand(p);
                            if (operand == nullptr || operand->type() == nullptr ||
                                !operand->type()->is_scalar()) {
                                uniform = false;
                                break;
                            }
                            if (p > 0u && operand->type() != inst->operand(0u)->type()) {
                                // Mixed operand types are legal only for the
                                // few verifier-sanctioned ops; check across
                                // lanes position-wise instead below.
                            }
                        }
                        if (!uniform) { break; }
                    }
                }
                if (uniform) {
                    // Check operand types position-wise across lanes.
                    for (size_t p = 0u; p < arity && uniform; ++p) {
                        auto *operand_type = static_cast<ArithmeticInst *>(lanes[0])->operand(p)->type();
                        for (auto *v : lanes) {
                            auto *operand = static_cast<ArithmeticInst *>(v)->operand(p);
                            if (operand == nullptr || operand->type() != operand_type) {
                                uniform = false;
                                break;
                            }
                        }
                    }
                }
                if (uniform) {
                    luisa::vector<VecNode *> children;
                    children.reserve(arity);
                    auto operands_ok = true;
                    for (size_t p = 0u; p < arity; ++p) {
                        luisa::vector<Value *> lane_operands;
                        lane_operands.reserve(L);
                        auto *operand_type = static_cast<ArithmeticInst *>(lanes[0])->operand(p)->type();
                        for (auto *v : lanes) {
                            lane_operands.emplace_back(
                                static_cast<ArithmeticInst *>(v)->operand(p));
                        }
                        auto all_same_operand = true;
                        for (uint32_t i = 1u; i < L; ++i) {
                            if (lane_operands[i] != lane_operands[0]) {
                                all_same_operand = false;
                                break;
                            }
                        }
                        if (all_same_operand &&
                            op_allows_scalar_broadcast(
                                effective_op, p, scalar_type, operand_type)) {
                            auto *node = ctx.make_node();
                            if (node == nullptr) { return nullptr; }
                            node->kind = VecNodeKind::DIRECT_SCALAR;
                            node->source = lane_operands[0];
                            node->lane_values = std::move(lane_operands);
                            children.emplace_back(node);
                            continue;
                        }
                        auto *child = build_vector_node(ctx, lane_operands, depth + 1u);
                        if (ctx.failed) { return nullptr; }
                        if (child == nullptr) {
                            operands_ok = false;
                            break;
                        }
                        children.emplace_back(child);
                    }
                    if (operands_ok) {
                        auto *node = ctx.make_node();
                        if (node == nullptr) { return nullptr; }
                        node->kind = VecNodeKind::OP;
                        node->vector_type = vec_type;
                        node->op = effective_op;
                        node->mixed_add_sub = mixed_add_sub;
                        if (mixed_add_sub) {
                            for (uint32_t i = 0u; i < L; ++i) {
                                if (static_cast<ArithmeticInst *>(lanes[i])->op() ==
                                    ArithmeticOp::BINARY_SUB) {
                                    node->sub_mask |= (uint64_t{1u} << i);
                                }
                            }
                        }
                        node->operands = std::move(children);
                        node->lane_values = lanes;
                        for (auto *v : lanes) {
                            node->absorbed_scalar_ops.emplace_back(
                                static_cast<Instruction *>(v));
                        }
                        return node;
                    }
                }
            }
        }
    }

    // 4. All-constant gather -> vector constant (or aggregate fallback).
    {
        auto all_constants = true;
        for (auto *v : lanes) {
            if (!v->isa<Constant>() || v->type() != scalar_type) {
                all_constants = false;
                break;
            }
        }
        if (all_constants) {
            auto *node = ctx.make_node();
            if (node == nullptr) { return nullptr; }
            node->kind = VecNodeKind::CONSTANT_VECTOR;
            node->vector_type = vec_type;
            node->lane_values = lanes;
            node->source = lanes[0];
            node->constant_as_aggregate = !can_make_constant_vector(vec_type, L);
            return node;
        }
    }

    // 5. External scalar gather.
    auto *node = ctx.make_node();
    if (node == nullptr) { return nullptr; }
    node->kind = VecNodeKind::GATHER;
    node->vector_type = vec_type;
    node->lane_values = lanes;
    return node;
}

static void collect_tree_nodes(VecNode *node,
                               luisa::vector<VecNode *> &nodes) noexcept {
    if (node == nullptr) { return; }
    for (auto *child : node->operands) {
        collect_tree_nodes(child, nodes);
    }
    nodes.emplace_back(node);
}

struct TreeCost {
    uint32_t new_cost{0u};
    uint32_t extra_slots{0u};
};

[[nodiscard]] static bool evaluate_tree_cost(
    BuildContext &ctx, VecNode *node, TreeCost &out) noexcept {
    if (node == nullptr) { return false; }
    switch (node->kind) {
        case VecNodeKind::DIRECT_SCALAR:
        case VecNodeKind::REUSE_VECTOR:
            return true;
        case VecNodeKind::CONSTANT_VECTOR:
            if (node->constant_as_aggregate) {
                out.new_cost += ctx.cost->insert_cost(1u);
                out.extra_slots += ctx.cost->register_slots_32b(node->vector_type);
            }
            return true;
        case VecNodeKind::SPLAT:
            out.new_cost += ctx.cost->insert_cost(1u);
            out.extra_slots += ctx.cost->register_slots_32b(node->vector_type);
            return true;
        case VecNodeKind::GATHER:
            out.new_cost += ctx.cost->gather_cost(ctx.lanes);
            out.extra_slots += ctx.cost->register_slots_32b(node->vector_type);
            return true;
        case VecNodeKind::OP: {
            for (auto *child : node->operands) {
                if (child == nullptr) { return false; }
                if (child->kind == VecNodeKind::DIRECT_SCALAR) { continue; }
                if (!evaluate_tree_cost(ctx, child, out)) { return false; }
            }
            auto *elem = node->vector_type->element();
            auto slots = ctx.cost->register_slots_32b(node->vector_type);
            if (node->mixed_add_sub) {
                out.new_cost += ctx.cost->vector_op_cost(ArithmeticOp::BINARY_ADD, elem, ctx.lanes);
                out.new_cost += ctx.cost->vector_op_cost(ArithmeticOp::BINARY_SUB, elem, ctx.lanes);
                out.new_cost += ctx.cost->vector_op_cost(ArithmeticOp::SELECT, elem, ctx.lanes);
                auto *bool_vec = Type::vector(Type::of<bool>(), ctx.lanes);
                if (bool_vec == nullptr || !can_make_constant_vector(bool_vec, ctx.lanes)) {
                    out.new_cost += ctx.cost->insert_cost(1u);
                }
                out.extra_slots += slots * 2u;
            } else {
                out.new_cost += ctx.cost->vector_op_cost(node->op, elem, ctx.lanes);
                out.extra_slots += slots;
            }
            return true;
        }
    }
    return false;
}

[[nodiscard]] static bool node_creates_instruction(const VecNode *node) noexcept {
    if (node == nullptr) { return false; }
    switch (node->kind) {
        case VecNodeKind::DIRECT_SCALAR:
        case VecNodeKind::REUSE_VECTOR:
            return false;
        case VecNodeKind::CONSTANT_VECTOR:
            return node->constant_as_aggregate;
        case VecNodeKind::SPLAT:
        case VecNodeKind::GATHER:
        case VecNodeKind::OP:
            return true;
    }
    return false;
}

struct MaterializeState {
    XIRBuilder *builder{nullptr};
    Module *module{nullptr};
    uint32_t created_count{0u};
};

[[nodiscard]] static Value *materialize_node(
    BuildContext &ctx, MaterializeState &state, VecNode *node) noexcept {
    if (node == nullptr) { return nullptr; }
    switch (node->kind) {
        case VecNodeKind::DIRECT_SCALAR:
        case VecNodeKind::REUSE_VECTOR:
            return node->source;
        case VecNodeKind::CONSTANT_VECTOR: {
            if (!node->constant_as_aggregate) {
                if (auto *constant = make_constant_vector(
                        state.module, node->vector_type, node->lane_values)) {
                    return constant;
                }
            }
            luisa::vector<Value *> operands = node->lane_values;
            auto *aggregate = state.builder->call(
                node->vector_type, ArithmeticOp::AGGREGATE, operands);
            state.created_count++;
            return aggregate;
        }
        case VecNodeKind::SPLAT: {
            luisa::vector<Value *> operands(ctx.lanes, node->source);
            auto *aggregate = state.builder->call(
                node->vector_type, ArithmeticOp::AGGREGATE, operands);
            state.created_count++;
            return aggregate;
        }
        case VecNodeKind::GATHER: {
            luisa::vector<Value *> operands = node->lane_values;
            auto *aggregate = state.builder->call(
                node->vector_type, ArithmeticOp::AGGREGATE, operands);
            state.created_count++;
            return aggregate;
        }
        case VecNodeKind::OP: {
            luisa::vector<Value *> operands;
            operands.reserve(node->operands.size());
            for (auto *child : node->operands) {
                auto *value = materialize_node(ctx, state, child);
                if (value == nullptr) { return nullptr; }
                operands.emplace_back(value);
            }
            if (node->mixed_add_sub) {
                auto *add_value = state.builder->call(
                    node->vector_type, ArithmeticOp::BINARY_ADD, operands);
                state.created_count++;
                auto *sub_value = state.builder->call(
                    node->vector_type, ArithmeticOp::BINARY_SUB, operands);
                state.created_count++;
                Value *condition = nullptr;
                auto *bool_scalar = Type::of<bool>();
                auto *bool_vec = Type::vector(bool_scalar, ctx.lanes);
                if (bool_vec != nullptr &&
                    bool_vec->size() == bool_scalar->size() * ctx.lanes) {
                    bool bits[4] = {false, false, false, false};
                    for (uint32_t i = 0u; i < ctx.lanes; ++i) {
                        bits[i] = ((node->sub_mask >> i) & 1u) == 0u;
                    }
                    condition = state.module->create_constant(bool_vec, bits);
                }
                if (condition == nullptr) {
                    luisa::vector<Value *> bool_lanes;
                    bool_lanes.reserve(ctx.lanes);
                    for (uint32_t i = 0u; i < ctx.lanes; ++i) {
                        bool bit = ((node->sub_mask >> i) & 1u) == 0u;
                        bool_lanes.emplace_back(
                            state.module->create_constant(bool_scalar, &bit));
                    }
                    condition = state.builder->call(
                        bool_vec, ArithmeticOp::AGGREGATE, bool_lanes);
                    state.created_count++;
                }
                auto *select_inst = state.builder->call(
                    node->vector_type, ArithmeticOp::SELECT,
                    {sub_value, add_value, condition});
                state.created_count++;
                return select_inst;
            }
            auto *result = state.builder->call(
                node->vector_type, node->op, operands);
            state.created_count++;
            return result;
        }
    }
    return nullptr;
}

struct CandidateSet {
    luisa::vector<Instruction *> list;
    detail::DensePointerSet<Instruction *> set;
    detail::DensePointerSet<Instruction *> always_erase;
    detail::DensePointerSet<Instruction *> ignore_use_users;

    void add(Instruction *inst) noexcept {
        if (inst == nullptr) { return; }
        if (set.emplace(inst).second) {
            list.emplace_back(inst);
        }
    }
};

[[nodiscard]] static bool candidate_set_in_segment(
    const BlockSnapshot &snapshot, const CandidateSet &candidates,
    uint32_t segment) noexcept {
    for (auto *inst : candidates.list) {
        if (inst == nullptr) { continue; }
        auto it = snapshot.segment.find(inst);
        if (it == snapshot.segment.end() || it->second != segment) {
            return false;
        }
    }
    return true;
}

static void collect_tree_candidates(
    VecNode *node, CandidateSet &candidates) noexcept {
    luisa::vector<VecNode *> nodes;
    collect_tree_nodes(node, nodes);
    for (auto *n : nodes) {
        for (auto *inst : n->absorbed_scalar_ops) {
            candidates.add(inst);
        }
        for (auto *inst : n->absorbed_extracts) {
            candidates.add(inst);
        }
    }
}

static void finalize_candidate_set(CandidateSet &candidates) noexcept {
    bool changed = true;
    luisa::vector<Instruction *> removals;
    while (changed) {
        changed = false;
        removals.clear();
        for (auto *inst : candidates.list) {
            if (!candidates.set.contains(inst)) { continue; }
            if (!inst->is_linked()) {
                removals.emplace_back(inst);
                continue;
            }
            if (candidates.always_erase.contains(inst)) { continue; }
            if (!inst->metadata_list().empty()) {
                removals.emplace_back(inst);
                continue;
            }
            auto external = false;
            for (auto *use : inst->use_list()) {
                auto *user = use->user();
                if (user == nullptr || !user->isa<Instruction>()) {
                    external = true;
                    break;
                }
                auto *user_inst = static_cast<Instruction *>(user);
                if (candidates.ignore_use_users.contains(user_inst)) { continue; }
                if (!candidates.set.contains(user_inst)) {
                    external = true;
                    break;
                }
            }
            if (external) { removals.emplace_back(inst); }
        }
        for (auto *inst : removals) {
            if (candidates.set.erase(inst) != 0u) { changed = true; }
        }
    }
}

[[nodiscard]] static uint32_t candidate_saved_cost(
    const CandidateSet &candidates,
    const TransformCostEstimator &cost) noexcept {
    uint32_t total = 0u;
    for (auto *inst : candidates.list) {
        if (!candidates.set.contains(inst) || !inst->is_linked()) { continue; }
        if (inst->isa<ArithmeticInst>()) {
            auto *arith = static_cast<ArithmeticInst *>(inst);
            switch (arith->op()) {
                case ArithmeticOp::EXTRACT:
                    total += cost.extract_cost(1u);
                    break;
                case ArithmeticOp::AGGREGATE:
                case ArithmeticOp::INSERT:
                    total += cost.insert_cost(1u);
                    break;
                default: {
                    auto *type = arith->type();
                    if (type != nullptr && type->is_vector()) { type = type->element(); }
                    total += cost.scalar_op_cost(arith->op(), type);
                    break;
                }
            }
        } else if (inst->isa<CastInst>()) {
            total += cost.scalar_op_cost(ArithmeticOp::BINARY_ADD, inst->type());
        }
    }
    return total;
}

static void erase_candidates(
    PassContext &ctx, const CandidateSet &candidates,
    const detail::DensePointerSet<Instruction *> &metadata_safe) noexcept {
    bool progress = true;
    while (progress) {
        progress = false;
        for (auto *inst : candidates.list) {
            if (!inst->is_linked() || !candidates.set.contains(inst)) { continue; }
            if (!inst->use_list().empty()) { continue; }
            if (!inst->metadata_list().empty() &&
                !metadata_safe.contains(inst)) {
                continue;
            }
            if (!get_memory_info(inst).is_removable_if_unused()) { continue; }
            auto removed = inst->remove_self();
            if (removed != nullptr) {
                ctx.removed_storage.emplace_back(std::move(removed));
                progress = true;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Resource-write (BYTE_BUFFER_WRITE / DEVICE_ADDRESS_WRITE) store seeds
// ---------------------------------------------------------------------------

struct WriteOffset {
    Value *base{nullptr};
    int64_t offset{0};
    const Type *type{nullptr};
};

[[nodiscard]] static bool match_offset_expr(
    Value *value, WriteOffset &out) noexcept {
    if (value == nullptr || value->type() == nullptr) { return false; }
    out.type = value->type();
    if (value->isa<Constant>()) {
        int64_t constant = 0;
        if (!decode_integer_constant(static_cast<Constant *>(value), constant)) {
            return false;
        }
        out.base = nullptr;
        out.offset = constant;
        return true;
    }
    if (value->isa<Instruction>()) {
        auto *inst = static_cast<Instruction *>(value);
        if (inst->isa<ArithmeticInst>()) {
            auto *arith = static_cast<ArithmeticInst *>(inst);
            if (arith->op() == ArithmeticOp::BINARY_ADD &&
                arith->operand_count() == 2u) {
                for (auto i = 0u; i < 2u; ++i) {
                    auto *other = arith->operand(1u - i);
                    if (other != nullptr && other->isa<Constant>()) {
                        int64_t constant = 0;
                        if (decode_integer_constant(
                                static_cast<Constant *>(other), constant)) {
                            out.base = arith->operand(i);
                            out.offset = constant;
                            return true;
                        }
                    }
                }
            }
        }
    }
    out.base = value;
    out.offset = 0;
    return true;
}

[[nodiscard]] static bool match_resource_write_chain(
    const luisa::vector<ResourceWriteInst *> &writes,
    ResourceWriteOp op, uint32_t lanes,
    uint32_t elem_size,
    luisa::vector<WriteOffset> &offsets_out) noexcept {
    if (writes.size() != lanes) { return false; }
    const bool is_device_address = op == ResourceWriteOp::DEVICE_ADDRESS_WRITE;
    const size_t expected_operands = is_device_address ? 2u : 3u;
    const size_t offset_idx = is_device_address ? 0u : 1u;
    const size_t value_idx = is_device_address ? 1u : 2u;
    offsets_out.clear();
    offsets_out.reserve(lanes);
    Value *resource = nullptr;
    Value *address_base = nullptr;
    for (uint32_t lane = 0u; lane < lanes; ++lane) {
        auto *write = writes[lane];
        if (write == nullptr || !write->is_linked()) { return false; }
        auto info = get_memory_info(write);
        if (!info.writes_memory() || info.is_volatile) { return false; }
        if (write->op() != op || write->operand_count() != expected_operands) {
            return false;
        }
        if (!is_device_address) {
            if (lane == 0u) { resource = write->operand(0u); }
            else if (write->operand(0u) != resource) { return false; }
        }
        auto *value = write->operand(value_idx);
        if (value == nullptr || value->type() == nullptr ||
            !value->type()->is_scalar() ||
            !is_numeric_scalar_type(value->type())) {
            return false;
        }
        WriteOffset offset;
        if (!match_offset_expr(write->operand(offset_idx), offset)) { return false; }
        if (offsets_out.empty()) {
            address_base = offset.base;
        } else {
            if (offset.base != address_base) { return false; }
            auto expected = offsets_out.back().offset +
                            static_cast<int64_t>(elem_size);
            if (offset.offset != expected) { return false; }
        }
        if (offset.type == nullptr ||
            !(offset.type->is_int() || offset.type->is_uint())) {
            return false;
        }
        offsets_out.emplace_back(offset);
        for (uint32_t prev = 0u; prev < lane; ++prev) {
            if (alias_analysis_query(writes[prev], write) ==
                AliasResult::MustAlias) {
                return false;
            }
        }
    }
    return true;
}

[[nodiscard]] static Value *top_level_lane_value(
    ResourceWriteInst *write) noexcept {
    if (write == nullptr) { return nullptr; }
    if (write->op() == ResourceWriteOp::DEVICE_ADDRESS_WRITE) {
        return write->operand_count() == 2u ? write->operand(1u) : nullptr;
    }
    return write->operand_count() == 3u ? write->operand(2u) : nullptr;
}

static void vectorize_resource_write_run(
    PassContext &ctx, const BlockSnapshot &snapshot,
    const luisa::vector<ResourceWriteInst *> &run,
    uint32_t vf, AlignmentAnalysis &alignment,
    bool &alignment_dirty) noexcept {
    if (run.size() < vf) { return; }
    auto *module = ctx.module;
    for (size_t start = 0u; start + vf <= run.size();) {
        if (alignment_dirty) {
            alignment.analyze(ctx.def, 64u);
            alignment_dirty = false;
        }
        luisa::vector<ResourceWriteInst *> writes;
        writes.reserve(vf);
        for (uint32_t lane = 0u; lane < vf; ++lane) {
            writes.emplace_back(run[start + lane]);
        }
        auto op = writes.front()->op();
        auto *value0 = top_level_lane_value(writes.front());
        auto *elem_type = value0 == nullptr ? nullptr : value0->type();
        if (elem_type == nullptr || !is_numeric_scalar_type(elem_type)) {
            start += vf;
            continue;
        }
        auto elem_size = static_cast<uint32_t>(elem_type->size());
        if (elem_size == 0u) {
            start += vf;
            continue;
        }
        auto *vec_type = Type::vector(elem_type, vf);
        if (vec_type == nullptr ||
            !ctx.cost.is_legal_vector_type(elem_type, vf)) {
            start += vf;
            continue;
        }
        auto values_ok = true;
        for (auto *write : writes) {
            auto *v = top_level_lane_value(write);
            if (v == nullptr || v->type() != elem_type) {
                values_ok = false;
                break;
            }
        }
        if (!values_ok) {
            start += vf;
            continue;
        }
        {
            luisa::vector<WriteOffset> offsets;
            if (!match_resource_write_chain(
                    writes, op, vf, elem_size, offsets)) {
                start += vf;
                continue;
            }
            auto span_bytes = static_cast<size_t>(elem_size) *
                              static_cast<size_t>(vf);
            auto required_align = vec_type->alignment();
            if (required_align == 0u ||
                (required_align & (required_align - 1u)) != 0u) {
                required_align = span_bytes;
            }
            auto *offset_type = offsets.front().type;
            auto *base = offsets.front().base;
            auto first_offset = offsets.front().offset;
            if (!alignment.is_aligned_and_nowrap_span(
                    base, first_offset, span_bytes, required_align,
                    offset_type, writes.front())) {
                start += vf;
                continue;
            }
            BuildContext build_ctx{
                .module = module,
                .block = snapshot.block,
                .cost = &ctx.cost,
                .lanes = vf};
            luisa::vector<Value *> lane_values;
            lane_values.reserve(vf);
            for (auto *write : writes) {
                lane_values.emplace_back(top_level_lane_value(write));
            }
            auto *node = build_vector_node(build_ctx, lane_values, 0u);
            if (node == nullptr || build_ctx.failed) {
                start += vf;
                continue;
            }
            TreeCost tree_cost;
            if (!evaluate_tree_cost(build_ctx, node, tree_cost)) {
                start += vf;
                continue;
            }
            CandidateSet candidates;
            collect_tree_candidates(node, candidates);
            for (auto *write : writes) {
                candidates.ignore_use_users.emplace(write);
            }
            auto write_it = snapshot.segment.find(writes.front());
            if (write_it == snapshot.segment.end() ||
                !candidate_set_in_segment(
                    snapshot, candidates, write_it->second)) {
                ctx.info.rejected_candidate_count++;
                start += vf;
                continue;
            }
            finalize_candidate_set(candidates);
            auto saved = candidate_saved_cost(candidates, ctx.cost);
            auto old_total = saved + vf * ctx.cost.scalar_memory_cost(elem_type);
            auto new_total = tree_cost.new_cost +
                             ctx.cost.vector_memory_cost(elem_type, vf);
          if (new_total >= old_total ||
              tree_cost.extra_slots >
                  ctx.options.target_policy.max_live_reg_increase_32b) {
              ctx.info.rejected_candidate_count++;
              start += vf;
              continue;
          }
            // Materialize the vector value and single vector resource write at
            // the last write's position so every lane's operands dominate it.
            XIRBuilder builder;
            builder.set_insertion_point(writes.back());
            MaterializeState materialize{.builder = &builder, .module = module};
            auto *vector_value = materialize_node(build_ctx, materialize, node);
            if (vector_value == nullptr ||
                vector_value->type() != vec_type) {
                start += vf;
                continue;
            }
            luisa::vector<Value *> operands;
            operands.reserve(3u);
            if (op == ResourceWriteOp::BYTE_BUFFER_WRITE) {
                operands.emplace_back(writes.front()->operand(0u));
                operands.emplace_back(writes.front()->operand(1u));
                operands.emplace_back(vector_value);
            } else {
                // DEVICE_ADDRESS_WRITE: (address, value)
                operands.emplace_back(writes.front()->operand(0u));
                operands.emplace_back(vector_value);
            }
            builder.call(op, luisa::span<Value *const>{
                                 operands.data(), operands.size()});
            for (auto *write : writes) {
                auto removed = write->remove_self();
                if (removed != nullptr) {
                    ctx.removed_storage.emplace_back(std::move(removed));
                }
            }
            detail::DensePointerSet<Instruction *> metadata_safe;
            erase_candidates(ctx, candidates, metadata_safe);
            ctx.info.vectorized_tree_count++;
            ctx.info.vectorized_inst_count += materialize.created_count;
            // Defer the alignment rebuild until another candidate actually
            // needs it (avoids O(B * mutations) full-function analyses).
            alignment_dirty = true;
            start += vf;
        }
    }
}

static void vectorize_resource_write_seeds(
    PassContext &ctx) noexcept {
    AlignmentAnalysis alignment;
    bool alignment_ready = false;
    bool alignment_dirty = false;
    for (auto *block : ctx.def->basic_blocks()) {
        for (;;) {
            // Re-snapshot after each mutation to keep positions accurate.
            auto snapshot = snapshot_block(block);
            luisa::vector<ResourceWriteInst *> run;
            ResourceWriteOp run_op{ResourceWriteOp::BUFFER_WRITE};
            const Type *run_type = nullptr;
            auto changed_in_block = false;
            auto flush = [&]() noexcept {
                if (run.size() >= 2u) {
                    auto *elem = run_type;
                    auto vf = elem == nullptr ? 0u : get_slp_vector_factor(elem);
                    if (ctx.options.target_policy.max_vector_lanes < vf) {
                        vf = ctx.options.target_policy.max_vector_lanes;
                    }
                    if (vf == 3u) { vf = 2u; }
                    if (vf == 2u || vf == 4u) {
                        if (!alignment_ready || alignment_dirty) {
                            alignment.analyze(ctx.def, 64u);
                            alignment_ready = true;
                            alignment_dirty = false;
                        }
                        auto before_tree = ctx.info.vectorized_tree_count;
                        vectorize_resource_write_run(
                            ctx, snapshot, run, vf, alignment,
                            alignment_dirty);
                        changed_in_block =
                            changed_in_block ||
                            ctx.info.vectorized_tree_count != before_tree;
                    }
                }
                run.clear();
                run_type = nullptr;
            };
            for (auto *inst : snapshot.instructions) {
                ResourceWriteInst *write = nullptr;
                if (inst->isa<ResourceWriteInst>()) {
                    write = static_cast<ResourceWriteInst *>(inst);
                }
                  if (write != nullptr &&
                      (write->op() == ResourceWriteOp::BYTE_BUFFER_WRITE ||
                       write->op() == ResourceWriteOp::DEVICE_ADDRESS_WRITE) &&
                      write->metadata_list().empty() &&
                      !get_memory_info(write).is_volatile) {
                    auto expected_ops =
                        write->op() == ResourceWriteOp::DEVICE_ADDRESS_WRITE ?
                            2u : 3u;
                    if (write->operand_count() != expected_ops) {
                        flush();
                        continue;
                    }
                      auto *value = top_level_lane_value(write);
                      auto *type = value == nullptr ? nullptr : value->type();
                      if (type != nullptr && is_numeric_scalar_type(type)) {
                        if (!run.empty() &&
                            (write->op() != run_op || type != run_type)) {
                            flush();
                        }
                        if (run.empty()) {
                            run_op = write->op();
                            run_type = type;
                        }
                        run.emplace_back(write);
                        continue;
                    }
                }
                flush();
            }
            flush();
            if (!changed_in_block) { break; }
        }
    }
}

// ---------------------------------------------------------------------------
// AGGREGATE / INSERT chain seeds
// ---------------------------------------------------------------------------

[[nodiscard]] static bool collect_insert_chain_lanes(
    ArithmeticInst *root, BasicBlock *block,
    luisa::vector<Value *> &lanes_out,
    luisa::vector<Instruction *> &chain_out) noexcept {
    auto *root_type = root == nullptr ? nullptr : root->type();
    if (root_type == nullptr || !root_type->is_vector()) { return false; }
    auto lanes = root_type->dimension();
    if (lanes < 2u || lanes > 4u) { return false; }
    lanes_out.assign(lanes, nullptr);
    uint32_t filled = 0u;
    auto full = (uint32_t{1u} << lanes) - 1u;
    Value *cursor = root;
    size_t steps = 0u;
    while (cursor != nullptr && cursor->isa<Instruction>() && steps < 8u) {
        auto *inst = static_cast<Instruction *>(cursor);
        if (!inst->is_linked() || inst->parent_block() != block ||
            !inst->isa<ArithmeticInst>()) {
            break;
        }
        auto *insert = static_cast<ArithmeticInst *>(inst);
        if (insert->op() != ArithmeticOp::INSERT ||
            insert->type() != root_type ||
            insert->operand_count() != 3u) {
            break;
        }
        uint64_t lane = 0u;
        if (!try_decode_constant_nonnegative_integer(
                insert->operand(2u), lane) ||
            lane >= lanes) {
            break;
        }
        ++steps;
        chain_out.emplace_back(insert);
        if ((filled & (uint32_t{1u} << lane)) == 0u) {
            filled |= (uint32_t{1u} << lane);
            lanes_out[lane] = insert->operand(1u);
        }
        if (filled == full) { return true; }
        cursor = insert->operand(0u);
    }
    return false;
}

[[nodiscard]] static bool root_is_used_by_vector_insert(
    Instruction *root, BasicBlock *block) noexcept {
    if (root == nullptr) { return false; }
    for (auto *use : root->use_list()) {
        auto *user = use->user();
        if (user == nullptr || !user->isa<Instruction>()) { continue; }
        auto *user_inst = static_cast<Instruction *>(user);
        if (user_inst->parent_block() != block) { continue; }
        if (user_inst->isa<ArithmeticInst>()) {
            auto *arith = static_cast<ArithmeticInst *>(user_inst);
            if (arith->op() == ArithmeticOp::INSERT &&
                arith->type() == root->type()) {
                return true;
            }
        }
    }
    return false;
}

static void vectorize_aggregate_seeds(
    PassContext &ctx, const BlockSnapshot &snapshot) noexcept {
    for (auto *inst : snapshot.instructions) {
        if (!inst->is_linked() || inst->parent_block() != snapshot.block) {
            continue;
        }
        if (!inst->isa<ArithmeticInst>()) { continue; }
        auto *root = static_cast<ArithmeticInst *>(inst);
        auto *root_type = root->type();
        if (root_type == nullptr || !root_type->is_vector()) { continue; }
        auto lanes = root_type->dimension();
        if (lanes < 2u || lanes > 4u) { continue; }
        auto *element = root_type->element();
        if (element == nullptr || !element->is_scalar() ||
            !(is_numeric_scalar_type(element) || element->is_bool())) {
            continue;
        }
        luisa::vector<Value *> lane_values;
        luisa::vector<Instruction *> chain;
        auto is_aggregate = root->op() == ArithmeticOp::AGGREGATE &&
                            root->operand_count() == lanes;
        auto is_insert = root->op() == ArithmeticOp::INSERT;
        if (is_aggregate) {
            lane_values.reserve(lanes);
            for (uint32_t i = 0u; i < lanes; ++i) {
                auto *value = root->operand(i);
                if (value == nullptr || value->type() != element) {
                    lane_values.clear();
                    break;
                }
                lane_values.emplace_back(value);
            }
            if (lane_values.size() != lanes) { continue; }
        } else if (is_insert) {
            if (root_is_used_by_vector_insert(root, snapshot.block)) {
                continue;
            }
            if (!collect_insert_chain_lanes(
                    root, snapshot.block, lane_values, chain)) {
                continue;
            }
            auto valid = true;
            for (auto *value : lane_values) {
                if (value == nullptr || value->type() != element) {
                    valid = false;
                    break;
                }
            }
            if (!valid) { continue; }
        } else {
            continue;
        }
        BuildContext build_ctx{
            .module = ctx.module,
            .block = snapshot.block,
            .cost = &ctx.cost,
            .lanes = lanes};
        auto *node = build_vector_node(build_ctx, lane_values, 0u);
        if (node == nullptr || build_ctx.failed) { continue; }
        if (instruction_has_metadata(root) &&
            !node_creates_instruction(node)) {
            ctx.info.rejected_candidate_count++;
            continue;
        }
        TreeCost tree_cost;
        if (!evaluate_tree_cost(build_ctx, node, tree_cost)) { continue; }
        CandidateSet candidates;
        collect_tree_candidates(node, candidates);
        if (is_aggregate) {
            candidates.add(root);
        } else {
            for (auto *insert : chain) { candidates.add(insert); }
        }
        candidates.always_erase.emplace(root);
        auto root_segment_it = snapshot.segment.find(root);
        if (root_segment_it == snapshot.segment.end() ||
            !candidate_set_in_segment(
                snapshot, candidates, root_segment_it->second)) {
            ctx.info.rejected_candidate_count++;
            continue;
        }
        finalize_candidate_set(candidates);
        auto saved = candidate_saved_cost(candidates, ctx.cost);
        if (tree_cost.new_cost >= saved ||
            tree_cost.extra_slots >
                ctx.options.target_policy.max_live_reg_increase_32b) {
            ctx.info.rejected_candidate_count++;
            continue;
        }
        XIRBuilder builder;
        builder.set_insertion_point(root);
        MaterializeState materialize{.builder = &builder, .module = ctx.module};
        auto *vector_value = materialize_node(build_ctx, materialize, node);
        if (vector_value == nullptr || vector_value->type() != root_type) {
            continue;
        }
        detail::DensePointerSet<Instruction *> metadata_safe;
        metadata_safe.emplace(root);
        if (!root->metadata_list().empty()) {
            if (!vector_value->isa<Instruction>()) { continue; }
            clone_metadata_onto(root, static_cast<Instruction *>(vector_value));
        }
        root->replace_all_uses_with(vector_value);
        erase_candidates(ctx, candidates, metadata_safe);
        ctx.info.vectorized_tree_count++;
        ctx.info.vectorized_inst_count += materialize.created_count;
    }
}

// ---------------------------------------------------------------------------
// Horizontal reduction tree seeds
// ---------------------------------------------------------------------------

struct ReductionTree {
    ArithmeticOp op{ArithmeticOp::BINARY_ADD};
    const Type *type{nullptr};
    luisa::vector<Value *> leaves;
    luisa::vector<Instruction *> internal_nodes;
    bool ok{true};
};

static void flatten_reduction_visit(
    ReductionTree &tree, BasicBlock *block, Value *value, bool is_root) noexcept {
    if (!tree.ok || value == nullptr) {
        tree.ok = false;
        return;
    }
    if (tree.leaves.size() > 4u) {
        tree.ok = false;
        return;
    }
    if (is_linked_instruction(value, block)) {
        auto *inst = static_cast<Instruction *>(value);
        if (inst->isa<ArithmeticInst>()) {
            auto *arith = static_cast<ArithmeticInst *>(inst);
            if (arith->op() == tree.op &&
                arith->type() == tree.type &&
                arith->operand_count() == 2u) {
                if (!is_root) { tree.internal_nodes.emplace_back(inst); }
                flatten_reduction_visit(tree, block, arith->operand(0u), false);
                flatten_reduction_visit(tree, block, arith->operand(1u), false);
                return;
            }
        }
    }
    tree.leaves.emplace_back(value);
}

[[nodiscard]] static bool root_has_same_op_parent(
    ArithmeticInst *root, BasicBlock *block) noexcept {
    for (auto *use : root->use_list()) {
        auto *user = use->user();
        if (user == nullptr || !user->isa<Instruction>()) { continue; }
        auto *user_inst = static_cast<Instruction *>(user);
        if (user_inst->parent_block() != block) { continue; }
        if (user_inst->isa<ArithmeticInst>()) {
            auto *arith = static_cast<ArithmeticInst *>(user_inst);
            if (arith->op() == root->op() &&
                arith->type() == root->type() &&
                arith->operand_count() == 2u) {
                return true;
            }
        }
    }
    return false;
}

[[nodiscard]] static bool reduction_op_supported(
    ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_ADD:
        case ArithmeticOp::BINARY_MUL:
        case ArithmeticOp::MIN:
        case ArithmeticOp::MAX:
            return true;
        default:
            return false;
    }
}

[[nodiscard]] static ArithmeticOp reduction_instruction_op(
    ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_ADD: return ArithmeticOp::REDUCE_SUM;
        case ArithmeticOp::BINARY_MUL: return ArithmeticOp::REDUCE_PRODUCT;
        case ArithmeticOp::MIN: return ArithmeticOp::REDUCE_MIN;
        case ArithmeticOp::MAX: return ArithmeticOp::REDUCE_MAX;
        default: return ArithmeticOp::REDUCE_SUM;
    }
}

[[nodiscard]] static bool leaves_are_two_vector_extracts(
    const luisa::vector<Value *> &leaves) noexcept {
    if (leaves.size() != 2u) { return false; }
    Value *source = nullptr;
    for (uint32_t i = 0u; i < 2u; ++i) {
        auto *value = leaves[i];
        if (value == nullptr || !value->isa<Instruction>()) { return false; }
        auto *inst = static_cast<Instruction *>(value);
        if (!inst->isa<ArithmeticInst>()) { return false; }
        auto *arith = static_cast<ArithmeticInst *>(inst);
        if (arith->op() != ArithmeticOp::EXTRACT ||
            arith->operand_count() != 2u ||
            arith->type() != value->type()) {
            return false;
        }
        auto *src = arith->operand(0u);
        if (src == nullptr || src->type() == nullptr ||
            !src->type()->is_vector() ||
            src->type()->dimension() != 2u ||
            src->type()->element() != value->type()) {
            return false;
        }
        uint64_t lane = 0u;
        if (!try_decode_constant_nonnegative_integer(
                arith->operand(1u), lane) ||
            lane != i) {
            return false;
        }
        if (i == 0u) {
            source = src;
        } else if (src != source) {
            return false;
        }
    }
    return source != nullptr;
}

struct DotMatch {
    Value *lhs{nullptr};
    Value *rhs{nullptr};
    luisa::vector<Instruction *> nodes;
};

[[nodiscard]] static bool match_dot_tree(
    const ReductionTree &tree, BasicBlock *block,
    uint32_t lanes, DotMatch &out) noexcept {
    if (tree.op != ArithmeticOp::BINARY_ADD ||
        tree.leaves.size() != lanes || lanes < 2u || lanes > 4u) {
        return false;
    }
    uint32_t lane_mask = 0u;
    for (auto *leaf : tree.leaves) {
        if (!is_linked_instruction(leaf, block)) { return false; }
        auto *mul_inst = static_cast<Instruction *>(leaf);
        if (!mul_inst->isa<ArithmeticInst>()) { return false; }
        auto *mul = static_cast<ArithmeticInst *>(mul_inst);
        if (mul->op() != ArithmeticOp::BINARY_MUL ||
            mul->operand_count() != 2u ||
            mul->type() != tree.type) {
            return false;
        }
        Value *sources[2] = {nullptr, nullptr};
        uint64_t lanes_seen[2] = {0u, 0u};
        for (uint32_t factor = 0u; factor < 2u; ++factor) {
            auto *operand = mul->operand(factor);
            if (!is_linked_instruction(operand, block)) { return false; }
            auto *extract_inst = static_cast<Instruction *>(operand);
            if (!extract_inst->isa<ArithmeticInst>()) { return false; }
            auto *extract = static_cast<ArithmeticInst *>(extract_inst);
            if (extract->op() != ArithmeticOp::EXTRACT ||
                extract->operand_count() != 2u ||
                extract->type() != tree.type) {
                return false;
            }
            auto *src = extract->operand(0u);
            if (src == nullptr || src->type() == nullptr ||
                !src->type()->is_vector() ||
                src->type()->dimension() != lanes ||
                src->type()->element() != tree.type) {
                return false;
            }
            uint64_t lane = 0u;
            if (!try_decode_constant_nonnegative_integer(
                    extract->operand(1u), lane) ||
                lane >= lanes) {
                return false;
            }
            sources[factor] = src;
            lanes_seen[factor] = lane;
            out.nodes.emplace_back(extract_inst);
        }
        if (lanes_seen[0] != lanes_seen[1]) { return false; }
        if (out.lhs == nullptr) {
            out.lhs = sources[0];
            out.rhs = sources[1];
        } else {
            auto matches = (sources[0] == out.lhs && sources[1] == out.rhs) ||
                           (sources[0] == out.rhs && sources[1] == out.lhs);
            if (!matches) { return false; }
        }
        auto bit = (uint32_t{1u} << lanes_seen[0]);
        if ((lane_mask & bit) != 0u) { return false; }
        lane_mask |= bit;
        out.nodes.emplace_back(mul_inst);
    }
    auto full = (lanes == 4u) ? 0xFu : 0x3u;
    return lane_mask == full;
}

static void record_reduction_nodes(
    const ReductionTree &tree, ArithmeticInst *root,
    detail::DensePointerSet<Instruction *> &excluded) noexcept {
    excluded.emplace(root);
    for (auto *inst : tree.internal_nodes) { excluded.emplace(inst); }
    for (auto *leaf : tree.leaves) {
        if (leaf != nullptr && leaf->isa<Instruction>()) {
            excluded.emplace(static_cast<Instruction *>(leaf));
        }
    }
}

static void vectorize_reduction_seeds(
    PassContext &ctx, const BlockSnapshot &snapshot,
    detail::DensePointerSet<Instruction *> &excluded) noexcept {
    for (auto *inst : snapshot.instructions) {
        if (!inst->is_linked() || inst->parent_block() != snapshot.block) {
            continue;
        }
        if (!inst->isa<ArithmeticInst>()) { continue; }
        auto *root = static_cast<ArithmeticInst *>(inst);
        auto *type = root->type();
        if (type == nullptr || !type->is_scalar() ||
            !is_numeric_scalar_type(type) ||
            !reduction_op_supported(root->op()) ||
            root->operand_count() != 2u) {
            continue;
        }
        if (root_has_same_op_parent(root, snapshot.block)) { continue; }
        ReductionTree tree;
        tree.op = root->op();
        tree.type = type;
        flatten_reduction_visit(tree, snapshot.block, root, true);
        if (!tree.ok || tree.leaves.empty() || tree.leaves.size() > 4u) {
            continue;
        }
        auto leaf_count = static_cast<uint32_t>(tree.leaves.size());
        if (leaf_count != 2u && leaf_count != 4u) { continue; }
        // A two-leaf tree is a single binary operation; only fold it into a
        // horizontal reduction when both operands are the two sequential
        // lanes of an existing vector (otherwise standalone packed-FP16 ALU
        // pairing handles it without demanding a gather).
        if (leaf_count == 2u &&
            !leaves_are_two_vector_extracts(tree.leaves)) {
            continue;
        }
        // Floating-point reassociation is only legal under fast math.
        if (is_floating_type(type) && !ctx.options.enable_fast_math) {
            record_reduction_nodes(tree, root, excluded);
            ctx.info.rejected_candidate_count++;
            continue;
        }
        auto *module = ctx.module;
        auto reduce_op = reduction_instruction_op(tree.op);

        // DOT recognition takes priority for float mul-add trees.
        if (tree.op == ArithmeticOp::BINARY_ADD &&
            is_floating_type(type) &&
            ctx.options.enable_fast_math) {
            DotMatch dot;
            if (match_dot_tree(tree, snapshot.block, leaf_count, dot)) {
                record_reduction_nodes(tree, root, excluded);
                CandidateSet candidates;
                candidates.add(root);
                candidates.always_erase.emplace(root);
                for (auto *node : tree.internal_nodes) { candidates.add(node); }
                for (auto *node : dot.nodes) { candidates.add(node); }
                auto root_segment_it = snapshot.segment.find(root);
                if (root_segment_it == snapshot.segment.end() ||
                    !candidate_set_in_segment(
                        snapshot, candidates, root_segment_it->second)) {
                    ctx.info.rejected_candidate_count++;
                    continue;
                }
                finalize_candidate_set(candidates);
                auto saved = candidate_saved_cost(candidates, ctx.cost);
                auto new_cost = ctx.cost.vector_op_cost(
                    ArithmeticOp::DOT, type, leaf_count);
                auto extra_slots = ctx.cost.register_slots_32b(type);
                if (new_cost >= saved ||
                    extra_slots >
                        ctx.options.target_policy.max_live_reg_increase_32b) {
                    ctx.info.rejected_candidate_count++;
                    continue;
                }
                XIRBuilder builder;
                builder.set_insertion_point(root);
                auto *dot_inst = builder.call(
                    type, ArithmeticOp::DOT, {dot.lhs, dot.rhs});
                detail::DensePointerSet<Instruction *> metadata_safe;
                metadata_safe.emplace(root);
                if (!root->metadata_list().empty()) {
                    clone_metadata_onto(root, dot_inst);
                }
                root->replace_all_uses_with(dot_inst);
                erase_candidates(ctx, candidates, metadata_safe);
                ctx.info.vectorized_tree_count++;
                ctx.info.vectorized_inst_count++;
                continue;
            }
        }

        BuildContext build_ctx{
            .module = module,
            .block = snapshot.block,
            .cost = &ctx.cost,
            .lanes = leaf_count};
        auto *node = build_vector_node(build_ctx, tree.leaves, 0u);
        if (node == nullptr || build_ctx.failed) {
            record_reduction_nodes(tree, root, excluded);
            continue;
        }
        TreeCost tree_cost;
        if (!evaluate_tree_cost(build_ctx, node, tree_cost)) {
            record_reduction_nodes(tree, root, excluded);
            continue;
        }
        CandidateSet candidates;
        collect_tree_candidates(node, candidates);
        candidates.add(root);
        candidates.always_erase.emplace(root);
        for (auto *internal : tree.internal_nodes) {
            candidates.add(internal);
        }
        auto root_segment_it = snapshot.segment.find(root);
        if (root_segment_it == snapshot.segment.end() ||
            !candidate_set_in_segment(
                snapshot, candidates, root_segment_it->second)) {
            record_reduction_nodes(tree, root, excluded);
            ctx.info.rejected_candidate_count++;
            continue;
        }
        finalize_candidate_set(candidates);
        auto saved = candidate_saved_cost(candidates, ctx.cost);
        auto new_cost = tree_cost.new_cost +
                        ctx.cost.reduction_cost(reduce_op, type, leaf_count);
        auto extra_slots = tree_cost.extra_slots +
                           ctx.cost.register_slots_32b(type);
        record_reduction_nodes(tree, root, excluded);
        if (new_cost >= saved ||
            extra_slots >
                ctx.options.target_policy.max_live_reg_increase_32b) {
            ctx.info.rejected_candidate_count++;
            continue;
        }
        XIRBuilder builder;
        builder.set_insertion_point(root);
        MaterializeState materialize{.builder = &builder, .module = module};
        auto *vector_value = materialize_node(build_ctx, materialize, node);
        if (vector_value == nullptr ||
            vector_value->type() == nullptr ||
            !vector_value->type()->is_vector() ||
            vector_value->type()->dimension() != leaf_count) {
            continue;
        }
        auto *reduce_inst = builder.call(
            type, reduce_op, {vector_value});
        detail::DensePointerSet<Instruction *> metadata_safe;
        metadata_safe.emplace(root);
        if (!root->metadata_list().empty()) {
            clone_metadata_onto(root, reduce_inst);
        }
        root->replace_all_uses_with(reduce_inst);
        erase_candidates(ctx, candidates, metadata_safe);
        ctx.info.vectorized_tree_count++;
        ctx.info.vectorized_inst_count += materialize.created_count + 1u;
    }
}

// ---------------------------------------------------------------------------
// Standalone packed-FP16 / CPU-vector ALU seeds
// ---------------------------------------------------------------------------

struct AluChunkContext {
    PassContext &ctx;
    TransformCostEstimator &cost;
};

[[nodiscard]] static bool packed_alu_op_supported(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_ADD:
        case ArithmeticOp::BINARY_SUB:
        case ArithmeticOp::BINARY_MUL:
        case ArithmeticOp::MIN:
        case ArithmeticOp::MAX:
        case ArithmeticOp::FMA:
            return true;
        default:
            return false;
    }
}

[[nodiscard]] static size_t packed_alu_operand_count(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::FMA: return 3u;
        case ArithmeticOp::BINARY_ADD:
        case ArithmeticOp::BINARY_SUB:
        case ArithmeticOp::BINARY_MUL:
        case ArithmeticOp::MIN:
        case ArithmeticOp::MAX: return 2u;
        default: return 0u;
    }
}

[[nodiscard]] static bool has_store_or_aggregate_use(
    Instruction *inst, bool allow_store_use) noexcept {
    for (auto *use : inst->use_list()) {
        auto *user = use->user();
        if (user == nullptr || !user->isa<Instruction>()) { continue; }
        auto *user_inst = static_cast<Instruction *>(user);
        if (!allow_store_use &&
            (user_inst->isa<StoreInst>() ||
             user_inst->isa<ResourceWriteInst>())) {
            return true;
        }
        if (user_inst->isa<ArithmeticInst>()) {
            auto op = static_cast<ArithmeticInst *>(user_inst)->op();
            if (op == ArithmeticOp::AGGREGATE ||
                op == ArithmeticOp::INSERT) {
                return true;
            }
        }
    }
    return false;
}

[[nodiscard]] static bool packed_alu_candidate_eligible(
    Instruction *inst, BasicBlock *block,
    const detail::DensePointerSet<Instruction *> &excluded,
    const SLPVectorizationOptions &options) noexcept {
    if (inst == nullptr || !inst->is_linked() ||
        inst->parent_block() != block ||
        excluded.contains(inst)) {
        return false;
    }
    if (!inst->isa<ArithmeticInst>()) { return false; }
    auto *arith = static_cast<ArithmeticInst *>(inst);
    if (!packed_alu_op_supported(arith->op()) ||
        arith->operand_count() != packed_alu_operand_count(arith->op())) {
        return false;
    }
    auto *type = arith->type();
    if (!is_numeric_scalar_type(type)) { return false; }
    for (size_t p = 0u; p < arith->operand_count(); ++p) {
        auto *operand = arith->operand(p);
        if (operand == nullptr || operand->type() != type) { return false; }
    }
    auto allow_store_use =
        is_packed_16bit_type(type) ||
        options.target_policy.prefer_vector_fp32_alu;
    if (has_store_or_aggregate_use(inst, allow_store_use)) { return false; }
    return true;
}

static void try_vectorize_packed_alu_chunk(
    PassContext &ctx, const BlockSnapshot &snapshot,
    const luisa::vector<Instruction *> &roots,
    const detail::DensePointerSet<Instruction *> &excluded) noexcept {
    if (roots.size() < 2u) { return; }
    auto lanes = static_cast<uint32_t>(roots.size());
    auto *first = roots.front();
    if (!first->isa<ArithmeticInst>()) { return; }
    auto *first_arith = static_cast<ArithmeticInst *>(first);
    auto op = first_arith->op();
    auto *type = first_arith->type();
    if (type == nullptr || !is_numeric_scalar_type(type)) { return; }
    for (auto *root : roots) {
        if (root == nullptr || !root->is_linked() ||
            excluded.contains(root) ||
            !root->isa<ArithmeticInst>()) {
            return;
        }
        auto *arith = static_cast<ArithmeticInst *>(root);
        if (arith->op() != op || arith->type() != type ||
            arith->operand_count() != first_arith->operand_count()) {
            return;
        }
        for (size_t p = 0u; p < arith->operand_count(); ++p) {
            auto *operand = arith->operand(p);
            if (operand == nullptr ||
                operand->type() != first_arith->operand(p)->type()) {
                return;
            }
        }
    }
    auto last = roots.back();
    if (!snapshot.position.contains(last) ||
        !snapshot.position.contains(first)) {
        return;
    }
    auto last_index = snapshot.position.at(last);
    // Scheduling: every root use must occur strictly after the last root so
    // that the vector op and per-lane extracts dominate all replacements.
    for (auto *root : roots) {
        if (!snapshot.position.contains(root) ||
            snapshot.position.at(root) > last_index) {
            return;
        }
        for (auto *use : root->use_list()) {
            auto *user = use->user();
            if (user == nullptr || !user->isa<Instruction>()) { return; }
            auto *user_inst = static_cast<Instruction *>(user);
            if (user_inst->parent_block() != snapshot.block) { return; }
            auto it = snapshot.position.find(user_inst);
            if (it == snapshot.position.end() ||
                it->second <= last_index) {
                return;
            }
        }
    }
    // Root independence: no root may directly feed another root.
    for (size_t i = 0u; i < roots.size(); ++i) {
        auto *arith = static_cast<ArithmeticInst *>(roots[i]);
        for (size_t p = 0u; p < arith->operand_count(); ++p) {
            for (size_t j = 0u; j < roots.size(); ++j) {
                if (i != j && arith->operand(p) == roots[j]) { return; }
            }
        }
    }
    auto is16 = is_packed_16bit_type(type);
    if (is16) {
        if (!ctx.options.enable_packed_fp16_seeds) { return; }
        if (!ctx.options.target_policy.prefer_packed_fp16_alu) {
            ctx.info.rejected_candidate_count++;
            return;
        }
    } else {
        if (!ctx.options.target_policy.prefer_vector_fp32_alu) {
            ctx.info.rejected_candidate_count++;
            return;
        }
    }
    auto *vec_type = Type::vector(type, lanes);
    if (vec_type == nullptr ||
        !ctx.cost.is_legal_vector_type(type, lanes)) {
        ctx.info.rejected_candidate_count++;
        return;
    }
    BuildContext build_ctx{
        .module = ctx.module,
        .block = snapshot.block,
        .cost = &ctx.cost,
        .lanes = lanes};
    luisa::vector<Value *> lane_values;
    lane_values.reserve(lanes);
    for (auto *root : roots) { lane_values.emplace_back(root); }
    auto *node = build_vector_node(build_ctx, lane_values, 0u);
    if (node == nullptr || build_ctx.failed ||
        node->kind != VecNodeKind::OP || node->mixed_add_sub) {
        return;
    }
    TreeCost tree_cost;
    if (!evaluate_tree_cost(build_ctx, node, tree_cost)) { return; }
    CandidateSet candidates;
    collect_tree_candidates(node, candidates);
    for (auto *root : roots) {
        candidates.add(root);
        candidates.always_erase.emplace(root);
    }
    auto last_segment_it = snapshot.segment.find(last);
    if (last_segment_it == snapshot.segment.end() ||
        !candidate_set_in_segment(
            snapshot, candidates, last_segment_it->second)) {
        ctx.info.rejected_candidate_count++;
        return;
    }
    finalize_candidate_set(candidates);
    auto saved = candidate_saved_cost(candidates, ctx.cost);
    auto new_cost = tree_cost.new_cost + lanes * ctx.cost.extract_cost(1u);
    if (new_cost >= saved ||
        tree_cost.extra_slots >
            ctx.options.target_policy.max_live_reg_increase_32b) {
        ctx.info.rejected_candidate_count++;
        return;
    }
    XIRBuilder builder;
    builder.set_insertion_point(last);
    MaterializeState materialize{.builder = &builder, .module = ctx.module};
    auto *vector_value = materialize_node(build_ctx, materialize, node);
    if (vector_value == nullptr || vector_value->type() != vec_type) {
        return;
    }
    detail::DensePointerSet<Instruction *> metadata_safe;
    for (uint32_t lane = 0u; lane < lanes; ++lane) {
        uint32_t lane_index = lane;
        auto *index = ctx.module->create_constant(
            Type::of<uint32_t>(), &lane_index);
        auto *extract = builder.call(
            type, ArithmeticOp::EXTRACT, {vector_value, index});
        materialize.created_count++;
        if (!roots[lane]->metadata_list().empty()) {
            clone_metadata_onto(roots[lane], extract);
        }
        metadata_safe.emplace(roots[lane]);
        roots[lane]->replace_all_uses_with(extract);
    }
    erase_candidates(ctx, candidates, metadata_safe);
    ctx.info.vectorized_tree_count++;
    ctx.info.vectorized_inst_count += materialize.created_count;
}

static void vectorize_packed_alu_seeds(
    PassContext &ctx, const BlockSnapshot &snapshot,
    const detail::DensePointerSet<Instruction *> &excluded) noexcept {
    size_t index = 0u;
    while (index < snapshot.instructions.size()) {
        auto *first = snapshot.instructions[index];
        if (!packed_alu_candidate_eligible(
                first, snapshot.block, excluded, ctx.options)) {
            index++;
            continue;
        }
        auto *first_arith = static_cast<ArithmeticInst *>(first);
        auto op = first_arith->op();
        auto *type = first_arith->type();
        auto arity = first_arith->operand_count();
        size_t end = index + 1u;
        while (end < snapshot.instructions.size()) {
            auto *candidate = snapshot.instructions[end];
            if (!packed_alu_candidate_eligible(
                    candidate, snapshot.block, excluded, ctx.options)) {
                break;
            }
            auto *arith = static_cast<ArithmeticInst *>(candidate);
            if (arith->op() != op || arith->type() != type ||
                arith->operand_count() != arity) {
                break;
            }
            end++;
        }
        auto run_length = end - index;
        if (run_length >= 2u) {
            size_t offset = 0u;
            while (run_length - offset >= 2u) {
                uint32_t lanes = (run_length - offset >= 4u) ? 4u : 2u;
                luisa::vector<Instruction *> roots;
                roots.reserve(lanes);
                for (uint32_t lane = 0u; lane < lanes; ++lane) {
                    roots.emplace_back(
                        snapshot.instructions[index + offset + lane]);
                }
                try_vectorize_packed_alu_chunk(
                    ctx, snapshot, roots, excluded);
                offset += lanes;
            }
        }
        index = end;
    }
}

} // namespace slp_upgrade_detail

namespace slp = slp_upgrade_detail;

// Legacy store chains must not span a scheduling barrier either.
[[nodiscard]] static bool legacy_store_seed_crosses_barrier(
    const luisa::vector<StoreInst *> &stores) noexcept {
    if (stores.empty() || stores.front() == nullptr) { return true; }
    auto *block = stores.front()->parent_block();
    if (block == nullptr) { return true; }
    detail::DensePointerMap<const Instruction *, uint32_t> segment;
    uint32_t current = 0u;
    for (auto *inst : block->instructions()) {
        segment.emplace(inst, current);
        if (slp::splits_scheduling_segment(inst)) { ++current; }
    }
    auto store_it = segment.find(stores.front());
    if (store_it == segment.end()) { return true; }
    for (auto *store : stores) {
        auto it = segment.find(store);
        if (it == segment.end() || it->second != store_it->second) {
            return true;
        }
        auto *value = store->value();
        if (value != nullptr && value->isa<Instruction>()) {
            auto *root = static_cast<Instruction *>(value);
            auto rit = segment.find(root);
            if (rit == segment.end() || rit->second != store_it->second) {
                return true;
            }
        }
    }
    return false;
}

}// namespace detail

SLPVectorizationInfo slp_vectorization_pass_run_on_function(
    Function *function, SLPVectorizationOptions options) noexcept {
    auto def = function == nullptr ? nullptr : function->definition();
    if (!def) return {};
    SLPVectorizationInfo info;
    auto *module = def->parent_module();
    detail::slp::PassContext ctx{module, def, options, info};

    if (options.enable_store_seeds) {
        detail::slp::vectorize_resource_write_seeds(ctx);
    }
    if (options.enable_aggregate_seeds) {
        for (auto *block : def->basic_blocks()) {
            auto snapshot = detail::slp::snapshot_block(block);
            detail::slp::vectorize_aggregate_seeds(ctx, snapshot);
        }
    }
    detail::DensePointerSet<Instruction *> excluded_from_packed;
    if (options.enable_reduction_seeds) {
        for (auto *block : def->basic_blocks()) {
            auto snapshot = detail::slp::snapshot_block(block);
            detail::slp::vectorize_reduction_seeds(
                ctx, snapshot, excluded_from_packed);
        }
    }
    // Standalone packed ALU packing is enabled unless explicitly disabled; the
    // 16-bit subtype still honors `enable_packed_fp16_seeds` and
    // `target_policy.prefer_packed_fp16_alu`.
    for (auto *block : def->basic_blocks()) {
        auto snapshot = detail::slp::snapshot_block(block);
        detail::slp::vectorize_packed_alu_seeds(
            ctx, snapshot, excluded_from_packed);
    }
    // Local-alloca store-chain SLP runs last so its output (vector roots plus
    // operand AGGREGATEs) is not rewritten again by the newer aggregate seed
    // pass in the same invocation. Its roots feed stores and are skipped by
    // the standalone ALU collector above.
    if (options.enable_store_seeds) {
        auto seeds = detail::collect_store_seeds(def);
        for (auto &chain : seeds) {
            // Stores fed by scalar EXTRACTs are re-extractions produced by the
            // upgraded seeds above in this same invocation; re-vectorizing
            // them is not a real candidate and must not be reported rejected.
            auto all_post_slp_extracts = true;
            for (auto *store : chain) {
                auto *value = store->value();
                if (value == nullptr || !value->isa<Instruction>() ||
                    !value->isa<ArithmeticInst>() ||
                    static_cast<ArithmeticInst *>(value)->op() !=
                        ArithmeticOp::EXTRACT) {
                    all_post_slp_extracts = false;
                    break;
                }
            }
            if (all_post_slp_extracts) { continue; }
            if (detail::legacy_store_seed_crosses_barrier(chain)) {
                info.rejected_candidate_count++;
                continue;
            }
            if (detail::vectorize_store_seed(def, chain)) {
                info.vectorized_tree_count++;
                info.vectorized_inst_count += chain.size();
            } else {
                info.rejected_candidate_count++;
            }
        }
    }
    return info;
}

SLPVectorizationInfo slp_vectorization_pass_run_on_module(
    Module *module, SLPVectorizationOptions options,
    PassReport *report) noexcept {
    SLPVectorizationInfo info;
    if (module != nullptr) {
        for (auto *f : module->function_list()) {
            auto func_info = slp_vectorization_pass_run_on_function(f, options);
            info.vectorized_tree_count += func_info.vectorized_tree_count;
            info.vectorized_inst_count += func_info.vectorized_inst_count;
            info.rejected_candidate_count +=
                func_info.rejected_candidate_count;
        }
    }
    if (report) {
        report->set("vectorized_tree_count", info.vectorized_tree_count);
        report->set("vectorized_inst_count", info.vectorized_inst_count);
        report->set("rejected_candidate_count", info.rejected_candidate_count);
    }
    return info;
}

SLPVectorizationInfo slp_vectorization_pass_run_on_module(
    Module *module, PassReport *report) noexcept {
    return slp_vectorization_pass_run_on_module(
        module, SLPVectorizationOptions{}, report);
}

}// namespace luisa::compute::xir
