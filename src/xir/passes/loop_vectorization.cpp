#include <luisa/xir/passes/loop_vectorization.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/alias_analysis.h>
#include <luisa/xir/passes/memory_ssa.h>
#include <luisa/xir/passes/scalar_evolution.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/optional.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/module.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>

#include "helpers.h"
#include "natural_loop.h"
#include "transform_cost.h"

namespace luisa::compute::xir {

namespace detail {

namespace {

// Vectorization currently packs four (two for 64-bit elements) consecutive
// iterations of a canonical counted loop into vector ALU operations. Memory
// stays scalar: the typed-buffer ABI requires access types to match the
// buffer element type, and local arrays cannot be type-punned, so lanes are
// gathered with scalar loads + AGGREGATE and scattered with EXTRACT +
// scalar stores. Loops with calls, atomics, cross-lane dependencies, or
// non-elementwise operations are rejected.
//
// Reduction recognition: a single loop-carried accumulator of the form
// acc = phi(start, acc <op> x) with <op> in {add, mul, min, max} is kept as
// a scalar phi, while the per-iteration value x is computed vectorially and
// folded horizontally once per packed iteration. Reductions are restricted
// to integer element types: regrouping floating-point operations would need
// an explicit fast-math contract that this pass API does not currently carry.
//
// Remainder handling: when the constant trip count is not a multiple of the
// vector factor, the loop bound is tightened to the largest multiple of the
// factor and the trailing iterations are peeled as straight-line scalar
// clones between the loop exit edge and the exit block.

[[nodiscard]] bool is_elementwise_arithmetic(ArithmeticOp op, size_t operand_count) noexcept {
    switch (op) {
        case ArithmeticOp::UNARY_MINUS:
        case ArithmeticOp::UNARY_BIT_NOT:
        case ArithmeticOp::SATURATE:
        case ArithmeticOp::ABS:
        case ArithmeticOp::SQRT:
        case ArithmeticOp::RSQRT:
        case ArithmeticOp::CEIL:
        case ArithmeticOp::FLOOR:
        case ArithmeticOp::FRACT:
        case ArithmeticOp::TRUNC:
        case ArithmeticOp::ROUND:
        case ArithmeticOp::RINT:
        case ArithmeticOp::SIN:
        case ArithmeticOp::COS:
        case ArithmeticOp::TAN:
        case ArithmeticOp::EXP:
        case ArithmeticOp::EXP2:
        case ArithmeticOp::LOG:
        // CUDA-only cyclic trig: unary lane-wise; SINCOS_2PI has a scalar ->
        // float2 result shape and is deliberately not elementwise-vectorizable.
        case ArithmeticOp::SIN_2PI:
        case ArithmeticOp::COS_2PI:
        case ArithmeticOp::LOG2: return operand_count == 1u;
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
        case ArithmeticOp::BINARY_LESS:
        case ArithmeticOp::BINARY_LESS_EQUAL:
        case ArithmeticOp::BINARY_GREATER:
        case ArithmeticOp::BINARY_GREATER_EQUAL:
        case ArithmeticOp::BINARY_EQUAL:
        case ArithmeticOp::BINARY_NOT_EQUAL:
        case ArithmeticOp::MIN:
        case ArithmeticOp::MAX:
        case ArithmeticOp::POW:
        case ArithmeticOp::STEP: return operand_count == 2u;
        case ArithmeticOp::SELECT:
        case ArithmeticOp::CLAMP:
        case ArithmeticOp::LERP:
        case ArithmeticOp::FMA: return operand_count == 3u;
        default: return false;
    }
}

struct AffineIndex {
    Value *base;// the address value (buffer or alloca/GEP base)
    Value *index;
    GEPInst *address_inst;
    bool from_gep;
    bool offset_known{false};
    int64_t offset{0};
};

// Decodes an integer constant as a signed element offset of `type` (sign
// extending the narrow bit pattern so `iv + 0xFFFFFFFFu` is offset -1).
[[nodiscard]] bool decode_index_offset(Value *value, const Type *type,
                                       int64_t &out) noexcept {
    if (value == nullptr || !value->isa<Constant>() || type == nullptr) {
        return false;
    }
    auto *constant = static_cast<Constant *>(value);
    int64_t raw = 0;
    if (constant->type() == nullptr) { return false; }
    if (constant->type()->is_int8()) {
        raw = constant->as<int8_t>();
    } else if (constant->type()->is_uint8()) {
        raw = constant->as<uint8_t>();
    } else if (constant->type()->is_int16()) {
        raw = constant->as<int16_t>();
    } else if (constant->type()->is_uint16()) {
        raw = constant->as<uint16_t>();
    } else if (constant->type()->is_int32()) {
        raw = constant->as<int32_t>();
    } else if (constant->type()->is_uint32()) {
        raw = constant->as<uint32_t>();
    } else if (constant->type()->is_int64()) {
        raw = constant->as<int64_t>();
    } else if (constant->type()->is_uint64()) {
        auto unsigned_value = constant->as<uint64_t>();
        if (unsigned_value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) { return false; }
        raw = static_cast<int64_t>(unsigned_value);
    } else {
        return false;
    }
    uint32_t width = static_cast<uint32_t>(type->size() * 8u);
    if (width == 0u || width > 64u) { return false; }
    uint64_t bits = static_cast<uint64_t>(raw);
    if (width < 64u) {
        bits &= (uint64_t{1u} << width) - 1u;
        if ((bits & (uint64_t{1u} << (width - 1u))) != 0u) {
            bits |= ~((uint64_t{1u} << width) - 1u);
        }
    }
    out = static_cast<int64_t>(bits);
    return true;
}

// Match an address of the form buffer/alloca indexed by iv or iv + const.
[[nodiscard]] bool match_unit_stride_address(Value *address, PhiInst *iv,
                                             const NaturalLoop &loop,
                                             AffineIndex &out) noexcept {
    out = AffineIndex{};
    if (address == nullptr) { return false; }
    if (address->isa<GEPInst>()) {
        auto *gep = static_cast<GEPInst *>(address);
        if (gep->index_count() != 1u) { return false; }
        auto *base = gep->base();
        if (base == nullptr || !base->isa<AllocaInst>() ||
            !static_cast<AllocaInst *>(base)->is_local()) {
            return false;
        }
        out.base = base;
        out.index = gep->index(0u);
        out.address_inst = gep;
        out.from_gep = true;
    } else {
        return false;
    }
    // index must be iv or add/sub(iv, invariant constant)
    if (out.index == iv) {
        out.offset_known = true;
        out.offset = 0;
        return true;
    }
    if (out.index->isa<ArithmeticInst>()) {
        auto *add = static_cast<ArithmeticInst *>(out.index);
        auto *index_block = add->parent_block();
        auto index_block_ok =
            index_block == nullptr ||
            !loop.contains(index_block) ||
            index_block == loop.header;
        if (add->op() == ArithmeticOp::BINARY_ADD && add->operand_count() == 2u) {
            for (auto i = 0u; i < 2u; ++i) {
                if (add->operand(i) == iv) {
                    auto *other = add->operand(1u - i);
                    auto *other_block = other->isa<Instruction>() ?
                                            static_cast<Instruction *>(other)->parent_block() :
                                            nullptr;
                    // Gather/scatter instructions are currently emitted at
                    // the beginning of the compute block. A body-defined
                    // address expression would not dominate those new uses
                    // and is later erased with the scalar body. Header- or
                    // preheader-defined affine indices do dominate.
                    if (index_block_ok &&
                        (other_block == nullptr ||
                         !loop.contains(other_block))) {
                        out.offset_known = decode_index_offset(
                            other, other->type(), out.offset);
                        // Unknown loop-invariant offsets remain legal here;
                        // same-base dependence analysis rejects them
                        // conservatively.
                        return true;
                    }
                }
            }
        } else if (add->op() == ArithmeticOp::BINARY_SUB &&
                   add->operand_count() == 2u &&
                   add->operand(0u) == iv) {
            auto *other = add->operand(1u);
            auto *other_block = other->isa<Instruction>() ?
                                    static_cast<Instruction *>(other)->parent_block() :
                                    nullptr;
            if (index_block_ok &&
                (other_block == nullptr || !loop.contains(other_block))) {
                int64_t value = 0;
                if (decode_index_offset(other, other->type(), value)) {
                    out.offset_known = true;
                    out.offset = -value;
                }
                return true;
            }
        }
    }
    return false;
}

[[nodiscard]] bool loop_vectorization_is_packed_16bit(const Type *type) noexcept {
    return type != nullptr &&
           (type->is_float16() || type->is_int16() || type->is_uint16());
}

[[nodiscard]] bool loop_vectorization_is_forbidden_instruction(
    Instruction *inst, bool is_header, bool is_terminator) noexcept {
    if (inst == nullptr) { return true; }
    switch (inst->derived_instruction_tag()) {
        case DerivedInstructionTag::PHI:
            return !is_header;
        case DerivedInstructionTag::ARITHMETIC:
        case DerivedInstructionTag::GEP:
        case DerivedInstructionTag::LOAD:
        case DerivedInstructionTag::STORE:
            return is_terminator || get_memory_info(inst).is_volatile;
        case DerivedInstructionTag::BRANCH:
            return is_header || !is_terminator;
        case DerivedInstructionTag::CONDITIONAL_BRANCH:
            return !is_header || !is_terminator;
        default:
            // Atomics, barriers/warp ops, calls, ray queries, coroutines,
            // resource ops, allocas, switch/indexed branches, returns, etc.
            return true;
    }
}

[[nodiscard]] ArithmeticOp reduction_instruction_op(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_ADD: return ArithmeticOp::REDUCE_SUM;
        case ArithmeticOp::BINARY_MUL: return ArithmeticOp::REDUCE_PRODUCT;
        case ArithmeticOp::MIN: return ArithmeticOp::REDUCE_MIN;
        case ArithmeticOp::MAX: return ArithmeticOp::REDUCE_MAX;
        default: return op;
    }
}

struct VectorizationPlan {
    // Scalar address producers whose memory uses are replaced by lane GEPs.
    luisa::vector<GEPInst *> address_insts;
    luisa::vector<Instruction *> memory_insts; // ordered loads and stores
    luisa::vector<ArithmeticInst *> arith_insts;
    Instruction *recurrence{nullptr};
};

[[nodiscard]] bool loop_vectorization_has_external_value_uses(
    const NaturalLoop &loop) noexcept {
    auto found = false;
    auto scan = [&](BasicBlock *block) noexcept {
        block->traverse_instructions([&](Instruction *inst) noexcept {
            if (found) { return; }
            for (auto *use : inst->use_list()) {
                auto *user = use->user();
                if (user != nullptr && user->isa<Instruction>()) {
                    auto *user_block =
                        static_cast<Instruction *>(user)->parent_block();
                    if (user_block != nullptr &&
                        !loop.contains(user_block)) {
                        found = true;
                        return;
                    }
                }
            }
        });
    };
    scan(loop.header);
    for (auto *block : loop.body_blocks) { scan(block); }
    return found;
}

// A recognized reduction: acc = phi(preheader: start, latch: acc <op> x)
// with an associative/commutative <op>. The accumulator stays scalar; the
// per-iteration value x is vectorized and folded horizontally per packed
// iteration.
struct ReductionInfo {
    PhiInst *phi{nullptr};
    ArithmeticInst *combine{nullptr};
    ArithmeticOp op{ArithmeticOp::BINARY_ADD};
    Value *value{nullptr};// per-lane reduced value x
};

[[nodiscard]] bool is_reduction_op(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_ADD:
        case ArithmeticOp::BINARY_MUL:
        case ArithmeticOp::MIN:
        case ArithmeticOp::MAX: return true;
        default: return false;
    }
}

namespace decode_constant_int_loopvec_detail {
[[nodiscard]] bool decode_constant_int(const Value *value, int64_t &out) noexcept {
    if (value == nullptr || !value->isa<Constant>()) { return false; }
    auto constant = static_cast<const Constant *>(value);
    auto type = constant->type();
    if (type == nullptr) { return false; }
    if (type->is_int8()) {
        out = constant->as<int8_t>();
    } else if (type->is_uint8()) {
        out = constant->as<uint8_t>();
    } else if (type->is_int16()) {
        out = constant->as<int16_t>();
    } else if (type->is_uint16()) {
        out = constant->as<uint16_t>();
    } else if (type->is_int32()) {
        out = constant->as<int32_t>();
    } else if (type->is_uint32()) {
        out = constant->as<uint32_t>();
    } else if (type->is_int64()) {
        out = constant->as<int64_t>();
    } else if (type->is_uint64()) {
        auto unsigned_value = constant->as<uint64_t>();
        if (unsigned_value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) { return false; }
        out = static_cast<int64_t>(unsigned_value);
    } else {
        return false;
    }
    return true;
}

}  // namespace decode_constant_int_loopvec_detail
[[nodiscard]] Value *make_int_constant(Module *module, const Type *type,
                                       int64_t value) noexcept {
    if (type->is_int8()) {
        auto v = static_cast<int8_t>(value);
        return module->create_constant(type, &v);
    }
    if (type->is_uint8()) {
        auto v = static_cast<uint8_t>(value);
        return module->create_constant(type, &v);
    }
    if (type->is_int16()) {
        auto v = static_cast<int16_t>(value);
        return module->create_constant(type, &v);
    }
    if (type->is_uint16()) {
        auto v = static_cast<uint16_t>(value);
        return module->create_constant(type, &v);
    }
    if (type->is_int32()) {
        auto v = static_cast<int32_t>(value);
        return module->create_constant(type, &v);
    }
    if (type->is_uint32()) {
        auto v = static_cast<uint32_t>(value);
        return module->create_constant(type, &v);
    }
    if (type->is_int64()) {
        auto v = static_cast<int64_t>(value);
        return module->create_constant(type, &v);
    }
    if (type->is_uint64()) {
        auto v = static_cast<uint64_t>(value);
        return module->create_constant(type, &v);
    }
    return nullptr;
}

class PeelValueResolver final : public InstructionCloneValueResolver {
    luisa::unordered_map<const Value *, Value *> _map;

public:
    void emplace(const Value *from, Value *to) noexcept { _map.emplace(from, to); }
    [[nodiscard]] Value *resolve(const Value *value) noexcept override {
        if (value == nullptr) { return nullptr; }
        if (auto it = _map.find(value); it != _map.end()) { return it->second; }
        return const_cast<Value *>(value);
    }
};

[[nodiscard]] bool analyze_body(const NaturalLoop &loop, BasicBlock *compute,
                                BasicBlock *latch,
                                PhiInst *iv, Instruction *recurrence,
                                Instruction *reduction_combine,
                                VectorizationPlan &plan) noexcept {
    auto record_address = [&](GEPInst *address) noexcept {
        for (auto *recorded : plan.address_insts) {
            if (recorded == address) { return; }
        }
        plan.address_insts.emplace_back(address);
    };
    luisa::unordered_set<Instruction *> body_values;
    for (auto *inst : compute->instructions()) {
        if (inst->is_terminator() || inst == recurrence ||
            inst == reduction_combine) { continue; }
        if (inst->isa<GEPInst>()) {
            // Address producers are fine as long as they only feed the
            // body's loads/stores.
            for (auto *use : inst->use_list()) {
                auto *user = use->user();
                if (user == nullptr || !user->isa<Instruction>()) { return false; }
                auto *user_inst = static_cast<Instruction *>(user);
                if (user_inst->parent_block() != compute ||
                    !(user_inst->isa<LoadInst>() || user_inst->isa<StoreInst>())) {
                    return false;
                }
            }
            continue;
        }
        if (inst->isa<LoadInst>()) {
            AffineIndex addr;
            if (!match_unit_stride_address(inst->operand(0u), iv, loop, addr)) { return false; }
            record_address(addr.address_inst);
            plan.memory_insts.emplace_back(inst);
            body_values.emplace(inst);
            continue;
        }
        if (inst->isa<StoreInst>()) {
            auto *store = static_cast<StoreInst *>(inst);
            AffineIndex addr;
            if (!match_unit_stride_address(store->variable(), iv, loop, addr)) { return false; }
            record_address(addr.address_inst);
            plan.memory_insts.emplace_back(inst);
            continue;
        }
        if (inst->isa<ArithmeticInst>()) {
            auto *arith = static_cast<ArithmeticInst *>(inst);
            if (!is_elementwise_arithmetic(arith->op(), arith->operand_count())) { return false; }
            auto *type = arith->type();
            if (type == nullptr || !type->is_scalar()) { return false; }
            // every operand must be loop-invariant, the iv, or produced in
            // the compute block
            for (auto i = 0u; i < arith->operand_count(); ++i) {
                auto *operand = arith->operand(i);
                if (operand == iv) { continue; }
                if (!operand->isa<Instruction>()) { continue; }
                auto *def_inst = static_cast<Instruction *>(operand);
                if (!loop.contains(def_inst->parent_block())) { continue; }
                if (def_inst->parent_block() != compute) { return false; }
            }
            plan.arith_insts.emplace_back(arith);
            body_values.emplace(arith);
            continue;
        }
        return false;
    }
    // Values produced in the body must stay inside the loop's compute and
    // latch blocks (except the recurrence feeding the induction phi and the
    // reduction combine feeding the accumulator phi).
    for (auto *inst : body_values) {
        for (auto *use : inst->use_list()) {
            auto *user = use->user();
            if (user == nullptr || !user->isa<Instruction>()) { return false; }
            auto *user_inst = static_cast<Instruction *>(user);
            if (user_inst == reduction_combine) { continue; }
            auto *user_block = user_inst->parent_block();
            if (user_block != compute && user_block != latch) { return false; }
        }
    }
    // A loop-defined store value must have a lane-wise mapping. Values
    // produced in the header, the induction recurrence, or a reduction phi
    // execute/evolve at packed-loop granularity and cannot be broadcast as
    // though they were invariant. The induction phi itself is explicitly
    // mapped to consecutive lanes.
    for (auto *inst : plan.memory_insts) {
        if (!inst->isa<StoreInst>()) { continue; }
        auto *value = static_cast<StoreInst *>(inst)->value();
        if (value == iv || value == nullptr ||
            !value->isa<Instruction>()) {
            continue;
        }
        auto *value_inst = static_cast<Instruction *>(value);
        if (loop.contains(value_inst->parent_block()) &&
            !body_values.contains(value_inst)) {
            return false;
        }
    }
    plan.recurrence = recurrence;
    return true;
}

// Verifies loop-carried memory dependences for the scalar gather/scatter
// lowering. The vectorized loop processes chunks of `vf` consecutive
// iterations by gathering all lane loads before scattering all lane stores,
// so same-base accesses are only legal when their constant element offsets are
// separated by at least `vf` (disjoint lane ranges inside a chunk and across
// chunks). Distinct bases must be proven no-alias by alias analysis.
[[nodiscard]] bool memory_dependencies_legal(
    const VectorizationPlan &plan, const NaturalLoop &loop,
    PhiInst *iv, uint32_t vf) noexcept {
    for (auto *a : plan.memory_insts) {
        if (!a->isa<StoreInst>()) { continue; }
        auto *store = static_cast<StoreInst *>(a);
        AffineIndex store_addr;
        if (!match_unit_stride_address(
                store->variable(), iv, loop, store_addr)) {
            return false;
        }
        for (auto *b : plan.memory_insts) {
            if (a == b) { continue; }
            Value *b_address = b->isa<StoreInst>() ?
                                   static_cast<StoreInst *>(b)->variable() :
                                   b->operand(0u);
            AffineIndex other_addr;
            if (!match_unit_stride_address(
                    b_address, iv, loop, other_addr)) {
                return false;
            }
            if (store_addr.base == other_addr.base) {
                if (!store_addr.offset_known || !other_addr.offset_known) {
                    return false;
                }
                auto distance = store_addr.offset - other_addr.offset;
                if (distance < 0) { distance = -distance; }
                if (distance < static_cast<int64_t>(vf)) { return false; }
            } else if (alias_analysis_query(a, b) != AliasResult::NoAlias) {
                return false;
            }
        }
    }
    return true;
}

[[nodiscard]] uint32_t vector_factor_for(
    const VectorizationPlan &plan, const Type *fallback_elem,
    const LoopVectorizationOptions &options,
    const TransformCostEstimator &cost) noexcept {
    // All arithmetic must share one element type family; choose VF by size.
    // A load-only reduction body has no arithmetic and falls back to the
    // accumulator's element type.
    const Type *elem = plan.arith_insts.empty() ?
                           fallback_elem :
                           plan.arith_insts.front()->type();
    if (elem == nullptr) { return 0u; }
    for (auto *arith : plan.arith_insts) {
        if (arith->type() != elem && !arith->type()->is_bool()) { return 0u; }
    }
    if (!elem->is_arithmetic() || elem->is_bool() || elem->is_quantized()) {
        return 0u;
    }
    uint32_t vf = elem->size() >= 8u ? 2u : 4u;
    if (options.max_vector_factor < 2u ||
        options.target_policy.max_vector_lanes < 2u) {
        return 0u;
    }
    if (options.max_vector_factor < vf) { vf = 2u; }
    if (options.target_policy.max_vector_lanes < vf) { vf = 2u; }
    if (vf != 2u && vf != 4u) { return 0u; }
    if (!cost.is_legal_vector_type(elem, vf)) { return 0u; }
    return vf;
}

namespace {
[[nodiscard]] bool debug_reject_reasons_enabled() noexcept {
    static auto enabled = std::getenv("LUISA_DEBUG_VEC") != nullptr;
    return enabled;
}
}// namespace
#define LUISA_VEC_REJECT(reason)                                     \
    do {                                                             \
        if (debug_reject_reasons_enabled()) {                        \
            LUISA_WARNING_WITH_LOCATION(                             \
                "loop vectorization rejected: {}", reason);         \
        }                                                            \
        return false;                                                \
    } while (false)

struct LoopVectorizationSCEVCache {
    luisa::optional<SCEVAnalysis> analysis;
    bool invalid{false};
    void reset() noexcept {
        analysis = luisa::nullopt;
        invalid = false;
    }
};

[[nodiscard]] bool try_vectorize_loop(
    FunctionDefinition *def, const NaturalLoop &loop,
    const LoopVectorizationOptions &options,
    LoopVectorizationInfo &info, MemorySSA *mssa,
    LoopVectorizationSCEVCache &scev_cache) noexcept {
    if (loop.preheader == nullptr || loop.latches.size() != 1u ||
        loop.exit_blocks.size() != 1u) {
        LUISA_VEC_REJECT("missing preheader/single latch/single exit");
    }
    if (loop.exit_edges.size() != 1u ||
        loop.exit_edges.front().first != loop.header) {
        LUISA_VEC_REJECT("non-canonical loop exit edge");
    }
    // Reject loops containing barriers, atomics, calls, ray-query operations,
    // volatile accesses, coroutine operations, allocas, switches/indexed
    // branches, or non-canonical internal branches.
    {
        for (auto *inst : loop.header->instructions()) {
            if (loop_vectorization_is_forbidden_instruction(
                    inst, true, inst->is_terminator())) {
                LUISA_VEC_REJECT("forbidden instruction in loop header");
            }
        }
        for (auto *block : loop.body_blocks) {
            for (auto *inst : block->instructions()) {
                if (loop_vectorization_is_forbidden_instruction(
                        inst, false, inst->is_terminator())) {
                    LUISA_VEC_REJECT("forbidden instruction in loop body");
                }
            }
        }
    }
    auto bounds = analyze_loop_bounds(loop);
    if (!bounds.is_valid() || !bounds.stride_is_constant ||
        bounds.stride != 1 || !bounds.normalized_strict_less) {
        LUISA_VEC_REJECT("no unit-stride canonical counted loop");
    }
    if (bounds.comparison_inst == nullptr || bounds.bound_value == nullptr ||
        bounds.induction_phi == nullptr ||
        bounds.bound_value->type() != bounds.induction_phi->type()) {
        LUISA_VEC_REJECT("malformed loop bound comparison");
    }
    bool symbolic_trip = false;
    uint64_t trip_count = 0u;
    if (bounds.trip_count_is_constant) {
        trip_count = bounds.constant_trip_count;
    } else {
        if (!options.enable_symbolic_trip_count) {
            LUISA_VEC_REJECT("symbolic trip count disabled");
        }
        if (!scev_cache.analysis.has_value()) {
            SCEVAnalysis scev;
            auto scev_info = scev.analyze(def);
            scev_cache.invalid = scev_info.invalid_function_count != 0u;
            scev_cache.analysis.emplace(std::move(scev));
        }
        if (scev_cache.invalid) {
            LUISA_VEC_REJECT("scev analysis failed");
        }
        auto trip = scev_cache.analysis->get_trip_count(loop.header);
        if (!trip.is_known || trip.is_constant ||
            trip.symbolic_count == nullptr) {
            LUISA_VEC_REJECT("unknown trip count");
        }
        if (trip.induction_phi != nullptr &&
            trip.induction_phi != bounds.induction_phi) {
            LUISA_VEC_REJECT("scev induction mismatch");
        }
        int64_t start_constant = 0;
        if (!decode_constant_int_loopvec_detail::decode_constant_int(
                bounds.start_value, start_constant) ||
            start_constant != 0) {
            LUISA_VEC_REJECT("symbolic trip count requires zero start");
        }
        auto *iv_type = bounds.induction_phi->type();
        if (iv_type == nullptr ||
            !(iv_type->is_int() || iv_type->is_uint())) {
            LUISA_VEC_REJECT("symbolic trip count requires integer iv");
        }
        symbolic_trip = true;
    }
    auto *latch = loop.latches.front();
    // The latch must branch back unconditionally.
    auto *latch_term = latch->terminator();
    if (latch_term == nullptr || !latch_term->isa<BranchInst>() ||
        static_cast<BranchInst *>(latch_term)->target_block() != loop.header) {
        return false;
    }
    // Find the induction recurrence instruction.
    Instruction *recurrence = nullptr;
    for (auto i = 0u; i < bounds.induction_phi->incoming_count(); ++i) {
        auto incoming = bounds.induction_phi->incoming(i);
        if (incoming.block == latch && incoming.value->isa<Instruction>()) {
            recurrence = static_cast<Instruction *>(incoming.value);
        }
    }
    if (recurrence == nullptr) { LUISA_VEC_REJECT("no recurrence in latch"); }
    // The old recurrence is deleted after the induction phi is rewired.
    // Therefore its only legal user is that phi incoming. A body computation
    // (or any other user) would otherwise be left dangling, and broadcasting
    // the recurrence into vector code would also place a use before its
    // definition.
    for (auto *use : recurrence->use_list()) {
        if (use->user() != bounds.induction_phi) {
            LUISA_VEC_REJECT("induction recurrence has extra users");
        }
    }

    // The header runs once per packed group after vectorization. Any
    // observable header instruction would therefore execute fewer times.
    for (auto *inst : loop.header->instructions()) {
        if (inst->isa<PhiInst>() || inst->is_terminator()) { continue; }
        if (!get_memory_info(inst).is_pure()) {
            LUISA_VEC_REJECT("observable header instruction");
        }
    }
    // Resolve the compute block: either the single-block form (the body is
    // the latch) or the canonical two-block form (compute -> latch), where
    // the latch holds only the recurrence and the back branch and the
    // compute block falls through to it unconditionally.
    BasicBlock *compute = nullptr;
    if (loop.body_blocks.size() == 1u && loop.body_blocks.front() == latch) {
        compute = latch;
    } else if (loop.body_blocks.size() == 2u) {
        auto *other = loop.body_blocks.front() == latch ?
                          loop.body_blocks.back() :
                          loop.body_blocks.front();
        if (other == latch) { LUISA_VEC_REJECT("degenerate body blocks"); }
        auto latch_is_empty = true;
        for (auto *inst : latch->instructions()) {
            if (inst != recurrence && !inst->is_terminator()) {
                latch_is_empty = false;
                break;
            }
        }
        if (!latch_is_empty) { LUISA_VEC_REJECT("non-empty latch in two-block body"); }
        auto *other_term = other->terminator();
        if (other_term == nullptr || !other_term->isa<BranchInst>() ||
            static_cast<BranchInst *>(other_term)->target_block() != latch) {
            LUISA_VEC_REJECT("compute block does not fall through to latch");
        }
        compute = other;
    } else {
        LUISA_VEC_REJECT("multi-block body");
    }
    // Besides the induction phi, at most one loop-carried reduction
    // accumulator is allowed: acc = phi(preheader: start, latch: acc <op> x)
    // with <op> in {add, mul, min, max} and a per-lane value x produced in
    // the body (or the induction variable itself).
    auto *iv = bounds.induction_phi;
    ReductionInfo reduction;
    for (auto *inst : loop.header->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        if (inst == iv) { continue; }
        if (reduction.phi != nullptr) { return false; }// at most one reduction
        auto *acc = static_cast<PhiInst *>(inst);
        auto *type = acc->type();
        if (type == nullptr || !type->is_scalar() ||
            !type->is_arithmetic() || type->is_bool() ||
            type->is_quantized()) {
            return false;
        }
        // Floating-point horizontal reassociation requires an explicit
        // fast-math contract; integer add/mul/min/max are exact.
        if (type->is_float() && !options.enable_fast_math) {
            return false;
        }
        Value *start = nullptr;
        Value *combine_value = nullptr;
        for (auto i = 0u; i < acc->incoming_count(); ++i) {
            auto incoming = acc->incoming(i);
            if (incoming.block == loop.preheader) { start = incoming.value; }
            if (incoming.block == latch) { combine_value = incoming.value; }
        }
        if (start == nullptr || combine_value == nullptr ||
            !combine_value->isa<ArithmeticInst>()) {
            return false;
        }
        auto *combine = static_cast<ArithmeticInst *>(combine_value);
        if (combine->parent_block() != compute || combine == recurrence ||
            !is_reduction_op(combine->op()) || combine->operand_count() != 2u) {
            return false;
        }
        Value *x = nullptr;
        if (combine->operand(0u) == acc) {
            x = combine->operand(1u);
        } else if (combine->operand(1u) == acc) {
            x = combine->operand(0u);
        } else {
            return false;
        }
        // x must vary per lane: the induction variable or an instruction in
        // the latch that the vectorizer can pack.
        if (x != iv) {
            if (!x->isa<Instruction>()) { return false; }
            auto *x_inst = static_cast<Instruction *>(x);
            if (x_inst->parent_block() != compute ||
                !(x_inst->isa<LoadInst>() || x_inst->isa<ArithmeticInst>())) {
                return false;
            }
        }
        // The combine result must feed only the accumulator phi.
        for (auto *use : combine->use_list()) {
            if (use->user() != acc) { return false; }
        }
        reduction.phi = acc;
        reduction.combine = combine;
        reduction.op = combine->op();
        reduction.value = x;
    }

    VectorizationPlan plan;
    if (!analyze_body(loop, compute, latch, iv, recurrence, reduction.combine, plan)) {
        LUISA_VEC_REJECT("body analysis failed");
    }
    // Nothing to vectorize without arithmetic on loaded data, unless a
    // reduction folds the loaded values directly.
    if (plan.arith_insts.empty() && reduction.phi == nullptr) {
        LUISA_VEC_REJECT("no arithmetic and no reduction");
    }
    TransformCostEstimator cost{options.target_policy};
    auto vf = vector_factor_for(plan, reduction.phi != nullptr ?
                                           reduction.phi->type() :
                                           nullptr,
                                options, cost);
    if (vf == 0u ||
        (!symbolic_trip && trip_count < vf)) {
        LUISA_VEC_REJECT("bad vector factor");
    }

    auto *module = def->parent_module();
    auto *elem_type = plan.arith_insts.empty() ?
                          reduction.phi->type() :
                          plan.arith_insts.front()->type();
    auto *vector_type = Type::vector(elem_type, vf);
    if (vector_type == nullptr) { return false; }
    // The reduction accumulator must match the packed element type.
    if (reduction.phi != nullptr && reduction.phi->type() != elem_type) {
        return false;
    }
    // The gather/scatter lowering must preserve the pointee and value type of
    // every scalar access. Mixing equal-width element types is not sufficient.
    for (auto *inst : plan.memory_insts) {
        if (inst->isa<LoadInst>()) {
            if (inst->type() != elem_type) { return false; }
        } else {
            auto *store = static_cast<StoreInst *>(inst);
            if (store->value()->type() != elem_type) { return false; }
        }
    }
    for (auto *arith : plan.arith_insts) {
        for (auto i = 0u; i < arith->operand_count(); ++i) {
            auto *operand = arith->operand(i);
            if (operand == nullptr || operand->type() == nullptr ||
                Type::vector(operand->type(), vf) == nullptr) {
                return false;
            }
        }
    }
    // Loop-carried memory dependence legality: same-base accesses need
    // disjoint constant element offsets separated by at least VF; distinct
    // bases must be proven NoAlias.
    if (!memory_dependencies_legal(plan, loop, iv, vf)) {
        LUISA_VEC_REJECT("unsafe loop-carried memory dependence");
    }
    // MemorySSA legality: every loop memory operation must have a valid
    // access, and the loop must not contain clobber-all accesses.
    if (mssa == nullptr || !mssa->is_valid()) {
        LUISA_VEC_REJECT("memory ssa unavailable");
    }
    for (auto *inst : plan.memory_insts) {
        auto *access = mssa->get_access(inst);
        if (access == nullptr || mssa->is_clobber_all(access)) {
            LUISA_VEC_REJECT("clobber-all loop memory access");
        }
    }
    // GPU-safe mode only accepts packed 16-bit ALU loops (the current
    // gather/scatter lowering is not a contiguous vector memory op).
    if (options.packed_fp16_only &&
        !loop_vectorization_is_packed_16bit(elem_type)) {
        LUISA_VEC_REJECT("packed-fp16-only rejects scalar gather loop");
    }
    // Target-aware profitability gate: vector body cost must be strictly
    // cheaper than VF scalar iterations, and the vector register footprint
    // must respect the policy cap.
    {
        uint32_t scalar_alu_cost = 0u;
        uint32_t vector_alu_cost = 0u;
        for (auto *arith : plan.arith_insts) {
            auto *result_type = arith->type();
            auto *op_element = (result_type != nullptr &&
                                result_type->is_vector()) ?
                                   result_type->element() :
                                   result_type;
            scalar_alu_cost += cost.scalar_op_cost(arith->op(), op_element);
            vector_alu_cost += cost.vector_op_cost(
                arith->op(), op_element, vf);
        }
        if (reduction.phi != nullptr) {
            vector_alu_cost += cost.reduction_cost(
                reduction_instruction_op(reduction.op), elem_type, vf);
        }
        uint32_t load_count = 0u;
        uint32_t store_count = 0u;
        for (auto *inst : plan.memory_insts) {
            if (inst->isa<LoadInst>()) {
                ++load_count;
            } else {
                ++store_count;
            }
        }
        auto memory_count = load_count + store_count;
        auto scalar_body_cost =
            scalar_alu_cost +
            memory_count * cost.scalar_memory_cost(elem_type);
        auto scalar_total =
            static_cast<uint64_t>(vf) * scalar_body_cost;
        auto vector_body_cost =
            vector_alu_cost +
            memory_count * cost.vector_memory_cost(elem_type, vf) +
            load_count * cost.insert_cost(1u) +
            store_count * vf * cost.extract_cost(1u);
        if (static_cast<uint64_t>(vector_body_cost) >= scalar_total) {
            LUISA_VEC_REJECT("vector body not strictly profitable");
        }
        if (cost.register_slots_32b(vector_type) >
            options.target_policy.max_live_reg_increase_32b) {
            LUISA_VEC_REJECT("vector register pressure exceeds policy cap");
        }
    }

    // The scalar instructions below are erased or replaced by one-to-many
    // gather/scatter operations. XIR metadata can carry semantic constraints,
    // so there is no generally valid owner for an annotation after this
    // rewrite. Reject before the first CFG or operand mutation.
    auto has_metadata = [](const Instruction *instruction) noexcept {
        return instruction != nullptr &&
               !instruction->metadata_list().empty();
    };
    if (has_metadata(recurrence) ||
        has_metadata(reduction.combine)) {
        return false;
    }
    // Each scalar address producer loses its memory uses and is represented by
    // multiple lane GEPs. Keeping an annotated but now-dead GEP would neither
    // preserve the annotation's execution point nor provide a unique
    // replacement owner.
    for (auto *instruction : plan.address_insts) {
        if (has_metadata(instruction)) { return false; }
    }
    for (auto *instruction : plan.memory_insts) {
        if (has_metadata(instruction)) { return false; }
    }
    for (auto *instruction : plan.arith_insts) {
        if (has_metadata(instruction)) { return false; }
    }
    Value *symbolic_mask = nullptr;
    if (symbolic_trip) {
        // The symbolic epilogue clones header scalar instructions and the
        // loop body into new blocks; block/instruction annotations would be
        // duplicated across the vector loop and its scalar epilogue.
        if (!loop.header->metadata_list().empty() ||
            !compute->metadata_list().empty() ||
            (latch != compute && !latch->metadata_list().empty())) {
            return false;
        }
        auto past_phis = false;
        for (auto *inst : loop.header->instructions()) {
            if (!past_phis && inst->isa<PhiInst>()) { continue; }
            past_phis = true;
            if (inst->is_terminator()) { continue; }
            if (has_metadata(inst)) { return false; }
        }
        // Validate that every external use of a loop-defined value is a
        // canonical LCSSA incoming on an exit-block PHI for the induction or
        // reduction accumulator. Everything else would need explicit
        // live-out threading through the scalar epilogue loop.
        auto *exit_block = loop.exit_blocks.front();
        luisa::vector<BasicBlock *> blocks;
        blocks.emplace_back(loop.header);
        for (auto *b : loop.body_blocks) { blocks.emplace_back(b); }
        for (auto *block : blocks) {
            for (auto *inst : block->instructions()) {
                for (auto *use : inst->use_list()) {
                    auto *user = use->user();
                    if (user == nullptr || !user->isa<Instruction>()) {
                        return false;
                    }
                    auto *user_inst = static_cast<Instruction *>(user);
                    auto *user_block = user_inst->parent_block();
                    if (user_block != nullptr &&
                        loop.contains(user_block)) {
                        continue;
                    }
                    if (user_inst->isa<PhiInst>() &&
                        user_block == exit_block &&
                        (inst == iv ||
                         (reduction.phi != nullptr &&
                          inst == reduction.phi))) {
                        continue;
                    }
                    return false;
                }
            }
        }
        // Validate the header bound comparison contains the original bound
        // operand before any mutation.
        auto bound_operand_found = false;
        for (auto i = 0u; i < bounds.comparison_inst->operand_count(); ++i) {
            if (bounds.comparison_inst->operand(i) == bounds.bound_value) {
                bound_operand_found = true;
                break;
            }
        }
        if (!bound_operand_found) { return false; }
        symbolic_mask = make_int_constant(
            module, iv->type(), -static_cast<int64_t>(vf));
        if (symbolic_mask == nullptr) { return false; }
    }

    // Symbolic trip count: keep the vector main loop for the bulk multiple
    // of VF iterations and emit a scalar remainder epilogue loop executing the
    // trailing `N % VF` iterations.
    if (symbolic_trip) {
        auto *exit_block = loop.exit_blocks.front();
        auto *orig_branch = static_cast<ConditionalBranchInst *>(
            loop.header->terminator());
        luisa::vector<Instruction *> header_scalar_insts;
        {
            auto past_phis = false;
            for (auto *inst : loop.header->instructions()) {
                if (!past_phis && inst->isa<PhiInst>()) { continue; }
                past_phis = true;
                if (inst->is_terminator()) { continue; }
                header_scalar_insts.emplace_back(inst);
            }
        }
        luisa::vector<BasicBlock *> template_blocks;
        if (compute != latch) { template_blocks.emplace_back(compute); }
        template_blocks.emplace_back(latch);

        auto *ep_preheader = def->create_basic_block();
        auto *ep_header = def->create_basic_block();
        auto *ep_body = def->create_basic_block();

        // Epilogue preheader carries the LCSSA exit values of the vector loop.
        XIRBuilder pre_builder;
        pre_builder.set_insertion_point(ep_preheader);
        auto *iv_exit = pre_builder.phi(iv->type());
        iv_exit->add_incoming(iv, loop.header);
        PhiInst *acc_exit = nullptr;
        if (reduction.phi != nullptr) {
            acc_exit = pre_builder.phi(reduction.phi->type());
            acc_exit->add_incoming(reduction.phi, loop.header);
        }
        pre_builder.br(ep_header);

        // Epilogue header: induction and (optional) reduction accumulator
        // phis, cloned scalar header instructions, and the exit test.
        XIRBuilder header_builder;
        header_builder.set_insertion_point(ep_header);
        auto *ep_iv = header_builder.phi(iv->type());
        ep_iv->add_incoming(iv_exit, ep_preheader);
        PhiInst *ep_acc = nullptr;
        if (reduction.phi != nullptr) {
            ep_acc = header_builder.phi(reduction.phi->type());
            ep_acc->add_incoming(acc_exit, ep_preheader);
        }
        PeelValueResolver resolver;
        resolver.emplace(iv, ep_iv);
        if (reduction.phi != nullptr) {
            resolver.emplace(reduction.phi, ep_acc);
        }
        for (auto *inst : header_scalar_insts) {
            auto *cloned = inst->clone_with_metadata(header_builder, resolver);
            resolver.emplace(inst, cloned);
        }
        auto true_is_body = loop.contains(orig_branch->true_block());
        auto *ep_branch_condition = resolver.resolve(orig_branch->condition());
        LUISA_ASSERT(ep_branch_condition != nullptr,
                     "Loop vectorization lost the epilogue condition.");
        if (true_is_body) {
            header_builder.cond_br(ep_branch_condition, ep_body, exit_block);
        } else {
            header_builder.cond_br(ep_branch_condition, exit_block, ep_body);
        }

        // Epilogue body: clone of the original scalar body with the
        // induction and accumulator mapped to the epilogue phis.
        XIRBuilder body_builder;
        body_builder.set_insertion_point(ep_body);
        for (auto *tb : template_blocks) {
            for (auto *inst : tb->instructions()) {
                if (inst->is_terminator()) { continue; }
                auto *cloned = inst->clone_with_metadata(body_builder, resolver);
                resolver.emplace(inst, cloned);
            }
        }
        auto *ep_next = resolver.resolve(recurrence);
        LUISA_ASSERT(ep_next != nullptr,
                     "Loop vectorization lost the epilogue recurrence.");
        ep_iv->add_incoming(ep_next, ep_body);
        if (reduction.phi != nullptr) {
            auto *ep_combine = resolver.resolve(reduction.combine);
            LUISA_ASSERT(ep_combine != nullptr,
                         "Loop vectorization lost the epilogue reduction.");
            ep_acc->add_incoming(ep_combine, ep_body);
        }
        body_builder.br(ep_header);

        // Retarget the vector loop's exit edge to the epilogue preheader.
        if (orig_branch->true_block() == exit_block) {
            orig_branch->set_true_target(ep_preheader);
        } else {
            LUISA_ASSERT(orig_branch->false_block() == exit_block,
                         "Loop vectorization lost the header exit edge.");
            orig_branch->set_false_target(ep_preheader);
        }
        // Exit-block PHIs now observe the epilogue loop's exit edge.
        for (auto *inst : exit_block->instructions()) {
            if (!inst->isa<PhiInst>()) { break; }
            auto *phi = static_cast<PhiInst *>(inst);
            for (auto i = 0u; i < phi->incoming_count(); ++i) {
                auto incoming = phi->incoming(i);
                if (incoming.block != loop.header) { continue; }
                Value *mapped = incoming.value;
                if (mapped == iv) {
                    mapped = ep_iv;
                } else if (reduction.phi != nullptr &&
                           mapped == reduction.phi) {
                    mapped = ep_acc;
                }
                phi->set_incoming(i, mapped, ep_header);
            }
        }
        // Vector main-loop bound: vec_limit = bound & ~(VF - 1).
        XIRBuilder preheader_builder;
        preheader_builder.set_insertion_point(
            loop.preheader->terminator()->prev());
        auto *vec_limit = preheader_builder.call(
            iv->type(), ArithmeticOp::BINARY_BIT_AND,
            {bounds.bound_value, symbolic_mask});
        auto bound_replaced = false;
        for (auto i = 0u; i < bounds.comparison_inst->operand_count(); ++i) {
            if (bounds.comparison_inst->operand(i) == bounds.bound_value) {
                bounds.comparison_inst->set_operand(i, vec_limit);
                bound_replaced = true;
            }
        }
        LUISA_ASSERT(bound_replaced,
                     "Loop vectorization lost the symbolic loop bound.");
    }

    // Remainder handling: when the trip count is not a multiple of the
    // vector factor, tighten the loop bound to the largest multiple and
    // peel the trailing iterations as straight-line scalar clones between
    // the header's exit edge and the exit block.
    auto remainder = trip_count % vf;
    if (!symbolic_trip && remainder != 0u) {
        // Peeling a reduction's trailing iterations would require threading
        // the accumulator through the peel chain; rejected for now.
        if (reduction.phi != nullptr) { return false; }
        // Tightening the main-loop bound leaves its header phis at the first
        // peeled IV. A loop-defined value observed after the loop would then
        // differ from the scalar loop's value at the original failing check.
        // Until the peel chain explicitly carries those live-outs, reject.
        if (loop_vectorization_has_external_value_uses(loop)) { return false; }
        auto *exit_block = loop.exit_blocks.front();
        // Exit phis may only consume loop-invariant values from the header
        // edge (the peeled clones cannot reproduce loop-defined values on
        // the retargeted edge).
        for (auto *inst : exit_block->instructions()) {
            if (!inst->isa<PhiInst>()) { break; }
            auto *phi = static_cast<PhiInst *>(inst);
            for (auto i = 0u; i < phi->incoming_count(); ++i) {
                auto incoming = phi->incoming(i);
                if (incoming.block != loop.header) { continue; }
                auto *value = incoming.value;
                if (value != nullptr && value->isa<Instruction>() &&
                    loop.contains(static_cast<Instruction *>(value)->parent_block())) {
                    return false;
                }
            }
        }
        // Header non-phi instructions (e.g. index GEPs computed in the
        // header) are referenced by the body and must be cloned into each
        // peel with the constant induction value, so they must be pure.
        luisa::vector<Instruction *> header_scalar_insts;
        {
            auto past_phis = false;
            for (auto *inst : loop.header->instructions()) {
                if (!past_phis && inst->isa<PhiInst>()) { continue; }
                past_phis = true;
                if (inst->is_terminator()) { continue; }
                if (!inst->isa<GEPInst>() && !inst->isa<ArithmeticInst>()) {
                    LUISA_VEC_REJECT("impure header instruction with remainder");
                }
                header_scalar_insts.emplace_back(inst);
            }
        }
        // Peeling clones the header computations and each template block.
        // Block annotations and instruction annotations would be duplicated
        // onto multiple dynamic iterations without a proven metadata rule.
        if (!loop.header->metadata_list().empty() ||
            !compute->metadata_list().empty() ||
            !latch->metadata_list().empty()) {
            return false;
        }
        for (auto *instruction : header_scalar_insts) {
            if (has_metadata(instruction)) { return false; }
        }
        auto block_has_metadata =
            [&](BasicBlock *block) noexcept {
                for (auto *instruction :
                     block->instructions()) {
                    if (has_metadata(instruction)) {
                        return true;
                    }
                }
                return false;
            };
        if (block_has_metadata(compute) ||
            (latch != compute &&
             block_has_metadata(latch))) {
            return false;
        }
        int64_t bound_constant = 0;
        if (!decode_constant_int_loopvec_detail::decode_constant_int(bounds.bound_value, bound_constant) ||
            bound_constant <
                std::numeric_limits<int64_t>::min() +
                    static_cast<int64_t>(remainder)) {
            return false;
        }
        auto main_bound_constant =
            bound_constant - static_cast<int64_t>(remainder);
        auto *new_bound = make_int_constant(
            module, iv->type(), main_bound_constant);
        if (new_bound == nullptr) { return false; }
        // Tighten the bound in the header comparison.
        {
            auto *header_branch = static_cast<ConditionalBranchInst *>(
                loop.header->terminator());
            auto *condition = header_branch->condition();
            if (condition == nullptr || !condition->isa<ArithmeticInst>()) {
                return false;
            }
            auto *cmp = static_cast<ArithmeticInst *>(condition);
            auto bound_replaced = false;
            for (auto i = 0u; i < cmp->operand_count(); ++i) {
                if (cmp->operand(i) == bounds.bound_value) {
                    cmp->set_operand(i, new_bound);
                    bound_replaced = true;
                }
            }
            if (!bound_replaced) { return false; }
        }
        // Clone the scalar body for each trailing iteration with the
        // induction variable mapped to its constant value. The template is
        // the compute block plus the latch (identical for single-block
        // bodies).
        luisa::vector<BasicBlock *> template_blocks;
        if (compute != latch) { template_blocks.emplace_back(compute); }
        template_blocks.emplace_back(latch);
        struct PeelIteration {
            BasicBlock *entry;
            BasicBlock *back;
        };
        luisa::vector<PeelIteration> peel_blocks;
        peel_blocks.reserve(remainder);
        for (auto k = 0u; k < remainder; ++k) {
            PeelValueResolver resolver;
            luisa::unordered_map<BasicBlock *, BasicBlock *> block_map;
            for (auto *tb : template_blocks) {
                auto *clone = def->create_basic_block();
                block_map.emplace(tb, clone);
                resolver.emplace(tb, clone);
            }
            auto iv_value =
                main_bound_constant + static_cast<int64_t>(k);
            auto *iv_constant = make_int_constant(module, iv->type(), iv_value);
            if (iv_constant == nullptr) { return false; }
            resolver.emplace(iv, iv_constant);
            // Clone the header's scalar instructions (index expressions
            // using the induction variable) into this peel's entry so the
            // body clones resolve them to the constant-induction versions.
            {
                XIRBuilder header_builder;
                header_builder.set_insertion_point(block_map[template_blocks.front()]);
                for (auto *inst : header_scalar_insts) {
                    auto *cloned = inst->clone_with_metadata(header_builder, resolver);
                    resolver.emplace(inst, cloned);
                }
            }
            for (auto *tb : template_blocks) {
                XIRBuilder peel_builder;
                peel_builder.set_insertion_point(block_map[tb]);
                for (auto *inst : tb->instructions()) {
                    auto *cloned = inst->clone_with_metadata(peel_builder, resolver);
                    resolver.emplace(inst, cloned);
                }
            }
            peel_blocks.emplace_back(PeelIteration{
                .entry = block_map[template_blocks.front()],
                .back = block_map[template_blocks.back()]});
        }
        // Rewire: header exit arm -> peel[0] -> ... -> peel[r-1] -> exit.
        {
            auto *header_branch = static_cast<ConditionalBranchInst *>(
                loop.header->terminator());
            if (header_branch->true_block() == exit_block) {
                header_branch->set_true_target(peel_blocks.front().entry);
            } else {
                LUISA_ASSERT(header_branch->false_block() == exit_block,
                             "Loop vectorization lost the header exit edge.");
                header_branch->set_false_target(peel_blocks.front().entry);
            }
            for (auto k = 0u; k + 1u < remainder; ++k) {
                static_cast<BranchInst *>(peel_blocks[k].back->terminator())
                    ->set_target_block(peel_blocks[k + 1u].entry);
            }
            static_cast<BranchInst *>(peel_blocks.back().back->terminator())
                ->set_target_block(exit_block);
        }
        // Exit phis' header edge now comes from the last peel block.
        for (auto *inst : exit_block->instructions()) {
            if (!inst->isa<PhiInst>()) { break; }
            auto *phi = static_cast<PhiInst *>(inst);
            for (auto i = 0u; i < phi->incoming_count(); ++i) {
                if (phi->incoming(i).block == loop.header) {
                    phi->set_incoming(i, phi->incoming(i).value,
                                      peel_blocks.back().back);
                }
            }
        }
    }

    XIRBuilder builder;
    builder.set_insertion_point(compute->instructions().front()->prev());

    luisa::unordered_map<const Value *, Value *> scalar_to_vector;
    // Per-lane index offsets, cached by (index, lane): keying on the index
    // alone would alias every lane > 0 to the same offset.
    luisa::unordered_map<const Value *, luisa::unordered_map<uint32_t, Value *>> lane_index;
    auto index_plus_lane = [&](Value *index, uint32_t lane) noexcept -> Value * {
        if (lane == 0u) { return index; }
        if (auto it = lane_index.find(index); it != lane_index.end()) {
            if (auto jt = it->second.find(lane); jt != it->second.end()) {
                return jt->second;
            }
        }
        auto *kc = make_int_constant(
            module, index->type(), static_cast<int64_t>(lane));
        LUISA_ASSERT(kc != nullptr,
                     "Loop vectorization requires an integer index.");
        auto *added = builder.call(index->type(), ArithmeticOp::BINARY_ADD, {index, kc});
        lane_index[index].emplace(lane, added);
        return added;
    };
    auto broadcast = [&](Value *scalar) noexcept -> Value * {
        if (auto it = scalar_to_vector.find(scalar); it != scalar_to_vector.end()) {
            return it->second;
        }
        luisa::vector<Value *> lanes;
        lanes.reserve(vf);
        for (auto k = 0u; k < vf; ++k) { lanes.emplace_back(scalar); }
        auto *vec = builder.call(Type::vector(scalar->type(), vf),
                                 ArithmeticOp::AGGREGATE, lanes);
        scalar_to_vector.emplace(scalar, vec);
        return vec;
    };

    // Vectorized induction variable for data uses of iv.
    {
        luisa::vector<Value *> lanes;
        lanes.reserve(vf);
        for (auto k = 0u; k < vf; ++k) {
            lanes.emplace_back(index_plus_lane(iv, k));
        }
        auto *vec_iv = builder.call(Type::vector(iv->type(), vf),
                                    ArithmeticOp::AGGREGATE, lanes);
        scalar_to_vector.emplace(iv, vec_iv);
    }

    // Gather loads into vectors.
    for (auto *inst : plan.memory_insts) {
        if (!inst->isa<LoadInst>()) { continue; }
        AffineIndex addr;
        static_cast<void>(match_unit_stride_address(inst->operand(0u), iv, loop, addr));
        luisa::vector<Value *> lanes;
        lanes.reserve(vf);
        for (auto k = 0u; k < vf; ++k) {
            auto *lane_index_value = index_plus_lane(addr.index, k);
            auto *gep = builder.gep(elem_type, addr.base, {lane_index_value});
            lanes.emplace_back(builder.load(elem_type, gep));
        }
        auto *vec = builder.call(Type::vector(inst->type(), vf),
                                 ArithmeticOp::AGGREGATE, lanes);
        scalar_to_vector.emplace(inst, vec);
    }

    // Vector arithmetic.
    for (auto *arith : plan.arith_insts) {
        luisa::vector<Value *> operands;
        operands.reserve(arith->operand_count());
        for (auto i = 0u; i < arith->operand_count(); ++i) {
            auto *operand = arith->operand(i);
            if (auto it = scalar_to_vector.find(operand); it != scalar_to_vector.end()) {
                operands.emplace_back(it->second);
            } else {
                operands.emplace_back(broadcast(operand));
            }
        }
        auto *result_type = arith->type()->is_bool() ?
                                Type::vector(arith->type(), vf) :
                                vector_type;
        auto *vec = builder.call(result_type, arith->op(), operands);
        scalar_to_vector.emplace(arith, vec);
        info.created_vector_inst_count++;
    }

    // Scatter stores lane by lane.
    luisa::vector<Instruction *> erase_list;
    for (auto *inst : plan.memory_insts) {
        if (!inst->isa<StoreInst>()) { continue; }
        auto *store = static_cast<StoreInst *>(inst);
        AffineIndex addr;
        static_cast<void>(match_unit_stride_address(store->variable(), iv, loop, addr));
        auto *value = store->value();
        for (auto k = 0u; k < vf; ++k) {
            auto *lane_index_value = index_plus_lane(addr.index, k);
            auto *gep = builder.gep(elem_type, addr.base, {lane_index_value});
            Value *lane_value = value;
            if (auto it = scalar_to_vector.find(value); it != scalar_to_vector.end()) {
                uint32_t lane = k;
                auto *lane_const = module->create_constant(Type::of<uint32_t>(), &lane);
                lane_value = builder.call(elem_type, ArithmeticOp::EXTRACT,
                                          {it->second, lane_const});
            }
            builder.store(gep, lane_value);
        }
    }

    // Reduction: fold the packed lanes horizontally with the native
    // REDUCE_* operation, then combine with the scalar accumulator. The
    // accumulator phi's latch incoming is rewired to the new combine; the
    // original combine is erased below. Keeping the accumulator scalar avoids
    // materializing identity elements for arbitrary element types.
    if (reduction.phi != nullptr) {
        auto it = scalar_to_vector.find(reduction.value);
        LUISA_ASSERT(it != scalar_to_vector.end(),
                     "Loop vectorization lost the reduction value.");
        auto *vec_x = it->second;
        auto *folded = builder.call(
            elem_type, reduction_instruction_op(reduction.op), {vec_x});
        info.created_vector_inst_count++;
        auto *new_combine = builder.call(elem_type, reduction.op,
                                         {reduction.phi, folded});
        for (auto i = 0u; i < reduction.phi->incoming_count(); ++i) {
            if (reduction.phi->incoming(i).block == latch) {
                reduction.phi->set_incoming(i, new_combine, latch);
            }
        }
    }

    // New recurrence: iv + VF.
    auto *vf_const = make_int_constant(
        module, iv->type(), static_cast<int64_t>(vf));
    LUISA_ASSERT(vf_const != nullptr,
                 "Loop vectorization requires an integer induction variable.");
    auto *new_recurrence = builder.call(iv->type(), ArithmeticOp::BINARY_ADD,
                                        {iv, vf_const});
    for (auto i = 0u; i < iv->incoming_count(); ++i) {
        if (iv->incoming(i).block == latch) {
            iv->set_incoming(i, new_recurrence, latch);
        }
    }

    // Erase the original scalar body, users before definitions so use lists
    // stay valid throughout the mutation: stores, then the reduction combine
    // (a user of the packed value), then arithmetic, then loads, then the
    // old recurrence.
    for (auto *inst : plan.memory_insts) {
        if (inst->isa<StoreInst>()) { erase_list.emplace_back(inst); }
    }
    if (reduction.combine != nullptr) { erase_list.emplace_back(reduction.combine); }
    for (auto iter = plan.arith_insts.rbegin();
         iter != plan.arith_insts.rend(); ++iter) {
        erase_list.emplace_back(*iter);
    }
    for (auto *inst : plan.memory_insts) {
        if (inst->isa<LoadInst>()) { erase_list.emplace_back(inst); }
    }
    erase_list.emplace_back(recurrence);
    for (auto *inst : erase_list) {
        static_cast<void>(inst->remove_self());
    }
    info.vectorized_loop_count++;
    return true;
}

}// namespace

[[nodiscard]] static LoopVectorizationOptions
legacy_loop_vectorization_options() noexcept {
    return LoopVectorizationOptions{
        .target_policy = TargetTransformPolicy::cpu_simd(),
        .packed_fp16_only = false,
        .enable_symbolic_trip_count = true,
        .enable_fast_math = false,
        .max_vector_factor = 4u};
}

static void loop_vectorization_run(
    Function *function, const LoopVectorizationOptions &options,
    LoopVectorizationInfo &info) noexcept {
    if (function == nullptr) { return; }
    auto *def = function->definition();
    if (def == nullptr) { return; }
    if (contains_structured_control_flow(def)) {
        ++info.structured_cfg_error_count;
        LUISA_WARNING_WITH_LOCATION(
            "Loop vectorization rejected structured CFG; run destructure_cfg first. "
            "IR was left unchanged.");
        return;
    }
    if (!function_may_have_loops(def)) { return; }
    // Vectorization can create a peeled remainder CFG and rewrites loop
    // recurrences. Never carry NaturalLoop/DominatorTree/MemorySSA facts
    // across a successful mutation: rediscover before considering another
    // loop.
    LoopVectorizationSCEVCache scev_cache;
    for (;;) {
        auto dom_tree = compute_dom_tree(def);
        auto loops = discover_natural_loops(def, dom_tree);
        MemorySSA mssa;
        mssa.build(def, dom_tree);
        auto vectorized = false;
        for (auto &loop : loops) {
            if (try_vectorize_loop(def, loop, options, info, &mssa,
                                   scev_cache)) {
                vectorized = true;
                break;
            }
        }
        if (!vectorized) { break; }
        // Structural and SCEV facts may be stale after a rewrite.
        scev_cache.reset();
    }
}

[[nodiscard]] static bool loop_vectorization_preflight_module(
    Module *module, LoopVectorizationInfo &info) noexcept {
    if (module == nullptr) { return true; }
    for (auto *function : module->function_list()) {
        auto *def = function == nullptr ? nullptr : function->definition();
        if (def != nullptr && contains_structured_control_flow(def)) {
            ++info.structured_cfg_error_count;
        }
    }
    if (info.structured_cfg_error_count != 0u) {
        LUISA_WARNING_WITH_LOCATION(
            "Loop vectorization rejected a module containing structured CFG; "
            "run destructure_cfg first. The entire module was left unchanged.");
        return false;
    }
    return true;
}

}// namespace detail

LoopVectorizationInfo loop_vectorization_pass_run_on_function(
    Function *function, LoopVectorizationOptions options) noexcept {
    LoopVectorizationInfo info;
    detail::loop_vectorization_run(function, options, info);
    return info;
}

LoopVectorizationInfo loop_vectorization_pass_run_on_function(
    Function *function) noexcept {
    return loop_vectorization_pass_run_on_function(
        function, detail::legacy_loop_vectorization_options());
}

LoopVectorizationInfo loop_vectorization_pass_run_on_module(
    Module *module, LoopVectorizationOptions options,
    PassReport *report) noexcept {
    LoopVectorizationInfo info;
    if (detail::loop_vectorization_preflight_module(module, info)) {
        if (module != nullptr) {
            for (auto *function : module->function_list()) {
                detail::loop_vectorization_run(function, options, info);
            }
        }
    }
    if (report != nullptr) {
        report->set("vectorized_loop_count", info.vectorized_loop_count);
        report->set("created_vector_inst_count", info.created_vector_inst_count);
        report->set("structured_cfg_error_count", info.structured_cfg_error_count);
    }
    return info;
}

LoopVectorizationInfo loop_vectorization_pass_run_on_module(
    Module *module, PassReport *report) noexcept {
    return loop_vectorization_pass_run_on_module(
        module, detail::legacy_loop_vectorization_options(), report);
}

}// namespace luisa::compute::xir
