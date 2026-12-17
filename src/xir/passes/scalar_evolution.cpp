#include <limits>
#include <mutex>
#include <utility>

#include <luisa/core/logging.h>
#include <luisa/ast/type.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/assume.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/scalar_evolution.h>
#include <luisa/xir/special_register.h>
#include <luisa/xir/undefined.h>

#include "../pointer_containers.h"
#include "helpers.h"
#include "natural_loop.h"

namespace luisa::compute::xir {

SCEVUnknown::SCEVUnknown(Value *value) noexcept : _value{value} {}
const Type *SCEVUnknown::type() const noexcept { return _value == nullptr ? nullptr : _value->type(); }

SCEVConstant::SCEVConstant(Constant *c) noexcept : _constant{c} {}
const Type *SCEVConstant::type() const noexcept { return _constant == nullptr ? nullptr : _constant->type(); }

SCEVAddRec::SCEVAddRec(const SCEV *start, const SCEV *stride, LoopInst *loop) noexcept
    : _start{start},
      _stride{stride},
      _header{loop == nullptr ? nullptr : loop->prepare_block()},
      _loop{loop},
      _flags{SCEVNoWrapFlags::NONE} {}

SCEVAddRec::SCEVAddRec(const SCEV *start, const SCEV *stride, BasicBlock *header,
                       LoopInst *loop, SCEVNoWrapFlags flags) noexcept
    : _start{start},
      _stride{stride},
      _header{header != nullptr ? header :
              (loop == nullptr ? nullptr : loop->prepare_block())},
      _loop{loop},
      _flags{flags} {}

const Type *SCEVAddRec::type() const noexcept { return _start == nullptr ? nullptr : _start->type(); }

SCEVAddExpr::SCEVAddExpr(luisa::vector<const SCEV *> ops) noexcept : _operands{std::move(ops)} {}
const Type *SCEVAddExpr::type() const noexcept { return _operands.empty() ? nullptr : _operands.front()->type(); }

SCEVMulExpr::SCEVMulExpr(luisa::vector<const SCEV *> ops) noexcept : _operands{std::move(ops)} {}
const Type *SCEVMulExpr::type() const noexcept { return _operands.empty() ? nullptr : _operands.front()->type(); }

SCEVCastExpr::SCEVCastExpr(const SCEV *operand, const Type *type, Kind kind) noexcept
    : _operand{operand}, _type{type}, _kind{kind} {}

SCEVMinMaxExpr::SCEVMinMaxExpr(Kind kind, luisa::vector<const SCEV *> operands) noexcept
    : _kind{kind}, _operands{std::move(operands)} {}
const Type *SCEVMinMaxExpr::type() const noexcept {
    return _operands.empty() ? nullptr : _operands.front()->type();
}

SCEVUDivExpr::SCEVUDivExpr(const SCEV *lhs, const SCEV *rhs) noexcept
    : _lhs{lhs}, _rhs{rhs} {}
const Type *SCEVUDivExpr::type() const noexcept {
    if (_lhs != nullptr && _lhs->type() != nullptr) { return _lhs->type(); }
    return _rhs == nullptr ? nullptr : _rhs->type();
}

namespace scev_detail {

[[nodiscard]] bool is_scalar_integer_type(const Type *type) noexcept {
    return type != nullptr && (type->is_int() || type->is_uint());
}

[[nodiscard]] uint32_t integer_type_width(const Type *type) noexcept {
    if (!is_scalar_integer_type(type)) { return 0u; }
    return static_cast<uint32_t>(type->size() * 8u);
}

[[nodiscard]] uint64_t width_mask(uint32_t width) noexcept {
    if (width >= 64u) { return ~uint64_t{0u}; }
    return (uint64_t{1u} << width) - 1u;
}

[[nodiscard]] int64_t sign_extend_bits(uint64_t bits, uint32_t width) noexcept {
    if (width == 0u) { return 0; }
    if (width >= 64u) { return static_cast<int64_t>(bits); }
    auto mask = width_mask(width);
    bits &= mask;
    if ((bits & (uint64_t{1u} << (width - 1u))) != 0u) {
        bits |= ~mask;
    }
    return static_cast<int64_t>(bits);
}

[[nodiscard]] uint64_t integer_stride_magnitude(int64_t stride) noexcept {
    return stride > 0 ?
               static_cast<uint64_t>(stride) :
               static_cast<uint64_t>(-(stride + 1)) + 1u;
}

[[nodiscard]] bool decode_constant_bits(const Value *value, uint64_t &bits) noexcept {
    if (value == nullptr || !value->isa<Constant>()) { return false; }
    auto *constant = static_cast<const Constant *>(value);
    auto *type = constant->type();
    if (type == nullptr) { return false; }
    if (type->is_int8()) {
        bits = static_cast<uint8_t>(constant->as<int8_t>());
    } else if (type->is_uint8()) {
        bits = constant->as<uint8_t>();
    } else if (type->is_int16()) {
        bits = static_cast<uint16_t>(constant->as<int16_t>());
    } else if (type->is_uint16()) {
        bits = constant->as<uint16_t>();
    } else if (type->is_int32()) {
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

// Interpret a constant stride of the recurrence type. Two's-complement bit
// patterns of unsigned types are interpreted as signed offsets from the type
// width (e.g. 0xFFFFFFFFu is a -1 step), matching how decrementing loops are
// commonly expressed as `i + (-1u)`.
[[nodiscard]] bool decode_recurrence_stride(const Value *stride_value,
                                            bool negate,
                                            const Type *type,
                                            int64_t &stride) noexcept {
    if (stride_value == nullptr || !is_scalar_integer_type(type) ||
        stride_value->type() != type) {
        return false;
    }
    uint64_t bits = 0u;
    if (!decode_constant_bits(stride_value, bits)) { return false; }
    auto width = integer_type_width(type);
    auto value = sign_extend_bits(bits, width);
    if (negate) {
        if (type->is_int()) {
            // Negating the minimum value of a signed type is not representable
            // in that type (e.g. i8 i = i - (-128) wraps to i - 128, not
            // i + 128).
            auto signed_min = [&]() noexcept -> int64_t {
                if (type->is_int8()) { return -128; }
                if (type->is_int16()) { return -32768; }
                if (type->is_int32()) {
                    return std::numeric_limits<int32_t>::min();
                }
                return std::numeric_limits<int64_t>::min();
            }();
            if (value == signed_min) { return false; }
        } else if (value == std::numeric_limits<int64_t>::min()) {
            return false;
        }
        value = -value;
    }
    if (value == 0) { return false; }
    stride = value;
    return true;
}

enum struct CountedPredicate {
    LESS,
    LESS_EQUAL,
    GREATER,
    GREATER_EQUAL,
    EQUAL,
    NOT_EQUAL,
};

[[nodiscard]] bool decode_comparison_op(ArithmeticOp op,
                                        CountedPredicate &out) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_LESS: out = CountedPredicate::LESS; return true;
        case ArithmeticOp::BINARY_LESS_EQUAL: out = CountedPredicate::LESS_EQUAL; return true;
        case ArithmeticOp::BINARY_GREATER: out = CountedPredicate::GREATER; return true;
        case ArithmeticOp::BINARY_GREATER_EQUAL: out = CountedPredicate::GREATER_EQUAL; return true;
        case ArithmeticOp::BINARY_EQUAL: out = CountedPredicate::EQUAL; return true;
        case ArithmeticOp::BINARY_NOT_EQUAL: out = CountedPredicate::NOT_EQUAL; return true;
        default: return false;
    }
}

[[nodiscard]] CountedPredicate swap_predicate(CountedPredicate predicate) noexcept {
    switch (predicate) {
        case CountedPredicate::LESS: return CountedPredicate::GREATER;
        case CountedPredicate::LESS_EQUAL: return CountedPredicate::GREATER_EQUAL;
        case CountedPredicate::GREATER: return CountedPredicate::LESS;
        case CountedPredicate::GREATER_EQUAL: return CountedPredicate::LESS_EQUAL;
        default: return predicate;
    }
}

[[nodiscard]] CountedPredicate invert_predicate(CountedPredicate predicate) noexcept {
    switch (predicate) {
        case CountedPredicate::LESS: return CountedPredicate::GREATER_EQUAL;
        case CountedPredicate::LESS_EQUAL: return CountedPredicate::GREATER;
        case CountedPredicate::GREATER: return CountedPredicate::LESS_EQUAL;
        case CountedPredicate::GREATER_EQUAL: return CountedPredicate::LESS;
        case CountedPredicate::EQUAL: return CountedPredicate::NOT_EQUAL;
        case CountedPredicate::NOT_EQUAL: return CountedPredicate::EQUAL;
    }
    return predicate;
}

[[nodiscard]] bool scev_is_comparison_op(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_LESS:
        case ArithmeticOp::BINARY_LESS_EQUAL:
        case ArithmeticOp::BINARY_GREATER:
        case ArithmeticOp::BINARY_GREATER_EQUAL:
        case ArithmeticOp::BINARY_EQUAL:
        case ArithmeticOp::BINARY_NOT_EQUAL:
            return true;
        default:
            return false;
    }
}

[[nodiscard]] ArithmeticOp scev_negate_comparison_op(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_LESS: return ArithmeticOp::BINARY_GREATER_EQUAL;
        case ArithmeticOp::BINARY_LESS_EQUAL: return ArithmeticOp::BINARY_GREATER;
        case ArithmeticOp::BINARY_GREATER: return ArithmeticOp::BINARY_LESS_EQUAL;
        case ArithmeticOp::BINARY_GREATER_EQUAL: return ArithmeticOp::BINARY_LESS;
        case ArithmeticOp::BINARY_EQUAL: return ArithmeticOp::BINARY_NOT_EQUAL;
        case ArithmeticOp::BINARY_NOT_EQUAL: return ArithmeticOp::BINARY_EQUAL;
        default: return op;
    }
}

[[nodiscard]] ArithmeticOp scev_swap_comparison_op(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_LESS: return ArithmeticOp::BINARY_GREATER;
        case ArithmeticOp::BINARY_LESS_EQUAL: return ArithmeticOp::BINARY_GREATER_EQUAL;
        case ArithmeticOp::BINARY_GREATER: return ArithmeticOp::BINARY_LESS;
        case ArithmeticOp::BINARY_GREATER_EQUAL: return ArithmeticOp::BINARY_LESS_EQUAL;
        default: return op;
    }
}

[[nodiscard]] bool scev_comparison_implies_op(
    ArithmeticOp stronger, ArithmeticOp weaker) noexcept {
    if (stronger == weaker) { return true; }
    switch (stronger) {
        case ArithmeticOp::BINARY_EQUAL:
            return weaker == ArithmeticOp::BINARY_LESS_EQUAL ||
                   weaker == ArithmeticOp::BINARY_GREATER_EQUAL;
        case ArithmeticOp::BINARY_LESS:
            return weaker == ArithmeticOp::BINARY_LESS_EQUAL ||
                   weaker == ArithmeticOp::BINARY_NOT_EQUAL;
        case ArithmeticOp::BINARY_GREATER:
            return weaker == ArithmeticOp::BINARY_GREATER_EQUAL ||
                   weaker == ArithmeticOp::BINARY_NOT_EQUAL;
        default:
            return false;
    }
}

struct SCEVAssumeComparisonFact {
    const Value *lhs{nullptr};
    ArithmeticOp op{ArithmeticOp::BINARY_EQUAL};
    const Value *rhs{nullptr};
    BasicBlock *block{nullptr};
    uint32_t position{0u};
};

[[nodiscard]] Value *peel_bool_not(Value *condition, bool &negated) noexcept {
    negated = false;
    for (auto depth = 0u; depth < 8u; ++depth) {
        if (condition == nullptr || !condition->isa<Instruction>()) { break; }
        auto *inst = static_cast<Instruction *>(condition);
        if (!inst->isa<ArithmeticInst>()) { break; }
        auto *arith = static_cast<ArithmeticInst *>(inst);
        if (arith->op() != ArithmeticOp::UNARY_BIT_NOT ||
            arith->operand_count() != 1u ||
            arith->type() == nullptr || !arith->type()->is_bool()) {
            break;
        }
        auto *operand = arith->operand(0u);
        if (operand == nullptr || operand->type() == nullptr ||
            !operand->type()->is_bool()) {
            break;
        }
        condition = operand;
        negated = !negated;
    }
    return condition;
}

// True iff `start + iterations * stride` stays representable in `type`,
// including the final increment that produces the exiting value.
[[nodiscard]] bool recurrence_stays_in_range(
    const Type *type, uint64_t start_bits, int64_t stride,
    uint64_t iterations) noexcept {
    if (!is_scalar_integer_type(type) || stride == 0) { return false; }
    auto width = integer_type_width(type);
    if (width == 0u || width > 64u) { return false; }
    if (iterations == 0u) { return true; }
    auto mask = width_mask(width);
    if (type->is_uint()) {
        auto start_u = start_bits & mask;
        if (stride > 0) {
            auto room = mask - start_u;
            return iterations <= room / static_cast<uint64_t>(stride);
        }
        return iterations <= start_u / integer_stride_magnitude(stride);
    }
    auto start_s = sign_extend_bits(start_bits, width);
    int64_t max_s = width == 64u ?
                        std::numeric_limits<int64_t>::max() :
                        static_cast<int64_t>((uint64_t{1u} << (width - 1u)) - 1u);
    int64_t min_s = width == 64u ?
                        std::numeric_limits<int64_t>::min() :
                        -static_cast<int64_t>(uint64_t{1u} << (width - 1u));
    if (stride > 0) {
        auto room = static_cast<uint64_t>(max_s) -
                    static_cast<uint64_t>(start_s);
        return iterations <= room / static_cast<uint64_t>(stride);
    }
    auto room = static_cast<uint64_t>(start_s) -
                static_cast<uint64_t>(min_s);
    return iterations <= room / integer_stride_magnitude(stride);
}

// Exact count of non-negative iterations k for which
// `(start + k * stride) <predicate> bound` holds, rejecting any shape that may
// wrap or fail to terminate. For a header-tested loop this count is both the
// body trip count and the backedge-taken count.
[[nodiscard]] bool prove_trip_count(const Type *type,
                                    uint64_t start_bits,
                                    uint64_t bound_bits,
                                    int64_t stride,
                                    CountedPredicate predicate,
                                    uint64_t &trip_count) noexcept {
    if (!is_scalar_integer_type(type) || stride == 0) { return false; }
    auto width = integer_type_width(type);
    if (width == 0u || width > 64u) { return false; }
    auto mask = width_mask(width);
    start_bits &= mask;
    bound_bits &= mask;
    auto is_signed = type->is_int();
    auto positive = stride > 0;
    auto step = integer_stride_magnitude(stride);
    auto less_than = [&](uint64_t lhs, uint64_t rhs) noexcept {
        return is_signed ?
                   sign_extend_bits(lhs, width) < sign_extend_bits(rhs, width) :
                   lhs < rhs;
    };
    auto distance_up = [&](uint64_t low, uint64_t high) noexcept -> uint64_t {
        if (is_signed) {
            return static_cast<uint64_t>(sign_extend_bits(high, width)) -
                   static_cast<uint64_t>(sign_extend_bits(low, width));
        }
        return high - low;
    };
    uint64_t count = 0u;
    switch (predicate) {
        case CountedPredicate::LESS: {
            if (!positive) { return false; }
            if (!less_than(start_bits, bound_bits)) {
                count = 0u;
                break;
            }
            auto distance = distance_up(start_bits, bound_bits);
            count = distance / step + (distance % step != 0u ? 1u : 0u);
            break;
        }
        case CountedPredicate::LESS_EQUAL: {
            if (!positive) { return false; }
            if (less_than(bound_bits, start_bits)) {
                count = 0u;
                break;
            }
            auto distance = distance_up(start_bits, bound_bits);
            auto quotient = distance / step;
            if (quotient == std::numeric_limits<uint64_t>::max()) { return false; }
            count = quotient + 1u;
            break;
        }
        case CountedPredicate::GREATER: {
            if (positive) { return false; }
            if (!less_than(bound_bits, start_bits)) {
                count = 0u;
                break;
            }
            auto distance = distance_up(bound_bits, start_bits);
            count = distance / step + (distance % step != 0u ? 1u : 0u);
            break;
        }
        case CountedPredicate::GREATER_EQUAL: {
            if (positive) { return false; }
            if (less_than(start_bits, bound_bits)) {
                count = 0u;
                break;
            }
            auto distance = distance_up(bound_bits, start_bits);
            auto quotient = distance / step;
            if (quotient == std::numeric_limits<uint64_t>::max()) { return false; }
            count = quotient + 1u;
            break;
        }
        case CountedPredicate::NOT_EQUAL: {
            if (start_bits == bound_bits) {
                count = 0u;
                break;
            }
            if (positive ? !less_than(start_bits, bound_bits) :
                           !less_than(bound_bits, start_bits)) {
                return false;
            }
            auto distance = positive ?
                                distance_up(start_bits, bound_bits) :
                                distance_up(bound_bits, start_bits);
            if (distance % step != 0u) { return false; }
            count = distance / step;
            break;
        }
        case CountedPredicate::EQUAL: {
            if (start_bits != bound_bits) {
                count = 0u;
                break;
            }
            if (!recurrence_stays_in_range(type, start_bits, stride, 1u)) {
                return false;
            }
            count = 1u;
            break;
        }
    }
    if (!recurrence_stays_in_range(type, start_bits, stride, count)) {
        return false;
    }
    trip_count = count;
    return true;
}

}// namespace scev_detail

using namespace scev_detail;

struct SCEVAnalysis::Impl {
    struct InstructionSnapshot {
        Instruction *inst;
        BasicBlock *parent;
        const Type *type;
        DerivedInstructionTag tag;
        luisa::vector<Value *> operands;
        luisa::vector<BasicBlock *> phi_blocks;
        ArithmeticOp arithmetic_op{};
        BasicBlock *loop_body{nullptr};
        BasicBlock *loop_update{nullptr};
        BasicBlock *merge{nullptr};
    };

    // A generic view over either a plain-CFG natural loop or a structured
    // LoopInst region for induction/count pattern matching.
    struct LoopShape {
        BasicBlock *header{nullptr};
        BasicBlock *latch{nullptr};
        bool has_unique_latch{false};
        const NaturalLoop *natural{nullptr};
                  const detail::DensePointerSet<BasicBlock *> *blocks{nullptr};

        [[nodiscard]] bool contains(BasicBlock *block) const noexcept {
            if (block == nullptr) { return false; }
            if (natural != nullptr) { return natural->contains(block); }
            return blocks != nullptr && blocks->contains(block);
        }
    };

    struct CountedLoopPattern {
        bool valid{false};
        PhiInst *induction_phi{nullptr};
        ArithmeticInst *comparison{nullptr};
        Value *start_value{nullptr};
        Value *recur_value{nullptr};
        Value *stride_value{nullptr};
        Value *bound_value{nullptr};
        int64_t stride{0};
        bool stride_is_constant{false};
        bool start_is_constant{false};
        uint64_t start_bits{0u};
        bool bound_is_constant{false};
        uint64_t bound_bits{0u};
        CountedPredicate op{CountedPredicate::LESS};
        bool latch_exit{false};
        bool test_uses_recurrence{false};
    };

    struct LoopCountAnalysis {
        SCEVTripCount backedge;
        SCEVTripCount trip;
    };

    FunctionDefinition *def{nullptr};
    luisa::vector<luisa::unique_ptr<SCEV>> allocated;
    luisa::vector<luisa::unique_ptr<Constant>> detached_constants;
    detail::DensePointerMap<Value *, const SCEV *> cache;
    detail::DensePointerMap<Value *, const SCEV *> results;
    detail::DensePointerMap<BasicBlock *, LoopCountAnalysis> loop_counts;
    detail::DensePointerSet<Value *> active;
    detail::DensePointerSet<Value *> cyclic;
    detail::DensePointerSet<BasicBlock *> owned_blocks;
    detail::DensePointerSet<BasicBlock *> reachable_blocks;
    detail::DensePointerMap<BasicBlock *, detail::DensePointerSet<BasicBlock *>> predecessors;
    detail::DensePointerSet<BasicBlock *> loop_blocks;
    detail::DensePointerSet<BasicBlock *> any_loop_blocks;
    luisa::vector<BasicBlock *> ordered_blocks;
    luisa::vector<NaturalLoop> plain_loops;
    LoopInst *current_loop{nullptr};
    const NaturalLoop *current_natural_loop{nullptr};
    SCEVInfo info;
    BasicBlock *snapshot_body{nullptr};
    luisa::weak_ptr<uint8_t> lifetime_token;
    uint64_t analyzed_revision{0u};
    detail::DensePointerMap<const Type *, luisa::unordered_map<uint64_t, Constant *>> constant_cache;
    bool snapshot_valid{false};
#ifndef NDEBUG
    luisa::vector<Argument *> snapshot_arguments;
    luisa::vector<BasicBlock *> snapshot_blocks;
    luisa::vector<InstructionSnapshot> snapshot_instructions;
#endif
    luisa::vector<SCEVAssumeComparisonFact> assume_comparison_facts;
    detail::DensePointerMap<const Instruction *, uint32_t> assume_instruction_positions;

    void clear() noexcept {
        def = nullptr;
        allocated.clear();
        detached_constants.clear();
        cache.clear();
        results.clear();
        loop_counts.clear();
        active.clear();
        cyclic.clear();
        owned_blocks.clear();
        reachable_blocks.clear();
        predecessors.clear();
        loop_blocks.clear();
        any_loop_blocks.clear();
        ordered_blocks.clear();
        plain_loops.clear();
        assume_comparison_facts.clear();
        assume_instruction_positions.clear();
        current_loop = nullptr;
        current_natural_loop = nullptr;
        info = {};
        snapshot_body = nullptr;
        lifetime_token.reset();
        analyzed_revision = 0u;
        constant_cache.clear();
        snapshot_valid = false;
#ifndef NDEBUG
        snapshot_arguments.clear();
        snapshot_blocks.clear();
        snapshot_instructions.clear();
#endif
    }

    void capture_snapshot() noexcept {
        lifetime_token = def->lifetime_token();
        analyzed_revision = def->ir_revision();
        snapshot_body = def->body_block();
#ifndef NDEBUG
        for (auto *argument : def->arguments()) { snapshot_arguments.emplace_back(argument); }
        for (auto *block : def->basic_blocks()) {
            snapshot_blocks.emplace_back(block);
            for (auto *inst : block->instructions()) {
                InstructionSnapshot snapshot{
                    .inst = inst,
                    .parent = inst->parent_block(),
                    .type = inst->type(),
                    .tag = inst->derived_instruction_tag()};
                for (size_t i = 0u; i < inst->operand_count(); ++i) {
                    snapshot.operands.emplace_back(inst->operand(i));
                }
                if (inst->isa<PhiInst>()) {
                    auto *phi = static_cast<PhiInst *>(inst);
                    for (auto *incoming_block : phi->incoming_blocks()) {
                        snapshot.phi_blocks.emplace_back(incoming_block);
                    }
                }
                if (inst->isa<ArithmeticInst>()) {
                    snapshot.arithmetic_op = static_cast<ArithmeticInst *>(inst)->op();
                }
                if (inst->isa<LoopInst>()) {
                    auto *loop = static_cast<LoopInst *>(inst);
                    snapshot.loop_body = loop->body_block();
                    snapshot.loop_update = loop->update_block();
                }
                if (auto *merge = inst->control_flow_merge()) {
                    snapshot.merge = merge->merge_block();
                }
                snapshot_instructions.emplace_back(std::move(snapshot));
            }
        }
#endif
        snapshot_valid = true;
    }

    [[nodiscard]] bool is_current() const noexcept {
        if (!snapshot_valid || def == nullptr || lifetime_token.expired() ||
            def->body_block() != snapshot_body) {
            return false;
        }
        if (def->ir_revision() != analyzed_revision) { return false; }
#ifndef NDEBUG
        // Debug builds additionally verify that no IR mutation path missed a
        // revision bump by comparing against the full structural snapshot.
        auto matches_snapshot = [&]() noexcept -> bool {
            size_t argument_index = 0u;
            for (auto *argument : def->arguments()) {
                if (argument_index >= snapshot_arguments.size() || snapshot_arguments[argument_index] != argument) { return false; }
                ++argument_index;
            }
            if (argument_index != snapshot_arguments.size()) { return false; }
            size_t block_index = 0u;
            size_t instruction_index = 0u;
            for (auto *block : def->basic_blocks()) {
                if (block_index >= snapshot_blocks.size() || snapshot_blocks[block_index] != block) { return false; }
                ++block_index;
                for (auto *inst : block->instructions()) {
                    if (instruction_index >= snapshot_instructions.size()) { return false; }
                    auto &snapshot = snapshot_instructions[instruction_index++];
                    if (snapshot.inst != inst || snapshot.parent != inst->parent_block() ||
                        snapshot.type != inst->type() || snapshot.tag != inst->derived_instruction_tag() ||
                        snapshot.operands.size() != inst->operand_count()) {
                        return false;
                    }
                    for (size_t i = 0u; i < inst->operand_count(); ++i) {
                        if (snapshot.operands[i] != inst->operand(i)) { return false; }
                    }
                    if (inst->isa<PhiInst>()) {
                        auto blocks = static_cast<PhiInst *>(inst)->incoming_blocks();
                        if (snapshot.phi_blocks.size() != blocks.size()) { return false; }
                        for (size_t i = 0u; i < blocks.size(); ++i) {
                            if (snapshot.phi_blocks[i] != blocks[i]) { return false; }
                        }
                    } else if (!snapshot.phi_blocks.empty()) {
                        return false;
                    }
                    if (inst->isa<ArithmeticInst>() &&
                        snapshot.arithmetic_op != static_cast<ArithmeticInst *>(inst)->op()) {
                        return false;
                    }
                    if (inst->isa<LoopInst>()) {
                        auto *loop = static_cast<LoopInst *>(inst);
                        if (snapshot.loop_body != loop->body_block() || snapshot.loop_update != loop->update_block()) {
                            return false;
                        }
                    }
                    auto *merge = inst->control_flow_merge();
                    if (snapshot.merge != (merge == nullptr ? nullptr : merge->merge_block())) { return false; }
                }
            }
            return block_index == snapshot_blocks.size() &&
                   instruction_index == snapshot_instructions.size();
        }();
        LUISA_DEBUG_ASSERT(
            matches_snapshot,
            "XIR function mutated without bumping FunctionDefinition::ir_revision().");
        if (!matches_snapshot) { return false; }
#endif
        return true;
    }

    template<typename T, typename... Args>
    [[nodiscard]] const SCEV *allocate(Args &&...args) noexcept {
        auto node = luisa::make_unique<T>(std::forward<Args>(args)...);
        auto *ptr = node.get();
        allocated.emplace_back(std::move(node));
        return ptr;
    }

    [[nodiscard]] const SCEV *make_unknown(Value *value) noexcept {
        return allocate<SCEVUnknown>(value);
    }

    [[nodiscard]] const SCEV *make_constant_of_bits(const Type *type, uint64_t bits) noexcept {
        if (!is_scalar_integer_type(type)) { return nullptr; }
        auto *module = def == nullptr ? nullptr : def->parent_module();
        if (module == nullptr) { return nullptr; }
        auto width = integer_type_width(type);
        auto wanted = bits & width_mask(width);
        // Reuse an existing interned module constant when one matches so
        // SCEVConstant identity matches the IR constant. The per-type lookup
        // table is populated lazily once from the module constant list.
        auto type_iter = constant_cache.find(type);
        if (type_iter == constant_cache.end()) {
            luisa::unordered_map<uint64_t, Constant *> by_bits;
            for (auto *constant : module->constant_list()) {
                if (constant == nullptr || constant->type() != type) { continue; }
                uint64_t existing = 0u;
                if (decode_constant_bits(constant, existing)) {
                    by_bits.emplace(existing, constant);
                }
            }
            type_iter = constant_cache.emplace(type, std::move(by_bits)).first;
        }
        if (auto constant_iter = type_iter->second.find(wanted);
            constant_iter != type_iter->second.end()) {
            return allocate<SCEVConstant>(constant_iter->second);
        }
        auto make_detached = [&](auto value) noexcept -> const SCEV * {
            auto constant = luisa::make_unique<Constant>(module, type, &value);
            auto *ptr = constant.get();
            detached_constants.emplace_back(std::move(constant));
            return allocate<SCEVConstant>(ptr);
        };
        if (type->is_int8()) {
            return make_detached(static_cast<int8_t>(static_cast<uint8_t>(wanted)));
        }
        if (type->is_uint8()) {
            return make_detached(static_cast<uint8_t>(wanted));
        }
        if (type->is_int16()) {
            return make_detached(static_cast<int16_t>(static_cast<uint16_t>(wanted)));
        }
        if (type->is_uint16()) {
            return make_detached(static_cast<uint16_t>(wanted));
        }
        if (type->is_int32()) {
            return make_detached(static_cast<int32_t>(static_cast<uint32_t>(wanted)));
        }
        if (type->is_uint32()) {
            return make_detached(static_cast<uint32_t>(wanted));
        }
        if (type->is_int64()) {
            return make_detached(static_cast<int64_t>(wanted));
        }
        if (type->is_uint64()) {
            return make_detached(wanted);
        }
        return nullptr;
    }

    [[nodiscard]] const SCEV *combine_add_terms(luisa::vector<const SCEV *> terms,
                                                const Type *result_type,
                                                uint32_t depth) noexcept {
        if (terms.empty()) { return make_zero_constant(result_type); }
        if (is_scalar_integer_type(result_type)) {
            auto width = integer_type_width(result_type);
            auto mask = width_mask(width);
            auto have_const = false;
            auto const_sum = uint64_t{0u};
            luisa::vector<const SCEV *> non_constants;
            for (auto *op : terms) {
                if (op == nullptr) { continue; }
                if (op->kind() == SCEV::Kind::ADD) {
                    auto nested = static_cast<const SCEVAddExpr *>(op)->operands();
                    for (auto *nested_op : nested) { non_constants.emplace_back(nested_op); }
                    continue;
                }
                if (op->kind() == SCEV::Kind::CONSTANT) {
                    auto *constant = static_cast<const SCEVConstant *>(op);
                    if (constant->type() == result_type) {
                        uint64_t bits = 0u;
                        if (decode_constant_bits(constant->constant(), bits)) {
                            const_sum = (const_sum + bits) & mask;
                            have_const = true;
                            continue;
                        }
                    }
                }
                non_constants.emplace_back(op);
            }
            if (have_const && (const_sum != 0u || non_constants.empty())) {
                auto *constant = make_constant_of_bits(result_type, const_sum);
                if (constant == nullptr) { return nullptr; }
                non_constants.emplace_back(constant);
            }
            terms = std::move(non_constants);
        }
        if (terms.empty()) { return make_zero_constant(result_type); }
        if (terms.size() == 1u) { return terms.front(); }
        return simplify(make_raw_add(std::move(terms)), depth);
    }

    [[nodiscard]] const SCEV *make_zero_constant(const Type *type) noexcept {
        return make_constant_of_bits(type, 0u);
    }

    [[nodiscard]] const SCEV *make_raw_add(luisa::vector<const SCEV *> ops) noexcept {
        return allocate<SCEVAddExpr>(std::move(ops));
    }

    [[nodiscard]] const SCEV *make_raw_mul(luisa::vector<const SCEV *> ops) noexcept {
        return allocate<SCEVMulExpr>(std::move(ops));
    }

    [[nodiscard]] const SCEV *make_raw_minmax(SCEV::Kind kind,
                                              luisa::vector<const SCEV *> ops) noexcept {
        switch (kind) {
            case SCEV::Kind::UMIN: return allocate<SCEVUMin>(std::move(ops));
            case SCEV::Kind::UMAX: return allocate<SCEVUMax>(std::move(ops));
            case SCEV::Kind::SMIN: return allocate<SCEVSMin>(std::move(ops));
            case SCEV::Kind::SMAX: return allocate<SCEVSMax>(std::move(ops));
            default: return nullptr;
        }
    }

    [[nodiscard]] const SCEV *make_raw_cast(SCEV::Kind kind, const SCEV *operand,
                                            const Type *type) noexcept {
        switch (kind) {
            case SCEV::Kind::ZERO_EXTEND: return allocate<SCEVZeroExtend>(operand, type);
            case SCEV::Kind::SIGN_EXTEND: return allocate<SCEVSignExtend>(operand, type);
            case SCEV::Kind::TRUNCATE: return allocate<SCEVTruncate>(operand, type);
            default: return nullptr;
        }
    }

    [[nodiscard]] const SCEV *make_raw_udiv(const SCEV *lhs, const SCEV *rhs) noexcept {
        return allocate<SCEVUDivExpr>(lhs, rhs);
    }

    [[nodiscard]] bool initialize_function(FunctionDefinition *function) noexcept {
        def = function;
        if (def == nullptr || def->body_block() == nullptr) { return false; }
        for (auto *block : def->basic_blocks()) {
            if (block == nullptr || block->parent_function() != def) { return false; }
            owned_blocks.emplace(block);
            ordered_blocks.emplace_back(block);
        }
        if (!owned_blocks.contains(def->body_block())) { return false; }
        luisa::vector<BasicBlock *> worklist{def->body_block()};
        reachable_blocks.emplace(def->body_block());
        while (!worklist.empty()) {
            auto *block = worklist.back();
            worklist.pop_back();
            if (!block->is_terminated()) { return false; }
            auto *terminator = block->terminator();
            for (auto *inst : block->instructions()) {
                if (inst == nullptr || inst->parent_block() != block ||
                    (inst->is_terminator() && inst != terminator)) {
                    return false;
                }
            }
            for (auto *use : terminator->operand_uses()) {
                auto *value = use == nullptr ? nullptr : use->value();
                if (value == nullptr || !value->isa<BasicBlock>()) { continue; }
                auto *successor = static_cast<BasicBlock *>(value);
                if (!owned_blocks.contains(successor)) { return false; }
                predecessors[successor].emplace(block);
                if (reachable_blocks.emplace(successor).second) {
                    worklist.emplace_back(successor);
                }
            }
        }
        return true;
    }

    [[nodiscard]] bool value_belongs_to_function(Value *value) const noexcept {
        if (value == nullptr || def == nullptr) { return false; }
        switch (value->derived_value_tag()) {
            case DerivedValueTag::CONSTANT:
                return static_cast<Constant *>(value)->parent_module() == def->parent_module();
            case DerivedValueTag::SPECIAL_REGISTER:
                return static_cast<SpecialRegister *>(value)->parent_module() == def->parent_module();
            case DerivedValueTag::UNDEFINED:
                return static_cast<Undefined *>(value)->parent_module() == def->parent_module();
            case DerivedValueTag::ARGUMENT:
                return static_cast<Argument *>(value)->parent_function() == def;
            case DerivedValueTag::INSTRUCTION: {
                auto *inst = static_cast<Instruction *>(value);
                auto *block = inst->parent_block();
                return block != nullptr && owned_blocks.contains(block) && reachable_blocks.contains(block);
            }
            default: return false;
        }
    }

    [[nodiscard]] const SCEV *get_scev(Value *value) noexcept {
        if (value == nullptr || !value_belongs_to_function(value)) { return nullptr; }
        if (auto iter = cache.find(value); iter != cache.end()) { return iter->second; }
        if (!active.emplace(value).second) {
            cyclic.emplace(value);
            return make_unknown(value);
        }
        const SCEV *result = nullptr;
        if (value->isa<Constant>()) {
            result = allocate<SCEVConstant>(static_cast<Constant *>(value));
        } else if (!value->isa<Instruction>()) {
            result = make_unknown(value);
        } else {
            result = build_scev(static_cast<Instruction *>(value));
        }
        active.erase(value);
        if (cyclic.erase(value) != 0u) { result = make_unknown(value); }
        cache.emplace(value, result);
        return result;
    }

    [[nodiscard]] const SCEV *build_scev(Instruction *inst) noexcept {
        if (inst->isa<PhiInst>()) { return build_phi_scev(static_cast<PhiInst *>(inst)); }
        if (inst->isa<ArithmeticInst>()) { return build_arithmetic_scev(static_cast<ArithmeticInst *>(inst)); }
        if (inst->isa<CastInst>()) { return build_cast_scev(static_cast<CastInst *>(inst)); }
        return make_unknown(inst);
    }

    [[nodiscard]] bool is_loop_invariant(Value *value) noexcept {
    detail::DensePointerSet<Value *> visited;
    return is_loop_invariant(value, visited);
    }

    [[nodiscard]] bool is_loop_invariant(Value *value, detail::DensePointerSet<Value *> &visited) noexcept {
        if (value == nullptr || !value_belongs_to_function(value)) { return false; }
        if (value->isa<Constant>()) { return true; }
        if (value->isa<Argument>() || value->isa<SpecialRegister>()) { return true; }
        if (!value->isa<Instruction>()) { return false; }
        auto *inst = static_cast<Instruction *>(value);
        auto *block = inst->parent_block();
        if (!loop_blocks.contains(block)) { return true; }
        switch (inst->derived_instruction_tag()) {
            case DerivedInstructionTag::ARITHMETIC:
            case DerivedInstructionTag::CAST:
            case DerivedInstructionTag::GEP: break;
            default: return false;
        }
        if (!visited.emplace(value).second) { return false; }
        for (size_t i = 0u; i < inst->operand_count(); ++i) {
            if (!is_loop_invariant(inst->operand(i), visited)) {
                visited.erase(value);
                return false;
            }
        }
        visited.erase(value);
        return true;
    }

    [[nodiscard]] bool is_foldable_invariant_value(Value *value) const noexcept {
        if (value == nullptr) { return false; }
        if (value->isa<Constant>() || value->isa<Argument>() ||
            value->isa<SpecialRegister>()) {
            return true;
        }
        if (value->isa<Instruction>()) {
            auto *inst = static_cast<Instruction *>(value);
            auto *block = inst->parent_block();
            return block != nullptr && !any_loop_blocks.contains(block);
        }
        return false;
    }

    [[nodiscard]] bool is_foldable_invariant_scev(const SCEV *scev, uint32_t depth = 0u) const noexcept {
        if (scev == nullptr || depth > 16u) { return false; }
        switch (scev->kind()) {
            case SCEV::Kind::CONSTANT: return true;
            case SCEV::Kind::UNKNOWN: {
                auto *unknown = static_cast<const SCEVUnknown *>(scev);
                return is_foldable_invariant_value(unknown->value());
            }
            case SCEV::Kind::ADD: {
                for (auto *op : static_cast<const SCEVAddExpr *>(scev)->operands()) {
                    if (!is_foldable_invariant_scev(op, depth + 1u)) { return false; }
                }
                return true;
            }
            case SCEV::Kind::MUL: {
                for (auto *op : static_cast<const SCEVMulExpr *>(scev)->operands()) {
                    if (!is_foldable_invariant_scev(op, depth + 1u)) { return false; }
                }
                return true;
            }
            case SCEV::Kind::UMIN:
            case SCEV::Kind::UMAX:
            case SCEV::Kind::SMIN:
            case SCEV::Kind::SMAX: {
                for (auto *op : static_cast<const SCEVMinMaxExpr *>(scev)->operands()) {
                    if (!is_foldable_invariant_scev(op, depth + 1u)) { return false; }
                }
                return true;
            }
            case SCEV::Kind::ZERO_EXTEND:
            case SCEV::Kind::SIGN_EXTEND:
            case SCEV::Kind::TRUNCATE:
                return is_foldable_invariant_scev(
                    static_cast<const SCEVCastExpr *>(scev)->operand(), depth + 1u);
            case SCEV::Kind::UDIV: {
                auto *div = static_cast<const SCEVUDivExpr *>(scev);
                return is_foldable_invariant_scev(div->lhs(), depth + 1u) &&
                       is_foldable_invariant_scev(div->rhs(), depth + 1u);
            }
            case SCEV::Kind::ADD_REC: return false;
        }
        return false;
    }

    [[nodiscard]] static bool constant_is_zero(const SCEVConstant *scev) noexcept {
        auto *constant = scev == nullptr ? nullptr : scev->constant();
        auto *type = constant == nullptr ? nullptr : constant->type();
        if (type == nullptr) { return false; }
        if (type->is_int8()) { return constant->as<int8_t>() == 0; }
        if (type->is_uint8()) { return constant->as<uint8_t>() == 0u; }
        if (type->is_int16()) { return constant->as<int16_t>() == 0; }
        if (type->is_uint16()) { return constant->as<uint16_t>() == 0u; }
        if (type->is_int32()) { return constant->as<int32_t>() == 0; }
        if (type->is_uint32()) { return constant->as<uint32_t>() == 0u; }
        if (type->is_int64()) { return constant->as<int64_t>() == 0; }
        if (type->is_uint64()) { return constant->as<uint64_t>() == 0u; }
        return false;
    }

    [[nodiscard]] static bool constant_is_one(const SCEVConstant *scev) noexcept {
        auto *constant = scev == nullptr ? nullptr : scev->constant();
        auto *type = constant == nullptr ? nullptr : constant->type();
        if (type == nullptr) { return false; }
        if (type->is_int8()) { return constant->as<int8_t>() == 1; }
        if (type->is_uint8()) { return constant->as<uint8_t>() == 1u; }
        if (type->is_int16()) { return constant->as<int16_t>() == 1; }
        if (type->is_uint16()) { return constant->as<uint16_t>() == 1u; }
        if (type->is_int32()) { return constant->as<int32_t>() == 1; }
        if (type->is_uint32()) { return constant->as<uint32_t>() == 1u; }
        if (type->is_int64()) { return constant->as<int64_t>() == 1; }
        if (type->is_uint64()) { return constant->as<uint64_t>() == 1u; }
        if (type->is_float32()) { return constant->as<float>() == 1.0f; }
        if (type->is_float64()) { return constant->as<double>() == 1.0; }
        return false;
    }

    [[nodiscard]] static bool same_loop(const SCEVAddRec *a, const SCEVAddRec *b) noexcept {
        return a != nullptr && b != nullptr &&
               a->loop() == b->loop() &&
               a->loop_header() == b->loop_header();
    }

    [[nodiscard]] static bool contains_addrec_for_loop(const SCEV *scev,
                                                       const SCEVAddRec *reference,
                                                       uint32_t depth = 0u) noexcept {
        if (scev == nullptr || reference == nullptr || depth > 16u) { return false; }
        switch (scev->kind()) {
            case SCEV::Kind::ADD_REC:
                return same_loop(static_cast<const SCEVAddRec *>(scev), reference);
            case SCEV::Kind::ADD: {
                for (auto *op : static_cast<const SCEVAddExpr *>(scev)->operands()) {
                    if (contains_addrec_for_loop(op, reference, depth + 1u)) { return true; }
                }
                return false;
            }
            case SCEV::Kind::MUL: {
                for (auto *op : static_cast<const SCEVMulExpr *>(scev)->operands()) {
                    if (contains_addrec_for_loop(op, reference, depth + 1u)) { return true; }
                }
                return false;
            }
            case SCEV::Kind::UMIN:
            case SCEV::Kind::UMAX:
            case SCEV::Kind::SMIN:
            case SCEV::Kind::SMAX: {
                for (auto *op : static_cast<const SCEVMinMaxExpr *>(scev)->operands()) {
                    if (contains_addrec_for_loop(op, reference, depth + 1u)) { return true; }
                }
                return false;
            }
            case SCEV::Kind::ZERO_EXTEND:
            case SCEV::Kind::SIGN_EXTEND:
            case SCEV::Kind::TRUNCATE:
                return contains_addrec_for_loop(
                    static_cast<const SCEVCastExpr *>(scev)->operand(), reference, depth + 1u);
            case SCEV::Kind::UDIV: {
                auto *div = static_cast<const SCEVUDivExpr *>(scev);
                return contains_addrec_for_loop(div->lhs(), reference, depth + 1u) ||
                       contains_addrec_for_loop(div->rhs(), reference, depth + 1u);
            }
            default: return false;
        }
    }

    [[nodiscard]] const SCEV *negate_scev(const SCEV *scev) noexcept {
        if (scev == nullptr || !is_scalar_integer_type(scev->type())) { return nullptr; }
        auto *type = scev->type();
        auto width = integer_type_width(type);
        if (scev->kind() == SCEV::Kind::CONSTANT) {
            uint64_t bits = 0u;
            if (!decode_constant_bits(static_cast<const SCEVConstant *>(scev)->constant(), bits)) {
                return nullptr;
            }
            auto negated = (uint64_t{0u} - bits) & width_mask(width);
            return make_constant_of_bits(type, negated);
        }
        auto *minus_one = make_constant_of_bits(type, width_mask(width));
        if (minus_one == nullptr) { return nullptr; }
        luisa::vector<const SCEV *> operands;
        operands.emplace_back(minus_one);
        operands.emplace_back(scev);
        return simplify(make_raw_mul(std::move(operands)), 0u);
    }

    [[nodiscard]] const SCEV *simplify(const SCEV *scev, uint32_t depth = 0u) noexcept {
        if (scev == nullptr || depth >= 32u) { return scev; }
        switch (scev->kind()) {
            case SCEV::Kind::ADD: return simplify_add(scev, depth);
            case SCEV::Kind::MUL: return simplify_mul(scev, depth);
            case SCEV::Kind::ADD_REC: {
                auto *recurrence = static_cast<const SCEVAddRec *>(scev);
                if (recurrence->stride() != nullptr &&
                    recurrence->stride()->kind() == SCEV::Kind::CONSTANT &&
                    constant_is_zero(static_cast<const SCEVConstant *>(recurrence->stride()))) {
                    return recurrence->start();
                }
                return scev;
            }
            case SCEV::Kind::UMIN:
            case SCEV::Kind::UMAX:
            case SCEV::Kind::SMIN:
            case SCEV::Kind::SMAX: return simplify_minmax(scev, depth);
            case SCEV::Kind::UDIV: return simplify_udiv(scev, depth);
            case SCEV::Kind::ZERO_EXTEND:
            case SCEV::Kind::SIGN_EXTEND:
            case SCEV::Kind::TRUNCATE: {
                auto *cast = static_cast<const SCEVCastExpr *>(scev);
                if (cast->operand() != nullptr &&
                    cast->operand()->type() == cast->type()) {
                    return cast->operand();
                }
                return scev;
            }
            default: return scev;
        }
    }

    [[nodiscard]] const SCEV *simplify_add(const SCEV *scev, uint32_t depth) noexcept {
        auto *add = static_cast<const SCEVAddExpr *>(scev);
        auto operands = add->operands();
        auto *result_type = add->type();
        if (result_type == nullptr) { return scev; }
        // Flatten nested adds. Standalone constant additions are intentionally
        // preserved as SCEVAddExpr nodes (the historical SCEV contract keeps
        // `constant + constant` as a two-operand ADD). Constant folding only
        // happens when an expression is absorbed into an affine AddRec.
        luisa::vector<const SCEV *> pending;
        pending.reserve(operands.size());
        for (auto *op : operands) {
            if (op != nullptr) { pending.emplace_back(op); }
        }
        luisa::vector<const SCEV *> flat;
        auto guard = 0u;
        while (!pending.empty() && guard++ < 1024u) {
            auto *op = pending.back();
            pending.pop_back();
            if (op == nullptr) { continue; }
            if (op->kind() == SCEV::Kind::ADD) {
                auto nested = static_cast<const SCEVAddExpr *>(op)->operands();
                for (auto k = nested.size(); k-- > 0u;) {
                    pending.emplace_back(nested[k]);
                }
            } else {
                flat.emplace_back(op);
            }
        }
        if (flat.empty()) { return scev; }
        const SCEVAddRec *add_rec = nullptr;
        auto add_rec_compatible = true;
        for (auto *op : flat) {
            if (op->kind() == SCEV::Kind::ADD_REC) {
                auto *candidate = static_cast<const SCEVAddRec *>(op);
                if (add_rec == nullptr) {
                    add_rec = candidate;
                } else if (!same_loop(add_rec, candidate)) {
                    add_rec_compatible = false;
                    break;
                }
            }
        }
        if (add_rec != nullptr && add_rec_compatible &&
            add_rec->type() == result_type &&
            !contains_addrec_for_loop(add_rec->start(), add_rec) &&
            !contains_addrec_for_loop(add_rec->stride(), add_rec)) {
            auto all_other_invariant = true;
            auto add_rec_count = 0u;
            for (auto *op : flat) {
                if (op->kind() == SCEV::Kind::ADD_REC) {
                    ++add_rec_count;
                    auto *rec = static_cast<const SCEVAddRec *>(op);
                    if (!same_loop(add_rec, rec) ||
                        contains_addrec_for_loop(rec->start(), add_rec) ||
                        contains_addrec_for_loop(rec->stride(), add_rec)) {
                        all_other_invariant = false;
                        break;
                    }
                } else if (!is_foldable_invariant_scev(op)) {
                    all_other_invariant = false;
                    break;
                }
            }
            if (all_other_invariant) {
                luisa::vector<const SCEV *> start_ops;
                luisa::vector<const SCEV *> stride_ops;
                for (auto *op : flat) {
                    if (op->kind() == SCEV::Kind::ADD_REC) {
                        auto *rec = static_cast<const SCEVAddRec *>(op);
                        start_ops.emplace_back(rec->start());
                        stride_ops.emplace_back(rec->stride());
                    } else {
                        start_ops.emplace_back(op);
                    }
                }
                const SCEV *new_start = combine_add_terms(std::move(start_ops), result_type, depth + 1u);
                const SCEV *new_stride = add_rec_count == 1u ?
                                             add_rec->stride() :
                                             combine_add_terms(std::move(stride_ops), result_type, depth + 1u);
                if (new_start == nullptr || new_stride == nullptr ||
                    new_start->type() != result_type || new_stride->type() != result_type) {
                    return scev;
                }
                if (add_rec_count == 1u && flat.size() == 1u) {
                    return add_rec;
                }
                if (add_rec_count == 1u &&
                    new_start == add_rec->start() &&
                    new_stride == add_rec->stride()) {
                    return add_rec;
                }
                auto *rebuilt = allocate<SCEVAddRec>(
                    new_start, new_stride, add_rec->loop_header(), add_rec->loop(),
                    SCEVNoWrapFlags::NONE);
                return simplify(rebuilt, depth + 1u);
            }
        }
        if (flat.size() == 1u) { return flat.front(); }
        return make_raw_add(std::move(flat));
    }

    [[nodiscard]] const SCEV *simplify_mul(const SCEV *scev, uint32_t depth) noexcept {
        auto *mul = static_cast<const SCEVMulExpr *>(scev);
        auto operands = mul->operands();
        auto *result_type = mul->type();
        if (result_type == nullptr) { return scev; }
        auto scalar = is_scalar_integer_type(result_type);
        luisa::vector<const SCEV *> pending;
        pending.reserve(operands.size());
        for (auto *op : operands) {
            if (op != nullptr) { pending.emplace_back(op); }
        }
        luisa::vector<const SCEV *> flat;
        auto guard = 0u;
        while (!pending.empty() && guard++ < 1024u) {
            auto *op = pending.back();
            pending.pop_back();
            if (op == nullptr) { continue; }
            if (op->kind() == SCEV::Kind::MUL) {
                auto nested = static_cast<const SCEVMulExpr *>(op)->operands();
                for (auto k = nested.size(); k-- > 0u;) {
                    pending.emplace_back(nested[k]);
                }
            } else {
                flat.emplace_back(op);
            }
        }
        auto have_const = false;
        auto const_product = uint64_t{1u};
        luisa::vector<const SCEV *> terms;
        if (scalar) {
            auto width = integer_type_width(result_type);
            auto mask = width_mask(width);
            for (auto *op : flat) {
                if (op->kind() == SCEV::Kind::CONSTANT) {
                    auto *constant = static_cast<const SCEVConstant *>(op);
                    if (constant->type() == result_type) {
                        uint64_t bits = 0u;
                        if (decode_constant_bits(constant->constant(), bits)) {
                            const_product = (const_product * bits) & mask;
                            have_const = true;
                            continue;
                        }
                    }
                }
                terms.emplace_back(op);
            }
            if (have_const && const_product == 0u) {
                auto *zero = make_zero_constant(result_type);
                return zero == nullptr ? scev : zero;
            }
            if (have_const && const_product == 1u && !terms.empty()) {
                have_const = false;// multiplicative identity
            }
        } else {
            for (auto *op : flat) {
                if (op->kind() == SCEV::Kind::CONSTANT) {
                    auto *constant = static_cast<const SCEVConstant *>(op);
                    if (constant_is_zero(constant)) { return op; }
                    if (constant_is_one(constant)) { continue; }
                }
                terms.emplace_back(op);
            }
        }
        // Affine AddRec scaling.
        const SCEVAddRec *add_rec = nullptr;
        auto add_rec_count = 0u;
        for (auto *op : terms) {
            if (op->kind() == SCEV::Kind::ADD_REC) {
                ++add_rec_count;
                if (add_rec == nullptr) { add_rec = static_cast<const SCEVAddRec *>(op); }
            }
        }
        if (add_rec_count == 1u && add_rec != nullptr &&
            add_rec->type() == result_type &&
            !contains_addrec_for_loop(add_rec->start(), add_rec) &&
            !contains_addrec_for_loop(add_rec->stride(), add_rec)) {
            auto other_invariant = true;
            luisa::vector<const SCEV *> other_ops;
            for (auto *op : terms) {
                if (op == add_rec) { continue; }
                if (!is_foldable_invariant_scev(op)) {
                    other_invariant = false;
                    break;
                }
                other_ops.emplace_back(op);
            }
            if (other_invariant) {
                if (have_const) {
                    auto *constant = make_constant_of_bits(result_type, const_product);
                    if (constant == nullptr) { return scev; }
                    other_ops.emplace_back(constant);
                }
                if (other_ops.empty()) {
                    // MUL(AddRec, 1) -> AddRec; preserve flags.
                    return add_rec;
                }
                const SCEV *factor = other_ops.size() == 1u ?
                                         other_ops.front() :
                                         simplify(make_raw_mul(std::move(other_ops)), depth + 1u);
                if (factor == nullptr || factor->type() != result_type) { return scev; }
                luisa::vector<const SCEV *> start_ops;
                start_ops.emplace_back(add_rec->start());
                start_ops.emplace_back(factor);
                luisa::vector<const SCEV *> stride_ops;
                stride_ops.emplace_back(add_rec->stride());
                stride_ops.emplace_back(factor);
                auto *new_start = simplify(make_raw_mul(std::move(start_ops)), depth + 1u);
                auto *new_stride = simplify(make_raw_mul(std::move(stride_ops)), depth + 1u);
                if (new_start == nullptr || new_stride == nullptr ||
                    new_start->type() != result_type || new_stride->type() != result_type) {
                    return scev;
                }
                auto *rebuilt = allocate<SCEVAddRec>(
                    new_start, new_stride, add_rec->loop_header(), add_rec->loop(),
                    SCEVNoWrapFlags::NONE);
                return simplify(rebuilt, depth + 1u);
            }
        }
        if (have_const) {
            auto *constant = make_constant_of_bits(result_type, const_product);
            if (constant == nullptr) { return scev; }
            terms.emplace_back(constant);
        }
        if (terms.empty()) {
            auto *one = make_constant_of_bits(result_type, 1u);
            return one == nullptr ? scev : one;
        }
        if (terms.size() == 1u) { return terms.front(); }
        return make_raw_mul(std::move(terms));
    }

    [[nodiscard]] const SCEV *simplify_minmax(const SCEV *scev, uint32_t depth) noexcept {
        auto *minmax = static_cast<const SCEVMinMaxExpr *>(scev);
        auto operands = minmax->operands();
        if (operands.empty()) { return scev; }
        auto *result_type = minmax->type();
        luisa::vector<const SCEV *> filtered;
        for (auto *op : operands) {
            if (op == nullptr) { continue; }
            auto duplicate = false;
            for (auto *existing : filtered) {
                if (existing == op) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) { filtered.emplace_back(op); }
        }
        if (filtered.empty()) { return scev; }
        if (filtered.size() == 1u) { return filtered.front(); }
        // Constant fold.
        if (is_scalar_integer_type(result_type)) {
            auto width = integer_type_width(result_type);
            auto all_const = true;
            uint64_t best = 0u;
            for (auto *op : filtered) {
                if (op->kind() != SCEV::Kind::CONSTANT) {
                    all_const = false;
                    break;
                }
                auto *constant = static_cast<const SCEVConstant *>(op);
                if (constant->type() != result_type) {
                    all_const = false;
                    break;
                }
                uint64_t bits = 0u;
                if (!decode_constant_bits(constant->constant(), bits)) {
                    all_const = false;
                    break;
                }
                if (op == filtered.front()) {
                    best = bits;
                } else {
                    auto is_signed = result_type->is_int();
                    auto less = [&](uint64_t a, uint64_t b) noexcept {
                        return is_signed ?
                                   sign_extend_bits(a, width) < sign_extend_bits(b, width) :
                                   a < b;
                    };
                    auto take_new = minmax->kind() == SCEV::Kind::UMIN ||
                                            minmax->kind() == SCEV::Kind::SMIN ?
                                        less(bits, best) :
                                        less(best, bits);
                    if (take_new) { best = bits; }
                }
            }
            if (all_const) {
                auto *folded = make_constant_of_bits(result_type, best);
                if (folded != nullptr) { return folded; }
            }
        }
        if (filtered.size() == operands.size()) {
            // Check duplicates were not removed; if unchanged return original.
            auto same = true;
            for (auto i = size_t{0u}; i < filtered.size(); ++i) {
                if (filtered[i] != operands[i]) {
                    same = false;
                    break;
                }
            }
            if (same) { return scev; }
        }
        static_cast<void>(depth);
        return make_raw_minmax(minmax->kind(), std::move(filtered));
    }

    [[nodiscard]] const SCEV *simplify_udiv(const SCEV *scev, uint32_t depth) noexcept {
        static_cast<void>(depth);
        auto *div = static_cast<const SCEVUDivExpr *>(scev);
        auto *lhs = div->lhs();
        auto *rhs = div->rhs();
        if (lhs == nullptr || rhs == nullptr) { return scev; }
        if (rhs->kind() == SCEV::Kind::CONSTANT) {
            auto *constant = static_cast<const SCEVConstant *>(rhs);
            if (constant_is_one(constant)) { return lhs; }
            if (lhs->kind() == SCEV::Kind::CONSTANT &&
                is_scalar_integer_type(rhs->type())) {
                uint64_t lhs_bits = 0u;
                uint64_t rhs_bits = 0u;
                if (decode_constant_bits(static_cast<const SCEVConstant *>(lhs)->constant(), lhs_bits) &&
                    decode_constant_bits(constant->constant(), rhs_bits) &&
                    rhs_bits != 0u) {
                    auto result = lhs_bits / rhs_bits;
                    auto *folded = make_constant_of_bits(rhs->type(), result);
                    if (folded != nullptr) { return folded; }
                }
            }
        }
        return scev;
    }

    [[nodiscard]] const SCEV *build_arithmetic_scev(ArithmeticInst *inst) noexcept {
        auto op = inst->op();
        auto *type = inst->type();
        if (type == nullptr) { return make_unknown(inst); }
        if (op == ArithmeticOp::BINARY_ADD || op == ArithmeticOp::BINARY_MUL) {
            if (!(type->is_int_or_int_vector() || type->is_uint_or_uint_vector()) ||
                inst->operand_count() != 2u) {
                // SCEV expressions are freely flattened and use identities such as
                // x * 0 == 0. Those are valid for modular integer arithmetic, but
                // not for strict floating point (NaN, infinity, signed zero, and
                // reassociation). Keep unsupported domains explicitly unknown.
                return make_unknown(inst);
            }
            luisa::vector<const SCEV *> operands;
            auto expected_kind = op == ArithmeticOp::BINARY_ADD ? SCEV::Kind::ADD : SCEV::Kind::MUL;
            for (size_t i = 0u; i < inst->operand_count(); ++i) {
                auto *operand = inst->operand(i);
                if (operand == nullptr || operand->type() != inst->type()) { return make_unknown(inst); }
                auto *scev = get_scev(operand);
                if (scev == nullptr || scev->type() != inst->type()) { return make_unknown(inst); }
                if (scev->kind() == expected_kind) {
                    auto nested = expected_kind == SCEV::Kind::ADD ?
                                      static_cast<const SCEVAddExpr *>(scev)->operands() :
                                      static_cast<const SCEVMulExpr *>(scev)->operands();
                    for (auto *nested_operand : nested) { operands.emplace_back(nested_operand); }
                } else {
                    operands.emplace_back(scev);
                }
            }
            if (op == ArithmeticOp::BINARY_ADD) {
                return simplify(make_raw_add(std::move(operands)), 0u);
            }
            return simplify(make_raw_mul(std::move(operands)), 0u);
        }
        if (!is_scalar_integer_type(type)) { return make_unknown(inst); }
        switch (op) {
            case ArithmeticOp::BINARY_SUB: {
                if (inst->operand_count() != 2u) { return make_unknown(inst); }
                auto *lhs_value = inst->operand(0u);
                auto *rhs_value = inst->operand(1u);
                if (lhs_value == nullptr || rhs_value == nullptr ||
                    lhs_value->type() != type || rhs_value->type() != type) {
                    return make_unknown(inst);
                }
                auto *lhs = get_scev(lhs_value);
                auto *rhs = get_scev(rhs_value);
                if (lhs == nullptr || rhs == nullptr ||
                    lhs->type() != type || rhs->type() != type) {
                    return make_unknown(inst);
                }
                auto *negated = negate_scev(rhs);
                if (negated == nullptr) { return make_unknown(inst); }
                luisa::vector<const SCEV *> operands;
                operands.emplace_back(lhs);
                operands.emplace_back(negated);
                return simplify(make_raw_add(std::move(operands)), 0u);
            }
            case ArithmeticOp::UNARY_MINUS: {
                if (inst->operand_count() != 1u) { return make_unknown(inst); }
                auto *operand = inst->operand(0u);
                if (operand == nullptr || operand->type() != type) { return make_unknown(inst); }
                auto *operand_scev = get_scev(operand);
                if (operand_scev == nullptr || operand_scev->type() != type) {
                    return make_unknown(inst);
                }
                auto *negated = negate_scev(operand_scev);
                return negated == nullptr ? make_unknown(inst) : simplify(negated, 0u);
            }
            case ArithmeticOp::BINARY_SHIFT_LEFT: {
                if (inst->operand_count() != 2u) { return make_unknown(inst); }
                auto *lhs_value = inst->operand(0u);
                auto *rhs_value = inst->operand(1u);
                if (lhs_value == nullptr || rhs_value == nullptr ||
                    lhs_value->type() != type) {
                    return make_unknown(inst);
                }
                uint64_t shift = 0u;
                if (!decode_constant_bits(rhs_value, shift) ||
                    shift >= integer_type_width(type)) {
                    return make_unknown(inst);
                }
                auto *lhs = get_scev(lhs_value);
                if (lhs == nullptr || lhs->type() != type) { return make_unknown(inst); }
                auto *factor = make_constant_of_bits(type, uint64_t{1u} << shift);
                if (factor == nullptr) { return make_unknown(inst); }
                luisa::vector<const SCEV *> operands;
                operands.emplace_back(lhs);
                operands.emplace_back(factor);
                return simplify(make_raw_mul(std::move(operands)), 0u);
            }
            case ArithmeticOp::BINARY_SHIFT_RIGHT: {
                if (!type->is_uint() || inst->operand_count() != 2u) { return make_unknown(inst); }
                auto *lhs_value = inst->operand(0u);
                auto *rhs_value = inst->operand(1u);
                if (lhs_value == nullptr || rhs_value == nullptr ||
                    lhs_value->type() != type) {
                    return make_unknown(inst);
                }
                uint64_t shift = 0u;
                if (!decode_constant_bits(rhs_value, shift) ||
                    shift >= integer_type_width(type)) {
                    return make_unknown(inst);
                }
                auto *lhs = get_scev(lhs_value);
                if (lhs == nullptr || lhs->type() != type) { return make_unknown(inst); }
                auto *divisor = make_constant_of_bits(type, uint64_t{1u} << shift);
                if (divisor == nullptr) { return make_unknown(inst); }
                return simplify(make_raw_udiv(lhs, divisor), 0u);
            }
            case ArithmeticOp::BINARY_DIV: {
                if (!type->is_uint() || inst->operand_count() != 2u) { return make_unknown(inst); }
                auto *lhs_value = inst->operand(0u);
                auto *rhs_value = inst->operand(1u);
                if (lhs_value == nullptr || rhs_value == nullptr ||
                    lhs_value->type() != type || rhs_value->type() != type) {
                    return make_unknown(inst);
                }
                auto *lhs = get_scev(lhs_value);
                auto *rhs = get_scev(rhs_value);
                if (lhs == nullptr || rhs == nullptr ||
                    lhs->type() != type || rhs->type() != type) {
                    return make_unknown(inst);
                }
                return simplify(make_raw_udiv(lhs, rhs), 0u);
            }
            case ArithmeticOp::MIN:
            case ArithmeticOp::MAX: {
                if (inst->operand_count() != 2u) { return make_unknown(inst); }
                auto *lhs_value = inst->operand(0u);
                auto *rhs_value = inst->operand(1u);
                if (lhs_value == nullptr || rhs_value == nullptr ||
                    lhs_value->type() != type || rhs_value->type() != type) {
                    return make_unknown(inst);
                }
                auto *lhs = get_scev(lhs_value);
                auto *rhs = get_scev(rhs_value);
                if (lhs == nullptr || rhs == nullptr ||
                    lhs->type() != type || rhs->type() != type) {
                    return make_unknown(inst);
                }
                auto kind = type->is_int() ?
                                (op == ArithmeticOp::MIN ? SCEV::Kind::SMIN : SCEV::Kind::SMAX) :
                                (op == ArithmeticOp::MIN ? SCEV::Kind::UMIN : SCEV::Kind::UMAX);
                luisa::vector<const SCEV *> operands;
                operands.emplace_back(lhs);
                operands.emplace_back(rhs);
                return simplify(make_raw_minmax(kind, std::move(operands)), 0u);
            }
            default: return make_unknown(inst);
        }
    }

    [[nodiscard]] const SCEV *build_cast_scev(CastInst *inst) noexcept {
        if (inst == nullptr || inst->op() != CastOp::STATIC_CAST || inst->value() == nullptr) {
            return inst == nullptr ? nullptr : make_unknown(inst);
        }
        auto *source_type = inst->value()->type();
        auto *target_type = inst->type();
        if (!is_scalar_integer_type(source_type) || !is_scalar_integer_type(target_type)) {
            return make_unknown(inst);
        }
        auto *operand = get_scev(inst->value());
        if (operand == nullptr || operand->type() != source_type) {
            return make_unknown(inst);
        }
        if (source_type == target_type) { return operand; }
        auto source_width = integer_type_width(source_type);
        auto target_width = integer_type_width(target_type);
        if (operand->kind() == SCEV::Kind::CONSTANT) {
            uint64_t bits = 0u;
            if (decode_constant_bits(static_cast<const SCEVConstant *>(operand)->constant(), bits)) {
                uint64_t result = 0u;
                if (target_width < source_width) {
                    result = bits & width_mask(target_width);
                } else if (target_width > source_width) {
                    result = bits & width_mask(source_width);
                    if (source_type->is_int() &&
                        (result & (uint64_t{1u} << (source_width - 1u))) != 0u) {
                        result |= ~width_mask(source_width);
                    }
                    result &= width_mask(target_width);
                } else {
                    result = bits & width_mask(target_width);
                }
                if (auto *folded = make_constant_of_bits(target_type, result)) {
                    return folded;
                }
            }
        }
        if (source_width == target_width) {
            return make_unknown(inst);
        }
        SCEV::Kind kind = SCEV::Kind::TRUNCATE;
        if (target_width > source_width) {
            kind = source_type->is_uint() ? SCEV::Kind::ZERO_EXTEND :
                                            SCEV::Kind::SIGN_EXTEND;
        }
        auto *node = make_raw_cast(kind, operand, target_type);
        return node == nullptr ? make_unknown(inst) : simplify(node, 0u);
    }

    [[nodiscard]] const SCEV *build_phi_scev(PhiInst *phi) noexcept {
        if (current_natural_loop != nullptr) {
            return build_plain_phi_scev(phi);
        }
        if (current_loop == nullptr || phi->parent_block() != current_loop->prepare_block() ||
            phi->incoming_count() != 2u || phi->type() == nullptr ||
            !(phi->type()->is_int_or_int_vector() ||
              phi->type()->is_uint_or_uint_vector())) {
            return make_unknown(phi);
        }
        auto *preheader = current_loop->parent_block();
        auto *update = current_loop->update_block();
        Value *start_value = nullptr;
        Value *recur_value = nullptr;
        for (size_t i = 0u; i < phi->incoming_count(); ++i) {
            auto incoming = phi->incoming(i);
            if (incoming.value == nullptr || incoming.block == nullptr ||
                !owned_blocks.contains(incoming.block) ||
                !predecessors[phi->parent_block()].contains(incoming.block)) {
                return make_unknown(phi);
            }
            if (incoming.block == preheader) {
                if (start_value != nullptr) { return make_unknown(phi); }
                start_value = incoming.value;
            } else if (incoming.block == update) {
                if (recur_value != nullptr) { return make_unknown(phi); }
                recur_value = incoming.value;
            } else {
                return make_unknown(phi);
            }
        }
        if (start_value == nullptr || recur_value == nullptr || start_value == phi ||
            start_value->type() != phi->type() || recur_value->type() != phi->type() ||
            !recur_value->isa<ArithmeticInst>()) {
            return make_unknown(phi);
        }
        auto *arithmetic = static_cast<ArithmeticInst *>(recur_value);
        if (arithmetic->op() != ArithmeticOp::BINARY_ADD || arithmetic->operand_count() != 2u) {
            return make_unknown(phi);
        }
        Value *stride_value = nullptr;
        size_t phi_operand_count = 0u;
        for (size_t i = 0u; i < arithmetic->operand_count(); ++i) {
            auto *operand = arithmetic->operand(i);
            if (operand == phi) {
                ++phi_operand_count;
            } else {
                stride_value = operand;
            }
        }
        if (phi_operand_count != 1u || stride_value == nullptr ||
            stride_value->type() != phi->type() || !is_loop_invariant(stride_value)) {
            return make_unknown(phi);
        }
        auto *start = get_scev(start_value);
        auto *stride = get_scev(stride_value);
        if (start == nullptr || stride == nullptr || start->type() != phi->type() || stride->type() != phi->type()) {
            return make_unknown(phi);
        }
        auto *scev = allocate<SCEVAddRec>(start, stride, current_loop);
        return simplify(scev, 0u);
    }

    [[nodiscard]] const SCEV *build_plain_phi_scev(PhiInst *phi) noexcept {
        auto &loop = *current_natural_loop;
        auto *type = phi->type();
        if (phi->parent_block() != loop.header || type == nullptr ||
            !(type->is_int_or_int_vector() || type->is_uint_or_uint_vector()) ||
            loop.latches.size() != 1u) {
            return make_unknown(phi);
        }
        auto *latch = loop.latches.front();
        Value *start_value = nullptr;
        Value *recur_value = nullptr;
        for (size_t i = 0u; i < phi->incoming_count(); ++i) {
            auto incoming = phi->incoming(i);
            if (incoming.value == nullptr || incoming.block == nullptr ||
                !owned_blocks.contains(incoming.block) ||
                !predecessors[phi->parent_block()].contains(incoming.block)) {
                return make_unknown(phi);
            }
            if (incoming.block == latch) {
                if (recur_value != nullptr) { return make_unknown(phi); }
                recur_value = incoming.value;
            } else {
                if (loop.contains(incoming.block)) { return make_unknown(phi); }
                if (start_value == nullptr) {
                    start_value = incoming.value;
                } else if (start_value != incoming.value) {
                    return make_unknown(phi);
                }
            }
        }
        if (start_value == nullptr || recur_value == nullptr || start_value == phi ||
            start_value->type() != type || recur_value->type() != type ||
            !recur_value->isa<ArithmeticInst>()) {
            return make_unknown(phi);
        }
        auto *arithmetic = static_cast<ArithmeticInst *>(recur_value);
        if (arithmetic->operand_count() != 2u || arithmetic->type() != type) {
            return make_unknown(phi);
        }
        Value *stride_value = nullptr;
        auto negate_stride = false;
        if (arithmetic->op() == ArithmeticOp::BINARY_ADD) {
            if (arithmetic->operand(0u) == phi) {
                stride_value = arithmetic->operand(1u);
            } else if (arithmetic->operand(1u) == phi) {
                stride_value = arithmetic->operand(0u);
            } else {
                return make_unknown(phi);
            }
        } else if (arithmetic->op() == ArithmeticOp::BINARY_SUB &&
                   arithmetic->operand(0u) == phi) {
            stride_value = arithmetic->operand(1u);
            negate_stride = true;
        } else {
            return make_unknown(phi);
        }
        if (stride_value == nullptr || stride_value->type() != phi->type() ||
            !is_loop_invariant(stride_value)) {
            return make_unknown(phi);
        }
        auto *start = get_scev(start_value);
        auto *stride = get_scev(stride_value);
        if (start == nullptr || stride == nullptr ||
            start->type() != phi->type() || stride->type() != phi->type()) {
            return make_unknown(phi);
        }
        if (negate_stride) {
            stride = negate_scev(stride);
            if (stride == nullptr) { return make_unknown(phi); }
        }
        LoopShape shape;
        shape.header = loop.header;
        shape.latch = latch;
        shape.has_unique_latch = true;
        shape.natural = &loop;
        auto flags = derive_no_wrap_flags(shape, phi);
        auto *scev = allocate<SCEVAddRec>(start, stride, loop.header, nullptr, flags);
        return simplify(scev, 0u);
    }

    [[nodiscard]] bool is_region_invariant_value_impl(
        Value *value, const LoopShape &shape,
        detail::DensePointerSet<Value *> &visited) const noexcept {
        if (value == nullptr) { return false; }
        if (value->isa<Constant>() || value->isa<Argument>() ||
            value->isa<SpecialRegister>()) {
            return true;
        }
        if (!value->isa<Instruction>()) { return false; }
        auto *inst = static_cast<Instruction *>(value);
        auto *block = inst->parent_block();
        if (block == nullptr) { return false; }
        if (!shape.contains(block)) { return true; }
        switch (inst->derived_instruction_tag()) {
            case DerivedInstructionTag::ARITHMETIC:
            case DerivedInstructionTag::CAST:
            case DerivedInstructionTag::GEP: break;
            default: return false;
        }
        if (!visited.emplace(value).second) { return false; }
        for (auto i = 0u; i < inst->operand_count(); ++i) {
            if (!is_region_invariant_value_impl(inst->operand(i), shape, visited)) {
                visited.erase(value);
                return false;
            }
        }
        visited.erase(value);
        return true;
    }

    [[nodiscard]] bool is_region_invariant_value(Value *value,
                                                 const LoopShape &shape) const noexcept {
    detail::DensePointerSet<Value *> visited;
    return is_region_invariant_value_impl(value, shape, visited);
    }

    [[nodiscard]] static bool region_has_no_external_successors_except(
        const LoopShape &shape, BasicBlock *owner) noexcept {
        auto check_block = [&](BasicBlock *block) noexcept {
            if (block == nullptr || block == owner) { return true; }
            if (!block->is_terminated()) { return false; }
            auto clean = true;
            block->traverse_successors(false, [&](BasicBlock *successor) noexcept {
                if (successor != nullptr && !shape.contains(successor)) {
                    clean = false;
                }
            });
            return clean;
        };
        if (shape.natural != nullptr) {
            if (!check_block(shape.natural->header)) { return false; }
            for (auto *block : shape.natural->body_blocks) {
                if (!check_block(block)) { return false; }
            }
            return true;
        }
        if (shape.blocks != nullptr) {
            for (auto *block : *shape.blocks) {
                if (!check_block(block)) { return false; }
            }
            return true;
        }
        return false;
    }

    [[nodiscard]] CountedLoopPattern match_counted_pattern(
        const LoopShape &shape, PhiInst *phi) const noexcept {
        CountedLoopPattern result;
        auto *header = shape.header;
        auto *latch = shape.latch;
        if (header == nullptr || latch == nullptr || phi == nullptr ||
            !shape.has_unique_latch || phi->parent_block() != header) {
            return result;
        }
        auto *type = phi->type();
        if (!is_scalar_integer_type(type)) { return result; }
        Value *start_value = nullptr;
        Value *recur_value = nullptr;
        for (auto i = 0u; i < phi->incoming_count(); ++i) {
            auto incoming = phi->incoming(i);
            if (incoming.value == nullptr || incoming.block == nullptr) { return result; }
            auto pred_iter = predecessors.find(header);
            if (!owned_blocks.contains(incoming.block) ||
                !reachable_blocks.contains(incoming.block) ||
                pred_iter == predecessors.end() ||
                !pred_iter->second.contains(incoming.block)) {
                return result;
            }
            if (incoming.block == latch) {
                if (recur_value != nullptr) { return result; }
                recur_value = incoming.value;
            } else if (shape.contains(incoming.block)) {
                return result;
            } else {
                if (start_value == nullptr) {
                    start_value = incoming.value;
                } else if (start_value != incoming.value) {
                    return result;
                }
            }
        }
        if (start_value == nullptr || recur_value == nullptr || start_value == phi ||
            start_value->type() != type || recur_value->type() != type ||
            !recur_value->isa<ArithmeticInst>()) {
            return result;
        }
        auto *arith = static_cast<ArithmeticInst *>(recur_value);
        if (arith->operand_count() != 2u || arith->type() != type) { return result; }
        Value *stride_value = nullptr;
        auto negate_stride = false;
        if (arith->op() == ArithmeticOp::BINARY_ADD) {
            if (arith->operand(0u) == phi) {
                stride_value = arith->operand(1u);
            } else if (arith->operand(1u) == phi) {
                stride_value = arith->operand(0u);
            } else {
                return result;
            }
        } else if (arith->op() == ArithmeticOp::BINARY_SUB &&
                   arith->operand(0u) == phi) {
            stride_value = arith->operand(1u);
            negate_stride = true;
        } else {
            return result;
        }
        if (stride_value == nullptr || stride_value->type() != type) { return result; }
        int64_t stride = 0;
        if (!decode_recurrence_stride(stride_value, negate_stride, type, stride)) {
            return result;
        }
        auto *header_term = header->is_terminated() ? header->terminator() : nullptr;
        if (header_term == nullptr) { return result; }
        auto header_exit = false;
        auto latch_exit = false;
        ConditionalBranchInst *exit_branch = nullptr;
        auto continue_on_true_raw = false;
        if (header_term->isa<ConditionalBranchInst>()) {
            auto *branch = static_cast<ConditionalBranchInst *>(header_term);
            auto true_in = shape.contains(branch->true_block());
            auto false_in = shape.contains(branch->false_block());
            if (true_in != false_in &&
                region_has_no_external_successors_except(shape, header)) {
                header_exit = true;
                exit_branch = branch;
                continue_on_true_raw = true_in;
            }
        }
        if (!header_exit && latch->is_terminated()) {
            auto *latch_term = latch->terminator();
            if (latch_term->isa<ConditionalBranchInst>()) {
                auto *branch = static_cast<ConditionalBranchInst *>(latch_term);
                auto candidate = false;
                if (branch->true_block() == header &&
                    !shape.contains(branch->false_block())) {
                    continue_on_true_raw = true;
                    candidate = true;
                } else if (branch->false_block() == header &&
                           !shape.contains(branch->true_block())) {
                    continue_on_true_raw = false;
                    candidate = true;
                }
                if (candidate &&
                    region_has_no_external_successors_except(shape, latch)) {
                    latch_exit = true;
                    exit_branch = branch;
                }
            }
        }
        if (!header_exit && !latch_exit) { return result; }
        auto negated = false;
        auto *condition = peel_bool_not(exit_branch->condition(), negated);
        if (condition == nullptr || !condition->isa<ArithmeticInst>()) { return result; }
        auto *comparison = static_cast<ArithmeticInst *>(condition);
        if (comparison->operand_count() != 2u) { return result; }
        CountedPredicate base_op{CountedPredicate::LESS};
        if (!decode_comparison_op(comparison->op(), base_op)) { return result; }
        auto continue_on_true = negated ? !continue_on_true_raw : continue_on_true_raw;
        Value *bound_value = nullptr;
        auto lhs_is_value = false;
        auto test_uses_recurrence = false;
        if (header_exit) {
            if (comparison->operand(0u) == phi) {
                lhs_is_value = true;
                bound_value = comparison->operand(1u);
            } else if (comparison->operand(1u) == phi) {
                lhs_is_value = false;
                bound_value = comparison->operand(0u);
            } else {
                return result;
            }
        } else {
            if (comparison->operand(0u) == phi) {
                lhs_is_value = true;
                bound_value = comparison->operand(1u);
            } else if (comparison->operand(1u) == phi) {
                lhs_is_value = false;
                bound_value = comparison->operand(0u);
            } else if (comparison->operand(0u) == recur_value) {
                lhs_is_value = true;
                bound_value = comparison->operand(1u);
                test_uses_recurrence = true;
            } else if (comparison->operand(1u) == recur_value) {
                lhs_is_value = false;
                bound_value = comparison->operand(0u);
                test_uses_recurrence = true;
            } else {
                return result;
            }
        }
        if (bound_value == nullptr || bound_value->type() != type) { return result; }
        if (!is_region_invariant_value(bound_value, shape)) { return result; }
        auto normalized_op = base_op;
        if (!lhs_is_value) { normalized_op = swap_predicate(normalized_op); }
        if (!continue_on_true) { normalized_op = invert_predicate(normalized_op); }
        result.valid = true;
        result.induction_phi = phi;
        result.comparison = comparison;
        result.start_value = start_value;
        result.recur_value = recur_value;
        result.stride_value = stride_value;
        result.bound_value = bound_value;
        result.stride = stride;
        result.stride_is_constant = true;
        result.start_is_constant =
            start_value->type() == type &&
            decode_constant_bits(start_value, result.start_bits);
        result.bound_is_constant =
            bound_value->type() == type &&
            decode_constant_bits(bound_value, result.bound_bits);
        result.op = normalized_op;
        result.latch_exit = latch_exit;
        result.test_uses_recurrence = test_uses_recurrence;
        return result;
    }

    [[nodiscard]] SCEVNoWrapFlags derive_no_wrap_flags(
        const LoopShape &shape, PhiInst *phi) const noexcept {
        auto pattern = match_counted_pattern(shape, phi);
        if (!pattern.valid) { return SCEVNoWrapFlags::NONE; }
        auto *type = phi->type();
        if (!is_scalar_integer_type(type)) { return SCEVNoWrapFlags::NONE; }
        auto flag = type->is_uint() ? SCEVNoWrapFlags::NUW : SCEVNoWrapFlags::NSW;
        if (!pattern.latch_exit) {
            // A `0..N` unsigned guard or `0..N` signed guard with step 1 can
            // never wrap before exiting for any loop-invariant bound N.
            if (pattern.start_is_constant && pattern.start_bits == 0u &&
                pattern.stride_is_constant && pattern.stride == 1 &&
                pattern.op == CountedPredicate::LESS) {
                return flag;
            }
            if (pattern.start_is_constant && pattern.bound_is_constant &&
                pattern.stride_is_constant) {
                uint64_t count = 0u;
                if (prove_trip_count(type, pattern.start_bits, pattern.bound_bits,
                                     pattern.stride, pattern.op, count)) {
                    return flag;
                }
            }
            return SCEVNoWrapFlags::NONE;
        }
        if (!pattern.start_is_constant || !pattern.bound_is_constant ||
            !pattern.stride_is_constant) {
            return SCEVNoWrapFlags::NONE;
        }
        auto width = integer_type_width(type);
        auto mask = width_mask(width);
        uint64_t count = 0u;
        if (pattern.test_uses_recurrence) {
            if (!recurrence_stays_in_range(type, pattern.start_bits,
                                           pattern.stride, 1u)) {
                return SCEVNoWrapFlags::NONE;
            }
            auto stride_bits = static_cast<uint64_t>(pattern.stride) & mask;
            auto shifted = (pattern.start_bits + stride_bits) & mask;
            if (prove_trip_count(type, shifted, pattern.bound_bits,
                                 pattern.stride, pattern.op, count) &&
                count != std::numeric_limits<uint64_t>::max()) {
                return flag;
            }
        } else {
            if (prove_trip_count(type, pattern.start_bits, pattern.bound_bits,
                                 pattern.stride, pattern.op, count) &&
                count != std::numeric_limits<uint64_t>::max() &&
                recurrence_stays_in_range(type, pattern.start_bits,
                                          pattern.stride, count + 1u)) {
                return flag;
            }
        }
        return SCEVNoWrapFlags::NONE;
    }

    [[nodiscard]] const SCEV *compute_invariant_scev(Value *value) noexcept {
        if (value == nullptr) { return nullptr; }
        if (auto iter = results.find(value); iter != results.end()) {
            return iter->second;
        }
        cache.clear();
        active.clear();
        cyclic.clear();
        current_loop = nullptr;
        current_natural_loop = nullptr;
        loop_blocks.clear();
        for (auto &&[key, scev] : results) {
            if (key != nullptr && key->isa<Instruction>()) {
                cache.emplace(key, scev);
            }
        }
        auto *scev = get_scev(value);
        cache.clear();
        active.clear();
        cyclic.clear();
        if (scev != nullptr && !results.contains(value)) {
            results.emplace(value, scev);
        }
        return scev;
    }

    void collect_assume_condition_facts(
        BasicBlock *block, uint32_t position, const Value *value,
        bool truth, int depth) noexcept {
        if (value == nullptr || depth > 8) { return; }
        auto *type = value->type();
        if (type == nullptr || !type->is_scalar() || !type->is_bool()) {
            return;
        }
        if (!value->isa<Instruction>()) { return; }
        auto *inst = static_cast<const Instruction *>(value);
        if (!inst->isa<ArithmeticInst>()) { return; }
        auto *arith = static_cast<const ArithmeticInst *>(inst);
        auto op = arith->op();
        auto count = arith->operand_count();
        if ((truth && op == ArithmeticOp::BINARY_BIT_AND) ||
            (!truth && op == ArithmeticOp::BINARY_BIT_OR)) {
            if (count != 2u) { return; }
            auto *op0 = arith->operand(0u);
            auto *op1 = arith->operand(1u);
            if (op0 == nullptr || op1 == nullptr ||
                op0->type() == nullptr || !op0->type()->is_bool() ||
                op1->type() == nullptr || !op1->type()->is_bool()) {
                return;
            }
            collect_assume_condition_facts(block, position, op0, truth, depth + 1);
            collect_assume_condition_facts(block, position, op1, truth, depth + 1);
            return;
        }
        if (op == ArithmeticOp::UNARY_BIT_NOT && count == 1u) {
            auto *operand = arith->operand(0u);
            if (operand == nullptr || operand->type() == nullptr ||
                !operand->type()->is_bool()) {
                return;
            }
            collect_assume_condition_facts(
                block, position, operand, !truth, depth + 1);
            return;
        }
        if (!scev_is_comparison_op(op) || count != 2u) { return; }
        auto *lhs = arith->operand(0u);
        auto *rhs = arith->operand(1u);
        if (lhs == nullptr || rhs == nullptr) { return; }
        auto *operand_type = lhs->type();
        if (operand_type == nullptr || operand_type != rhs->type() ||
            !is_scalar_integer_type(operand_type)) {
            return;
        }
        auto effective = truth ? op : scev_negate_comparison_op(op);
        assume_comparison_facts.emplace_back(SCEVAssumeComparisonFact{
            .lhs = lhs,
            .op = effective,
            .rhs = rhs,
            .block = block,
            .position = position});
    }

    void collect_plain_assume_facts(const DomTree &dom_tree) noexcept {
        assume_comparison_facts.clear();
        assume_instruction_positions.clear();
        auto has_any_assume = false;
        for (auto *block : ordered_blocks) {
            if (block == nullptr || !reachable_blocks.contains(block) ||
                !dom_tree.contains(block)) {
                continue;
            }
            for (auto *inst : block->instructions()) {
                if (inst != nullptr && inst->isa<AssumeInst>()) {
                    has_any_assume = true;
                    break;
                }
            }
            if (has_any_assume) { break; }
        }
        if (!has_any_assume) { return; }
        for (auto *block : ordered_blocks) {
            if (block == nullptr || !reachable_blocks.contains(block) ||
                !dom_tree.contains(block)) {
                continue;
            }
            uint32_t position = 0u;
            for (auto *inst : block->instructions()) {
                assume_instruction_positions.emplace(inst, position);
                if (inst != nullptr && inst->isa<AssumeInst>()) {
                    auto *assume = static_cast<AssumeInst *>(inst);
                    if (assume->condition() != nullptr) {
                        collect_assume_condition_facts(
                            block, position, assume->condition(), true, 0);
                    }
                }
                ++position;
            }
        }
    }

    [[nodiscard]] bool assume_proves_comparison(
        const Value *q_lhs, ArithmeticOp q_op, const Value *q_rhs,
        const Instruction *at, const DomTree *dom_tree) const noexcept {
        if (dom_tree == nullptr || at == nullptr ||
            assume_comparison_facts.empty() ||
            q_lhs == nullptr || q_rhs == nullptr ||
            q_lhs->type() == nullptr || q_lhs->type() != q_rhs->type() ||
            !is_scalar_integer_type(q_lhs->type()) ||
            !scev_is_comparison_op(q_op)) {
            return false;
        }
        auto *type = q_lhs->type();
        auto *at_block = const_cast<BasicBlock *>(at->parent_block());
        if (at_block == nullptr || !dom_tree->contains(at_block)) {
            return false;
        }
        auto at_pos_iter = assume_instruction_positions.find(at);
        if (at_pos_iter == assume_instruction_positions.end()) {
            return false;
        }
        auto at_position = at_pos_iter->second;
        auto is_unsigned = type->is_uint();
        auto width = integer_type_width(type);
        auto u_max = width_mask(width);
        auto s_min = width >= 64u ?
                         std::numeric_limits<int64_t>::min() :
                         -(int64_t{1} << (width - 1u));
        auto s_max = width >= 64u ?
                         std::numeric_limits<int64_t>::max() :
                         ((int64_t{1} << (width - 1u)) - 1);

        struct Normalized {
            const Value *var{nullptr};
            ArithmeticOp op{ArithmeticOp::BINARY_EQUAL};
            uint64_t u_value{0u};
            int64_t s_value{0};
            bool valid{false};
        };
        auto decode_domain = [&](const Value *value, uint64_t &u_value,
                                 int64_t &s_value) noexcept -> bool {
            if (value == nullptr || !value->isa<Constant>() ||
                value->type() != type) {
                return false;
            }
            uint64_t bits = 0u;
            if (!decode_constant_bits(value, bits)) { return false; }
            u_value = bits & u_max;
            s_value = sign_extend_bits(bits, width);
            return true;
        };
        auto normalize = [&](const Value *lhs, ArithmeticOp op,
                             const Value *rhs) noexcept -> Normalized {
            Normalized result;
            if (lhs == nullptr || rhs == nullptr ||
                lhs->type() != type || rhs->type() != type) {
                return result;
            }
            if (rhs->isa<Constant>() && !lhs->isa<Constant>()) {
                if (!decode_domain(rhs, result.u_value, result.s_value)) {
                    return result;
                }
                result.var = lhs;
                result.op = op;
                result.valid = true;
                return result;
            }
            if (lhs->isa<Constant>() && !rhs->isa<Constant>()) {
                if (!decode_domain(lhs, result.u_value, result.s_value)) {
                    return result;
                }
                result.var = rhs;
                result.op = scev_swap_comparison_op(op);
                result.valid = true;
                return result;
            }
            return result;
        };
        auto q_norm = normalize(q_lhs, q_op, q_rhs);
        for (auto &&fact : assume_comparison_facts) {
            if (fact.block == nullptr) { continue; }
            auto applies = false;
            if (fact.block == at_block) {
                applies = fact.position < at_position;
            } else {
                applies = dom_tree->dominates(fact.block, at_block);
            }
            if (!applies) { continue; }
            if (fact.lhs->type() != type || fact.rhs->type() != type) {
                continue;
            }
            if (fact.lhs == q_lhs && fact.rhs == q_rhs &&
                scev_comparison_implies_op(fact.op, q_op)) {
                return true;
            }
            if (fact.lhs == q_rhs && fact.rhs == q_lhs &&
                scev_comparison_implies_op(
                    scev_swap_comparison_op(fact.op), q_op)) {
                return true;
            }
            if (!q_norm.valid) { continue; }
            auto f_norm = normalize(fact.lhs, fact.op, fact.rhs);
            if (!f_norm.valid || f_norm.var != q_norm.var) { continue; }
            if (is_unsigned) {
                auto has_lo = false;
                auto has_hi = false;
                uint64_t lo = 0u;
                uint64_t hi = u_max;
                switch (f_norm.op) {
                    case ArithmeticOp::BINARY_EQUAL:
                        has_lo = true;
                        has_hi = true;
                        lo = hi = f_norm.u_value;
                        break;
                    case ArithmeticOp::BINARY_GREATER_EQUAL:
                        has_lo = true;
                        lo = f_norm.u_value;
                        break;
                    case ArithmeticOp::BINARY_GREATER:
                        if (f_norm.u_value == u_max) { goto next_fact; }
                        has_lo = true;
                        lo = f_norm.u_value + 1u;
                        break;
                    case ArithmeticOp::BINARY_LESS_EQUAL:
                        has_hi = true;
                        hi = f_norm.u_value;
                        break;
                    case ArithmeticOp::BINARY_LESS:
                        if (f_norm.u_value == 0u) { goto next_fact; }
                        has_hi = true;
                        hi = f_norm.u_value - 1u;
                        break;
                    default:
                        goto next_fact;
                }
                {
                    auto qc = q_norm.u_value;
                    auto holds = false;
                    switch (q_norm.op) {
                        case ArithmeticOp::BINARY_LESS_EQUAL:
                            holds = has_hi && hi <= qc;
                            break;
                        case ArithmeticOp::BINARY_LESS:
                            holds = has_hi && hi < qc;
                            break;
                        case ArithmeticOp::BINARY_GREATER_EQUAL:
                            holds = has_lo && lo >= qc;
                            break;
                        case ArithmeticOp::BINARY_GREATER:
                            holds = has_lo && lo > qc;
                            break;
                        case ArithmeticOp::BINARY_EQUAL:
                            holds = has_lo && has_hi && lo == qc && hi == qc;
                            break;
                        case ArithmeticOp::BINARY_NOT_EQUAL:
                            holds = (has_lo && lo > qc) || (has_hi && hi < qc);
                            break;
                        default: break;
                    }
                    if (holds) { return true; }
                }
            } else {
                auto has_lo = false;
                auto has_hi = false;
                int64_t lo = s_min;
                int64_t hi = s_max;
                switch (f_norm.op) {
                    case ArithmeticOp::BINARY_EQUAL:
                        has_lo = true;
                        has_hi = true;
                        lo = hi = f_norm.s_value;
                        break;
                    case ArithmeticOp::BINARY_GREATER_EQUAL:
                        has_lo = true;
                        lo = f_norm.s_value;
                        break;
                    case ArithmeticOp::BINARY_GREATER:
                        if (f_norm.s_value == s_max) { goto next_fact; }
                        has_lo = true;
                        lo = f_norm.s_value + 1;
                        break;
                    case ArithmeticOp::BINARY_LESS_EQUAL:
                        has_hi = true;
                        hi = f_norm.s_value;
                        break;
                    case ArithmeticOp::BINARY_LESS:
                        if (f_norm.s_value == s_min) { goto next_fact; }
                        has_hi = true;
                        hi = f_norm.s_value - 1;
                        break;
                    default:
                        goto next_fact;
                }
                {
                    auto qc = q_norm.s_value;
                    auto holds = false;
                    switch (q_norm.op) {
                        case ArithmeticOp::BINARY_LESS_EQUAL:
                            holds = has_hi && hi <= qc;
                            break;
                        case ArithmeticOp::BINARY_LESS:
                            holds = has_hi && hi < qc;
                            break;
                        case ArithmeticOp::BINARY_GREATER_EQUAL:
                            holds = has_lo && lo >= qc;
                            break;
                        case ArithmeticOp::BINARY_GREATER:
                            holds = has_lo && lo > qc;
                            break;
                        case ArithmeticOp::BINARY_EQUAL:
                            holds = has_lo && has_hi && lo == qc && hi == qc;
                            break;
                        case ArithmeticOp::BINARY_NOT_EQUAL:
                            holds = (has_lo && lo > qc) || (has_hi && hi < qc);
                            break;
                        default: break;
                    }
                    if (holds) { return true; }
                }
            }
        next_fact:;
        }
        return false;
    }

    void compute_loop_summary(
        const LoopShape &shape,
        const DomTree *plain_dom_tree = nullptr) noexcept {
        auto *header = shape.header;
        if (header == nullptr || !header->is_terminated()) { return; }
        CountedLoopPattern pattern;
        auto found = false;
        for (auto *inst : header->instructions()) {
            if (!inst->isa<PhiInst>()) { break; }
            auto candidate = match_counted_pattern(shape, static_cast<PhiInst *>(inst));
            if (candidate.valid) {
                pattern = candidate;
                found = true;
                break;
            }
        }
        if (!found) { return; }
        LoopCountAnalysis summary;
        summary.backedge.induction_phi = pattern.induction_phi;
        summary.backedge.exit_comparison = pattern.comparison;
        summary.trip.induction_phi = pattern.induction_phi;
        summary.trip.exit_comparison = pattern.comparison;
        auto *type = pattern.induction_phi->type();
        if (is_scalar_integer_type(type)) {
            if (pattern.start_is_constant && pattern.bound_is_constant) {
                if (!pattern.latch_exit) {
                    uint64_t total = 0u;
                    if (prove_trip_count(type, pattern.start_bits, pattern.bound_bits,
                                         pattern.stride, pattern.op, total)) {
                        summary.backedge.is_known = true;
                        summary.backedge.is_constant = true;
                        summary.backedge.constant_count = total;
                        summary.trip.is_known = true;
                        summary.trip.is_constant = true;
                        summary.trip.constant_count = total;
                    }
                } else {
                    auto width = integer_type_width(type);
                    auto mask = width_mask(width);
                    uint64_t tests_taken = 0u;
                    auto ok = false;
                    if (pattern.test_uses_recurrence) {
                        if (recurrence_stays_in_range(type, pattern.start_bits,
                                                       pattern.stride, 1u)) {
                            auto stride_bits =
                                static_cast<uint64_t>(pattern.stride) & mask;
                            auto shifted = (pattern.start_bits + stride_bits) & mask;
                            if (prove_trip_count(type, shifted, pattern.bound_bits,
                                                 pattern.stride, pattern.op, tests_taken)) {
                                ok = tests_taken != std::numeric_limits<uint64_t>::max();
                            }
                        }
                    } else {
                        if (prove_trip_count(type, pattern.start_bits,
                                             pattern.bound_bits, pattern.stride,
                                             pattern.op, tests_taken)) {
                            ok = tests_taken != std::numeric_limits<uint64_t>::max() &&
                                 recurrence_stays_in_range(type, pattern.start_bits,
                                                           pattern.stride,
                                                           tests_taken + 1u);
                        }
                    }
                    if (ok) {
                        summary.backedge.is_known = true;
                        summary.backedge.is_constant = true;
                        summary.backedge.constant_count = tests_taken;
                        summary.trip.is_known = true;
                        summary.trip.is_constant = true;
                        summary.trip.constant_count = tests_taken + 1u;
                    }
                }
            } else if (!pattern.latch_exit && pattern.start_is_constant &&
                       pattern.start_bits == 0u && pattern.stride_is_constant &&
                       pattern.stride == 1 &&
                       pattern.op == CountedPredicate::LESS &&
                       !pattern.bound_is_constant) {
                auto *bound_scev = compute_invariant_scev(pattern.bound_value);
                if (bound_scev != nullptr && bound_scev->type() == type) {
                    const SCEV *count_scev = nullptr;
                    if (type->is_uint()) {
                        count_scev = bound_scev;
                    } else {
                        auto *zero = make_zero_constant(type);
                        if (zero != nullptr) {
                            // `start <= bound` makes `SMax(start, bound)` equal
                            // to `bound` (e.g. a dominating `assume(N > 0)`
                            // removes the zero-trip guard from `i = 0; i < N`).
                            auto guarded = plain_dom_tree != nullptr &&
                                           assume_proves_comparison(
                                               pattern.start_value,
                                               ArithmeticOp::BINARY_LESS_EQUAL,
                                               pattern.bound_value,
                                               pattern.comparison,
                                               plain_dom_tree);
                            if (guarded) {
                                count_scev = bound_scev;
                            } else {
                                luisa::vector<const SCEV *> operands;
                                operands.emplace_back(zero);
                                operands.emplace_back(bound_scev);
                                count_scev = simplify(
                                    make_raw_minmax(SCEV::Kind::SMAX, std::move(operands)), 0u);
                            }
                        }
                    }
                    if (count_scev != nullptr) {
                        summary.backedge.is_known = true;
                        summary.backedge.is_constant = false;
                        summary.backedge.symbolic_count = count_scev;
                        summary.trip.is_known = true;
                        summary.trip.is_constant = false;
                        summary.trip.symbolic_count = count_scev;
                    }
                }
            }
        }
        loop_counts[header] = summary;
    }

[[nodiscard]] bool collect_structured_loop_region(
    LoopInst *loop, detail::DensePointerSet<BasicBlock *> &region) noexcept {
        region.clear();
        auto *parent = loop == nullptr ? nullptr : loop->parent_block();
        auto *prepare = loop == nullptr ? nullptr : loop->prepare_block();
        auto *body = loop == nullptr ? nullptr : loop->body_block();
        auto *update = loop == nullptr ? nullptr : loop->update_block();
        auto *merge = loop == nullptr ? nullptr : loop->merge_block();
        if (parent == nullptr || prepare == nullptr || body == nullptr || update == nullptr || merge == nullptr ||
            !reachable_blocks.contains(parent) || !reachable_blocks.contains(prepare) ||
            !reachable_blocks.contains(body) || !reachable_blocks.contains(update) ||
            !reachable_blocks.contains(merge) || parent == prepare || parent == body ||
            parent == update || parent == merge || prepare == body || prepare == update ||
            prepare == merge || body == update || body == merge || update == merge ||
            !predecessors[prepare].contains(parent) || !predecessors[prepare].contains(update)) {
            return false;
        }
        luisa::vector<BasicBlock *> worklist{prepare, body, update};
        region.emplace(prepare);
        region.emplace(body);
        region.emplace(update);
        detail::DensePointerSet<BasicBlock *> processed;
        while (!worklist.empty()) {
            auto *block = worklist.back();
            worklist.pop_back();
            if (!processed.emplace(block).second) { continue; }
            if (!block->is_terminated()) { return false; }
            for (auto *use : block->terminator()->operand_uses()) {
                auto *value = use == nullptr ? nullptr : use->value();
                if (value == nullptr || !value->isa<BasicBlock>()) { continue; }
                auto *successor = static_cast<BasicBlock *>(value);
                if (!owned_blocks.contains(successor)) { return false; }
                if (successor == merge) { continue; }
                if (successor == parent) { return false; }
                if (region.emplace(successor).second) {
                    worklist.emplace_back(successor);
                }
            }
        }
        return true;
    }

    [[nodiscard]] bool collect_loop_blocks(LoopInst *loop) noexcept {
        return collect_structured_loop_region(loop, loop_blocks);
    }

    [[nodiscard]] bool analyze_loop(LoopInst *loop) noexcept {
        if (!collect_loop_blocks(loop)) { return false; }
        current_loop = loop;
        cache.clear();
        active.clear();
        cyclic.clear();
        for (auto *block : ordered_blocks) {
            if (!loop_blocks.contains(block)) { continue; }
            for (auto *inst : block->instructions()) {
                static_cast<void>(get_scev(inst));
            }
        }
        for (auto &&[value, scev] : cache) {
            if (value->isa<Instruction>()) {
                auto *inst = static_cast<Instruction *>(value);
                // An inner loop can use an outer induction variable as a
                // loop-invariant operand. In the inner context that outer Phi
                // is intentionally Unknown; publishing it would overwrite the
                // AddRec previously derived in its owning outer loop. Cache
                // dependencies locally, but publish only expressions whose
                // defining instruction belongs to this loop region.
                if (loop_blocks.contains(inst->parent_block())) {
                    results[inst] = scev;
                }
            }
        }
        current_loop = nullptr;
        return true;
    }

    void analyze_plain_loop(const NaturalLoop &loop) noexcept {
        current_natural_loop = &loop;
        loop_blocks.clear();
        if (loop.header != nullptr) { loop_blocks.emplace(loop.header); }
        for (auto *block : loop.body_blocks) { loop_blocks.emplace(block); }
        cache.clear();
        active.clear();
        cyclic.clear();
        for (auto *block : ordered_blocks) {
            if (!reachable_blocks.contains(block) || !loop_blocks.contains(block)) { continue; }
            for (auto *inst : block->instructions()) {
                static_cast<void>(get_scev(inst));
            }
        }
        for (auto &&[value, scev] : cache) {
            if (value->isa<Instruction>()) {
                auto *inst = static_cast<Instruction *>(value);
                if (loop_blocks.contains(inst->parent_block())) {
                    results[inst] = scev;
                }
            }
        }
        current_natural_loop = nullptr;
    }

    void finalize_common() noexcept {
        current_loop = nullptr;
        current_natural_loop = nullptr;
        loop_blocks.clear();
        cache.clear();
        active.clear();
        cyclic.clear();
        for (auto &&[value, scev] : results) {
            if (value != nullptr && value->isa<Instruction>()) {
                cache[value] = scev;
            }
        }
        for (auto *block : ordered_blocks) {
            if (!reachable_blocks.contains(block)) { continue; }
            for (auto *inst : block->instructions()) {
                if (!results.contains(inst)) {
                    auto *scev = get_scev(inst);
                    if (scev != nullptr) { results.emplace(inst, scev); }
                }
            }
        }
        for (auto *argument : def->arguments()) {
            if (argument != nullptr && !results.contains(argument)) {
                results.emplace(argument, make_unknown(argument));
            }
        }
        for (auto *block : ordered_blocks) {
            if (!reachable_blocks.contains(block)) { continue; }
            for (auto *inst : block->instructions()) {
                for (auto i = 0u; i < inst->operand_count(); ++i) {
                    auto *operand = inst->operand(i);
                    if (operand == nullptr || results.contains(operand)) { continue; }
                    if (operand->isa<Constant>()) {
                        results.emplace(operand, allocate<SCEVConstant>(
                                                     static_cast<Constant *>(operand)));
                    } else if (operand->isa<Argument>() ||
                               operand->isa<SpecialRegister>() ||
                               operand->isa<Undefined>()) {
                        if (value_belongs_to_function(operand)) {
                            results.emplace(operand, make_unknown(operand));
                        }
                    }
                }
            }
        }
        cache.clear();
        active.clear();
        cyclic.clear();
        loop_blocks.clear();
    }

    void run_plain_cfg() noexcept {
        auto dom = compute_dom_tree(def);
        collect_plain_assume_facts(dom);
        plain_loops = discover_natural_loops(def, dom);
        info.analyzed_loop_count = plain_loops.size();
        any_loop_blocks.clear();
        for (auto &loop : plain_loops) {
            if (loop.header != nullptr) { any_loop_blocks.emplace(loop.header); }
            for (auto *block : loop.body_blocks) {
                if (block != nullptr) { any_loop_blocks.emplace(block); }
            }
        }
        // discover_natural_loops returns inner-to-outer; analyze outer first so
        // the innermost loop publishes the final owning AddRec.
        for (auto iter = plain_loops.rbegin(); iter != plain_loops.rend(); ++iter) {
            analyze_plain_loop(*iter);
        }
        finalize_common();
        for (auto &loop : plain_loops) {
            if (loop.header == nullptr) { continue; }
            LoopShape shape;
            shape.header = loop.header;
            shape.has_unique_latch = loop.latches.size() == 1u;
            shape.latch = shape.has_unique_latch ? loop.latches.front() : nullptr;
            shape.natural = &loop;
            compute_loop_summary(shape, &dom);
        }
    }

    void run_structured_cfg() noexcept {
        luisa::vector<LoopInst *> loops;
        def->traverse_instructions([&](Instruction *inst) noexcept {
            if (inst->isa<LoopInst>()) {
                loops.emplace_back(static_cast<LoopInst *>(inst));
            }
        });
        any_loop_blocks.clear();
        for (auto *loop : loops) {
    detail::DensePointerSet<BasicBlock *> region;
    if (collect_structured_loop_region(loop, region)) {
                for (auto *block : region) { any_loop_blocks.emplace(block); }
            }
        }
        for (auto *loop : loops) {
            if (analyze_loop(loop)) {
                ++info.analyzed_loop_count;
            } else {
                ++info.rejected_loop_count;
            }
        }
        if (info.rejected_loop_count != 0u) {
            // Preserve the historical contract: rejected structured loops do
            // not publish any results for their instructions.
            return;
        }
        finalize_common();
        for (auto *loop : loops) {
            if (loop == nullptr || loop->prepare_block() == nullptr ||
                loop->update_block() == nullptr) {
                continue;
            }
    detail::DensePointerSet<BasicBlock *> region;
    if (!collect_structured_loop_region(loop, region)) { continue; }
            LoopShape shape;
            shape.header = loop->prepare_block();
            shape.latch = loop->update_block();
            shape.has_unique_latch = true;
            shape.blocks = &region;
            compute_loop_summary(shape);
        }
    }

    [[nodiscard]] SCEVInfo run(FunctionDefinition *function) noexcept {
        clear();
        if (function != nullptr && function->body_block() == nullptr &&
            function->derived_function_tag() ==
                DerivedFunctionTag::CALLABLE) {
            // A callable declaration owns no loops. Publish an empty, current
            // analysis instead of classifying the declaration as malformed.
            def = function;
            capture_snapshot();
            return info;
        }
        if (!initialize_function(function)) {
            info.invalid_function_count = 1u;
            return info;
        }
        if (contains_structured_control_flow(def)) {
            run_structured_cfg();
        } else {
            run_plain_cfg();
        }
        capture_snapshot();
        return info;
    }
};

SCEVAnalysis::SCEVAnalysis() noexcept : _impl{luisa::make_unique<Impl>()} {}
SCEVAnalysis::~SCEVAnalysis() noexcept = default;
SCEVAnalysis::SCEVAnalysis(SCEVAnalysis &&) noexcept = default;
SCEVAnalysis &SCEVAnalysis::operator=(SCEVAnalysis &&) noexcept = default;

void SCEVAnalysis::clear() noexcept {
    if (_impl != nullptr) { _impl->clear(); }
}

SCEVInfo SCEVAnalysis::analyze(FunctionDefinition *def) noexcept {
    if (_impl == nullptr) { _impl = luisa::make_unique<Impl>(); }
    return _impl->run(def);
}

const SCEV *SCEVAnalysis::get(Instruction *inst) const noexcept {
    if (_impl == nullptr || inst == nullptr || !_impl->is_current()) { return nullptr; }
    return _get_unchecked(inst);
}

const SCEV *SCEVAnalysis::get(const Value *value) const noexcept {
    if (_impl == nullptr || value == nullptr || !_impl->is_current()) { return nullptr; }
    return _get_unchecked(value);
}

const SCEV *SCEVAnalysis::_get_unchecked(Instruction *inst) const noexcept {
    return _get_unchecked(static_cast<const Value *>(inst));
}

const SCEV *SCEVAnalysis::_get_unchecked(const Value *value) const noexcept {
    if (_impl == nullptr || value == nullptr) { return nullptr; }
    auto *mutable_value = const_cast<Value *>(value);
    if (auto iter = _impl->results.find(mutable_value);
        iter != _impl->results.end()) {
        return iter->second;
    }
    if (value->isa<Constant>()) {
        if (!_impl->value_belongs_to_function(mutable_value)) { return nullptr; }
        auto *scev = _impl->allocate<SCEVConstant>(
            static_cast<Constant *>(mutable_value));
        _impl->results.emplace(mutable_value, scev);
        return scev;
    }
    if (value->isa<Argument>() || value->isa<SpecialRegister>() ||
        value->isa<Undefined>()) {
        if (_impl->value_belongs_to_function(mutable_value)) {
            auto *scev = _impl->make_unknown(mutable_value);
            _impl->results.emplace(mutable_value, scev);
            return scev;
        }
    }
    return nullptr;
}

SCEVTripCount SCEVAnalysis::get_backedge_taken_count(BasicBlock *header) const noexcept {
    if (_impl == nullptr || header == nullptr || !_impl->is_current()) { return {}; }
    auto iter = _impl->loop_counts.find(header);
    if (iter == _impl->loop_counts.end()) { return {}; }
    return iter->second.backedge;
}

SCEVTripCount SCEVAnalysis::get_trip_count(BasicBlock *header) const noexcept {
    if (_impl == nullptr || header == nullptr || !_impl->is_current()) { return {}; }
    auto iter = _impl->loop_counts.find(header);
    if (iter == _impl->loop_counts.end()) { return {}; }
    return iter->second.trip;
}

FunctionDefinition *SCEVAnalysis::function() const noexcept {
    return _impl == nullptr || _impl->lifetime_token.expired() ? nullptr : _impl->def;
}

bool SCEVAnalysis::is_current() const noexcept {
    return _impl != nullptr && _impl->is_current();
}

namespace scev_legacy_detail {

struct SCEVLegacyStorage {
    std::mutex mutex;
    detail::DensePointerMap<Function *, luisa::shared_ptr<SCEVAnalysis>> function_analyses;
    detail::DensePointerMap<Function *, luisa::vector<Instruction *>> function_values;
    detail::DensePointerMap<Instruction *, luisa::shared_ptr<SCEVAnalysis>> value_analyses;
};

[[nodiscard]] SCEVLegacyStorage &legacy_storage() noexcept {
    static SCEVLegacyStorage storage;
    return storage;
}

thread_local luisa::shared_ptr<SCEVAnalysis> legacy_query_hold;

void invalidate_locked(SCEVLegacyStorage &storage, Function *function) noexcept {
    if (auto iter = storage.function_values.find(function); iter != storage.function_values.end()) {
        for (auto *inst : iter->second) { storage.value_analyses.erase(inst); }
        storage.function_values.erase(iter);
    }
    storage.function_analyses.erase(function);
}

}// namespace scev_legacy_detail

using namespace scev_legacy_detail;

namespace detail {

void scev_register_function(Function *function) noexcept {
    static_cast<void>(function);
    static_cast<void>(legacy_storage());
}

void scev_invalidate_function(Function *function) noexcept {
    if (function == nullptr) { return; }
    auto &storage = legacy_storage();
    {
        std::lock_guard lock{storage.mutex};
        invalidate_locked(storage, function);
    }
    if (legacy_query_hold != nullptr && legacy_query_hold->function() == function) {
        legacy_query_hold.reset();
    }
}

}// namespace detail

SCEVInfo scev_pass_run_on_function(FunctionDefinition *def) noexcept {
    auto analysis = luisa::make_shared<SCEVAnalysis>();
    auto info = analysis->analyze(def);
    if (def == nullptr) { return info; }
    auto &storage = legacy_storage();
    {
        std::lock_guard lock{storage.mutex};
        invalidate_locked(storage, def);
        auto &values = storage.function_values[def];
        for (auto *block : def->basic_blocks()) {
            for (auto *inst : block->instructions()) {
                if (analysis->_get_unchecked(inst) != nullptr) {
                    storage.value_analyses.emplace(inst, analysis);
                    values.emplace_back(inst);
                }
            }
        }
        storage.function_analyses.emplace(def, analysis);
    }
    legacy_query_hold = std::move(analysis);
    return info;
}

SCEVInfo scev_pass_run_on_module(Module *module, PassReport *report) noexcept {
    SCEVInfo info;
    if (module == nullptr) {
        info.invalid_function_count = 1u;
    } else {
        for (auto *function : module->function_list()) {
            if (auto *def = function->definition()) {
                auto function_info = scev_pass_run_on_function(def);
                info.analyzed_loop_count += function_info.analyzed_loop_count;
                info.rejected_loop_count += function_info.rejected_loop_count;
                info.invalid_function_count += function_info.invalid_function_count;
            }
        }
    }
    if (report != nullptr) {
        report->set("analyzed_loop", info.analyzed_loop_count);
        report->set("rejected_loop", info.rejected_loop_count);
        report->set("invalid_function", info.invalid_function_count);
    }
    return info;
}

const SCEV *scev_get_for_value(Instruction *inst) noexcept {
    if (inst == nullptr) { return nullptr; }
    auto &storage = legacy_storage();
    luisa::shared_ptr<SCEVAnalysis> analysis;
    {
        std::lock_guard lock{storage.mutex};
        if (auto iter = storage.value_analyses.find(inst); iter != storage.value_analyses.end()) {
            analysis = iter->second;
        }
    }
    legacy_query_hold = std::move(analysis);
    if (legacy_query_hold == nullptr) { return nullptr; }
    if (!legacy_query_hold->is_current()) {
        auto *function = legacy_query_hold->function();
        detail::scev_invalidate_function(function);
        return nullptr;
    }
    return legacy_query_hold->_get_unchecked(inst);
}

}// namespace luisa::compute::xir
