#include <luisa/xir/passes/ipsccp.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/function_attrs.h>

#include <luisa/ast/type.h>
#include <luisa/core/stl/hash.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/module.h>
#include <luisa/xir/undefined.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/metadata/signature_constraint.h>

#include <cmath>
#include <cstring>
#include <utility>

#include "helpers.h"

namespace luisa::compute::xir {

namespace ipsccp_detail {

enum class LatticeState : uint8_t {
    TOP,
    CONSTANT,
    OVERDEFINED,
};

[[nodiscard]] static bool constants_equal(const Constant *a, const Constant *b) noexcept {
    if (a == b) { return true; }
    if (a == nullptr || b == nullptr) { return false; }
    auto *type = a->type();
    if (type == nullptr || type != b->type()) { return false; }
    auto size = type->size();
    if (size == 0u) { return true; }
    auto *lhs = a->data();
    auto *rhs = b->data();
    if (lhs == nullptr || rhs == nullptr) { return false; }
    return std::memcmp(lhs, rhs, size) == 0;
}

struct LatticeValue {
    LatticeState state{LatticeState::TOP};
    Constant *constant{nullptr};

    [[nodiscard]] bool is_top() const noexcept { return state == LatticeState::TOP; }
    [[nodiscard]] bool is_constant() const noexcept { return state == LatticeState::CONSTANT; }
    [[nodiscard]] bool is_overdefined() const noexcept { return state == LatticeState::OVERDEFINED; }

    [[nodiscard]] static LatticeValue make_top() noexcept { return {LatticeState::TOP, nullptr}; }
    [[nodiscard]] static LatticeValue make_overdefined() noexcept { return {LatticeState::OVERDEFINED, nullptr}; }
    [[nodiscard]] static LatticeValue make_constant(Constant *c) noexcept { return {LatticeState::CONSTANT, c}; }

    [[nodiscard]] LatticeValue meet(const LatticeValue &other) const noexcept {
        if (is_top()) { return other; }
        if (other.is_top()) { return *this; }
        if (is_overdefined() || other.is_overdefined()) {
            return make_overdefined();
        }
        if (constants_equal(constant, other.constant)) { return *this; }
        return make_overdefined();
    }
};

[[nodiscard]] static bool same_lattice(const LatticeValue &a, const LatticeValue &b) noexcept {
    if (a.state != b.state) { return false; }
    if (!a.is_constant()) { return true; }
    return constants_equal(a.constant, b.constant);
}

struct EdgeHash {
    [[nodiscard]] uint64_t operator()(const std::pair<BasicBlock *, BasicBlock *> &e) const noexcept {
        return luisa::hash_combine({
            luisa::hash_value(reinterpret_cast<uint64_t>(e.first)),
            luisa::hash_value(reinterpret_cast<uint64_t>(e.second)),
        });
    }
};

struct EdgeEqual {
    [[nodiscard]] bool operator()(const std::pair<BasicBlock *, BasicBlock *> &a,
                                  const std::pair<BasicBlock *, BasicBlock *> &b) const noexcept {
        return a.first == b.first && a.second == b.second;
    }
};

[[nodiscard]] static luisa::optional<
    IndexedBranchTerminatorInstruction::case_value_type>
decode_indexed_branch_constant(const Constant *constant) noexcept {
    if (constant == nullptr || constant->type() == nullptr) {
        return luisa::nullopt;
    }
    switch (constant->type()->tag()) {
        case Type::Tag::BOOL: return constant->as<bool>();
        case Type::Tag::INT8:
            return luisa::bit_cast<uint8_t>(constant->as<int8_t>());
        case Type::Tag::UINT8: return constant->as<uint8_t>();
        case Type::Tag::INT16:
            return luisa::bit_cast<uint16_t>(constant->as<int16_t>());
        case Type::Tag::UINT16: return constant->as<uint16_t>();
        case Type::Tag::INT32:
            return luisa::bit_cast<uint32_t>(constant->as<int32_t>());
        case Type::Tag::UINT32: return constant->as<uint32_t>();
        case Type::Tag::INT64:
            return luisa::bit_cast<uint64_t>(constant->as<int64_t>());
        case Type::Tag::UINT64: return constant->as<uint64_t>();
        default: return luisa::nullopt;
    }
}

[[nodiscard]] static bool is_scalar_comparison(ArithmeticOp op) noexcept {
    switch (op) {
        case ArithmeticOp::BINARY_LESS:
        case ArithmeticOp::BINARY_GREATER:
        case ArithmeticOp::BINARY_LESS_EQUAL:
        case ArithmeticOp::BINARY_GREATER_EQUAL:
        case ArithmeticOp::BINARY_EQUAL:
        case ArithmeticOp::BINARY_NOT_EQUAL:
            return true;
        default:
            return false;
    }
}

[[nodiscard]] static Constant *try_fold_scalar_comparison_for_ipsccp(
    Module *module, ArithmeticOp op, const Type *type,
    luisa::span<Constant *const> operands) noexcept {
    if (module == nullptr || type == nullptr ||
        type->tag() != Type::Tag::BOOL ||
        operands.size() < 2u || operands[0] == nullptr ||
        operands[1] == nullptr) {
        return nullptr;
    }
    auto operand_type = operands[0]->type();
    if (operand_type == nullptr || operands[1]->type() != operand_type) {
        return nullptr;
    }
    auto compare = [op](auto a, auto b) noexcept -> bool {
        switch (op) {
            case ArithmeticOp::BINARY_LESS: return a < b;
            case ArithmeticOp::BINARY_GREATER: return a > b;
            case ArithmeticOp::BINARY_LESS_EQUAL: return a <= b;
            case ArithmeticOp::BINARY_GREATER_EQUAL: return a >= b;
            case ArithmeticOp::BINARY_EQUAL: return a == b;
            case ArithmeticOp::BINARY_NOT_EQUAL: return a != b;
            default: return false;
        }
    };
    bool result = false;
    switch (operand_type->tag()) {
        case Type::Tag::BOOL:
            result = compare(operands[0]->as<bool>(), operands[1]->as<bool>());
            break;
        case Type::Tag::INT8:
            result = compare(operands[0]->as<int8_t>(), operands[1]->as<int8_t>());
            break;
        case Type::Tag::UINT8:
            result = compare(operands[0]->as<uint8_t>(), operands[1]->as<uint8_t>());
            break;
        case Type::Tag::INT16:
            result = compare(operands[0]->as<int16_t>(), operands[1]->as<int16_t>());
            break;
        case Type::Tag::UINT16:
            result = compare(operands[0]->as<uint16_t>(), operands[1]->as<uint16_t>());
            break;
        case Type::Tag::INT32:
            result = compare(operands[0]->as<int32_t>(), operands[1]->as<int32_t>());
            break;
        case Type::Tag::UINT32:
            result = compare(operands[0]->as<uint32_t>(), operands[1]->as<uint32_t>());
            break;
        case Type::Tag::INT64:
            result = compare(operands[0]->as<int64_t>(), operands[1]->as<int64_t>());
            break;
        case Type::Tag::UINT64:
            result = compare(operands[0]->as<uint64_t>(), operands[1]->as<uint64_t>());
            break;
        default:
            return nullptr;
    }
    return module->create_constant(type, &result);
}

// Mirrors the SCCP constant folder: pure scalar arithmetic and exact integer
// comparisons fold on the host; target-dependent or aggregate operations stay
// overdefined.
[[nodiscard]] static Constant *try_fold_arithmetic_for_ipsccp(
    Module *module, ArithmeticOp op, const Type *type,
    luisa::span<Constant *const> operands) noexcept {
    if (type == nullptr || operands.empty()) { return nullptr; }
    switch (op) {
        case ArithmeticOp::AGGREGATE:
        case ArithmeticOp::SHUFFLE:
        case ArithmeticOp::INSERT:
        case ArithmeticOp::EXTRACT:
        case ArithmeticOp::ALL:
        case ArithmeticOp::ANY:
        case ArithmeticOp::REDUCE_SUM:
        case ArithmeticOp::REDUCE_PRODUCT:
        case ArithmeticOp::REDUCE_MIN:
        case ArithmeticOp::REDUCE_MAX:
        case ArithmeticOp::OUTER_PRODUCT:
        case ArithmeticOp::MATRIX_COMP_NEG:
        case ArithmeticOp::MATRIX_COMP_ADD:
        case ArithmeticOp::MATRIX_COMP_SUB:
        case ArithmeticOp::MATRIX_COMP_MUL:
        case ArithmeticOp::MATRIX_COMP_DIV:
        case ArithmeticOp::MATRIX_LINALG_MUL:
        case ArithmeticOp::MATRIX_DETERMINANT:
        case ArithmeticOp::MATRIX_TRANSPOSE:
        case ArithmeticOp::MATRIX_INVERSE:
        case ArithmeticOp::CROSS:
        case ArithmeticOp::DOT:
        case ArithmeticOp::DOT2ADD:
        case ArithmeticOp::DOT4X8:
        case ArithmeticOp::DOT4X8_U:
        case ArithmeticOp::DOT4X8_SU:
        // Cyclic trig: target-dependent semantics (native 2pi form or the
        // never fold them with host numerics.
          case ArithmeticOp::SIN_2PI:
          case ArithmeticOp::COS_2PI:
          case ArithmeticOp::SINCOS_2PI:
          case ArithmeticOp::EXPECT:
          case ArithmeticOp::LENGTH:
          case ArithmeticOp::LENGTH_SQUARED:
          case ArithmeticOp::NORMALIZE:
          case ArithmeticOp::FACEFORWARD:
          case ArithmeticOp::REFLECT:
          case ArithmeticOp::SELECT:
              return nullptr;
          default:
              break;
      }

      if (is_scalar_comparison(op)) {
          return try_fold_scalar_comparison_for_ipsccp(module, op, type, operands);
    }

    if (!type->is_scalar()) { return nullptr; }

    auto size = type->size();
    luisa::vector<std::byte> result_data(size);
    std::memset(result_data.data(), 0, size);

    auto get_data = [&](size_t i) -> const void * {
        return i < operands.size() ? operands[i]->data() : nullptr;
    };

    auto ok = op == ArithmeticOp::POW_INT && operands.size() > 1u ?
                  eval_pow_int_op(
                      type, operands[1]->type(), result_data.data(),
                      get_data(0), get_data(1)) :
                  eval_scalar_op(type, op, result_data.data(),
                                 get_data(0),
                                 operands.size() > 1u ?
                                     operands[1u]->type() :
                                     nullptr,
                                 get_data(1), get_data(2));
    if (!ok) { return nullptr; }
    return module->create_constant(type, result_data.data());
}

// ---------------------------------------------------------------------------
// Cast constant evaluation for SCCP. Only host-exact conversions are folded:
// same-type identity casts, same-size bitwise casts between scalar/vector
// values, and static numeric casts between bool/integer/float32/float64 whose
// result is finite and normal. Half/bfloat16/float8/quantized values and
// out-of-range float-to-integer conversions stay overdefined.
// ---------------------------------------------------------------------------

struct ScalarNumber {
    enum class Kind : uint8_t {
        UNKNOWN,
        BOOL,
        INT,
        UINT,
        FLOAT,
    };
    Kind kind{Kind::UNKNOWN};
    bool b{false};
    int64_t i{0};
    uint64_t u{0};
    double f{0.0};
};

[[nodiscard]] static ScalarNumber decode_scalar_number(const Type *type, const void *data) noexcept {
    ScalarNumber result;
    if (type == nullptr || data == nullptr) { return result; }
    switch (type->tag()) {
        case Type::Tag::BOOL: {
            bool v = false;
            std::memcpy(&v, data, sizeof(v));
            result.kind = ScalarNumber::Kind::BOOL;
            result.b = v;
            break;
        }
        case Type::Tag::INT8: {
            int8_t v = 0;
            std::memcpy(&v, data, sizeof(v));
            result.kind = ScalarNumber::Kind::INT;
            result.i = v;
            break;
        }
        case Type::Tag::INT16: {
            int16_t v = 0;
            std::memcpy(&v, data, sizeof(v));
            result.kind = ScalarNumber::Kind::INT;
            result.i = v;
            break;
        }
        case Type::Tag::INT32: {
            int32_t v = 0;
            std::memcpy(&v, data, sizeof(v));
            result.kind = ScalarNumber::Kind::INT;
            result.i = v;
            break;
        }
        case Type::Tag::INT64: {
            int64_t v = 0;
            std::memcpy(&v, data, sizeof(v));
            result.kind = ScalarNumber::Kind::INT;
            result.i = v;
            break;
        }
        case Type::Tag::UINT8: {
            uint8_t v = 0;
            std::memcpy(&v, data, sizeof(v));
            result.kind = ScalarNumber::Kind::UINT;
            result.u = v;
            break;
        }
        case Type::Tag::UINT16: {
            uint16_t v = 0;
            std::memcpy(&v, data, sizeof(v));
            result.kind = ScalarNumber::Kind::UINT;
            result.u = v;
            break;
        }
        case Type::Tag::UINT32: {
            uint32_t v = 0;
            std::memcpy(&v, data, sizeof(v));
            result.kind = ScalarNumber::Kind::UINT;
            result.u = v;
            break;
        }
        case Type::Tag::UINT64: {
            uint64_t v = 0;
            std::memcpy(&v, data, sizeof(v));
            result.kind = ScalarNumber::Kind::UINT;
            result.u = v;
            break;
        }
        case Type::Tag::FLOAT32: {
            float v = 0.0f;
            std::memcpy(&v, data, sizeof(v));
            result.kind = ScalarNumber::Kind::FLOAT;
            result.f = v;
            break;
        }
        case Type::Tag::FLOAT64: {
            double v = 0.0;
            std::memcpy(&v, data, sizeof(v));
            result.kind = ScalarNumber::Kind::FLOAT;
            result.f = v;
            break;
        }
        default:
            break;
    }
    return result;
}

[[nodiscard]] static bool encode_scalar_number(const Type *type, const ScalarNumber &value,
                                               void *data) noexcept {
    if (type == nullptr || data == nullptr || value.kind == ScalarNumber::Kind::UNKNOWN) {
        return false;
    }
    switch (type->tag()) {
        case Type::Tag::BOOL: {
            bool v = false;
            switch (value.kind) {
                case ScalarNumber::Kind::BOOL: v = value.b; break;
                case ScalarNumber::Kind::INT: v = value.i != 0; break;
                case ScalarNumber::Kind::UINT: v = value.u != 0u; break;
                case ScalarNumber::Kind::FLOAT:
                    if (std::isnan(value.f)) { return false; }
                    v = value.f != 0.0;
                    break;
                default: return false;
            }
            std::memcpy(data, &v, sizeof(v));
            return true;
        }
        case Type::Tag::INT8:
        case Type::Tag::INT16:
        case Type::Tag::INT32: {
            double lo = -2147483648.0;
            double hi = 2147483647.0;
            if (type->tag() == Type::Tag::INT8) {
                lo = -128.0;
                hi = 127.0;
            } else if (type->tag() == Type::Tag::INT16) {
                lo = -32768.0;
                hi = 32767.0;
            }
            int64_t v = 0;
            switch (value.kind) {
                case ScalarNumber::Kind::BOOL: v = value.b ? 1 : 0; break;
                case ScalarNumber::Kind::INT: v = value.i; break;
                case ScalarNumber::Kind::UINT: v = static_cast<int64_t>(value.u); break;
                case ScalarNumber::Kind::FLOAT: {
                    if (!std::isfinite(value.f)) { return false; }
                    auto truncated = std::trunc(value.f);
                    if (truncated < lo || truncated > hi) { return false; }
                    v = static_cast<int64_t>(truncated);
                    break;
                }
                default: return false;
            }
            if (type->tag() == Type::Tag::INT8) {
                auto bits = static_cast<uint8_t>(static_cast<uint64_t>(v));
                int8_t out = 0;
                std::memcpy(&out, &bits, sizeof(out));
                std::memcpy(data, &out, sizeof(out));
            } else if (type->tag() == Type::Tag::INT16) {
                auto bits = static_cast<uint16_t>(static_cast<uint64_t>(v));
                int16_t out = 0;
                std::memcpy(&out, &bits, sizeof(out));
                std::memcpy(data, &out, sizeof(out));
            } else {
                auto bits = static_cast<uint32_t>(static_cast<uint64_t>(v));
                int32_t out = 0;
                std::memcpy(&out, &bits, sizeof(out));
                std::memcpy(data, &out, sizeof(out));
            }
            return true;
        }
        case Type::Tag::INT64: {
            uint64_t bits = 0u;
            switch (value.kind) {
                case ScalarNumber::Kind::BOOL: bits = value.b ? 1u : 0u; break;
                case ScalarNumber::Kind::INT: bits = static_cast<uint64_t>(value.i); break;
                case ScalarNumber::Kind::UINT: bits = value.u; break;
                default: return false;
            }
            auto out = static_cast<int64_t>(bits);
            std::memcpy(data, &out, sizeof(out));
            return true;
        }
        case Type::Tag::UINT8:
        case Type::Tag::UINT16:
        case Type::Tag::UINT32: {
            double hi = 4294967295.0;
            if (type->tag() == Type::Tag::UINT8) {
                hi = 255.0;
            } else if (type->tag() == Type::Tag::UINT16) {
                hi = 65535.0;
            }
            uint64_t v = 0u;
            switch (value.kind) {
                case ScalarNumber::Kind::BOOL: v = value.b ? 1u : 0u; break;
                case ScalarNumber::Kind::INT: v = static_cast<uint64_t>(value.i); break;
                case ScalarNumber::Kind::UINT: v = value.u; break;
                case ScalarNumber::Kind::FLOAT: {
                    if (!std::isfinite(value.f)) { return false; }
                    auto truncated = std::trunc(value.f);
                    if (truncated < 0.0 || truncated > hi) { return false; }
                    v = static_cast<uint64_t>(truncated);
                    break;
                }
                default: return false;
            }
            if (type->tag() == Type::Tag::UINT8) {
                auto out = static_cast<uint8_t>(v);
                std::memcpy(data, &out, sizeof(out));
            } else if (type->tag() == Type::Tag::UINT16) {
                auto out = static_cast<uint16_t>(v);
                std::memcpy(data, &out, sizeof(out));
            } else {
                auto out = static_cast<uint32_t>(v);
                std::memcpy(data, &out, sizeof(out));
            }
            return true;
        }
        case Type::Tag::UINT64: {
            uint64_t v = 0u;
            switch (value.kind) {
                case ScalarNumber::Kind::BOOL: v = value.b ? 1u : 0u; break;
                case ScalarNumber::Kind::INT: v = static_cast<uint64_t>(value.i); break;
                case ScalarNumber::Kind::UINT: v = value.u; break;
                default: return false;
            }
            std::memcpy(data, &v, sizeof(v));
            return true;
        }
        case Type::Tag::FLOAT32: {
            double d = 0.0;
            switch (value.kind) {
                case ScalarNumber::Kind::BOOL: d = value.b ? 1.0 : 0.0; break;
                case ScalarNumber::Kind::INT: d = static_cast<double>(value.i); break;
                case ScalarNumber::Kind::UINT: d = static_cast<double>(value.u); break;
                case ScalarNumber::Kind::FLOAT: d = value.f; break;
                default: return false;
            }
            auto out = static_cast<float>(d);
            if (!std::isfinite(out) || std::fpclassify(out) == FP_SUBNORMAL) {
                return false;
            }
            std::memcpy(data, &out, sizeof(out));
            return true;
        }
        case Type::Tag::FLOAT64: {
            double d = 0.0;
            switch (value.kind) {
                case ScalarNumber::Kind::BOOL: d = value.b ? 1.0 : 0.0; break;
                case ScalarNumber::Kind::INT: d = static_cast<double>(value.i); break;
                case ScalarNumber::Kind::UINT: d = static_cast<double>(value.u); break;
                case ScalarNumber::Kind::FLOAT: d = value.f; break;
                default: return false;
            }
            if (!std::isfinite(d) || std::fpclassify(d) == FP_SUBNORMAL) {
                return false;
            }
            std::memcpy(data, &d, sizeof(d));
            return true;
        }
        default:
            return false;
    }
}

[[nodiscard]] static Constant *try_fold_cast_for_ipsccp(
    Module *module, CastOp op, const Type *dst_type, const Constant *source) noexcept {
    if (module == nullptr || dst_type == nullptr || source == nullptr) {
        return nullptr;
    }
    auto *src_type = source->type();
    if (src_type == nullptr) { return nullptr; }
    if (src_type == dst_type) {
        return const_cast<Constant *>(source);
    }
    if (op == CastOp::BITWISE_CAST) {
        if (src_type->size() != dst_type->size()) { return nullptr; }
        if ((!src_type->is_scalar() && !src_type->is_vector()) ||
            (!dst_type->is_scalar() && !dst_type->is_vector())) {
            return nullptr;
        }
        if (dst_type->size() == 0u) { return nullptr; }
        auto *data = source->data();
        if (data == nullptr) { return nullptr; }
        return module->create_constant(dst_type, data);
    }
    if (op != CastOp::STATIC_CAST) { return nullptr; }
    if (src_type->is_scalar() && dst_type->is_scalar()) {
        auto number = decode_scalar_number(src_type, source->data());
        if (number.kind == ScalarNumber::Kind::UNKNOWN) { return nullptr; }
        luisa::vector<std::byte> result(dst_type->size());
        if (!encode_scalar_number(dst_type, number, result.data())) {
            return nullptr;
        }
        return module->create_constant(dst_type, result.data());
    }
    if (src_type->is_vector() && dst_type->is_vector() &&
        src_type->dimension() == dst_type->dimension() &&
        src_type->element() != nullptr && dst_type->element() != nullptr) {
        auto *src_element = src_type->element();
        auto *dst_element = dst_type->element();
        auto dimension = src_type->dimension();
        auto src_stride = src_element->size();
        auto dst_stride = dst_element->size();
        auto *src_data = static_cast<const std::byte *>(source->data());
        if (src_data == nullptr || src_stride == 0u || dst_stride == 0u) {
            return nullptr;
        }
        luisa::vector<std::byte> result(dst_type->size());
        std::memset(result.data(), 0, result.size());
        for (uint32_t i = 0u; i < dimension; ++i) {
            auto number = decode_scalar_number(src_element, src_data + i * src_stride);
            if (number.kind == ScalarNumber::Kind::UNKNOWN) { return nullptr; }
            if (!encode_scalar_number(dst_element, number,
                                      result.data() + i * dst_stride)) {
                return nullptr;
            }
        }
        return module->create_constant(dst_type, result.data());
    }
    return nullptr;
}

struct IPSCCPSolver {

    Module *module{nullptr};
    luisa::unordered_map<Value *, LatticeValue> value_lattice;
    luisa::unordered_set<BasicBlock *> executable_blocks;
    luisa::unordered_set<std::pair<BasicBlock *, BasicBlock *>, EdgeHash, EdgeEqual> executable_edges;
    luisa::vector<Instruction *> ssa_worklist;
    luisa::vector<BasicBlock *> cfg_worklist;
    // Plain-CFG, coroutine-free definitions that this run may analyze and rewrite.
    luisa::unordered_set<FunctionDefinition *> analyzable;
    // Callables whose every use is a direct call site with matching arity and an
    // analyzable caller. Only these receive call-site argument lattices.
    luisa::unordered_set<FunctionDefinition *> closed_callables;
    // Meet of all reachable return values per definition. Absent means TOP.
    luisa::unordered_map<FunctionDefinition *, LatticeValue> return_lattice;

    [[nodiscard]] static FunctionDefinition *definition_of(Function *function) noexcept {
        return function == nullptr ? nullptr : function->definition();
    }

    void mark_edge_executable(BasicBlock *from, BasicBlock *to) noexcept {
        if (from == nullptr || to == nullptr) { return; }
        if (executable_edges.emplace(from, to).second) {
            if (executable_blocks.emplace(to).second) {
                cfg_worklist.push_back(to);
            } else {
                for (auto *inst : to->instructions()) {
                    if (inst->isa<PhiInst>()) {
                        ssa_worklist.push_back(inst);
                    }
                }
            }
        }
    }

    void mark_block_executable(BasicBlock *block) noexcept {
        if (block == nullptr) { return; }
        if (executable_blocks.emplace(block).second) {
            cfg_worklist.push_back(block);
        }
    }

    [[nodiscard]] bool is_edge_executable(BasicBlock *from, BasicBlock *to) const noexcept {
        return executable_edges.contains({from, to});
    }

    void mark_all_successors_executable(BasicBlock *block) noexcept {
        if (block == nullptr || !block->is_terminated()) { return; }
        block->traverse_successors(true, [&](BasicBlock *successor) noexcept {
            mark_edge_executable(block, successor);
        });
    }

    [[nodiscard]] LatticeValue get_lattice(Value *v) noexcept {
        if (v == nullptr) { return LatticeValue::make_overdefined(); }
        switch (v->derived_value_tag()) {
            case DerivedValueTag::CONSTANT:
                return LatticeValue::make_constant(static_cast<Constant *>(v));
            case DerivedValueTag::UNDEFINED:
                return LatticeValue::make_overdefined();
            case DerivedValueTag::ARGUMENT: {
                auto *argument = static_cast<Argument *>(v);
                if (!argument->is_value() || argument->type() == nullptr) {
                    return LatticeValue::make_overdefined();
                }
                if (auto iter = value_lattice.find(v); iter != value_lattice.end()) {
                    return iter->second;
                }
                auto *def = definition_of(argument->parent_function());
                if (def != nullptr && closed_callables.contains(def)) {
                    return LatticeValue::make_top();
                }
                return LatticeValue::make_overdefined();
            }
            case DerivedValueTag::SPECIAL_REGISTER:
            case DerivedValueTag::FUNCTION:
            case DerivedValueTag::BASIC_BLOCK:
                return LatticeValue::make_overdefined();
            default:
                break;
        }
        if (auto it = value_lattice.find(v); it != value_lattice.end()) {
            return it->second;
        }
        return LatticeValue::make_top();
    }

    bool update_lattice(Value *v, LatticeValue new_val) noexcept {
        auto &current = value_lattice[v];
        auto merged = current.meet(new_val);
        if (!same_lattice(current, merged)) {
            current = merged;
            return true;
        }
        return false;
    }

    void enqueue_users(Value *v) noexcept {
        if (v == nullptr) { return; }
        for (auto &&use : v->use_list()) {
            auto *user = use->user();
            if (user == nullptr || !user->isa<Instruction>()) { continue; }
            auto *user_inst = static_cast<Instruction *>(user);
            if (executable_blocks.contains(user_inst->parent_block())) {
                ssa_worklist.push_back(user_inst);
            }
        }
    }

    void visit_phi(PhiInst *phi) noexcept {
        auto result = LatticeValue::make_top();
        for (size_t i = 0u; i < phi->incoming_count(); ++i) {
            auto inc = phi->incoming(i);
            if (!is_edge_executable(inc.block, phi->parent_block())) { continue; }
            auto val = get_lattice(inc.value);
            result = result.meet(val);
            if (result.is_overdefined()) { break; }
        }
        if (update_lattice(phi, result)) {
            enqueue_users(phi);
        }
    }

      void visit_arithmetic(ArithmeticInst *inst) noexcept {
          if (inst->op() == ArithmeticOp::EXPECT) {
              // EXPECT is a pure copy of operand(0); propagate that lattice only,
              // never the expected value in operand(1).
              auto result = inst->operand_count() >= 1u ?
                                get_lattice(inst->operand(0u)) :
                                LatticeValue::make_overdefined();
              if (result.is_constant() &&
                  (result.constant == nullptr ||
                   inst->type() == nullptr ||
                   result.constant->type() != inst->type())) {
                  result = LatticeValue::make_overdefined();
              }
              if (update_lattice(inst, result)) {
                  enqueue_users(inst);
              }
              return;
          }
          if (inst->op() == ArithmeticOp::SELECT) {
            LatticeValue result = LatticeValue::make_top();
            if (inst->operand_count() != 3u) {
                result = LatticeValue::make_overdefined();
            } else {
                auto false_lat = get_lattice(inst->operand(0));
                auto true_lat = get_lattice(inst->operand(1));
                auto cond_lat = get_lattice(inst->operand(2));
                if (cond_lat.is_constant()) {
                    if (cond_lat.constant != nullptr &&
                        cond_lat.constant->type() != nullptr &&
                        cond_lat.constant->type()->is_bool()) {
                        result = cond_lat.constant->as<bool>() ? true_lat : false_lat;
                    } else {
                        result = LatticeValue::make_overdefined();
                    }
                } else {
                    // Unknown or top condition: the result is the meet of both arms
                    // (overdefined if either arm is overdefined or arms disagree;
                    // constant if both arms yield the exact same constant).
                    result = false_lat.meet(true_lat);
                }
            }
            if (result.is_constant() &&
                (result.constant == nullptr ||
                 inst->type() == nullptr ||
                 result.constant->type() != inst->type())) {
                result = LatticeValue::make_overdefined();
            }
            if (update_lattice(inst, result)) {
                enqueue_users(inst);
            }
            return;
        }

        luisa::vector<Constant *> const_operands;
        bool all_const = true;
        bool any_overdefined = false;
        for (size_t i = 0u; i < inst->operand_count(); ++i) {
            auto lat = get_lattice(inst->operand(i));
            if (lat.is_overdefined()) {
                any_overdefined = true;
            } else if (lat.is_top()) {
                all_const = false;
            } else {
                const_operands.push_back(lat.constant);
            }
        }

        LatticeValue result;
        if (any_overdefined) {
            result = LatticeValue::make_overdefined();
        } else if (!all_const) {
            result = LatticeValue::make_top();
        } else {
            auto folded = try_fold_arithmetic_for_ipsccp(
                module, inst->op(), inst->type(),
                luisa::span<Constant *const>{const_operands.data(), const_operands.size()});
            result = folded != nullptr ?
                         LatticeValue::make_constant(folded) :
                         LatticeValue::make_overdefined();
        }
        if (result.is_constant() &&
            (result.constant == nullptr ||
             inst->type() == nullptr ||
             result.constant->type() != inst->type())) {
            result = LatticeValue::make_overdefined();
        }
        if (update_lattice(inst, result)) {
            enqueue_users(inst);
        }
    }

    void visit_cast(CastInst *inst) noexcept {
        LatticeValue result;
        auto value_lat = get_lattice(inst->value());
        if (value_lat.is_overdefined()) {
            result = LatticeValue::make_overdefined();
        } else if (value_lat.is_top()) {
            result = LatticeValue::make_top();
        } else {
            auto folded = try_fold_cast_for_ipsccp(
                module, inst->op(), inst->type(), value_lat.constant);
            result = folded != nullptr ?
                         LatticeValue::make_constant(folded) :
                         LatticeValue::make_overdefined();
        }
        if (result.is_constant() &&
            (result.constant == nullptr ||
             inst->type() == nullptr ||
             result.constant->type() != inst->type())) {
            result = LatticeValue::make_overdefined();
        }
        if (update_lattice(inst, result)) {
            enqueue_users(inst);
        }
    }

    void visit_call(CallInst *call) noexcept {
        auto *callee = definition_of(call->callee());
        if (callee == nullptr || callee->body_block() == nullptr ||
            !analyzable.contains(callee)) {
            // External, bodyless, structured-CFG, or coroutine callee: the
            // result is unknown and nothing is propagated into its body.
            if (call->type() != nullptr &&
                update_lattice(call, LatticeValue::make_overdefined())) {
                enqueue_users(call);
            }
            return;
        }
        mark_block_executable(callee->body_block());
        if (closed_callables.contains(callee)) {
            size_t index = 0u;
            for (auto *argument : callee->arguments()) {
                if (index >= call->argument_count()) { break; }
                if (argument->is_value() && argument->type() != nullptr &&
                    update_lattice(argument, get_lattice(call->argument(index)))) {
                    enqueue_users(argument);
                }
                ++index;
            }
        }
        if (call->type() != nullptr) {
            auto iter = return_lattice.find(callee);
            auto result = iter != return_lattice.end() ?
                              iter->second :
                              LatticeValue::make_top();
            if (result.is_constant() &&
                (result.constant == nullptr ||
                 result.constant->type() != call->type())) {
                result = LatticeValue::make_overdefined();
            }
            if (update_lattice(call, result)) {
                enqueue_users(call);
            }
        }
    }

    void visit_return(ReturnInst *ret) noexcept {
        auto *block = ret->parent_block();
        if (block == nullptr) { return; }
        auto *def = definition_of(block->parent_function());
        if (def == nullptr || def->type() == nullptr ||
            !analyzable.contains(def)) {
            return;
        }
        auto *value = ret->return_value();
        auto value_lat = value != nullptr ?
                             get_lattice(value) :
                             LatticeValue::make_overdefined();
        auto &slot = return_lattice[def];
        auto merged = slot.meet(value_lat);
        if (same_lattice(slot, merged)) { return; }
        slot = merged;
        for (auto &&use : def->use_list()) {
            auto *user = use->user();
            if (user == nullptr || !user->isa<CallInst>()) { continue; }
            auto *call = static_cast<CallInst *>(user);
            if (call->callee() != def ||
                use != call->operand_use(CallInst::operand_index_callee)) {
                continue;
            }
            if (executable_blocks.contains(call->parent_block())) {
                ssa_worklist.push_back(call);
            }
        }
    }

    void visit_terminator(Instruction *term) noexcept {
        auto *block = term->parent_block();
        switch (term->derived_instruction_tag()) {
            case DerivedInstructionTag::BRANCH: {
                auto *br = static_cast<BranchInst *>(term);
                if (auto *target = br->target_block()) {
                    mark_edge_executable(block, target);
                }
                break;
            }
            case DerivedInstructionTag::CONDITIONAL_BRANCH: {
                auto *cond_br = static_cast<ConditionalBranchTerminatorInstruction *>(term);
                auto cond_lat = get_lattice(cond_br->condition());
                if (cond_lat.is_constant() && cond_lat.constant != nullptr &&
                    cond_lat.constant->type() != nullptr &&
                    cond_lat.constant->type()->is_bool()) {
                    if (cond_lat.constant->as<bool>()) {
                        if (auto *tb = cond_br->true_block()) { mark_edge_executable(block, tb); }
                    } else {
                        if (auto *fb = cond_br->false_block()) { mark_edge_executable(block, fb); }
                    }
                } else {
                    if (auto *tb = cond_br->true_block()) { mark_edge_executable(block, tb); }
                    if (auto *fb = cond_br->false_block()) { mark_edge_executable(block, fb); }
                }
                break;
            }
            case DerivedInstructionTag::INDEXED_BRANCH: {
                auto *indexed_branch = static_cast<IndexedBranchInst *>(term);
                auto selector = get_lattice(indexed_branch->value());
                if (selector.is_constant()) {
                    if (auto case_value =
                            decode_indexed_branch_constant(selector.constant)) {
                        auto *target = indexed_branch->default_block();
                        for (auto i = 0u; i < indexed_branch->case_count(); i++) {
                            if (indexed_branch->case_value(i) == *case_value) {
                                target = indexed_branch->case_block(i);
                                break;
                            }
                        }
                        if (target != nullptr) {
                            mark_edge_executable(block, target);
                        }
                        break;
                    }
                }
                if (auto *target = indexed_branch->default_block()) {
                    mark_edge_executable(block, target);
                }
                for (auto i = 0u; i < indexed_branch->case_count(); i++) {
                    if (auto *target = indexed_branch->case_block(i)) {
                        mark_edge_executable(block, target);
                    }
                }
                break;
            }
            case DerivedInstructionTag::RETURN: {
                visit_return(static_cast<ReturnInst *>(term));
                mark_all_successors_executable(block);
                break;
            }
            default: {
                mark_all_successors_executable(block);
                break;
            }
        }
    }

    void visit_instruction(Instruction *inst) noexcept {
        if (inst->isa<PhiInst>()) {
            visit_phi(static_cast<PhiInst *>(inst));
        } else if (inst->isa<ArithmeticInst>()) {
            visit_arithmetic(static_cast<ArithmeticInst *>(inst));
        } else if (inst->isa<CastInst>()) {
            visit_cast(static_cast<CastInst *>(inst));
        } else if (inst->isa<CallInst>()) {
            visit_call(static_cast<CallInst *>(inst));
        } else if (inst->is_terminator()) {
            visit_terminator(inst);
        } else if (inst->type() != nullptr) {
            update_lattice(inst, LatticeValue::make_overdefined());
        }
    }

    void visit_block(BasicBlock *block) noexcept {
        for (auto *inst : block->instructions()) {
            visit_instruction(inst);
        }
    }

    void run_worklist() noexcept {
        while (!cfg_worklist.empty() || !ssa_worklist.empty()) {
            while (!cfg_worklist.empty()) {
                auto *block = cfg_worklist.back();
                cfg_worklist.pop_back();
                visit_block(block);
            }
            while (!ssa_worklist.empty()) {
                auto *inst = ssa_worklist.back();
                ssa_worklist.pop_back();
                if (executable_blocks.contains(inst->parent_block())) {
                    visit_instruction(inst);
                }
            }
        }
    }

    [[nodiscard]] bool is_closed_callable(FunctionDefinition *def) const noexcept {
        if (def == nullptr || def->body_block() == nullptr) { return false; }
        if (!analyzable.contains(def)) { return false; }
        if (def->derived_function_tag() != DerivedFunctionTag::CALLABLE) {
            return false;
        }
        if (def->find_metadata<SignatureConstraintMD>() != nullptr) { return false; }
        if (def->use_list().empty()) { return false; }
        auto argument_count = def->arguments().count_size();
        for (auto &&use : def->use_list()) {
            auto *user = use->user();
            if (user == nullptr || !user->isa<CallInst>()) { return false; }
            auto *call = static_cast<CallInst *>(user);
            if (call->callee() != def ||
                use != call->operand_use(CallInst::operand_index_callee) ||
                call->argument_count() != argument_count) {
                return false;
            }
            auto *caller_function = call->parent_function();
            auto *caller = caller_function == nullptr ?
                               nullptr :
                               caller_function->definition();
            if (caller == nullptr || !analyzable.contains(caller)) {
                return false;
            }
        }
        return true;
    }

    void solve_module() noexcept {
        if (module == nullptr) { return; }
        // Classification precedes seeding: structure never depends on the lattice.
        for (auto *fn : module->function_list()) {
            auto *def = fn->definition();
            if (def == nullptr || def->body_block() == nullptr) { continue; }
            if (contains_structured_control_flow(def) || function_has_coro_ops(def)) {
                continue;
            }
            analyzable.emplace(def);
        }
        for (auto *fn : module->function_list()) {
            auto *def = fn->definition();
            if (def == nullptr || !analyzable.contains(def)) { continue; }
            if (is_closed_callable(def)) {
                closed_callables.emplace(def);
            }
        }
        for (auto *fn : module->function_list()) {
            auto *def = fn->definition();
            if (def == nullptr || !analyzable.contains(def)) { continue; }
            if (closed_callables.contains(def)) {
                // Value arguments start at TOP so call sites can meet into them.
                // References and resources are memory identities: overdefined.
                for (auto *argument : def->arguments()) {
                    if (!argument->is_value() || argument->type() == nullptr) {
                        update_lattice(argument, LatticeValue::make_overdefined());
                    }
                }
            } else {
                // ABI roots, uncalled callables, address-taken callables, and
                // callables with untrusted callers run with unknown arguments.
                mark_block_executable(def->body_block());
                for (auto *argument : def->arguments()) {
                    update_lattice(argument, LatticeValue::make_overdefined());
                }
            }
        }
        run_worklist();
    }

    IPSCCPInfo rewrite(const FunctionAttrsAnalysis &attrs) noexcept {
        IPSCCPInfo info;
        if (module == nullptr) { return info; }
        for (auto *fn : module->function_list()) {
            auto *def = fn->definition();
            if (def == nullptr || def->body_block() == nullptr) { continue; }
            if (!analyzable.contains(def)) { continue; }
            if (!executable_blocks.contains(def->body_block())) {
                // Unreachable callables are never rewritten: their bodies may
                // still be entered through an unknown entry point.
                continue;
            }

            // 1. Constant formal value arguments of closed internal callables.
            // The argument slot stays in the signature so dead_arg_elim owns
            // its removal. Annotated arguments keep their uses because the
            // shared constant cannot own argument-local metadata.
            if (closed_callables.contains(def)) {
                for (auto *argument : def->arguments()) {
                    if (!argument->is_value() || argument->type() == nullptr ||
                        !argument->metadata_list().empty() ||
                        argument->use_list().empty()) {
                        continue;
                    }
                    auto lat = get_lattice(argument);
                    if (lat.is_constant() && lat.constant != nullptr &&
                        lat.constant->type() == argument->type()) {
                        argument->replace_all_uses_with(lat.constant);
                        info.replaced_arg_count++;
                    }
                }
            }

            // 2. Proven-constant non-call instructions in this function.
            luisa::vector<Instruction *> to_replace;
            def->traverse_instructions([&](Instruction *inst) noexcept {
                if (inst->is_terminator()) { return; }
                if (inst->parent_block() == nullptr ||
                    !executable_blocks.contains(inst->parent_block())) {
                    return;
                }
                if (!inst->isa<PhiInst>() &&
                    !inst->isa<ArithmeticInst>() &&
                    !inst->isa<CastInst>()) {
                    return;
                }
                if (!inst->metadata_list().empty()) { return; }
                auto lat = get_lattice(inst);
                if (!lat.is_constant() || lat.constant == nullptr) { return; }
                if (inst->type() == nullptr ||
                    lat.constant->type() != inst->type()) {
                    return;
                }
                to_replace.emplace_back(inst);
            });
            for (auto *inst : to_replace) {
                auto lat = get_lattice(inst);
                if (!lat.is_constant() || lat.constant == nullptr) { continue; }
                if (inst->type() == nullptr ||
                    lat.constant->type() != inst->type()) {
                    continue;
                }
                inst->replace_all_uses_with(lat.constant);
                static_cast<void>(inst->remove_self());
                info.replaced_value_count++;
            }

            // 3. Proven-constant call results. The call itself is kept unless
            // its result is now dead and the callee summary proves the call
            // has no observable side effects.
            luisa::vector<CallInst *> calls;
            def->traverse_instructions([&](Instruction *inst) noexcept {
                if (inst->isa<CallInst>() &&
                    executable_blocks.contains(inst->parent_block())) {
                    calls.emplace_back(static_cast<CallInst *>(inst));
                }
            });
            for (auto *call : calls) {
                if (call->type() == nullptr ||
                    !call->metadata_list().empty()) {
                    continue;
                }
                auto lat = get_lattice(call);
                if (!lat.is_constant() || lat.constant == nullptr ||
                    lat.constant->type() != call->type()) {
                    continue;
                }
                if (!call->use_list().empty()) {
                    call->replace_all_uses_with(lat.constant);
                    info.replaced_call_result_count++;
                }
                if (call->use_list().empty()) {
                    auto *fx = attrs.get(call->callee());
                    if (fx != nullptr && (fx->is_pure() || fx->is_readonly())) {
                        static_cast<void>(call->remove_self());
                        info.removed_pure_call_count++;
                    }
                }
            }

            // 4. Fold constant conditional branches to unconditional branches,
            // stripping stale PHI incoming entries from every dropped target.
            luisa::vector<BasicBlock *> blocks;
            def->traverse_basic_blocks([&](BasicBlock *block) noexcept {
                blocks.emplace_back(block);
            });
            for (auto *block : blocks) {
                if (!executable_blocks.contains(block) ||
                    !block->is_terminated()) {
                    continue;
                }
                auto *term = block->terminator();
                if (term->derived_instruction_tag() != DerivedInstructionTag::CONDITIONAL_BRANCH) {
                    continue;
                }
                auto *cond_br = static_cast<ConditionalBranchTerminatorInstruction *>(term);
                auto cond_lat = get_lattice(cond_br->condition());
                if (!cond_lat.is_constant() || cond_lat.constant == nullptr ||
                    cond_lat.constant->type() == nullptr ||
                    !cond_lat.constant->type()->is_bool()) {
                    continue;
                }
                auto val = cond_lat.constant->as<bool>();
                auto *kept = val ? cond_br->true_block() : cond_br->false_block();
                auto *dropped = val ? cond_br->false_block() : cond_br->true_block();
                if (kept == nullptr) { continue; }
                if (dropped != nullptr && dropped != kept) {
                    for (auto *inst : dropped->instructions()) {
                        if (!inst->isa<PhiInst>()) { continue; }
                        auto *phi = static_cast<PhiInst *>(inst);
                        for (size_t i = phi->incoming_count(); i-- > 0u;) {
                            if (phi->incoming(i).block == block) {
                                phi->remove_incoming(i);
                            }
                        }
                    }
                }
                auto removed = term->remove_self();
                XIRBuilder builder;
                builder.set_insertion_point(block);
                auto *branch = builder.br(kept);
                for (auto *metadata : removed->metadata_list()) {
                    branch->metadata_list().push_front(metadata->clone());
                }
                info.folded_branch_count++;
            }

            // 5. Fold constant indexed branches.
            for (auto *block : blocks) {
                if (!executable_blocks.contains(block) ||
                    !block->is_terminated()) {
                    continue;
                }
                auto *term = block->terminator();
                if (!term->isa<IndexedBranchInst>()) { continue; }
                auto *indexed_branch = static_cast<IndexedBranchInst *>(term);
                auto selector = get_lattice(indexed_branch->value());
                if (!selector.is_constant()) { continue; }
                auto case_value = decode_indexed_branch_constant(selector.constant);
                if (!case_value) { continue; }
                auto *kept = indexed_branch->default_block();
                for (auto i = 0u; i < indexed_branch->case_count(); i++) {
                    if (indexed_branch->case_value(i) == *case_value) {
                        kept = indexed_branch->case_block(i);
                        break;
                    }
                }
                if (kept == nullptr) { continue; }
                luisa::unordered_set<BasicBlock *> dropped;
                if (auto *target = indexed_branch->default_block();
                    target != nullptr && target != kept) {
                    dropped.emplace(target);
                }
                for (auto i = 0u; i < indexed_branch->case_count(); i++) {
                    if (auto *target = indexed_branch->case_block(i);
                        target != nullptr && target != kept) {
                        dropped.emplace(target);
                    }
                }
                for (auto *target : dropped) {
                    for (auto *inst : target->instructions()) {
                        if (!inst->isa<PhiInst>()) { continue; }
                        auto *phi = static_cast<PhiInst *>(inst);
                        for (size_t i = phi->incoming_count(); i-- > 0u;) {
                            if (phi->incoming(i).block == block) {
                                phi->remove_incoming(i);
                            }
                        }
                    }
                }
                auto removed = term->remove_self();
                XIRBuilder builder;
                builder.set_insertion_point(block);
                auto *branch = builder.br(kept);
                for (auto *metadata : removed->metadata_list()) {
                    branch->metadata_list().push_front(metadata->clone());
                }
                info.folded_branch_count++;
            }
        }
        return info;
    }
};

}// namespace ipsccp_detail

IPSCCPInfo ipsccp_pass_run_on_module(Module *module, PassReport *report) noexcept {
    IPSCCPInfo info;
    if (module != nullptr) {
        FunctionAttrsAnalysis attrs;
        if (module_has_any_call(module)) {
            attrs.analyze(module);
        }
        ipsccp_detail::IPSCCPSolver solver;
        solver.module = module;
        solver.solve_module();
        auto result = solver.rewrite(attrs);
        info = result;
    }
    if (report != nullptr) {
        report->set("replaced_value", info.replaced_value_count);
        report->set("replaced_arg", info.replaced_arg_count);
        report->set("replaced_call_result", info.replaced_call_result_count);
        report->set("folded_branch", info.folded_branch_count);
        report->set("removed_pure_call", info.removed_pure_call_count);
    }
    return info;
}

}// namespace luisa::compute::xir
