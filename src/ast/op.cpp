#include <array>

#include <luisa/ast/op.h>
#include <luisa/ast/expression.h>
#include <luisa/ast/type_registry.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/unordered_map.h>

namespace {

[[nodiscard]] bool is_lvalue_expression(const luisa::compute::Expression *expr) noexcept {
    switch (expr->tag()) {
        case luisa::compute::Expression::Tag::REF: return true;
        case luisa::compute::Expression::Tag::ACCESS:
            return is_lvalue_expression(static_cast<const luisa::compute::AccessExpr *>(expr)->range());
        case luisa::compute::Expression::Tag::MEMBER: {
            auto member = static_cast<const luisa::compute::MemberExpr *>(expr);
            if (member->is_swizzle()) {
                return member->swizzle_size() == 1u &&
                       is_lvalue_expression(member->self());
            }
            return is_lvalue_expression(member->self());
        }
        default: return false;
    }
}

}// namespace

namespace luisa::compute {

CallOpSet::Iterator::Iterator(const CallOpSet &set) noexcept : _set{set} {
    while (_index != call_op_count && !_set.test(static_cast<CallOp>(_index))) {
        _index++;
    }
}

CallOp CallOpSet::Iterator::operator*() const noexcept {
    return static_cast<CallOp>(_index);
}

CallOpSet::Iterator &CallOpSet::Iterator::operator++() noexcept {
    if (_index == call_op_count) {
        LUISA_ERROR_WITH_LOCATION(
            "Walking past the end of CallOpSet.");
    }
    _index++;
    while (_index != call_op_count && !_set.test(static_cast<CallOp>(_index))) {
        _index++;
    }
    return (*this);
}

CallOpSet::Iterator CallOpSet::Iterator::operator++(int) noexcept {
    auto self = *this;
    this->operator++();
    return self;
}

bool CallOpSet::Iterator::operator==(luisa::default_sentinel_t) const noexcept {
    return _index == call_op_count;
}

LUISA_AST_API TypePromotion promote_types(BinaryOp op, const Type *lhs, const Type *rhs) noexcept {
    auto dimensions_compatible = [](auto a, auto b) noexcept {
        return a->dimension() == b->dimension() ||
               a->dimension() == 1u || b->dimension() == 1u;
    };
    // logical operator; cast both operands to bool or boolN
    if (is_logical(op)) {
        LUISA_ASSERT((lhs->is_scalar() || lhs->is_vector()) &&
                         (rhs->is_scalar() || rhs->is_vector()) &&
                         dimensions_compatible(lhs, rhs),
                     "Invalid operand types '{}' and '{}' "
                     "for logical binary operation.",
                     lhs->description(), rhs->description());
        auto dim = std::max(lhs->dimension(), rhs->dimension());
        auto t = std::array{Type::of<bool>(),
                            Type::of<bool2>(),
                            Type::of<bool3>(),
                            Type::of<bool4>()}[dim - 1u];
        return {.lhs = t, .rhs = t, .result = t};
    }
    // scalar op scalar
    if (lhs->is_scalar() && rhs->is_scalar()) {
        auto lhs_and_rhs = [lhs, rhs] {
            static luisa::unordered_map<Type::Tag, uint> scalar_to_score{
                {Type::Tag::BOOL, 0u},
                {Type::Tag::INT8, 1u},
                {Type::Tag::UINT8, 2u},
                {Type::Tag::INT16, 3u},
                {Type::Tag::UINT16, 4u},
                {Type::Tag::INT32, 5u},
                {Type::Tag::UINT32, 6u},
                {Type::Tag::INT64, 7u},
                {Type::Tag::UINT64, 8u},
                {Type::Tag::FLOAT8_E4M3, 9u},
                {Type::Tag::FLOAT8_E5M2, 10u},
                {Type::Tag::FLOAT16, 11u},
                {Type::Tag::BFLOAT16, 12u},
                {Type::Tag::FLOAT32, 13u},
                {Type::Tag::FLOAT64, 14u}};
            // Mixed 16-bit floating formats compute in binary32 instead of
            // silently selecting one encoding for both operands.
            if ((lhs->tag() == Type::Tag::BFLOAT16 && rhs->tag() == Type::Tag::FLOAT16) ||
                (lhs->tag() == Type::Tag::FLOAT16 && rhs->tag() == Type::Tag::BFLOAT16)) {
                return Type::of<float>();
            }
            return scalar_to_score.at(lhs->tag()) > scalar_to_score.at(rhs->tag()) ?
                       lhs :
                       rhs;
        }();
        return {.lhs = lhs_and_rhs,
                .rhs = lhs_and_rhs,
                .result = is_relational(op) ?
                              Type::of<bool>() :
                              lhs_and_rhs};
    }
    // scalar op vector | vector op scalar | vector op vector
    if ((lhs->is_scalar() && rhs->is_vector()) ||
        (lhs->is_vector() && rhs->is_scalar()) ||
        (lhs->is_vector() && rhs->is_vector())) {
        LUISA_ASSERT(dimensions_compatible(lhs, rhs),
                     "Invalid operand types '{}' and '{}' "
                     "for binary operation.",
                     lhs->description(), rhs->description());
        auto prom = promote_types(op, lhs->element(), rhs->element());
        auto dim = std::max(lhs->dimension(), rhs->dimension());
        return {.lhs = Type::vector(prom.lhs, dim),
                .rhs = Type::vector(prom.rhs, dim),
                .result = Type::vector(prom.result, dim)};
    }
    // matrix op matrix
    if (lhs->is_matrix() && rhs->is_matrix()) {
        LUISA_ASSERT(lhs->dimension() == rhs->dimension(),
                     "Invalid operand types '{}' and '{}' "
                     "for binary operation.",
                     lhs->description(), rhs->description());
        return {.lhs = lhs,
                .rhs = rhs,
                .result = lhs};
    }
    // matrix op scalar
    if (lhs->is_matrix() && rhs->is_scalar()) {
        return {.lhs = lhs,
                .rhs = Type::of<float>(),
                .result = lhs};
    }
    // scalar op matrix
    if (lhs->is_scalar() && rhs->is_matrix()) {
        return {.lhs = Type::of<float>(),
                .rhs = rhs,
                .result = rhs};
    }
    // otherwise, must be matrix * vector or vector * matrix
    LUISA_ASSERT(((lhs->is_matrix() && rhs->is_vector()) ||
                  (lhs->is_vector() && rhs->is_matrix())) &&
                     lhs->dimension() == rhs->dimension(),
                 "Invalid operand types '{}' and '{}' "
                 "for binary operation.",
                 lhs->description(), rhs->description());
    auto v = Type::vector(Type::of<float>(), lhs->dimension());
    return {.lhs = lhs->is_matrix() ? lhs : v,
            .rhs = rhs->is_matrix() ? rhs : v,
            .result = v};
}

// CLC/mbarrier wrappers take shared-memory barrier objects: the DSL passes
// a reference to a Shared<T> array (type array<T, N>), not a bare scalar.
// Accept either the bare element type or a shared array of that element.
[[nodiscard]] bool is_barrier_ref(const Type *t) noexcept {
    return t->is_uint64() ||
           (t->is_array() && t->element()->is_uint64());
}
[[nodiscard]] bool is_clc_response_ref(const Type *t) noexcept {
    auto is_uint4 = [](const Type *u) noexcept {
        return u->is_uint32_vector() && u->dimension() == 4u;
    };
    return is_uint4(t) || (t->is_array() && is_uint4(t->element()));
}

LUISA_AST_API void check_builtin_call_valid(CallOp op, const Type *return_type, luisa::span<const Expression *const> args) noexcept {
    switch (op) {
        case CallOp::UNDEFINED: {
            LUISA_ASSERT(return_type != nullptr &&
                             return_type != Type::of<void>() &&
                             args.empty(),
                         "UNDEFINED requires a non-void result type and no arguments.");
            break;
        }
        case CallOp::PACK: {
            if (!(return_type == Type::of<void>() &&
                  args.size() == 3u &&
                  !args[0]->type()->is_resource() &&
                  !args[0]->type()->is_custom() &&
                  args[1]->type()->is_buffer() &&
                  args[1]->type()->element() == Type::of<uint32_t>() &&
                  args[2]->type() == Type::of<uint32_t>())) [[unlikely]] {
                LUISA_ERROR("PACK expects (packable value, buffer<uint>, uint offset).");
            }
            break;
        }
        case CallOp::UNPACK: {
            if (!(return_type != Type::of<void>() &&
                  !return_type->is_resource() &&
                  !return_type->is_custom() &&
                  args.size() == 2u &&
                  args[0]->type()->is_buffer() &&
                  args[0]->type()->element() == Type::of<uint32_t>() &&
                  args[1]->type() == Type::of<uint32_t>())) [[unlikely]] {
                LUISA_ERROR("UNPACK expects (buffer<uint>, uint offset) and a packable return type.");
            }
            break;
        }
        case CallOp::RAY_TRACING_TRACE_CLOSEST:
        case CallOp::RAY_TRACING_TRACE_ANY:
        case CallOp::RAY_TRACING_QUERY_ALL:
        case CallOp::RAY_TRACING_QUERY_ANY:
        case CallOp::RAY_TRACING_TRACE_CLOSEST_MOTION_BLUR:
        case CallOp::RAY_TRACING_TRACE_ANY_MOTION_BLUR:
        case CallOp::RAY_TRACING_QUERY_ALL_MOTION_BLUR:
        case CallOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR: {
            if ((luisa::to_underlying(args[0]->usage()) & luisa::to_underlying(Usage::WRITE)) != 0) [[unlikely]] {
                LUISA_ERROR("Accel must not be writable when tracing.");
            }
            break;
        }
        case CallOp::COOPERATIVE_OUTER_PRODUCT_ACCUMULATE: {
            if (!(return_type == Type::of<void>() &&
                  args.size() == 4 &&
                  args[0]->type()->is_buffer() &&
                  args[1]->type()->is_cooperative_matrix_ref() &&
                  args[2]->type()->is_cooperative_vector() &&
                  args[3]->type()->is_cooperative_vector() &&
                  args[2]->type()->element() == args[3]->type()->element())) [[unlikely]] {
                LUISA_ERROR("Cooperative-Outer-Product-Accumulate call argument type mismatch.");
            }
            auto matrix_dimension = args[1]->type()->coop_matrix_dimension();// weight is KxN
            if (!(args[2]->type()->dimension() == matrix_dimension.x &&
                  args[3]->type()->dimension() == matrix_dimension.y)) [[unlikely]] {
                LUISA_ERROR("Cooperative-Outer-Product-Accumulate call dimension mismatch.");
            }
            break;
        }
        case CallOp::COOPERATIVE_VECTOR_ACCUMULATE: {
            if (!(return_type == Type::of<void>() &&
                  args.size() == 3 &&
                  args[0]->type()->is_buffer() &&
                  args[1]->type()->is_cooperative_vector_ref() &&
                  args[2]->type()->is_cooperative_vector())) [[unlikely]] {
                LUISA_ERROR("Cooperative-Vector-Accumulate call argument type mismatch.");
            }
            if (args[1]->type()->dimension() != args[2]->type()->dimension()) [[unlikely]] {
                LUISA_ERROR("Cooperative-Vector-Accumulate call dimension mismatch.");
            }
            break;
        }
        case CallOp::COOPERATIVE_VECTOR_LOAD: {
            if (!(return_type->is_cooperative_vector() &&
                  args.size() == 2 &&
                  args[0]->type()->is_buffer() &&
                  args[1]->type()->is_cooperative_vector_ref())) [[unlikely]] {
                LUISA_ERROR("Cooperative-Vector-Load call argument type mismatch.");
            }
            if (args[1]->type()->dimension() != return_type->dimension()) [[unlikely]] {
                LUISA_ERROR("Cooperative-Vector-Load call dimension mismatch.");
            }
            break;
        }
        case CallOp::COOPERATIVE_VECTOR_STORE: {
            if (!(return_type == Type::of<void>() &&
                  args.size() == 3 &&
                  args[0]->type()->is_buffer() &&
                  args[1]->type()->is_cooperative_vector_ref() &&
                  args[2]->type()->is_cooperative_vector())) [[unlikely]] {
                LUISA_ERROR("Cooperative-Vector-Store call argument type mismatch.");
            }
            if (args[1]->type()->dimension() != args[2]->type()->dimension()) [[unlikely]] {
                LUISA_ERROR("Cooperative-Vector-Store call dimension mismatch.");
            }
            break;
        }
        case CallOp::COOPERATIVE_VECTOR_SPLAT: {
            if (!(return_type->is_cooperative_vector() &&
                  args.size() == 1 &&
                  args[0]->type()->is_scalar() &&
                  args[0]->type() == return_type->element())) [[unlikely]] {
                LUISA_ERROR("Cooperative-Vector-Splat call argument type mismatch.");
            }
            break;
        }
        case CallOp::COOPERATIVE_VECTOR_CAST: {
            if (!(return_type->is_cooperative_vector() &&
                  args.size() == 1 &&
                  args[0]->type()->is_cooperative_vector() &&
                  args[0]->type()->dimension() == return_type->dimension())) [[unlikely]] {
                LUISA_ERROR("Cooperative-Vector-Cast call argument type mismatch.");
            }
            break;
        }
        case CallOp::BINDLESS_COOPERATIVE_VECTOR_LOAD:
        case CallOp::TYPED_BINDLESS_COOPERATIVE_VECTOR_LOAD: {
            if (!(return_type->is_cooperative_vector() &&
                  args.size() == 3 &&
                  args[0]->type()->is_bindless_array() &&
                  args[1]->type()->is_uint32() &&
                  args[2]->type()->is_cooperative_vector_ref())) [[unlikely]] {
                LUISA_ERROR("Bindless-Cooperative-Vector-Load call argument type mismatch.");
            }
            if (args[2]->type()->dimension() != return_type->dimension()) [[unlikely]] {
                LUISA_ERROR("Bindless-Cooperative-Vector-Load call dimension mismatch.");
            }
            break;
        }
        case CallOp::BINDLESS_COOPERATIVE_VECTOR_STORE:
        case CallOp::TYPED_BINDLESS_COOPERATIVE_VECTOR_STORE: {
            if (!(return_type == Type::of<void>() &&
                  args.size() == 4 &&
                  args[0]->type()->is_bindless_array() &&
                  args[1]->type()->is_uint32() &&
                  args[2]->type()->is_cooperative_vector_ref() &&
                  args[3]->type()->is_cooperative_vector())) [[unlikely]] {
                LUISA_ERROR("Bindless-Cooperative-Vector-Store call argument type mismatch.");
            }
            if (args[2]->type()->dimension() != args[3]->type()->dimension()) [[unlikely]] {
                LUISA_ERROR("Bindless-Cooperative-Vector-Store call dimension mismatch.");
            }
            break;
        }
        case CallOp::COOPERATIVE_VECTOR_WORKGROUP_LOAD: {
            if (!(return_type->is_cooperative_vector() &&
                  args.size() == 2 &&
                  args[0]->type()->is_array() &&
                  args[1]->type()->is_uint32())) [[unlikely]] {
                LUISA_ERROR("Cooperative-Vector-Workgroup-Load call argument type mismatch.");
            }
            break;
        }
        case CallOp::COOPERATIVE_VECTOR_WORKGROUP_STORE: {
            if (!(return_type == Type::of<void>() &&
                  args.size() == 3 &&
                  args[0]->type()->is_array() &&
                  args[1]->type()->is_uint32() &&
                  args[2]->type()->is_cooperative_vector())) [[unlikely]] {
                LUISA_ERROR("Cooperative-Vector-Workgroup-Store call argument type mismatch.");
            }
            break;
        }
        case CallOp::COOPERATIVE_MUL_ADD: {
            if ((luisa::to_underlying(args[0]->usage()) & luisa::to_underlying(Usage::WRITE)) != 0 &&
                (luisa::to_underlying(args[2]->usage()) & luisa::to_underlying(Usage::WRITE)) == 0) [[unlikely]] {
                LUISA_ERROR("Matrix-buffer and bias-buffer must not be writable.");
            }
            if (!(return_type->is_cooperative_vector() &&
                  args.size() == 5 &&
                  args[0]->type()->is_buffer() &&
                  args[1]->type()->is_cooperative_matrix_ref() &&
                  args[2]->type()->is_buffer() &&
                  args[3]->type()->is_cooperative_vector_ref() &&
                  args[4]->type()->is_cooperative_vector())) [[unlikely]] {
                LUISA_ERROR("Cooperative-Mul-Add call argument type mismatch.");
            }
            // https://developer.nvidia.com/blog/neural-rendering-in-nvidia-optix-using-cooperative-vectors/
            auto matrix_dimension = args[1]->type()->coop_matrix_dimension();// weight is KxN
            if (!(return_type->dimension() == matrix_dimension.y &&          // output is N
                  args[3]->type()->dimension() == matrix_dimension.y &&      // bias is N
                  args[4]->type()->dimension() == matrix_dimension.x         // input is K
                  )) [[unlikely]] {
                LUISA_ERROR("Cooperative-Mul-Add call dimension mismatch.");
            }
            break;
        }
        case CallOp::TYPED_BINDLESS_COOPERATIVE_MUL_ADD:
        case CallOp::BINDLESS_COOPERATIVE_MUL_ADD: {
            if (!(return_type->is_cooperative_vector() &&
                  args.size() == 6 &&
                  args[0]->type()->is_bindless_array() &&
                  args[1]->type()->is_uint32() &&
                  args[2]->type()->is_cooperative_matrix_ref() &&
                  args[3]->type()->is_uint32() &&
                  args[4]->type()->is_cooperative_vector_ref() &&
                  args[5]->type()->is_cooperative_vector())) [[unlikely]] {
                LUISA_ERROR("Cooperative-Mul-Add call argument type mismatch.");
            }
            // https://developer.nvidia.com/blog/neural-rendering-in-nvidia-optix-using-cooperative-vectors/
            auto matrix_dimension = args[2]->type()->coop_matrix_dimension();// weight is KxN
            if (!(return_type->dimension() == matrix_dimension.y &&          // output is N
                  args[4]->type()->dimension() == matrix_dimension.y &&      // bias is N
                  args[5]->type()->dimension() == matrix_dimension.x         // input is K
                  )) [[unlikely]] {
                LUISA_ERROR("Cooperative-Mul-Add call dimension mismatch.");
            }
            break;
        }
        case CallOp::COOPERATIVE_MUL: {
            if ((luisa::to_underlying(args[0]->usage()) & luisa::to_underlying(Usage::WRITE)) != 0) [[unlikely]] {
                LUISA_ERROR("Matrix-buffer must not be writable.");
            }
            if (!(return_type->is_cooperative_vector() &&
                  args.size() == 3 &&
                  args[0]->type()->is_buffer() &&
                  args[1]->type()->is_cooperative_matrix_ref() &&
                  args[2]->type()->is_cooperative_vector())) [[unlikely]] {
                LUISA_ERROR("Cooperative-Mul call argument type mismatch.");
            }
            auto matrix_dimension = args[1]->type()->coop_matrix_dimension();// weight is KxN
            if (!(return_type->dimension() == matrix_dimension.y &&          // output is N
                  args[3]->type()->dimension() == matrix_dimension.x         // input is K
                  )) [[unlikely]] {
                LUISA_ERROR("Cooperative-Mul call dimension mismatch.");
            }
            break;
        }
        // Future cooperative-vector element-wise operations. These validate only
        // the general operand shape; every backend currently rejects them with a
        // placeholder assertion until native support lands.
        case CallOp::COOPERATIVE_VECTOR_DOT: {
            if (!(return_type->is_scalar() &&
                  args.size() == 2u &&
                  args[0]->type()->is_cooperative_vector() &&
                  args[1]->type()->is_cooperative_vector() &&
                  args[0]->type()->dimension() == args[1]->type()->dimension())) [[unlikely]] {
                LUISA_ERROR("Cooperative-Vector-Dot call argument type mismatch.");
            }
            break;
        }
        case CallOp::COOPERATIVE_VECTOR_ABS:
        case CallOp::COOPERATIVE_VECTOR_SIGN:
        case CallOp::COOPERATIVE_VECTOR_FLOOR:
        case CallOp::COOPERATIVE_VECTOR_CEIL:
        case CallOp::COOPERATIVE_VECTOR_FRACT:
        case CallOp::COOPERATIVE_VECTOR_TRUNC:
        case CallOp::COOPERATIVE_VECTOR_ROUND:
        case CallOp::COOPERATIVE_VECTOR_RINT:
        case CallOp::COOPERATIVE_VECTOR_SQRT:
        case CallOp::COOPERATIVE_VECTOR_RSQRT:
        case CallOp::COOPERATIVE_VECTOR_EXP2:
        case CallOp::COOPERATIVE_VECTOR_EXP10:
        case CallOp::COOPERATIVE_VECTOR_LOG2:
        case CallOp::COOPERATIVE_VECTOR_LOG10:
        case CallOp::COOPERATIVE_VECTOR_SATURATE:
        case CallOp::COOPERATIVE_VECTOR_SIN:
        case CallOp::COOPERATIVE_VECTOR_COS:
        case CallOp::COOPERATIVE_VECTOR_TAN:
        case CallOp::COOPERATIVE_VECTOR_ASIN:
        case CallOp::COOPERATIVE_VECTOR_ACOS:
        case CallOp::COOPERATIVE_VECTOR_SINH:
        case CallOp::COOPERATIVE_VECTOR_COSH:
        case CallOp::COOPERATIVE_VECTOR_ASINH:
        case CallOp::COOPERATIVE_VECTOR_ACOSH:
        case CallOp::COOPERATIVE_VECTOR_ATANH: {
            if (!(return_type->is_cooperative_vector() &&
                  args.size() == 1u &&
                  args[0]->type()->is_cooperative_vector() &&
                  args[0]->type()->dimension() == return_type->dimension())) [[unlikely]] {
                LUISA_ERROR("Cooperative-Vector unary call argument type mismatch.");
            }
            break;
        }
        case CallOp::COOPERATIVE_VECTOR_ISINF:
        case CallOp::COOPERATIVE_VECTOR_ISNAN: {
            if (!(return_type->is_cooperative_vector() &&
                  return_type->element()->is_bool() &&
                  args.size() == 1u &&
                  args[0]->type()->is_cooperative_vector() &&
                  args[0]->type()->dimension() == return_type->dimension())) [[unlikely]] {
                LUISA_ERROR("Cooperative-Vector-IsInf/IsNan call argument type mismatch.");
            }
            break;
        }
        case CallOp::COOPERATIVE_VECTOR_POW:
        case CallOp::COOPERATIVE_VECTOR_STEP:
        case CallOp::COOPERATIVE_VECTOR_ADD:
        case CallOp::COOPERATIVE_VECTOR_SUB:
        case CallOp::COOPERATIVE_VECTOR_MUL:
        case CallOp::COOPERATIVE_VECTOR_DIV: {
            if (!(return_type->is_cooperative_vector() &&
                  args.size() == 2u &&
                  args[0]->type()->is_cooperative_vector() &&
                  args[1]->type()->is_cooperative_vector() &&
                  args[0]->type()->dimension() == args[1]->type()->dimension() &&
                  args[0]->type()->dimension() == return_type->dimension())) [[unlikely]] {
                LUISA_ERROR("Cooperative-Vector binary call argument type mismatch.");
            }
            break;
        }
        case CallOp::COOPERATIVE_VECTOR_LESS:
        case CallOp::COOPERATIVE_VECTOR_LESS_EQUAL:
        case CallOp::COOPERATIVE_VECTOR_GREATER:
        case CallOp::COOPERATIVE_VECTOR_GREATER_EQUAL:
        case CallOp::COOPERATIVE_VECTOR_EQUAL:
        case CallOp::COOPERATIVE_VECTOR_NOT_EQUAL: {
            if (!(return_type->is_cooperative_vector() &&
                  return_type->element()->is_bool() &&
                  args.size() == 2u &&
                  args[0]->type()->is_cooperative_vector() &&
                  args[1]->type()->is_cooperative_vector() &&
                  args[0]->type()->dimension() == args[1]->type()->dimension() &&
                  args[0]->type()->dimension() == return_type->dimension())) [[unlikely]] {
                LUISA_ERROR("Cooperative-Vector relational call argument type mismatch.");
            }
            break;
        }
        case CallOp::COOPERATIVE_VECTOR_MIX:
        case CallOp::COOPERATIVE_VECTOR_LERP:
        case CallOp::COOPERATIVE_VECTOR_SMOOTHSTEP: {
            if (!(return_type->is_cooperative_vector() &&
                  args.size() == 3u &&
                  args[0]->type()->is_cooperative_vector() &&
                  args[1]->type()->is_cooperative_vector() &&
                  args[2]->type()->is_cooperative_vector() &&
                  args[0]->type()->dimension() == args[1]->type()->dimension() &&
                  args[0]->type()->dimension() == args[2]->type()->dimension() &&
                  args[0]->type()->dimension() == return_type->dimension())) [[unlikely]] {
                LUISA_ERROR("Cooperative-Vector ternary call argument type mismatch.");
            }
            break;
        }
        case CallOp::TYPED_BINDLESS_COOPERATIVE_MUL:
        case CallOp::BINDLESS_COOPERATIVE_MUL: {
            if (!(return_type->is_cooperative_vector() &&
                  args.size() == 4 &&
                  args[0]->type()->is_bindless_array() &&
                  args[1]->type()->is_uint32() &&
                  args[2]->type()->is_cooperative_matrix_ref() &&
                  args[3]->type()->is_cooperative_vector())) [[unlikely]] {
                LUISA_ERROR("Cooperative-Mul call argument type mismatch.");
            }
            auto matrix_dimension = args[2]->type()->coop_matrix_dimension();// weight is KxN
            if (!(return_type->dimension() == matrix_dimension.y &&          // output is N
                  args[3]->type()->dimension() == matrix_dimension.x         // input is K
                  )) [[unlikely]] {
                LUISA_ERROR("Cooperative-Mul call dimension mismatch.");
            }
            break;
        }
        case CallOp::ASYNC_COPY: {
            // The op is emitted as a statement (void) by the DSL; the uint return
            // type is kept for the SPIR-V event handle in the AST contract.
            // dst is an lvalue of the shared-memory destination; src is the
            // 64-bit device address of the global source.
            if (!((return_type == nullptr || return_type->is_uint32()) &&
                  args.size() == 7 &&
                  args[0]->type()->is_uint32() &&
                  is_lvalue_expression(args[1]) &&
                  args[2]->type()->is_uint64() &&
                  args[3]->type()->is_uint32() &&
                  args[4]->type()->is_uint32() &&
                  args[5]->type()->is_uint32() &&
                  args[6]->type()->is_uint32())) [[unlikely]] {
                LUISA_ERROR("ASYNC_COPY argument type mismatch.");
            }
            break;
        }
        case CallOp::PIPELINE_COMMIT: {
            LUISA_ASSERT(args.empty(), "PIPELINE_COMMIT takes no arguments.");
            break;
        }
        case CallOp::PIPELINE_WAIT_PRIOR: {
            LUISA_ASSERT(args.size() == 1 && args[0]->type()->is_uint32(),
                         "PIPELINE_WAIT_PRIOR: expected (uint prior_stages).");
            break;
        }
        case CallOp::CLUSTER_LAUNCH_CONTROL_TRY_CANCEL:
        case CallOp::CLUSTER_LAUNCH_CONTROL_TRY_CANCEL_MULTICAST: {
            LUISA_ASSERT(args.size() == 2 &&
                         is_clc_response_ref(args[0]->type()) &&
                         is_barrier_ref(args[1]->type()),
                                              "CLC try_cancel: expected (uint4 result, uint64 bar).");
            break;
        }
        case CallOp::CLUSTER_LAUNCH_CONTROL_QUERY_IS_CANCELED: {
            LUISA_ASSERT(args.size() == 1 &&
                         is_clc_response_ref(args[0]->type()),
                     "CLC query_is_canceled: expected (uint4 result).");
            break;
        }
        case CallOp::CLUSTER_LAUNCH_CONTROL_QUERY_GET_CTAD_X:
        case CallOp::CLUSTER_LAUNCH_CONTROL_QUERY_GET_CTAD_Y:
        case CallOp::CLUSTER_LAUNCH_CONTROL_QUERY_GET_CTAD_Z: {
            LUISA_ASSERT(args.size() == 1 &&
                         is_clc_response_ref(args[0]->type()),
                     "CLC query_get_ctaid: expected (uint4 result).");
            break;
        }
        case CallOp::MBARRIER_INIT: {
            LUISA_ASSERT(args.size() == 2 &&
                           is_barrier_ref(args[0]->type()) &&
                           args[1]->type()->is_uint32(),
                       "MBARRIER_ARRIVE[_NO_COMPLETE]: expected (uint64 bar, uint count).");
            break;
        }
        case CallOp::MBARRIER_ARRIVE_EXPECT_TX: {
            LUISA_ASSERT(args.size() == 2 &&
                           is_barrier_ref(args[0]->type()) &&
                           args[1]->type()->is_uint32(),
                       "MBARRIER_EXPECT_TX: expected (uint64 bar, uint tx_bytes).");
            break;
        }
          case CallOp::MBARRIER_TRY_WAIT_PARITY: {
              LUISA_ASSERT(args.size() == 2 &&
                           is_barrier_ref(args[0]->type()) &&
                           args[1]->type()->is_int32(),
                       "MBARRIER_TEST_WAIT_PARITY: expected (uint64 bar, int phase).");
              break;
          }
        case CallOp::ACCEL_SIZE: {
            if (!(return_type == Type::of<uint32_t>() &&
                  args.size() == 1u &&
                  args[0]->type()->is_accel())) [[unlikely]] {
                LUISA_ERROR("ACCEL_SIZE expects (accel) and returns uint32.");
            }
            break;
        }
        case CallOp::GRAPH_SET_CONDITIONAL: {
            LUISA_ASSERT(args.size() == 2u &&
                             args[0]->type()->is_uint64() &&
                             args[1]->type()->is_uint32(),
                         "GRAPH_SET_CONDITIONAL: expected (uint64 handle, uint value).");
            break;
        }
        case CallOp::GRAPH_LAUNCH: {
            LUISA_ASSERT(args.size() == 2u &&
                             args[0]->type()->is_uint64() &&
                             args[1]->type()->is_uint32(),
                         "GRAPH_LAUNCH: expected (uint64 exec, uint mode).");
            break;
        }
        case CallOp::GET_CURRENT_GRAPH_EXEC: {
            LUISA_ASSERT(args.empty() && return_type == Type::of<uint64_t>(),
                         "GET_CURRENT_GRAPH_EXEC: expected () -> uint64.");
            break;
        }
        case CallOp::GRAPH_NODE_SET_PARAM: {
            LUISA_ASSERT(args.size() == 4u &&
                             args[0]->type()->is_uint64() &&
                             args[1]->type()->is_uint64() &&
                             args[2]->type()->is_uint64() &&
                             args[3]->type()->is_uint64(),
                         "GRAPH_NODE_SET_PARAM: expected (uint64 node, uint64 offset, "
                         "uint64 src_device_addr, uint64 size).");
            break;
        }
        case CallOp::GRAPH_NODE_SET_GRID_DIM: {
            LUISA_ASSERT(args.size() == 4u &&
                             args[0]->type()->is_uint64() &&
                             args[1]->type()->is_uint32() &&
                             args[2]->type()->is_uint32() &&
                             args[3]->type()->is_uint32(),
                         "GRAPH_NODE_SET_GRID_DIM: expected (uint64 node, uint x, uint y, uint z).");
            break;
        }
        case CallOp::GRAPH_NODE_SET_ENABLED: {
            LUISA_ASSERT(args.size() == 2u &&
                             args[0]->type()->is_uint64() &&
                             args[1]->type()->is_bool(),
                         "GRAPH_NODE_SET_ENABLED: expected (uint64 node, bool enabled).");
            break;
        }
        case CallOp::GRID_DEPENDENCY_SYNCHRONIZE:
        case CallOp::TRIGGER_PROGRAMMATIC_LAUNCH_COMPLETION: {
            LUISA_ASSERT(args.empty(),
                         "Device-side grid dependency control takes no arguments.");
            break;
        }
        case CallOp::DOT2ADD: {
            // The only supported shape is the HLSL `dot2add` intrinsic:
            // (half2 a, half2 b, float acc) -> float.
            if (!(return_type == Type::of<float>() &&
                  args.size() == 3u &&
                  args[0]->type() == Type::of<half2>() &&
                  args[1]->type() == Type::of<half2>() &&
                  args[2]->type() == Type::of<float>())) [[unlikely]] {
                LUISA_ERROR("DOT2ADD expects (half2 a, half2 b, float acc) and returns float.");
            }
            break;
        }
        case CallOp::SPLIT_BARRIER_ARRIVE:
        case CallOp::SPLIT_BARRIER_WAIT: {
            if (!(return_type == Type::of<void>() && args.empty())) [[unlikely]] {
                LUISA_ERROR("Split-barrier arrive/wait take no arguments and return void.");
            }
            break;
        }
        case CallOp::DOT4X8:
        case CallOp::DOT4X8_SU: {
            // Both signed shapes take two packed uint32 words and a *signed*
            // 32-bit accumulator, and return that same signed result type.
            if (!(return_type == Type::of<int>() &&
                  args.size() == 3u &&
                  args[0]->type() == Type::of<uint>() &&
                  args[1]->type() == Type::of<uint>() &&
                  args[2]->type() == Type::of<int>())) [[unlikely]] {
                LUISA_ERROR("DOT4X8/DOT4X8_SU expect (uint a, uint b, int acc) and return int.");
            }
            break;
        }
        case CallOp::DOT4X8_U: {
            // The unsigned shape keeps the accumulator and the result unsigned
            // so that no implicit reinterpretation is needed anywhere.
            if (!(return_type == Type::of<uint>() &&
                  args.size() == 3u &&
                  args[0]->type() == Type::of<uint>() &&
                  args[1]->type() == Type::of<uint>() &&
                  args[2]->type() == Type::of<uint>())) [[unlikely]] {
                LUISA_ERROR("DOT4X8_U expects (uint a, uint b, uint acc) and returns uint.");
            }
            break;
        }
        case CallOp::SIN_2PI:
        case CallOp::COS_2PI: {
            // Cyclic trig: sin/cos(2*pi*x) on float32 scalar/vector.
            auto *arg_type = args.size() == 1u ? args[0]->type() : nullptr;
            if (!(arg_type != nullptr &&
                  (arg_type->is_float32() || arg_type->is_float32_vector()) &&
                  return_type == arg_type)) [[unlikely]] {
                LUISA_ERROR(
                    "SIN_2PI/COS_2PI expect one float32 scalar or float2/3/4 "
                    "argument and return the same type.");
            }
            break;
        }
        case CallOp::SINCOS_2PI: {
            // Cyclic trig: returns {sin(2*pi*x), cos(2*pi*x)}.
            if (!(return_type == Type::of<float2>() &&
                  args.size() == 1u &&
                  args[0]->type() == Type::of<float>())) [[unlikely]] {
                LUISA_ERROR("SINCOS_2PI expects (float x) and returns float2.");
            }
            break;
        }
        case CallOp::CUDA_PREFETCH_L2: {
            // CUDA-only L2 prefetch hint on a 64-bit device address.
            if (!(return_type == Type::of<void>() &&
                  args.size() == 1u &&
                  args[0]->type()->is_uint64())) [[unlikely]] {
                LUISA_ERROR("CUDA_PREFETCH_L2 expects (uint64 address) and returns void.");
            }
            break;
        }
        case CallOp::CUDA_SET_MAX_NREG: {
            // CUDA-only sm_90+ warpgroup register reallocation. Both operands
            // must be compile-time literal constants: the PTX instruction takes
            // an immediate register count, so a runtime value cannot be lowered.
            auto *count_type = args.size() == 2u ? args[0]->type() : nullptr;
            auto *increase_type = args.size() == 2u ? args[1]->type() : nullptr;
            if (!(return_type == Type::of<void>() &&
                  args.size() == 2u &&
                  count_type != nullptr && count_type->is_uint32() &&
                  increase_type != nullptr && increase_type->is_bool() &&
                  args[0]->tag() == Expression::Tag::LITERAL &&
                  args[1]->tag() == Expression::Tag::LITERAL)) [[unlikely]] {
                LUISA_ERROR(
                    "CUDA_SET_MAX_NREG expects (literal uint count, literal bool increase) "
                    "and returns void.");
            }
            auto count = static_cast<const LiteralExpr *>(args[0])->value();
            auto increase = static_cast<const LiteralExpr *>(args[1])->value();
            if (!(luisa::holds_alternative<uint>(count) &&
                  luisa::holds_alternative<bool>(increase))) [[unlikely]] {
                LUISA_ERROR(
                    "CUDA_SET_MAX_NREG expects a uint count and a bool increase literal.");
            }
            auto count_value = luisa::get<uint>(count);
            if (count_value < 24u || count_value > 256u || count_value % 8u != 0u) [[unlikely]] {
                LUISA_ERROR(
                    "CUDA_SET_MAX_NREG register count {} is invalid: it must be a "
                    "multiple of 8 in [24, 256].",
                    count_value);
            }
            break;
        }
        case CallOp::WARP_CLUSTERED_SUM:
        case CallOp::WARP_CLUSTERED_PRODUCT:
        case CallOp::WARP_CLUSTERED_MIN:
        case CallOp::WARP_CLUSTERED_MAX:
        case CallOp::WARP_CLUSTERED_BIT_AND:
        case CallOp::WARP_CLUSTERED_BIT_OR:
        case CallOp::WARP_CLUSTERED_BIT_XOR: {
            // Clustered reductions need a compile-time power-of-two cluster size.
            auto *value_type = args.size() == 2u ? args[0]->type() : nullptr;
            auto *cluster_type = args.size() == 2u ? args[1]->type() : nullptr;
            if (!(value_type != nullptr && return_type == value_type &&
                  value_type->is_scalar_or_vector() &&
                  !value_type->is_bool_or_bool_vector() &&
                  cluster_type != nullptr && cluster_type->is_uint32() &&
                  args[1]->tag() == Expression::Tag::LITERAL)) [[unlikely]] {
                LUISA_ERROR(
                    "WARP_CLUSTERED_* expects (value, literal uint cluster_size) "
                    "and returns the value type.");
            }
            auto cluster_size_literal = static_cast<const LiteralExpr *>(args[1])->value();
            if (!luisa::holds_alternative<uint>(cluster_size_literal)) [[unlikely]] {
                LUISA_ERROR("WARP_CLUSTERED_* expects a uint cluster_size literal.");
            }
            auto cluster_size = luisa::get<uint>(cluster_size_literal);
            if (cluster_size < 1u || cluster_size > 128u ||
                (cluster_size & (cluster_size - 1u)) != 0u) [[unlikely]] {
                LUISA_ERROR(
                    "WARP_CLUSTERED_* cluster size {} must be a power of two in [1, 128].",
                    cluster_size);
            }
            break;
        }
        case CallOp::WARP_ROTATE: {
            // Rotate accepts an optional compile-time power-of-two cluster size
            // (0 means full-subgroup rotation).
            auto *value_type = args.size() >= 2u ? args[0]->type() : nullptr;
            auto valid = (args.size() == 2u || args.size() == 3u) &&
                         value_type != nullptr && return_type == value_type &&
                         (value_type->is_scalar() || value_type->is_vector() ||
                          value_type->is_matrix()) &&
                         args[1]->type() != nullptr && args[1]->type()->is_uint32();
            if (!valid) [[unlikely]] {
                LUISA_ERROR(
                    "WARP_ROTATE expects (value, uint delta[, literal uint cluster_size]) "
                    "and returns the value type.");
            }
            if (args.size() == 3u) {
                auto *cluster_type = args[2]->type();
                if (!(cluster_type != nullptr && cluster_type->is_uint32() &&
                      args[2]->tag() == Expression::Tag::LITERAL)) [[unlikely]] {
                    LUISA_ERROR("WARP_ROTATE cluster_size must be a literal uint.");
                }
                auto cluster_size_literal = static_cast<const LiteralExpr *>(args[2])->value();
                if (!luisa::holds_alternative<uint>(cluster_size_literal)) [[unlikely]] {
                    LUISA_ERROR("WARP_ROTATE cluster_size must be a uint literal.");
                }
                auto cluster_size = luisa::get<uint>(cluster_size_literal);
                if (!(cluster_size == 0u ||
                      (cluster_size >= 1u && cluster_size <= 128u &&
                       (cluster_size & (cluster_size - 1u)) == 0u))) [[unlikely]] {
                    LUISA_ERROR(
                        "WARP_ROTATE cluster size {} must be 0 or a power of two in [1, 128].",
                        cluster_size);
                }
            }
            break;
        }
          case CallOp::SYNCHRONIZE_SUBGROUP: {
              if (!(return_type == Type::of<void>() && args.empty())) [[unlikely]] {
                  LUISA_ERROR("SYNCHRONIZE_SUBGROUP expects no arguments and returns void.");
              }
              break;
          }
          case CallOp::EXPECT: {
              auto valid = args.size() == 2u && return_type != nullptr &&
                           args[0]->type() == return_type &&
                           args[1]->type() == return_type &&
                           (return_type->is_bool_or_bool_vector() ||
                            return_type->is_int_or_int_vector() ||
                            return_type->is_uint_or_uint_vector());
              if (!valid) [[unlikely]] {
                  LUISA_ERROR(
                      "EXPECT expects (value, expected) with identical scalar or "
                      "vector bool/integer types and returns the value type.");
              }
              break;
          }
          default: break;
      }
  }

}// namespace luisa::compute
