#include <luisa/core/logging.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/ast/external_function.h>
#include <luisa/ast/statement.h>
#include <luisa/ast/function.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/special_register.h>
#include <luisa/xir/metadata/comment.h>
#include <luisa/xir/metadata/coro_spawn.h>
#include <luisa/xir/metadata/curve_basis.h>
#include <luisa/xir/metadata/no_inline.h>
#include <luisa/xir/metadata/signature_constraint.h>
#include <luisa/xir/translators/ast2xir.h>

#include <luisa/ast/function_builder.h>
#include "ast2xir_inline_ray_query.h"
#include "ast_xir_cache_clone.h"

namespace luisa::compute::xir {

namespace detail {

// Device-side CUDA graph control (CUDA device runtime, CUDA 12.0+; see
// cuda_device_graph.h). ast/op.h documents the whole CUDA-only block as
// "carried through to the CUDA AST backend and rejected by every other
// backend/host path", so these ops must be reported as a capability boundary
// rather than as a missing XIR feature.
// Note: the CUDA 13.5 hardware operations (SIN_2PI/COS_2PI/SINCOS_2PI,
// CUDA_PREFETCH_L2, CUDA_SET_MAX_NREG) are deliberately *not* listed here:
// unlike the graph control block they have dedicated XIR instructions
// (ArithmeticOp::SIN_2PI/COS_2PI/SINCOS_2PI, ThreadGroupOp::PREFETCH_L2/
// SET_MAX_NREG), so AST->XIR translates them and every backend lowers them
// on its own: the cyclic trig ops are portable (each dialect emits the
// sin/cos(2*pi*x) sequence when the target has no 2pi form), while the L2
// prefetch and register-reallocation hints stay CUDA-only and are rejected
// by the per-backend dialect support matrix.
[[nodiscard]] constexpr auto is_cuda_graph_control_call(CallOp op) noexcept {
    switch (op) {
        case CallOp::GRAPH_SET_CONDITIONAL:
        case CallOp::GRAPH_LAUNCH:
        case CallOp::GET_CURRENT_GRAPH_EXEC:
        case CallOp::GRAPH_NODE_SET_PARAM:
        case CallOp::GRAPH_NODE_SET_GRID_DIM:
        case CallOp::GRAPH_NODE_SET_ENABLED:
        case CallOp::GRID_DEPENDENCY_SYNCHRONIZE:
        case CallOp::TRIGGER_PROGRAMMATIC_LAUNCH_COMPLETION: return true;
        default: return false;
    }
}

}// namespace detail

class AST2XIRContext {

public:
    struct BreakContinueTarget {
        BasicBlock *break_target{nullptr};
        BasicBlock *continue_target{nullptr};
    };

    class VariableBindings {

    private:
        // Variable equality is exactly UID equality, and FunctionBuilder
        // assigns UIDs monotonically within one function. Current instances
        // are function-local, so a direct UID index is the complete key; null
        // slots represent builtin-variable gaps that are resolved separately.
        luisa::vector<Value *> _values;

    public:
        [[nodiscard]] Value *lookup(Variable variable) const noexcept {
            auto uid = static_cast<size_t>(variable.uid());
            return uid < _values.size() ? _values[uid] : nullptr;
        }

        [[nodiscard]] bool contains(Variable variable) const noexcept {
            return lookup(variable) != nullptr;
        }

        [[nodiscard]] Value *bind(Variable variable,
                                  Value *value) noexcept {
            LUISA_ASSERT(value != nullptr,
                         "Cannot bind an AST variable to a null XIR value.");
            auto uid = static_cast<size_t>(variable.uid());
            if (uid >= _values.size()) {
                _values.resize(uid + 1u, nullptr);
            }
            LUISA_ASSERT(
                _values[uid] == nullptr,
                "AST variable UID {} was bound more than once in one function.",
                variable.uid());
            _values[uid] = value;
            return value;
        }
    };

    struct Current {
        FunctionDefinition *f{nullptr};
        const ASTFunction *ast{nullptr};
        const Statement *rq{nullptr};
        BreakContinueTarget break_continue_target;
        VariableBindings variables;
        luisa::vector<const CommentStmt *> comments;
        detail::InlineRayQueryASTLoopMap inline_ray_query_loops;
    };

    struct TypedLiteral {
        const Type *type;
        LiteralExpr::Value value;

        [[nodiscard]] bool operator==(const TypedLiteral &rhs) const noexcept {
            return this->type == rhs.type &&
                   this->value.index() == rhs.value.index() &&
                   luisa::visit(
                       [&rhs_variant = rhs.value]<typename T>(T lhs) noexcept -> bool {
                           auto rhs = luisa::get<T>(rhs_variant);
                           if constexpr (luisa::is_scalar_v<T>) {
                               return lhs == rhs;
                           } else if constexpr (luisa::is_vector_v<T>) {
                               return luisa::all(lhs == rhs);
                           } else if constexpr (luisa::is_matrix_v<T>) {
                               for (auto i = 0u; i < luisa::matrix_dimension_v<T>; i++) {
                                   if (!all(lhs[i] == rhs[i])) { return false; }
                               }
                               return true;
                           }
                           LUISA_ERROR_WITH_LOCATION("Unexpected literal type.");
                       },
                       this->value);
        }

        [[nodiscard]] uint64_t hash() const noexcept {
            auto hv = luisa::visit(
                []<typename T>(T v) noexcept {
                    return hash_value(v);
                },
                value);
            return hash_combine({type->hash(), hv});
        }
    };

private:
    [[maybe_unused]] AST2XIRConfig _config;
    luisa::unique_ptr<Module> _module;
    luisa::unordered_map<const compute::detail::FunctionBuilder *, Function *> _generated_functions;
    luisa::unique_ptr<AstXirCacheCloner> _cache_importer;
    // Importer memoization keys refer to immutable source values.
    luisa::vector<luisa::shared_ptr<const FunctionDefinition>> _cache_owners;
    luisa::unordered_map<uint64_t, Function *> _generated_callable_definitions;
    luisa::unordered_map<uint64_t, ExternalFunction *> _generated_external_functions;
    luisa::unordered_map<const Type *, ExternalFunction *> _cpu_custom_functions;
    luisa::unordered_map<ConstantData, Constant *> _generated_constants;
    luisa::unordered_map<TypedLiteral, Constant *> _generated_literals;
    luisa::unordered_map<const Type *, Constant *> _generated_zero_constants;
    luisa::unordered_map<const Type *, Constant *> _generated_one_constants;
    Current _current;
    uint32_t _spawn_counter{0u};

private:
    void _prepare_inline_ray_query_loops() noexcept {
        _current.inline_ray_query_loops.clear();
        if (_config.preserve_inline_ray_query_loops &&
            _current.ast->direct_builtin_callables().test(
                CallOp::RAY_QUERY_PROCEED)) {
            static_cast<void>(detail::analyze_inline_ray_query_ast(
                _current.ast->body(),
                _current.inline_ray_query_loops));
        }
    }

    [[nodiscard]] Value *_translate_unary_expr(XIRBuilder &b, const UnaryExpr *expr) noexcept {
        auto operand = _translate_expression(b, expr->operand(), true);
        if (expr->op() == UnaryOp::PLUS) { return operand; }// +x is just x in SSA
        // matrices need special handling
        if (operand->type()->is_matrix()) {
            switch (expr->op()) {
                case UnaryOp::MINUS: return b.call(expr->type(), ArithmeticOp::MATRIX_COMP_NEG, {operand});
                default: break;
            }
            LUISA_ERROR_WITH_LOCATION("Invalid unary operation.");
        }
        // normal cases
        auto op = [unary_op = expr->op()] {
            switch (unary_op) {
                case UnaryOp::MINUS: return ArithmeticOp::UNARY_MINUS;
                case UnaryOp::NOT: return ArithmeticOp::UNARY_BIT_NOT;
                case UnaryOp::BIT_NOT: return ArithmeticOp::UNARY_BIT_NOT;
                default: break;
            }
            LUISA_ERROR_WITH_LOCATION("Unexpected unary operation.");
        }();
        if (expr->op() == UnaryOp::NOT) {
            LUISA_DEBUG_ASSERT(expr->type()->is_bool() || expr->type()->is_bool_vector(),
                               "Invalid type for logical not operation.");
            operand = _type_cast_if_necessary(b, expr->type(), operand);
        } else {
            operand = _type_cast_if_necessary(b, expr->type(), operand);
        }
        return b.call(expr->type(), op, {operand});
    }

    [[nodiscard]] Value *_type_cast_if_necessary(XIRBuilder &b, const Type *type, Value *value) noexcept {
        // no cast needed
        if (type == value->type()) { return value; }
        // scalar to scalar cast
        if (value->type()->is_scalar() && type->is_scalar()) {
            return b.static_cast_(type, value);
        }
        // clangcxx also constructs shader vectors from scalars packed in arrays.
        if (type->is_vector() && (value->type()->is_vector() ||
                                 (value->type()->is_array() && value->type()->element()->is_scalar()))) {
            LUISA_ASSERT(value->type()->dimension() >= type->dimension(), "Vector cast dimension mismatch.");
            auto value_elem_type = value->type()->element();
            luisa::fixed_vector<Value *, 4u> elements;
            for (auto i = 0u; i < type->dimension(); i++) {
                auto idx = _translate_constant_access_index(i);
                auto elem = b.call(value_elem_type, ArithmeticOp::EXTRACT, {value, idx});
                elements.emplace_back(b.static_cast_if_necessary(type->element(), elem));
            }
            return b.call(type, ArithmeticOp::AGGREGATE, elements);
        }
        // scalar to vector cast
        if (value->type()->is_scalar() && type->is_vector()) {
            value = b.static_cast_if_necessary(type->element(), value);
            luisa::fixed_vector<Value *, 4u> elements;
            for (auto i = 0u; i < type->dimension(); i++) { elements.emplace_back(value); }
            return b.call(type, ArithmeticOp::AGGREGATE, elements);
        }
        // Unsupported implicit cast (e.g., vector->scalar, matrix->scalar).
        // Return the value as-is; callers like alu_call may request casts based on
        // return type rather than operand type, but the value already has the correct
        // operand type for the operation.
        return value;
    }

    [[nodiscard]] Value *_translate_binary_expr(XIRBuilder &b, const BinaryExpr *expr) noexcept {
        auto type_promotion = promote_types(expr->op(), expr->lhs()->type(), expr->rhs()->type());
        auto op = [binary_op = expr->op(), lhs = expr->lhs(), rhs = expr->rhs()] {
            auto has_matrix = lhs->type()->is_matrix() || rhs->type()->is_matrix();
            switch (binary_op) {
                case BinaryOp::ADD: return has_matrix ? ArithmeticOp::MATRIX_COMP_ADD : ArithmeticOp::BINARY_ADD;
                case BinaryOp::SUB: return has_matrix ? ArithmeticOp::MATRIX_COMP_SUB : ArithmeticOp::BINARY_SUB;
                case BinaryOp::MUL: {
                    if ((lhs->type()->is_matrix() && (rhs->type()->is_matrix() || rhs->type()->is_vector())) ||
                        (lhs->type()->is_vector() && rhs->type()->is_matrix())) {
                        return ArithmeticOp::MATRIX_LINALG_MUL;
                    }
                    return has_matrix ? ArithmeticOp::MATRIX_COMP_MUL : ArithmeticOp::BINARY_MUL;
                }
                case BinaryOp::DIV: return has_matrix ? ArithmeticOp::MATRIX_COMP_DIV : ArithmeticOp::BINARY_DIV;
                case BinaryOp::MOD: return ArithmeticOp::BINARY_MOD;
                case BinaryOp::BIT_AND: return ArithmeticOp::BINARY_BIT_AND;
                case BinaryOp::BIT_OR: return ArithmeticOp::BINARY_BIT_OR;
                case BinaryOp::BIT_XOR: return ArithmeticOp::BINARY_BIT_XOR;
                case BinaryOp::SHL: return ArithmeticOp::BINARY_SHIFT_LEFT;
                case BinaryOp::SHR: return ArithmeticOp::BINARY_SHIFT_RIGHT;
                case BinaryOp::AND: return ArithmeticOp::BINARY_BIT_AND;
                case BinaryOp::OR: return ArithmeticOp::BINARY_BIT_OR;
                case BinaryOp::LESS: return ArithmeticOp::BINARY_LESS;
                case BinaryOp::GREATER: return ArithmeticOp::BINARY_GREATER;
                case BinaryOp::LESS_EQUAL: return ArithmeticOp::BINARY_LESS_EQUAL;
                case BinaryOp::GREATER_EQUAL: return ArithmeticOp::BINARY_GREATER_EQUAL;
                case BinaryOp::EQUAL: return ArithmeticOp::BINARY_EQUAL;
                case BinaryOp::NOT_EQUAL: return ArithmeticOp::BINARY_NOT_EQUAL;
            }
            LUISA_ERROR_WITH_LOCATION("Unexpected binary operation.");
        }();
        auto lhs = _translate_expression(b, expr->lhs(), true);
        auto rhs = _translate_expression(b, expr->rhs(), true);
        if (expr->op() == BinaryOp::AND || expr->op() == BinaryOp::OR) {
            LUISA_DEBUG_ASSERT(type_promotion.result->is_bool() ||
                                   type_promotion.result->is_bool_vector(),
                               "Invalid type promotion result type for binary logic operator: {}.",
                               type_promotion.result->description());
            lhs = b.static_cast_if_necessary(type_promotion.result, lhs);
            rhs = b.static_cast_if_necessary(type_promotion.result, rhs);
        } else {
            lhs = _type_cast_if_necessary(b, type_promotion.lhs, lhs);
            rhs = _type_cast_if_necessary(b, type_promotion.rhs, rhs);
        }
        auto result = b.call(type_promotion.result, op, {lhs, rhs});
        return _type_cast_if_necessary(b, expr->type(), result);
    }

    [[nodiscard]] Value *_translate_constant_access_index(uint32_t i) noexcept {
        auto key = TypedLiteral{Type::of<uint32_t>(), LiteralExpr::Value{i}};
        return _translate_typed_literal(key);
    }

    [[nodiscard]] Value *_collect_access_indices(XIRBuilder &b, const Expression *expr, luisa::fixed_vector<Value *, 16u> &rev_indices) noexcept {
        switch (expr->tag()) {
            case Expression::Tag::MEMBER: {
                auto member_expr = static_cast<const MemberExpr *>(expr);
                if (member_expr->is_swizzle() && member_expr->swizzle_size() != 1u) { break; }
                auto member_index = _translate_constant_access_index(member_expr->is_swizzle() ? member_expr->swizzle_index(0u) : member_expr->member_index());
                rev_indices.emplace_back(member_index);
                return _collect_access_indices(b, member_expr->self(), rev_indices);
            }
            case Expression::Tag::ACCESS: {
                auto access_expr = static_cast<const AccessExpr *>(expr);
                auto index = _translate_expression(b, access_expr->index(), true);
                // XIR aggregate indices use 32-bit integers. C++ containers
                // also use size_t for in-range element indices.
                if (!index->type()->is_int() && !index->type()->is_uint()) {
                    index = b.static_cast_if_necessary(Type::of<uint32_t>(), index);
                }
                rev_indices.emplace_back(index);
                return _collect_access_indices(b, access_expr->range(), rev_indices);
            }
            default: break;
        }
        return _translate_expression(b, expr, false);
    }

    [[nodiscard]] Value *_translate_member_or_access_expr(XIRBuilder &b, const Expression *expr, bool load_lval) noexcept {
        luisa::fixed_vector<Value *, 16u> args;
        auto base = _collect_access_indices(b, expr, args);
        if (base->is_lvalue()) {
            std::reverse(args.begin(), args.end());
            auto elem = b.gep(expr->type(), base, args);
            return load_lval ? static_cast<Value *>(b.load(expr->type(), elem)) :
                               static_cast<Value *>(elem);
        }
        args.emplace_back(base);
        std::reverse(args.begin(), args.end());
        return b.call(expr->type(), ArithmeticOp::EXTRACT, args);
    }

    [[nodiscard]] Value *_translate_member_expr(XIRBuilder &b, const MemberExpr *expr, bool load_lval) noexcept {
        if (expr->is_swizzle()) {
            if (expr->swizzle_size() == 1u) {
                auto v = _translate_expression(b, expr->self(), load_lval);
                auto index = _translate_constant_access_index(expr->swizzle_index(0));
                if (v->is_lvalue()) {
                    LUISA_ASSERT(!load_lval, "Unexpected lvalue swizzle.");
                    return b.gep(expr->type(), v, {index});
                }
                return b.call(expr->type(), ArithmeticOp::EXTRACT, {v, index});
            }
            luisa::fixed_vector<Value *, 5u> args;
            auto v = _translate_expression(b, expr->self(), true);
            args.emplace_back(v);
            for (auto i = 0u; i < expr->swizzle_size(); i++) {
                auto index = expr->swizzle_index(i);
                args.emplace_back(_translate_constant_access_index(index));
            }
            return b.call(expr->type(), ArithmeticOp::SHUFFLE, args);
        }
        return _translate_member_or_access_expr(b, expr, load_lval);
    }

    [[nodiscard]] Value *_translate_typed_literal(TypedLiteral key) noexcept {
        auto [iter, just_inserted] = _generated_literals.try_emplace(key, nullptr);
        if (just_inserted) {
            iter->second = luisa::visit(
                [this, t = key.type]<typename T>(T v) noexcept {
                    LUISA_ASSERT(t == Type::of<T>(), "Literal type mismatch.");
                    return _module->create_constant(t, &v);
                },
                key.value);
        }
        return iter->second;
    }

    [[nodiscard]] Value *_translate_literal_expr(const LiteralExpr *expr) noexcept {
        auto key = TypedLiteral{expr->type(), expr->value()};
        return _translate_typed_literal(key);
    }

    [[nodiscard]] Value *_translate_builtin_variable(Variable ast_var) noexcept {
        LUISA_ASSERT(ast_var.is_builtin(), "Unresolved variable reference.");
        auto r = [m = this->_module.get(), tag = ast_var.tag()]() noexcept -> SpecialRegister * {
            switch (tag) {
                case Variable::Tag::THREAD_ID: return m->create_thread_id();
                case Variable::Tag::BLOCK_ID: return m->create_block_id();
                case Variable::Tag::DISPATCH_ID: return m->create_dispatch_id();
                case Variable::Tag::DISPATCH_SIZE: return m->create_dispatch_size();
                case Variable::Tag::KERNEL_ID: return m->create_kernel_id();
                case Variable::Tag::WARP_LANE_COUNT: return m->create_warp_size();
                case Variable::Tag::WARP_LANE_ID: return m->create_warp_lane_id();
                case Variable::Tag::SUBGROUP_COUNT: return m->create_subgroup_count();
                case Variable::Tag::SUBGROUP_ID: return m->create_subgroup_id();
                case Variable::Tag::WARP_LANE_MASK_EQ: return m->create_warp_lane_mask_eq();
                case Variable::Tag::WARP_LANE_MASK_GE: return m->create_warp_lane_mask_ge();
                case Variable::Tag::WARP_LANE_MASK_GT: return m->create_warp_lane_mask_gt();
                case Variable::Tag::WARP_LANE_MASK_LE: return m->create_warp_lane_mask_le();
                case Variable::Tag::WARP_LANE_MASK_LT: return m->create_warp_lane_mask_lt();
                case Variable::Tag::RASTER_BARYCENTRICS: return m->create_bary_centrics();
                case Variable::Tag::RASTER_OBJECT_ID: return m->create_object_id();
                case Variable::Tag::RASTER_FRONT_FACING: return m->create_front_facing();
                case Variable::Tag::RASTER_BASE_INSTANCE: return m->create_base_instance();
                default: break;
            }
            LUISA_ERROR_WITH_LOCATION("Unexpected variable type.");
        }();
        LUISA_ASSERT(r->type() == ast_var.type(), "Special register {} type mismatch: {} vs {}.",
                     xir::to_string(r->derived_special_register_tag()),
                     r->type()->description(), ast_var.type()->description());
        return r;
    }

    [[nodiscard]] Value *_translate_ref_expr(XIRBuilder &b, const RefExpr *expr, bool load_lval) noexcept {
        auto ast_var = expr->variable();
        LUISA_ASSERT(ast_var.type() == expr->type(), "Variable type mismatch.");
        if (auto var = _current.variables.lookup(ast_var)) {
            // Cooperative vector/matrix references are represented as plain
            // uint32 byte offsets in XIR; the static reference metadata is
            // attached to the cooperative operation call sites instead.
            auto load_type = ast_var.type()->is_cooperative_vector_ref() ||
                                     ast_var.type()->is_cooperative_matrix_ref() ?
                                 Type::of<uint32_t>() :
                                 expr->type();
            return load_lval && var->is_lvalue() ? b.load(load_type, var) : var;
        }
        return _translate_builtin_variable(ast_var);
    }

    [[nodiscard]] Value *_translate_constant_expr(const ConstantExpr *expr) noexcept {
        auto c = expr->data();
        auto [iter, just_inserted] = _generated_constants.try_emplace(c, nullptr);
        if (just_inserted) {
            iter->second = _module->create_constant(c.type(), c.raw());
        }
        return iter->second;
    }

    [[nodiscard]] Value *_translate_call_expr(XIRBuilder &b, const CallExpr *expr) noexcept {
        if (expr->is_external()) {
            auto ast = expr->external();
            auto f = add_external_function(*ast);
            LUISA_ASSERT(f->type() == expr->type() ||
                             (f->type() == Type::of<void>() && expr->type() == nullptr),
                         "External function '{}' return type mismatch.", ast->name());
            auto ast_args = expr->arguments();
            auto arg_types = ast->argument_types();
            auto arg_usages = ast->argument_usages();
            LUISA_ASSERT(ast_args.size() == arg_types.size() &&
                             ast_args.size() == arg_usages.size(),
                         "External function '{}' argument count mismatch.", ast->name());
            luisa::fixed_vector<Value *, 16u> args;
            args.reserve(ast_args.size());
            for (auto i = 0u; i < ast_args.size(); i++) {
                auto arg_type = arg_types[i];
                auto usage = arg_usages[i];
                LUISA_ASSERT(ast_args[i]->type() == arg_type,
                             "External function '{}' argument {} type mismatch: expected '{}', got '{}'.",
                             ast->name(), i, arg_type->description(),
                             ast_args[i]->type()->description());
                auto writes = (to_underlying(usage) & to_underlying(Usage::WRITE)) != 0u;
                // Resources already carry reference semantics in XIR. Ordinary
                // write/inout parameters and opaque backend values use XIR references.
                auto by_ref = !arg_type->is_resource() && (writes || arg_type->is_custom());
                auto arg = _translate_expression(
                    b, ast_args[i], !by_ref && !arg_type->is_resource());
                LUISA_ASSERT(!by_ref || arg->is_lvalue(),
                             "External function '{}' argument {} must be an lvalue.",
                             ast->name(), i);
                args.emplace_back(arg);
            }
            return b.call(f->type(), f, args);
        }
        if (expr->is_custom()) {
            auto ast = expr->custom();
            auto f = add_function(ast);
            LUISA_ASSERT((f->type() == nullptr) == (expr->type() == nullptr),
                         "Call to '{}' has an invalid void return type.", ast.debug_name());
            auto ast_args = expr->arguments();
            LUISA_ASSERT(ast_args.size() == f->arguments().count_size(),
                         "Custom function argument count mismatch.");
            luisa::fixed_vector<Value *, 16u> args;
            args.reserve(expr->arguments().size());
            struct SwizzleReference {
                Value *base;
                Value *temporary;
                luisa::fixed_vector<Value *, 4u> indices;
            };
            luisa::fixed_vector<SwizzleReference, 4u> writebacks;
            auto formal = f->arguments().begin();
            auto argument_index = 0u;
            for (auto ast_arg : ast_args) {
                // Opaque/custom AST arguments may use a resource-shaped AST
                // variable (for example IndirectDispatchBuffer) while XIR
                // deliberately represents them as reference arguments. The
                // XIR callee ABI is therefore the authoritative load/lvalue
                // boundary, just as it is for external calls above.
                Value *arg = nullptr;
                if ((*formal)->is_reference() && ast_arg->tag() == Expression::Tag::MEMBER &&
                    static_cast<const MemberExpr *>(ast_arg)->is_swizzle() &&
                    static_cast<const MemberExpr *>(ast_arg)->swizzle_size() > 1u) {
                    // A multi-component swizzle is a value, not an addressable
                    // subobject. Materialize the callable's copy-in/copy-out
                    // reference and capture its base (including dynamic access
                    // indices) exactly once. Compose nested swizzles first.
                    auto member = static_cast<const MemberExpr *>(ast_arg);
                    luisa::fixed_vector<uint32_t, 4u> component_indices;
                    for (auto i = 0u; i < member->swizzle_size(); i++) {
                        component_indices.emplace_back(member->swizzle_index(i));
                    }
                    auto self = member->self();
                    while (self->tag() == Expression::Tag::MEMBER) {
                        auto parent = static_cast<const MemberExpr *>(self);
                        if (!parent->is_swizzle()) { break; }
                        for (auto &index : component_indices) { index = parent->swizzle_index(index); }
                        self = parent->self();
                    }
                    auto base = _translate_expression(b, self, false);
                    luisa::fixed_vector<Value *, 4u> indices;
                    luisa::fixed_vector<Value *, 5u> gather;
                    gather.emplace_back(base->is_lvalue() ? b.load(base->type(), base) : base);
                    for (auto index : component_indices) {
                        auto value = _translate_constant_access_index(index);
                        indices.emplace_back(value);
                        gather.emplace_back(value);
                    }
                    arg = b.alloca_local(ast_arg->type());
                    b.store(arg, b.call(ast_arg->type(), ArithmeticOp::SHUFFLE, gather));
                    auto usage = ast.variable_usage(ast.arguments()[argument_index].uid());
                    if (base->is_lvalue() && (to_underlying(usage) & to_underlying(Usage::WRITE)) != 0u) {
                        writebacks.emplace_back(SwizzleReference{base, arg, std::move(indices)});
                    }
                } else {
                    arg = _translate_expression(b, ast_arg, !(*formal)->is_reference());
                    if ((*formal)->is_value()) {
                        arg = _type_cast_if_necessary(b, (*formal)->type(), arg);
                    }
                    // clangcxx can bind an implicit object or a const reference
                    // to a temporary. Give the value addressable storage for
                    // the duration of the call.
                    if ((*formal)->is_reference() && !arg->is_lvalue() &&
                        arg->type() == (*formal)->type() && !arg->type()->is_resource()) {
                        auto temporary = b.alloca_local(arg->type());
                        b.store(temporary, arg);
                        arg = temporary;
                    }
                }
                args.emplace_back(arg);
                ++formal;
                ++argument_index;
            }
            auto result = b.call(f->type(), f, args);
            for (auto &&writeback : writebacks) {
                auto value = b.load(writeback.temporary->type(), writeback.temporary);
                auto element_type = value->type()->element();
                for (auto i = 0u; i < writeback.indices.size(); i++) {
                    auto element = b.call(element_type, ArithmeticOp::EXTRACT,
                                          {value, _translate_constant_access_index(i)});
                    b.store(b.gep(element_type, writeback.base, {writeback.indices[i]}), element);
                }
            }
            // Complete copy-out before the caller consumes the result, e.g.
            // an assignment to a component overlapping the swizzle argument.
            if (expr->type() != nullptr && result->type() != expr->type()) {
                auto converted = _type_cast_if_necessary(b, expr->type(), result);
                LUISA_ASSERT(converted->type() == expr->type(), "Call to '{}' returns '{}' but expects '{}'.",
                             ast.debug_name(), result->type()->description(), expr->type()->description());
                return converted;
            }
            return result;
        }
        auto ast_op = expr->op();
        auto bindless_access = BindlessResourceAccess{
            .typed = is_typed_bindless_resource_call(ast_op),
            .uniform = is_uniform_bindless_resource_call(ast_op)};
        auto canonical_op = canonical_bindless_resource_call(ast_op);
        auto canonical_op_value = luisa::to_underlying(canonical_op);
        auto is_bindless_call =
            canonical_op_value >= luisa::to_underlying(
                                      CallOp::BINDLESS_TEXTURE2D_SAMPLE) &&
            canonical_op_value <= luisa::to_underlying(
                                      CallOp::BINDLESS_BUFFER_ADDRESS);
        auto alu_call = [&](ArithmeticOp target_op, size_t convert_operands = 0u) noexcept {
            luisa::fixed_vector<Value *, 16u> args;
            args.reserve(expr->arguments().size());
            for (auto ast_arg : expr->arguments()) {
                auto arg = _translate_expression(b, ast_arg, true);
                args.emplace_back(args.size() < convert_operands ?
                                      _type_cast_if_necessary(b, expr->type(), arg) : arg);
            }
            return b.call(expr->type(), target_op, args);
        };
        auto same_type_unary_alu_call = [&](ArithmeticOp target_op) noexcept {
            LUISA_ASSERT(expr->arguments().size() == 1u,
                         "Unary arithmetic operation expects one argument.");
            auto arg = _translate_expression(b, expr->arguments().front(), true);
            arg = _type_cast_if_necessary(b, expr->type(), arg);
            return b.call(expr->type(), target_op, {arg});
        };
        auto cta_call = [&](ThreadGroupOp target_op) noexcept {
            luisa::fixed_vector<Value *, 16u> args;
            args.reserve(expr->arguments().size());
            for (auto ast_arg : expr->arguments()) {
                auto arg = _translate_expression(b, ast_arg, true);
                args.emplace_back(arg);
            }
            return b.call(expr->type(), target_op, args);
        };
        // Warp lane indices are uint32 in XIR. The DSL casts them already,
        // but manually built ASTs may carry another scalar integral type, so
        // normalize defensively at the AST-to-XIR boundary.
        auto cta_call_uint32_lane_at = [&](ThreadGroupOp target_op, size_t lane_index) noexcept {
            luisa::fixed_vector<Value *, 16u> args;
            args.reserve(expr->arguments().size());
            for (auto i = 0u; i < expr->arguments().size(); i++) {
                auto arg = _translate_expression(b, expr->arguments()[i], true);
                if (i == lane_index && arg->type() != nullptr &&
                    arg->type()->is_scalar() &&
                    arg->type() != Type::of<uint32_t>()) {
                    arg = b.static_cast_(Type::of<uint32_t>(), arg);
                }
                args.emplace_back(arg);
            }
            return b.call(expr->type(), target_op, args);
        };
        auto resource_call = [&]<typename ResourceOp>(ResourceOp target_op) noexcept {
            static_assert(std::is_same_v<ResourceOp, ResourceQueryOp> ||
                          std::is_same_v<ResourceOp, ResourceReadOp> ||
                          std::is_same_v<ResourceOp, ResourceWriteOp>);
            LUISA_ASSERT(!expr->arguments().empty(), "Resource call requires at least one argument.");
            // Coroutine frame accesses are marked by a pending AST comment
            // emitted immediately before the ByteBuffer expression. Consume
            // it before translating arguments, so a nested ordinary buffer read
            // cannot consume the marker belonging to the outer frame write.
            constexpr luisa::string_view frame_raw_comment =
                "luisa.coro.frame.raw";
            auto consume_frame_raw_comment = [&]() noexcept {
                for (auto iter = _current.comments.begin();
                     iter != _current.comments.end(); ++iter) {
                    if ((*iter)->comment() == frame_raw_comment) {
                        _current.comments.erase(iter);
                        return true;
                    }
                }
                return false;
            };
            auto frame_byte_access = [&]() noexcept {
                if constexpr (std::is_same_v<ResourceOp, ResourceReadOp>) {
                    return target_op == ResourceReadOp::BYTE_BUFFER_READ ||
                           target_op == ResourceReadOp::BYTE_BUFFER_VOLATILE_READ;
                } else if constexpr (std::is_same_v<ResourceOp, ResourceWriteOp>) {
                    return target_op == ResourceWriteOp::BYTE_BUFFER_WRITE ||
                           target_op == ResourceWriteOp::BYTE_BUFFER_VOLATILE_WRITE;
                } else {
                    return false;
                }
            }();
            auto frame_raw = frame_byte_access && consume_frame_raw_comment();
            luisa::fixed_vector<Value *, 16u> args;
            args.reserve(expr->arguments().size());
            auto base = _translate_expression(b, expr->arguments()[0], false);
            args.emplace_back(base);
            auto other = expr->arguments().subspan(1);
            for (auto ast_arg : other) {
                auto arg = _translate_expression(b, ast_arg, true);
                if (is_bindless_call && args.size() == 1u &&
                    (arg->type()->is_int64() || arg->type()->is_uint64())) {
                    arg = b.static_cast_(Type::of<uint32_t>(), arg);
                }
                args.emplace_back(arg);
            }
            auto mark_if_frame_raw = [frame_raw, frame_raw_comment](auto *inst) noexcept {
                if (frame_raw) { inst->add_comment(frame_raw_comment); }
                return inst;
            };
            if constexpr (std::is_same_v<ResourceOp, ResourceWriteOp>) {
                return mark_if_frame_raw(
                    b.call(target_op, args, bindless_access));
            } else {
                return mark_if_frame_raw(b.call(
                    expr->type(), target_op, args, bindless_access));
            }
        };
        auto rq_call = [&]<typename T>(T target_op) noexcept {
            static_assert(std::is_same_v<T, RayQueryObjectReadOp> || std::is_same_v<T, RayQueryObjectWriteOp>);
            LUISA_ASSERT(!expr->arguments().empty(), "RayQuery call requires at least one argument.");
            luisa::fixed_vector<Value *, 16u> args;
            args.reserve(expr->arguments().size());
            auto base = _translate_expression(b, expr->arguments()[0], false);
            args.emplace_back(base);
            auto other = expr->arguments().subspan(1);
            for (auto ast_arg : other) {
                auto arg = _translate_expression(b, ast_arg, true);
                args.emplace_back(arg);
            }
            if constexpr (std::is_same_v<T, RayQueryObjectWriteOp>) {
                return b.call(target_op, args);
            } else {
                return b.call(expr->type(), target_op, args);
            }
        };
        auto atomic_call = [&](AtomicOp target_op) noexcept {
            LUISA_ASSERT(!expr->arguments().empty(), "Atomic call requires at least one argument.");
            auto base = _translate_expression(b, expr->arguments()[0], false);
            auto other = expr->arguments().subspan(1);
            auto value_count = xir::atomic_op_value_count(target_op);
            LUISA_ASSERT(other.size() >= value_count, "Invalid number of arguments for atomic call.");
            luisa::fixed_vector<Value *, 16u> args;
            args.reserve(other.size());
            for (auto ast_arg : other) {
                auto arg = _translate_expression(b, ast_arg, true);
                args.emplace_back(arg);
            }
            auto indices = luisa::span{args}.subspan(0u, args.size() - value_count);
            auto values = luisa::span{args}.subspan(args.size() - value_count, value_count);
            return b.call(expr->type(), target_op, base, indices, values);
        };
        auto texture_dim = [&]() noexcept {
            LUISA_ASSERT(!expr->arguments().empty(), "Texture dimension call requires at least one argument.");
            auto tex = expr->arguments()[0];
            LUISA_ASSERT(tex->tag() == Expression::Tag::REF, "Texture dimension call requires a texture reference.");
            auto ref = static_cast<const RefExpr *>(tex);
            auto ast_var = ref->variable();
            LUISA_ASSERT(ast_var.tag() == Variable::Tag::TEXTURE, "Texture dimension call requires a texture reference.");
            auto type = ast_var.type();
            LUISA_ASSERT(type->is_texture(), "Texture dimension call requires a texture reference.");
            return type->dimension();
        };
        auto make_vector_call = [&](const Type *elem_type, int dim) noexcept -> Value * {
            LUISA_ASSERT(dim == 2 || dim == 3 || dim == 4, "Vector call only supports 2, 3 or 4 dimension.");
            auto ast_args = expr->arguments();
            if (ast_args.size() == 1) {
                auto arg = _translate_expression(b, ast_args[0], true);
                return _type_cast_if_necessary(b, expr->type(), arg);
            }
            luisa::fixed_vector<Value *, 4u> args;
            for (auto ast_arg : ast_args) {
                auto arg = _translate_expression(b, ast_arg, true);
                if (arg->type()->is_scalar()) {
                    args.emplace_back(_type_cast_if_necessary(b, elem_type, arg));
                } else {
                    LUISA_ASSERT(arg->type()->is_vector(), "Vector call argument type mismatch.");
                    auto arg_elem_type = arg->type()->element();
                    for (auto i = 0u; i < arg->type()->dimension(); i++) {
                        auto idx = _translate_constant_access_index(i);
                        auto elem = b.call(arg_elem_type, ArithmeticOp::EXTRACT, {arg, idx});
                        args.emplace_back(_type_cast_if_necessary(b, elem_type, elem));
                    }
                }
            }
            LUISA_ASSERT(args.size() == dim, "Vector call requires {} arguments.", dim);
            return b.call(expr->type(), ArithmeticOp::AGGREGATE, args);
        };
        auto make_matrix_call = [&](const Type *elem_type, uint32_t dim) noexcept -> Value * {
            LUISA_ASSERT(elem_type == Type::of<float>(), "Matrix call only supports float element type.");
            LUISA_ASSERT(dim == 2 || dim == 3 || dim == 4, "Matrix call only supports 2x2, 3x3 or 4x4 matrix.");
            auto ast_args = expr->arguments();
            auto col_type = Type::vector(elem_type, dim);
            luisa::fixed_vector<Value *, 4u> columns;
            if (ast_args.size() == dim) {
                for (auto arg : ast_args) {
                    LUISA_ASSERT(arg->type() == col_type, "Matrix column has an invalid type.");
                    columns.emplace_back(_translate_expression(b, arg, true));
                }
            } else if (ast_args.size() == dim * dim) {
                for (auto col = 0u; col < dim; ++col) {
                    luisa::fixed_vector<Value *, 4u> elements;
                    for (auto row = 0u; row < dim; ++row) {
                        auto arg = _translate_expression(b, ast_args[col * dim + row], true);
                        elements.emplace_back(_type_cast_if_necessary(b, elem_type, arg));
                    }
                    columns.emplace_back(b.call(col_type, ArithmeticOp::AGGREGATE, elements));
                }
            } else {
                LUISA_ASSERT(ast_args.size() == 1u && ast_args.front()->type()->is_matrix(),
                             "Matrix construction expects columns, scalar elements, or a source matrix.");
                auto matrix = _translate_expression(b, ast_args.front(), true);
                if (matrix->type() == expr->type()) { return matrix; }
                auto src_dim = matrix->type()->dimension();
                auto src_col_type = Type::vector(elem_type, src_dim);
                for (auto col = 0u; col < dim; ++col) {
                    Value *source = nullptr;
                    if (col < src_dim) {
                        source = b.call(src_col_type, ArithmeticOp::EXTRACT,
                                        {matrix, _translate_constant_access_index(col)});
                    }
                    luisa::fixed_vector<Value *, 4u> elements;
                    for (auto row = 0u; row < dim; ++row) {
                        Value *element = _module->create_constant_zero(elem_type);
                        if (source && row < src_dim) {
                            element = b.call(elem_type, ArithmeticOp::EXTRACT,
                                             {source, _translate_constant_access_index(row)});
                        }
                        elements.emplace_back(element);
                    }
                    columns.emplace_back(b.call(col_type, ArithmeticOp::AGGREGATE, elements));
                }
            }
            return b.call(expr->type(), ArithmeticOp::AGGREGATE, columns);
        };
        auto curve_bases_marked = [&](xir::Instruction *inst) noexcept {
            inst->metadata_list().push_front(
                luisa::make_managed<CurveBasisMD>(expr->curve_basis_set()));
            return inst;
        };
        // builtin function
        switch (canonical_op) {
            case CallOp::CUSTOM: LUISA_ERROR_WITH_LOCATION("Unexpected custom call operation.");
            case CallOp::EXTERNAL: LUISA_ERROR_WITH_LOCATION("Unexpected external call operation.");
            case CallOp::ALL: return alu_call(ArithmeticOp::ALL);
            case CallOp::ANY: return alu_call(ArithmeticOp::ANY);
            case CallOp::SELECT: return alu_call(ArithmeticOp::SELECT, 2u);
            case CallOp::CLAMP: return alu_call(ArithmeticOp::CLAMP, 3u);
            case CallOp::SATURATE: return alu_call(ArithmeticOp::SATURATE);
            case CallOp::LERP: return alu_call(ArithmeticOp::LERP);
            case CallOp::SMOOTHSTEP: return alu_call(ArithmeticOp::SMOOTHSTEP);
            case CallOp::STEP: return alu_call(ArithmeticOp::STEP);
            case CallOp::ABS: return same_type_unary_alu_call(ArithmeticOp::ABS);
            case CallOp::MIN: return alu_call(ArithmeticOp::MIN);
            case CallOp::MAX: return alu_call(ArithmeticOp::MAX);
            case CallOp::CLZ: return same_type_unary_alu_call(ArithmeticOp::CLZ);
            case CallOp::CTZ: return same_type_unary_alu_call(ArithmeticOp::CTZ);
            case CallOp::POPCOUNT: return same_type_unary_alu_call(ArithmeticOp::POPCOUNT);
            case CallOp::REVERSE: return same_type_unary_alu_call(ArithmeticOp::REVERSE);
            case CallOp::ISINF: return alu_call(ArithmeticOp::ISINF);
            case CallOp::ISNAN: return alu_call(ArithmeticOp::ISNAN);
            case CallOp::ACOS: return alu_call(ArithmeticOp::ACOS);
            case CallOp::ACOSH: return alu_call(ArithmeticOp::ACOSH);
            case CallOp::ASIN: return alu_call(ArithmeticOp::ASIN);
            case CallOp::ASINH: return alu_call(ArithmeticOp::ASINH);
            case CallOp::ATAN: return alu_call(ArithmeticOp::ATAN);
            case CallOp::ATAN2: return alu_call(ArithmeticOp::ATAN2);
            case CallOp::ATANH: return alu_call(ArithmeticOp::ATANH);
            case CallOp::COS: return alu_call(ArithmeticOp::COS);
            case CallOp::COSH: return alu_call(ArithmeticOp::COSH);
            case CallOp::SIN: return alu_call(ArithmeticOp::SIN);
            case CallOp::SINH: return alu_call(ArithmeticOp::SINH);
            case CallOp::TAN: return alu_call(ArithmeticOp::TAN);
            case CallOp::TANH: return alu_call(ArithmeticOp::TANH);
            case CallOp::EXP: return alu_call(ArithmeticOp::EXP);
            case CallOp::EXP2: return alu_call(ArithmeticOp::EXP2);
            case CallOp::EXP10: return alu_call(ArithmeticOp::EXP10);
            case CallOp::LOG: return alu_call(ArithmeticOp::LOG);
            case CallOp::LOG2: return alu_call(ArithmeticOp::LOG2);
            case CallOp::LOG10: return alu_call(ArithmeticOp::LOG10);
            case CallOp::POW: {
                LUISA_ASSERT(expr->arguments().size() == 2u,
                             "POW expects two arguments.");
                auto exponent_type = expr->arguments()[1]->type();
                auto op = exponent_type->is_int_or_int_vector() ||
                                  exponent_type->is_uint_or_uint_vector() ?
                              ArithmeticOp::POW_INT :
                              ArithmeticOp::POW;
                return alu_call(op, op == ArithmeticOp::POW_INT ? 1u : 2u);
            }
            case CallOp::SQRT: return alu_call(ArithmeticOp::SQRT);
            case CallOp::RSQRT: return alu_call(ArithmeticOp::RSQRT);
            case CallOp::CEIL: return alu_call(ArithmeticOp::CEIL);
            case CallOp::FLOOR: return alu_call(ArithmeticOp::FLOOR);
            case CallOp::FRACT: return alu_call(ArithmeticOp::FRACT);
            case CallOp::TRUNC: return alu_call(ArithmeticOp::TRUNC);
            case CallOp::ROUND: return alu_call(ArithmeticOp::ROUND);
            case CallOp::RINT: return alu_call(ArithmeticOp::RINT);
        case CallOp::ERF: return alu_call(ArithmeticOp::ERF);
        case CallOp::ERFC: return alu_call(ArithmeticOp::ERFC);
        case CallOp::EXPM1: return alu_call(ArithmeticOp::EXPM1);
        // LDEXP has no AST-level POW-style signedness split: the AST call
        // already carries the integer exponent, and XIR LDEXP is 1:1.
        case CallOp::LDEXP: return alu_call(ArithmeticOp::LDEXP);
            case CallOp::FMA: return alu_call(ArithmeticOp::FMA);
            case CallOp::COPYSIGN: return alu_call(ArithmeticOp::COPYSIGN);
            case CallOp::CROSS: return alu_call(ArithmeticOp::CROSS);
            case CallOp::DOT: return alu_call(ArithmeticOp::DOT);
        // DOT2ADD is the exact (half2, half2, float) -> float shape already
        // enforced by check_builtin_call_valid; XIR DOT2ADD is 1:1.
        case CallOp::DOT2ADD: return alu_call(ArithmeticOp::DOT2ADD);
        // The DP4A family is likewise an exact (uint, uint, {int,uint}) shape
        // enforced by check_builtin_call_valid, so every AST call maps 1:1.
        case CallOp::DOT4X8: return alu_call(ArithmeticOp::DOT4X8);
        case CallOp::DOT4X8_U: return alu_call(ArithmeticOp::DOT4X8_U);
        case CallOp::DOT4X8_SU: return alu_call(ArithmeticOp::DOT4X8_SU);
        // Cyclic trig: sin/cos of an angle measured in turns. These have
        // dedicated XIR arithmetic instructions (pure, total) so the XIR pipeline
        // keeps them visible and every backend lowers them: the native 2pi
        // intrinsic where the target has one (CUDA 13.5+
        // __sin2pif/__cos2pif/__sincos2pif), the portable sin/cos(2*pi*x)
        // sequence otherwise. The AST shapes are already enforced by
        // check_builtin_call_valid, so every call maps 1:1.
        case CallOp::SIN_2PI: return alu_call(ArithmeticOp::SIN_2PI);
        case CallOp::COS_2PI: return alu_call(ArithmeticOp::COS_2PI);
        case CallOp::SINCOS_2PI: return alu_call(ArithmeticOp::SINCOS_2PI);
            case CallOp::LENGTH: return alu_call(ArithmeticOp::LENGTH);
            case CallOp::LENGTH_SQUARED: return alu_call(ArithmeticOp::LENGTH_SQUARED);
            case CallOp::NORMALIZE: return alu_call(ArithmeticOp::NORMALIZE);
            case CallOp::FACEFORWARD: return alu_call(ArithmeticOp::FACEFORWARD);
            case CallOp::REFLECT: return alu_call(ArithmeticOp::REFLECT);
            case CallOp::REDUCE_SUM: return alu_call(ArithmeticOp::REDUCE_SUM);
            case CallOp::REDUCE_PRODUCT: return alu_call(ArithmeticOp::REDUCE_PRODUCT);
            case CallOp::REDUCE_MIN: return alu_call(ArithmeticOp::REDUCE_MIN);
            case CallOp::REDUCE_MAX: return alu_call(ArithmeticOp::REDUCE_MAX);
            case CallOp::OUTER_PRODUCT: return alu_call(ArithmeticOp::OUTER_PRODUCT);
            case CallOp::MATRIX_COMPONENT_WISE_MULTIPLICATION: return alu_call(ArithmeticOp::MATRIX_COMP_MUL);
            case CallOp::DETERMINANT: return alu_call(ArithmeticOp::MATRIX_DETERMINANT);
            case CallOp::TRANSPOSE: return alu_call(ArithmeticOp::MATRIX_TRANSPOSE);
            case CallOp::INVERSE: return alu_call(ArithmeticOp::MATRIX_INVERSE);
            case CallOp::ATOMIC_EXCHANGE: return atomic_call(AtomicOp::EXCHANGE);
            case CallOp::ATOMIC_COMPARE_EXCHANGE: return atomic_call(AtomicOp::COMPARE_EXCHANGE);
            case CallOp::ATOMIC_FETCH_ADD: return atomic_call(AtomicOp::FETCH_ADD);
            case CallOp::ATOMIC_FETCH_SUB: return atomic_call(AtomicOp::FETCH_SUB);
            case CallOp::ATOMIC_FETCH_AND: return atomic_call(AtomicOp::FETCH_AND);
            case CallOp::ATOMIC_FETCH_OR: return atomic_call(AtomicOp::FETCH_OR);
            case CallOp::ATOMIC_FETCH_XOR: return atomic_call(AtomicOp::FETCH_XOR);
            case CallOp::ATOMIC_FETCH_MIN: return atomic_call(AtomicOp::FETCH_MIN);
            case CallOp::ATOMIC_FETCH_MAX: return atomic_call(AtomicOp::FETCH_MAX);
            case CallOp::ADDRESS_OF: {
                LUISA_ASSERT(_config.lower_cpu_custom_ops,
                             "Raw local addresses require an explicitly opted-in host-JIT backend.");
                return resource_call(ResourceQueryOp::LOCAL_DEVICE_ADDRESS);
            }
            case CallOp::BUFFER_READ: return resource_call(ResourceReadOp::BUFFER_READ);
            case CallOp::BUFFER_VOLATILE_READ: return resource_call(ResourceReadOp::BUFFER_VOLATILE_READ);
            case CallOp::BUFFER_WRITE: return resource_call(ResourceWriteOp::BUFFER_WRITE);
            case CallOp::BUFFER_VOLATILE_WRITE: return resource_call(ResourceWriteOp::BUFFER_VOLATILE_WRITE);
            case CallOp::BUFFER_SIZE: return resource_call(ResourceQueryOp::BUFFER_SIZE);
            case CallOp::BUFFER_ADDRESS: return resource_call(ResourceQueryOp::BUFFER_DEVICE_ADDRESS);
            case CallOp::BYTE_BUFFER_READ: return resource_call(ResourceReadOp::BYTE_BUFFER_READ);
            case CallOp::BYTE_BUFFER_VOLATILE_READ: return resource_call(ResourceReadOp::BYTE_BUFFER_VOLATILE_READ);
            case CallOp::BYTE_BUFFER_WRITE: return resource_call(ResourceWriteOp::BYTE_BUFFER_WRITE);
            case CallOp::BYTE_BUFFER_VOLATILE_WRITE: return resource_call(ResourceWriteOp::BYTE_BUFFER_VOLATILE_WRITE);
            case CallOp::BYTE_BUFFER_SIZE: return resource_call(ResourceQueryOp::BYTE_BUFFER_SIZE);
            case CallOp::ACCEL_SIZE: return resource_call(ResourceQueryOp::ACCEL_SIZE);
            case CallOp::TEXTURE_READ: return resource_call(texture_dim() == 2u ? ResourceReadOp::TEXTURE2D_READ : ResourceReadOp::TEXTURE3D_READ);
            case CallOp::TEXTURE_WRITE: return resource_call(texture_dim() == 2u ? ResourceWriteOp::TEXTURE2D_WRITE : ResourceWriteOp::TEXTURE3D_WRITE);
            case CallOp::TEXTURE_SIZE: return resource_call(texture_dim() == 2u ? ResourceQueryOp::TEXTURE2D_SIZE : ResourceQueryOp::TEXTURE3D_SIZE);
            case CallOp::BINDLESS_TEXTURE2D_SAMPLE: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE);
            case CallOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL);
            case CallOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD);
            case CallOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL);
            case CallOp::BINDLESS_TEXTURE3D_SAMPLE: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE);
            case CallOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL);
            case CallOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD);
            case CallOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL);
            case CallOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER);
            case CallOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER);
            case CallOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER);
            case CallOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER);
            case CallOp::BINDLESS_TEXTURE3D_SAMPLE_SAMPLER: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_SAMPLER);
            case CallOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER);
            case CallOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER);
            case CallOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER);
            case CallOp::BINDLESS_TEXTURE2D_READ: return resource_call(ResourceReadOp::BINDLESS_TEXTURE2D_READ);
            case CallOp::BINDLESS_TEXTURE3D_READ: return resource_call(ResourceReadOp::BINDLESS_TEXTURE3D_READ);
            case CallOp::BINDLESS_TEXTURE2D_READ_LEVEL: return resource_call(ResourceReadOp::BINDLESS_TEXTURE2D_READ_LEVEL);
            case CallOp::BINDLESS_TEXTURE3D_READ_LEVEL: return resource_call(ResourceReadOp::BINDLESS_TEXTURE3D_READ_LEVEL);
            case CallOp::BINDLESS_TEXTURE2D_SIZE: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE);
            case CallOp::BINDLESS_TEXTURE3D_SIZE: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE);
            case CallOp::BINDLESS_TEXTURE2D_SIZE_LEVEL: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE_LEVEL);
            case CallOp::BINDLESS_TEXTURE3D_SIZE_LEVEL: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE_LEVEL);
            case CallOp::BINDLESS_BUFFER_READ: return resource_call(ResourceReadOp::BINDLESS_BUFFER_READ);
            case CallOp::BINDLESS_BUFFER_WRITE: return resource_call(ResourceWriteOp::BINDLESS_BUFFER_WRITE);
            case CallOp::BINDLESS_BYTE_BUFFER_READ: return resource_call(ResourceReadOp::BINDLESS_BYTE_BUFFER_READ);
            case CallOp::BINDLESS_BUFFER_SIZE: return resource_call(ResourceQueryOp::BINDLESS_BUFFER_SIZE);
            case CallOp::BINDLESS_BUFFER_TYPE: LUISA_ERROR_WITH_LOCATION("Removed bindless_buffer_type operation.");
            case CallOp::BINDLESS_BUFFER_ADDRESS: return resource_call(ResourceQueryOp::BINDLESS_BUFFER_DEVICE_ADDRESS);
            case CallOp::UNIFORM_BINDLESS_TEXTURE2D_SAMPLE: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE);
            case CallOp::UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_LEVEL: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL);
            case CallOp::UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_GRAD: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD);
            case CallOp::UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL);
            case CallOp::UNIFORM_BINDLESS_TEXTURE3D_SAMPLE: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE);
            case CallOp::UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_LEVEL: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL);
            case CallOp::UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_GRAD: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD);
            case CallOp::UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL);
            case CallOp::UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_SAMPLER: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER);
            case CallOp::UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER);
            case CallOp::UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER);
            case CallOp::UNIFORM_BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER);
            case CallOp::UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_SAMPLER: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_SAMPLER);
            case CallOp::UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER);
            case CallOp::UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER);
            case CallOp::UNIFORM_BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER);
            case CallOp::UNIFORM_BINDLESS_TEXTURE2D_READ: return resource_call(ResourceReadOp::BINDLESS_TEXTURE2D_READ);
            case CallOp::UNIFORM_BINDLESS_TEXTURE3D_READ: return resource_call(ResourceReadOp::BINDLESS_TEXTURE3D_READ);
            case CallOp::UNIFORM_BINDLESS_TEXTURE2D_READ_LEVEL: return resource_call(ResourceReadOp::BINDLESS_TEXTURE2D_READ_LEVEL);
            case CallOp::UNIFORM_BINDLESS_TEXTURE3D_READ_LEVEL: return resource_call(ResourceReadOp::BINDLESS_TEXTURE3D_READ_LEVEL);
            case CallOp::UNIFORM_BINDLESS_TEXTURE2D_SIZE: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE);
            case CallOp::UNIFORM_BINDLESS_TEXTURE3D_SIZE: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE);
            case CallOp::UNIFORM_BINDLESS_TEXTURE2D_SIZE_LEVEL: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE_LEVEL);
            case CallOp::UNIFORM_BINDLESS_TEXTURE3D_SIZE_LEVEL: return resource_call(ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE_LEVEL);
            case CallOp::UNIFORM_BINDLESS_BUFFER_READ: return resource_call(ResourceReadOp::BINDLESS_BUFFER_READ);
            case CallOp::UNIFORM_BINDLESS_BUFFER_WRITE: return resource_call(ResourceWriteOp::BINDLESS_BUFFER_WRITE);
            case CallOp::UNIFORM_BINDLESS_BYTE_BUFFER_READ: return resource_call(ResourceReadOp::BINDLESS_BYTE_BUFFER_READ);
            case CallOp::UNIFORM_BINDLESS_BUFFER_SIZE: return resource_call(ResourceQueryOp::BINDLESS_BUFFER_SIZE);
            case CallOp::UNIFORM_BINDLESS_BUFFER_TYPE: LUISA_ERROR_WITH_LOCATION("Removed uniform_bindless_buffer_type operation.");
            case CallOp::UNIFORM_BINDLESS_BUFFER_ADDRESS: return resource_call(ResourceQueryOp::BINDLESS_BUFFER_DEVICE_ADDRESS);
            case CallOp::TYPED_BINDLESS_BUFFER_ADDRESS:
            case CallOp::TYPED_UNIFORM_BINDLESS_BUFFER_ADDRESS:
                return resource_call(ResourceQueryOp::BINDLESS_BUFFER_DEVICE_ADDRESS);
            case CallOp::MAKE_BOOL2: return make_vector_call(Type::of<bool>(), 2);
            case CallOp::MAKE_BOOL3: return make_vector_call(Type::of<bool>(), 3);
            case CallOp::MAKE_BOOL4: return make_vector_call(Type::of<bool>(), 4);
            case CallOp::MAKE_INT2: return make_vector_call(Type::of<int>(), 2);
            case CallOp::MAKE_INT3: return make_vector_call(Type::of<int>(), 3);
            case CallOp::MAKE_INT4: return make_vector_call(Type::of<int>(), 4);
            case CallOp::MAKE_UINT2: return make_vector_call(Type::of<uint32_t>(), 2);
            case CallOp::MAKE_UINT3: return make_vector_call(Type::of<uint32_t>(), 3);
            case CallOp::MAKE_UINT4: return make_vector_call(Type::of<uint32_t>(), 4);
            case CallOp::MAKE_FLOAT2: return make_vector_call(Type::of<float>(), 2);
            case CallOp::MAKE_FLOAT3: return make_vector_call(Type::of<float>(), 3);
            case CallOp::MAKE_FLOAT4: return make_vector_call(Type::of<float>(), 4);
            case CallOp::MAKE_SHORT2: return make_vector_call(Type::of<int16_t>(), 2);
            case CallOp::MAKE_SHORT3: return make_vector_call(Type::of<int16_t>(), 3);
            case CallOp::MAKE_SHORT4: return make_vector_call(Type::of<int16_t>(), 4);
            case CallOp::MAKE_USHORT2: return make_vector_call(Type::of<uint16_t>(), 2);
            case CallOp::MAKE_USHORT3: return make_vector_call(Type::of<uint16_t>(), 3);
            case CallOp::MAKE_USHORT4: return make_vector_call(Type::of<uint16_t>(), 4);
            case CallOp::MAKE_LONG2: return make_vector_call(Type::of<int64_t>(), 2);
            case CallOp::MAKE_LONG3: return make_vector_call(Type::of<int64_t>(), 3);
            case CallOp::MAKE_LONG4: return make_vector_call(Type::of<int64_t>(), 4);
            case CallOp::MAKE_ULONG2: return make_vector_call(Type::of<uint64_t>(), 2);
            case CallOp::MAKE_ULONG3: return make_vector_call(Type::of<uint64_t>(), 3);
            case CallOp::MAKE_ULONG4: return make_vector_call(Type::of<uint64_t>(), 4);
            case CallOp::MAKE_HALF2: return make_vector_call(Type::of<half>(), 2);
            case CallOp::MAKE_HALF3: return make_vector_call(Type::of<half>(), 3);
            case CallOp::MAKE_HALF4: return make_vector_call(Type::of<half>(), 4);
            case CallOp::MAKE_BFLOAT16_2: return make_vector_call(Type::of<bfloat16>(), 2);
            case CallOp::MAKE_BFLOAT16_3: return make_vector_call(Type::of<bfloat16>(), 3);
            case CallOp::MAKE_BFLOAT16_4: return make_vector_call(Type::of<bfloat16>(), 4);
            case CallOp::MAKE_DOUBLE2: return make_vector_call(Type::of<double>(), 2);
            case CallOp::MAKE_DOUBLE3: return make_vector_call(Type::of<double>(), 3);
            case CallOp::MAKE_DOUBLE4: return make_vector_call(Type::of<double>(), 4);
            case CallOp::MAKE_BYTE2: return make_vector_call(Type::of<byte>(), 2);
            case CallOp::MAKE_BYTE3: return make_vector_call(Type::of<byte>(), 3);
            case CallOp::MAKE_BYTE4: return make_vector_call(Type::of<byte>(), 4);
            case CallOp::MAKE_UBYTE2: return make_vector_call(Type::of<ubyte>(), 2);
            case CallOp::MAKE_UBYTE3: return make_vector_call(Type::of<ubyte>(), 3);
            case CallOp::MAKE_UBYTE4: return make_vector_call(Type::of<ubyte>(), 4);
            case CallOp::MAKE_FLOAT2X2: return make_matrix_call(Type::of<float>(), 2);
            case CallOp::MAKE_FLOAT3X3: return make_matrix_call(Type::of<float>(), 3);
            case CallOp::MAKE_FLOAT4X4: return make_matrix_call(Type::of<float>(), 4);
            case CallOp::ASSERT: {
                LUISA_ASSERT(!expr->arguments().empty(), "Assert requires at least one argument.");
                auto cond = _translate_expression(b, expr->arguments()[0], true);
                luisa::string_view message;
                if (expr->arguments().size() >= 2u) {
                    auto ast_msg_id = expr->arguments()[1];
                    LUISA_ASSERT(ast_msg_id->tag() == Expression::Tag::STRING_ID, "Assert message must be a string.");
                    auto msg_id = static_cast<const StringIDExpr *>(ast_msg_id);
                    message = msg_id->data();
                }
                return b.assert_(cond, message);
            }
            case CallOp::ASSUME: {
                LUISA_ASSERT(!expr->arguments().empty(), "Assume requires at least one argument.");
                auto cond = _translate_expression(b, expr->arguments()[0], true);
                luisa::string_view message;
                if (expr->arguments().size() >= 2u) {
                    auto ast_msg_id = expr->arguments()[1];
                    LUISA_ASSERT(ast_msg_id->tag() == Expression::Tag::STRING_ID, "Assume message must be a string.");
                    auto msg_id = static_cast<const StringIDExpr *>(ast_msg_id);
                    message = msg_id->data();
                }
                return b.assume_(cond, message);
            }
            case CallOp::UNREACHABLE: {
                luisa::string_view message;
                if (!expr->arguments().empty()) {
                    auto ast_msg_id = expr->arguments()[0];
                    LUISA_ASSERT(ast_msg_id->tag() == Expression::Tag::STRING_ID, "Unreachable message must be a string.");
                    auto msg_id = static_cast<const StringIDExpr *>(ast_msg_id);
                    message = msg_id->data();
                }
                return b.unreachable_(message);
            }
            case CallOp::RASTER_DISCARD: return b.raster_discard();
            case CallOp::ZERO: return _module->create_constant_zero(expr->type());
            case CallOp::ONE: return _module->create_constant_one(expr->type());
            case CallOp::UNDEFINED: {
                LUISA_ASSERT(expr->type() != nullptr &&
                                 expr->type() != Type::of<void>() &&
                                 expr->arguments().empty(),
                             "UNDEFINED requires a non-void result type and no arguments.");
                return _module->create_undefined(expr->type());
            }
            case CallOp::PACK: {
                LUISA_ASSERT(expr->arguments().size() == 3u,
                             "Pack requires a value, a uint buffer, and an offset.");
                LUISA_ASSERT(!expr->arguments()[0]->type()->is_resource() &&
                                 !expr->arguments()[0]->type()->is_custom() &&
                                 expr->arguments()[1]->type()->is_buffer() &&
                                 expr->arguments()[1]->type()->element() == Type::of<uint32_t>() &&
                                 expr->arguments()[2]->type() == Type::of<uint32_t>(),
                             "Pack requires (packable value, buffer<uint>, uint offset).");
                auto value = _translate_expression(b, expr->arguments()[0], true);
                auto buffer = _translate_expression(b, expr->arguments()[1], false);
                auto offset = _translate_expression(b, expr->arguments()[2], true);
                auto storage_type = Type::structure({value->type()});
                auto word_count = storage_type->size() / sizeof(uint32_t);
                LUISA_ASSERT(word_count != 0u && storage_type->size() % sizeof(uint32_t) == 0u,
                             "Invalid packed storage size {} for type '{}'.",
                             storage_type->size(), value->type()->description());
                auto packed_type = Type::array(Type::of<uint32_t>(), word_count);
                auto storage = b.call(storage_type, ArithmeticOp::AGGREGATE, {value});
                auto packed = b.bit_cast_(packed_type, storage);
                ResourceWriteInst *last_write = nullptr;
                for (auto i = 0u; i < word_count; i++) {
                    auto access_index = _translate_constant_access_index(i);
                    auto word = b.call(Type::of<uint32_t>(), ArithmeticOp::EXTRACT,
                                       {packed, access_index});
                    auto word_offset = offset;
                    if (i != 0u) {
                        word_offset = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                                             {offset, access_index});
                    }
                    last_write = b.call(ResourceWriteOp::BUFFER_WRITE,
                                        {buffer, word_offset, word});
                }
                return last_write;
            }
            case CallOp::UNPACK: {
                LUISA_ASSERT(expr->arguments().size() == 2u,
                             "Unpack requires a uint buffer and an offset.");
                LUISA_ASSERT(expr->type() != nullptr &&
                                 !expr->type()->is_resource() &&
                                 !expr->type()->is_custom() &&
                                 expr->arguments()[0]->type()->is_buffer() &&
                                 expr->arguments()[0]->type()->element() == Type::of<uint32_t>() &&
                                 expr->arguments()[1]->type() == Type::of<uint32_t>(),
                             "Unpack requires (buffer<uint>, uint offset) and a packable result type.");
                auto buffer = _translate_expression(b, expr->arguments()[0], false);
                auto offset = _translate_expression(b, expr->arguments()[1], true);
                auto storage_type = Type::structure({expr->type()});
                auto word_count = storage_type->size() / sizeof(uint32_t);
                LUISA_ASSERT(word_count != 0u && storage_type->size() % sizeof(uint32_t) == 0u,
                             "Invalid packed storage size {} for type '{}'.",
                             storage_type->size(), expr->type()->description());
                auto packed_type = Type::array(Type::of<uint32_t>(), word_count);
                luisa::vector<Value *> words;
                words.reserve(word_count);
                for (auto i = 0u; i < word_count; i++) {
                    auto access_index = _translate_constant_access_index(i);
                    auto word_offset = offset;
                    if (i != 0u) {
                        word_offset = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                                             {offset, access_index});
                    }
                    words.emplace_back(b.call(Type::of<uint32_t>(), ResourceReadOp::BUFFER_READ,
                                              {buffer, word_offset}));
                }
                auto packed = b.call(packed_type, ArithmeticOp::AGGREGATE, words);
                auto storage = b.bit_cast_(storage_type, packed);
                return b.call(expr->type(), ArithmeticOp::EXTRACT,
                              {storage, _translate_constant_access_index(0u)});
            }
            case CallOp::REQUIRES_GRADIENT: {
                LUISA_ASSERT(expr->arguments().size() == 1u, "Requires gradient call requires exactly one argument.");
                auto value = _translate_expression(b, expr->arguments()[0], false);
                b.call(Type::of<void>(), AutodiffIntrinsicOp::AUTODIFF_REQUIRES_GRADIENT, {value});
                return nullptr;
            }
            case CallOp::GRADIENT: {
                LUISA_ASSERT(expr->arguments().size() == 1u, "Gradient call requires exactly one argument.");
                auto value = _translate_expression(b, expr->arguments()[0], false);
                return b.call(expr->type(), AutodiffIntrinsicOp::AUTODIFF_GRADIENT, {value});
            }
            case CallOp::GRADIENT_MARKER: {
                LUISA_ASSERT(expr->arguments().size() == 2u, "Gradient marker call requires exactly two arguments.");
                auto value = _translate_expression(b, expr->arguments()[0], false);
                auto grad = _translate_expression(b, expr->arguments()[1], true);
                b.call(Type::of<void>(), AutodiffIntrinsicOp::AUTODIFF_GRADIENT_MARKER, {value, grad});
                return nullptr;
            }
            case CallOp::ACCUMULATE_GRADIENT: {
                LUISA_ASSERT(expr->arguments().size() == 2u, "Accumulate gradient call requires exactly two arguments.");
                auto adjoint = _translate_expression(b, expr->arguments()[0], false);
                auto grad = _translate_expression(b, expr->arguments()[1], true);
                b.call(Type::of<void>(), AutodiffIntrinsicOp::AUTODIFF_ACCUMULATE_GRADIENT, {adjoint, grad});
                return nullptr;
            }
            case CallOp::BACKWARD: {
                LUISA_ASSERT(expr->arguments().empty(), "Backward call takes no XIR operands; use gradient_marker for seed.");
                b.call(Type::of<void>(), AutodiffIntrinsicOp::AUTODIFF_BACKWARD, {});
                return nullptr;
            }
            case CallOp::DETACH: {
                LUISA_ASSERT(expr->arguments().size() == 1u, "Detach call requires exactly one argument.");
                auto value = _translate_expression(b, expr->arguments()[0], true);
                return b.call(expr->type(), AutodiffIntrinsicOp::AUTODIFF_DETACH, {value});
            }
            case CallOp::RAY_TRACING_INSTANCE_TRANSFORM: return resource_call(ResourceQueryOp::RAY_TRACING_INSTANCE_TRANSFORM);
            case CallOp::RAY_TRACING_INSTANCE_USER_ID: return resource_call(ResourceQueryOp::RAY_TRACING_INSTANCE_USER_ID);
            case CallOp::RAY_TRACING_INSTANCE_VISIBILITY_MASK: return resource_call(ResourceQueryOp::RAY_TRACING_INSTANCE_VISIBILITY_MASK);
            case CallOp::RAY_TRACING_SET_INSTANCE_TRANSFORM: return resource_call(ResourceWriteOp::RAY_TRACING_SET_INSTANCE_TRANSFORM);
            case CallOp::RAY_TRACING_SET_INSTANCE_VISIBILITY: return resource_call(ResourceWriteOp::RAY_TRACING_SET_INSTANCE_VISIBILITY_MASK);
            case CallOp::RAY_TRACING_SET_INSTANCE_OPACITY: return resource_call(ResourceWriteOp::RAY_TRACING_SET_INSTANCE_OPACITY);
            case CallOp::RAY_TRACING_SET_INSTANCE_USER_ID: return resource_call(ResourceWriteOp::RAY_TRACING_SET_INSTANCE_USER_ID);
            case CallOp::RAY_TRACING_TRACE_CLOSEST: return curve_bases_marked(resource_call(ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST));
            case CallOp::RAY_TRACING_TRACE_ANY: return curve_bases_marked(resource_call(ResourceQueryOp::RAY_TRACING_TRACE_ANY));
            case CallOp::RAY_TRACING_QUERY_ALL: return curve_bases_marked(resource_call(ResourceQueryOp::RAY_TRACING_QUERY_ALL));
            case CallOp::RAY_TRACING_QUERY_ANY: return curve_bases_marked(resource_call(ResourceQueryOp::RAY_TRACING_QUERY_ANY));
            case CallOp::RAY_TRACING_INSTANCE_MOTION_MATRIX: return resource_call(ResourceQueryOp::RAY_TRACING_INSTANCE_MOTION_MATRIX);
            case CallOp::RAY_TRACING_INSTANCE_MOTION_SRT: return resource_call(ResourceQueryOp::RAY_TRACING_INSTANCE_MOTION_SRT);
            case CallOp::RAY_TRACING_SET_INSTANCE_MOTION_MATRIX: return resource_call(ResourceWriteOp::RAY_TRACING_SET_INSTANCE_MOTION_MATRIX);
            case CallOp::RAY_TRACING_SET_INSTANCE_MOTION_SRT: return resource_call(ResourceWriteOp::RAY_TRACING_SET_INSTANCE_MOTION_SRT);
            case CallOp::RAY_TRACING_TRACE_CLOSEST_MOTION_BLUR: return curve_bases_marked(resource_call(ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST_MOTION_BLUR));
            case CallOp::RAY_TRACING_TRACE_ANY_MOTION_BLUR: return curve_bases_marked(resource_call(ResourceQueryOp::RAY_TRACING_TRACE_ANY_MOTION_BLUR));
            case CallOp::RAY_TRACING_QUERY_ALL_MOTION_BLUR: return curve_bases_marked(resource_call(ResourceQueryOp::RAY_TRACING_QUERY_ALL_MOTION_BLUR));
            case CallOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR: return curve_bases_marked(resource_call(ResourceQueryOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR));
            case CallOp::RAY_QUERY_WORLD_SPACE_RAY: return rq_call(RayQueryObjectReadOp::RAY_QUERY_OBJECT_WORLD_SPACE_RAY);
            case CallOp::RAY_QUERY_OBJECT_SPACE_RAY: return rq_call(RayQueryObjectReadOp::RAY_QUERY_OBJECT_CANDIDATE_OBJECT_SPACE_RAY);
            case CallOp::RAY_QUERY_PROCEDURAL_CANDIDATE_HIT: return rq_call(RayQueryObjectReadOp::RAY_QUERY_OBJECT_PROCEDURAL_CANDIDATE_HIT);
            case CallOp::RAY_QUERY_TRIANGLE_CANDIDATE_HIT: return rq_call(RayQueryObjectReadOp::RAY_QUERY_OBJECT_TRIANGLE_CANDIDATE_HIT);
            case CallOp::RAY_QUERY_COMMITTED_HIT: return rq_call(RayQueryObjectReadOp::RAY_QUERY_OBJECT_COMMITTED_HIT);
            case CallOp::RAY_QUERY_COMMIT_TRIANGLE: return rq_call(RayQueryObjectWriteOp::RAY_QUERY_OBJECT_COMMIT_TRIANGLE);
            case CallOp::RAY_QUERY_COMMIT_PROCEDURAL: return rq_call(RayQueryObjectWriteOp::RAY_QUERY_OBJECT_COMMIT_PROCEDURAL);
            case CallOp::RAY_QUERY_TERMINATE: return rq_call(RayQueryObjectWriteOp::RAY_QUERY_OBJECT_TERMINATE);
            case CallOp::RAY_QUERY_PROCEED: {
                LUISA_ASSERT(expr->arguments().size() == 1u,
                             "Ray-query proceed requires exactly one query object.");
                // Both operations describe one state transition on the same
                // opaque query object. Do not route the write through an empty
                // operand list: that creates malformed XIR and loses the state
                // identity before backend legalization can reason about it.
                auto query = _translate_expression(
                    b, expr->arguments().front(), false);
                b.call(RayQueryObjectWriteOp::RAY_QUERY_OBJECT_PROCEED,
                       {query});
                auto terminated = b.call(
                    expr->type(),
                    RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_TERMINATED,
                    {query});
                // AST proceed() returns whether traversal is still active;
                // normalized XIR stores the complementary termination state.
                return b.call(expr->type(), ArithmeticOp::UNARY_BIT_NOT,
                              {terminated});
            }
            case CallOp::RAY_QUERY_IS_TRIANGLE_CANDIDATE: return rq_call(RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_TRIANGLE_CANDIDATE);
            case CallOp::RAY_QUERY_IS_PROCEDURAL_CANDIDATE: return rq_call(RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_PROCEDURAL_CANDIDATE);
    case CallOp::RAY_QUERY_CLUSTER_ID:
        // SPV_NV_cluster_acceleration_structure: the cluster ID of a ray-query
        // intersection is OpRayQueryGetIntersectionClusterIdNV, which this route
        // does not emit (see the VK routing contract in
        // src/backends/vk/user_compute_codegen_route.h, which sends such a kernel
        // to the compatibility HLSL codegen).  No other backend has cluster
        // acceleration structures at all, so there is no XIR instruction to make
        // this operation discoverable by the passes.
        LUISA_NOT_IMPLEMENTED(
            "AST RAY_QUERY_CLUSTER_ID has no XIR instruction: the cluster ID of a ",
            "ray-query intersection is OpRayQueryGetIntersectionClusterIdNV ",
            "(SPV_NV_cluster_acceleration_structure), which only the compatibility ",
            "HLSL-to-SPIR-V codegen emits. Compile this kernel for the Vulkan ",
            "backend, where a kernel that reads a cluster ID routes to that ",
            "codegen, or stop reading the cluster ID.");
            case CallOp::DDX: return cta_call(ThreadGroupOp::RASTER_QUAD_DDX);
            case CallOp::DDY: return cta_call(ThreadGroupOp::RASTER_QUAD_DDY);
            case CallOp::RASTER_SET_Z_DEPTH: return cta_call(ThreadGroupOp::RASTER_SET_Z_DEPTH);
            case CallOp::RASTER_SET_Z_DEPTH_GREATER_EQUAL: return cta_call(ThreadGroupOp::RASTER_SET_Z_DEPTH_GREATER_EQUAL);
            case CallOp::RASTER_SET_Z_DEPTH_LESS_EQUAL: return cta_call(ThreadGroupOp::RASTER_SET_Z_DEPTH_LESS_EQUAL);
            case CallOp::SHADER_EXECUTION_REORDER: return cta_call(ThreadGroupOp::SHADER_EXECUTION_REORDER);
            case CallOp::SYNCHRONIZE_BLOCK: return cta_call(ThreadGroupOp::SYNCHRONIZE_BLOCK);
            case CallOp::SPLIT_BARRIER_ARRIVE: return cta_call(ThreadGroupOp::SPLIT_BARRIER_ARRIVE);
            case CallOp::SPLIT_BARRIER_WAIT: return cta_call(ThreadGroupOp::SPLIT_BARRIER_WAIT);
            // CUDA-only thread-group operations (inline PTX in the CUDA AST
            // backend). They have dedicated XIR ThreadGroupOps so the XIR
            // dialect support matrix rejects them outside CUDA; see the
            // CUDA-only capability boundary note above.
            case CallOp::CUDA_PREFETCH_L2: return cta_call(ThreadGroupOp::PREFETCH_L2);
            case CallOp::CUDA_SET_MAX_NREG: return cta_call(ThreadGroupOp::SET_MAX_NREG);
            case CallOp::WARP_IS_FIRST_ACTIVE_LANE: return cta_call(ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE);
            case CallOp::WARP_FIRST_ACTIVE_LANE: return cta_call(ThreadGroupOp::WARP_FIRST_ACTIVE_LANE);
            case CallOp::WARP_ACTIVE_ALL_EQUAL: return cta_call(ThreadGroupOp::WARP_ACTIVE_ALL_EQUAL);
            case CallOp::WARP_ACTIVE_BIT_AND: return cta_call(ThreadGroupOp::WARP_ACTIVE_BIT_AND);
            case CallOp::WARP_ACTIVE_BIT_OR: return cta_call(ThreadGroupOp::WARP_ACTIVE_BIT_OR);
            case CallOp::WARP_ACTIVE_BIT_XOR: return cta_call(ThreadGroupOp::WARP_ACTIVE_BIT_XOR);
            case CallOp::WARP_ACTIVE_COUNT_BITS: return cta_call(ThreadGroupOp::WARP_ACTIVE_COUNT_BITS);
            case CallOp::WARP_ACTIVE_MAX: return cta_call(ThreadGroupOp::WARP_ACTIVE_MAX);
            case CallOp::WARP_ACTIVE_MIN: return cta_call(ThreadGroupOp::WARP_ACTIVE_MIN);
            case CallOp::WARP_ACTIVE_PRODUCT: return cta_call(ThreadGroupOp::WARP_ACTIVE_PRODUCT);
            case CallOp::WARP_ACTIVE_SUM: return cta_call(ThreadGroupOp::WARP_ACTIVE_SUM);
            case CallOp::WARP_ACTIVE_ALL: return cta_call(ThreadGroupOp::WARP_ACTIVE_ALL);
            case CallOp::WARP_ACTIVE_ANY: return cta_call(ThreadGroupOp::WARP_ACTIVE_ANY);
            case CallOp::WARP_ACTIVE_BIT_MASK: return cta_call(ThreadGroupOp::WARP_ACTIVE_BIT_MASK);
            case CallOp::WARP_PREFIX_COUNT_BITS: return cta_call(ThreadGroupOp::WARP_PREFIX_COUNT_BITS);
            case CallOp::WARP_PREFIX_SUM: return cta_call(ThreadGroupOp::WARP_PREFIX_SUM);
            case CallOp::WARP_PREFIX_PRODUCT: return cta_call(ThreadGroupOp::WARP_PREFIX_PRODUCT);
            case CallOp::WARP_READ_LANE: {
                LUISA_ASSERT(expr->arguments().size() == 2u,
                             "Warp lane read requires a value and a lane index.");
                auto value = _translate_expression(b, expr->arguments()[0], true);
                auto index = _translate_expression(b, expr->arguments()[1], true);
                if (index->type() != nullptr && index->type()->is_scalar() &&
                    index->type() != Type::of<uint32_t>()) {
                    index = b.static_cast_(Type::of<uint32_t>(), index);
                }
                return b.call(expr->type(), ThreadGroupOp::WARP_READ_LANE,
                              {value, index});
            }
            case CallOp::WARP_READ_FIRST_ACTIVE_LANE: return cta_call(ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE);
            case CallOp::WARP_BROADCAST: return cta_call_uint32_lane_at(ThreadGroupOp::WARP_BROADCAST, 1u);
            case CallOp::WARP_SHUFFLE_XOR: return cta_call_uint32_lane_at(ThreadGroupOp::WARP_SHUFFLE_XOR, 1u);
            case CallOp::WARP_SHUFFLE_UP: return cta_call_uint32_lane_at(ThreadGroupOp::WARP_SHUFFLE_UP, 1u);
            case CallOp::WARP_SHUFFLE_DOWN: return cta_call_uint32_lane_at(ThreadGroupOp::WARP_SHUFFLE_DOWN, 1u);
            case CallOp::WARP_PREFIX_COUNT_BITS_INCLUSIVE: return cta_call(ThreadGroupOp::WARP_PREFIX_COUNT_BITS_INCLUSIVE);
            case CallOp::WARP_PREFIX_SUM_INCLUSIVE: return cta_call(ThreadGroupOp::WARP_PREFIX_SUM_INCLUSIVE);
            case CallOp::WARP_PREFIX_PRODUCT_INCLUSIVE: return cta_call(ThreadGroupOp::WARP_PREFIX_PRODUCT_INCLUSIVE);
            case CallOp::WARP_LAST_ACTIVE_LANE: return cta_call(ThreadGroupOp::WARP_LAST_ACTIVE_LANE);
            case CallOp::WARP_BALLOT_FIND_MSB: return cta_call(ThreadGroupOp::WARP_BALLOT_FIND_MSB);
            case CallOp::WARP_BALLOT_BIT_EXTRACT: return cta_call_uint32_lane_at(ThreadGroupOp::WARP_BALLOT_BIT_EXTRACT, 1u);
            case CallOp::WARP_INVERSE_BALLOT: return cta_call(ThreadGroupOp::WARP_INVERSE_BALLOT);
            case CallOp::SYNCHRONIZE_SUBGROUP: return cta_call(ThreadGroupOp::SYNCHRONIZE_SUBGROUP);
            case CallOp::WARP_MATCH_ANY: return cta_call(ThreadGroupOp::WARP_MATCH_ANY);
            case CallOp::WARP_MULTI_PREFIX_SUM: return cta_call(ThreadGroupOp::WARP_MULTI_PREFIX_SUM);
            case CallOp::WARP_MULTI_PREFIX_PRODUCT: return cta_call(ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT);
            case CallOp::WARP_MULTI_PREFIX_BIT_AND: return cta_call(ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND);
            case CallOp::WARP_MULTI_PREFIX_BIT_OR: return cta_call(ThreadGroupOp::WARP_MULTI_PREFIX_BIT_OR);
            case CallOp::WARP_MULTI_PREFIX_BIT_XOR: return cta_call(ThreadGroupOp::WARP_MULTI_PREFIX_BIT_XOR);
            case CallOp::WARP_MULTI_PREFIX_COUNT_BITS: return cta_call(ThreadGroupOp::WARP_MULTI_PREFIX_COUNT_BITS);
            case CallOp::WARP_CLUSTERED_SUM: return cta_call(ThreadGroupOp::WARP_CLUSTERED_SUM);
            case CallOp::WARP_CLUSTERED_PRODUCT: return cta_call(ThreadGroupOp::WARP_CLUSTERED_PRODUCT);
            case CallOp::WARP_CLUSTERED_MIN: return cta_call(ThreadGroupOp::WARP_CLUSTERED_MIN);
            case CallOp::WARP_CLUSTERED_MAX: return cta_call(ThreadGroupOp::WARP_CLUSTERED_MAX);
            case CallOp::WARP_CLUSTERED_BIT_AND: return cta_call(ThreadGroupOp::WARP_CLUSTERED_BIT_AND);
            case CallOp::WARP_CLUSTERED_BIT_OR: return cta_call(ThreadGroupOp::WARP_CLUSTERED_BIT_OR);
            case CallOp::WARP_CLUSTERED_BIT_XOR: return cta_call(ThreadGroupOp::WARP_CLUSTERED_BIT_XOR);
            case CallOp::QUAD_READ_LANE_AT: return cta_call_uint32_lane_at(ThreadGroupOp::QUAD_READ_LANE_AT, 1u);
            case CallOp::QUAD_SWAP_X: return cta_call(ThreadGroupOp::QUAD_SWAP_X);
            case CallOp::QUAD_SWAP_Y: return cta_call(ThreadGroupOp::QUAD_SWAP_Y);
            case CallOp::QUAD_SWAP_DIAGONAL: return cta_call(ThreadGroupOp::QUAD_SWAP_DIAGONAL);
            case CallOp::QUAD_ALL: return cta_call(ThreadGroupOp::QUAD_ALL);
            case CallOp::QUAD_ANY: return cta_call(ThreadGroupOp::QUAD_ANY);
            case CallOp::WARP_ROTATE: return cta_call_uint32_lane_at(ThreadGroupOp::WARP_ROTATE, 1u);
            case CallOp::INDIRECT_SET_DISPATCH_KERNEL: return resource_call(ResourceWriteOp::INDIRECT_DISPATCH_SET_KERNEL);
            case CallOp::INDIRECT_SET_DISPATCH_COUNT: return resource_call(ResourceWriteOp::INDIRECT_DISPATCH_SET_COUNT);
            case CallOp::TEXTURE2D_SAMPLE: return resource_call(ResourceQueryOp::TEXTURE2D_SAMPLE);
            case CallOp::TEXTURE2D_SAMPLE_LEVEL: return resource_call(ResourceQueryOp::TEXTURE2D_SAMPLE_LEVEL);
            case CallOp::TEXTURE2D_SAMPLE_GRAD: return resource_call(ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD);
            case CallOp::TEXTURE2D_SAMPLE_GRAD_LEVEL: return resource_call(ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD_LEVEL);
            case CallOp::TEXTURE3D_SAMPLE: return resource_call(ResourceQueryOp::TEXTURE3D_SAMPLE);
            case CallOp::TEXTURE3D_SAMPLE_LEVEL: return resource_call(ResourceQueryOp::TEXTURE3D_SAMPLE_LEVEL);
            case CallOp::TEXTURE3D_SAMPLE_GRAD: return resource_call(ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD);
            case CallOp::TEXTURE3D_SAMPLE_GRAD_LEVEL: return resource_call(ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD_LEVEL);
            case CallOp::CLOCK: return b.clock();
            // Cooperative vector operations. Reference arguments are lowered to
            // their uint32 byte offset, and the static buffer-data component
            // interpretation of each reference is appended as a constant
            // uint32 operand carrying the raw CoopRefVecType value.
            case CallOp::COOPERATIVE_MUL_ADD:
            case CallOp::COOPERATIVE_MUL:
            case CallOp::BINDLESS_COOPERATIVE_MUL_ADD:
            case CallOp::TYPED_BINDLESS_COOPERATIVE_MUL_ADD:
            case CallOp::BINDLESS_COOPERATIVE_MUL:
            case CallOp::TYPED_BINDLESS_COOPERATIVE_MUL:
            case CallOp::COOPERATIVE_OUTER_PRODUCT_ACCUMULATE:
            case CallOp::COOPERATIVE_VECTOR_ACCUMULATE:
            case CallOp::COOPERATIVE_VECTOR_LOAD:
            case CallOp::COOPERATIVE_VECTOR_STORE:
            case CallOp::COOPERATIVE_VECTOR_SPLAT:
            case CallOp::COOPERATIVE_VECTOR_CAST:
            case CallOp::BINDLESS_COOPERATIVE_VECTOR_LOAD:
            case CallOp::TYPED_BINDLESS_COOPERATIVE_VECTOR_LOAD:
            case CallOp::BINDLESS_COOPERATIVE_VECTOR_STORE:
            case CallOp::TYPED_BINDLESS_COOPERATIVE_VECTOR_STORE:
            case CallOp::COOPERATIVE_VECTOR_WORKGROUP_LOAD:
            case CallOp::COOPERATIVE_VECTOR_WORKGROUP_STORE:
            case CallOp::COOPERATIVE_VECTOR_DOT:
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
            case CallOp::COOPERATIVE_VECTOR_ISINF:
            case CallOp::COOPERATIVE_VECTOR_ISNAN:
            case CallOp::COOPERATIVE_VECTOR_SIN:
            case CallOp::COOPERATIVE_VECTOR_COS:
            case CallOp::COOPERATIVE_VECTOR_TAN:
            case CallOp::COOPERATIVE_VECTOR_ASIN:
            case CallOp::COOPERATIVE_VECTOR_ACOS:
            case CallOp::COOPERATIVE_VECTOR_SINH:
            case CallOp::COOPERATIVE_VECTOR_COSH:
            case CallOp::COOPERATIVE_VECTOR_ASINH:
            case CallOp::COOPERATIVE_VECTOR_ACOSH:
            case CallOp::COOPERATIVE_VECTOR_ATANH:
            case CallOp::COOPERATIVE_VECTOR_MIX:
            case CallOp::COOPERATIVE_VECTOR_LERP:
            case CallOp::COOPERATIVE_VECTOR_POW:
            case CallOp::COOPERATIVE_VECTOR_STEP:
            case CallOp::COOPERATIVE_VECTOR_SMOOTHSTEP:
            case CallOp::COOPERATIVE_VECTOR_ADD:
            case CallOp::COOPERATIVE_VECTOR_SUB:
            case CallOp::COOPERATIVE_VECTOR_MUL:
            case CallOp::COOPERATIVE_VECTOR_DIV:
            case CallOp::COOPERATIVE_VECTOR_LESS:
            case CallOp::COOPERATIVE_VECTOR_LESS_EQUAL:
            case CallOp::COOPERATIVE_VECTOR_GREATER:
            case CallOp::COOPERATIVE_VECTOR_GREATER_EQUAL:
            case CallOp::COOPERATIVE_VECTOR_EQUAL:
            case CallOp::COOPERATIVE_VECTOR_NOT_EQUAL:
                return _translate_cooperative_call(b, expr);
            // Source-codegen hints do not affect shader values. XIR already
            // preserves structured branches and switches.
            case CallOp::BRANCH:
            case CallOp::FLATTEN:
            case CallOp::FORCE_CASE: return nullptr;
            case CallOp::ASYNC_COPY:
                LUISA_NOT_IMPLEMENTED(
                    "AST ASYNC_COPY cannot be represented faithfully in XIR: the AST API models "
                    "SPIR-V events as uint32 values and exposes only ordinary lvalue references, "
                    "but OpUntypedGroupAsyncCopyKHR requires OpTypeEvent values and opposite "
                    "Workgroup/CrossWorkgroup untyped pointers.");
            default: {
                // The CUDA-only operation blocks describe PTX-level hardware
                // features. They have no XIR instruction of their own: the CUDA
                // AST backend lowers them straight to PTX, while neither the
                // XIR pipeline nor the HLSL/DXIL and SPIR-V code generators can
                // express a shared-memory mbarrier, a cluster barrier or a
                // cluster launch control transaction. Report the actual
                // requirement instead of the generic "op is not implemented",
                // which reads like a missing XIR feature rather than a backend
                // capability boundary.
                if (uses_cluster_launch_control(ast_op)) {
                    LUISA_ERROR_WITH_LOCATION(
                        "Operation '{}' is CUDA-only: cluster launch control, "
                        "shared-memory mbarriers and proxy fences are PTX-level "
                        "features with no XIR, HLSL or SPIR-V equivalent. "
                        "Compile this kernel for the CUDA backend, whose native "
                        "codegen emits the corresponding PTX.",
                        luisa::to_string(ast_op));
                }
                if (detail::is_cuda_graph_control_call(ast_op)) {
                    LUISA_ERROR_WITH_LOCATION(
                        "Operation '{}' is CUDA-only: device-side CUDA graph "
                        "control requires the CUDA device runtime (see "
                        "cuda_device_graph.h) and has no XIR lowering. Compile "
                        "this kernel for the CUDA backend.",
                        luisa::to_string(ast_op));
                }
                LUISA_NOT_IMPLEMENTED(
                    "AST Op {} is not implemented.",
                    luisa::to_string(ast_op));
            }
        }
        LUISA_NOT_IMPLEMENTED();
    }

    // Cooperative vector/matrix references carry only a uint32 byte offset at
    // runtime; their static component interpretation is appended to the call
    // as a constant uint32 operand with the raw CoopRefVecType value.
    [[nodiscard]] Value *_cooperative_interpretation(const Expression *ast_ref) noexcept {
        auto type = ast_ref->type();
        LUISA_ASSERT(type != nullptr &&
                         (type->is_cooperative_vector_ref() ||
                          type->is_cooperative_matrix_ref()),
                     "Cooperative reference operand must have a cooperative reference type.");
        auto interp = static_cast<uint32_t>(type->coop_vec_ref_type());
        return _module->create_constant(Type::of<uint32_t>(), &interp);
    }

    [[nodiscard]] Value *_translate_cooperative_call(XIRBuilder &b, const CallExpr *expr) noexcept {
        auto ast_op = expr->op();
        auto typed = ast_op == CallOp::TYPED_BINDLESS_COOPERATIVE_MUL_ADD ||
                     ast_op == CallOp::TYPED_BINDLESS_COOPERATIVE_MUL ||
                     ast_op == CallOp::TYPED_BINDLESS_COOPERATIVE_VECTOR_LOAD ||
                     ast_op == CallOp::TYPED_BINDLESS_COOPERATIVE_VECTOR_STORE;
        auto bindless_access = BindlessResourceAccess{
            .typed = typed, .uniform = false};
        auto &&ast_args = expr->arguments();
        auto base = [&](size_t i) noexcept {
            return _translate_expression(b, ast_args[i], false);
        };
        auto value = [&](size_t i) noexcept {
            return _translate_expression(b, ast_args[i], true);
        };
        switch (ast_op) {
            case CallOp::COOPERATIVE_MUL_ADD:
                // (matrix_buffer, matrix_ref, bias_buffer, bias_ref, input)
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_MUL_ADD,
                              {base(0), value(1), base(2), value(3), value(4),
                               _cooperative_interpretation(ast_args[1]),
                               _cooperative_interpretation(ast_args[3])},
                              bindless_access);
            case CallOp::BINDLESS_COOPERATIVE_MUL_ADD:
            case CallOp::TYPED_BINDLESS_COOPERATIVE_MUL_ADD:
                // (bindless_array, matrix_index, matrix_ref, bias_index, bias_ref, input)
                return b.call(expr->type(), ResourceReadOp::BINDLESS_COOPERATIVE_MUL_ADD,
                              {base(0), value(1), value(2), value(3), value(4), value(5),
                               _cooperative_interpretation(ast_args[2]),
                               _cooperative_interpretation(ast_args[4])},
                              bindless_access);
            case CallOp::COOPERATIVE_MUL:
                // (matrix_buffer, matrix_ref, input)
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_MUL,
                              {base(0), value(1), value(2),
                               _cooperative_interpretation(ast_args[1])},
                              bindless_access);
            case CallOp::BINDLESS_COOPERATIVE_MUL:
            case CallOp::TYPED_BINDLESS_COOPERATIVE_MUL:
                // (bindless_array, matrix_index, matrix_ref, input)
                return b.call(expr->type(), ResourceReadOp::BINDLESS_COOPERATIVE_MUL,
                              {base(0), value(1), value(2), value(3),
                               _cooperative_interpretation(ast_args[2])},
                              bindless_access);
            case CallOp::COOPERATIVE_OUTER_PRODUCT_ACCUMULATE:
                // (matrix_buffer, matrix_ref, input1, input2)
                return b.call(ResourceWriteOp::COOPERATIVE_OUTER_PRODUCT_ACCUMULATE,
                              {base(0), value(1), value(2), value(3),
                               _cooperative_interpretation(ast_args[1])},
                              bindless_access);
            case CallOp::COOPERATIVE_VECTOR_ACCUMULATE:
                // (vector_buffer, vector_ref, input)
                return b.call(ResourceWriteOp::COOPERATIVE_VECTOR_ACCUMULATE,
                              {base(0), value(1), value(2)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_LOAD:
                // (buffer, vector_ref)
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_LOAD,
                              {base(0), value(1)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_STORE:
                // (buffer, vector_ref, value)
                return b.call(ResourceWriteOp::COOPERATIVE_VECTOR_STORE,
                              {base(0), value(1), value(2)}, bindless_access);
            case CallOp::BINDLESS_COOPERATIVE_VECTOR_LOAD:
            case CallOp::TYPED_BINDLESS_COOPERATIVE_VECTOR_LOAD:
                // (bindless_array, buffer_index, vector_ref)
                return b.call(expr->type(), ResourceReadOp::BINDLESS_COOPERATIVE_VECTOR_LOAD,
                              {base(0), value(1), value(2)}, bindless_access);
            case CallOp::BINDLESS_COOPERATIVE_VECTOR_STORE:
            case CallOp::TYPED_BINDLESS_COOPERATIVE_VECTOR_STORE:
                // (bindless_array, buffer_index, vector_ref, value)
                return b.call(ResourceWriteOp::BINDLESS_COOPERATIVE_VECTOR_STORE,
                              {base(0), value(1), value(2), value(3)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_SPLAT:
                // (scalar)
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_SPLAT,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_CAST:
                // (coopvec)
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_CAST,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_WORKGROUP_LOAD:
                // (shared_array, index)
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_WORKGROUP_LOAD,
                              {base(0), value(1)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_WORKGROUP_STORE:
                // (shared_array, index, value)
                return b.call(ResourceWriteOp::COOPERATIVE_VECTOR_WORKGROUP_STORE,
                              {base(0), value(1), value(2)}, bindless_access);
            // Future cooperative-vector element-wise operations. These lower to
            // pure-value ResourceReadOps (no resource operands); every backend
            // currently rejects them with a placeholder assertion.
            case CallOp::COOPERATIVE_VECTOR_DOT:
                // (a, b) -> scalar
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_DOT,
                              {value(0), value(1)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_ABS:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_ABS,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_SIGN:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_SIGN,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_FLOOR:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_FLOOR,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_CEIL:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_CEIL,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_FRACT:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_FRACT,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_TRUNC:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_TRUNC,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_ROUND:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_ROUND,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_RINT:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_RINT,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_SQRT:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_SQRT,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_RSQRT:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_RSQRT,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_EXP2:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_EXP2,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_EXP10:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_EXP10,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_LOG2:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_LOG2,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_LOG10:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_LOG10,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_SATURATE:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_SATURATE,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_ISINF:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_ISINF,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_ISNAN:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_ISNAN,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_SIN:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_SIN,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_COS:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_COS,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_TAN:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_TAN,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_ASIN:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_ASIN,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_ACOS:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_ACOS,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_SINH:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_SINH,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_COSH:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_COSH,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_ASINH:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_ASINH,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_ACOSH:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_ACOSH,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_ATANH:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_ATANH,
                              {value(0)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_MIX:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_MIX,
                              {value(0), value(1), value(2)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_LERP:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_LERP,
                              {value(0), value(1), value(2)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_POW:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_POW,
                              {value(0), value(1)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_STEP:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_STEP,
                              {value(0), value(1)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_SMOOTHSTEP:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_SMOOTHSTEP,
                              {value(0), value(1), value(2)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_ADD:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_ADD,
                              {value(0), value(1)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_SUB:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_SUB,
                              {value(0), value(1)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_MUL:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_MUL,
                              {value(0), value(1)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_DIV:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_DIV,
                              {value(0), value(1)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_LESS:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_LESS,
                              {value(0), value(1)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_LESS_EQUAL:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_LESS_EQUAL,
                              {value(0), value(1)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_GREATER:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_GREATER,
                              {value(0), value(1)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_GREATER_EQUAL:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_GREATER_EQUAL,
                              {value(0), value(1)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_EQUAL:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_EQUAL,
                              {value(0), value(1)}, bindless_access);
            case CallOp::COOPERATIVE_VECTOR_NOT_EQUAL:
                return b.call(expr->type(), ResourceReadOp::COOPERATIVE_VECTOR_NOT_EQUAL,
                              {value(0), value(1)}, bindless_access);
            default: break;
        }
        LUISA_ERROR_WITH_LOCATION("Unexpected cooperative operation {}.",
                                  luisa::to_string(ast_op));
    }

    [[nodiscard]] Value *_translate_cast_expr(XIRBuilder &b, const CastExpr *expr) noexcept {
        auto value = _translate_expression(b, expr->expression(), true);
        switch (expr->op()) {
            case compute::CastOp::STATIC: return _type_cast_if_necessary(b, expr->type(), value);
            case compute::CastOp::BITWISE: return b.bit_cast_if_necessary(expr->type(), value);
        }
        LUISA_ERROR_WITH_LOCATION("Unexpected cast operation.");
    }

    [[nodiscard]] Value *_translate_expression(XIRBuilder &b, const Expression *expr, bool load_lval) noexcept {
        LUISA_ASSERT(expr != nullptr, "Expression must not be null.");
        switch (expr->tag()) {
            case Expression::Tag::UNARY: return _translate_unary_expr(b, static_cast<const UnaryExpr *>(expr));
            case Expression::Tag::BINARY: return _translate_binary_expr(b, static_cast<const BinaryExpr *>(expr));
            case Expression::Tag::MEMBER: return _translate_member_expr(b, static_cast<const MemberExpr *>(expr), load_lval);
            case Expression::Tag::ACCESS: return _translate_member_or_access_expr(b, expr, load_lval);
            case Expression::Tag::LITERAL: return _translate_literal_expr(static_cast<const LiteralExpr *>(expr));
            case Expression::Tag::REF: return _translate_ref_expr(b, static_cast<const RefExpr *>(expr), load_lval);
            case Expression::Tag::CONSTANT: return _translate_constant_expr(static_cast<const ConstantExpr *>(expr));
            case Expression::Tag::CALL: return _translate_call_expr(b, static_cast<const CallExpr *>(expr));
            case Expression::Tag::CAST: return _translate_cast_expr(b, static_cast<const CastExpr *>(expr));
            case Expression::Tag::TYPE_ID: {
                auto type_id = static_cast<const TypeIDExpr *>(expr);
                // Keep parity with source codegen paths: type IDs remain
                // reserved and lower to zero until a stable shared ABI exists.
                auto value = uint64_t{0u};
                return _module->create_constant(type_id->type(), &value);
            }
            case Expression::Tag::STRING_ID: {
                auto string_id = static_cast<const StringIDExpr *>(expr);
                auto value = luisa::hash_value(string_id->data());
                return _module->create_constant(string_id->type(), &value);
            }
            case Expression::Tag::FUNC_REF: LUISA_NOT_IMPLEMENTED();
            case Expression::Tag::CPUCUSTOM: {
                auto custom = static_cast<const CpuCustomOpExpr *>(expr);
                LUISA_ASSERT(_config.lower_cpu_custom_ops,
                             "CpuCallable requires an explicitly opted-in host-JIT backend.");
                LUISA_ASSERT(custom->arg() != nullptr && custom->arg()->type() == custom->type(),
                             "CpuCallable argument and result types must match.");
                auto [iter, inserted] = _cpu_custom_functions.try_emplace(custom->type(), nullptr);
                if (inserted) {
                    auto external = _module->create_external_function(nullptr);
                    external->set_name("luisa_cpu_custom");
                    external->create_argument(Type::of<uint64_t>(), false);
                    external->create_argument(Type::of<uint64_t>(), false);
                    external->create_argument(custom->type(), true);
                    iter->second = external;
                }
                // CpuCallable has value-in/value-out semantics. Always use a local
                // copy so rvalues are legal and the host closure cannot overwrite a
                // source lvalue unless the DSL assigns the returned value.
                auto input = _translate_expression(b, custom->arg(), true);
                auto temporary = b.alloca_local(custom->type());
                b.store(temporary, input);
                auto callback = reinterpret_cast<uint64_t>(custom->func());
                auto user_data = reinterpret_cast<uint64_t>(custom->user_data());
                auto callback_value = _module->create_constant(Type::of<uint64_t>(), &callback);
                auto user_data_value = _module->create_constant(Type::of<uint64_t>(), &user_data);
                static_cast<void>(b.call(nullptr, iter->second,
                                         {callback_value, user_data_value, temporary}));
                return b.load(custom->type(), temporary);
            }
            case Expression::Tag::GPUCUSTOM: LUISA_NOT_IMPLEMENTED();
        }
        return nullptr;
    }

    template<typename T>
    auto _commented(T inst) noexcept {
        if (inst == nullptr) { return inst; }
        for (auto comment : _current.comments) {
            inst->add_comment(comment->comment());
        }
        _current.comments.clear();
        return inst;
    }

    void _collect_comment(const Statement *stmt) noexcept {
        LUISA_ASSERT(stmt->tag() == Statement::Tag::COMMENT, "Unexpected statement type.");
        _current.comments.emplace_back(static_cast<const CommentStmt *>(stmt));
    }

    void _translate_switch_stmt(XIRBuilder &b, const SwitchStmt *ast_switch, luisa::span<const Statement *const> cdr) noexcept {
        auto old_break_continue_target = _current.break_continue_target;
        auto value = _translate_expression(b, ast_switch->expression(), true);
        auto inst = _commented(b.switch_(value));
        auto merge_block = inst->create_merge_block();
        // Nested conditional breaks leave this switch just like its trailing
        // case break; continue still targets the enclosing loop.
        _current.break_continue_target = {.break_target = merge_block,
                                          .continue_target = old_break_continue_target.continue_target};
        auto case_break_removed = [](auto stmt_span) noexcept {
            while (!stmt_span.empty() &&
                   (stmt_span.back()->tag() == Statement::Tag::BREAK ||
                    stmt_span.back()->tag() == Statement::Tag::COMMENT)) {
                stmt_span = stmt_span.subspan(0, stmt_span.size() - 1);
            }
            return stmt_span;
        };
        for (auto s : ast_switch->body()->statements()) {
            switch (s->tag()) {
                case Statement::Tag::SWITCH_CASE:
                case Statement::Tag::SWITCH_CASE_GROUP: {
                    auto ast_case = static_cast<const SwitchCaseStmt *>(s);
                    auto case_block = _commented(inst->parent_function()->create_basic_block());
                    for (auto expression : ast_case->expressions()) {
                        LUISA_ASSERT(expression->tag() == Expression::Tag::LITERAL,
                                     "Unexpected switch case expression.");
                        auto ast_literal = static_cast<const LiteralExpr *>(expression);
                        auto case_value = luisa::visit(
                            []<typename T>(T x) noexcept -> SwitchInst::case_value_type {
                                if constexpr (std::is_integral_v<T>) {
                                    if constexpr (std::is_same_v<T, bool>) {
                                        return static_cast<SwitchInst::case_value_type>(x);
                                    } else if constexpr (std::is_signed_v<T>) {
                                        using U = std::make_unsigned_t<T>;
                                        return static_cast<SwitchInst::case_value_type>(
                                            luisa::bit_cast<U>(x));
                                    } else {
                                        return static_cast<SwitchInst::case_value_type>(x);
                                    }
                                } else {
                                    LUISA_ERROR_WITH_LOCATION("Unexpected literal integer in switch case.");
                                }
                            },
                            ast_literal->value());
                        inst->add_case(case_value, case_block);
                    }
                    b.set_insertion_point(case_block);
                    auto case_stmts = case_break_removed(ast_case->body()->statements());
                    _translate_statements(b, case_stmts);
                    if (!b.is_insertion_point_terminator()) { b.br(merge_block); }
                    break;
                }
                case Statement::Tag::SWITCH_DEFAULT: {
                    LUISA_ASSERT(inst->default_block() == nullptr,
                                 "Multiple default blocks in a switch statement.");
                    auto default_block = inst->create_default_block();
                    b.set_insertion_point(default_block);
                    auto ast_default = static_cast<const SwitchDefaultStmt *>(s);
                    auto case_stmts = case_break_removed(ast_default->body()->statements());
                    _translate_statements(b, case_stmts);
                    if (!b.is_insertion_point_terminator()) { b.br(merge_block); }
                    break;
                }
                case Statement::Tag::COMMENT: {
                    _collect_comment(s);
                    break;
                }
                default: LUISA_ERROR_WITH_LOCATION("Unexpected statement in switch body.");
            }
        }
        if (inst->default_block() == nullptr) {
            b.set_insertion_point(inst->create_default_block());
            b.br(merge_block);
        }
        _current.break_continue_target = old_break_continue_target;
        b.set_insertion_point(merge_block);
        auto reaches_merge = false;
        for (auto &&use : merge_block->use_list()) {
            if (use->user() != inst) {
                reaches_merge = true;
                break;
            }
        }
        if (!reaches_merge) {
            b.unreachable_();
            return;
        }
        _translate_statements(b, cdr);
    }

    void _translate_if_stmt(XIRBuilder &b, const IfStmt *ast_if, luisa::span<const Statement *const> cdr) noexcept {
        auto cond = _translate_expression(b, ast_if->condition(), true);
        cond = b.static_cast_if_necessary(Type::of<bool>(), cond);
        auto inst = _commented(b.if_(cond));
        auto merge_block = inst->create_merge_block();
        auto reaches_merge = false;
        // true branch
        {
            b.set_insertion_point(inst->create_true_block());
            _translate_statements(b, ast_if->true_branch()->statements());
            if (!b.is_insertion_point_terminator()) {
                b.br(merge_block);
                reaches_merge = true;
            }
        }
        // false branch
        {
            b.set_insertion_point(inst->create_false_block());
            _translate_statements(b, ast_if->false_branch()->statements());
            if (!b.is_insertion_point_terminator()) {
                b.br(merge_block);
                reaches_merge = true;
            }
        }
        // merge block
        b.set_insertion_point(merge_block);
        if (!reaches_merge) {
            b.unreachable_();
            return;
        }
        _translate_statements(b, cdr);
    }

    void _translate_ray_query_regions(
        XIRBuilder &b, const Statement *owner,
        const Expression *query,
        const ScopeStmt *surface_handler,
        const ScopeStmt *procedural_handler,
        luisa::span<const CommentStmt *const> dispatch_comments,
        luisa::span<const Statement *const> cdr) noexcept {
        // Structured ray queries do not expose break/continue targets from an
        // enclosing statement, and nesting is not supported by the AST/XIR
        // contract. The frontend preflight applies the same restriction to a
        // canonical inline query before selecting this path.
        auto old_break_continue_target =
            std::exchange(_current.break_continue_target, {});
        LUISA_ASSERT(_current.rq == nullptr,
                     "Nested ray query statements are not supported.");
        _current.rq = owner;

        auto loop_inst = _commented(b.ray_query_loop());
        auto dispatch_block = loop_inst->create_dispatch_block();
        auto merge_block = loop_inst->create_merge_block();

        b.set_insertion_point(dispatch_block);
        auto query_object = _translate_expression(b, query, false);
        auto dispatch_inst = _commented(
            b.ray_query_dispatch(query_object));
        for (auto comment : dispatch_comments) {
            dispatch_inst->add_comment(comment->comment());
        }
        dispatch_inst->set_exit_block(merge_block);

        {
            b.set_insertion_point(
                dispatch_inst->create_on_surface_candidate_block());
            _translate_statements(b, surface_handler->statements());
            if (!b.is_insertion_point_terminator()) {
                b.br(dispatch_block);
            }
        }
        {
            b.set_insertion_point(
                dispatch_inst->create_on_procedural_candidate_block());
            _translate_statements(b, procedural_handler->statements());
            if (!b.is_insertion_point_terminator()) {
                b.br(dispatch_block);
            }
        }

        _current.break_continue_target = old_break_continue_target;
        _current.rq = nullptr;
        b.set_insertion_point(merge_block);
        _translate_statements(b, cdr);
    }

    void _translate_loop_stmt(XIRBuilder &b, const LoopStmt *ast_loop, luisa::span<const Statement *const> cdr) noexcept {
        if (auto iter = _current.inline_ray_query_loops.find(ast_loop);
            iter != _current.inline_ray_query_loops.end()) {
            auto &&match = iter->second;
            return _translate_ray_query_regions(
                b, ast_loop, match.query,
                match.surface_handler, match.procedural_handler,
                match.dispatch_comments, cdr);
        }
        auto inst = _commented(b.simple_loop());
        auto merge_block = inst->create_merge_block();
        auto body_block = inst->create_body_block();
        auto old_break_continue_target = std::exchange(_current.break_continue_target, {});
        // body block
        {
            _current.break_continue_target = {.break_target = merge_block,
                                              .continue_target = body_block};
            b.set_insertion_point(body_block);
            _translate_statements(b, ast_loop->body()->statements());
            if (!b.is_insertion_point_terminator()) { b.br(inst->body_block()); }
            _current.break_continue_target = {};
        }
        // merge block
        _current.break_continue_target = old_break_continue_target;
        b.set_insertion_point(merge_block);
        auto reaches_merge = false;
        for (auto &&use : merge_block->use_list()) {
            if (use->user() != inst) {
                reaches_merge = true;
                break;
            }
        }
        if (!reaches_merge) {
            b.unreachable_();
            return;
        }
        _translate_statements(b, cdr);
    }

    void _translate_autodiff_stmt(XIRBuilder &b, const AutoDiffStmt *ast_autodiff, luisa::span<const Statement *const> cdr) noexcept {
        // we do not support break/continue in autodiff statement
        auto old_break_continue_target = std::exchange(_current.break_continue_target, {});
        auto inst = _commented(b.autodiff_scope());
        auto merge_block = inst->create_merge_block();
        // entry block
        {
            b.set_insertion_point(inst->create_entry_block());
            _translate_statements(b, ast_autodiff->body()->statements());
            if (!b.is_insertion_point_terminator()) { b.br(merge_block); }
        }
        // merge block
        _current.break_continue_target = old_break_continue_target;
        b.set_insertion_point(merge_block);
        _translate_statements(b, cdr);
    }

    [[nodiscard]] static bool _scope_has_top_level_break(const ScopeStmt *scope) noexcept {
        if (scope == nullptr) { return false; }
        for (const Statement *stmt : scope->statements()) {
            if (stmt == nullptr) { continue; }
            switch (stmt->tag()) {
                case Statement::Tag::BREAK: return true;
                case Statement::Tag::SCOPE:
                    if (_scope_has_top_level_break(static_cast<const ScopeStmt *>(stmt))) {
                        return true;
                    }
                    break;
                case Statement::Tag::IF: {
                    auto *ifs = static_cast<const IfStmt *>(stmt);
                    if (_scope_has_top_level_break(ifs->true_branch()) ||
                        _scope_has_top_level_break(ifs->false_branch())) {
                        return true;
                    }
                    break;
                }
                case Statement::Tag::AUTO_DIFF:
                    if (_scope_has_top_level_break(static_cast<const AutoDiffStmt *>(stmt)->body())) {
                        return true;
                    }
                    break;
                default:
                    // Inner loops, switches, ray queries, and nested spawns trap their own breaks.
                    break;
            }
        }
        return false;
    }

    void _translate_job_body_block(XIRBuilder &b, const ScopeStmt *scope) noexcept {
        auto old_bc = std::exchange(_current.break_continue_target, {});
        if (_scope_has_top_level_break(scope)) {
            auto *loop_inst = b.simple_loop();
            auto *body_block = loop_inst->create_body_block();
            auto *merge_block = loop_inst->create_merge_block();
            _current.break_continue_target = {
                .break_target = merge_block,
                .continue_target = nullptr};
            b.set_insertion_point(body_block);
            _translate_statements(b, scope->statements());
            if (!b.is_insertion_point_terminator()) {
                b.break_(merge_block);
            }
            bool reaches_merge = false;
            for (auto &&use : merge_block->use_list()) {
                if (use->user() != loop_inst) {
                    reaches_merge = true;
                    break;
                }
            }
            b.set_insertion_point(merge_block);
            if (!reaches_merge) {
                b.unreachable_();
            }
        } else {
            _current.break_continue_target = {};
            _translate_statements(b, scope->statements());
        }
        _current.break_continue_target = old_bc;
    }

    static void _collect_vars_in_scope(
        const ScopeStmt *scope,
        luisa::unordered_map<uint32_t, Variable> &var_by_uid,
        luisa::vector<uint32_t> &order) noexcept {
        if (scope == nullptr) { return; }
        traverse_expressions<true>(
            scope,
            [&](const Expression *expr) noexcept {
                if (expr != nullptr && expr->tag() == Expression::Tag::REF) {
                    auto v = static_cast<const RefExpr *>(expr)->variable();
                    if (var_by_uid.try_emplace(v.uid(), v).second) {
                        order.emplace_back(v.uid());
                    }
                }
            },
            [](const Statement *) noexcept {},
            [](const Statement *) noexcept {});
    }

    static void _collect_vars_in_expr(
        const Expression *expr,
        luisa::unordered_set<uint32_t> &out) noexcept {
        if (expr == nullptr) { return; }
        traverse_subexpressions(
            expr,
            [&](const Expression *sub) noexcept {
                if (sub != nullptr && sub->tag() == Expression::Tag::REF) {
                    out.emplace(static_cast<const RefExpr *>(sub)->variable().uid());
                }
            },
            [](const Expression *) noexcept {});
    }

    static void _collect_vars_outside_stmt(
        const Statement *stmt, const Statement *skip,
        luisa::unordered_set<uint32_t> &out) noexcept {
        if (stmt == nullptr || stmt == skip) { return; }
        switch (stmt->tag()) {
            case Statement::Tag::BREAK:
            case Statement::Tag::CONTINUE:
            case Statement::Tag::COMMENT: break;
            case Statement::Tag::RETURN: {
                _collect_vars_in_expr(static_cast<const ReturnStmt *>(stmt)->expression(), out);
                break;
            }
            case Statement::Tag::SCOPE: {
                for (auto *s : static_cast<const ScopeStmt *>(stmt)->statements()) {
                    _collect_vars_outside_stmt(s, skip, out);
                }
                break;
            }
            case Statement::Tag::IF: {
                auto *ifs = static_cast<const IfStmt *>(stmt);
                _collect_vars_in_expr(ifs->condition(), out);
                _collect_vars_outside_stmt(ifs->true_branch(), skip, out);
                _collect_vars_outside_stmt(ifs->false_branch(), skip, out);
                break;
            }
            case Statement::Tag::LOOP: {
                auto *ls = static_cast<const LoopStmt *>(stmt);
                _collect_vars_outside_stmt(ls->body(), skip, out);
                break;
            }
            case Statement::Tag::EXPR: {
                _collect_vars_in_expr(static_cast<const ExprStmt *>(stmt)->expression(), out);
                break;
            }
            case Statement::Tag::SWITCH: {
                auto *sw = static_cast<const SwitchStmt *>(stmt);
                _collect_vars_in_expr(sw->expression(), out);
                _collect_vars_outside_stmt(sw->body(), skip, out);
                break;
            }
            case Statement::Tag::SWITCH_CASE:
            case Statement::Tag::SWITCH_CASE_GROUP: {
                auto *sc = static_cast<const SwitchCaseStmt *>(stmt);
                for (auto *e : sc->expressions()) { _collect_vars_in_expr(e, out); }
                _collect_vars_outside_stmt(sc->body(), skip, out);
                break;
            }
            case Statement::Tag::SWITCH_DEFAULT: {
                _collect_vars_outside_stmt(static_cast<const SwitchDefaultStmt *>(stmt)->body(), skip, out);
                break;
            }
            case Statement::Tag::ASSIGN: {
                auto *as = static_cast<const AssignStmt *>(stmt);
                _collect_vars_in_expr(as->lhs(), out);
                _collect_vars_in_expr(as->rhs(), out);
                break;
            }
            case Statement::Tag::FOR: {
                auto *fs = static_cast<const ForStmt *>(stmt);
                _collect_vars_in_expr(fs->variable(), out);
                _collect_vars_in_expr(fs->condition(), out);
                _collect_vars_in_expr(fs->step(), out);
                _collect_vars_outside_stmt(fs->body(), skip, out);
                break;
            }
            case Statement::Tag::RAY_QUERY: {
                auto *rq = static_cast<const RayQueryStmt *>(stmt);
                _collect_vars_in_expr(rq->query(), out);
                _collect_vars_outside_stmt(rq->on_triangle_candidate(), skip, out);
                _collect_vars_outside_stmt(rq->on_procedural_candidate(), skip, out);
                break;
            }
            case Statement::Tag::SUSPEND: {
                auto *su = static_cast<const SuspendStmt *>(stmt);
                for (auto &&fe : su->frame_exports()) { _collect_vars_in_expr(fe.value, out); }
                for (auto *bv : su->extension_binding_values()) { _collect_vars_in_expr(bv, out); }
                break;
            }
            case Statement::Tag::AUTO_DIFF: {
                _collect_vars_outside_stmt(static_cast<const AutoDiffStmt *>(stmt)->body(), skip, out);
                break;
            }
            case Statement::Tag::SPAWN: {
                auto *sp = static_cast<const SpawnStmt *>(stmt);
                for (auto &&job : sp->jobs()) {
                    _collect_vars_outside_stmt(&job->body, skip, out);
                }
                break;
            }
            case Statement::Tag::PRINT: {
                for (auto *a : static_cast<const PrintStmt *>(stmt)->arguments()) {
                    _collect_vars_in_expr(a, out);
                }
                break;
            }
            case Statement::Tag::DEBUG_BREAK: {
                for (auto *w : static_cast<const DebugBreakStmt *>(stmt)->watches()) {
                    _collect_vars_in_expr(w, out);
                }
                break;
            }
        }
    }

    void _translate_spawn_stmt(
        XIRBuilder &b, const SpawnStmt *ast_spawn,
        luisa::span<const Statement *const> cdr) noexcept {
        if (ast_spawn->job_count() == 0u) {
            _current.comments.clear();
            return _translate_statements(b, cdr);
        }
        const uint32_t site_id = _spawn_counter++;
        auto *parent_ast = _current.ast;
        auto saved_inline_rq = _current.inline_ray_query_loops;

        // Gather all variables outside ast_spawn and in each job body.
        luisa::unordered_set<uint32_t> outside_uids;
        _collect_vars_outside_stmt(parent_ast->body(), ast_spawn, outside_uids);
        luisa::unordered_set<uint32_t> arg_uids;
        for (auto ast_arg : parent_ast->arguments()) {
            arg_uids.emplace(ast_arg.uid());
        }

        const size_t num_jobs = ast_spawn->job_count();
        luisa::vector<luisa::unordered_map<uint32_t, Variable>> job_vars(num_jobs);
        luisa::vector<luisa::vector<uint32_t>> job_var_order(num_jobs);
        luisa::unordered_map<uint32_t, uint32_t> var_job_ref_count;
        luisa::unordered_map<uint32_t, Variable> all_var_by_uid;
        luisa::vector<uint32_t> all_var_order;

        for (size_t m = 0u; m < num_jobs; ++m) {
            _collect_vars_in_scope(&ast_spawn->job(m).body, job_vars[m], job_var_order[m]);
            for (uint32_t uid : job_var_order[m]) {
                var_job_ref_count[uid] += 1u;
                if (all_var_by_uid.try_emplace(uid, job_vars[m].at(uid)).second) {
                    all_var_order.emplace_back(uid);
                }
            }
        }

        struct CapturedVarPlan {
            Variable var;
            const Type *type{nullptr};
            bool is_lvalue{false};
            bool is_reference_arg{false};
            bool is_resource{false};
            bool is_builtin{false};
            Value *parent_operand{nullptr};
            Value *parent_ref_arg{nullptr};
        };
        luisa::vector<CapturedVarPlan> captures;
        luisa::unordered_map<uint32_t, uint32_t> uid_to_capture_idx;

        for (uint32_t uid : all_var_order) {
            auto v = all_var_by_uid.at(uid);
            bool captured = !v.is_local() ||
                            arg_uids.contains(uid) ||
                            outside_uids.contains(uid) ||
                            var_job_ref_count[uid] > 1u;
            if (!captured) { continue; }

            CapturedVarPlan plan{};
            plan.var = v;
            plan.type = (v.type()->is_cooperative_vector_ref() ||
                         v.type()->is_cooperative_matrix_ref()) ?
                            Type::of<uint32_t>() :
                            v.type();
            if (auto *bound = _current.variables.lookup(v)) {
                if (bound->type()->is_resource() || v.is_resource() || v.type()->is_custom()) {
                    plan.is_resource = true;
                    plan.is_lvalue = false;
                    plan.parent_operand = bound;
                } else if (bound->is_lvalue()) {
                    plan.is_lvalue = true;
                    if (bound->isa<Argument>() && static_cast<Argument *>(bound)->is_reference()) {
                        plan.is_reference_arg = true;
                        plan.parent_ref_arg = bound;
                        auto *staged = b.alloca_local(plan.type);
                        staged->set_name(luisa::format("__spawn_stage_{}_{}", site_id, uid));
                        b.store(staged, b.load(plan.type, bound));
                        plan.parent_operand = staged;
                    } else {
                        plan.parent_operand = bound;
                    }
                } else {
                    plan.is_lvalue = false;
                    plan.parent_operand = bound;
                }
            } else if (v.is_builtin()) {
                plan.is_builtin = true;
                plan.is_lvalue = false;
                plan.parent_operand = _translate_builtin_variable(v);
            } else {
                LUISA_ERROR_WITH_LOCATION("Unresolved captured variable UID {} inside $spawn.", uid);
            }
            uid_to_capture_idx.emplace(uid, static_cast<uint32_t>(captures.size()));
            captures.emplace_back(plan);
        }

        luisa::vector<Value *> parent_call_args;
        parent_call_args.reserve(captures.size());
        for (auto &cap : captures) {
            parent_call_args.emplace_back(cap.parent_operand);
        }

        auto *site_fn = _module->create_callable(nullptr);
        site_fn->set_name(luisa::format("coro_spawn_site_{}", site_id));
        static_cast<void>(site_fn->create_metadata<SignatureConstraintMD>());
        static_cast<void>(site_fn->create_metadata<NoInlineMD>());
        site_fn->create_metadata<CoroSpawnMD>()->descriptor = CoroSpawnDescriptor{
            .role = CoroSpawnRole::SITE,
            .job_index = 0u,
            .name = {}};

        luisa::vector<Argument *> site_capture_args;
        luisa::vector<luisa::string> capture_names;
        site_capture_args.reserve(captures.size());
        capture_names.reserve(captures.size());
        for (size_t c = 0u; c < captures.size(); ++c) {
            auto &cap = captures[c];
            auto *a = site_fn->create_argument(cap.type, cap.is_lvalue);
            auto vname = parent_ast->get_variable_name(cap.var.uid());
            auto arg_name = vname.empty() ? luisa::format("__spawn_cap_{}", cap.var.uid()) : luisa::string{vname};
            a->set_name(arg_name);
            capture_names.emplace_back(std::move(arg_name));
            site_capture_args.emplace_back(a);
        }

        XIRBuilder sb;
        sb.set_insertion_point(site_fn->create_body_block());

        for (size_t m = 0u; m < num_jobs; ++m) {
            auto &&job = ast_spawn->job(m);
            auto *job_fn = _module->create_callable(nullptr);
            job_fn->set_name(luisa::format("coro_spawn_job_{}_{}", site_id, m));
            static_cast<void>(job_fn->create_metadata<SignatureConstraintMD>());
            static_cast<void>(job_fn->create_metadata<NoInlineMD>());
            job_fn->create_metadata<CoroSpawnMD>()->descriptor = CoroSpawnDescriptor{
                .role = CoroSpawnRole::JOB,
                .job_index = static_cast<uint32_t>(m),
                .name = job.name};

            // Collect per-job captured indices (preserving deterministic order).
            luisa::vector<uint32_t> job_capture_indices;
            for (uint32_t uid : job_var_order[m]) {
                if (auto it = uid_to_capture_idx.find(uid); it != uid_to_capture_idx.end()) {
                    job_capture_indices.emplace_back(it->second);
                }
            }

            luisa::vector<Value *> site_to_job_args;
            luisa::vector<Argument *> job_cap_args;
            job_cap_args.reserve(job_capture_indices.size());
            for (uint32_t cap_idx : job_capture_indices) {
                auto &cap = captures[cap_idx];
                auto *ja = job_fn->create_argument(cap.type, cap.is_lvalue);
                ja->set_name(capture_names[cap_idx]);
                job_cap_args.emplace_back(ja);
                site_to_job_args.emplace_back(site_capture_args[cap_idx]);
            }

            // Translate job_fn body in an isolated Current context.
            {
                Current saved_current = std::exchange(
                    _current,
                    Current{.f = job_fn,
                            .ast = parent_ast,
                            .inline_ray_query_loops = saved_inline_rq});
                XIRBuilder jb;
                jb.set_insertion_point(job_fn->create_body_block());
                for (size_t ci = 0u; ci < job_capture_indices.size(); ++ci) {
                    auto &cap = captures[job_capture_indices[ci]];
                    auto *ja = job_cap_args[ci];
                    if (cap.is_builtin) {
                        auto *local = jb.alloca_local(cap.type);
                        local->set_name(capture_names[job_capture_indices[ci]]);
                        jb.store(local, ja);
                        static_cast<void>(_current.variables.bind(cap.var, local));
                    } else {
                        static_cast<void>(_current.variables.bind(cap.var, ja));
                    }
                }
                for (uint32_t uid : job_var_order[m]) {
                    if (_current.variables.contains(job_vars[m].at(uid))) { continue; }
                    auto v = job_vars[m].at(uid);
                    auto *ltype = (v.type()->is_cooperative_vector_ref() ||
                                   v.type()->is_cooperative_matrix_ref()) ?
                                      Type::of<uint32_t>() :
                                      v.type();
                    auto *priv = jb.alloca_local(ltype);
                    auto vname = parent_ast->get_variable_name(uid);
                    priv->set_name(vname.empty() ? luisa::format("_reg_{}", uid) : vname);
                    static_cast<void>(_current.variables.bind(v, priv));
                }
                _translate_job_body_block(jb, &job.body);
                if (!jb.is_insertion_point_terminator()) {
                    jb.return_void();
                }
                _current = std::move(saved_current);
            }

            sb.call(nullptr, job_fn, site_to_job_args);
        }
        sb.return_void();

        // Restore parent insertion context and call site_fn + stage writebacks.
        static_cast<void>(_commented(b.call(nullptr, site_fn, parent_call_args)));
        for (auto &cap : captures) {
            if (cap.is_reference_arg) {
                b.store(cap.parent_ref_arg, b.load(cap.type, cap.parent_operand));
            }
        }
        _translate_statements(b, cdr);
    }

    void _translate_for_stmt(XIRBuilder &b, const ForStmt *ast_for, luisa::span<const Statement *const> cdr) noexcept {
        auto var = _translate_expression(b, ast_for->variable(), false);
        auto inst = _commented(b.loop());
        auto merge_block = inst->create_merge_block();
        auto prepare_block = inst->create_prepare_block();
        auto body_block = inst->create_body_block();
        auto update_block = inst->create_update_block();
        auto old_break_continue_target = std::exchange(_current.break_continue_target, {});
        // prepare block
        {
            b.set_insertion_point(prepare_block);
            auto cond = _translate_expression(b, ast_for->condition(), true);
            cond = b.static_cast_if_necessary(Type::of<bool>(), cond);
            b.cond_br(cond, body_block, merge_block);
        }
        // body block
        {
            _current.break_continue_target = {.break_target = merge_block,
                                              .continue_target = update_block};
            b.set_insertion_point(body_block);
            _translate_statements(b, ast_for->body()->statements());
            if (!b.is_insertion_point_terminator()) { b.br(update_block); }
            _current.break_continue_target = {};
        }
        // update block
        {
            b.set_insertion_point(update_block);
            auto t = ast_for->variable()->type();
            // var += step
            auto step = _translate_expression(b, ast_for->step(), true);
            auto cast_step = _type_cast_if_necessary(b, t, step);
            auto prev = b.load(t, var);
            auto next = b.call(t, ArithmeticOp::BINARY_ADD, {prev, cast_step});
            b.store(var, next);
            // jump back to prepare block
            b.br(prepare_block);
        }
        // merge block
        _current.break_continue_target = old_break_continue_target;
        b.set_insertion_point(merge_block);
        _translate_statements(b, cdr);
    }

    void _translate_ray_query_stmt(XIRBuilder &b, const RayQueryStmt *ast_ray_query, luisa::span<const Statement *const> cdr) noexcept {
        return _translate_ray_query_regions(
            b, ast_ray_query, ast_ray_query->query(),
            ast_ray_query->on_triangle_candidate(),
            ast_ray_query->on_procedural_candidate(), {}, cdr);
    }

    void _translate_statements(XIRBuilder &b, luisa::span<const Statement *const> stmts) noexcept {
        while (!stmts.empty()) {
            auto car = stmts.front();
            auto cdr = stmts.subspan(1);
            switch (car->tag()) {
                case Statement::Tag::BREAK: {
                    auto break_target = _current.break_continue_target.break_target;
                    LUISA_ASSERT(break_target != nullptr, "Invalid break statement.");
                    return static_cast<void>(_commented(b.break_(break_target)));
                }
                case Statement::Tag::CONTINUE: {
                    auto continue_target = _current.break_continue_target.continue_target;
                    LUISA_ASSERT(continue_target != nullptr, "Invalid continue statement.");
                    return static_cast<void>(_commented(b.continue_(continue_target)));
                }
                case Statement::Tag::RETURN: {
                    LUISA_ASSERT(_current.rq == nullptr, "Return statement inside ray query is not supported.");
                    if (auto ast_expr = static_cast<const ReturnStmt *>(car)->expression()) {
                        auto value = _translate_expression(b, ast_expr, true);
                        return static_cast<void>(_commented(b.return_(value)));
                    }
                    return static_cast<void>(_commented(b.return_void()));
                }
                case Statement::Tag::SCOPE: LUISA_ERROR_WITH_LOCATION("Unexpected scope statement.");
                case Statement::Tag::IF: {
                    auto ast_if = static_cast<const IfStmt *>(car);
                    return _translate_if_stmt(b, ast_if, cdr);
                }
                case Statement::Tag::LOOP: {
                    auto ast_loop = static_cast<const LoopStmt *>(car);
                    return _translate_loop_stmt(b, ast_loop, cdr);
                }
                case Statement::Tag::EXPR: {
                    auto ast_expr = static_cast<const ExprStmt *>(car)->expression();
                    _commented(_translate_expression(b, ast_expr, false));
                    // in case the expression is a terminator, e.g., unreachable, we should stop here
                    if (b.insertion_point()->is_terminator()) { return; }
                    // otherwise, continue to the next statement
                    break;
                }
                case Statement::Tag::SWITCH: {
                    auto ast_switch = static_cast<const SwitchStmt *>(car);
                    return _translate_switch_stmt(b, ast_switch, cdr);
                }
                case Statement::Tag::SWITCH_CASE:
                case Statement::Tag::SWITCH_CASE_GROUP: LUISA_ERROR_WITH_LOCATION("Unexpected switch case statement.");
                case Statement::Tag::SWITCH_DEFAULT: LUISA_ERROR_WITH_LOCATION("Unexpected switch default statement.");
                case Statement::Tag::ASSIGN: {
                    auto assign = static_cast<const AssignStmt *>(car);
                    if (assign->lhs() != assign->rhs()) {
                        auto variable = _translate_expression(b, assign->lhs(), false);
                        auto value = _translate_expression(b, assign->rhs(), true);
                        value = _type_cast_if_necessary(b, variable->type(), value);
                        _commented(b.store(variable, value));
                    }
                    break;
                }
                case Statement::Tag::FOR: {
                    auto ast_for = static_cast<const ForStmt *>(car);
                    return _translate_for_stmt(b, ast_for, cdr);
                }
                case Statement::Tag::COMMENT: {
                    _collect_comment(car);
                    break;
                }
                case Statement::Tag::RAY_QUERY: {
                    auto ast_ray_query = static_cast<const RayQueryStmt *>(car);
                    return _translate_ray_query_stmt(b, ast_ray_query, cdr);
                }
                case Statement::Tag::AUTO_DIFF: {
                    auto ast_auto_diff = static_cast<const AutoDiffStmt *>(car);
                    return _translate_autodiff_stmt(b, ast_auto_diff, cdr);
                }
                case Statement::Tag::SPAWN: {
                    auto ast_spawn = static_cast<const SpawnStmt *>(car);
                    return _translate_spawn_stmt(b, ast_spawn, cdr);
                }
                case Statement::Tag::PRINT: {
                    auto ast_print = static_cast<const PrintStmt *>(car);
                    luisa::fixed_vector<Value *, 16u> args;
                    for (auto ast_arg : ast_print->arguments()) {
                        args.emplace_back(_translate_expression(b, ast_arg, true));
                    }
                    _commented(b.print(luisa::string{ast_print->format()}, args));
                    break;
                }
                case Statement::Tag::DEBUG_BREAK: {
                    auto ast_debug_break = static_cast<const DebugBreakStmt *>(car);
                    luisa::fixed_vector<Value *, 16u> watches;
                    for (auto ast_watch : ast_debug_break->watches()) {
                        auto watch = _translate_expression(b, ast_watch, true);
                        watches.emplace_back(watch);
                    }
                    auto debug_break = _commented(b.debug_break(ast_debug_break->wrapper()));
                    debug_break->set_operands(watches);
                    break;
                }
                case Statement::Tag::SUSPEND: {
                    auto ast_suspend = static_cast<const SuspendStmt *>(car);
                    auto *suspend_bb = _current.f->create_basic_block();
                    auto *resume_bb = _current.f->create_basic_block();
                    auto *parent_bb = b.insertion_point()->parent_block();

                    b.set_insertion_point(suspend_bb);
                    luisa::vector<luisa::string> frame_export_names;
                    luisa::vector<Value *> frame_export_values;
                    frame_export_names.reserve(
                        ast_suspend->frame_exports().size());
                    frame_export_values.reserve(
                        ast_suspend->frame_exports().size());
                    for (auto &&frame_export :
                         ast_suspend->frame_exports()) {
                        frame_export_names.emplace_back(
                            frame_export.name);
                        frame_export_values.emplace_back(
                            _translate_expression(
                                b, frame_export.value, true));
                    }
                    luisa::vector<CoroSuspendExtensionPtr> extensions;
                    extensions.reserve(ast_suspend->extensions().size());
                    for (auto &&extension : ast_suspend->extensions()) {
                        extensions.emplace_back(extension->clone());
                    }
                    luisa::vector<CoroSuspendBindingAccess>
                        binding_accesses(
                            ast_suspend->extension_binding_values().size(),
                            CoroSuspendBindingAccess::read);
                    for (auto &&extension : ast_suspend->extensions()) {
                        for (auto &&binding : extension->bindings()) {
                            LUISA_ASSERT(
                                binding.index < binding_accesses.size(),
                                "Coroutine suspend extension '{}' binding "
                                "'{}' has invalid AST owner index {}.",
                                extension->schema(), binding.name,
                                binding.index);
                            binding_accesses[binding.index] =
                                binding.access;
                        }
                    }
                    luisa::vector<Value *> extension_binding_values;
                    extension_binding_values.reserve(
                        ast_suspend->extension_binding_values().size());
                    for (size_t i = 0u;
                         i < ast_suspend->extension_binding_values().size();
                         ++i) {
                        auto access = binding_accesses[i];
                        extension_binding_values.emplace_back(
                            _translate_expression(
                                b,
                                ast_suspend->extension_binding_values()[i],
                                access == CoroSuspendBindingAccess::read));
                    }
                    _commented(b.coro_suspend(
                        ast_suspend->token(),
                        luisa::string{ast_suspend->name()}, nullptr,
                        luisa::span{frame_export_names},
                        luisa::span{frame_export_values},
                        std::move(extensions),
                        luisa::span{extension_binding_values}));

                    auto *always_true = _module->create_constant_one(compute::Type::of<bool>());
                    b.set_insertion_point(parent_bb);
                    _commented(b.cond_br(always_true, suspend_bb, resume_bb));

                    b.set_insertion_point(resume_bb);
                    b.coro_resume(ast_suspend->token(), nullptr);
                    break;
                }
            }
            // update the statement list
            stmts = cdr;
        }
    }

    void _translate_current_function() noexcept {
        if (_config.statistics) { _config.statistics->ast_function_translations++; }
        _prepare_inline_ray_query_loops();
        // create the body block
        XIRBuilder b;
        b.set_insertion_point(_current.f->create_body_block());
        // convert the arguments
        for (auto ast_arg : _current.ast->arguments()) {
            auto arg = _current.f->create_argument(ast_arg.type(), ast_arg.is_reference());
            if (arg->is_value()) {
                // AST allows update of the argument, so we need to copy it to a local variable
                auto local = b.alloca_local(arg->type());
                local->add_comment("Local copy of argument");
                b.store(local, arg);
                static_cast<void>(
                    _current.variables.bind(ast_arg, local));
            } else {// otherwise, we can directly use the argument
                static_cast<void>(
                    _current.variables.bind(ast_arg, arg));
            }
        }
          for (auto ast_local : _current.ast->local_variables()) {
              LUISA_DEBUG_ASSERT(!_current.variables.contains(ast_local),
                                 "Local variable already exists.");
              auto local_type = ast_local.type();
              // Cooperative vector/matrix reference locals only ever carry a
              // uint32 byte offset, so XIR stores them as plain uint32 values.
              if (local_type->is_cooperative_vector_ref() ||
                  local_type->is_cooperative_matrix_ref()) {
                  local_type = Type::of<uint32_t>();
              }
              auto v = _current.variables.bind(
                  ast_local, b.alloca_local(local_type));
            if (auto name = _current.ast->get_variable_name(ast_local.uid()); !name.empty()) {
                v->set_name(name);
            } else {
                v->set_name(luisa::format("_reg_{}", ast_local.uid()));
            }
            if (ast_local.is_builtin()) {
                auto builtin_init = _translate_builtin_variable(ast_local);
                LUISA_ASSERT(v->type() == builtin_init->type(), "Variable type mismatch.");
                b.store(v, builtin_init);
            }
        }
        for (auto ast_shared : _current.ast->shared_variables()) {
            LUISA_DEBUG_ASSERT(!_current.variables.contains(ast_shared),
                               "Shared variable already exists.");
            static_cast<void>(_current.variables.bind(
                ast_shared, b.alloca_shared(ast_shared.type())));
        }
        _translate_statements(b, _current.ast->body()->statements());
        if (!b.is_insertion_point_terminator()) {
            LUISA_ASSERT(_current.f->type() == nullptr,
                         "Non-void function must have a return statement at the end.");
            b.return_void();
        }
    }

public:
    explicit AST2XIRContext(const AST2XIRConfig &config) noexcept
        : _config{config}, _module{luisa::make_unique<Module>()} {}

    Function *add_function(const ASTFunction &f) noexcept {
        LUISA_ASSERT(_module != nullptr, "Module has been finalized.");
        // Builder identity breaks recursive translation cycles. Equivalent
        // CALLABLE builders additionally share one definition by structural
        // hash; kernels and coroutines remain distinct entry points.
        if (auto iter = _generated_functions.find(f.builder());
            iter != _generated_functions.end()) {
            if (_config.statistics) { _config.statistics->function_reuses++; }
            return iter->second;
        }
        if (f.tag() == ASTFunction::Tag::CALLABLE) {
            if (auto iter = _generated_callable_definitions.find(f.hash());
                iter != _generated_callable_definitions.end()) {
                _generated_functions.emplace(f.builder(), iter->second);
                if (_config.statistics) { _config.statistics->function_reuses++; }
                return iter->second;
            }
        }
        // Only the canonical translator policy is compatible with preserved
        // XIR. Diagnostic legacy ray-query and raster paths keep AST lowering.
        if (_config.use_transformed_function_cache &&
            _config.preserve_inline_ray_query_loops && !_config.raster_stage.has_value() &&
            !f.may_spawn()) {
            if (auto cache = f.builder()->resolve_xir_cache()) {
                if (!_cache_importer) { _cache_importer = luisa::make_unique<AstXirCacheCloner>(*_module); }
                auto *imported = _cache_importer->import(cache.get());
                _cache_owners.emplace_back(std::move(cache));
                _generated_functions.emplace(f.builder(), imported);
                if (f.tag() == ASTFunction::Tag::CALLABLE) {
                    _generated_callable_definitions.try_emplace(f.hash(), imported);
                }
                if (_config.statistics) { _config.statistics->cached_function_imports++; }
                return imported;
            }
        }
        auto [iter, just_inserted] =
            _generated_functions.try_emplace(f.builder(), nullptr);
        LUISA_ASSERT(just_inserted, "Function builder was inserted concurrently.");
        // create a new function
        auto def = [&]() noexcept -> FunctionDefinition * {
            switch (f.tag()) {
                case ASTFunction::Tag::KERNEL: {
                    auto kernel = _module->create_kernel();
                    kernel->set_block_size(f.block_size());
                    kernel->set_subgroup_config(f.subgroup_config());
                    return kernel;
                }
                case ASTFunction::Tag::CALLABLE: {
                    return _module->create_callable(f.return_type());
                }
                case ASTFunction::Tag::COROUTINE: {
                    return _module->create_callable(f.return_type());
                }
                case ASTFunction::Tag::RASTER_STAGE: {
                    LUISA_ASSERT(
                        _config.raster_stage.has_value(),
                        "AST-to-XIR raster-stage lowering requires "
                        "AST2XIRConfig::raster_stage.");
                    LUISA_ASSERT(
                        RasterStageFunction::is_valid_stage(*_config.raster_stage),
                        "AST2XIRConfig contains an invalid raster stage identity.");
                    return _module->create_raster_stage(
                        f.return_type(), *_config.raster_stage);
                }
            }
            LUISA_ERROR_WITH_LOCATION("Invalid function tag.");
        }();
        if (auto name = f.name(); !name.empty()) {
            def->set_name(name);
        }
        if (f.requires_noinline()) {
            static_cast<void>(def->create_metadata<NoInlineMD>());
        }
        iter->second = def;
        if (f.tag() == ASTFunction::Tag::CALLABLE) {
            auto [hash_iter, hash_inserted] =
                _generated_callable_definitions.try_emplace(f.hash(), def);
            LUISA_ASSERT(hash_inserted || hash_iter->second == def,
                         "Callable hash canonicalization is inconsistent.");
        }
        // translate the function
        auto old = std::exchange(_current, {.f = def, .ast = &f});
        _translate_current_function();
        _current = old;
        return def;
    }

    ExternalFunction *add_external_function(const ASTExternalFunction &f) noexcept {
        LUISA_ASSERT(_module != nullptr, "Module has been finalized.");
        auto argument_types = f.argument_types();
        auto argument_usages = f.argument_usages();
        LUISA_ASSERT(argument_types.size() == argument_usages.size(),
                     "External function '{}' argument metadata is inconsistent.",
                     f.name());
        auto [iter, just_inserted] =
            _generated_external_functions.try_emplace(f.hash(), nullptr);
        if (!just_inserted) { return iter->second; }
        auto external = _module->create_external_function(f.return_type());
        external->set_name(luisa::string{f.name()});
        for (auto i = 0u; i < argument_types.size(); i++) {
            auto usage = argument_usages[i];
            auto writes = (to_underlying(usage) & to_underlying(Usage::WRITE)) != 0u;
            auto by_ref = !argument_types[i]->is_resource() &&
                          (writes || argument_types[i]->is_custom());
            external->create_argument(argument_types[i], by_ref);
        }
        iter->second = external;
        return external;
    }

    [[nodiscard]] luisa::unique_ptr<Module> finalize() noexcept {
        return std::exchange(_module, nullptr);
    }
};

AST2XIRContext *ast_to_xir_translate_begin(const AST2XIRConfig &config) noexcept {
    return luisa::new_with_allocator<AST2XIRContext>(config);
}

Function *ast_to_xir_translate_add_function(
    AST2XIRContext *ctx, const ASTFunction &f) noexcept {
    return ctx->add_function(f);
}

void ast_to_xir_translate_add_external_function(AST2XIRContext *ctx, const ASTExternalFunction &f) noexcept {
    ctx->add_external_function(f);
}

luisa::unique_ptr<Module> ast_to_xir_translate_finalize(AST2XIRContext *ctx) noexcept {
    auto m = ctx->finalize();
    luisa::delete_with_allocator(ctx);
    return m;
}

luisa::unique_ptr<Module> ast_to_xir_translate(const ASTFunction &kernel, const AST2XIRConfig &config) noexcept {
    AST2XIRContext ctx{config};
    ctx.add_function(kernel);
    return ctx.finalize();
}

}// namespace luisa::compute::xir
