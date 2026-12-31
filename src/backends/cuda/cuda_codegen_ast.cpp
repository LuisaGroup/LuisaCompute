#include <array>
#include <cmath>
#include <cstring>
#include <string_view>

#include <luisa/core/stl/algorithm.h>
#include <luisa/core/logging.h>
#include <luisa/ast/type_registry.h>
#include <luisa/ast/constant_data.h>
#include <luisa/runtime/rtx/ray.h>
#include <luisa/runtime/rtx/hit.h>
#include <luisa/runtime/dispatch_buffer.h>
#include <luisa/dsl/rtx/ray_query.h>
#include <luisa/core/stl/string.h>

#include "cuda_texture.h"
#include "cuda_codegen_ast.h"
#include "cuda_kernel_entry.h"
#include "../common/cast.h"

namespace luisa::compute::cuda {

namespace detail {

[[nodiscard]] static auto glob_variables_with_grad(Function f) noexcept {
    luisa::unordered_set<Variable> gradient_variables;
    traverse_expressions<true>(
        f.body(),
        [&](auto expr) noexcept {
            if (expr->tag() == Expression::Tag::CALL) {
                if (auto call = static_cast<const CallExpr *>(expr);
                    call->op() == CallOp::GRADIENT ||
                    call->op() == CallOp::GRADIENT_MARKER ||
                    call->op() == CallOp::REQUIRES_GRADIENT) {
                    LUISA_ASSERT(!call->arguments().empty() &&
                                     call->arguments().front()->tag() == Expression::Tag::REF,
                                 "Invalid gradient function call.");
                    auto v = static_cast<const RefExpr *>(call->arguments().front())->variable();
                    gradient_variables.emplace(v);
                }
            }
        },
        [](auto) noexcept {},
        [](auto) noexcept {});
    return gradient_variables;
}

}// namespace detail

class CUDACodegenAST::RayQueryLowering {

public:
    static constexpr uint32_t max_direct_payload_words = 24u;

    struct CapturedElement {
        Variable base_variable;
        const Type *element_type;
        luisa::vector<uint> access_indices;
    };

    struct OutlineInfo {
        uint index{0u};
        luisa::vector<Variable> captured_resources;
        luisa::vector<CapturedElement> captured_elements;
        // Kernel arguments are bound as `const auto &` in the generated
        // dispatch prologue, so the copy-back of a captured element whose base
        // variable is an argument generates `v = ctx.v;` on a const reference,
        // which NVRTC rejects ("expression must be a modifiable lvalue"). That
        // copy-back is also semantically dead: by-value kernel arguments are
        // read-only for the whole dispatch, so no write-back is ever needed.
        luisa::unordered_set<Variable> read_only_elements;
        luisa::unordered_set<Variable> written_variables;
        luisa::vector<uint32_t> element_payload_words;
        bool direct_payload{false};
        uint32_t payload_word_count{0u};
        bool track_committed_t_max{false};
        bool disable_anyhit{false};
        bool has_procedural_handler{false};
    };

    struct FunctionResource {
        Function f;
        Variable v;
        [[nodiscard]] auto operator==(const FunctionResource &rhs) const noexcept -> bool {
            return f.builder() == rhs.f.builder() && v.uid() == rhs.v.uid();
        }
        [[nodiscard]] auto hash() const noexcept {
            return luisa::hash_combine({f.hash(), v.hash()});
        }
    };

    struct FunctionResourceHash {
        using is_avalanching = void;
        [[nodiscard]] auto operator()(const FunctionResource &x) const noexcept -> uint64_t {
            return x.hash();
        }
    };

private:
    CUDACodegenAST *_codegen;
    luisa::vector<std::pair<const RayQueryStmt *, Function>> _ray_query_list;
    luisa::unordered_map<const RayQueryStmt *, Function> _ray_query_statements;
    luisa::unordered_map<const RayQueryStmt *, OutlineInfo> _outline_infos;
    luisa::unordered_map<FunctionResource,
                         luisa::unique_ptr<luisa::unordered_set<Variable>>,
                         FunctionResourceHash>
        _root_resources;
    bool _requires_procedural_ray_query{false};
    uint32_t _ray_query_payload_count{2u};
    uint32_t _ray_query_payload_rw_mask{0u};

private:
    [[nodiscard]] static uint32_t _scalar_payload_words(const Type *t) noexcept {
        switch (t->tag()) {
            case Type::Tag::BOOL:
            case Type::Tag::INT8:
            case Type::Tag::UINT8:
            case Type::Tag::INT16:
            case Type::Tag::UINT16:
            case Type::Tag::FLOAT16:
            case Type::Tag::INT32:
            case Type::Tag::UINT32:
            case Type::Tag::FLOAT32:
                return 1u;
            case Type::Tag::INT64:
            case Type::Tag::UINT64:
            case Type::Tag::FLOAT64:
                return 2u;
            default:
                return 0u;
        }
    }

    void _collect_ray_query_statements(Function f) noexcept {
        luisa::vector<Function> callees;
        traverse_expressions<true>(
            f.body(),
            [&callees](auto expr) noexcept {
                if (expr->tag() == Expression::Tag::CALL) {
                    auto call_expr = static_cast<const CallExpr *>(expr);
                    if (!call_expr->is_builtin()) {
                        callees.emplace_back(call_expr->custom());
                    }
                }
            },
            [this, f](auto s) noexcept {
                if (s->tag() == Statement::Tag::RAY_QUERY) {
                    auto rq_stmt = static_cast<const RayQueryStmt *>(s);
                    if (_ray_query_statements.emplace(rq_stmt, f).second) {
                        _ray_query_list.emplace_back(rq_stmt, f);
                    }
                }
            },
            [](auto) noexcept {});
        luisa::sort(callees.begin(), callees.end(), [](auto a, auto b) noexcept {
            return a.hash() < b.hash();
        });
        for (auto callee : callees) {
            _collect_ray_query_statements(callee);
        }
    }

    void _glob_variables(luisa::unordered_set<Variable> &within_scope,
                         luisa::unordered_set<Variable> &without_scope,
                         const ScopeStmt *scope,
                         luisa::span<const ScopeStmt *const> target_scopes) noexcept {
        luisa::vector<bool> inside_scope_stack{false};
        traverse_expressions<true>(
            scope,
            [&](auto expr) noexcept {
                if (expr->tag() == Expression::Tag::REF) {
                    auto v = static_cast<const RefExpr *>(expr)->variable();
                    if (inside_scope_stack.back()) {
                        within_scope.emplace(v);
                    } else {
                        without_scope.emplace(v);
                    }
                }
            },
            [&inside_scope_stack, target_scopes](auto s) noexcept {
                if (s->tag() == Statement::Tag::SCOPE) {
                    auto inside_targets = inside_scope_stack.back() ||
                                          std::find(target_scopes.begin(), target_scopes.end(), s) !=
                                              target_scopes.end();
                    inside_scope_stack.emplace_back(inside_targets);
                }
            },
            [&inside_scope_stack](auto s) noexcept {
                if (s->tag() == Statement::Tag::SCOPE) {
                    inside_scope_stack.pop_back();
                }
            });
    }

    void _find_root_resources(Function f, luisa::span<const luisa::unordered_set<Variable> *> root_resources) noexcept {
        // collect root resources
        auto root_index = 0u;
        for (auto v : f.arguments()) {
            if (v.is_resource()) {
                LUISA_ASSERT(root_index < root_resources.size(),
                             "Root resource index {} is out of bound.",
                             root_index);
                auto set = _root_resources.try_emplace(
                                              FunctionResource{f, v},
                                              luisa::make_unique<luisa::unordered_set<Variable>>())
                               .first->second.get();
                for (auto r : *root_resources[root_index]) { set->emplace(r); }
                root_index++;
            }
        }
        LUISA_ASSERT(root_index == root_resources.size(),
                     "Root resource index and size mismatches.");
        // pass on root resources
        traverse_expressions<true>(
            f.body(),
            [this, f](auto expr) noexcept {
                if (expr->tag() == Expression::Tag::CALL) {
                    auto call_expr = static_cast<const CallExpr *>(expr);
                    if (!call_expr->is_builtin()) {// custom callables
                        // prepare root resource list
                        luisa::fixed_vector<const luisa::unordered_set<Variable> *, 16u> root_resources;
                        for (auto arg : call_expr->arguments()) {
                            if (arg->tag() == Expression::Tag::REF) {
                                if (auto v = static_cast<const RefExpr *>(arg)->variable();
                                    v.is_resource()) {
                                    auto iter = _root_resources.find(FunctionResource{f, v});
                                    LUISA_ASSERT(iter != _root_resources.cend(),
                                                 "Failed to find root resource.");
                                    root_resources.emplace_back(iter->second.get());
                                }
                            }
                        }
                        // pass on to the callee
                        _find_root_resources(
                            call_expr->custom(), root_resources);
                    }
                }
            },
            [](auto) noexcept {},
            [](auto) noexcept {});
    }

    void _find_root_resources(Function f) noexcept {
        LUISA_ASSERT(f.tag() == Function::Tag::KERNEL, "Invalid root.");
        using set_type = luisa::unordered_set<Variable>;
        luisa::vector<set_type> root_resources;
        root_resources.reserve(f.arguments().size());
        for (auto a : f.arguments()) {
            if (a.is_resource()) {
                root_resources.emplace_back(set_type{a});
            }
        }
        luisa::vector<const set_type *> views;
        views.reserve(root_resources.size());
        for (auto &s : root_resources) { views.emplace_back(&s); }
        _find_root_resources(f, views);
    }

    void _emit_captured_element(Variable base, luisa::span<const uint> indices) const noexcept {
        _codegen->_emit_variable_name(base);
        auto type = base.type();
        for (auto i : indices) {
            switch (type->tag()) {
                case Type::Tag::VECTOR: {
                    LUISA_ASSERT(i < type->dimension(),
                                 "Invalid access index {} for vector type {}.",
                                 i, type->description());
                    std::array elem{"x", "y", "z", "w"};
                    _codegen->_scratch << "." << elem[i];
                    type = type->element();
                    break;
                }
                case Type::Tag::MATRIX: {
                    LUISA_ASSERT(i < type->dimension(),
                                 "Invalid access index {} for matrix type {}.",
                                 i, type->description());
                    _codegen->_scratch << "[" << i << "]";
                    type = Type::vector(type->element(), type->dimension());
                    break;
                }
                case Type::Tag::ARRAY: {
                    LUISA_ASSERT(i < type->dimension(),
                                 "Invalid access index {} for array type {}.",
                                 i, type->description());
                    _codegen->_scratch << "[" << i << "]";
                    type = type->element();
                    break;
                }
                case Type::Tag::STRUCTURE: {
                    LUISA_ASSERT(i < type->members().size(),
                                 "Invalid access index {} for structure type {}.",
                                 i, type->description());
                    _codegen->_scratch << ".m" << i;
                    type = type->members()[i];
                    break;
                }
                default:
                    LUISA_ERROR_WITH_LOCATION(
                        "Invalid type {} for access chain.",
                        type->description());
            }
        }
    }

    void _emit_outline_context_member_name(Variable base, luisa::span<const uint> indices) const noexcept {
        _codegen->_emit_variable_name(base);
        for (auto i : indices) { _codegen->_scratch << "_" << i; }
    }

    [[nodiscard]] static luisa::optional<Variable> _extract_root_variable(const Expression *expr) noexcept {
        while (expr != nullptr) {
            if (expr->tag() == Expression::Tag::MEMBER) {
                expr = static_cast<const MemberExpr *>(expr)->self();
            } else if (expr->tag() == Expression::Tag::ACCESS) {
                expr = static_cast<const AccessExpr *>(expr)->range();
            } else if (expr->tag() == Expression::Tag::REF) {
                return static_cast<const RefExpr *>(expr)->variable();
            } else {
                return luisa::nullopt;
            }
        }
        return luisa::nullopt;
    }

    [[nodiscard]] static bool _scope_uses_ray_query_ray_impl(
        const ScopeStmt *scope,
        luisa::unordered_set<const luisa::compute::detail::FunctionBuilder *> &visited) noexcept {
        if (scope == nullptr) { return false; }
        auto uses_ray = false;
        traverse_expressions<true>(
            scope,
            [&](const Expression *expr) noexcept {
                if (uses_ray || expr->tag() != Expression::Tag::CALL) { return; }
                auto call_expr = static_cast<const CallExpr *>(expr);
                if (call_expr->op() == CallOp::RAY_QUERY_WORLD_SPACE_RAY ||
                    call_expr->op() == CallOp::RAY_QUERY_OBJECT_SPACE_RAY) {
                    uses_ray = true;
                    return;
                }
                if (!call_expr->is_builtin() && call_expr->op() == CallOp::CUSTOM) {
                    auto callee = call_expr->custom();
                    if (visited.emplace(callee.builder()).second &&
                        _scope_uses_ray_query_ray_impl(callee.body(), visited)) {
                        uses_ray = true;
                    }
                }
            },
            [](auto) noexcept {},
            [](auto) noexcept {});
        return uses_ray;
    }

    [[nodiscard]] static bool _scope_uses_ray_query_ray(const ScopeStmt *scope) noexcept {
        luisa::unordered_set<const luisa::compute::detail::FunctionBuilder *> visited;
        return _scope_uses_ray_query_ray_impl(scope, visited);
    }

    [[nodiscard]] static bool _scope_is_always_commit_only_triangle(
        const ScopeStmt *scope, const Expression *query) noexcept {
        if (scope == nullptr || scope->statements().size() != 1u ||
            query == nullptr || query->tag() != Expression::Tag::REF) {
            return false;
        }
        auto *stmt = scope->statements().front();
        if (stmt->tag() != Statement::Tag::EXPR) { return false; }
        auto *expr = static_cast<const ExprStmt *>(stmt)->expression();
        if (expr->tag() != Expression::Tag::CALL) { return false; }
        auto *call = static_cast<const CallExpr *>(expr);
        if (call->op() != CallOp::RAY_QUERY_COMMIT_TRIANGLE ||
            call->arguments().size() != 1u ||
            call->arguments().front()->tag() != Expression::Tag::REF) {
            return false;
        }
        return static_cast<const RefExpr *>(call->arguments().front())->variable() ==
               static_cast<const RefExpr *>(query)->variable();
    }

    [[nodiscard]] static void _collect_written_variables(
        const ScopeStmt *scope,
        const luisa::unordered_set<Variable> &captured_element_vars,
        luisa::unordered_set<Variable> &written_vars) noexcept {
        if (scope == nullptr || captured_element_vars.empty()) { return; }
        traverse_expressions<true>(
            scope,
            [&](const Expression *expr) noexcept {
                if (expr->tag() != Expression::Tag::CALL) { return; }
                auto *call = static_cast<const CallExpr *>(expr);
                if (call->op() == CallOp::EXTERNAL) {
                    for (auto arg : call->arguments()) {
                        if (auto v = _extract_root_variable(arg);
                            v && captured_element_vars.contains(*v)) {
                            written_vars.emplace(*v);
                        }
                    }
                    return;
                }
                if (!call->is_builtin()) {
                    auto callee = call->custom();
                    auto params = callee.arguments();
                    auto args = call->arguments();
                    for (size_t i = 0u; i < std::min(params.size(), args.size()); i++) {
                        auto usage = callee.variable_usage(params[i].uid());
                        if (usage != Usage::READ || params[i].tag() == Variable::Tag::REFERENCE) {
                            if (auto v = _extract_root_variable(args[i]);
                                v && captured_element_vars.contains(*v)) {
                                written_vars.emplace(*v);
                            }
                        }
                    }
                    return;
                }
                if (is_atomic_operation(call->op()) || is_autodiff_operation(call->op())) {
                    if (!call->arguments().empty()) {
                        if (auto v = _extract_root_variable(call->arguments().front());
                            v && captured_element_vars.contains(*v)) {
                            written_vars.emplace(*v);
                        }
                    }
                }
            },
            [&](const Statement *s) noexcept {
                if (s->tag() == Statement::Tag::ASSIGN) {
                    auto *assign = static_cast<const AssignStmt *>(s);
                    if (auto v = _extract_root_variable(assign->lhs());
                        v && captured_element_vars.contains(*v)) {
                        written_vars.emplace(*v);
                    }
                }
            },
            [](auto) noexcept {});
    }

    struct AnalyzedOutline {
        OutlineInfo info;
        luisa::unordered_set<Variable> local_variable_set;
        luisa::unordered_set<Variable> grad_variables;
    };

    [[nodiscard]] AnalyzedOutline _analyze_ray_query(uint rq_index, Function f, const RayQueryStmt *s) noexcept {
        auto track_committed_t_max = _scope_uses_ray_query_ray(s->on_triangle_candidate());

        // sort variables used in the ray query
        std::array target_scopes{s->on_triangle_candidate(),
                                 s->on_procedural_candidate()};
        luisa::unordered_set<Variable> within_scope_variables;
        luisa::unordered_set<Variable> without_scope_variables;
        _glob_variables(within_scope_variables,
                        without_scope_variables,
                        f.body(), target_scopes);
        // find local and captured variables
        luisa::unordered_set<Variable> local_variable_set;// V(local) = V(all) - V(function - scope)
        for (auto v : f.local_variables()) {
            if (!without_scope_variables.contains(v) &&
                !v.is_builtin() &&
                v.type() != _codegen->_ray_query_all_type &&
                v.type() != _codegen->_ray_query_any_type) {
                local_variable_set.emplace(v);
            }
        }

        luisa::vector<Variable> uniquely_identified_resources;
        luisa::vector<Variable> captured_resources;
        luisa::vector<CapturedElement> captured_elements;
        {
            luisa::vector<Variable> captured_variables;// V(captured) = V(scope) - V(local)
            for (auto v : within_scope_variables) {
                if (!local_variable_set.contains(v) &&
                    !v.is_builtin() &&
                    v.type() != _codegen->_ray_query_all_type &&
                    v.type() != _codegen->_ray_query_any_type) {
                    captured_variables.emplace_back(v);
                }
            }
            luisa::sort(captured_variables.begin(), captured_variables.end(), [](auto a, auto b) noexcept {
                return a.uid() < b.uid();
            });

            // if the resources can be uniquely identified in the __constant__ params,
            // then no need for passing via stack with I/O on local memory
            {
                auto iter = std::stable_partition(
                    captured_variables.begin(), captured_variables.end(),
                    [this, f](auto v) noexcept {
                        LUISA_ASSERT(!v.is_resource() ||
                                         _root_resources.contains({f, v}),
                                     "Invalid variable.");
                        return !v.is_resource() ||
                               _root_resources.at({f, v})->size() > 1u;
                    });

                uniquely_identified_resources.reserve(
                    std::distance(iter, captured_variables.end()));
                for (auto i = iter; i != captured_variables.end(); i++) {
                    uniquely_identified_resources.emplace_back(*i);
                }
                captured_variables.erase(iter, captured_variables.cend());
            }

            // find the captured resources
            {
                auto iter = std::stable_partition(
                    captured_variables.begin(), captured_variables.end(),
                    [](auto v) noexcept { return !v.is_resource(); });
                captured_resources.reserve(
                    std::distance(iter, captured_variables.end()));
                for (auto i = iter; i != captured_variables.end(); i++) {
                    captured_resources.emplace_back(*i);
                }
                captured_variables.erase(iter, captured_variables.cend());
            }

            // pack the variables into a tight struct to minimize the stack size
            {
                luisa::fixed_vector<uint, 8u> indices;
                auto glob_elements = [&indices, &captured_elements](auto &&self, Variable base, const Type *type) noexcept -> void {
                    if (type->is_scalar()) {
                        CapturedElement element{
                            base, type, {indices.cbegin(), indices.cend()}};
                        captured_elements.emplace_back(std::move(element));
                        return;
                    }
                    switch (type->tag()) {
                        case Type::Tag::VECTOR:
                        case Type::Tag::ARRAY: {
                            auto n = type->dimension();
                            auto elem = type->element();
                            for (auto i = 0u; i < n; i++) {
                                indices.emplace_back(i);
                                self(self, base, elem);
                                indices.pop_back();
                            }
                            break;
                        }
                        case Type::Tag::MATRIX: {
                            auto n = type->dimension();
                            auto elem = Type::vector(type->element(), n);
                            for (auto i = 0u; i < n; i++) {
                                indices.emplace_back(i);
                                self(self, base, elem);
                                indices.pop_back();
                            }
                            break;
                        }
                        case Type::Tag::STRUCTURE: {
                            auto members = type->members();
                            for (auto i = 0u; i < members.size(); i++) {
                                indices.emplace_back(i);
                                self(self, base, members[i]);
                                indices.pop_back();
                            }
                            break;
                        }
                        default: LUISA_ERROR_WITH_LOCATION(
                            "Invalid type {}.", type->description());
                    }
                };

                captured_elements.reserve(captured_variables.size() * 4u);
                for (auto v : captured_variables) {
                    glob_elements(glob_elements, v, v.type());
                }

                // sort the members to minimize the stack size
                std::stable_sort(
                    captured_elements.begin(), captured_elements.end(),
                    [](auto lhs, auto rhs) noexcept {
                        return lhs.element_type->alignment() > rhs.element_type->alignment();
                    });
            }
        }

        auto grad_variables = detail::glob_variables_with_grad(f);
        luisa::unordered_set<Variable> captured_element_vars;
        for (auto &&e : captured_elements) {
            captured_element_vars.emplace(e.base_variable);
        }
        luisa::unordered_set<Variable> written_variables;
        for (auto v : captured_element_vars) {
            if (grad_variables.contains(v)) {
                written_variables.emplace(v);
            }
        }
        _collect_written_variables(s->on_triangle_candidate(), captured_element_vars, written_variables);
        _collect_written_variables(s->on_procedural_candidate(), captured_element_vars, written_variables);

        luisa::unordered_set<Variable> read_only_elements;
        for (auto arg : f.arguments()) { read_only_elements.emplace(arg); }
        if (written_variables.empty()) {
            for (auto v : captured_element_vars) {
                read_only_elements.emplace(v);
            }
        } else {
            for (auto v : captured_element_vars) {
                if (!written_variables.contains(v)) {
                    read_only_elements.emplace(v);
                }
            }
        }
        // Preserve const kernel parameter safety: never write back to a read-only kernel arg.
        if (f.tag() == Function::Tag::KERNEL) {
            for (auto arg : f.arguments()) {
                auto usage = f.variable_usage(arg.uid());
                if (usage != Usage::WRITE && usage != Usage::READ_WRITE) {
                    written_variables.erase(arg);
                    read_only_elements.emplace(arg);
                }
            }
        }

        auto disable_anyhit = !track_committed_t_max &&
                              captured_resources.empty() &&
                              captured_elements.empty() &&
                              s->on_procedural_candidate()->statements().empty() &&
                              _scope_is_always_commit_only_triangle(s->on_triangle_candidate(), s->query());
        auto has_procedural_handler = !disable_anyhit && !s->on_procedural_candidate()->statements().empty();

        // Check direct OptiX payload register eligibility.
        luisa::vector<uint32_t> element_payload_words;
        bool direct_payload = false;
        uint32_t payload_word_count = 0u;
        if (!disable_anyhit &&
            !track_committed_t_max &&
            captured_resources.empty() &&
            !captured_elements.empty()) {
            auto has_grad = false;
            for (auto v : captured_element_vars) {
                if (grad_variables.contains(v)) {
                    has_grad = true;
                    break;
                }
            }
            if (!has_grad) {
                auto needs_id = _ray_query_list.size() > 1u;
                auto words = needs_id ? 1u : 0u;
                auto supported = true;
                element_payload_words.reserve(captured_elements.size());
                for (auto &&e : captured_elements) {
                    auto elem_words = _scalar_payload_words(e.element_type);
                    if (elem_words == 0u || words + elem_words > max_direct_payload_words) {
                        supported = false;
                        break;
                    }
                    element_payload_words.emplace_back(words);
                    words += elem_words;
                }
                if (supported) {
                    direct_payload = true;
                    payload_word_count = std::max(2u, words);
                } else {
                    element_payload_words.clear();
                }
            }
        }

        OutlineInfo info{
            .index = rq_index,
            .captured_resources = std::move(captured_resources),
            .captured_elements = std::move(captured_elements),
            .read_only_elements = std::move(read_only_elements),
            .written_variables = std::move(written_variables),
            .element_payload_words = std::move(element_payload_words),
            .direct_payload = direct_payload,
            .payload_word_count = payload_word_count,
            .track_committed_t_max = track_committed_t_max,
            .disable_anyhit = disable_anyhit,
            .has_procedural_handler = has_procedural_handler,
        };
        return {std::move(info), std::move(local_variable_set), std::move(grad_variables)};
    }

    template<typename EmitExpr>
    void _emit_pack_scalar_expr(const Type *t, EmitExpr &&emit_expr, uint32_t word_idx) const noexcept {
        switch (t->tag()) {
            case Type::Tag::BOOL:
                _codegen->_scratch << "_lc_rq_payload[" << word_idx << "u] = (";
                emit_expr();
                _codegen->_scratch << ") ? 1u : 0u;";
                break;
            case Type::Tag::INT8:
            case Type::Tag::UINT8:
                _codegen->_scratch << "_lc_rq_payload[" << word_idx << "u] = static_cast<lc_uint>(static_cast<lc_ubyte>(";
                emit_expr();
                _codegen->_scratch << "));";
                break;
            case Type::Tag::INT16:
            case Type::Tag::UINT16:
                _codegen->_scratch << "_lc_rq_payload[" << word_idx << "u] = static_cast<lc_uint>(static_cast<lc_ushort>(";
                emit_expr();
                _codegen->_scratch << "));";
                break;
            case Type::Tag::FLOAT16:
                _codegen->_scratch << "_lc_rq_payload[" << word_idx << "u] = static_cast<lc_uint>(__half_as_ushort(";
                emit_expr();
                _codegen->_scratch << "));";
                break;
            case Type::Tag::INT32:
            case Type::Tag::UINT32:
                _codegen->_scratch << "_lc_rq_payload[" << word_idx << "u] = static_cast<lc_uint>(";
                emit_expr();
                _codegen->_scratch << ");";
                break;
            case Type::Tag::FLOAT32:
                _codegen->_scratch << "_lc_rq_payload[" << word_idx << "u] = __float_as_uint(";
                emit_expr();
                _codegen->_scratch << ");";
                break;
            case Type::Tag::INT64:
            case Type::Tag::UINT64:
                _codegen->_scratch << "{ auto _lc_u64 = static_cast<lc_ulong>(";
                emit_expr();
                _codegen->_scratch << "); _lc_rq_payload[" << word_idx << "u] = static_cast<lc_uint>(_lc_u64); _lc_rq_payload["
                                   << (word_idx + 1u) << "u] = static_cast<lc_uint>(_lc_u64 >> 32u); }";
                break;
            case Type::Tag::FLOAT64:
                _codegen->_scratch << "{ auto _lc_u64 = lc_bit_cast<lc_ulong>(static_cast<lc_double>(";
                emit_expr();
                _codegen->_scratch << ")); _lc_rq_payload[" << word_idx << "u] = static_cast<lc_uint>(_lc_u64); _lc_rq_payload["
                                   << (word_idx + 1u) << "u] = static_cast<lc_uint>(_lc_u64 >> 32u); }";
                break;
            default:
                LUISA_ERROR_WITH_LOCATION("Unsupported scalar payload type {}.", t->description());
        }
    }

    template<typename EmitWord>
    void _emit_unpack_scalar_expr(const Type *t, EmitWord &&emit_word, uint32_t word_idx) const noexcept {
        switch (t->tag()) {
            case Type::Tag::BOOL:
                _codegen->_scratch << "(";
                emit_word(word_idx);
                _codegen->_scratch << " != 0u)";
                break;
            case Type::Tag::INT8:
                _codegen->_scratch << "static_cast<lc_byte>(";
                emit_word(word_idx);
                _codegen->_scratch << ")";
                break;
            case Type::Tag::UINT8:
                _codegen->_scratch << "static_cast<lc_ubyte>(";
                emit_word(word_idx);
                _codegen->_scratch << ")";
                break;
            case Type::Tag::INT16:
                _codegen->_scratch << "static_cast<lc_short>(";
                emit_word(word_idx);
                _codegen->_scratch << ")";
                break;
            case Type::Tag::UINT16:
                _codegen->_scratch << "static_cast<lc_ushort>(";
                emit_word(word_idx);
                _codegen->_scratch << ")";
                break;
            case Type::Tag::FLOAT16:
                _codegen->_scratch << "__ushort_as_half(static_cast<lc_ushort>(";
                emit_word(word_idx);
                _codegen->_scratch << "))";
                break;
            case Type::Tag::INT32:
                _codegen->_scratch << "static_cast<lc_int>(";
                emit_word(word_idx);
                _codegen->_scratch << ")";
                break;
            case Type::Tag::UINT32:
                emit_word(word_idx);
                break;
            case Type::Tag::FLOAT32:
                _codegen->_scratch << "__uint_as_float(";
                emit_word(word_idx);
                _codegen->_scratch << ")";
                break;
            case Type::Tag::INT64:
                _codegen->_scratch << "static_cast<lc_long>((static_cast<lc_ulong>(";
                emit_word(word_idx + 1u);
                _codegen->_scratch << ") << 32u) | ";
                emit_word(word_idx);
                _codegen->_scratch << ")";
                break;
            case Type::Tag::UINT64:
                _codegen->_scratch << "((static_cast<lc_ulong>(";
                emit_word(word_idx + 1u);
                _codegen->_scratch << ") << 32u) | ";
                emit_word(word_idx);
                _codegen->_scratch << ")";
                break;
            case Type::Tag::FLOAT64:
                _codegen->_scratch << "lc_bit_cast<lc_double>((static_cast<lc_ulong>(";
                emit_word(word_idx + 1u);
                _codegen->_scratch << ") << 32u) | ";
                emit_word(word_idx);
                _codegen->_scratch << ")";
                break;
            default:
                LUISA_ERROR_WITH_LOCATION("Unsupported scalar payload type {}.", t->description());
        }
    }

    template<typename EmitExpr>
    void _emit_set_payload_scalar(const Type *t, EmitExpr &&emit_expr, uint32_t word_idx) const noexcept {
        switch (t->tag()) {
            case Type::Tag::BOOL:
                _codegen->_scratch << "lc_set_payload<" << word_idx << "u>((";
                emit_expr();
                _codegen->_scratch << ") ? 1u : 0u);";
                break;
            case Type::Tag::INT8:
            case Type::Tag::UINT8:
                _codegen->_scratch << "lc_set_payload<" << word_idx << "u>(static_cast<lc_uint>(static_cast<lc_ubyte>(";
                emit_expr();
                _codegen->_scratch << ")));";
                break;
            case Type::Tag::INT16:
            case Type::Tag::UINT16:
                _codegen->_scratch << "lc_set_payload<" << word_idx << "u>(static_cast<lc_uint>(static_cast<lc_ushort>(";
                emit_expr();
                _codegen->_scratch << ")));";
                break;
            case Type::Tag::FLOAT16:
                _codegen->_scratch << "lc_set_payload<" << word_idx << "u>(static_cast<lc_uint>(__half_as_ushort(";
                emit_expr();
                _codegen->_scratch << ")));";
                break;
            case Type::Tag::INT32:
            case Type::Tag::UINT32:
                _codegen->_scratch << "lc_set_payload<" << word_idx << "u>(static_cast<lc_uint>(";
                emit_expr();
                _codegen->_scratch << "));";
                break;
            case Type::Tag::FLOAT32:
                _codegen->_scratch << "lc_set_payload<" << word_idx << "u>(__float_as_uint(";
                emit_expr();
                _codegen->_scratch << "));";
                break;
            case Type::Tag::INT64:
            case Type::Tag::UINT64:
                _codegen->_scratch << "{ auto _lc_u64 = static_cast<lc_ulong>(";
                emit_expr();
                _codegen->_scratch << "); lc_set_payload<" << word_idx << "u>(static_cast<lc_uint>(_lc_u64)); lc_set_payload<"
                                   << (word_idx + 1u) << "u>(static_cast<lc_uint>(_lc_u64 >> 32u)); }";
                break;
            case Type::Tag::FLOAT64:
                _codegen->_scratch << "{ auto _lc_u64 = lc_bit_cast<lc_ulong>(static_cast<lc_double>(";
                emit_expr();
                _codegen->_scratch << ")); lc_set_payload<" << word_idx << "u>(static_cast<lc_uint>(_lc_u64)); lc_set_payload<"
                                   << (word_idx + 1u) << "u>(static_cast<lc_uint>(_lc_u64 >> 32u)); }";
                break;
            default:
                LUISA_ERROR_WITH_LOCATION("Unsupported scalar payload type {}.", t->description());
        }
    }

    void _create_outline_definitions(Function f, const RayQueryStmt *s) noexcept {
        // Check if already outlined for definitions. Notice _outline_infos
        // was pre-populated during preprocess(); use _outlined_stmts to guard
        // against emitting duplicate C++ definitions if visited twice.
        if (!_outlined_stmts.emplace(s).second) { return; }

        auto analyzed = _analyze_ray_query(_outline_infos.at(s).index, f, s);
        auto &&info = _outline_infos.at(s);
        auto rq_index = info.index;
        auto &&local_variable_set = analyzed.local_variable_set;
        auto &&grad_variables = analyzed.grad_variables;
        auto &&captured_resources = info.captured_resources;
        auto &&captured_elements = info.captured_elements;
        auto &&read_only_elements = info.read_only_elements;
        auto track_committed_t_max = info.track_committed_t_max;
        auto direct_payload = info.direct_payload;

        // Collect uniquely-identified resources for this function.
        luisa::vector<Variable> uniquely_identified_resources;
        {
            std::array target_scopes{s->on_triangle_candidate(),
                                     s->on_procedural_candidate()};
            luisa::unordered_set<Variable> within_scope_variables;
            luisa::unordered_set<Variable> without_scope_variables;
            _glob_variables(within_scope_variables,
                            without_scope_variables,
                            f.body(), target_scopes);
            for (auto v : within_scope_variables) {
                if (v.is_resource() && !local_variable_set.contains(v)) {
                    LUISA_ASSERT(_root_resources.contains({f, v}), "Invalid variable.");
                    if (_root_resources.at({f, v})->size() == 1u) {
                        uniquely_identified_resources.emplace_back(v);
                    }
                }
            }
            luisa::sort(uniquely_identified_resources.begin(), uniquely_identified_resources.end(),
                        [](auto a, auto b) noexcept { return a.uid() < b.uid(); });
        }

        // create outline struct when not promoted into direct OptiX payload registers
        auto has_ctx = !captured_elements.empty() ||
                       !captured_resources.empty() ||
                       track_committed_t_max;
        if (has_ctx && !direct_payload) {
            _codegen->_scratch << "struct LCRayQueryCtx" << rq_index << " {";
            if (track_committed_t_max) {
                _codegen->_scratch << "\n  LCAccel _lc_rq_accel;"
                                   << "\n  lc_float _lc_rq_committed_t_max;";
            }
            for (auto &&v : captured_resources) {
                _codegen->_scratch << "\n  ";
                // Resource members deliberately drop the leading `const`: the context
                // is published back with a single whole-struct assignment (see
                // generate_intersection_body), and a const-qualified member would
                // delete the implicit copy-assignment operator.
                _codegen->_emit_variable_decl(f, v, false, true);
                _codegen->_scratch << ";";
            }
            for (auto &&v : captured_elements) {
                _codegen->_scratch << "\n  ";
                _codegen->_emit_type_name(v.element_type);
                _codegen->_scratch << " ";
                _emit_outline_context_member_name(
                    v.base_variable, v.access_indices);
                if (v.element_type == Type::of<bool>()) {
                    _codegen->_scratch << " : 1";
                }
                _codegen->_scratch << ";";
            }
            _codegen->_scratch << "\n};\n\n";
        }

        auto any_element_writable = false;
        for (auto &&v : captured_elements) {
            if (info.written_variables.contains(v.base_variable) &&
                !read_only_elements.contains(v.base_variable)) {
                any_element_writable = true;
                break;
            }
        }

        auto generate_intersection_body = [&](const ScopeStmt *stmt) noexcept {
            // corner case: emit nothing if empty handler
            if (stmt->statements().empty()) { return; }

            // emit the code
            auto indent = _codegen->_indent;
            _codegen->_indent = 1;
            // built-in variables
            _codegen->_emit_builtin_variables();
            _codegen->_scratch << "\n";
            // obtain the uniquely-identified resources
            for (auto v : uniquely_identified_resources) {
                auto r = _root_resources.at({f, v}).get();
                LUISA_ASSERT(r->size() == 1u, "Invalid root resource.");
                _codegen->_emit_indent();
                _codegen->_emit_variable_decl(f, v, false);
                _codegen->_scratch << " = params.";
                _codegen->_emit_variable_name(*r->cbegin());
                _codegen->_scratch << ";\n";
                // inform the compiler of the underlying storage if the resource is captured
                // Note: this is O(n^2) but we should not have that many resources
                for (auto i = 0u; i < f.bound_arguments().size(); i++) {
                    auto binding = f.bound_arguments()[i];
                    if (auto b = luisa::get_if<Function::TextureBinding>(&binding);
                        b != nullptr && f.arguments()[i] == v) {
                        const auto storage = reinterpret_cast<const CUDATexture *>(b->handle)->encoded_storage(b->level);
                        _codegen->_emit_indent();
                        _codegen->_scratch << "lc_assume(";
                        _codegen->_emit_variable_name(v);
                        _codegen->_scratch << ".surface.storage == " << storage << ");\n";
                    }
                }
            }
            if (direct_payload) {
                luisa::unordered_set<Variable> emitted_variables;
                for (size_t idx = 0u; idx < captured_elements.size(); idx++) {
                    auto &&v = captured_elements[idx];
                    if (emitted_variables.emplace(v.base_variable).second) {
                        _codegen->_emit_indent();
                        _codegen->_emit_type_name(v.base_variable.type());
                        _codegen->_scratch << " ";
                        _codegen->_emit_variable_name(v.base_variable);
                        _codegen->_scratch << "{};\n";
                    }
                    _codegen->_emit_indent();
                    _emit_captured_element(v.base_variable, v.access_indices);
                    _codegen->_scratch << " = ";
                    _emit_unpack_scalar_expr(
                        v.element_type,
                        [&](uint32_t w) noexcept {
                            _codegen->_scratch << "lc_get_payload<" << w << "u>()";
                        },
                        info.element_payload_words[idx]);
                    _codegen->_scratch << ";\n";
                }
            } else if (!captured_elements.empty() ||
                       !captured_resources.empty()) {
                // captured variables through stack
                _codegen->_scratch << "  lc_assume(__isLocal(ctx_in));\n"
                                   << "  auto ctx = *static_cast<LCRayQueryCtx"
                                   << rq_index << " *>(ctx_in);\n";
                // copy captured resources
                for (auto &&v : captured_resources) {
                    _codegen->_emit_indent();
                    _codegen->_emit_variable_decl(f, v, false);
                    _codegen->_scratch << " = ctx.";
                    _codegen->_emit_variable_name(v);
                    _codegen->_scratch << ";\n";
                }
                // copy captured variables
                luisa::unordered_set<Variable> emitted_variables;
                for (auto &&v : captured_elements) {
                    if (emitted_variables.emplace(v.base_variable).second) {
                        _codegen->_emit_indent();
                        _codegen->_emit_type_name(v.base_variable.type());
                        _codegen->_scratch << " ";
                        _codegen->_emit_variable_name(v.base_variable);
                        _codegen->_scratch << "{};\n";
                    }
                    _codegen->_emit_indent();
                    _emit_captured_element(
                        v.base_variable, v.access_indices);
                    _codegen->_scratch << " = ctx.";
                    _emit_outline_context_member_name(
                        v.base_variable, v.access_indices);
                    _codegen->_scratch << ";\n";
                }
            }
            // declare local variables
            luisa::vector<Variable> sorted_locals(
                local_variable_set.cbegin(), local_variable_set.cend());
            luisa::sort(sorted_locals.begin(), sorted_locals.end(), [](auto a, auto b) noexcept {
                return a.uid() < b.uid();
            });
            for (auto v : sorted_locals) {
                _codegen->_emit_indent();
                _codegen->_emit_variable_decl(f, v, false);
                _codegen->_scratch << "{};\n";
                if (grad_variables.contains(v)) {
                    _codegen->_emit_indent();
                    _codegen->_scratch << "LC_GRAD_SHADOW_VARIABLE(";
                    _codegen->_emit_variable_name(v);
                    _codegen->_scratch << ");\n";
                }
            }
            // emit body
            _codegen->_emit_indent();
            _codegen->_scratch << "{ // intersection handling body\n";
            _codegen->_indent++;
            for (auto s : stmt->statements()) {
                _codegen->_emit_indent();
                s->accept(*_codegen);
                _codegen->_scratch << "\n";
            }
            _codegen->_indent--;
            _codegen->_emit_indent();
            _codegen->_scratch << "} // intersection handling body\n";
            // copy back captured variables
            if (any_element_writable) {
                if (direct_payload) {
                    for (size_t idx = 0u; idx < captured_elements.size(); idx++) {
                        auto &&v = captured_elements[idx];
                        if (info.written_variables.contains(v.base_variable) &&
                            !read_only_elements.contains(v.base_variable)) {
                            _codegen->_emit_indent();
                            _emit_set_payload_scalar(
                                v.element_type,
                                [&]() noexcept {
                                    _emit_captured_element(v.base_variable, v.access_indices);
                                },
                                info.element_payload_words[idx]);
                            _codegen->_scratch << "\n";
                        }
                    }
                } else {
                    for (auto v : captured_elements) {
                        if (info.written_variables.contains(v.base_variable) &&
                            !read_only_elements.contains(v.base_variable)) {
                            _codegen->_emit_indent();
                            _codegen->_scratch << "ctx.";
                            _emit_outline_context_member_name(
                                v.base_variable, v.access_indices);
                            _codegen->_scratch << " = ";
                            _emit_captured_element(
                                v.base_variable, v.access_indices);
                            _codegen->_scratch << ";\n";
                        }
                    }
                    _codegen->_emit_indent();
                    _codegen->_scratch << "lc_assume(__isLocal(ctx_in));\n";
                    // One struct store publishes every captured value. This relies on the
                    // context members being assignable, which is why resource members are
                    // emitted without a leading `const` qualifier.
                    _codegen->_scratch << "*static_cast<LCRayQueryCtx"
                                       << rq_index << " *>(ctx_in) = ctx;\n";
                }
            }
            _codegen->_indent = indent;
        };
        // create outlined triangle function
        _codegen->_scratch << "LUISA_DECL_RAY_QUERY_TRIANGLE_IMPL(" << rq_index << ") {\n  ";
        _codegen->_emit_type_name(s->query()->type());
        _codegen->_scratch << " ";
        s->query()->accept(*_codegen);
        _codegen->_scratch << "{};\n";
        if (track_committed_t_max) {
            _codegen->_scratch << "  lc_assume(__isLocal(ctx_in));\n"
                               << "  auto *lc_rq_ctx_ptr = static_cast<LCRayQueryCtx"
                               << rq_index << " *>(ctx_in);\n"
                               << "  lc_assume(__isGlobal(lc_rq_ctx_ptr->_lc_rq_accel.instances));\n"
                               << "  if ((lc_rq_ctx_ptr->_lc_rq_accel.instances[lc_get_instance_index()].flags & LC_INSTANCE_FLAG_ENFORCE_ANYHIT) == 0u) {\n"
                               << "    lc_rq_ctx_ptr->_lc_rq_committed_t_max = lc_get_hit_distance();\n"
                               << "    return LCIntersectionResult{0.f, true, false};\n"
                               << "  }\n  ";
            s->query()->accept(*_codegen);
            _codegen->_scratch << ".ray.m3 = lc_rq_ctx_ptr->_lc_rq_committed_t_max;\n";
        }
        generate_intersection_body(s->on_triangle_candidate());
        if (track_committed_t_max) {
            _codegen->_scratch << "  if (";
            s->query()->accept(*_codegen);
            _codegen->_scratch << ".result.committed) {\n"
                               << "    lc_rq_ctx_ptr->_lc_rq_committed_t_max = ";
            s->query()->accept(*_codegen);
            _codegen->_scratch << ".ray.m3;\n  }\n";
        }
        _codegen->_scratch << "  return ";
        s->query()->accept(*_codegen);
        _codegen->_scratch << ".result;\n"
                              "}\n\n";

        // create outlined procedural function
        _codegen->_scratch << "LUISA_DECL_RAY_QUERY_PROCEDURAL_IMPL(" << rq_index << ") {\n  ";
        _codegen->_emit_type_name(s->query()->type());
        _codegen->_scratch << " ";
        s->query()->accept(*_codegen);
        _codegen->_scratch << "{};\n";
        if (!s->on_procedural_candidate()->statements().empty()) {
            _codegen->_scratch << "  ";
            s->query()->accept(*_codegen);
            _codegen->_scratch << ".ray.m1 = lc_get_ray_tmin();\n  ";
            s->query()->accept(*_codegen);
            _codegen->_scratch << ".ray.m3 = lc_get_ray_tmax();\n";
        }
        generate_intersection_body(s->on_procedural_candidate());
        if (track_committed_t_max && !s->on_procedural_candidate()->statements().empty()) {
            _codegen->_scratch << "  if (";
            s->query()->accept(*_codegen);
            _codegen->_scratch << ".result.committed) {\n"
                               << "    lc_assume(__isLocal(ctx_in));\n"
                               << "    static_cast<LCRayQueryCtx" << rq_index << " *>(ctx_in)->_lc_rq_committed_t_max = ";
            s->query()->accept(*_codegen);
            _codegen->_scratch << ".ray.m3;\n  }\n";
        }
        _codegen->_scratch << "  return ";
        s->query()->accept(*_codegen);
        _codegen->_scratch << ".result;\n"
                              "}\n\n";
    }

    luisa::unordered_set<const RayQueryStmt *> _outlined_stmts;

public:
    explicit RayQueryLowering(CUDACodegenAST *codegen) noexcept
        : _codegen{codegen} {}

    [[nodiscard]] bool requires_procedural_ray_query() const noexcept { return _requires_procedural_ray_query; }
    [[nodiscard]] uint32_t ray_query_payload_count() const noexcept { return _ray_query_payload_count; }
    [[nodiscard]] uint32_t ray_query_payload_rw_mask() const noexcept { return _ray_query_payload_rw_mask; }

    void preprocess(Function f) noexcept {
        _find_root_resources(f);
        _collect_ray_query_statements(f);

        _requires_procedural_ray_query = false;
        _ray_query_payload_count = 2u;
        _ray_query_payload_rw_mask = 0u;
        auto all_direct_payload = true;
        for (uint idx = 0u; idx < static_cast<uint>(_ray_query_list.size()); idx++) {
            auto [rq, func] = _ray_query_list[idx];
            auto analyzed = _analyze_ray_query(idx, func, rq);
            auto &&info = analyzed.info;
            if (!info.disable_anyhit) {
                if (info.has_procedural_handler) {
                    _requires_procedural_ray_query = true;
                }
                if (info.direct_payload) {
                    _ray_query_payload_count = std::max(_ray_query_payload_count, info.payload_word_count);
                    for (size_t e_idx = 0u; e_idx < info.captured_elements.size(); e_idx++) {
                        auto &&e = info.captured_elements[e_idx];
                        if (info.written_variables.contains(e.base_variable) &&
                            !info.read_only_elements.contains(e.base_variable)) {
                            auto w = info.element_payload_words[e_idx];
                            auto n_words = _scalar_payload_words(e.element_type);
                            for (auto k = 0u; k < n_words; k++) {
                                _ray_query_payload_rw_mask |= (1u << (w + k));
                            }
                        }
                    }
                } else {
                    auto has_ctx = !info.captured_elements.empty() ||
                                   !info.captured_resources.empty() ||
                                   info.track_committed_t_max;
                    if (has_ctx) {
                        all_direct_payload = false;
                    }
                }
            }
            _outline_infos.emplace(rq, std::move(info));
        }

        _codegen->_scratch << "#define LUISA_RAY_QUERY_IMPL_COUNT "
                           << _ray_query_list.size() << "\n"
                           << "#define LUISA_RAY_QUERY_PAYLOAD_COUNT "
                           << _ray_query_payload_count << "u\n";
        if (_requires_procedural_ray_query) {
            _codegen->_scratch << "#define LUISA_ENABLE_OPTIX_RAY_QUERY_PROCEDURAL\n";
        }
        if (all_direct_payload) {
            _codegen->_scratch << "#define LUISA_RAY_QUERY_ALL_DIRECT_PAYLOAD\n";
        }
    }

    void outline(Function f) noexcept {
        for (auto [rq, func] : _ray_query_list) {
            if (func == f) { _create_outline_definitions(func, rq); }
        }
    }

    void lower(const RayQueryStmt *stmt) noexcept {
        LUISA_ASSERT(_outline_infos.contains(stmt),
                     "Ray query statement not outlined.");
        auto &&info = _outline_infos.at(stmt);
        auto rq_index = info.index;
        auto &&captured_resources = info.captured_resources;
        auto &&captured_elements = info.captured_elements;
        auto &&read_only_elements = info.read_only_elements;
        auto track_committed_t_max = info.track_committed_t_max;
        auto disable_anyhit = info.disable_anyhit;
        auto direct_payload = info.direct_payload;
        auto has_ctx = !captured_elements.empty() ||
                       !captured_resources.empty() ||
                       track_committed_t_max;
        // create ray query context
        _codegen->_scratch << "\n";
        _codegen->_emit_indent();
        _codegen->_scratch << "{ // ray query #" << rq_index << "\n";
        _codegen->_indent++;
        if (disable_anyhit) {
            _codegen->_emit_indent();
            stmt->query()->accept(*_codegen);
            _codegen->_scratch << ".flags |= LC_RAY_FLAG_DISABLE_ANYHIT;\n";
        } else if (track_committed_t_max) {
            _codegen->_emit_indent();
            stmt->query()->accept(*_codegen);
            _codegen->_scratch << ".flags |= LC_RAY_FLAG_ENFORCE_ANYHIT;\n";
        }
        if (direct_payload) {
            _codegen->_emit_indent();
            _codegen->_scratch << "lc_uint _lc_rq_payload[32]{};\n";
            if (_ray_query_list.size() > 1u) {
                _codegen->_emit_indent();
                _codegen->_scratch << "_lc_rq_payload[0u] = " << rq_index << "u << 24u;\n";
            }
            for (size_t idx = 0u; idx < captured_elements.size(); idx++) {
                auto &&v = captured_elements[idx];
                _codegen->_emit_indent();
                _emit_pack_scalar_expr(
                    v.element_type,
                    [&]() noexcept {
                        _emit_captured_element(v.base_variable, v.access_indices);
                    },
                    info.element_payload_words[idx]);
                _codegen->_scratch << "\n";
            }
            _codegen->_emit_indent();
            _codegen->_scratch << "lc_ray_query_trace_direct(";
            stmt->query()->accept(*_codegen);
            _codegen->_scratch << ", _lc_rq_payload);\n";
            for (size_t idx = 0u; idx < captured_elements.size(); idx++) {
                auto &&v = captured_elements[idx];
                if (!v.base_variable.is_resource() &&
                    info.written_variables.contains(v.base_variable) &&
                    !read_only_elements.contains(v.base_variable)) {
                    _codegen->_emit_indent();
                    _emit_captured_element(v.base_variable, v.access_indices);
                    _codegen->_scratch << " = ";
                    _emit_unpack_scalar_expr(
                        v.element_type,
                        [&](uint32_t w) noexcept {
                            _codegen->_scratch << "_lc_rq_payload[" << w << "u]";
                        },
                        info.element_payload_words[idx]);
                    _codegen->_scratch << ";\n";
                }
            }
        } else {
            // copy captured variables if any
            if (has_ctx) {
                _codegen->_emit_indent();
                _codegen->_scratch << "LCRayQueryCtx" << rq_index << " ctx{\n";
                // copy captured variables
                _codegen->_indent++;
                if (track_committed_t_max) {
                    _codegen->_emit_indent();
                    stmt->query()->accept(*_codegen);
                    _codegen->_scratch << ".accel,\n";
                    _codegen->_emit_indent();
                    stmt->query()->accept(*_codegen);
                    _codegen->_scratch << ".ray.m3,\n";
                }
                for (auto &&v : captured_resources) {
                    _codegen->_emit_indent();
                    _codegen->_emit_variable_name(v);
                    _codegen->_scratch << ",\n";
                }
                for (auto &&v : captured_elements) {
                    _codegen->_emit_indent();
                    _emit_captured_element(
                        v.base_variable, v.access_indices);
                    _codegen->_scratch << ",\n";
                }
                _codegen->_indent--;
                _codegen->_emit_indent();
                _codegen->_scratch << "};\n";
            }
            // emit ray query call
            _codegen->_emit_indent();
            _codegen->_scratch << "lc_ray_query_trace(";
            stmt->query()->accept(*_codegen);
            if (!has_ctx) {
                _codegen->_scratch << ", " << rq_index << ", nullptr);\n";
            } else {
                _codegen->_scratch << ", " << rq_index << ", &ctx);\n";
            }
            // copy back captured variables
            for (auto v : captured_elements) {
                if (!v.base_variable.is_resource() &&
                    info.written_variables.contains(v.base_variable) &&
                    !read_only_elements.contains(v.base_variable)) {
                    _codegen->_emit_indent();
                    _emit_captured_element(
                        v.base_variable, v.access_indices);
                    _codegen->_scratch << " = ctx.";
                    _emit_outline_context_member_name(
                        v.base_variable, v.access_indices);
                    _codegen->_scratch << ";\n";
                }
            }
        }
        _codegen->_indent--;
        _codegen->_emit_indent();
        _codegen->_scratch << "} // ray query #" << rq_index << "\n";
    }
};

void CUDACodegenAST::visit(const UnaryExpr *expr) {
    switch (expr->op()) {
        case UnaryOp::PLUS: _scratch << "+"; break;
        case UnaryOp::MINUS: _scratch << "-"; break;
        case UnaryOp::NOT: _scratch << "!"; break;
        case UnaryOp::BIT_NOT: _scratch << "~"; break;
        default: break;
    }
    _scratch << "(";
    expr->operand()->accept(*this);
    _scratch << ")";
}

namespace detail {

struct LiteralFloatConstant {
    uint32_t width{0u};
    uint32_t lanes{0u};
    std::array<uint64_t, 4u> bits{};
};

template<typename T>
[[nodiscard]] bool decode_float_scalar_bits(const T &value, uint32_t &width, uint64_t &bits) noexcept {
    if constexpr (std::is_same_v<T, float>) {
        width = 32u;
        bits = luisa::bit_cast<uint32_t>(value);
        return true;
    } else if constexpr (std::is_same_v<T, double>) {
        width = 64u;
        bits = luisa::bit_cast<uint64_t>(value);
        return true;
    } else if constexpr (std::is_same_v<T, half>) {
        width = 16u;
        bits = luisa::bit_cast<uint16_t>(value);
        return true;
    } else {
        return false;
    }
}

template<typename T>
struct is_luisa_vector : std::false_type {};

template<typename T, size_t N>
struct is_luisa_vector<Vector<T, N>> : std::true_type {};

[[nodiscard]] bool decode_float_literal_expression(
    const Expression *expr, LiteralFloatConstant &out) noexcept {
    if (expr == nullptr) { return false; }
    if (expr->tag() == Expression::Tag::UNARY) {
        auto *unary = static_cast<const UnaryExpr *>(expr);
        if (unary->op() != UnaryOp::MINUS) { return false; }
        LiteralFloatConstant inner{};
        if (!decode_float_literal_expression(unary->operand(), inner)) { return false; }
        out = inner;
        auto sign = out.width == 16u ? uint64_t{0x8000u} :
                    out.width == 32u ? uint64_t{0x80000000u} :
                                       uint64_t{0x8000000000000000ull};
        for (auto i = 0u; i < out.lanes; ++i) { out.bits[i] ^= sign; }
        return true;
    }
    if (expr->tag() != Expression::Tag::LITERAL) { return false; }
    auto *literal = static_cast<const LiteralExpr *>(expr);
    return luisa::visit(
        [&](const auto &value) noexcept -> bool {
            using T = std::decay_t<decltype(value)>;
            if constexpr (is_luisa_vector<T>::value) {
                constexpr auto n = T::dimension;
                for (auto i = 0u; i < n; ++i) {
                    uint32_t w = 0u;
                    uint64_t b = 0u;
                    if (!decode_float_scalar_bits(value[i], w, b)) { return false; }
                    if (i == 0u) {
                        out.width = w;
                    } else if (out.width != w) {
                        return false;
                    }
                    out.bits[i] = b;
                }
                out.lanes = static_cast<uint32_t>(n);
                return true;
            } else {
                return decode_float_scalar_bits(value, out.width, out.bits[0]) &&
                       (out.lanes = 1u, true);
            }
        },
        literal->value());
}

}// namespace detail

void CUDACodegenAST::visit(const BinaryExpr *expr) {
    if (expr->op() == BinaryOp::MOD &&
        expr->type()->is_float_or_float_vector()) {
        _scratch << "lc_fmod(";
        expr->lhs()->accept(*this);
        _scratch << ", ";
        expr->rhs()->accept(*this);
        _scratch << ")";
        return;
    }
    // Restore the canonicalization that the shared XIR `inst_combine` pass
    // performs for the DX/VK routes: `x / const` becomes `x * (1 / const)` so
    // fast-math NVRTC never emits `div.approx.ftz` for a constant divisor that
    // the other backends fold to a multiply, and exact identities are removed.
    // `build_div_reciprocal_float_constant` semantics are mirrored exactly:
    // exact powers of two fold in every math mode, other normal fp32/fp64
    // divisors only when fast math is enabled.
    if (expr->type()->is_float_or_float_vector()) {
        const auto *vec_type = expr->type();
        const auto *elem_type = vec_type->is_vector() ? vec_type->element() : vec_type;
        if (elem_type->is_float16() || elem_type->is_float32() || elem_type->is_float64()) {
            const auto width = elem_type->is_float16() ? 16u :
                               elem_type->is_float32() ? 32u : 64u;
            const auto lanes = vec_type->is_vector() ? vec_type->dimension() : 1u;
            auto decode = [](const Expression *e, detail::LiteralFloatConstant &out) noexcept {
                return detail::decode_float_literal_expression(e, out);
            };
            auto literal_is = [&](const Expression *e, auto &&predicate) noexcept {
                detail::LiteralFloatConstant lit{};
                if (!decode(e, lit) ||
                    lit.width != width ||
                    (lit.lanes != 1u && !(vec_type->is_vector() && lit.lanes == lanes))) {
                    return false;
                }
                auto count = lit.lanes == 1u ? 1u : lanes;
                for (auto i = 0u; i < count; ++i) {
                    if (!predicate(lit.bits[i])) { return false; }
                }
                return true;
            };
            auto is_positive_zero = [](uint64_t bits) noexcept { return bits == 0u; };
            auto is_one = [&](uint64_t bits) noexcept {
                return width == 16u ? (bits == 0x3c00u) :
                       width == 32u ? (bits == 0x3f800000u) :
                                      (bits == 0x3ff0000000000000ull);
            };
            auto emit_identity = [&](const Expression *kept) {
                _scratch << "(";
                if (vec_type->is_vector() && kept->type() != vec_type) {
                    // A scalar operand broadcast into a vector result (for
                    // example `s / float3(1.0f)` or `s * float3(1.0f)`) must
                    // stay a vector expression; use the single-arg splat helper
                    // so `kept` is evaluated strictly once.
                    _scratch << "lc_make_" << elem_type->description() << lanes << "(";
                    kept->accept(*this);
                    _scratch << ")";
                } else {
                    kept->accept(*this);
                }
                _scratch << ")";
            };
            if (expr->op() == BinaryOp::MUL) {
                if (expr->lhs()->type() == vec_type && literal_is(expr->rhs(), is_one)) {
                    emit_identity(expr->lhs());
                    return;
                }
                if (expr->rhs()->type() == vec_type && literal_is(expr->lhs(), is_one)) {
                    emit_identity(expr->rhs());
                    return;
                }
            } else if (expr->op() == BinaryOp::SUB) {
                if (expr->lhs()->type() == vec_type && literal_is(expr->rhs(), is_positive_zero)) {
                    emit_identity(expr->lhs());
                    return;
                }
            } else if (expr->op() == BinaryOp::DIV) {
                detail::LiteralFloatConstant divisor{};
                if (decode(expr->rhs(), divisor) &&
                    divisor.width == width &&
                    (divisor.lanes == 1u || (vec_type->is_vector() && divisor.lanes == lanes))) {
                    auto count = divisor.lanes == 1u ? 1u : lanes;
                    std::array<uint64_t, 4u> reciprocal{};
                    auto ok = true;
                    for (auto i = 0u; i < count; ++i) {
                        auto bits = divisor.bits[i];
                        if (width == 16u) {
                            auto raw = static_cast<uint16_t>(bits);
                            auto exp = (raw >> 10u) & 0x1fu;
                            auto mant = raw & 0x03ffu;
                            ok = ok && mant == 0u && exp >= 1u && exp <= 29u;
                            reciprocal[i] = (raw & 0x8000u) | ((30u - exp) << 10u);
                        } else if (width == 32u) {
                            auto raw = static_cast<uint32_t>(bits);
                            auto exp = (raw >> 23u) & 0xffu;
                            auto mant = raw & 0x007fffffu;
                            if (mant == 0u && exp >= 1u && exp <= 253u) {
                                reciprocal[i] = (raw & 0x80000000u) | ((254u - exp) << 23u);
                            } else if (_enable_fast_math) {
                                auto value = luisa::bit_cast<float>(raw);
                                auto recip = 1.0f / value;
                                ok = ok && std::isnormal(value) && std::isnormal(recip);
                                reciprocal[i] = luisa::bit_cast<uint32_t>(recip);
                            } else {
                                ok = false;
                            }
                        } else {
                            auto exp = (bits >> 52u) & 0x7ffu;
                            auto mant = bits & 0x000fffffffffffffull;
                            if (mant == 0u && exp >= 1u && exp <= 2045u) {
                                reciprocal[i] = (bits & 0x8000000000000000ull) |
                                                ((2046ull - exp) << 52u);
                            } else if (_enable_fast_math) {
                                auto value = luisa::bit_cast<double>(bits);
                                auto recip = 1.0 / value;
                                ok = ok && std::isnormal(value) && std::isnormal(recip);
                                reciprocal[i] = luisa::bit_cast<uint64_t>(recip);
                            } else {
                                ok = false;
                            }
                        }
                        if (!ok) { break; }
                    }
                    if (ok) {
                        auto all_one = true;
                        for (auto i = 0u; i < count; ++i) {
                            all_one = all_one && is_one(reciprocal[i]);
                        }
                        if (all_one) {
                            emit_identity(expr->lhs());
                            return;
                        }
                        auto emit_scalar = [&](uint64_t bits) noexcept {
                            if (width == 16u) {
                                auto h = luisa::bit_cast<half>(static_cast<uint16_t>(bits));
                                _scratch << luisa::format("lc_half({})", static_cast<float>(h));
                            } else if (width == 32u) {
                                _scratch << luisa::bit_cast<float>(static_cast<uint32_t>(bits)) << "f";
                            } else {
                                _scratch << luisa::bit_cast<double>(bits);
                            }
                        };
                        _scratch << "(";
                        expr->lhs()->accept(*this);
                        _scratch << " * ";
                        if (divisor.lanes == 1u || !vec_type->is_vector()) {
                            emit_scalar(reciprocal[0]);
                        } else {
                            _scratch << "lc_make_" << elem_type->description() << lanes << "(";
                            for (auto i = 0u; i < lanes; ++i) {
                                if (i != 0u) { _scratch << ", "; }
                                emit_scalar(reciprocal[i]);
                            }
                            _scratch << ")";
                        }
                        _scratch << ")";
                        return;
                    }
                }
            }
        }
    }
    _scratch << "(";
    expr->lhs()->accept(*this);
    switch (expr->op()) {
        case BinaryOp::ADD: _scratch << " + "; break;
        case BinaryOp::SUB: _scratch << " - "; break;
        case BinaryOp::MUL: _scratch << " * "; break;
        case BinaryOp::DIV: _scratch << " / "; break;
        case BinaryOp::MOD: _scratch << " % "; break;
        case BinaryOp::BIT_AND: _scratch << " & "; break;
        case BinaryOp::BIT_OR: _scratch << " | "; break;
        case BinaryOp::BIT_XOR: _scratch << " ^ "; break;
        case BinaryOp::SHL: _scratch << " << "; break;
        case BinaryOp::SHR: _scratch << " >> "; break;
        case BinaryOp::AND: _scratch << " && "; break;
        case BinaryOp::OR: _scratch << " || "; break;
        case BinaryOp::LESS: _scratch << " < "; break;
        case BinaryOp::GREATER: _scratch << " > "; break;
        case BinaryOp::LESS_EQUAL: _scratch << " <= "; break;
        case BinaryOp::GREATER_EQUAL: _scratch << " >= "; break;
        case BinaryOp::EQUAL: _scratch << " == "; break;
        case BinaryOp::NOT_EQUAL: _scratch << " != "; break;
    }
    expr->rhs()->accept(*this);
    _scratch << ")";
}

void CUDACodegenAST::visit(const MemberExpr *expr) {
    if (expr->is_swizzle()) {
        static constexpr luisa::string_view xyzw[]{"x", "y", "z", "w"};
        if (auto ss = expr->swizzle_size(); ss == 1u) {
            expr->self()->accept(*this);
            _scratch << ".";
            _scratch << xyzw[expr->swizzle_index(0)];
        } else {
            _scratch << "lc_make_";
            auto elem = expr->type()->element();
            switch (elem->tag()) {
                case Type::Tag::BOOL: _scratch << "bool"; break;
                case Type::Tag::INT32: _scratch << "int"; break;
                case Type::Tag::UINT32: _scratch << "uint"; break;
                case Type::Tag::BFLOAT16: _scratch << "bfloat16"; break;
                case Type::Tag::FLOAT32: _scratch << "float"; break;
                default: LUISA_ERROR_WITH_LOCATION(
                    "Invalid vector element type: {}.",
                    elem->description());
            }
            _scratch << ss << "(";
            for (auto i = 0u; i < ss; i++) {
                expr->self()->accept(*this);
                _scratch << "." << xyzw[expr->swizzle_index(i)] << ", ";
            }
            _scratch.pop_back();
            _scratch.pop_back();
            _scratch << ")";
        }
    } else {
        expr->self()->accept(*this);
        _scratch << ".m" << expr->member_index();
    }
}

void CUDACodegenAST::visit(const AccessExpr *expr) {
    expr->range()->accept(*this);
    _scratch << "[";
    expr->index()->accept(*this);
    _scratch << "]";
}

namespace detail {

class LiteralPrinter {

private:
    StringScratch &_s;

public:
    explicit LiteralPrinter(StringScratch &s) noexcept : _s{s} {}
    void operator()(bool v) const noexcept { _s << v; }
    void operator()(float v) const noexcept {
        if (luisa::isnan(v)) [[unlikely]] {
            _s << luisa::format("__uint_as_float({:#x}u)", luisa::bit_cast<uint>(v));
        } else if (luisa::isinf(v)) {
            _s << (v < 0.0f ? "(-lc_infinity_float())" : "(lc_infinity_float())");
        } else {
            _s << v << "f";
        }
    }
    void operator()(half v) const noexcept {
        if (luisa::isnan(v)) [[unlikely]] {
            _s << luisa::format("lc_half(__uint_as_float({:#x}u))", luisa::bit_cast<uint>(static_cast<float>(v)));
        } else {
            _s << luisa::format("lc_half({})", static_cast<float>(v));
        }
    }
    void operator()(bfloat16 v) const noexcept {
        _s << luisa::format("lc_bfloat16::from_bits(lc_ushort({}))", v.bits());
    }
    void operator()(double v) const noexcept {
        if (std::isnan(v)) [[unlikely]] {
            _s << luisa::format("__longlong_as_double(static_cast<long long>({:#x}ull))", luisa::bit_cast<ulong>(v));
        } else if (std::isinf(v)) {
            _s << (v < 0.0 ? "(-lc_infinity_double())" : "(lc_infinity_double())");
        } else {
            _s << v;
        }
    }
    void operator()(int v) const noexcept { _s << v; }
    void operator()(uint v) const noexcept { _s << v << "u"; }
    void operator()(short v) const noexcept { _s << luisa::format("lc_short({})", v); }
    void operator()(ushort v) const noexcept { _s << luisa::format("lc_ushort({})", v); }
    void operator()(slong v) const noexcept { _s << luisa::format("{}ll", v); }
    void operator()(ulong v) const noexcept { _s << luisa::format("{}ull", v); }
    void operator()(byte v) const noexcept { _s << luisa::format("lc_byte({})", v); }
    void operator()(ubyte v) const noexcept { _s << luisa::format("lc_ubyte({})", v); }
    template<typename T, size_t N>
    void operator()(Vector<T, N> v) const noexcept {
        auto t = Type::of<T>();
        _s << "lc_make_" << t->description() << N << "(";
        for (auto i = 0u; i < N; i++) {
            (*this)(v[i]);
            _s << ", ";
        }
        _s.pop_back();
        _s.pop_back();
        _s << ")";
    }

    void operator()(float2x2 m) const noexcept {
        _s << "lc_make_float2x2(";
        for (auto col = 0u; col < 2u; col++) {
            for (auto row = 0u; row < 2u; row++) {
                (*this)(m[col][row]);
                _s << ", ";
            }
        }
        _s.pop_back();
        _s.pop_back();
        _s << ")";
    }

    void operator()(float3x3 m) const noexcept {
        _s << "lc_make_float3x3(";
        for (auto col = 0u; col < 3u; col++) {
            for (auto row = 0u; row < 3u; row++) {
                (*this)(m[col][row]);
                _s << ", ";
            }
        }
        _s.pop_back();
        _s.pop_back();
        _s << ")";
    }

    void operator()(float4x4 m) const noexcept {
        _s << "lc_make_float4x4(";
        for (auto col = 0u; col < 4u; col++) {
            for (auto row = 0u; row < 4u; row++) {
                (*this)(m[col][row]);
                _s << ", ";
            }
        }
        _s.pop_back();
        _s.pop_back();
        _s << ")";
    }
};

}// namespace detail

void CUDACodegenAST::visit(const LiteralExpr *expr) {
    luisa::visit(detail::LiteralPrinter{_scratch}, expr->value());
}

void CUDACodegenAST::visit(const RefExpr *expr) {
    _emit_variable_name(expr->variable());
}

  void CUDACodegenAST::visit(const CallExpr *expr) {
      // EXPECT(value, expected) returns value verbatim; expected is only a
      // probability hint and is never evaluated.
      if (expr->op() == CallOp::EXPECT) {
          expr->arguments()[0]->accept(*this);
          return;
      }
      // Cluster launch control, shared-memory mbarriers, proxy fences and cluster
    // barriers all expand to SM 90+ PTX helpers (see the CallOp arms below).
    // Record the first one so the device can reject the kernel with a named
    // requirement instead of an opaque CUDA_ERROR_INVALID_PTX at module load.
    // Warpgroup register reallocation (setmaxnreg) is likewise an SM 90+ PTX
    // instruction and shares the same capability gate.
    if (_cluster_feature.empty() &&
        (uses_cluster_launch_control(expr->op()) ||
         expr->op() == CallOp::CUDA_SET_MAX_NREG)) {
        _cluster_feature = luisa::to_string(expr->op());
    }
    // Cyclic trig lowers to the CUDA 13.5 device intrinsics when the active
    // NVRTC provides them and to the portable sin/cos(2*pi*x) fallback
    // otherwise (cuda_device_math.h), so no capability requirement is
    // recorded here: the same kernel compiles on every supported toolkit.
    auto args = expr->arguments();
    auto to_coopvec_elemtype = [&]<typename T>(T type) {
        if constexpr (std::is_same_v<T, CoopRefVecType>) {
            switch (type) {
                case CoopRefVecType::UINT8:
                    _scratch << "OPTIX_COOP_VEC_ELEM_TYPE_UINT8";
                    break;
                case CoopRefVecType::INT8:
                    _scratch << "OPTIX_COOP_VEC_ELEM_TYPE_INT8";
                    break;
                case CoopRefVecType::UINT32:
                    _scratch << "OPTIX_COOP_VEC_ELEM_TYPE_UINT32";
                    break;
                case CoopRefVecType::INT32:
                    _scratch << "OPTIX_COOP_VEC_ELEM_TYPE_INT32";
                    break;
                case CoopRefVecType::FLOAT16:
                    _scratch << "OPTIX_COOP_VEC_ELEM_TYPE_FLOAT16";
                    break;
                case CoopRefVecType::FLOAT32:
                    _scratch << "OPTIX_COOP_VEC_ELEM_TYPE_FLOAT32";
                    break;
                case CoopRefVecType::FLOAT8_E4M3:
                    _scratch << "OPTIX_COOP_VEC_ELEM_TYPE_FLOAT8_E4M3";
                    break;
                case CoopRefVecType::FLOAT8_E5M2:
                    _scratch << "OPTIX_COOP_VEC_ELEM_TYPE_FLOAT8_E5M2";
                    break;
            }
        } else {
            switch (type->tag()) {
                case Type::Tag::UINT8:
                    _scratch << "OPTIX_COOP_VEC_ELEM_TYPE_UINT8";
                    break;
                case Type::Tag::INT8:
                    _scratch << "OPTIX_COOP_VEC_ELEM_TYPE_INT8";
                    break;
                case Type::Tag::UINT32:
                    _scratch << "OPTIX_COOP_VEC_ELEM_TYPE_UINT32";
                    break;
                case Type::Tag::INT32:
                    _scratch << "OPTIX_COOP_VEC_ELEM_TYPE_INT32";
                    break;
                case Type::Tag::FLOAT16:
                    _scratch << "OPTIX_COOP_VEC_ELEM_TYPE_FLOAT16";
                    break;
                case Type::Tag::FLOAT32:
                    _scratch << "OPTIX_COOP_VEC_ELEM_TYPE_FLOAT32";
                    break;
                default:
                    LUISA_ERROR("Coop type unsupported.");
            }
        }
    };
    check_builtin_call_valid(expr->op(), expr->type(), args);
    switch (canonical_bindless_resource_call(expr->op())) {
        case CallOp::PACK: _scratch << "lc_pack_to"; break;
        case CallOp::UNPACK: {
            _scratch << "lc_unpack_from<";
            _emit_type_name(expr->type());
            _scratch << ">";
            break;
        }
        case CallOp::CUSTOM: _scratch << "custom_" << hash_to_string(expr->custom().hash()); break;
        case CallOp::EXTERNAL: _scratch << expr->external()->name(); break;
        case CallOp::ALL: _scratch << "lc_all"; break;
        case CallOp::ANY: _scratch << "lc_any"; break;
        case CallOp::SELECT: _scratch << "lc_select"; break;
        case CallOp::CLAMP: _scratch << "lc_clamp"; break;
        case CallOp::SATURATE: _scratch << "lc_saturate"; break;
        case CallOp::LERP: _scratch << "lc_lerp"; break;
        case CallOp::STEP: _scratch << "lc_step"; break;
        case CallOp::SMOOTHSTEP: _scratch << "lc_smoothstep"; break;
        case CallOp::ABS: _scratch << "lc_abs"; break;
        case CallOp::MIN: _scratch << "lc_min"; break;
        case CallOp::MAX: _scratch << "lc_max"; break;
        case CallOp::CLZ: _scratch << "lc_clz"; break;
        case CallOp::CTZ: _scratch << "lc_ctz"; break;
        case CallOp::POPCOUNT: _scratch << "lc_popcount"; break;
        case CallOp::REVERSE: _scratch << "lc_reverse"; break;
        case CallOp::ISINF: _scratch << "lc_isinf"; break;
        case CallOp::ISNAN: _scratch << "lc_isnan"; break;
        case CallOp::ACOS: _scratch << "lc_acos"; break;
        case CallOp::ACOSH: _scratch << "lc_acosh"; break;
        case CallOp::ASIN: _scratch << "lc_asin"; break;
        case CallOp::ASINH: _scratch << "lc_asinh"; break;
        case CallOp::ATAN: _scratch << "lc_atan"; break;
        case CallOp::ATAN2: _scratch << "lc_atan2"; break;
        case CallOp::ATANH: _scratch << "lc_atanh"; break;
        case CallOp::COS: _scratch << "lc_cos"; break;
        case CallOp::COSH: _scratch << "lc_cosh"; break;
        case CallOp::SIN: _scratch << "lc_sin"; break;
        case CallOp::SINH: _scratch << "lc_sinh"; break;
        // Cyclic trig: native 2pi intrinsics on CUDA 13.5+, exact fallback below.
        case CallOp::SIN_2PI: _scratch << "lc_sin2pif"; break;
        case CallOp::COS_2PI: _scratch << "lc_cos2pif"; break;
        case CallOp::SINCOS_2PI: _scratch << "lc_sincos2pif"; break;
        case CallOp::TAN: _scratch << "lc_tan"; break;
        case CallOp::TANH: _scratch << "lc_tanh"; break;
        case CallOp::EXP: _scratch << "lc_exp"; break;
        case CallOp::EXP2: _scratch << "lc_exp2"; break;
        case CallOp::EXP10: _scratch << "lc_exp10"; break;
        case CallOp::LOG: _scratch << "lc_log"; break;
        case CallOp::LOG2: _scratch << "lc_log2"; break;
        case CallOp::LOG10: _scratch << "lc_log10"; break;
        case CallOp::POW: _scratch << "lc_pow"; break;
        case CallOp::SQRT: _scratch << "lc_sqrt"; break;
        case CallOp::RSQRT: _scratch << "lc_rsqrt"; break;
        case CallOp::CEIL: _scratch << "lc_ceil"; break;
        case CallOp::FLOOR: _scratch << "lc_floor"; break;
        case CallOp::FRACT: _scratch << "lc_fract"; break;
        case CallOp::TRUNC: _scratch << "lc_trunc"; break;
        case CallOp::ROUND: _scratch << "lc_round"; break;
        case CallOp::RINT: _scratch << "lc_rint"; break;
        case CallOp::ERF: _scratch << "lc_erf"; break;
        case CallOp::ERFC: _scratch << "lc_erfc"; break;
        case CallOp::EXPM1: _scratch << "lc_expm1"; break;
        case CallOp::LDEXP: _scratch << "lc_ldexp"; break;
        case CallOp::FMA: _scratch << "lc_fma"; break;
        case CallOp::COPYSIGN: _scratch << "lc_copysign"; break;
        case CallOp::CROSS: _scratch << "lc_cross"; break;
        case CallOp::DOT: _scratch << "lc_dot"; break;
        case CallOp::DOT2ADD: _scratch << "lc_dot2add"; break;
        case CallOp::DOT4X8: _scratch << "lc_dot4x8"; break;
        case CallOp::DOT4X8_U: _scratch << "lc_dot4x8_u"; break;
        case CallOp::DOT4X8_SU: _scratch << "lc_dot4x8_su"; break;
        case CallOp::LENGTH: _scratch << "lc_length"; break;
        case CallOp::LENGTH_SQUARED: _scratch << "lc_length_squared"; break;
        case CallOp::NORMALIZE: _scratch << "lc_normalize"; break;
        case CallOp::FACEFORWARD: _scratch << "lc_faceforward"; break;
        case CallOp::REFLECT: _scratch << "lc_reflect"; break;
        case CallOp::DETERMINANT: _scratch << "lc_determinant"; break;
        case CallOp::TRANSPOSE: _scratch << "lc_transpose"; break;
        case CallOp::INVERSE: _scratch << "lc_inverse"; break;
        case CallOp::SYNCHRONIZE_BLOCK: _scratch << "lc_synchronize_block"; break;
        case CallOp::CLUSTER_LAUNCH_CONTROL_TRY_CANCEL: _scratch << "lc_clc_try_cancel"; break;
        case CallOp::CLUSTER_LAUNCH_CONTROL_TRY_CANCEL_MULTICAST: _scratch << "lc_clc_try_cancel_multicast"; break;
        case CallOp::CLUSTER_LAUNCH_CONTROL_QUERY_IS_CANCELED: _scratch << "lc_clc_query_is_canceled"; break;
        case CallOp::CLUSTER_LAUNCH_CONTROL_QUERY_GET_CTAD_X: _scratch << "lc_clc_query_get_ctaid_x"; break;
        case CallOp::CLUSTER_LAUNCH_CONTROL_QUERY_GET_CTAD_Y: _scratch << "lc_clc_query_get_ctaid_y"; break;
        case CallOp::CLUSTER_LAUNCH_CONTROL_QUERY_GET_CTAD_Z: _scratch << "lc_clc_query_get_ctaid_z"; break;
        case CallOp::MBARRIER_INIT: _scratch << "lc_mbarrier_init"; break;
        case CallOp::MBARRIER_ARRIVE_EXPECT_TX: _scratch << "lc_mbarrier_arrive_expect_tx"; break;
        case CallOp::MBARRIER_TRY_WAIT_PARITY: _scratch << "lc_mbarrier_try_wait_parity"; break;
        case CallOp::FENCE_PROXY_ASYNC_ACQUIRE: _scratch << "lc_fence_proxy_async_acquire"; break;
        case CallOp::FENCE_PROXY_ASYNC_RELEASE: _scratch << "lc_fence_proxy_async_release"; break;
        case CallOp::MBARRIER_ARRIVE: _scratch << "lc_mbarrier_arrive"; break;
        case CallOp::MBARRIER_ARRIVE_NO_COMPLETE: _scratch << "lc_mbarrier_arrive_no_complete"; break;
        case CallOp::MBARRIER_EXPECT_TX: _scratch << "lc_mbarrier_expect_tx"; break;
        case CallOp::MBARRIER_TEST_WAIT_PARITY: _scratch << "lc_mbarrier_test_wait_parity"; break;
        case CallOp::FENCE_MBARRIER_INIT: _scratch << "lc_fence_mbarrier_init"; break;
        case CallOp::FENCE_PROXY_ASYNC: _scratch << "lc_fence_proxy_async"; break;
        case CallOp::FENCE_PROXY_ASYNC_GENERIC_ACQUIRE: _scratch << "lc_fence_proxy_async_generic_acquire"; break;
        case CallOp::FENCE_PROXY_ASYNC_GENERIC_RELEASE: _scratch << "lc_fence_proxy_async_generic_release"; break;
        case CallOp::BARRIER_CLUSTER_ARRIVE: _scratch << "lc_barrier_cluster_arrive"; break;
        case CallOp::BARRIER_CLUSTER_ARRIVE_RELAXED: _scratch << "lc_barrier_cluster_arrive_relaxed"; break;
        case CallOp::BARRIER_CLUSTER_WAIT: _scratch << "lc_barrier_cluster_wait"; break;
        case CallOp::BARRIER_CLUSTER_WAIT_ACQUIRE: _scratch << "lc_barrier_cluster_wait_acquire"; break;
        // Device-side CUDA graph control (see cuda_builtin/cuda_device_graph.h).
        case CallOp::GRAPH_SET_CONDITIONAL: _scratch << "lc_cuda_graph_set_conditional"; break;
        case CallOp::GRAPH_LAUNCH: _scratch << "lc_cuda_graph_launch"; break;
        case CallOp::GET_CURRENT_GRAPH_EXEC: _scratch << "lc_cuda_get_current_graph_exec"; break;
        case CallOp::GRAPH_NODE_SET_PARAM: _scratch << "lc_cuda_graph_node_set_param"; break;
        case CallOp::GRAPH_NODE_SET_GRID_DIM: _scratch << "lc_cuda_graph_node_set_grid_dim"; break;
        case CallOp::GRAPH_NODE_SET_ENABLED: _scratch << "lc_cuda_graph_node_set_enabled"; break;
        case CallOp::GRID_DEPENDENCY_SYNCHRONIZE: _scratch << "lc_cuda_grid_dependency_synchronize"; break;
        case CallOp::TRIGGER_PROGRAMMATIC_LAUNCH_COMPLETION: _scratch << "lc_cuda_trigger_programmatic_launch_completion"; break;
        // CUDA-only L2 prefetch hint (inline PTX prefetch.global.L2).
        case CallOp::CUDA_PREFETCH_L2: _scratch << "lc_prefetch_l2"; break;
        // CUDA-only sm_90+ warpgroup register reallocation. The AST
        // validator (check_builtin_call_valid) has already verified both
        // operands are literals, the count is a multiple of 8 in [24, 256]
        // and the bool selects inc/dec; PTX requires the register count as an
        // immediate, so emit the inline asm statement directly. The SM 90+
        // capability gate is enforced by the device via `_cluster_feature`.
        case CallOp::CUDA_SET_MAX_NREG: {
            auto count = luisa::get<uint>(
                static_cast<const LiteralExpr *>(args[0])->value());
            auto increase = luisa::get<bool>(
                static_cast<const LiteralExpr *>(args[1])->value());
            _scratch << luisa::format(
                "asm volatile(\"setmaxnreg.{}.sync.aligned.u32 {};\" ::: \"memory\")",
                increase ? "inc" : "dec", count);
            return;
        }
        case CallOp::ADDRESS_OF: _scratch << "lc_address_of"; break;
        case CallOp::ATOMIC_EXCHANGE: _scratch << "lc_atomic_exchange"; break;
        case CallOp::ATOMIC_COMPARE_EXCHANGE: _scratch << "lc_atomic_compare_exchange"; break;
        case CallOp::ATOMIC_FETCH_ADD: _scratch << "lc_atomic_fetch_add"; break;
        case CallOp::ATOMIC_FETCH_SUB: _scratch << "lc_atomic_fetch_sub"; break;
        case CallOp::ATOMIC_FETCH_AND: _scratch << "lc_atomic_fetch_and"; break;
        case CallOp::ATOMIC_FETCH_OR: _scratch << "lc_atomic_fetch_or"; break;
        case CallOp::ATOMIC_FETCH_XOR: _scratch << "lc_atomic_fetch_xor"; break;
        case CallOp::ATOMIC_FETCH_MIN: _scratch << "lc_atomic_fetch_min"; break;
        case CallOp::ATOMIC_FETCH_MAX: _scratch << "lc_atomic_fetch_max"; break;
        case CallOp::BUFFER_READ: _scratch << "lc_buffer_read"; break;
        case CallOp::BUFFER_VOLATILE_READ: _scratch << "lc_buffer_volatile_read"; break;
        case CallOp::BUFFER_WRITE: _scratch << "lc_buffer_write"; break;
        case CallOp::BUFFER_VOLATILE_WRITE: _scratch << "lc_buffer_volatile_write"; break;
        case CallOp::BUFFER_SIZE: _scratch << "lc_buffer_size"; break;
        case CallOp::BUFFER_ADDRESS: _scratch << "lc_buffer_address"; break;
        case CallOp::BYTE_BUFFER_READ: {
            _scratch << "lc_byte_buffer_read<";
            _emit_type_name(expr->type());
            _scratch << ">";
            break;
        }
        case CallOp::BYTE_BUFFER_VOLATILE_READ: {
            _scratch << "lc_byte_buffer_volatile_read<";
            _emit_type_name(expr->type());
            _scratch << ">";
            break;
        }
        case CallOp::BYTE_BUFFER_WRITE: _scratch << "lc_byte_buffer_write"; break;
        case CallOp::BYTE_BUFFER_VOLATILE_WRITE: _scratch << "lc_byte_buffer_volatile_write"; break;
        case CallOp::BYTE_BUFFER_SIZE: _scratch << "lc_byte_buffer_size"; break;
        case CallOp::TEXTURE_READ: _scratch << "lc_texture_read"; break;
        case CallOp::TEXTURE_WRITE: _scratch << "lc_texture_write"; break;
        case CallOp::TEXTURE_SIZE: _scratch << "lc_texture_size"; break;
        case CallOp::BINDLESS_TEXTURE2D_SAMPLE: _scratch << "lc_bindless_texture_sample2d"; break;
        case CallOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL: _scratch << "lc_bindless_texture_sample2d_level"; break;
        case CallOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD: _scratch << "lc_bindless_texture_sample2d_grad"; break;
        case CallOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL: _scratch << "lc_bindless_texture_sample2d_grad_level"; break;
        case CallOp::BINDLESS_TEXTURE3D_SAMPLE: _scratch << "lc_bindless_texture_sample3d"; break;
        case CallOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL: _scratch << "lc_bindless_texture_sample3d_level"; break;
        case CallOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD: _scratch << "lc_bindless_texture_sample3d_grad"; break;
        case CallOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL: _scratch << "lc_bindless_texture_sample3d_grad_level"; break;
        case CallOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER: _scratch << "lc_bindless_texture_sample2d_sampler"; break;
        case CallOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER: _scratch << "lc_bindless_texture_sample2d_level_sampler"; break;
        case CallOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER: _scratch << "lc_bindless_texture_sample2d_grad_sampler"; break;
        case CallOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER: _scratch << "lc_bindless_texture_sample2d_grad_level_sampler"; break;
        case CallOp::BINDLESS_TEXTURE3D_SAMPLE_SAMPLER: _scratch << "lc_bindless_texture_sample3d_sampler"; break;
        case CallOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER: _scratch << "lc_bindless_texture_sample3d_level_sampler"; break;
        case CallOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER: _scratch << "lc_bindless_texture_sample3d_grad_sampler"; break;
        case CallOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER: _scratch << "lc_bindless_texture_sample3d_grad_level_sampler"; break;
        case CallOp::TEXTURE2D_SAMPLE: _scratch << "lc_texture_sample2d"; break;
        case CallOp::TEXTURE2D_SAMPLE_LEVEL: _scratch << "lc_texture_sample2d_level"; break;
        case CallOp::TEXTURE2D_SAMPLE_GRAD: _scratch << "lc_texture_sample2d_grad"; break;
        case CallOp::TEXTURE2D_SAMPLE_GRAD_LEVEL: _scratch << "lc_texture_sample2d_grad_level"; break;
        case CallOp::TEXTURE3D_SAMPLE: _scratch << "lc_texture_sample3d"; break;
        case CallOp::TEXTURE3D_SAMPLE_LEVEL: _scratch << "lc_texture_sample3d_level"; break;
        case CallOp::TEXTURE3D_SAMPLE_GRAD: _scratch << "lc_texture_sample3d_grad"; break;
        case CallOp::TEXTURE3D_SAMPLE_GRAD_LEVEL: _scratch << "lc_texture_sample3d_grad_level"; break;
        case CallOp::BINDLESS_TEXTURE2D_READ: _scratch << "lc_bindless_texture_read2d"; break;
        case CallOp::BINDLESS_TEXTURE3D_READ: _scratch << "lc_bindless_texture_read3d"; break;
        case CallOp::BINDLESS_TEXTURE2D_READ_LEVEL: _scratch << "lc_bindless_texture_read2d_level"; break;
        case CallOp::BINDLESS_TEXTURE3D_READ_LEVEL: _scratch << "lc_bindless_texture_read3d_level"; break;
        case CallOp::BINDLESS_TEXTURE2D_SIZE: _scratch << "lc_bindless_texture_size2d"; break;
        case CallOp::BINDLESS_TEXTURE3D_SIZE: _scratch << "lc_bindless_texture_size3d"; break;
        case CallOp::BINDLESS_TEXTURE2D_SIZE_LEVEL: _scratch << "lc_bindless_texture_size2d_level"; break;
        case CallOp::BINDLESS_TEXTURE3D_SIZE_LEVEL: _scratch << "lc_bindless_texture_size3d_level"; break;
        case CallOp::BINDLESS_BUFFER_READ: {
            _scratch << "lc_bindless_buffer_read<";
            _emit_type_name(expr->type());
            _scratch << ">";
            break;
        }
        case CallOp::BINDLESS_BUFFER_WRITE: {
            _scratch << "lc_bindless_buffer_write";
            break;
        }
        case CallOp::BINDLESS_BYTE_BUFFER_READ: {
            _scratch << "lc_bindless_byte_buffer_read<";
            _emit_type_name(expr->type());
            _scratch << ">";
            break;
        }
        case CallOp::BINDLESS_BUFFER_SIZE: _scratch << "lc_bindless_buffer_size"; break;
        case CallOp::BINDLESS_BUFFER_TYPE: _scratch << "lc_bindless_buffer_type"; break;
        case CallOp::BINDLESS_BUFFER_ADDRESS: _scratch << "lc_bindless_buffer_address"; break;
#define LUISA_CUDA_CODEGEN_MAKE_VECTOR_CALL(type, tag)                      \
    case CallOp::MAKE_##tag##2: _scratch << "lc_make_" << #type "2"; break; \
    case CallOp::MAKE_##tag##3: _scratch << "lc_make_" << #type "3"; break; \
    case CallOp::MAKE_##tag##4: _scratch << "lc_make_" << #type "4"; break;
            LUISA_CUDA_CODEGEN_MAKE_VECTOR_CALL(bool, BOOL)
            LUISA_CUDA_CODEGEN_MAKE_VECTOR_CALL(byte, BYTE)
            LUISA_CUDA_CODEGEN_MAKE_VECTOR_CALL(ubyte, UBYTE)
            LUISA_CUDA_CODEGEN_MAKE_VECTOR_CALL(short, SHORT)
            LUISA_CUDA_CODEGEN_MAKE_VECTOR_CALL(ushort, USHORT)
            LUISA_CUDA_CODEGEN_MAKE_VECTOR_CALL(int, INT)
            LUISA_CUDA_CODEGEN_MAKE_VECTOR_CALL(uint, UINT)
            LUISA_CUDA_CODEGEN_MAKE_VECTOR_CALL(long, LONG)
            LUISA_CUDA_CODEGEN_MAKE_VECTOR_CALL(ulong, ULONG)
            LUISA_CUDA_CODEGEN_MAKE_VECTOR_CALL(half, HALF)
        case CallOp::MAKE_BFLOAT16_2: _scratch << "lc_make_bfloat162"; break;
        case CallOp::MAKE_BFLOAT16_3: _scratch << "lc_make_bfloat163"; break;
        case CallOp::MAKE_BFLOAT16_4: _scratch << "lc_make_bfloat164"; break;
            LUISA_CUDA_CODEGEN_MAKE_VECTOR_CALL(float, FLOAT)
            LUISA_CUDA_CODEGEN_MAKE_VECTOR_CALL(double, DOUBLE)
#undef LUISA_CUDA_CODEGEN_MAKE_VECTOR_CALL
        case CallOp::MAKE_FLOAT2X2: _scratch << "lc_make_float2x2"; break;
        case CallOp::MAKE_FLOAT3X3: _scratch << "lc_make_float3x3"; break;
        case CallOp::MAKE_FLOAT4X4: _scratch << "lc_make_float4x4"; break;
        case CallOp::ASSERT: {
            if (expr->arguments().size() == 1u) {
                _scratch << "lc_assert";
            } else {
                _scratch << "lc_assert_with_message";
            }
            break;
        }
        case CallOp::ASSUME: _scratch << "lc_assume"; break;
        case CallOp::FLATTEN:
        case CallOp::BRANCH:
        case CallOp::FORCE_CASE:
            break;
        case CallOp::UNREACHABLE:
            if (expr->arguments().empty()) {
                _scratch << "lc_unreachable<";
                _emit_type_name(expr->type());
                _scratch << ">";
            } else {
                _scratch << "lc_unreachable_with_message<";
                _emit_type_name(expr->type());
                _scratch << ">";
            }
            break;
        case CallOp::ZERO: {
            _scratch << "lc_zero<";
            _emit_type_name(expr->type());
            _scratch << ">";
            break;
        }
        case CallOp::UNDEFINED: {
            // Zero is a legal concrete refinement for direct AST codegen.
            _scratch << "lc_zero<";
            _emit_type_name(expr->type());
            _scratch << ">";
            break;
        }
        case CallOp::ONE: {
            _scratch << "lc_one<";
            _emit_type_name(expr->type());
            _scratch << ">";
            break;
        }
        case CallOp::RAY_TRACING_INSTANCE_TRANSFORM: _scratch << (_fallback_rtx ? "lc_fallback_instance_transform" : "lc_accel_instance_transform"); break;
        case CallOp::RAY_TRACING_INSTANCE_USER_ID: _scratch << (_fallback_rtx ? "lc_fallback_instance_user_id" : "lc_accel_instance_user_id"); break;
        case CallOp::RAY_TRACING_INSTANCE_VISIBILITY_MASK: _scratch << (_fallback_rtx ? "lc_fallback_instance_visibility" : "lc_accel_instance_visibility"); break;
        case CallOp::RAY_TRACING_SET_INSTANCE_TRANSFORM: _scratch << (_fallback_rtx ? "lc_fallback_set_instance_transform" : "lc_accel_set_instance_transform"); break;
        case CallOp::RAY_TRACING_SET_INSTANCE_VISIBILITY: _scratch << (_fallback_rtx ? "lc_fallback_set_instance_visibility" : "lc_accel_set_instance_visibility"); break;
        case CallOp::RAY_TRACING_SET_INSTANCE_OPACITY: _scratch << (_fallback_rtx ? "lc_fallback_set_instance_opacity" : "lc_accel_set_instance_opacity"); break;
        case CallOp::RAY_TRACING_SET_INSTANCE_USER_ID: _scratch << (_fallback_rtx ? "lc_fallback_set_instance_user_id" : "lc_accel_set_instance_user_id"); break;
        case CallOp::RAY_TRACING_TRACE_CLOSEST: _scratch << (_fallback_rtx ? "lc_fallback_trace_closest" : "lc_accel_trace_closest"); break;
        case CallOp::RAY_TRACING_TRACE_ANY: _scratch << (_fallback_rtx ? "lc_fallback_trace_any" : "lc_accel_trace_any"); break;
        case CallOp::RAY_TRACING_QUERY_ALL: _scratch << "lc_accel_query_all"; break;
        case CallOp::RAY_TRACING_QUERY_ANY: _scratch << "lc_accel_query_any"; break;
        case CallOp::ACCEL_SIZE: _scratch << (_fallback_rtx ? "lc_fallback_accel_instance_count" : "lc_accel_instance_count"); break;
        case CallOp::RAY_TRACING_TRACE_CLOSEST_MOTION_BLUR: _scratch << "lc_accel_trace_closest_motion_blur"; break;
        case CallOp::RAY_TRACING_TRACE_ANY_MOTION_BLUR: _scratch << "lc_accel_trace_any_motion_blur"; break;
        case CallOp::RAY_TRACING_QUERY_ALL_MOTION_BLUR: _scratch << "lc_accel_query_all_motion_blur"; break;
        case CallOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR: _scratch << "lc_accel_query_any_motion_blur"; break;
        case CallOp::RAY_QUERY_WORLD_SPACE_RAY: _scratch << "LC_RAY_QUERY_WORLD_RAY"; break;
        case CallOp::RAY_QUERY_OBJECT_SPACE_RAY: _scratch << "LC_RAY_QUERY_OBJECT_RAY"; break;
        case CallOp::RAY_QUERY_PROCEDURAL_CANDIDATE_HIT: _scratch << "LC_RAY_QUERY_PROCEDURAL_CANDIDATE_HIT"; break;
        case CallOp::RAY_QUERY_TRIANGLE_CANDIDATE_HIT: _scratch << "LC_RAY_QUERY_TRIANGLE_CANDIDATE_HIT"; break;
        case CallOp::RAY_QUERY_COMMITTED_HIT: _scratch << "lc_ray_query_committed_hit"; break;
        case CallOp::RAY_QUERY_COMMIT_TRIANGLE: _scratch << "LC_RAY_QUERY_COMMIT_TRIANGLE"; break;
        case CallOp::RAY_QUERY_COMMIT_PROCEDURAL: _scratch << "LC_RAY_QUERY_COMMIT_PROCEDURAL"; break;
        case CallOp::RAY_QUERY_TERMINATE: _scratch << "LC_RAY_QUERY_TERMINATE"; break;
        case CallOp::REDUCE_SUM: _scratch << "lc_reduce_sum"; break;
        case CallOp::REDUCE_PRODUCT: _scratch << "lc_reduce_prod"; break;
        case CallOp::REDUCE_MIN: _scratch << "lc_reduce_min"; break;
        case CallOp::REDUCE_MAX: _scratch << "lc_reduce_max"; break;
        case CallOp::OUTER_PRODUCT: _scratch << "lc_outer_product"; break;
        case CallOp::MATRIX_COMPONENT_WISE_MULTIPLICATION: _scratch << "lc_mat_comp_mul"; break;
        case CallOp::REQUIRES_GRADIENT: _scratch << "LC_REQUIRES_GRAD"; break;
        case CallOp::GRADIENT: _scratch << "LC_GRAD"; break;
        case CallOp::GRADIENT_MARKER: _scratch << "LC_MARK_GRAD"; break;
        case CallOp::ACCUMULATE_GRADIENT: _scratch << "LC_ACCUM_GRAD"; break;
        case CallOp::BACKWARD: LUISA_ERROR_WITH_LOCATION("autodiff::backward() should have been lowered."); break;
        case CallOp::DETACH: {
            _scratch << "static_cast<";
            _emit_type_name(expr->type());
            _scratch << ">";
            break;
        }
        case CallOp::RASTER_SET_Z_DEPTH: [[fallthrough]];
        case CallOp::RASTER_SET_Z_DEPTH_GREATER_EQUAL: [[fallthrough]];
        case CallOp::RASTER_SET_Z_DEPTH_LESS_EQUAL: [[fallthrough]];
        case CallOp::RASTER_DISCARD: LUISA_NOT_IMPLEMENTED(); break;
        case CallOp::INDIRECT_SET_DISPATCH_KERNEL: _scratch << "lc_indirect_set_dispatch_kernel"; break;
        case CallOp::INDIRECT_SET_DISPATCH_COUNT: _scratch << "lc_indirect_set_dispatch_count"; break;
        case CallOp::DDX: LUISA_NOT_IMPLEMENTED(); break;
        case CallOp::DDY: LUISA_NOT_IMPLEMENTED(); break;
        case CallOp::WARP_FIRST_ACTIVE_LANE: _scratch << "lc_warp_first_active_lane"; break;
        case CallOp::WARP_IS_FIRST_ACTIVE_LANE: _scratch << "lc_warp_is_first_active_lane"; break;
        case CallOp::WARP_ACTIVE_ALL_EQUAL: _scratch << "lc_warp_active_all_equal"; break;
        case CallOp::WARP_ACTIVE_BIT_AND: _scratch << "lc_warp_active_bit_and"; break;
        case CallOp::WARP_ACTIVE_BIT_OR: _scratch << "lc_warp_active_bit_or"; break;
        case CallOp::WARP_ACTIVE_BIT_XOR: _scratch << "lc_warp_active_bit_xor"; break;
        case CallOp::WARP_ACTIVE_COUNT_BITS: _scratch << "lc_warp_active_count_bits"; break;
        case CallOp::WARP_ACTIVE_MAX: _scratch << "lc_warp_active_max"; break;
        case CallOp::WARP_ACTIVE_MIN: _scratch << "lc_warp_active_min"; break;
        case CallOp::WARP_ACTIVE_PRODUCT: _scratch << "lc_warp_active_product"; break;
        case CallOp::WARP_ACTIVE_SUM: _scratch << "lc_warp_active_sum"; break;
        case CallOp::WARP_ACTIVE_ALL: _scratch << "lc_warp_active_all"; break;
        case CallOp::WARP_ACTIVE_ANY: _scratch << "lc_warp_active_any"; break;
        case CallOp::WARP_ACTIVE_BIT_MASK: _scratch << "lc_warp_active_bit_mask"; break;
        case CallOp::WARP_PREFIX_COUNT_BITS: _scratch << "lc_warp_prefix_count_bits"; break;
        case CallOp::WARP_PREFIX_SUM: _scratch << "lc_warp_prefix_sum"; break;
        case CallOp::WARP_PREFIX_PRODUCT: _scratch << "lc_warp_prefix_product"; break;
        case CallOp::WARP_READ_LANE: _scratch << "lc_warp_read_lane"; break;
        case CallOp::WARP_READ_FIRST_ACTIVE_LANE: _scratch << "lc_warp_read_first_active_lane"; break;
        case CallOp::WARP_BROADCAST: _scratch << "lc_warp_broadcast"; break;
        case CallOp::WARP_SHUFFLE_XOR: _scratch << "lc_warp_shuffle_xor"; break;
        case CallOp::WARP_SHUFFLE_UP: _scratch << "lc_warp_shuffle_up"; break;
        case CallOp::WARP_SHUFFLE_DOWN: _scratch << "lc_warp_shuffle_down"; break;
        case CallOp::WARP_PREFIX_COUNT_BITS_INCLUSIVE: _scratch << "lc_warp_prefix_count_bits_inclusive"; break;
        case CallOp::WARP_PREFIX_SUM_INCLUSIVE: _scratch << "lc_warp_prefix_sum_inclusive"; break;
        case CallOp::WARP_PREFIX_PRODUCT_INCLUSIVE: _scratch << "lc_warp_prefix_product_inclusive"; break;
        case CallOp::WARP_LAST_ACTIVE_LANE: _scratch << "lc_warp_last_active_lane"; break;
        case CallOp::WARP_BALLOT_FIND_MSB: _scratch << "lc_warp_ballot_find_msb"; break;
        case CallOp::WARP_BALLOT_BIT_EXTRACT: _scratch << "lc_warp_ballot_bit_extract"; break;
        case CallOp::WARP_INVERSE_BALLOT: _scratch << "lc_warp_inverse_ballot"; break;
        case CallOp::SYNCHRONIZE_SUBGROUP: _scratch << "lc_sync_subgroup"; break;
        case CallOp::WARP_MATCH_ANY: _scratch << "lc_warp_match_any"; break;
        case CallOp::WARP_MULTI_PREFIX_SUM: _scratch << "lc_warp_multi_prefix_sum"; break;
        case CallOp::WARP_MULTI_PREFIX_PRODUCT: _scratch << "lc_warp_multi_prefix_product"; break;
        case CallOp::WARP_MULTI_PREFIX_BIT_AND: _scratch << "lc_warp_multi_prefix_bit_and"; break;
        case CallOp::WARP_MULTI_PREFIX_BIT_OR: _scratch << "lc_warp_multi_prefix_bit_or"; break;
        case CallOp::WARP_MULTI_PREFIX_BIT_XOR: _scratch << "lc_warp_multi_prefix_bit_xor"; break;
        case CallOp::WARP_MULTI_PREFIX_COUNT_BITS: _scratch << "lc_warp_multi_prefix_count_bits"; break;
        case CallOp::WARP_CLUSTERED_SUM: _scratch << "lc_warp_clustered_sum"; break;
        case CallOp::WARP_CLUSTERED_PRODUCT: _scratch << "lc_warp_clustered_product"; break;
        case CallOp::WARP_CLUSTERED_MIN: _scratch << "lc_warp_clustered_min"; break;
        case CallOp::WARP_CLUSTERED_MAX: _scratch << "lc_warp_clustered_max"; break;
        case CallOp::WARP_CLUSTERED_BIT_AND: _scratch << "lc_warp_clustered_bit_and"; break;
        case CallOp::WARP_CLUSTERED_BIT_OR: _scratch << "lc_warp_clustered_bit_or"; break;
        case CallOp::WARP_CLUSTERED_BIT_XOR: _scratch << "lc_warp_clustered_bit_xor"; break;
        case CallOp::QUAD_READ_LANE_AT: _scratch << "lc_quad_read_lane_at"; break;
        case CallOp::QUAD_SWAP_X: _scratch << "lc_quad_swap_x"; break;
        case CallOp::QUAD_SWAP_Y: _scratch << "lc_quad_swap_y"; break;
        case CallOp::QUAD_SWAP_DIAGONAL: _scratch << "lc_quad_swap_diagonal"; break;
        case CallOp::QUAD_ALL: _scratch << "lc_quad_all"; break;
        case CallOp::QUAD_ANY: _scratch << "lc_quad_any"; break;
        case CallOp::WARP_ROTATE: _scratch << "lc_warp_rotate"; break;
        case CallOp::SHADER_EXECUTION_REORDER: _scratch << "lc_shader_execution_reorder"; break;
        case CallOp::RAY_TRACING_INSTANCE_MOTION_MATRIX: _scratch << "lc_accel_instance_motion_matrix"; break;
        case CallOp::RAY_TRACING_INSTANCE_MOTION_SRT: _scratch << "lc_accel_instance_motion_srt"; break;
        case CallOp::RAY_TRACING_SET_INSTANCE_MOTION_MATRIX: _scratch << "lc_accel_set_instance_motion_matrix"; break;
        case CallOp::RAY_TRACING_SET_INSTANCE_MOTION_SRT: _scratch << "lc_accel_set_instance_motion_srt"; break;
        case CallOp::COOPERATIVE_MUL_ADD: {
            auto matrix_dimension = args[1]->type()->coop_matrix_dimension();// weight is KxN
            _scratch << "optixCoopVecMatMul<";
            _emit_type_name(expr->type());// VecTOut;
            _scratch << ",";
            _emit_type_name(args[4]->type());// VecTIn
            _scratch << ",";
            to_coopvec_elemtype(args[1]->type()->coop_vec_ref_type());
            _scratch << ",OPTIX_COOP_VEC_MATRIX_LAYOUT_INFERENCING_OPTIMAL,false,";
            _scratch << luisa::format("{},{},", matrix_dimension.y, matrix_dimension.x);
            to_coopvec_elemtype(args[1]->type()->coop_vec_ref_type());
            _scratch << ",";
            to_coopvec_elemtype(args[3]->type()->coop_vec_ref_type());
            _scratch << ">(";
            args[4]->accept(*this);       // const VecTIn& inputVector
            _scratch << ",(CUdeviceptr)(";// CUdeviceptr matrix
            args[0]->accept(*this);
            _scratch << ".ptr),";
            args[1]->accept(*this);       //unsigned  matrixOffsetInBytes
            _scratch << ",(CUdeviceptr)(";// CUdeviceptr bias
            args[2]->accept(*this);
            _scratch << ".ptr),";
            args[3]->accept(*this);// unsigned biasOffsetInBytes
            _scratch << ")";
        }
            return;
        case CallOp::BINDLESS_COOPERATIVE_MUL_ADD: {
            auto matrix_dimension = args[2]->type()->coop_matrix_dimension();// weight is KxN
            _scratch << "optixCoopVecMatMul<";
            _emit_type_name(expr->type());// VecTOut;
            _scratch << ",";
            _emit_type_name(args[5]->type());// VecTIn
            _scratch << ",";
            to_coopvec_elemtype(args[2]->type()->coop_vec_ref_type());
            _scratch << ",OPTIX_COOP_VEC_MATRIX_LAYOUT_INFERENCING_OPTIMAL,false,";
            _scratch << luisa::format("{},{},", matrix_dimension.y, matrix_dimension.x);
            to_coopvec_elemtype(args[2]->type()->coop_vec_ref_type());
            _scratch << ",";
            to_coopvec_elemtype(args[4]->type()->coop_vec_ref_type());
            _scratch << ">(";
            args[5]->accept(*this);                                 // const VecTIn& inputVector
            _scratch << ",(CUdeviceptr)lc_bindless_buffer_address(";// CUdeviceptr matrix
            args[0]->accept(*this);
            _scratch << ",";
            args[1]->accept(*this);
            _scratch << "),";
            args[2]->accept(*this);                                 //unsigned  matrixOffsetInBytes
            _scratch << ",(CUdeviceptr)lc_bindless_buffer_address(";// CUdeviceptr bias
            args[0]->accept(*this);
            _scratch << ",";
            args[3]->accept(*this);
            _scratch << "),";
            args[4]->accept(*this);// unsigned biasOffsetInBytes
            _scratch << ")";
        }
            return;
        case CallOp::COOPERATIVE_OUTER_PRODUCT_ACCUMULATE: {
            [[maybe_unused]] auto matrix_dimension = args[1]->type()->coop_matrix_dimension();// weight is KxN
            _scratch << "optixCoopVecOuterProductAccumulate<";
            _emit_type_name(args[2]->type());
            _scratch << ",";
            _emit_type_name(args[3]->type());
            _scratch << ">(";
            args[2]->accept(*this);
            _scratch << ",";
            args[3]->accept(*this);
            _scratch << ",(CUdeviceptr)(";// CUdeviceptr bias
            args[0]->accept(*this);
            _scratch << ".ptr),";
            args[1]->accept(*this);
            _scratch << ")";
        }
            return;
        case CallOp::COOPERATIVE_VECTOR_ACCUMULATE: {
            _scratch << "optixCoopVecReduceSumAccumulate<";
            _emit_type_name(args[2]->type());
            _scratch << ">(";
            args[2]->accept(*this);
            _scratch << ",(CUdeviceptr)(";// CUdeviceptr bias
            args[0]->accept(*this);
            _scratch << ".ptr),";
            args[1]->accept(*this);
            _scratch << ")";
        }
            return;
        // Future cooperative-vector element-wise operations (native IR operators
        // reserved for backend implementation — TODO: implement in CUDA AST codegen).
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
            LUISA_NOT_IMPLEMENTED("Cooperative-vector element-wise operations are not implemented in the CUDA AST backend yet.");
        // not supported
        case CallOp::TYPED_BINDLESS_COOPERATIVE_MUL: [[fallthrough]];
        case CallOp::TYPED_BINDLESS_COOPERATIVE_MUL_ADD: [[fallthrough]];
        case CallOp::COOPERATIVE_MUL:
            LUISA_NOT_IMPLEMENTED("Cooperative-vector matrix operations are not implemented in the CUDA AST backend yet.");
        case CallOp::RAY_QUERY_PROCEED: [[fallthrough]];
        case CallOp::RAY_QUERY_IS_TRIANGLE_CANDIDATE: [[fallthrough]];
        case CallOp::RAY_QUERY_IS_PROCEDURAL_CANDIDATE:
            LUISA_NOT_IMPLEMENTED(
                "Inline ray-query proceed operations require XIR pipeline lowering before CUDA AST codegen.");
        case CallOp::ASYNC_COPY: {
            // Emit: lc_pipeline_memcpy_async(&dst, (void*)src, num * elem_bytes)
            // AST args: [scope, dst_lvalue, src_addr, elem_bytes, num, stride, event]
            // dst is an lvalue of the shared-memory destination; taking its
            // address directly (&shared[i]) keeps the shared-memory provenance
            // visible to NVVM/NVRTC, which is required for cp.async. src is a
            // 64-bit device address of the global source.
            luisa::fixed_vector<const Expression *, 8> chain;
            {
                luisa::fixed_vector<const Expression *, 8> reversed;
                const Expression *cur = args[1];
                while (cur->tag() == Expression::Tag::ACCESS) {
                    auto acc = static_cast<const AccessExpr *>(cur);
                    reversed.emplace_back(acc->index());
                    cur = acc->range();
                }
                chain.emplace_back(cur);
                for (auto it = reversed.rbegin();
                     it != reversed.rend(); ++it) {
                    chain.emplace_back(*it);
                }
            }
            _scratch << "lc_pipeline_memcpy_async(&";
            _emit_access_chain(chain);  // &(s2[i]) shared destination
            _scratch << ", (void*)";
            args[2]->accept(*this);     // src (global memory address)
            _scratch << ", ";
            // size = num * elem_bytes
            args[4]->accept(*this);     // num
            _scratch << " * ";
            args[3]->accept(*this);     // elem_bytes
            _scratch << ")";
            return;
        }
        case CallOp::PIPELINE_COMMIT:
            _scratch << "lc_pipeline_commit()";
            return;
        case CallOp::PIPELINE_WAIT_PRIOR:
            _scratch << "lc_pipeline_wait_prior(";
            args[0]->accept(*this);
            _scratch << ")";
            return;
        case CallOp::CLOCK: _scratch << "clock64"; break;
        default:
            // Without this arm an unmapped op emits an empty callee name and
            // only surfaces as an NVRTC parse error in the generated source.
            LUISA_ERROR_WITH_LOCATION(
                "CUDA AST codegen has no lowering for the builtin operation "
                "'{}'; add the arm here plus a matching `lc_*` device helper "
                "in `cuda_builtin/cuda_device_math.h` before using it in a "
                "kernel.",
                luisa::to_string(expr->op()));
    }
    _scratch << "(";
    if (auto op = expr->op(); is_atomic_operation(op)) {
        // lower access chain to atomic operation
        auto access_chain = args.subspan(
            0u,
            op == CallOp::ATOMIC_COMPARE_EXCHANGE ?
                args.size() - 2u :
                args.size() - 1u);
        _emit_access_chain(access_chain);
        for (auto extra : args.subspan(access_chain.size())) {
            _scratch << ", ";
            extra->accept(*this);
        }
    } else {
        if (op == CallOp::UNREACHABLE) {
            _scratch << "__FILE__, __LINE__";
            if (!expr->arguments().empty()) {
                _scratch << ", LC_DECODE_STRING_FROM_ID(";
                expr->arguments().front()->accept(*this);
                _scratch << ")";
            }
        } else if (op == CallOp::ASSERT) {
            auto args = expr->arguments();
            args[0]->accept(*this);
            if (args.size() > 1u) {
                _scratch << ", LC_DECODE_STRING_FROM_ID(";
                args[1]->accept(*this);
                _scratch << ")";
            }
        } else {
            auto trailing_comma = false;
            for (auto arg : expr->arguments()) {
                trailing_comma = true;
                arg->accept(*this);
                _scratch << ", ";
            }
            if (op == CallOp::CUSTOM && _requires_printing && !_requires_optix) {
                _scratch << "print_buffer, ";
                trailing_comma = true;
            }
            if (trailing_comma) {
                _scratch.pop_back();
                _scratch.pop_back();
            }
        }
    }
    _scratch << ")";
}

void CUDACodegenAST::_emit_access_chain(luisa::span<const Expression *const> chain) noexcept {
    auto type = chain.front()->type();
    _scratch << "(";
    chain.front()->accept(*this);
    for (auto index : chain.subspan(1u)) {
        switch (type->tag()) {
            case Type::Tag::VECTOR: [[fallthrough]];
            case Type::Tag::ARRAY: {
                type = type->element();
                _scratch << "[";
                index->accept(*this);
                _scratch << "]";
                break;
            }
            case Type::Tag::MATRIX: {
                type = Type::vector(type->element(),
                                    type->dimension());
                _scratch << "[";
                index->accept(*this);
                _scratch << "]";
                break;
            }
            case Type::Tag::STRUCTURE: {
                LUISA_ASSERT(index->tag() == Expression::Tag::LITERAL,
                             "Indexing structure with non-constant "
                             "index is not supported.");
                auto literal = static_cast<const LiteralExpr *>(index)->value();
                auto i = luisa::holds_alternative<int>(literal) ?
                             static_cast<uint>(luisa::get<int>(literal)) :
                             luisa::get<uint>(literal);
                LUISA_ASSERT(i < type->members().size(),
                             "Index out of range.");
                type = type->members()[i];
                _scratch << ".m" << i;
                break;
            }
            case Type::Tag::BUFFER: {
                type = type->element();
                _scratch << ".ptr[";
                index->accept(*this);
                _scratch << "]";
                break;
            }
            default: LUISA_ERROR_WITH_LOCATION(
                "Invalid node type '{}' in access chain.",
                type->description());
        }
    }
    _scratch << ")";
}

void CUDACodegenAST::visit(const CastExpr *expr) {
    // A cast between vector types of the same lane count (and a scalar
    // broadcast into a vector) must go through the device-side
    // `lc_make_<T>(...)` conversion helpers: CUDA's builtin vector types
    // (float2, uint3, ...) have no converting constructors, so the generic
    // `static_cast<lc_float2>(lc_uint2)` form does not compile under NVRTC.
    // `lc_make_float2(lc_uint2)` performs the element-wise conversion.
    auto lane_count = [](const Type *type) noexcept -> uint32_t {
        if (type == nullptr) { return 0u; }
        if (type->is_vector()) { return type->dimension(); }
        return type->is_scalar() ? 1u : 0u;
    };
    if (expr->op() == CastOp::STATIC) {
        auto dst = expr->type();
        auto src = expr->expression()->type();
        auto dst_lanes = lane_count(dst);
        auto src_lanes = lane_count(src);
        if (dst_lanes != 0u && dst_lanes == src_lanes &&
            (dst->is_vector() || src->is_vector())) {
            _scratch << "lc_make_";
            _emit_type_name(dst, false, false);
            _scratch << "(";
            expr->expression()->accept(*this);
            _scratch << ")";
            return;
        }
    }
    switch (expr->op()) {
        case CastOp::STATIC:
            _scratch << "static_cast<";
            _emit_type_name(expr->type());
            _scratch << ">(";
            break;
        case CastOp::BITWISE:
            _scratch << "lc_bit_cast<";
            _emit_type_name(expr->type());
            _scratch << ">(";
            break;
        default: break;
    }
    expr->expression()->accept(*this);
    _scratch << ")";
}

void CUDACodegenAST::visit(const TypeIDExpr *expr) {
    _scratch << "static_cast<";
    _emit_type_name(expr->type());
    _scratch << ">(0ull)";
    // TODO: use type id
}

void CUDACodegenAST::visit(const StringIDExpr *expr) {
    _scratch << "static_cast<";
    _emit_type_name(expr->type());
    _scratch << luisa::format(">({})", _string_ids.at(expr->data()));
}

void CUDACodegenAST::visit(const BreakStmt *) {
    _scratch << "break;";
}

void CUDACodegenAST::visit(const ContinueStmt *) {
    _scratch << "continue;";
}

void CUDACodegenAST::visit(const ReturnStmt *stmt) {
    _scratch << "return";
    if (auto expr = stmt->expression(); expr != nullptr) {
        _scratch << " ";
        expr->accept(*this);
    }
    _scratch << ";";
}

void CUDACodegenAST::visit(const ScopeStmt *stmt) {
    _scratch << "{";
    _emit_statements(stmt->statements());
    _scratch << "}";
}

void CUDACodegenAST::visit(const IfStmt *stmt) {
    _scratch << "if (";
    stmt->condition()->accept(*this);
    _scratch << ") ";
    stmt->true_branch()->accept(*this);
    if (auto fb = stmt->false_branch(); fb != nullptr && !fb->statements().empty()) {
        _scratch << " else ";
        if (auto elif = ast_cast_to<IfStmt>(fb->statements().front());
            fb->statements().size() == 1u && elif != nullptr) {
            elif->accept(*this);
        } else {
            fb->accept(*this);
        }
    }
}

void CUDACodegenAST::visit(const LoopStmt *stmt) {
    _scratch << "for (;;) ";
    stmt->body()->accept(*this);
}

void CUDACodegenAST::visit(const ExprStmt *stmt) {
    stmt->expression()->accept(*this);
    _scratch << ";";
}

void CUDACodegenAST::visit(const SwitchStmt *stmt) {
    _scratch << "switch (";
    stmt->expression()->accept(*this);
    _scratch << ") ";
    stmt->body()->accept(*this);
}

void CUDACodegenAST::visit(const SwitchCaseStmt *stmt) {
    for (auto expression : stmt->expressions()) {
        _scratch << "case ";
        expression->accept(*this);
        _scratch << ": ";
    }
    stmt->body()->accept(*this);
    if (std::none_of(stmt->body()->statements().begin(),
                     stmt->body()->statements().end(),
                     [](const auto &s) noexcept { return s->tag() == Statement::Tag::BREAK; })) {
        _scratch << " break;";
    }
}

void CUDACodegenAST::visit(const SwitchDefaultStmt *stmt) {
    _scratch << "default: ";
    stmt->body()->accept(*this);
    if (std::none_of(stmt->body()->statements().begin(),
                     stmt->body()->statements().end(),
                     [](const auto &s) noexcept { return s->tag() == Statement::Tag::BREAK; })) {
        _scratch << " break;";
    }
}

void CUDACodegenAST::visit(const AssignStmt *stmt) {
    if (is_local_undefined_lifetime_seed(stmt)) { return; }
    stmt->lhs()->accept(*this);
    _scratch << " = ";
    stmt->rhs()->accept(*this);
    _scratch << ";";
}

void CUDACodegenAST::visit(const RayQueryStmt *stmt) {
    if (_fallback_rtx) {
        // `emit()` already rejects a function that uses ray queries; this is the
        // belt-and-braces guard so that no path can lower one into a fallback
        // shader.
        LUISA_ERROR_WITH_LOCATION(
            "Ray queries are not supported by the CUDA software ray-tracing "
            "fallback (DeviceConfigExt::use_fallback_rtx()).");
    }
    _ray_query_lowering->lower(stmt);
}

void CUDACodegenAST::visit(const SuspendStmt *) {
}

void CUDACodegenAST::visit(const AutoDiffStmt *stmt) {
    stmt->body()->accept(*this);
}

void CUDACodegenAST::emit(Function f, luisa::string_view device_lib, luisa::string_view native_include,
                          luisa::string_view entry_name) {
    _entry_name = !entry_name.empty() ?
                      luisa::string{entry_name} :
                      make_cuda_kernel_entry_name(f.hash(), f.name());
    _requires_printing = f.requires_printing();
    // In fallback mode the kernel is an ordinary CUDA kernel that calls into the
    // software traversal (`cuda_device_fallback_rtx.h`): no OptiX header, no
    // `__raygen__main`.  The operations the fallback does not implement are
    // rejected here, before a single line is emitted, so a fallback kernel can
    // never silently call into a missing (or wrong) symbol.
    _requires_optix = f.requires_raytracing() && !_fallback_rtx;

    // OptiX executes ray generation programs under a MIMD model where a
    // thread may migrate lanes or warps between instructions (OptiX
    // Programming Guide, programming model), so shared memory and
    // block-wide barriers are not allowed in the input PTX. Reject such
    // kernels here instead of letting the OptiX PTX front end fail with an
    // unrelated 'Invalid PTX input' diagnostic.
    if (_requires_optix) {
        if (!f.shared_variables().empty() ||
            f.propagated_builtin_callables().test(CallOp::SYNCHRONIZE_BLOCK)) {
            LUISA_ERROR_WITH_LOCATION(
                "CUDA ray tracing uses OptiX, whose MIMD programming model "
                "forbids shared memory and block-wide barriers. Kernel '{}' "
                "declares {} shared variable(s) and {}. A coroutine scheduler "
                "that cooperates through shared memory (e.g. "
                "coro::PersistentThreadsCoroScheduler) therefore cannot run a "
                "ray-tracing coroutine on CUDA; use "
                "coro::StateMachineCoroScheduler or "
                "coro::WavefrontCoroScheduler instead.",
                f.name().empty() ? luisa::string_view{"<unnamed>"} : f.name(),
                f.shared_variables().size(),
                f.propagated_builtin_callables().test(CallOp::SYNCHRONIZE_BLOCK) ?
                    "a block-wide barrier" : "no block-wide barrier");
        }
    }
    if (_fallback_rtx && f.requires_raytracing()) {
        auto ops = f.propagated_builtin_callables();
        auto unsupported = [&](auto op) noexcept { return ops.test(op); };
        if (unsupported(CallOp::RAY_TRACING_QUERY_ALL) ||
            unsupported(CallOp::RAY_TRACING_QUERY_ANY) ||
            unsupported(CallOp::RAY_TRACING_QUERY_ALL_MOTION_BLUR) ||
            unsupported(CallOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR) ||
            ops.uses_ray_query()) {
            LUISA_ERROR_WITH_LOCATION(
                "Ray queries are not supported by the CUDA software ray-tracing "
                "fallback (DeviceConfigExt::use_fallback_rtx()).  Use "
                "Accel::intersect() / Accel::intersect_any(), or disable the fallback.");
        }
        if (unsupported(CallOp::RAY_TRACING_TRACE_CLOSEST_MOTION_BLUR) ||
            unsupported(CallOp::RAY_TRACING_TRACE_ANY_MOTION_BLUR) ||
            unsupported(CallOp::RAY_TRACING_INSTANCE_MOTION_MATRIX) ||
            unsupported(CallOp::RAY_TRACING_INSTANCE_MOTION_SRT) ||
            unsupported(CallOp::RAY_TRACING_SET_INSTANCE_MOTION_MATRIX) ||
            unsupported(CallOp::RAY_TRACING_SET_INSTANCE_MOTION_SRT)) {
            LUISA_ERROR_WITH_LOCATION(
                "Motion blur is not supported by the CUDA software ray-tracing "
                "fallback (DeviceConfigExt::use_fallback_rtx()).");
        }
        if (f.required_curve_bases().any()) {
            LUISA_ERROR_WITH_LOCATION(
                "Curves are not supported by the CUDA software ray-tracing "
                "fallback (DeviceConfigExt::use_fallback_rtx()).");
        }
        if (f.use_cooperative_operations() || ops.uses_cooperative()) {
            LUISA_ERROR_WITH_LOCATION(
                "Cooperative vectors are not supported by the CUDA software "
                "ray-tracing fallback (DeviceConfigExt::use_fallback_rtx()).");
        }
    }

    if (_requires_optix) {
        _scratch << "#define LUISA_ENABLE_OPTIX\n";
        if (f.required_curve_bases().any()) {
            _scratch << "#define LUISA_ENABLE_OPTIX_CURVE\n";
        }
        if (f.propagated_builtin_callables().test(CallOp::RAY_TRACING_TRACE_CLOSEST)) {
            _scratch << "#define LUISA_ENABLE_OPTIX_TRACE_CLOSEST\n";
        }
        if (f.propagated_builtin_callables().test(CallOp::RAY_TRACING_TRACE_ANY)) {
            _scratch << "#define LUISA_ENABLE_OPTIX_TRACE_ANY\n";
        }
        if (f.propagated_builtin_callables().test(CallOp::RAY_TRACING_QUERY_ALL) ||
            f.propagated_builtin_callables().test(CallOp::RAY_TRACING_QUERY_ANY) ||
            f.propagated_builtin_callables().test(CallOp::RAY_TRACING_QUERY_ALL_MOTION_BLUR) ||
            f.propagated_builtin_callables().test(CallOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR)) {
            _scratch << "#define LUISA_ENABLE_OPTIX_RAY_QUERY\n";
            _ray_query_lowering->preprocess(f);
        }
        if (f.use_cooperative_operations() || f.propagated_builtin_callables().uses_cooperative()) {
            _scratch << "@define OPTIX_INCLUDE_COOPERATIVE_VECTOR\n";
        }
    }
    _scratch << "#define LC_BLOCK_SIZE lc_make_uint3("
             << f.block_size().x << ", "
             << f.block_size().y << ", "
             << f.block_size().z << ")\n"
             << "\n/* built-in device library begin */\n"
             << device_lib
             << "\n/* built-in device library end */\n\n";

    _emit_type_decl(f);

    if (!native_include.empty()) {
        _scratch << "\n/* native include begin */\n\n"
                 << native_include
                 << "\n/* native include end */\n\n";
    }

    _emit_string_ids(f);
    _emit_function(f);
}

void CUDACodegenAST::_emit_function(Function f) noexcept {

    if (auto iter = std::find_if(
            _generated_functions.cbegin(),
            _generated_functions.cend(),
            [&](auto &&other) noexcept { return other == f.hash(); });
        iter != _generated_functions.cend()) { return; }
    _generated_functions.emplace_back(f.hash());

    // ray tracing kernels use __constant__ args
    // note: this must go before any other
    if (f.tag() == Function::Tag::KERNEL) {
        _scratch << "struct alignas(16) Params {";
        for (auto arg : f.arguments()) {
            _scratch << "\n  alignas(16) ";
            _emit_variable_decl(f, arg, !arg.type()->is_buffer());
            _scratch << "{};";
        }
        if (_requires_printing) {
            _scratch << "\n  alignas(16) LCPrintBuffer print_buffer{};";
        }
        _scratch << "\n  alignas(16) lc_uint4 ls_kid;";
        _scratch << "\n};\n\n";
        if (_requires_optix) {
            _scratch << "extern \"C\" __constant__ Params params;\n\n";
        }
    }

    // process dependent callables in deterministic order so the generated
    // source and its cache key are identical across runs
    luisa::vector<Function> sorted_callables;
    sorted_callables.reserve(f.custom_callables().size());
    for (auto &&callable : f.custom_callables()) {
        sorted_callables.emplace_back(callable->function());
    }
    luisa::sort(sorted_callables.begin(), sorted_callables.end(), [](auto a, auto b) noexcept {
        return a.hash() < b.hash();
    });
    for (auto callable : sorted_callables) {
        _emit_function(callable);
    }

    _indent = 0u;
    _function = f;

    // constants
    if (!f.constants().empty()) {
        for (auto c : f.constants()) { _emit_constant(c); }
        _scratch << "\n";
    }

    // detect if there is a RayQueryStmt
    auto has_ray_query = false;
    traverse_expressions<false>(
        f.body(),
        [](auto) noexcept {},
        [&](auto stmt) noexcept {
            if (stmt->tag() == Statement::Tag::RAY_QUERY) {
                has_ray_query = true;
            }
        },
        [](auto) noexcept {});

    // outline ray query functions
    if (has_ray_query) { _ray_query_lowering->outline(f); }

    // signature
    if (f.tag() == Function::Tag::KERNEL) {
        _scratch << "extern \"C\" __global__ void ";
        if (_requires_optix) {
            _scratch << "__raygen__main";
        } else {
            _scratch << luisa::string_view{_entry_name};
        }
    } else if (f.tag() == Function::Tag::CALLABLE) {
        _scratch << "__forceinline__ __device__ ";
        if (f.return_type() != nullptr) {
            _emit_type_name(f.return_type());
        } else {
            _scratch << "void";
        }
        _scratch << " custom_" << hash_to_string(f.hash());
    } else [[unlikely]] {
        LUISA_ERROR_WITH_LOCATION("Invalid function type.");
    }
    _scratch << "(";
    if (f.tag() == Function::Tag::KERNEL) {
        if (!_requires_optix) {
            _scratch << "const Params params";
        }
        _scratch << ") {";
        // Programmatic dependent launch (see cuda_pdl_launch.h): a wait at the very
        // top of the entry is what makes an early launch correct for *any*
        // predecessor, so the host can relax every kernel->kernel launch without
        // analysing dependencies. It comes before the argument bindings so that no
        // load of the predecessor's data can be hoisted above it -
        // `lc_cuda_grid_dependency_synchronize` is `asm volatile ... ::: "memory"`
        // (cuda_builtin/cuda_device_graph.h). Never for the OptiX raygen entry:
        // that module is not launched through CUDAShaderNative and its metadata
        // must keep reporting the truth.
        if (_pdl_prologue && !_requires_optix) {
            _scratch << "\n  lc_cuda_grid_dependency_synchronize();";
        }
        for (auto arg : f.arguments()) {
            _scratch << "\n  ";
            if (auto usage = f.variable_usage(arg.uid());
                usage == Usage::WRITE || usage == Usage::READ_WRITE) {
                _scratch << "auto ";
            } else {
                _scratch << "const auto &";
            }
            _emit_variable_name(arg);
            _scratch << " = params.";
            _emit_variable_name(arg);
            _scratch << ";";
        }
        if (!_requires_optix && _requires_printing) {
            _scratch << "\n  const auto &print_buffer = params.print_buffer;";
        }
        for (auto i = 0u; i < f.bound_arguments().size(); i++) {
            auto binding = f.bound_arguments()[i];
            if (auto b = luisa::get_if<Function::TextureBinding>(&binding)) {
                const auto storage = reinterpret_cast<const CUDATexture *>(b->handle)->encoded_storage(b->level);
                // inform the compiler of the underlying storage
                _scratch << "\n  lc_assume(";
                _emit_variable_name(f.arguments()[i]);
                _scratch << ".surface.storage == " << storage << ");";
            }
        }
    } else {
        auto any_arg = false;
        for (auto arg : f.arguments()) {
            _scratch << "\n    ";
            _emit_variable_decl(f, arg, false);
            _scratch << ",";
            any_arg = true;
        }
        // we have to pass the print buffer to all callables
        if (!_requires_optix && _requires_printing) {
            _scratch << "\n    LCPrintBuffer print_buffer,";
            any_arg = true;
        }
        if (any_arg) { _scratch.pop_back(); }
        _scratch << ") noexcept {";
    }
    // emit built-in variables
    if (f.tag() == Function::Tag::KERNEL) {
        _emit_builtin_variables();
        if (!_requires_optix) {
            _scratch << "\n  if (lc_any(did >= ls)) { return; }";
        }
    }
    _indent = 1;
    _emit_variable_declarations(f);
    _indent = 0;
    _emit_statements(f.body()->statements());
    _scratch << "}\n\n";

    if (_allow_indirect_dispatch) {
        // generate meta-function that launches the kernel with dynamic parallelism
        if (f.tag() == Function::Tag::KERNEL && !_requires_optix) {
            _scratch << "extern \"C\" __global__ void kernel_launcher(Params params, const LCIndirectBuffer indirect) {\n"
                     << "  auto i = blockIdx.x * blockDim.x + threadIdx.x;\n"
                     << "  auto n = min(indirect.header()->size, indirect.capacity - indirect.offset);\n"
                     << "  if (i < n) {\n"
                     << "    auto args = params;\n"
                     << "    auto d = indirect.dispatches()[i + indirect.offset];\n"
                     << "    args.ls_kid = d.dispatch_size_and_kernel_id;\n"
                     << "    auto block_size = lc_block_size();\n"
                     << "#ifdef LUISA_DEBUG\n"
                     << "    lc_assert(lc_all(block_size == d.block_size));\n"
                     << "#endif\n"
                     << "    auto dispatch_size = lc_make_uint3(d.dispatch_size_and_kernel_id);\n"
                     << "    if (lc_all(dispatch_size > 0u)) {\n"
                     << "      auto block_count = (dispatch_size + block_size - 1u) / block_size;\n"
                     << "      auto nb = dim3(block_count.x, block_count.y, block_count.z);\n"
                     << "      auto bs = dim3(block_size.x, block_size.y, block_size.z);\n"
                     << " " << luisa::string_view{_entry_name} << "<<<nb, bs>>>(args);\n"
                     << "    }\n"
                     << "  }\n"
                     << "}\n\n";
        }
    }
}

void CUDACodegenAST::_emit_builtin_variables() noexcept {
    _scratch
        // block size
        << "\n  constexpr auto bs = lc_block_size();"
        // launch size
        << "\n  const auto ls = lc_dispatch_size();"
        // dispatch id
        << "\n  const auto did = lc_dispatch_id();"
        // thread id
        << "\n  const auto tid = lc_thread_id();"
        // block id
        << "\n  const auto bid = lc_block_id();"
        // kernel id
        << "\n  const auto kid = lc_kernel_id();"
        // warp size
        << "\n  const auto ws = lc_warp_size();"
        // warp lane id
        << "\n  const auto lid = lc_warp_lane_id();"
        // subgroup count
        << "\n  const auto sgc = (lc_block_size().x * lc_block_size().y * lc_block_size().z + 31u) / 32u;"
        // subgroup id
        << "\n  const auto sgi = ((lc_thread_id().z * lc_block_size().y + lc_thread_id().y) * lc_block_size().x + lc_thread_id().x) / 32u;"
        // lane masks
        << "\n  const auto lme = lc_warp_lane_mask_eq();"
        << "\n  const auto lmge = lc_warp_lane_mask_ge();"
        << "\n  const auto lmgt = lc_warp_lane_mask_gt();"
        << "\n  const auto lmle = lc_warp_lane_mask_le();"
        << "\n  const auto lmlt = lc_warp_lane_mask_lt();";
}

void CUDACodegenAST::_emit_variable_name(Variable v) noexcept {
    switch (v.tag()) {
        case Variable::Tag::LOCAL: _scratch << "v" << v.uid(); break;
        case Variable::Tag::SHARED: _scratch << "s" << v.uid(); break;
        case Variable::Tag::REFERENCE: _scratch << "r" << v.uid(); break;
        case Variable::Tag::BUFFER: _scratch << "b" << v.uid(); break;
        case Variable::Tag::TEXTURE: _scratch << "i" << v.uid(); break;
        case Variable::Tag::BINDLESS_ARRAY: _scratch << "h" << v.uid(); break;
        case Variable::Tag::ACCEL: _scratch << "a" << v.uid(); break;
        case Variable::Tag::THREAD_ID: _scratch << "tid"; break;
        case Variable::Tag::BLOCK_ID: _scratch << "bid"; break;
        case Variable::Tag::DISPATCH_ID: _scratch << "did"; break;
        case Variable::Tag::DISPATCH_SIZE: _scratch << "ls"; break;
        case Variable::Tag::KERNEL_ID: _scratch << "kid"; break;
        case Variable::Tag::WARP_LANE_COUNT: _scratch << "ws"; break;
        case Variable::Tag::WARP_LANE_ID: _scratch << "lid"; break;
        case Variable::Tag::SUBGROUP_COUNT: _scratch << "sgc"; break;
        case Variable::Tag::SUBGROUP_ID: _scratch << "sgi"; break;
        case Variable::Tag::WARP_LANE_MASK_EQ: _scratch << "lme"; break;
        case Variable::Tag::WARP_LANE_MASK_GE: _scratch << "lmge"; break;
        case Variable::Tag::WARP_LANE_MASK_GT: _scratch << "lmgt"; break;
        case Variable::Tag::WARP_LANE_MASK_LE: _scratch << "lmle"; break;
        case Variable::Tag::WARP_LANE_MASK_LT: _scratch << "lmlt"; break;
        default: LUISA_ERROR_WITH_LOCATION("Not implemented.");
    }
}

static void collect_types_in_function(Function f,
                                      luisa::unordered_set<const Type *> &types,
                                      luisa::unordered_set<Function> &visited) noexcept {

    // already visited
    if (!visited.emplace(f).second) { return; }

    // types from variables
    auto add = [&](auto &&self, auto t) noexcept -> void {
        if (t != nullptr && types.emplace(t).second) {
            if (t->is_array() || t->is_buffer()) {
                self(self, t->element());
            } else if (t->is_structure()) {
                for (auto m : t->members()) {
                    self(self, m);
                }
            }
        }
    };
    for (auto &&a : f.arguments()) { add(add, a.type()); }
    for (auto &&l : f.local_variables()) { add(add, l.type()); }
    traverse_expressions<true>(
        f.body(),
        [&add](auto expr) noexcept {
            if (auto type = expr->type()) {
                add(add, type);
            }
        },
        [](auto) noexcept {},
        [](auto) noexcept {});
    add(add, f.return_type());

    // types from called callables
    for (auto &&c : f.custom_callables()) {
        collect_types_in_function(
            Function{c.get()}, types, visited);
    }
}

void CUDACodegenAST::_emit_type_decl(Function kernel) noexcept {

    // collect used types in the kernel
    luisa::unordered_set<const Type *> types;
    luisa::unordered_set<Function> visited;
    collect_types_in_function(kernel, types, visited);

    // sort types by name so the generated
    // source is identical across runs
    luisa::vector<const Type *> sorted;
    sorted.reserve(types.size());
    std::copy(types.cbegin(), types.cend(),
              std::back_inserter(sorted));
    luisa::sort(sorted.begin(), sorted.end(), [](auto a, auto b) noexcept {
        return a->hash() < b->hash();
    });

    // process types in topological order
    types.clear();
    auto emit = [&](auto &&self, auto type) noexcept -> void {
        if (type == Type::of<void>()) { return; }
        if (types.emplace(type).second) {
            if (type->is_array() || type->is_buffer()) {
                self(self, type->element());
            } else if (type->is_structure()) {
                for (auto m : type->members()) {
                    self(self, m);
                }
            }
            this->visit(type);
        }
    };
    for (auto t : sorted) { emit(emit, t); }

    // collect print args
    visited.clear();
    auto collect_print_args = [this, &visited](auto &&self, Function f) noexcept {
        if (!visited.emplace(f).second) { return; }
        for (auto &&c : f.custom_callables()) {
            self(self, Function{c.get()});
        }
        traverse_expressions<false>(
            f.body(),
            [](auto) noexcept {},
            [this](auto stmt) noexcept {
                if (stmt->tag() == Statement::Tag::PRINT) {
                    auto p = static_cast<const PrintStmt *>(stmt);
                    luisa::vector<const Type *> args;
                    args.reserve(p->arguments().size() + 2u);
                    args.emplace_back(Type::of<uint>());// arg size
                    args.emplace_back(Type::of<uint>());// fmt id
                    for (auto arg : p->arguments()) {
                        args.emplace_back(arg->type());
                    }
                    auto s = Type::structure(args);
                    this->_print_stmt_types.emplace(p, s);
                }
            },
            [](auto) noexcept {});
    };
    collect_print_args(collect_print_args, kernel);

    // sort print args by name so the generated
    // source is identical across runs
    sorted.clear();
    sorted.reserve(_print_stmt_types.size());
    for (auto [_, s] : _print_stmt_types) { sorted.emplace_back(s); }
    luisa::sort(sorted.begin(), sorted.end(), [](auto a, auto b) noexcept {
        return a->hash() < b->hash();
    });
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());

    // generate print args
    for (auto t : sorted) {
        _scratch << "struct LCPrintArgs_" << hash_to_string(t->hash()) << " {\n";
        for (auto i = 0u; i < t->members().size(); i++) {
            _scratch << "  ";
            _emit_type_name(t->members()[i]);
            _scratch << " m" << i << ";\n";
        }
        _scratch << "};\n\n";
    }
}

void CUDACodegenAST::visit(const Type *type) noexcept {
    if (type->is_structure() &&
        type != _ray_type &&
        type != _triangle_hit_type &&
        type != _procedural_hit_type &&
        type != _committed_hit_type &&
        type != _ray_query_all_type &&
        type != _ray_query_any_type &&
        type != _motion_srt_type) {

        auto emit_decl = [type, this](bool hack_float_to_int) noexcept {
            _scratch << "struct alignas(" << type->alignment() << ") ";
            _emit_type_name(type, hack_float_to_int);
            _scratch << " {\n";
            for (auto i = 0u; i < type->members().size(); i++) {
                _scratch << "  ";
                _emit_type_name(type->members()[i], hack_float_to_int);
                _scratch << " m" << i << "{};\n";
            }
            _scratch << "};\n\n";
        };
        emit_decl(false);
        emit_decl(true);
    }
    if (type->is_structure()) {
        // lc_zero and lc_one
        auto lc_make_value = [&](luisa::string_view name) noexcept {
            _scratch << "template<> __device__ inline auto " << name << "<";
            _emit_type_name(type);
            _scratch << ">() noexcept {\n"
                     << "  return ";
            _emit_type_name(type);
            _scratch << "{\n";
            for (auto i = 0u; i < type->members().size(); i++) {
                _scratch << "    " << name << "<";
                _emit_type_name(type->members()[i]);
                _scratch << ">(),\n";
            }
            _scratch << "  };\n"
                     << "}\n\n";
        };
        lc_make_value("lc_zero");
        lc_make_value("lc_one");
        // lc_accumulate_grad
        _scratch << "__device__ inline void lc_accumulate_grad(";
        _emit_type_name(type);
        _scratch << " *dst, ";
        _emit_type_name(type);
        _scratch << " grad) noexcept {\n";
        for (auto i = 0u; i < type->members().size(); i++) {
            _scratch << "  lc_accumulate_grad(&dst->m" << i << ", grad.m" << i << ");\n";
        }
        _scratch << "}\n\n";
    }
}

void CUDACodegenAST::_emit_type_name(const Type *type, bool hack_float_to_int,
                                     bool with_prefix) noexcept {
    // CUDA's builtin vector types have no converting constructors, so the
    // derived-name form (`with_prefix == false`) lets a caller emit
    // "lc_make_" + "float2" instead of the unusable `static_cast<lc_float2>`.
    auto scalar_name = [this, with_prefix](const char *name) noexcept {
        if (with_prefix) { _scratch << "lc_"; }
        _scratch << name;
    };
    if (type == nullptr) {
        _scratch << "void";
        return;
    }
    switch (type->tag()) {
        case Type::Tag::BOOL: scalar_name("bool"); break;
        case Type::Tag::FLOAT16: scalar_name(hack_float_to_int ? "ushort" : "half"); break;
        case Type::Tag::BFLOAT16: scalar_name(hack_float_to_int ? "ushort" : "bfloat16"); break;
        case Type::Tag::FLOAT32: scalar_name(hack_float_to_int ? "uint" : "float"); break;
        case Type::Tag::FLOAT64: scalar_name(hack_float_to_int ? "ulong" : "double"); break;
        case Type::Tag::INT8: scalar_name("byte"); break;
        case Type::Tag::UINT8: scalar_name("ubyte"); break;
        // FP8 / I4 / FP4 have no CUDA scalar type.  Placeholder: map to
        // byte storage so the type switch is exhaustive.  Standalone
        // sub-byte typed buffers are not yet exercised on CUDA.
        case Type::Tag::FLOAT8_E4M3:
        case Type::Tag::FLOAT8_E5M2:
        case Type::Tag::FP4_E2M1: scalar_name("ubyte"); break;
        case Type::Tag::INT4: scalar_name("byte"); break;
        case Type::Tag::INT16: scalar_name("short"); break;
        case Type::Tag::UINT16: scalar_name("ushort"); break;
        case Type::Tag::INT32: scalar_name("int"); break;
        case Type::Tag::COOPERATIVE_MATRIX_REF:
        case Type::Tag::COOPERATIVE_VECTOR_REF:
        case Type::Tag::UINT32: scalar_name("uint"); break;
        case Type::Tag::INT64: scalar_name("long"); break;
        case Type::Tag::UINT64: scalar_name("ulong"); break;
        case Type::Tag::VECTOR:
            _emit_type_name(type->element(), hack_float_to_int, with_prefix);
            _scratch << type->dimension();
            break;
        case Type::Tag::MATRIX:
            if (hack_float_to_int) {
                _scratch << "lc_array<lc_uint"
                         << type->dimension()
                         << ", "
                         << type->dimension()
                         << ">";
            } else {
                _scratch << "lc_float"
                         << type->dimension()
                         << "x"
                         << type->dimension();
            }
            break;
        case Type::Tag::ARRAY:
            _scratch << "lc_array<";
            _emit_type_name(type->element(), hack_float_to_int, with_prefix);
            _scratch << ", ";
            _scratch << type->dimension() << ">";
            break;
        case Type::Tag::COOPERATIVE_VECTOR:
            _scratch << "OptixCoopVec<";
            _emit_type_name(type->element(), hack_float_to_int, with_prefix);
            _scratch << ", ";
            _scratch << type->dimension() << ">";
            break;
        case Type::Tag::STRUCTURE: {
            if (type == _ray_type) {
                _scratch << "LCRay";
            } else if (type == _triangle_hit_type) {
                _scratch << "LCTriangleHit";
            } else if (type == _procedural_hit_type) {
                _scratch << "LCProceduralHit";
            } else if (type == _committed_hit_type) {
                _scratch << "LCCommittedHit";
            } else if (type == _motion_srt_type) {
                _scratch << "LCMotionSRT";
            } else {
                _scratch << "S" << hash_to_string(type->hash());
                if (hack_float_to_int) { _scratch << "_int"; }
            }
            break;
        }
        case Type::Tag::CUSTOM: {
            if (type == _ray_query_all_type) {
                _scratch << "LCRayQueryAll";
            } else if (type == _ray_query_any_type) {
                _scratch << "LCRayQueryAny";
            } else if (type == _indirect_buffer_type) {
                _scratch << "LCIndirectBuffer";
            } else {
                LUISA_ERROR_WITH_LOCATION(
                    "Unsupported custom type: {}.",
                    type->description());
            }
            break;
        }
        default: break;
    }
}

void CUDACodegenAST::_emit_variable_decl(Function f, Variable v, bool force_const,
                                         bool resource_member) noexcept {
    auto usage = f.variable_usage(v.uid());
    auto readonly = usage == Usage::NONE || usage == Usage::READ;
    switch (v.tag()) {
        case Variable::Tag::SHARED: {
            LUISA_ASSERT(v.type()->is_array(),
                         "Shared variable must be an array.");
            _scratch << "__shared__ lc_aligned_storage<"
                     << v.type()->alignment() << ", "
                     << v.type()->size() << ">  _";
            _emit_variable_name(v);
            break;
        }
        case Variable::Tag::REFERENCE:
            if ((readonly || force_const) &&
                v.type() != _ray_query_all_type &&
                v.type() != _ray_query_any_type) {
                _scratch << "const ";
                _emit_type_name(v.type());
                _scratch << " &";
            } else {
                _emit_type_name(v.type());
                _scratch << " &";
            }
            _emit_variable_name(v);
            break;
        case Variable::Tag::BUFFER:
            if (v.type() == _indirect_buffer_type) {
                _scratch << "LCIndirectBuffer ";
            } else {
                _scratch << (resource_member ? "LCBuffer<" : "const LCBuffer<");
                if (readonly || force_const) { _scratch << "const "; }
                if (auto elem = v.type()->element()) {
                    _emit_type_name(elem);
                } else {// void type marks a buffer of bytes
                    _scratch << "lc_ubyte";
                }
                _scratch << "> ";
            }
            _emit_variable_name(v);
            break;
        case Variable::Tag::TEXTURE:
            _scratch << (resource_member ? "LCTexture" : "const LCTexture")
                     << v.type()->dimension()
                     << "D<";
            _emit_type_name(v.type()->element());
            _scratch << "> ";
            _emit_variable_name(v);
            break;
        case Variable::Tag::BINDLESS_ARRAY:
            _scratch << (resource_member ? "LCBindlessArray " : "const LCBindlessArray ");
            _emit_variable_name(v);
            break;
        case Variable::Tag::ACCEL:
            // Software ray tracing replaces the OptiX traversable handle with
            // the fallback's heap argument (cuda_builtin/
            // cuda_device_fallback_rtx.h), which carries the bindless heap the
            // traversal resolves its regions through.
            _scratch << (resource_member
                             ? (_fallback_rtx ? "LCFallbackAccel " : "LCAccel ")
                             : (_fallback_rtx ? "const LCFallbackAccel " : "const LCAccel "));
            _emit_variable_name(v);
            break;
        default:
            _emit_type_name(v.type());
            _scratch << " ";
            _emit_variable_name(v);
            break;
    }
}

void CUDACodegenAST::_emit_indent() noexcept {
    for (auto i = 0u; i < _indent; i++) { _scratch << "  "; }
}

void CUDACodegenAST::_emit_statements(luisa::span<const Statement *const> stmts) noexcept {
    _indent++;
    for (auto s : stmts) {
        _scratch << "\n";
        _emit_indent();
        s->accept(*this);
    }
    _indent--;
    if (!stmts.empty()) {
        _scratch << "\n";
        _emit_indent();
    }
}

// TODO: This would have trouble with infinities and NaNs
class CUDAConstantPrinter final : public ConstantDecoder {

private:
    CUDACodegenAST *_codegen;

public:
    explicit CUDAConstantPrinter(CUDACodegenAST *codegen) noexcept
        : _codegen{codegen} {}

protected:
    void _decode_bool(bool x) noexcept override { _codegen->_scratch << (x ? "true" : "false"); }
    void _decode_char(char x) noexcept override { _codegen->_scratch << luisa::format("lc_byte({})", static_cast<int>(x)); }
    void _decode_uchar(ubyte x) noexcept override { _codegen->_scratch << luisa::format("lc_ubyte({})", static_cast<uint>(x)); }
    void _decode_short(short x) noexcept override { _codegen->_scratch << luisa::format("lc_short({})", x); }
    void _decode_ushort(ushort x) noexcept override { _codegen->_scratch << luisa::format("lc_ushort({})", x); }
    void _decode_int(int x) noexcept override { _codegen->_scratch << luisa::format("lc_int({})", x); }
    void _decode_uint(uint x) noexcept override { _codegen->_scratch << luisa::format("lc_uint({})", x); }
    void _decode_long(slong x) noexcept override { _codegen->_scratch << luisa::format("lc_long({})", x); }
    void _decode_ulong(ulong x) noexcept override { _codegen->_scratch << luisa::format("lc_ulong({})", x); }
    void _decode_half(half x) noexcept override {
        _codegen->_scratch << luisa::format("lc_ushort({})", luisa::bit_cast<ushort>(x));
    }
    void _decode_bfloat16(bfloat16 x) noexcept override {
        _codegen->_scratch << luisa::format("lc_ushort({})", x.bits());
    }
    void _decode_float(float x) noexcept override {
        _codegen->_scratch << luisa::format("lc_uint({})", luisa::bit_cast<uint>(x));
    }
    void _decode_double(double x) noexcept override {
        _codegen->_scratch << luisa::format("lc_ulong({})", luisa::bit_cast<ulong>(x));
    }
    void _vector_separator(const Type *type, uint index) noexcept override {
        auto n = type->dimension();
        if (index == 0u) {
            _codegen->_emit_type_name(type, true);
            _codegen->_scratch << "{";
        } else if (index == n) {
            _codegen->_scratch << "}";
        } else {
            _codegen->_scratch << ", ";
        }
    }
    void _matrix_separator(const Type *type, uint index) noexcept override {
        auto n = type->dimension();
        if (index == 0u) {
            _codegen->_emit_type_name(type, true);
            _codegen->_scratch << "{";
        } else if (index == n) {
            _codegen->_scratch << "}";
        } else {
            _codegen->_scratch << ", ";
        }
    }
    void _struct_separator(const Type *type, uint index) noexcept override {
        auto n = type->members().size();
        if (index == 0u) {
            _codegen->_emit_type_name(type, true);
            _codegen->_scratch << "{";
        } else if (index == n) {
            _codegen->_scratch << "}";
        } else {
            _codegen->_scratch << ", ";
        }
    }
    void _array_separator(const Type *type, uint index) noexcept override {
        auto n = type->dimension();
        if (index == 0u) {
            _codegen->_emit_type_name(type, true);
            _codegen->_scratch << "{";
        } else if (index == n) {
            _codegen->_scratch << "}";
        } else {
            _codegen->_scratch << ", ";
        }
    }
};

void CUDACodegenAST::_emit_constant(Function::Constant c) noexcept {

    if (auto iter = std::find(_generated_constants.cbegin(),
                              _generated_constants.cend(), c.hash());
        iter != _generated_constants.cend()) { return; }
    _generated_constants.emplace_back(c.hash());
    _scratch << "__constant__ LC_CONSTANT auto c"
             << hash_to_string(c.hash())
             << " = ";
    CUDAConstantPrinter printer{this};
    c.decode(printer);
    _scratch << ";\n";
}

void CUDACodegenAST::_emit_string_ids(Function f) noexcept {

    auto collect_string_ids = [this, visited = luisa::unordered_set<Function>{}](
                                  auto &&self, Function f) mutable noexcept {
        if (!visited.emplace(f).second) { return; }
        traverse_expressions<true>(
            f.body(),
            [this, &self](const Expression *expr) noexcept {
                if (expr->tag() == Expression::Tag::CALL) {
                    auto call = static_cast<const CallExpr *>(expr);
                    if (call->is_custom()) {
                        auto custom = call->custom();
                        self(self, custom);
                    }
                } else if (expr->tag() == Expression::Tag::STRING_ID) {
                    auto s = static_cast<const StringIDExpr *>(expr);
                    auto n = static_cast<uint>(this->_string_ids.size());
                    this->_string_ids.try_emplace(s->data(), n);
                }
            },
            [](auto) noexcept {},
            [](auto) noexcept {});
    };

    collect_string_ids(collect_string_ids, f);

    if (!_string_ids.empty()) {
        luisa::vector<luisa::string_view> strings;
        strings.resize(_string_ids.size());
        auto total_size = static_cast<size_t>(0u);
        for (auto &&[s, i] : _string_ids) {
            LUISA_ASSERT(i < strings.size(), "String ID out of range.");
            strings[i] = s;
            total_size += s.size() + 1u /* trailing zero */;
        }

        // generate string offsets
        _scratch << "__constant__ LC_CONSTANT const lc_uint lc_string_offsets[] {\n  ";
        luisa::vector<char> string_data;
        string_data.resize(total_size);
        auto offset = static_cast<size_t>(0u);
        for (auto s : strings) {
            _scratch << offset << "u, ";
            std::memcpy(string_data.data() + offset, s.data(), s.size() + 1u);
            offset += s.size() + 1u;
        }
        _scratch << "\n};\n\n";

        // generate string data
        _scratch << "static const char lc_string_data[] {";
        for (auto i = 0u; i < string_data.size(); i++) {
            if (i % 32u == 0u) { _scratch << "\n  "; }
            _scratch << luisa::format("0x{:02x}, ", static_cast<int>(string_data[i]));
        }
        _scratch << "\n};\n\n";
    }
}

void CUDACodegenAST::visit(const ConstantExpr *expr) {
    _scratch << "(*reinterpret_cast<const ";
    _emit_type_name(expr->type());
    _scratch << " *>(&c" << hash_to_string(expr->data().hash()) << "))";
}

void CUDACodegenAST::visit(const ForStmt *stmt) {
    _scratch << "for (; ";
    stmt->condition()->accept(*this);
    _scratch << "; ";
    stmt->variable()->accept(*this);
    _scratch << " += ";
    stmt->step()->accept(*this);
    _scratch << ") ";
    stmt->body()->accept(*this);
}

void CUDACodegenAST::visit(const CommentStmt *stmt) {
    _scratch << "// ";
    for (auto c : stmt->comment()) {
        if (c == '\n') {
            _scratch << "\n";
            _emit_indent();
            _scratch << "// ";
        } else {
            char s[] = {c, '\0'};
            _scratch << s;
        }
    }
}

void CUDACodegenAST::_emit_variable_declarations(Function f) noexcept {
    for (auto v : f.shared_variables()) {
        if (_function.variable_usage(v.uid()) != Usage::NONE) {
            _scratch << "\n";
            _emit_indent();
            _emit_variable_decl(f, v, false);
            _scratch << ";\n";
            _emit_indent();
            _scratch << "auto &";
            _emit_variable_name(v);
            _scratch << " = *reinterpret_cast<";
            _emit_type_name(v.type());
            _scratch << " *>(&_";
            _emit_variable_name(v);
            _scratch << ");";
        }
    }
    auto grad_vars = detail::glob_variables_with_grad(f);
    for (auto v : f.local_variables()) {
        if (_function.variable_usage(v.uid()) != Usage::NONE) {
            _scratch << "\n";
            _emit_indent();
            _emit_variable_decl(f, v, false);
            _scratch << "{};";
        }
    }
    for (auto v : grad_vars) {
        _scratch << "\n";
        _emit_indent();
        _scratch << "LC_GRAD_SHADOW_VARIABLE(";
        _emit_variable_name(v);
        _scratch << ");";
    }
}

void CUDACodegenAST::visit(const PrintStmt *stmt) {
    //_scratch << "struct LCPrintArgs_" << hash_to_string(t->hash())
    auto iter = _print_stmt_types.find(stmt);
    LUISA_ASSERT(iter != _print_stmt_types.end(),
                 "Print statement type not found.");
    auto t = iter->second;
    auto fmt_id = [this, fmt = stmt->format(), t] {
        for (auto i = 0u; i < _print_formats.size(); i++) {
            if (auto &&[ff, tt] = _print_formats[i];
                ff == fmt && tt == t) { return i; }
        }
        auto index = static_cast<uint>(_print_formats.size());
        _print_formats.emplace_back(fmt, t);
        return index;
    }();
    _scratch << "lc_print_impl(LC_PRINT_BUFFER, LCPrintArgs_"
             << hash_to_string(t->hash())
             << "{" << t->size() << "u, " << fmt_id << "u";
    for (auto a : stmt->arguments()) {
        _scratch << ", ";
        a->accept(*this);
    }
    _scratch << "});";
}

void CUDACodegenAST::visit(const CpuCustomOpExpr *expr) {
    LUISA_ERROR_WITH_LOCATION(
        "CudaCodegen: CpuCustomOpExpr is not supported in CUDA backend.");
}

void CUDACodegenAST::visit(const GpuCustomOpExpr *expr) {
    LUISA_ERROR_WITH_LOCATION(
        "CudaCodegen: GpuCustomOpExpr is not supported in CUDA backend.");
}

CUDACodegenAST::CUDACodegenAST(StringScratch &scratch, bool allow_indirect,
                               bool fallback_rtx, bool pdl_prologue,
                               bool enable_fast_math) noexcept
    : _scratch{scratch},
      _ray_query_lowering{luisa::make_unique<RayQueryLowering>(this)},
      _allow_indirect_dispatch{allow_indirect},
      _fallback_rtx{fallback_rtx},
      _pdl_prologue{pdl_prologue},
      _enable_fast_math{enable_fast_math},

      _ray_type{Type::of<Ray>()},
      _triangle_hit_type{Type::of<TriangleHit>()},
      _procedural_hit_type{Type::of<ProceduralHit>()},
      _committed_hit_type{Type::of<CommittedHit>()},
      _ray_query_all_type{Type::of<RayQueryAll>()},
      _ray_query_any_type{Type::of<RayQueryAny>()},
      _indirect_buffer_type{Type::of<IndirectDispatchBuffer>()},
      _motion_srt_type{Type::of<MotionInstanceTransformSRT>()} {}

CUDACodegenAST::~CUDACodegenAST() noexcept = default;

bool CUDACodegenAST::requires_procedural_ray_query() const noexcept {
    return _ray_query_lowering->requires_procedural_ray_query();
}

uint32_t CUDACodegenAST::ray_query_payload_count() const noexcept {
    return _ray_query_lowering->ray_query_payload_count();
}

uint32_t CUDACodegenAST::ray_query_payload_rw_mask() const noexcept {
    return _ray_query_lowering->ray_query_payload_rw_mask();
}

}// namespace luisa::compute::cuda
