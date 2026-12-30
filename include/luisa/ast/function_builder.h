#pragma once

#include <luisa/core/stl/vector.h>
#include <luisa/core/spin_mutex.h>

#include <luisa/ast/statement.h>
#include <luisa/ast/function.h>
#include <luisa/ast/variable.h>
#include <luisa/ast/attribute.h>
#include <luisa/ast/expression.h>
#include <luisa/ast/constant_data.h>
#include <luisa/ast/subgroup_config.h>
#include <luisa/ast/type_registry.h>
#include <luisa/ast/external_function.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/optional.h>

// Runtime depends on AST but this file is header only.
#include <luisa/runtime/rhi/curve_basis.h>
#include <luisa/core/stl/memory.h>

namespace luisa {
class MemorySanitizer;
}// namespace luisa

namespace lc::validation {
class Device;
}// namespace lc::validation

namespace luisa::compute {
class Statement;
class Expression;
class CallableLibrary;
class CurveBasisSet;
}// namespace luisa::compute

namespace luisa::compute::xir {
class AST2XIRContext;
class XIR2ASTContext;
class FunctionDefinition;
}// namespace luisa::compute::xir

namespace luisa::compute::detail {

class FunctionDuplicator;
class FunctionDebugger;

/// Defined in function_builder_debugger.cpp: applies the debug generator to a
/// kernel when the LUISA_AST_DEBUG_KERNEL environment flag is set, and returns
/// the function unchanged otherwise (see define_kernel).
[[nodiscard]] LUISA_AST_API luisa::shared_ptr<const FunctionBuilder>
debug_function_if_enabled(luisa::shared_ptr<const FunctionBuilder> f) noexcept;

/**
 * @brief %Function builder.
 *
 * Build kernel or callable function
 */
class LUISA_AST_API FunctionBuilder : public luisa::enable_shared_from_this<FunctionBuilder> {

    friend ::luisa::MemorySanitizer;
    friend class luisa::compute::CallableLibrary;
    friend class lc::validation::Device;
    friend class FunctionDuplicator;
    friend class FunctionDebugger;
    friend class xir::AST2XIRContext;
    friend class xir::XIR2ASTContext;

public:
    /**
     * @brief RAII-style scope guard.
     * 
     * Push scope on construction, pop scope on destruction.
     */
    class ScopeGuard {

    private:
        FunctionBuilder *_builder;
        ScopeStmt *_scope;

    public:
        explicit ScopeGuard(FunctionBuilder *builder, ScopeStmt *scope) noexcept
            : _builder{builder}, _scope{scope} { _builder->push_scope(_scope); }
        ~ScopeGuard() noexcept { _builder->pop_scope(_scope); }
    };

    /**
     * @brief RAII-style function guard.
     *
     * Push function builder on construction, pop function builder on destruction.
     */
    class FunctionStackGuard {

    private:
        FunctionBuilder *_builder;

    public:
        explicit FunctionStackGuard(FunctionBuilder *builder) noexcept
            : _builder{builder} { push(builder); }
        ~FunctionStackGuard() noexcept { pop(_builder); }
    };

public:
    using Tag = Function::Tag;
    using Constant = Function::Constant;
    using Binding = Function::Binding;

private:
    ScopeStmt _body;
    luisa::optional<const Type *> _return_type;
    luisa::vector<luisa::unique_ptr<Expression>> _all_expressions;
    luisa::vector<luisa::unique_ptr<Statement>> _all_statements;
    luisa::unordered_map<luisa::string, Function::FunctionAttribute> _func_attributes;
    luisa::vector<ScopeStmt *> _scope_stack;
    luisa::vector<Variable> _builtin_variables;
    luisa::vector<Constant> _captured_constants;
    luisa::vector<Variable> _arguments;
    luisa::vector<Binding> _bound_arguments;
    luisa::unordered_map<
        const Expression * /* external */,
        const Expression * /* internal */>
        _captured_external_variables;
    luisa::unordered_map<
        Variable /* argument */,
        const Expression * /* captured */>
        _internalizer_arguments;
    luisa::vector<luisa::shared_ptr<const ExternalFunction>> _used_external_functions;
    FuncBuilderMap _used_custom_callables;
    luisa::vector<Variable> _local_variables;
    luisa::vector<Variable> _shared_variables;
    luisa::vector<Usage> _variable_usages;
    luisa::vector<std::pair<std::byte *, size_t /* alignment */>> _temporary_data;
    CallOpSet _direct_builtin_callables;
    CallOpSet _propagated_builtin_callables;
    uint64_t _hash;
    // Set only while building, before hashing/publication. Kept opaque here so
    // AST-only builds retain no link-time dependency on XIR.
public:
    class XIRCacheProvider {
    public:
        virtual ~XIRCacheProvider() noexcept = default;
        [[nodiscard]] virtual luisa::shared_ptr<const xir::FunctionDefinition>
        load(size_t index) const noexcept = 0;
    };

private:
    luisa::shared_ptr<const xir::FunctionDefinition> _xir_cache;
    luisa::shared_ptr<const XIRCacheProvider> _xir_cache_provider;
    size_t _xir_cache_provider_index{0u};
    uint64_t _xir_cache_hash{0u};
    // Launch dimensions belong exclusively to kernels. Keep the metadata
    // defined for non-kernel functions so reflection and hashing never read
    // indeterminate storage; DSL access is rejected at the API boundary.
    uint3 _block_size{};
    CurveBasisSet _required_curve_bases;
    Tag _tag;
    uint8_t _allowed_warp_size{255u};
    SubgroupConfig _subgroup_config{};
    CoroFeature _direct_coro_features{CoroFeature::NONE};
    CoroFeature _propagated_coro_features{CoroFeature::NONE};
    bool _hash_computed{false};
    bool _requires_atomic_float{false};
    bool _requires_printing{false};
    bool _requires_cpu_custom_op{false};
    bool _use_cooperative_operations{false};
    bool _requires_noinline{false};
    uint32_t _inline_outline_region_depth{0u};
    uint32_t _ray_query_callback_depth{0u};
    uint32_t _next_coro_suspend_token{1u};
    luisa::vector<const ScopeStmt *> _ray_query_callback_scopes;
    luisa::vector<SpawnStmt *> _active_spawn_stack;
    luisa::vector<const ScopeStmt *> _spawn_job_scopes;
    luisa::vector<const ScopeStmt *> _loop_body_scopes;
    luisa::vector<const ScopeStmt *> _switch_body_scopes;
    luisa::vector<uint32_t> _job_break_depth_stack;
    luisa::vector<uint32_t> _job_continue_depth_stack;
    // Codegen Comment
    mutable luisa::string _name;
    mutable luisa::vector<luisa::string> _variables_names;

protected:
    class SuspendExtensionRecorder;
    [[nodiscard]] static luisa::vector<FunctionBuilder *> &_function_stack() noexcept;
    [[nodiscard]] uint32_t _next_variable_uid() noexcept;
    [[nodiscard]] uint32_t _next_suspend_token() noexcept;
    [[nodiscard]] const Expression *_internalize(const Expression *expr) noexcept;
    void _mark_direct_coro_feature(CoroFeature feature) noexcept;
    [[nodiscard]] bool _is_ray_query_callback_scope(const ScopeStmt *s) const noexcept;
    void _append(const Statement *statement) noexcept;

    [[nodiscard]] const RefExpr *_builtin(Type const *type, Variable::Tag tag) noexcept;
    [[nodiscard]] const RefExpr *_ref(Variable v) noexcept;
    void _void_expr(const Expression *expr) noexcept;
    void _compute_hash() noexcept;

    template<typename Stmt, typename... Args>
    auto _create_and_append_statement(Args &&...args) noexcept {
        auto stmt = luisa::make_unique<Stmt>(std::forward<Args>(args)...);
        auto p = stmt.get();
        _all_statements.emplace_back(std::move(stmt));
        _append(p);
        return p;
    }

    template<typename Expr, typename... Args>
    [[nodiscard]] auto _create_expression(Args &&...args) noexcept {
        auto expr = luisa::make_unique<Expr>(std::forward<Args>(args)...);
        auto p = expr.get();
        _all_expressions.emplace_back(std::move(expr));
        return p;
    }

private:
    /**
     * @brief Create a function builder with given definition
     * 
     * @param tag function tag(KERNEL, CALLABLE)
     * @param def function definition
     * @return share pointer to function builder
     */
    template<typename Def>
    static auto _define(Function::Tag tag, Def &&def) {
        auto f = make_shared<FunctionBuilder>(tag);
        {
            FunctionStackGuard guard{f.get()};
            f->with(&f->_body, std::forward<Def>(def));
        }
        return luisa::const_pointer_cast<const FunctionBuilder>(f);
    }

    /// Duplicate the function if necessary, e.g., when some outlined functions leak local variables.
    [[nodiscard]] luisa::shared_ptr<const FunctionBuilder> _duplicate_if_necessary() const noexcept;

public:
    /**
     * @brief Construct a new %Function Builder object
     * 
     * @param tag type of function(Tag::KERNEL, Tag::CALLABLE)
     */
    explicit FunctionBuilder(Tag tag = Tag::CALLABLE) noexcept;
    FunctionBuilder(FunctionBuilder &&) noexcept = delete;
    FunctionBuilder(const FunctionBuilder &) noexcept = delete;
    FunctionBuilder &operator=(FunctionBuilder &&) noexcept = delete;
    FunctionBuilder &operator=(const FunctionBuilder &) noexcept = delete;
    ~FunctionBuilder() noexcept;

    /**
     * @brief Return current function builder on function stack.
     * 
     * If stack is empty, return nullptr
     *  
     * @return FunctionBuilder* 
     */
    [[nodiscard]] static FunctionBuilder *current() noexcept;
    [[nodiscard]] static FunctionBuilder *current_or_null() noexcept;
    [[nodiscard]] static luisa::span<const FunctionBuilder *const> stack() noexcept;

    [[nodiscard]] auto hash_computed() const noexcept { return _hash_computed; }
    // interfaces for class Function
    /// Return a span of builtin variables.
    [[nodiscard]] auto builtin_variables() const noexcept { return luisa::span{_builtin_variables}; }
    /// Return a span of local variables.
    [[nodiscard]] auto local_variables() const noexcept { return luisa::span{_local_variables}; }
    /// Return a span of shared variables.
    [[nodiscard]] auto shared_variables() const noexcept { return luisa::span{_shared_variables}; }
    /// Return a span of constants.
    [[nodiscard]] auto constants() const noexcept { return luisa::span{_captured_constants}; }
    /// Return a span of arguments.
    [[nodiscard]] auto arguments() const noexcept { return luisa::span{_arguments}; }
    /// Return a span of argument bindings.
    [[nodiscard]] auto bound_arguments() const noexcept { return luisa::span{_bound_arguments}; }
    /// Return whether an argument is an internalized capture of an outer
    /// expression.  This is needed by AST transforms that reconstruct custom
    /// callable calls without passing capture slots twice.
    [[nodiscard]] bool has_internalizer_argument(Variable argument) const noexcept {
        return _internalizer_arguments.contains(argument);
    }
    /// Return a span of unbound arguments.
    [[nodiscard]] auto unbound_arguments() const noexcept { return luisa::span{_arguments}.subspan(_bound_arguments.size()); }
    /// Return a span of custom callables.
    [[nodiscard]] auto const &custom_callables() const noexcept { return _used_custom_callables; }
    /// Return a span of external callables.
    [[nodiscard]] auto external_callables() const noexcept { return luisa::span{_used_external_functions}; }
    /// Return a CallOpSet of builtin callables that are directly called.
    [[nodiscard]] auto direct_builtin_callables() const noexcept { return _direct_builtin_callables; }
    /// Return a CallOpSet of builtin callables that are directly called.
    [[nodiscard]] auto propagated_builtin_callables() const noexcept { return _propagated_builtin_callables; }
    /// Return required curve bases.
    [[nodiscard]] auto required_curve_bases() const noexcept { return _required_curve_bases; }
    /// Return tag(KERNEL, CALLABLE).
    [[nodiscard]] auto tag() const noexcept { return _tag; }
    /// Return coroutine features used directly by this function.
    [[nodiscard]] auto direct_coro_features() const noexcept { return _direct_coro_features; }
    /// Return coroutine features used directly or transitively by this function.
    [[nodiscard]] auto propagated_coro_features() const noexcept { return _propagated_coro_features; }
    /// Return whether this function or any transitive callee uses coroutine features.
    [[nodiscard]] bool has_coro_features() const noexcept { return _propagated_coro_features != CoroFeature::NONE; }
    /// Return pointer to body.
    /// Inferred in O(1) from this definition and its statically bound callees.
    [[nodiscard]] bool may_suspend() const noexcept { return has_coro_feature(_propagated_coro_features, CoroFeature::SUSPEND); }
    /// Inferred in O(1) from this definition and its statically bound callees.
    [[nodiscard]] bool may_spawn() const noexcept { return has_coro_feature(_propagated_coro_features, CoroFeature::SPAWN); }

    [[nodiscard]] auto body() noexcept { return &_body; }
    /// Return const pointer to body.
    [[nodiscard]] auto body() const noexcept { return &_body; }
    /// Return pointer to the active lexical scope being constructed.
    [[nodiscard]] ScopeStmt *current_scope() noexcept {
        return _scope_stack.empty() ? &_body : _scope_stack.back();
    }
    /// Return const pointer to the active lexical scope being constructed.
    [[nodiscard]] const ScopeStmt *current_scope() const noexcept {
        return _scope_stack.empty() ? &_body : _scope_stack.back();
    }
    /// Return const pointer to return type.
    [[nodiscard]] auto return_type() const noexcept { return _return_type.value_or(nullptr); }
    /// Return variable usage of given uid.
    [[nodiscard]] auto variable_usage(uint uid) const noexcept { return _variable_usages[uid]; }
    /// Return block size in uint3.
    [[nodiscard]] auto block_size() const noexcept { return _block_size; }
    /// Return name.
    [[nodiscard]] auto name() const noexcept { return luisa::string_view{_name}; }
    /// Return a name suitable for debugging
    [[nodiscard]] luisa::string debug_name() const noexcept;
    /// Return hash.
    [[nodiscard]] uint64_t hash() const noexcept;
    [[nodiscard]] luisa::shared_ptr<const xir::FunctionDefinition>
    resolve_xir_cache() const noexcept {
        if (_xir_cache != nullptr) { return _xir_cache; }
        if (_xir_cache_provider != nullptr) {
            return _xir_cache_provider->load(_xir_cache_provider_index);
        }
        return nullptr;
    }
    [[nodiscard]] bool has_xir_cache() const noexcept {
        return _xir_cache != nullptr || _xir_cache_provider != nullptr;
    }
    [[nodiscard]] uint64_t xir_cache_hash() const noexcept {
        return _xir_cache_hash;
    }
    /// Return if is raytracing.
    [[nodiscard]] bool requires_raytracing() const noexcept;
    /// Return if requires motion blur.
    [[nodiscard]] bool requires_motion_blur() const noexcept;
    /// Return if uses atomic operations
    [[nodiscard]] bool requires_atomic() const noexcept;
    /// Return if uses atomic floats.
    [[nodiscard]] bool requires_atomic_float() const noexcept;
    /// Return if uses automatic differentiation.
    [[nodiscard]] bool requires_autodiff() const noexcept;
    /// Return if uses printing.
    [[nodiscard]] bool requires_printing() const noexcept;
    /// Return if this function contains a process-local CpuCallable closure.
    [[nodiscard]] bool requires_cpu_custom_op() const noexcept { return _requires_cpu_custom_op; }
    /// Return whether this function requires a retained call boundary.
    [[nodiscard]] bool requires_noinline() const noexcept;

    // build primitives
    /// Define a kernel function with given definition
    template<typename Def>
    static auto define_kernel(Def &&def) {
        auto k = _define(Function::Tag::KERNEL, std::forward<Def>(def));
        auto f = k->_duplicate_if_necessary();
        // Opt-in debug generator (see function_builder_debugger.h): rewrites
        // the kernel so failing operations print a diagnostic and stop the
        // thread. Enabled through LUISA_AST_DEBUG_KERNEL=1; a no-op otherwise.
        return debug_function_if_enabled(std::move(f));
    }

    /// Define a callable function with given definition
    template<typename Def>
    static auto define_callable(Def &&def) {
        return _define(Function::Tag::CALLABLE, std::forward<Def>(def));
    }

    /// Define a callable function with given definition
    template<typename Def>
    static auto define_raster_stage(Def &&def) {
        return _define(Function::Tag::RASTER_STAGE, std::forward<Def>(def));
    }

    /// Define a coroutine function with given definition
    template<typename Def>
    static auto define_coroutine(Def &&def) {
        auto k = _define(Function::Tag::COROUTINE, std::forward<Def>(def));
        return k->_duplicate_if_necessary();
    }

    // config
    /// Set block size
    void set_block_size(uint3 size) noexcept;

    /// Set name
    void set_name(luisa::string_view name) const noexcept;
    /// Require backends to retain calls to this function.
    void mark_noinline() noexcept;
    /// Validate control-flow self-containment of an outlined callable body.
    static void validate_outlined_callable_control_flow(const ScopeStmt *body) noexcept;
    /// Commit an un-outlined ($outline_when(false)) region with identical control-flow semantics.
    void commit_inline_outlined_region(ScopeStmt &&region) noexcept;
    template<typename Body>
    void record_inline_outlined_region(Body &&body) {
        ScopeStmt region;
        ++_inline_outline_region_depth;
        {
            ScopeGuard guard{this, &region};
            std::forward<Body>(body)();
        }
        --_inline_outline_region_depth;
        commit_inline_outlined_region(std::move(region));
    }
    void set_variable_name(uint32_t id, luisa::string_view name) const noexcept;
    luisa::string_view get_variable_name(uint32_t uid) const noexcept;

    // built-in variables
    /// Return thread id.
    [[nodiscard]] const RefExpr *thread_id() noexcept;
    /// Return block id.
    [[nodiscard]] const RefExpr *block_id() noexcept;
    /// Return dispatch id (equal to block_id * block_size + thread_id).
    [[nodiscard]] const RefExpr *dispatch_id() noexcept;
    /// Return coroutine id (equal to dispatch_id).
    [[nodiscard]] const RefExpr *coro_id() noexcept { return dispatch_id(); }
    /// Return coroutine token.
    [[nodiscard]] const RefExpr *coro_token() noexcept;
    /// Return dispatch size (the exact value; not rounded up to block_size).
    [[nodiscard]] const RefExpr *dispatch_size() noexcept;
    /// Return kernel id (for indirect kernels only).
    [[nodiscard]] const RefExpr *kernel_id() noexcept;
    /// Return object id (for rasterization only).
    [[nodiscard]] const RefExpr *raster_object_id() noexcept;
    /// Return whether the current fragment belongs to a front-facing primitive.
    [[nodiscard]] const RefExpr *raster_is_front_face() noexcept;
    /// Return the first instance selected by the current raster draw.
    [[nodiscard]] const RefExpr *raster_base_instance() noexcept;
    [[nodiscard]] const RefExpr *raster_barycentrics() noexcept;
    /// Return warp lane count
    [[nodiscard]] const RefExpr *warp_lane_count() noexcept;
    /// Return warp lane count
    [[nodiscard]] const RefExpr *warp_lane_id() noexcept;
    /// Return subgroup count (uniform across the workgroup).
    [[nodiscard]] const RefExpr *subgroup_count() noexcept;
    /// Return subgroup id (uniform within a subgroup).
    [[nodiscard]] const RefExpr *subgroup_id() noexcept;
    /// Return the 128-bit mask of lanes equal to this lane.
    [[nodiscard]] const RefExpr *warp_lane_mask_eq() noexcept;
    /// Return the 128-bit mask of lanes greater than or equal to this lane.
    [[nodiscard]] const RefExpr *warp_lane_mask_ge() noexcept;
    /// Return the 128-bit mask of lanes greater than this lane.
    [[nodiscard]] const RefExpr *warp_lane_mask_gt() noexcept;
    /// Return the 128-bit mask of lanes less than or equal to this lane.
    [[nodiscard]] const RefExpr *warp_lane_mask_le() noexcept;
    /// Return the 128-bit mask of lanes less than this lane.
    [[nodiscard]] const RefExpr *warp_lane_mask_lt() noexcept;
    // cooperative
    bool use_cooperative_operations() const noexcept { return _use_cooperative_operations; }

    // variables
    /// Add local variable of type
    [[nodiscard]] const RefExpr *local(const Type *type) noexcept;
    /// Add shared variable of type
    [[nodiscard]] const RefExpr *shared(const Type *type) noexcept;

    /// Add constant of type and data
    [[nodiscard]] const ConstantExpr *constant(const ConstantData &c) noexcept;
    /// Add binding of buffer. Will check for already bound arguments.
    [[nodiscard]] const RefExpr *buffer_binding(const Type *type, uint64_t handle, size_t offset_bytes, size_t size_bytes) noexcept;
    /// Add binding of texture. Will check for already bound arguments.
    [[nodiscard]] const RefExpr *texture_binding(const Type *type, uint64_t handle, uint32_t level) noexcept;
    /// Add binding of bidnless array. Will check for already bound arguments.
    [[nodiscard]] const RefExpr *bindless_array_binding(uint64_t handle) noexcept;
    /// Add binding of acceleration structure. Will check for already bound arguments.
    [[nodiscard]] const RefExpr *accel_binding(uint64_t handle) noexcept;

    // explicit arguments
    /// Add argument of type
    [[nodiscard]] const RefExpr *argument(const Type *type) noexcept;
    /// Add reference argument of type
    [[nodiscard]] const RefExpr *reference(const Type *type) noexcept;
    /// Add buffer argument of type
    [[nodiscard]] const RefExpr *buffer(const Type *type) noexcept;
    /// Add texture argument of type
    [[nodiscard]] const RefExpr *texture(const Type *type) noexcept;
    /// Add bindless array argument
    [[nodiscard]] const RefExpr *bindless_array() noexcept;
    /// Add accleration structure argument
    [[nodiscard]] const RefExpr *accel() noexcept;

    // expressions
    /// Create literal expression
    [[nodiscard]] const LiteralExpr *literal(const Type *type, LiteralExpr::Value value) noexcept;
    /// Create unary expression
    [[nodiscard]] const UnaryExpr *unary(const Type *type, UnaryOp op, const Expression *expr) noexcept;
    /// Create binary expression
    [[nodiscard]] const BinaryExpr *binary(const Type *type, BinaryOp op, const Expression *lhs, const Expression *rhs) noexcept;
    /// Create member expression
    [[nodiscard]] const MemberExpr *member(const Type *type, const Expression *self, size_t member_index) noexcept;
    /// Create swizzle expression
    [[nodiscard]] const Expression *swizzle(const Type *type, const Expression *self, size_t swizzle_size, uint64_t swizzle_code) noexcept;
    /// Create access expression
    [[nodiscard]] const AccessExpr *access(const Type *type, const Expression *range, const Expression *index) noexcept;
    /// Create string ID expression
    [[nodiscard]] const StringIDExpr *string_id(luisa::string s) noexcept;
    /// Create type ID expression
    [[nodiscard]] const TypeIDExpr *type_id(const Type *payload) noexcept;
    /// Create cast expression
    [[nodiscard]] const CastExpr *cast(const Type *type, CastOp op, const Expression *expr) noexcept;
    // return function reference (not supported by some backend)
    [[nodiscard]] const FuncRefExpr *func_ref(Function custom) noexcept;
    /// Create call expression
    [[nodiscard]] const CallExpr *call(const Type *type /* nullptr for void */, CallOp call_op, std::initializer_list<const Expression *> args, CurveBasisSet curve_basis_set = {}) noexcept;
    /// Create call expression
    [[nodiscard]] const CallExpr *call(const Type *type /* nullptr for void */, Function custom, std::initializer_list<const Expression *> args) noexcept;
    // Create make_vecN call
    [[nodiscard]] const CallExpr *make_vector(const Type *type, luisa::span<const Expression *const> args) noexcept;

    /// Call function
    void call(CallOp call_op, std::initializer_list<const Expression *> args) noexcept;
    /// Call custom function
    void call(Function custom, std::initializer_list<const Expression *> args) noexcept;
    /// Create call expression
    [[nodiscard]] const CallExpr *call(const Type *type /* nullptr for void */, CallOp call_op, luisa::span<const Expression *const> args, CurveBasisSet curve_basis_set = {}) noexcept;
    /// Create call expression
    [[nodiscard]] const CallExpr *call(const Type *type /* nullptr for void */, Function custom, luisa::span<const Expression *const> args) noexcept;
    [[nodiscard]] const CpuCustomOpExpr *call(const Type *type, void (*f)(void *, void *), void (*dtor)(void *), void *data, const Expression *arg) noexcept;
    /// Call function
    void call(CallOp call_op, luisa::span<const Expression *const> args) noexcept;
    /// Call custom function
    void call(Function custom, luisa::span<const Expression *const> args) noexcept;

    /// Call external function
    void call(luisa::shared_ptr<const ExternalFunction> func,
              luisa::span<const Expression *const> args) noexcept;

    /// Call external function
    [[nodiscard]] const CallExpr *call(const Type *type /* nullptr for void */,
                                       luisa::shared_ptr<const ExternalFunction> func,
                                       luisa::span<const Expression *const> args) noexcept;

    /// Mark the required curve basis
    void mark_required_curve_basis(CurveBasis basis) noexcept;
    /// Mark a set of required curve basis
    void mark_required_curve_basis_set(CurveBasisSet basis_set) noexcept;

    // statements
    /// Add break statement
    void break_() noexcept;
    /// Add continue statement
    void continue_() noexcept;
    /// Add return statement
    void return_(const Expression *expr = nullptr /* nullptr for void */) noexcept;
    /// Add suspend statement (no token, no name)
    void suspend_() noexcept;
    /// Add suspend statement with token
    void suspend_(uint32_t token) noexcept;
    /// Add suspend statement with name
    void suspend_(luisa::string name) noexcept;
    /// Add suspend statement with token and name
    void suspend_(uint32_t token, luisa::string name) noexcept;
    /// Add suspend statement with explicitly scheduler-visible frame values
    void suspend_(luisa::string name,
                  luisa::vector<CoroFrameExport> frame_exports) noexcept;
    /// Add named/tokenized suspend statement with frame exports
    void suspend_(uint32_t token, luisa::string name,
                  luisa::vector<CoroFrameExport> frame_exports) noexcept;
    /// Add a suspend statement with source extension objects. The objects are
    /// frozen to data-backed AST-owned representations before recording.
    void suspend_(
        luisa::string name,
        luisa::vector<CoroFrameExport> frame_exports,
        luisa::vector<CoroSuspendExtensionPtr> extensions) noexcept;
    void suspend_(
        uint32_t token, luisa::string name,
        luisa::vector<CoroFrameExport> frame_exports,
        luisa::vector<CoroSuspendExtensionPtr> extensions) noexcept;
    /// Internal normalized form used by AST duplication/deserialization paths.
    void suspend_(
        uint32_t token, luisa::string name,
        luisa::vector<CoroFrameExport> frame_exports,
        luisa::vector<CoroSuspendExtensionPtr> extensions,
        luisa::vector<const Expression *> extension_binding_values) noexcept;
    /// Add comment statement
    void comment_(luisa::string comment) noexcept;
    /// Add assign statement
    void assign(const Expression *lhs, const Expression *rhs) noexcept;
    /// Add an expression statement. This is primarily used by structured AST
    /// reconstruction where the expression has already been materialized.
    void expression_statement(const Expression *expr) noexcept;

    /// Add if statement
    [[nodiscard]] IfStmt *if_(const Expression *cond) noexcept;
    /// Add loop statement
    [[nodiscard]] LoopStmt *loop_() noexcept;
    /// Record the original condition of a loop created by the DSL $while
    /// spelling. This is optimization provenance only; the loop body must
    /// still contain the ordinary explicit guard.
    void mark_loop_as_while(LoopStmt *loop,
                            const Expression *condition,
                            size_t condition_statement_count) noexcept;
    /// Add switch statement
    [[nodiscard]] SwitchStmt *switch_(const Expression *expr) noexcept;
    /// Add case statement
    [[nodiscard]] SwitchCaseStmt *case_(const Expression *expr) noexcept;
    [[nodiscard]] SwitchCaseStmt *case_(luisa::span<const Expression *const> expressions) noexcept;
    /// Add default statement
    [[nodiscard]] SwitchDefaultStmt *default_() noexcept;
    /// Add for statement
    [[nodiscard]] ForStmt *for_(const Expression *var, const Expression *condition, const Expression *update) noexcept;
    /// Add ray query statement
    [[nodiscard]] RayQueryStmt *ray_query_(const RefExpr *query) noexcept;
    /// Add auto diff statement
    [[nodiscard]] AutoDiffStmt *autodiff_() noexcept;
    /// Add structured spawn statement ($await)
    [[nodiscard]] SpawnStmt *spawn_() noexcept;
    void push_spawn_scope(SpawnStmt *stmt) noexcept;
    void pop_spawn_scope(SpawnStmt *stmt) noexcept;
    [[nodiscard]] ScopeStmt *spawn_job_(luisa::string name, bool inline_task = false) noexcept;
    /// Add print statement
    void print_(luisa::string format, luisa::span<const Expression *const> args) noexcept;
    /// Add debug break statement
    void debug_break_(DebugBreakStmt::Wrapper *wrapper, luisa::span<const Expression *const> watches) noexcept;

    // For autodiff use only
    [[nodiscard]] const Statement *pop_stmt() noexcept;

    /// Run body function in given scope s
    template<typename Body>
    decltype(auto) with(ScopeStmt *s, Body &&body) {
        ScopeGuard guard{this, s};
        return body();
    }

    /// Create temporary data of type T and construct params args
    template<typename T, typename... Args>
    [[nodiscard]] auto create_temporary(Args &&...args) noexcept {
        static_assert(std::is_trivially_destructible_v<T>);
        auto p = luisa::detail::allocator_allocate(sizeof(T), alignof(T));
        _temporary_data.emplace_back(std::make_pair(
            static_cast<std::byte *>(p), alignof(T)));
        return std::construct_at(
            static_cast<T *>(p),
            std::forward<Args>(args)...);
    }

    /// Push a function builder in stack
    static void push(FunctionBuilder *) noexcept;
    /// Pop a function builder in stack
    static void pop(FunctionBuilder *) noexcept;

    /// Push a scope
    void push_scope(ScopeStmt *) noexcept;
    /// Pop a scope
    void pop_scope(const ScopeStmt *) noexcept;
    /// Check if inside the function level scope
    [[nodiscard]] bool inside_function_scope() const noexcept;
    /// Mark variable uasge
    void mark_variable_usage(uint32_t uid, Usage usage) noexcept;
    /// Separate arguments and bindings, make command need no bindings info, only work with kernel.
    void sort_bindings() noexcept;
    // warp size
    [[nodiscard]] luisa::optional<uint8_t> allowed_warp_size() const noexcept;
    void set_allowed_warp_size(uint8_t value) noexcept;
    void clear_allowed_warp_size() noexcept;
    // subgroup/warp size contract
    [[nodiscard]] SubgroupConfig subgroup_config() const noexcept;
    void set_subgroup_config(SubgroupConfig config) noexcept;
    void set_require_full_subgroups(bool required = true) noexcept;
    /// Return a Function object constructed from this
    [[nodiscard]] auto function() const noexcept { return Function{this}; }

    /// Duplicate the function builder, also perform certain simplifications and canonicalizations.
    [[nodiscard]] luisa::shared_ptr<const FunctionBuilder> duplicate() const noexcept;
    [[nodiscard]] bool operator==(const FunctionBuilder &rhs) const noexcept;
    [[nodiscard]] luisa::unordered_map<luisa::string, Function::FunctionAttribute> &func_attributes() noexcept;
    [[nodiscard]] luisa::unordered_map<luisa::string, Function::FunctionAttribute> const &func_attributes() const noexcept;
};

}// namespace luisa::compute::detail
