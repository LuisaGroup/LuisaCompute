#pragma once

#include <luisa/core/string_scratch.h>
#include <luisa/ast/function.h>
#include <luisa/ast/statement.h>
#include <luisa/ast/expression.h>

namespace luisa::compute::cuda {

class CUDAConstantPrinter;

/**
 * @brief CUDA code generator
 * 
 */
class CUDACodegenAST final : private TypeVisitor, private ExprVisitor, private StmtVisitor {

public:
    friend class CUDAConstantPrinter;
    class RayQueryLowering;

private:
    StringScratch &_scratch;
    Function _function;
    luisa::vector<uint64_t> _generated_functions;
    luisa::vector<uint64_t> _generated_constants;
    luisa::unique_ptr<RayQueryLowering> _ray_query_lowering;
    luisa::unordered_map<const PrintStmt *, const Type *> _print_stmt_types;
    luisa::vector<std::pair<luisa::string, const Type *>> _print_formats;
    luisa::unordered_map<luisa::string, uint> _string_ids;
    uint32_t _indent{0u};
    bool _allow_indirect_dispatch;
    bool _requires_printing{false};
    bool _requires_optix{false};
    // Unique entry point for the compute kernel (`luisa_kernel_<hash16>` or
    // `luisa_kernel_<name>_<hash16>`), set by `emit()` from the device's
    // ShaderOption so ncu/nsys/NVTX can identify the kernel.
    luisa::string _entry_name;
    // Compile ray tracing for the software fallback: the emitted traversal is
    // `cuda_device_fallback_rtx.h` instead of OptiX, the kernel is an ordinary
    // `kernel_main`, and the operations the fallback does not implement are
    // reported instead of being emitted.
    bool _fallback_rtx{false};
    // First cluster/mbarrier operation emitted for this kernel. Those helpers
    // expand to SM 90+ PTX, and emitting them for an older target produces an
    // opaque CUDA_ERROR_INVALID_PTX when the module is loaded; the device
    // compares this against its own capability and reports the requirement.
    luisa::string_view _cluster_feature;
    // First CUDA 13.5-only device intrinsic operation emitted for this kernel
    // (CUDA_SIN_2PI/CUDA_COS_2PI/CUDA_SINCOS_2PI). The host rejects the kernel
    // when the standalone NVRTC compiler is older than 13.5 instead of letting
    // NVRTC fail with an undefined identifier.
    luisa::string_view _cuda135_feature;
    // Emit the automatic PDL wait-at-entry prologue (see cuda_pdl_launch.h): the
    // wait becomes the first statement of `kernel_main`, so a launch may be
    // relaxed without the kernel calling `grid_dependency_synchronize()`. The
    // device decides this once, at creation time.
    bool _pdl_prologue{false};
    // Mirror of `ShaderOption::enable_fast_math`. Used only by the safe
    // constant-divisor canonicalization in `visit(BinaryExpr)` (the same fold
    // the shared XIR `inst_combine` pass applies for the other backends).
    bool _enable_fast_math{false};

private:
    const Type *_ray_type;
    const Type *_triangle_hit_type;
    const Type *_procedural_hit_type;
    const Type *_committed_hit_type;
    const Type *_ray_query_all_type;
    const Type *_ray_query_any_type;
    const Type *_indirect_buffer_type;
    const Type *_motion_srt_type;

private:
    using ExprVisitor::visit;
    using StmtVisitor::visit;
    void visit(const Type *type) noexcept override;
    void visit(const UnaryExpr *expr) override;
    void visit(const BinaryExpr *expr) override;
    void visit(const MemberExpr *expr) override;
    void visit(const AccessExpr *expr) override;
    void visit(const LiteralExpr *expr) override;
    void visit(const RefExpr *expr) override;
    /// Lower a builtin call into the generated CUDA source.
    ///
    /// Every `CallOp` that reaches the switch in the implementation needs an
    /// explicit arm (the switch has a loud `default:`), and that arm names the
    /// device-library helper which implements it (`lc_*` in
    /// `cuda_builtin/cuda_device_math.h`). A new builtin therefore needs three
    /// things: the enum entry in `luisa/ast/op.h`, the arm here, and the helper.
    /// Operations that only the CUDA backend can lower are named `CUDA_*` in
    /// `luisa::compute::CallOp` (see the naming rule in `luisa/ast/op.h`).
    void visit(const CallExpr *expr) override;
    void visit(const CastExpr *expr) override;
    void visit(const TypeIDExpr *expr) override;
    void visit(const StringIDExpr *expr) override;
    void visit(const BreakStmt *stmt) override;
    void visit(const ContinueStmt *stmt) override;
    void visit(const ReturnStmt *stmt) override;
    void visit(const ScopeStmt *stmt) override;
    void visit(const IfStmt *stmt) override;
    void visit(const LoopStmt *stmt) override;
    void visit(const ExprStmt *stmt) override;
    void visit(const SwitchStmt *stmt) override;
    void visit(const SwitchCaseStmt *stmt) override;
    void visit(const SwitchDefaultStmt *stmt) override;
    void visit(const AssignStmt *stmt) override;
    void visit(const ForStmt *stmt) override;
    void visit(const ConstantExpr *expr) override;
    void visit(const CommentStmt *stmt) override;
    void visit(const RayQueryStmt *stmt) override;
    void visit(const SuspendStmt *stmt) override;

    void visit(const AutoDiffStmt *stmt) override;
    void visit(const PrintStmt *stmt) override;
    void visit(const CpuCustomOpExpr *expr) override;
    void visit(const GpuCustomOpExpr *expr) override;

private:
    void _emit_string_ids(Function f) noexcept;
    void _emit_type_decl(Function f) noexcept;
    // `resource_member` emits resource types without the leading `const`
    // qualifier. The ray-query context struct needs that: a const-qualified
    // member deletes the implicit copy-assignment operator, and the context is
    // published back to the caller by a single struct assignment.
    void _emit_variable_decl(Function f, Variable v, bool force_const,
                             bool resource_member = false) noexcept;
    // `with_prefix == false` drops the leading "lc_" of a scalar/builtin name so
// that callers can build derived identifiers (for example "float2" out of
// "lc_float2" for the device-side `lc_make_<T>` conversion helpers).
    void _emit_type_name(const Type *type, bool hack_float_to_int = false,
                         bool with_prefix = true) noexcept;
    void _emit_function(Function f) noexcept;
    void _emit_variable_name(Variable v) noexcept;
    void _emit_indent() noexcept;
    void _emit_statements(luisa::span<const Statement *const> stmts) noexcept;
    void _emit_constant(Function::Constant c) noexcept;
    void _emit_variable_declarations(Function f) noexcept;
    void _emit_builtin_variables() noexcept;
    void _emit_access_chain(luisa::span<const Expression *const> chain) noexcept;

public:
    CUDACodegenAST(StringScratch &scratch, bool allow_indirect,
                   bool fallback_rtx, bool pdl_prologue,
                   bool enable_fast_math = false) noexcept;
    ~CUDACodegenAST() noexcept override;
    void emit(Function f, luisa::string_view device_lib, luisa::string_view native_include,
              luisa::string_view entry_name = {});

public:
    [[nodiscard]] auto move_print_formats() && noexcept { return std::move(_print_formats); }
    /// Name of the first cluster/mbarrier operation the kernel used, or an
    /// empty view. See `_cluster_feature`.
    [[nodiscard]] auto cluster_feature() const noexcept { return _cluster_feature; }
    /// Name of the first CUDA 13.5-only device intrinsic operation the kernel
    /// used, or an empty view. See `_cuda135_feature`.
    [[nodiscard]] auto cuda135_feature() const noexcept { return _cuda135_feature; }
    [[nodiscard]] bool requires_procedural_ray_query() const noexcept;
    [[nodiscard]] uint32_t ray_query_payload_count() const noexcept;
    [[nodiscard]] uint32_t ray_query_payload_rw_mask() const noexcept;
};

}// namespace luisa::compute::cuda
