#pragma once

#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/module.h>

namespace luisa::compute {
class Function;
class ExternalFunction;
}// namespace luisa::compute

namespace luisa::compute::xir {

class AST2XIRContext;
class CallInst;

struct AST2XIRSpawnCapture {
    luisa::string name;
    const Type *type{nullptr};
    bool is_lvalue{false};
    bool is_reference_arg{false};
    bool is_resource{false};
    bool is_builtin{false};
};

struct AST2XIRSpawnJobRecord {
    luisa::string name;
    Function *job_callable{nullptr};
    uint32_t job_index{0u};
    // Maps each parameter of job_callable into site_callable's
    // capture list (AST2XIRSpawnSiteRecord::captures).
    luisa::vector<uint32_t> capture_indices;
};

struct AST2XIRSpawnSiteRecord {
    luisa::string name;
    Function *parent_function{nullptr};
    Function *site_callable{nullptr};
    CallInst *site_call{nullptr};
    luisa::vector<AST2XIRSpawnCapture> captures;
    luisa::vector<AST2XIRSpawnJobRecord> jobs;
};

struct AST2XIRSpawnTable {
    luisa::vector<AST2XIRSpawnSiteRecord> sites;
};

struct AST2XIRTranslationStatistics {
    size_t ast_function_translations{0u};
    size_t cached_function_imports{0u};
    size_t function_reuses{0u};
};

struct AST2XIRConfig {
    // Preserve a canonical DSL `$while (query.proceed())` candidate dispatch
    // directly as RayQueryLoopInst. Disabling this is a diagnostic oracle for
    // the legacy generic-loop plus reconstruction route.
    bool preserve_inline_ray_query_loops{true};
    luisa::optional<RasterStage> raster_stage;
    // Diagnostic oracle and opt-out for clients requiring literal AST lowering.
    bool use_transformed_function_cache{true};
    // CpuCallable is meaningful only for a host-JIT backend. GPU consumers keep
    // the default fail-closed lowering instead of receiving opaque host calls.
    bool lower_cpu_custom_ops{false};
    // Outline $spawn sites for unified multi-domain CoroGraph lowering.
    AST2XIRSpawnTable *spawn_table{nullptr};
    AST2XIRTranslationStatistics *statistics{nullptr};
};

using ASTFunction = compute::Function;
using ASTExternalFunction = compute::ExternalFunction;

[[nodiscard]] LUISA_XIR_API AST2XIRContext *ast_to_xir_translate_begin(const AST2XIRConfig &config) noexcept;
// Returns the exact XIR function owned by the supplied AST builder. Keeping
// this provenance is important for clients whose root function may become
// indistinguishable from its dependencies after optimization (for example, a
// coroutine whose every suspend is unreachable).
LUISA_XIR_API Function *ast_to_xir_translate_add_function(
    AST2XIRContext *ctx, const ASTFunction &f) noexcept;
void LUISA_XIR_API ast_to_xir_translate_add_external_function(AST2XIRContext *ctx, const ASTExternalFunction &f) noexcept;
[[nodiscard]] LUISA_XIR_API luisa::unique_ptr<Module> ast_to_xir_translate_finalize(AST2XIRContext *ctx) noexcept;

[[nodiscard]] LUISA_XIR_API luisa::unique_ptr<Module> ast_to_xir_translate(const ASTFunction &kernel, const AST2XIRConfig &config) noexcept;

}// namespace luisa::compute::xir
