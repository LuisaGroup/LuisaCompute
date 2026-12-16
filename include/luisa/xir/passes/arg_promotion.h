#pragma once

#include <cstddef>
#include <cstdint>

#include <luisa/core/dll_export.h>

namespace luisa::compute::xir {

class Module;
class PassReport;

// Promotes read-only constant-field accesses through small aggregate
// ReferenceArguments of defined CallableFunctions into by-value arguments.
// Complements `promote_ref_arg`, which promotes whole scalar/vector reference
// arguments. Every use of the function must be a direct call site with matching
// arity; every use of the candidate reference argument must be a chain of
// constant-index GEPs ending in scalar/vector loads; no stores, atomics, calls,
// dynamic indices, or escaping uses are accepted. Call-site snapshot safety
// requires each actual to be a local alloca distinct from every potentially
// written reference argument, unless the callee summary proves it read-only.
// Kernel, raster-stage, external, coroutine, recursive, and signature-
// constrained functions are never modified.
struct ArgPromotionOptions {
    uint32_t max_aggregate_size_bytes{32u};
    uint32_t max_promoted_fields{4u};
};

struct ArgPromotionInfo {
    size_t promoted_arg_count{0u};
    size_t promoted_field_count{0u};
    [[nodiscard]] bool changed() const noexcept { return promoted_arg_count != 0u; }
};

[[nodiscard]] LUISA_XIR_API ArgPromotionInfo
arg_promotion_pass_run_on_module(
    Module *module,
    ArgPromotionOptions options = {},
    PassReport *report = nullptr) noexcept;

}// namespace luisa::compute::xir
