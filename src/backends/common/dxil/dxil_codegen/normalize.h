#pragma once

#include <luisa/ast/function.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/rhi/resource.h>
#include <luisa/xir/module.h>

#include "../../shader_cost/shader_cost_types.h"

#include "entry.h"
#include "target.h"

// AST -> normalized XIR for the native DXIL compiler.
//
// "Normalized" is a precise contract, not a slogan: the produced module is a
// verified module in which
//  * no structured `IF`/`LOOP`/`SWITCH`/`BREAK`/`CONTINUE` survives (the CFG is
//    raw: branch / conditional branch / indexed branch / return / unreachable),
//  * every pointer is a thread-local alloca or an incoming reference parameter
//    of an outlined callable (no shared-memory, resource-handle or opaque pointer
//    crosses a call boundary),
//  * every remaining call targets a defined, non-recursive, kernel-reachable
//    callable whose signature is a legal DXIL internal-function ABI (value
//    parameters of a representable SSA type and typed address-space-0 pointer
//    parameters only). Calls whose callee ABI has no DXIL function-parameter form
//    (resource arguments, shared-memory pointers, opaque types, special-register
//    reads) are specialized into their call sites by a bounded fixed point,
//  * ray-query constructs have been rejected and named with the milestone that
//    owns them, while an autodiff scope has been lowered in XIR by the
//    mandatory pre-autodiff schedule (plan 02 §2.2) instead of re-entering the
//    AST/HLSL path, so no `AUTODIFF_*` instruction survives either,
//  * every reachable block of the kernel and of every reachable callable is
//    terminated and every PHI has exactly one incoming value per actual CFG
//    predecessor.
// Emission never re-normalizes, so an exact-XIR test observes the real handoff
// contract (plans 01 §2, 02 §2.1/§5, 06 §2).
namespace lc::dxil {

struct DxilNormalizeResult {
    luisa::unique_ptr<luisa::compute::xir::Module> module;
    luisa::vector<DxilDiagnostic> diagnostics;
    // Populated only when ShaderOption::stats_file_path is non-empty.
    luisa::vector<lc::cost::StageCostReport> xir_stages;
    luisa::vector<lc::cost::PassDeltaEntry> pass_trace;

    [[nodiscard]] bool has_errors() const noexcept {
        for (auto &&diagnostic : diagnostics) {
            if (diagnostic.severity == DxilDiagnosticSeverity::Error) { return true; }
        }
        return false;
    }
    [[nodiscard]] bool succeeded() const noexcept {
        return module != nullptr && !has_errors();
    }
    [[nodiscard]] explicit operator bool() const noexcept { return succeeded(); }
};

[[nodiscard]] DxilNormalizeResult
normalize_ast_to_dxil_xir(luisa::compute::Function kernel,
                          const luisa::compute::ShaderOption &option,
                          const DxilTarget &target,
                          luisa::optional<luisa::compute::xir::RasterStage> stage = luisa::nullopt) noexcept;

}// namespace lc::dxil
