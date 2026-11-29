#pragma once

#include <luisa/ast/type.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

namespace luisa::compute::xir {
class FunctionDefinition;
class BasicBlock;
class Instruction;
}// namespace luisa::compute::xir

// M4c: opaque inline-ray-query lifetime contract of the native XIR -> DXIL
// compiler.
//
// DXIL models a DXR 1.1 inline ray query as an `i32` handle produced by
// `dx.op.allocateRayQuery`, and the validator's `DeclRayQueryInFnSig` rule forbids
// that handle from appearing in a function signature. The native compiler
// therefore lowers a query object to a *handle plus a small mutable state* that
// lives entirely inside one function body, which is only correct when the XIR
// query object really has the shape the AST front end produces:
//
//   %q = alloca LOCAL LC_RayQueryAll
//   %i = RESOURCE_QUERY RAY_TRACING_QUERY_ALL (accel, ray, mask)
//   store %q, %i                       ; the single initializing store
//   ... RAY_QUERY_OBJECT_READ/WRITE %q ...   ; the traversal state machine
//
// (or the mem2reg-promoted form where the read/write instructions name `%i`
// directly). A query that escapes this shape - a PHI/select/load/call-return
// copy, a signature parameter, a GEP or a store into another object - has no
// DXIL lowering, so it is rejected instead of being silently miscompiled.
namespace lc::dxil {

// True when `type` is one of the two opaque ray-query object types
// (`LC_RayQueryAll` / `LC_RayQueryAny`). Such a type has *no* DXIL value
// representation: it is only legal as the pointee of a LOCAL alloca that is
// consumed by the ray-query state-machine instructions.
[[nodiscard]] bool is_dxil_ray_query_type(const luisa::compute::Type *type) noexcept;

// True when `op` is one of the two stateful query constructors.
[[nodiscard]] bool is_dxil_ray_query_initializer(
    luisa::compute::xir::Instruction const *instruction) noexcept;

struct DxilRayQueryLifetimeDiagnostic {
    const luisa::compute::xir::BasicBlock *block{nullptr};
    const luisa::compute::xir::Instruction *instruction{nullptr};
    luisa::string message;
};

struct DxilRayQueryLifetimeValidationResult {
    luisa::vector<DxilRayQueryLifetimeDiagnostic> diagnostics;
    [[nodiscard]] bool succeeded() const noexcept {
        return diagnostics.empty();
    }
    [[nodiscard]] explicit operator bool() const noexcept {
        return succeeded();
    }
};

// Validates the opaque ray-query representation and lifetime rules over every
// *reachable* block of the raw-CFG definition (the exact set the emitter walks,
// so an orphan block cannot create a dialect error).
[[nodiscard]] DxilRayQueryLifetimeValidationResult
validate_dxil_ray_query_lifetimes(
    const luisa::compute::xir::FunctionDefinition *function) noexcept;

}// namespace lc::dxil