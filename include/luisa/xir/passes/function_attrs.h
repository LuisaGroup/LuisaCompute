#pragma once

#include <cstdint>

#include <luisa/core/dll_export.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>

namespace luisa::compute::xir {

class Module;
class Function;

enum struct MemoryScope : uint8_t {
    NONE,
    LOCAL,
    SHARED,
    GLOBAL,
};

enum struct MemoryEffects : uint8_t {
    NONE = 0u,
    READ = 1u,
    WRITE = 2u,
    READ_WRITE = 3u,
};

[[nodiscard]] constexpr MemoryEffects operator|(MemoryEffects a, MemoryEffects b) noexcept {
    return static_cast<MemoryEffects>(static_cast<uint8_t>(a) | static_cast<uint8_t>(b));
}
[[nodiscard]] constexpr bool has_read(MemoryEffects e) noexcept {
    return (static_cast<uint8_t>(e) & 1u) != 0u;
}
[[nodiscard]] constexpr bool has_write(MemoryEffects e) noexcept {
    return (static_cast<uint8_t>(e) & 2u) != 0u;
}

// Interprocedural summary of one XIR function.
//
// `memory_scope` and `memory_effects` are the conservative fallback summary
// visible to callers that do not inspect `arg_effects`. When `reads_only_args`
// is true, every non-private memory access made by the function traces
// exclusively to a formal reference/resource argument, and `arg_effects[k]`
// describes the access performed through formal argument `k`. Access to the
// function's own thread-private `AllocaInst(LOCAL)` storage is excluded from
// both summaries: it is invisible to callers.
struct FunctionEffects {
    MemoryScope memory_scope{MemoryScope::NONE};
    MemoryEffects memory_effects{MemoryEffects::NONE};
    // Volatile, atomic, barrier, PRINT, ASSERT, RASTER_DISCARD, CLOCK, ray
    // query, autodiff, coroutine, outline, or graph operations.
    bool is_volatile_or_sync{false};
    // WARP_*, SYNCHRONIZE_BLOCK, SPLIT_BARRIER_*, RASTER_QUAD_*,
    // SHADER_EXECUTION_REORDER, or implicit-LOD texture sampling.
    bool is_convergent{false};
    // Recursive SCC, loop/backedge, UnreachableInst, RASTER_DISCARD, or
    // CORO_SUSPEND/TERMINATE. A call may not return to its caller.
    bool may_not_return{false};
    // Argmemonly: every non-private memory access traces exclusively to formal
    // reference/resource arguments.
    bool reads_only_args{true};
    // Reads any SpecialRegister (THREAD_ID, DISPATCH_ID, WARP_LANE_ID, etc.).
    bool uses_special_register{false};
    // Indexed by formal argument index (0..arg_count-1).
    luisa::vector<MemoryEffects> arg_effects;

    [[nodiscard]] bool is_pure() const noexcept {
        return memory_effects == MemoryEffects::NONE &&
               !is_volatile_or_sync && !is_convergent && !may_not_return;
    }
    [[nodiscard]] bool is_readonly() const noexcept {
        return !has_write(memory_effects) &&
               !is_volatile_or_sync && !is_convergent && !may_not_return;
    }
};

// Bottom-up interprocedural call-effect inference over the call graph SCCs of
// a module. The analysis is a snapshot valid until the module's function list
// or function bodies change. External/bodyless functions, recursive SCCs,
// loops, and unknown callees fail closed.
class LUISA_XIR_API FunctionAttrsAnalysis {

private:
    luisa::unordered_map<const Function *, FunctionEffects> _effects;

public:
    // Recomputes the effects of every function in `module`. A null module
    // yields an empty analysis.
    void analyze(const Module *module) noexcept;
    [[nodiscard]] const FunctionEffects *get(const Function *fn) const noexcept;
    void clear() noexcept;
    [[nodiscard]] bool empty() const noexcept;
};

}// namespace luisa::compute::xir
