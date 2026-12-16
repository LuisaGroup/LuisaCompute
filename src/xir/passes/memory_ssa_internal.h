#pragma once

// Internal helpers shared by the MemorySSA-backed optimization passes. This
// header lives under src/ and is intentionally not part of the public XIR pass
// API; it may include the private pass helpers.

#include <luisa/xir/passes/memory_ssa.h>

#include "helpers.h"

namespace luisa::compute::xir {

class AllocaInst;
class CallInst;
class FunctionAttrsAnalysis;

enum class MemoryAccessRole : uint8_t {
    NONE = 0u,
    USE = 1u,
    DEF = 2u,
    CLOBBER_ALL_DEF = 3u,
};

// Classifies how `inst` participates in one MemorySSA partition using the
// centralized get_memory_info() contract plus op-specific rules for GPU
// memory spaces (barriers, calls, reference arguments, volatile accesses,
// and stateful ray-query operations). When `attrs` is provided, CallInsts use
// the interprocedural FunctionEffects summary; otherwise calls fail closed.
[[nodiscard]] MemoryAccessRole memory_ssa_classify_access(
    Instruction *inst, MemoryPartition partition,
    const FunctionAttrsAnalysis *attrs = nullptr) noexcept;

// True when `inst` acts as a clobber-all memory def in `partition`
// (barriers for SHARED/GLOBAL, unknown calls, volatile resource accesses,
// atomics in their partition, etc.).
[[nodiscard]] bool memory_ssa_is_partition_clobber_all(
    Instruction *inst, MemoryPartition partition,
    const FunctionAttrsAnalysis *attrs = nullptr) noexcept;

// True when calling `call` may write memory aliasing `query`. Uses
// FunctionEffects argmemonly facts; fails closed when `attrs` or the callee
// summary is unavailable.
[[nodiscard]] bool memory_ssa_call_may_write_aliasing(
    Instruction *query, CallInst *call,
    const FunctionAttrsAnalysis *attrs) noexcept;

// True when calling `call` may read memory aliasing `query`.
[[nodiscard]] bool memory_ssa_call_may_read_aliasing(
    Instruction *query, CallInst *call,
    const FunctionAttrsAnalysis *attrs) noexcept;

// True for stateful ray-query constructors (RAY_TRACING_QUERY_ALL/ANY and the
// motion-blur variants). These create fresh mutable traversal state and must
// never be value-numbered, deduplicated, or hoisted.
[[nodiscard]] bool memory_ssa_is_stateful_ray_query_constructor(
    Instruction *inst) noexcept;

// True for implicit-LOD texture sampling queries. They compute derivatives at
// their execution point and must not be moved or value-numbered across CFG
// boundaries.
[[nodiscard]] bool memory_ssa_is_implicit_lod_texture_sample(
    Instruction *inst) noexcept;

// True when the function contains any coroutine suspension/resume/terminate
// instruction. MemorySSA-backed transforms stay fail-closed there because the
// augmented suspend-to-resume CFG is not modeled by plain-CFG dominance.
[[nodiscard]] bool memory_ssa_function_has_coro_ops(FunctionDefinition *def) noexcept;

// True for a read instruction that MemorySSA-backed EarlyCSE/GVN/LICM may
// deduplicate or hoist: a non-volatile LOAD of a LOCAL/SHARED alloca, or a
// non-volatile element/byte/texture read of a GLOBAL resource with a precise
// memory contract. Excludes RAY_QUERY_OBJECT_READ, CLOCK, implicit-LOD
// sampling, stateful ray-tracing queries, volatile accesses, and
// unknown-scope reference-argument loads.
[[nodiscard]] bool memory_ssa_is_dedup_candidate_read(
    Instruction *inst, MemoryPartition &partition) noexcept;

// True for a write instruction that EarlyCSE may forward to a MustAlias read:
// a non-volatile STORE to a LOCAL/SHARED alloca or a non-volatile resource
// write with a precisely modeled element/byte/texture address.
[[nodiscard]] bool memory_ssa_is_forwardable_write(
    Instruction *inst, MemoryPartition &partition) noexcept;

// Returns the stored value of a forwardable STORE or resource write, or null
// when the instruction is not a supported write. The returned value has the
// same type as a matching read when forwarding is legal.
[[nodiscard]] Value *memory_ssa_written_value(Instruction *inst) noexcept;

// True when `pointer` is an AllocaInst or a chain of GEPInsts with constant
// non-negative in-bounds aggregate indices relative to an AllocaInst.
[[nodiscard]] bool memory_ssa_pointer_is_static_in_bounds(
    Value *pointer, AllocaInst *&base_alloca) noexcept;

// Byte size of the value read or written by a memory instruction; returns 0
// when the size cannot be established safely.
[[nodiscard]] uint64_t memory_ssa_access_byte_size(Instruction *inst) noexcept;

// True when `overwriter` and `overwritten` are the same storage width/type
// and the later write covers every byte written by the earlier one.
[[nodiscard]] bool memory_ssa_write_covers(
    Instruction *overwriter, Instruction *overwritten) noexcept;

}// namespace luisa::compute::xir
