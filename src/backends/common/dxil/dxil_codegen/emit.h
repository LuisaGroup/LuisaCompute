#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

#include <dxil_builder/dxil_builder.h>

#include <luisa/ast/function.h>
#include <luisa/core/basic_types.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/uniformity_analysis.h>

#include "dialect.h"
#include "entry.h"
#include "layout.h"
#include "resource_plan.h"
#include "target.h"
#include "type.h"

// Native DXIL emission context.
//
// The context owns exactly one `luisa::dxil::Builder` plus the frozen plans of
// one compile (uniform layout, descriptor plan) and maps every XIR value/block
// onto a builder handle. Emission is a single pass in reverse post-order: all
// reachable blocks and their PHI nodes are declared first, the entry prologue
// materializes the dispatch metadata, the bounds guard, the function-local
// allocas and the uniform loads, and the PHI incoming edges are patched last so a
// back edge can name a value that is defined later in program order (plans 03 §2,
// 06 §2).
//
// M2a emits more than `@main`: every reachable outlined `xir::CallableFunction`
// becomes an internal DXIL function. M2b adds the recursive type/layout plans,
// byte-addressed local and thread-group memory, validated aggregate indexing,
// buffer chunking and the trailer-backed direct buffer sizes.
namespace lc::dxil {

struct DxilRasterStage;

namespace xir = luisa::compute::xir;

// M4a: report kinds of the debug `LC OOB access` printer record
// `{kind, index, bound, dispatch.xyz}`. They are a documented part of the message
// text, so a violation can be attributed without a debugger.
constexpr uint32_t kDxOobKindBuffer = 1u;
constexpr uint32_t kDxOobKindBindlessSlot = 2u;
constexpr uint32_t kDxOobKindPrivateArray = 3u;
constexpr uint32_t kDxOobKindSharedArray = 4u;
// M4c: an `Accel` instance-buffer index (`instance_transform`, `set_instance_*`).
constexpr uint32_t kDxOobKindAccel = 5u;

// M4c: one live DXR 1.1 inline-ray-query object of the current function.
//
// DXIL has no memory form for a ray query: `dx.op.allocateRayQuery` yields an
// `i32` handle and every `dx.op.rayQuery_*` operation consumes it. Only the
// *proceed state* is mutable (the `is_terminated` flag the AST reads), so it lives
// in one `i32` entry-block slot per query while the handle and the original
// `TMin` stay ordinary SSA values - the ray-query lifetime validator proves the
// initializer dominates every use, so no memory round trip is needed for them.
//
// The query is stored in the `shifted` DXR representation that
// `raytracing_header.bytes` uses (`_toRayShifted`): the traced origin is
// `origin + direction * t_min`, the traced `TMin` is zero and the traced `TMax` is
// `t_max - t_min`. Every world/object ray reconstruction therefore subtracts the
// remembered `t_min` from the reported origin and adds it back to every reported
// `t`.
struct DxilRayQueryState {
    // `i32` result of `dx.op.allocateRayQuery`.
    luisa::dxil::ValueId handle{};
    // Original `Ray::compressed_t_min` (`f32`), for the shifted reconstruction.
    luisa::dxil::ValueId tmin{};
    // `i32*` entry-block "not terminated" flag: 1 until `terminate()` (or a
    // `proceed()` that returned false) clears it.
    luisa::dxil::ValueId proceed_slot{};
};

// One addressable byte store of the emitted shader.
//
// Every memory access - local alloca, thread-group global, structured buffer,
// raw (byte address) buffer and the `_Global` argument block - is expressed as
// this single shape, so the recursive value loader/storer in `buffer.cpp` is the
// only place that knows how a leaf is read or written.
struct DxilAddress {
    enum class Kind : uint8_t {
        None,
        // Function-local memory: `base` is a `[W x i32]*` image pointer in the
        // caller's private address space and `dynamic_words` adds a runtime word
        // index.
        Private,
        // Thread-group memory: same shape, address space 3.
        GroupShared,
        // A structured SRV/UAV: `base` is the logical element index.
        StructuredBuffer,
        // A raw/byte-address SRV/UAV: `base` is the byte address.
        RawBuffer,
        // Byte addressed, immutable and aligned by the upload allocator.
        ArgumentBlock,
    };

    Kind kind{Kind::None};
    luisa::dxil::ValueId handle{};         // buffer resource handle
    luisa::dxil::ValueId base{};           // image pointer | element index | byte address
    // Runtime index delta of a private/thread-group address, in 32-bit *words*:
    // every leaf of the memory layout is 4 or 8 bytes wide, so every dynamic
    // stride is a whole number of words.
    luisa::dxil::ValueId dynamic_words{};
    // Element stride of a structured buffer (zero when the buffer is addressed by
    // byte offset, i.e. a `void` or one-byte element).
    uint32_t stride{0u};
    // Compile-time byte offset folded by the aggregate walk that built this
    // address. The access engine is always called with an *absolute* offset, so a
    // `LOAD`/`STORE` passes `address.constant_bytes` (plus its own field offset)
    // and the aggregate recursion adds the member offsets on top of it.
    uint32_t constant_bytes{0u};
    // Proven alignment of `base` (the element/word start of a buffer, or the
    // declared alignment of a private/thread-group object).
    uint32_t alignment{1u};
    // Word count of the private/thread-group image `base` points at (the `[W x
    // i32]` object type), zero for a buffer address.
    uint32_t object_words{0u};
    // Layout used to decompose a value stored at this address.
    DxilLayoutKind layout{DxilLayoutKind::Memory};

    [[nodiscard]] bool valid() const noexcept { return kind != Kind::None; }
    [[nodiscard]] bool is_buffer() const noexcept {
        return kind == Kind::StructuredBuffer || kind == Kind::RawBuffer || kind == Kind::ArgumentBlock;
    }
    [[nodiscard]] bool is_memory() const noexcept {
        return kind == Kind::Private || kind == Kind::GroupShared;
    }
};

// One bound buffer argument: its handle plus the addressing form the resource
// plan chose for it (`byte_addressed` covers both the raw view used before DXIL
// 6.9 and the stride-1 structured view used afterwards).
struct DxilBufferResource {
    luisa::dxil::ValueId handle{};
    uint32_t stride{0u};
    uint32_t element_alignment{4u};
    bool byte_addressed{false};
};

class DxilCodegenContext {

public:
    // One emitted DXIL function: its XIR definition, its builder handle, and the
    // canonical reverse-post-order schedule of its reachable blocks.
    struct FunctionScope {
        const xir::Function *function{nullptr};
        const xir::FunctionDefinition *definition{nullptr};
        luisa::dxil::FunctionId function_id{};
        bool is_kernel{false};
        luisa::dxil::ValueId discarded{};
        luisa::vector<const xir::BasicBlock *> emission_order;
    };

    DxilCodegenContext(luisa::compute::Function ast_kernel,
                       const xir::Module *module,
                       const xir::FunctionDefinition &kernel,
                       const luisa::compute::ShaderOption &option,
                       const DxilTarget &target,
                       luisa::dxil::ShaderModel shader_model,
                       const DxilUniformPlan &uniforms,
                       const DxilResourcePlan &resources,
                       DxilRasterStage *raster_stage = nullptr) noexcept;

    // Runs the complete emission. Returns false when any phase failed; the
    // collected diagnostics then explain why.
    [[nodiscard]] bool emit() noexcept;

    [[nodiscard]] luisa::dxil::Builder &builder() noexcept { return _builder; }
    [[nodiscard]] luisa::span<const DxilDiagnostic> diagnostics() const noexcept {
        return {_diagnostics.data(), _diagnostics.size()};
    }
    [[nodiscard]] bool has_errors() const noexcept;

    // -----------------------------------------------------------------------
    // Emission phases. They are public so that the per-construct translation
    // units (function.cpp, instruction.cpp, buffer.cpp) can implement them
    // without exposing the builder state; they are never called from outside.
    // -----------------------------------------------------------------------

    // `function.cpp`: creates `void @main()`, its entry/exit/body blocks and
    // every resource declaration, then emits the entry prologue (handles,
    // dispatch metadata, bounds guard, allocas, uniform loads).
    [[nodiscard]] bool create_module_frame() noexcept;
    void declare_resources() noexcept;
    void emit_dispatch_metadata() noexcept;
    void emit_dispatch_bounds_guard() noexcept;
    [[nodiscard]] DxilAddress argument_block_address() noexcept;
    [[nodiscard]] bool defer_argument_projection(const xir::Value *value, DxilAddress address) noexcept;
    void emit_uniform_argument_loads() noexcept;
    void emit_raster_inputs(luisa::dxil::ValueId draw) noexcept;
    void emit_raster_return(const xir::Value *value) noexcept;
    [[nodiscard]] bool needs_discard_flag() const noexcept;
    [[nodiscard]] luisa::dxil::ValueId emit_is_pixel_helper_lane() noexcept;
    void emit_raster_discard() noexcept;
    [[nodiscard]] luisa::dxil::ValueId emit_raster_op(const xir::Instruction *inst) noexcept;
    // Declares every LOCAL alloca of the current function in its entry block and
    // every SHARED alloca as a zero-initialized address-space-3 global.
    void declare_allocas() noexcept;
    // Rounds a byte image up to whole 32-bit words (the alloca granularity).
    [[nodiscard]] static uint64_t builder_byte_array_size(uint32_t size) noexcept;
    // Collects the outlined callables reachable from the kernel in a
    // deterministic callee-before-caller order, then predeclares one internal
    // DXIL function (and its parameter values) for each of them.
    void collect_reachable_callables() noexcept;
    void declare_callable_functions() noexcept;
    // Declares the scope's blocks and PHI nodes, emits every block in the frozen
    // order and patches the PHI incoming edges afterwards.
    [[nodiscard]] bool emit_function_body(FunctionScope &scope) noexcept;

    // `emit.cpp`: block/value plumbing.
    void materialize_global_values(luisa::dxil::BlockId block) noexcept;
    void declare_xir_blocks() noexcept;
    void declare_phi_nodes() noexcept;
    void emit_block(const xir::BasicBlock *block) noexcept;
    void patch_phi_incoming() noexcept;
    [[nodiscard]] luisa::vector<const xir::BasicBlock *> compute_reverse_post_order(const xir::FunctionDefinition *definition) const noexcept;
    [[nodiscard]] luisa::dxil::ValueId emit_value(const xir::Value *value) noexcept;
    [[nodiscard]] luisa::dxil::ValueId emit_special_register(xir::DerivedSpecialRegisterTag tag) noexcept;
    [[nodiscard]] luisa::dxil::BlockId block_id(const xir::BasicBlock *block) noexcept;
    // Block that actually ends the emission of one XIR block. It differs from
    // `block_id` only when the emitter had to split a block (the bool store CAS
    // loop), and it is what a PHI incoming edge must name.
    [[nodiscard]] luisa::dxil::BlockId block_exit_id(const xir::BasicBlock *block) noexcept;
    // Starts a new DXIL block, records it as the current exit of `block`, and
    // continues emission there.
    [[nodiscard]] luisa::dxil::BlockId split_block_here(const xir::BasicBlock *block,
                                                       luisa::string_view name) noexcept;

    // `instruction.cpp`: returns the produced value (empty for statements).
    [[nodiscard]] luisa::dxil::ValueId emit_instruction_body(const xir::Instruction *instruction) noexcept;
    [[nodiscard]] luisa::dxil::ValueId emit_instruction(const xir::Instruction *instruction) noexcept;
    [[nodiscard]] luisa::dxil::ValueId emit_arithmetic(const xir::Instruction *instruction) noexcept;
    // `math.cpp` (M2c): rounding, transcendental and special math, bit
    // counting/rotation, boolean reductions, vector geometry/reductions and the
    // mixed/integer dot products. Every helper scalarizes its lanes first, so no
    // `dx.op.*` call ever carries a vector operand.
    [[nodiscard]] static bool is_math_arithmetic_op(xir::ArithmeticOp op) noexcept;
    [[nodiscard]] luisa::dxil::ValueId emit_math_arithmetic(const xir::Instruction *instruction) noexcept;
    // Exact C/C++ `fmod` for a binary16/binary32/binary64 `BINARY_MOD` result
    // (plan 04 §3.2 and §4): a software reduction, never `FRem`, in strict and
    // fast math mode alike.
    [[nodiscard]] luisa::dxil::ValueId emit_float_remainder(const xir::Instruction *instruction) noexcept;
    // `matrix.cpp` (M2c): component-wise matrix arithmetic, linear-algebra
    // multiply, transpose, determinant, inverse and the generalized matrix
    // outer product (plan 04 §3.4).
    [[nodiscard]] static bool is_matrix_arithmetic_op(xir::ArithmeticOp op) noexcept;
    [[nodiscard]] luisa::dxil::ValueId emit_matrix_arithmetic(const xir::Instruction *instruction) noexcept;
    // Column-wise `select` between two matrices (an SSA aggregate cannot be
    // selected by a scalar `select`).
    [[nodiscard]] luisa::dxil::ValueId emit_matrix_select(const xir::Instruction *instruction) noexcept;
    [[nodiscard]] luisa::dxil::ValueId emit_aggregate_op(const xir::Instruction *instruction) noexcept;
    [[nodiscard]] luisa::dxil::ValueId emit_cast(const xir::Instruction *instruction) noexcept;
    [[nodiscard]] luisa::dxil::ValueId emit_call(const xir::Instruction *instruction) noexcept;
    [[nodiscard]] luisa::dxil::ValueId emit_indexed_branch(const xir::Instruction *instruction) noexcept;
    void emit_return(const xir::Instruction *instruction) noexcept;
    void emit_unreachable(const xir::Instruction *instruction) noexcept;

    // -----------------------------------------------------------------------
    // `print_debug.cpp` (M4a): native printing, debug assertions and debug
    // out-of-range guards.
    // -----------------------------------------------------------------------

    // Appends one `(format, Type::structure(argument_types))` entry to the frozen
    // printer table and returns its index. The order is the emission order, which is
    // the deterministic reverse-post-order order of the XIR blocks: the host decodes
    // records with exactly this table (`DxilResult::printers`).
    [[nodiscard]] uint32_t register_printer(luisa::string_view format,
                                            const luisa::compute::Type *struct_type) noexcept;
    // The out-of-range reporter occupies printer slot 0 whenever the module has at
    // least one guardable access, so a debug shader always reports its violations
    // through the first entry of the host printer list (exactly like the legacy HLSL
    // path).
    [[nodiscard]] uint32_t ensure_oob_printer_index() noexcept;
    // Reserves one record of `align16(max(struct_alignment, 4) + struct_size)` bytes
    // from `_printCounter`, skips the store when the reservation leaves the 1 MiB
    // payload capacity, and otherwise zero-initializes the record, writes the printer
    // index at offset 0 and the Luisa-layout payload at
    // `max(struct_alignment, 4)`. Leaves the builder in the merge block and records
    // it as the exit of the current XIR block.
    void emit_print_record(uint32_t printer_index,
                           const luisa::compute::Type *struct_type,
                           luisa::span<const luisa::compute::Type *const> arg_types,
                           luisa::span<const luisa::dxil::ValueId> arg_values,
                           luisa::string_view block_prefix) noexcept;
    [[nodiscard]] luisa::dxil::ValueId emit_print(const xir::Instruction *instruction) noexcept;
    // A debug (`enable_debug_info`) assertion: prints
    // `LC assert failed[: message] at dispatch=(x,y,z)` and aborts the invocation by
    // branching to the kernel exit block. In a release shader it is the documented
    // no-op the dialect validator accepted.
    [[nodiscard]] luisa::dxil::ValueId emit_assert(const xir::Instruction *instruction) noexcept;
    // Debug-only runtime range checks. `emit_oob_guard` is `index >= bound`;
    // `emit_oob_guard_range` is `byte_bound < access_bytes || byte_offset >
    // byte_bound - access_bytes` (it delegates to `emit_oob_guard` for a one-byte
    // access). A violation prints an `LC OOB access` record and leaves through the
    // kernel exit block, so no invalid access ever reaches the GPU and no later side
    // effect of that invocation runs.
    void emit_oob_guard(luisa::dxil::ValueId index, luisa::dxil::ValueId bound,
                        uint32_t kind) noexcept;
    void emit_oob_guard_range(luisa::dxil::ValueId byte_offset, uint32_t access_bytes,
                              luisa::dxil::ValueId byte_bound, uint32_t kind) noexcept;
    // The runtime bound of one direct resource argument: its captured element count,
    // or the `_Global` trailer word of an unbound argument. Empty when the argument
    // has no bound at all (then no guard can be emitted for it).
    [[nodiscard]] luisa::dxil::ValueId
    emit_resource_oob_bound(const xir::Value *resource_value) noexcept;
    // Creates (and caches) `_printCounter`/`_printBuffer` handles at the current
    // build point. Called once in the kernel entry block
    // (`emit_dispatch_metadata`) and again in the entry block of every outlined
    // callable that can print, because a handle of `@main`'s entry block never
    // dominates an outlined callee.
    void materialize_printer_handles() noexcept;
    // Moves the deterministic printer table into the compile result.
    [[nodiscard]] auto take_printers() noexcept { return std::move(_printers); }

    // `buffer.cpp`
    [[nodiscard]] luisa::dxil::ValueId emit_buffer_read(const xir::Instruction *instruction) noexcept;
    void emit_buffer_write(const xir::Instruction *instruction) noexcept;
    [[nodiscard]] luisa::dxil::ValueId emit_cooperative_read(const xir::Instruction *instruction) noexcept;
    void emit_cooperative_write(const xir::Instruction *instruction) noexcept;
    [[nodiscard]] luisa::dxil::ValueId emit_resource_query(const xir::Instruction *instruction) noexcept;
    // Widens/truncates a buffer element index of any integer width to the `i32`
    // coordinate DXIL expects, using the *register* width of the index type (an
    // emulated 8-bit index is already a canonical 32-bit value).
    [[nodiscard]] luisa::dxil::ValueId normalize_buffer_index(luisa::dxil::ValueId index,
                                                              const luisa::compute::Type *index_type) noexcept;

    // -----------------------------------------------------------------------
    // `ray_query.cpp` (M4c): hardware DXR 1.1 inline ray query.
    // -----------------------------------------------------------------------
    // `RAY_TRACING_QUERY_ALL` / `RAY_TRACING_QUERY_ANY`: allocates the query
    // handle, traces the shifted ray and registers the per-query state under the
    // initializer *and* (through the single initializing store) under the object
    // it binds.
    [[nodiscard]] luisa::dxil::ValueId emit_ray_query_init(const xir::Instruction *instruction) noexcept;
    // `RAY_TRACING_TRACE_CLOSEST` (`SurfaceHit`) and `RAY_TRACING_TRACE_ANY`
    // (`bool`): one self-contained traversal whose proceed loop runs to
    // completion.
    [[nodiscard]] luisa::dxil::ValueId emit_ray_tracing_trace(const xir::Instruction *instruction) noexcept;
    // `ACCEL_SIZE` plus the `_MeshInst` instance-buffer accessors
    // (`RAY_TRACING_INSTANCE_TRANSFORM/_USER_ID/_VISIBILITY_MASK`).
    [[nodiscard]] luisa::dxil::ValueId emit_accel_query(const xir::Instruction *instruction) noexcept;
    // `RAY_TRACING_SET_INSTANCE_TRANSFORM/_VISIBILITY_MASK/_OPACITY/_USER_ID`.
    void emit_accel_write(const xir::Instruction *instruction) noexcept;
    // `RAY_QUERY_OBJECT_READ` / `RAY_QUERY_OBJECT_WRITE`: the stateful traversal
    // state machine of a `RayQuery` object.
    [[nodiscard]] luisa::dxil::ValueId emit_ray_query_object_read(const xir::Instruction *instruction) noexcept;
    void emit_ray_query_object_write(const xir::Instruction *instruction) noexcept;
    // The `Ray` record the shifted query representation reports: the traced origin
    // moved back by `direction * t_min`, the original `t_min`, the direction and
    // `committed_t + t_min` (`_RayQueryGetWorldRayT` / `_RayQueryGetObjectRayT`).
        [[nodiscard]] luisa::dxil::ValueId assemble_query_ray(
        const xir::Instruction *instruction,
        luisa::span<const luisa::dxil::ValueId> origin_lanes,
        luisa::span<const luisa::dxil::ValueId> direction_lanes,
        luisa::dxil::ValueId committed_t,
        luisa::dxil::ValueId tmin) noexcept;
    // The result aggregate of `instruction`, built from its leading members (the
    // trailing members stay zero). Used by the `SurfaceHit` / `CommittedHit` /
    // `AABBHit` records of the ray-query state machine.
    [[nodiscard]] luisa::dxil::ValueId assemble_query_result(const xir::Instruction *instruction,
                                                             luisa::span<const luisa::dxil::ValueId> members) noexcept;
    // `while (dx.op.rayQuery_Proceed(q)) {}` - the traversal-completion loop the
    // two direct traces need. Leaves the builder in the exit block and records it
    // as the exit of the block being emitted.
    void emit_ray_query_proceed_loop(luisa::dxil::ValueId query) noexcept;
    // State of one query object, or an empty state when `owner` is not a live
    // query of the current function.
    [[nodiscard]] const DxilRayQueryState *find_ray_query_state(const xir::Value *owner) noexcept;
    // TLAS / instance-stream handle of an `Accel` argument value.
    [[nodiscard]] luisa::dxil::ValueId accel_tlas_handle(const xir::Value *accel) noexcept;
    [[nodiscard]] luisa::dxil::ValueId accel_instance_handle(const xir::Value *accel) noexcept;
    // One `dx.op.allocateRayQuery` / `dx.op.rayQuery_*` call. Every inline
    // ray-query intrinsic records `DxilTargetFeatureMask::InlineRayQuery`, so a
    // cached or AOT artifact keeps advertising the device requirement it depends on.
    [[nodiscard]] luisa::dxil::ValueId emit_inline_ray_query_op(luisa::dxil::DxilOpCode op,
                                                               luisa::dxil::TypeId overload_type,
                                                               luisa::span<const luisa::dxil::ValueId> args) noexcept;

    // `indirect.cpp` (M3c): GPU-authored indirect dispatch records.
    //
    // `INDIRECT_DISPATCH_SET_COUNT` writes the 1-word count header and
    // `INDIRECT_DISPATCH_SET_KERNEL` writes one 7-word record
    // (`{dispatch_size.xyz, kernel_id, group_count.xyz}`) of the `uint` source ABI
    // the DX runtime already feeds to `ExecuteIndirect`. The slot capacity comes
    // from the compile-time binding of a captured buffer or from this argument's
    // `_Global` trailer word; it is never queried with `GetDimensions`, because a
    // root UAV descriptor carries no view size.
    void emit_indirect_dispatch_write(const xir::Instruction *instruction) noexcept;

    // `atomic.cpp` (M3b): buffer UAV and thread-group (TGSM) atomics.
    //
    // Integer operations use `dx.op.atomicBinOp`/`dx.op.atomicCompareExchange`
    // (buffer) or `atomicrmw`/`cmpxchg` on the address-space-3 word (shared).
    // Floating-point operations use the integer bit proxy: exact
    // `InterlockedExchange`/`CompareExchange` forms for EXCHANGE/COMPARE_EXCHANGE
    // and a raw-CFG compare-exchange loop for the arithmetic forms. 16-bit and
    // one-byte values update one masked sub-word of the containing 32-bit word.
    [[nodiscard]] luisa::dxil::ValueId emit_atomic(const xir::Instruction *instruction) noexcept;

    // `wave.cpp` (M3b): the complete wave/subgroup surface, `SYNCHRONIZE_BLOCK`,
    // the quad derivatives and the compute shader-execution-reorder no-op.
    // Returns the produced value (empty for the statement-only operations).
    [[nodiscard]] luisa::dxil::ValueId emit_thread_group_op(const xir::Instruction *instruction) noexcept;
    // One scalar cross-lane operation (`dx.op.wave*`). Every collective is
    // scalarized per lane (and per matrix column) before it reaches this helper,
    // because a DXIL wave intrinsic never takes a vector operand.
      [[nodiscard]] luisa::dxil::ValueId emit_wave_scalar_op(luisa::dxil::DxilOpCode op, luisa::dxil::TypeId overload_type,
                                                            luisa::span<const luisa::dxil::ValueId> args) noexcept;
      // `wave.cpp`: extracts bit `lane` (0..127) from a 4-word (`<4 x i32>`) ballot
      // mask value; a lane index outside [0, 128) yields false.
      [[nodiscard]] luisa::dxil::ValueId emit_ballot_bit_extract(luisa::dxil::ValueId mask_words,
                                                                 luisa::dxil::ValueId lane) noexcept;
      // `wave.cpp`: the exact 128-bit `lane < lid` mask of the current wave, with
      // every lane `>= lane_count` cleared to zero.
      [[nodiscard]] luisa::dxil::ValueId emit_warp_lane_mask_lt(luisa::dxil::ValueId lid,
                                                                luisa::dxil::ValueId lane_count) noexcept;
      // `wave.cpp`: builds the 128-bit `WARP_LANE_MASK_{EQ,GE,GT,LE,LT}` value from
      // the current lane index and wave lane count (unused lanes zeroed).
      [[nodiscard]] luisa::dxil::ValueId emit_warp_lane_mask(xir::DerivedSpecialRegisterTag tag,
                                                             luisa::dxil::ValueId lid,
                                                             luisa::dxil::ValueId lane_count) noexcept;
      // True when `_resources` declares any UAV: `SYNCHRONIZE_BLOCK` then has to fence
    // the block-level UAV writes of the other invocations as well.
    [[nodiscard]] bool has_uav_resources() const noexcept;

    // `clock.cpp`-equivalent (lives in `wave.cpp`): `dx.op.cycleCounterLegacy`
    // widened to the 64-bit kernel clock.
    [[nodiscard]] luisa::dxil::ValueId emit_clock(const xir::Instruction *instruction) noexcept;

    // `texture.cpp` (M3a): direct `Texture2D<T>`/`Texture3D<T>` arguments.
    [[nodiscard]] luisa::dxil::ValueId emit_texture_read(const xir::Instruction *instruction) noexcept;
    void emit_texture_write(const xir::Instruction *instruction) noexcept;
    [[nodiscard]] luisa::dxil::ValueId emit_texture_query(const xir::Instruction *instruction) noexcept;
    // The single texture-operation shape table shared by the dialect validator
    // and the emitter: dimension, explicit LOD, gradients, LOD clamp and whether
    // the sampler comes from explicit `(filter, address)` operands.
    struct TextureSampleShape {
        bool valid{false};
        bool bindless{false};
        bool is_2d{false};
        bool explicit_lod{false};
        bool gradients{false};
        bool lod_clamp{false};
        bool explicit_sampler{false};
    };
    [[nodiscard]] static TextureSampleShape texture_sample_shape(xir::ResourceQueryOp op) noexcept;
    // Emits one sampling operation from an already resolved texture and sampler
    // handle. `base` is the index of the coordinate operand (0 for a direct
    // texture, 2 for a bindless one, whose operands 0/1 are the array and slot).
    [[nodiscard]] luisa::dxil::ValueId emit_texture_sample(const xir::Instruction *instruction,
                                                          const TextureSampleShape &shape,
                                                          luisa::dxil::ValueId texture_handle,
                                                         luisa::dxil::ValueId sampler_handle,
                                                         uint32_t base,
                                                         const DxilResourceEntry *resource = nullptr) noexcept;

    // Configured-sampler handle: `idx = clamp(address, 0, 3) * 4 + clamp(filter, 0, 3)`
    // (address-major/filter-minor, `GlobalSamplers.cpp`). Constant selectors were
    // validated by the dialect, dynamic ones are saturated here.
    [[nodiscard]] luisa::dxil::ValueId emit_configured_sampler_handle(const xir::Instruction *instruction,
                                                                     const xir::Value *filter,
                                                                     const xir::Value *address) noexcept;
    // Slot-authored sampler selector (high 4 bits of a packed bindless word).
    [[nodiscard]] luisa::dxil::ValueId emit_packed_sampler_handle(const xir::Instruction *instruction,
                                                                 const xir::Value *slot,
                                                                 luisa::dxil::ValueId selector) noexcept;

    // `bindless.cpp` (M3a): bindless slot-table resolution, reads, size queries
    // and sampling.
    [[nodiscard]] luisa::dxil::ValueId emit_bindless_read(const xir::Instruction *instruction) noexcept;
    [[nodiscard]] luisa::dxil::ValueId emit_bindless_query(const xir::Instruction *instruction) noexcept;
    // One word of the bindless argument's slot table (`StructuredBuffer<uint>`,
    // stride 4): word `index` of the table, i.e. `slot * 3 + word` for a mixed
    // layout and word 0 for a typed one.
    [[nodiscard]] luisa::dxil::ValueId emit_bindless_table_word(const xir::Instruction *instruction,
                                                               luisa::dxil::ValueId table_handle,
                                                               luisa::dxil::ValueId element_index) noexcept;
    // Global-heap descriptor index of one bindless slot, plus (for a packed
    // texture word) the slot-authored sampler selector.
    struct BindlessDescriptor {
        luisa::dxil::ValueId descriptor_index{};
        luisa::dxil::ValueId sampler_selector{};
        bool non_uniform{false};
    };
    [[nodiscard]] BindlessDescriptor emit_bindless_descriptor(const xir::Instruction *instruction,
                                                             const DxilResourceEntry &entry,
                                                             DxilResourceKind heap_kind) noexcept;
    // Resolved heap descriptor handle (`create_resource_handle` + SM 6.6+
    // `annotate_handle`) of one bindless descriptor index.
    [[nodiscard]] luisa::dxil::ValueId emit_bindless_handle(const xir::Instruction *instruction,
                                                            DxilResourceKind heap_kind,
                                                            luisa::dxil::ValueId descriptor_index,
                                                            bool non_uniform) noexcept;
    // Uniformity of one XIR value inside the function that owns `instruction`
    // (`xir::UniformityAnalysis`, plan 04 §6.3). An explicit `access.uniform` hint
    // is a contract, not a proof: the analysis still has the last word.
    [[nodiscard]] bool value_is_uniform(const xir::Instruction *instruction,
                                        const xir::Value *value) noexcept;

    // Recursive physical-storage access engine. `byte_offset` is an absolute
    // compile-time byte offset relative to the address `base` (never folded into
    // `address`, which only describes the addressing form).
    [[nodiscard]] luisa::dxil::ValueId emit_load_value(const DxilAddress &address,
                                                       const luisa::compute::Type *type,
                                                       uint32_t byte_offset) noexcept;
    void emit_store_value(const DxilAddress &address,
                          const luisa::compute::Type *type,
                          luisa::dxil::ValueId value,
                          uint32_t byte_offset) noexcept;
    // One scalar leaf.
    [[nodiscard]] luisa::dxil::ValueId emit_load_scalar(const DxilAddress &address,
                                                        const luisa::compute::Type *scalar,
                                                        uint32_t byte_offset) noexcept;
    void emit_store_scalar(const DxilAddress &address,
                           const luisa::compute::Type *scalar,
                           luisa::dxil::ValueId value,
                           uint32_t byte_offset) noexcept;
    // One aligned 32-bit word of the same storage (used by boolean byte access and
    // by the resource-size trailer).
    [[nodiscard]] luisa::dxil::ValueId emit_load_word(const DxilAddress &address,
                                                      uint32_t byte_offset) noexcept;
    void emit_store_word(const DxilAddress &address, uint32_t byte_offset,
                         luisa::dxil::ValueId word) noexcept;
    // Word pointer (`i32*`) of a private/thread-group address at `byte_offset`,
    // which must be 4-byte aligned (the memory layout guarantees it).
    [[nodiscard]] luisa::dxil::ValueId emit_word_pointer(const DxilAddress &address,
                                                         uint32_t byte_offset) noexcept;

    // -----------------------------------------------------------------------
    // M4d-1: the 8-bit integer register contract
    // -----------------------------------------------------------------------
    //
    // With `target.emulate_8bit` every `int8_t`/`uint8_t` SSA value is an `i32`
    // (or `<N x i32>`) that is *canonical*:
    //  * `int8_t`  -> `(v << 24) >>a 24`, i.e. the value is a sign extension of its
    //    low eight bits and lies in [-128, 127];
    //  * `uint8_t` -> `v & 0xff`, i.e. the value is a zero extension of its low
    //    eight bits and lies in [0, 255].
    // Every operation that can leave the canonical range re-normalizes through this
    // helper, which makes the invariant the single statement the whole emitter
    // relies on. A native `i8` value is canonical by construction, so in SM 6.9 mode
    // the helper is the identity.
    [[nodiscard]] luisa::dxil::ValueId normalize_emulated_i8(luisa::dxil::ValueId value,
                                                            const luisa::compute::Type *type) noexcept;
    // Converts a 32-bit working value (an intrinsic result, a memory word) into the
    // register form of an 8-bit type: a canonical sign/zero extension when emulated,
    // a `trunc` to `i8` when the type is native.
    [[nodiscard]] luisa::dxil::ValueId narrow_working_to_register(luisa::dxil::ValueId value,
                                                                 const luisa::compute::Type *type) noexcept;
    // Widens the register form of an 8-bit value to a 32-bit working value, exactly
    // preserving the canonical extension (`sext` for `int8_t`, `zext` for
    // `uint8_t`). A non-8-bit value is returned unchanged.
    [[nodiscard]] luisa::dxil::ValueId widen_8bit_to_word(luisa::dxil::ValueId value,
                                                         const luisa::compute::Type *type) noexcept;
    // True when 8-bit values are native `i8` registers (SM 6.9 mode).
    [[nodiscard]] bool native_8bit() const noexcept { return !_target.emulate_8bit; }

    // -----------------------------------------------------------------------
    // M4d-2: the software BF16 <-> binary32 conversion pair
    // -----------------------------------------------------------------------
    //
    // DXIL has no `bfloat16_t`: a `bfloat16` SSA value is a plain `i16` (or
    // `<N x i16>`) holding the exact 16-bit BF16 payload. Every arithmetic and math
    // operation therefore widens to binary32, computes there and narrows back, which
    // is exact (BF16 is a strict subset of binary32) and needs no shader-model
    // feature beyond the 16-bit register the payload already uses.
    //
    // `emit_bf16_to_f32` widens lane by lane:
    //   `zext i16 -> i32`, `shl 16`, `bitcast i32 -> f32`
    // - bit-exact for every input, including -0.0 and a signing/payload NaN.
    //
    // `emit_f32_to_bf16` narrows lane by lane with exact IEEE-754 round-to-nearest
    // (ties to even) and quiet-NaN preservation:
    //   `u = bitcast f32`; `is_nan = |u| > 0x7f800000`;
    //   `hi = u >> 16`; `qnan = hi | 0x0040`; `lsb = hi & 1`;
    //   `rounded = (u + 0x7fff + lsb) >> 16`;
    //   `result = is_nan ? qnan : rounded`
    // The `+0x7fff +lsb` form is the standard RNE narrowing: it can never carry a
    // NaN into infinity (the NaN branch short-circuits it), and it rounds an exact
    // tie to the even 16-bit mantissa.
    [[nodiscard]] luisa::dxil::ValueId emit_bf16_to_f32(luisa::dxil::ValueId value,
                                                        const luisa::compute::Type *bf16_type) noexcept;
    [[nodiscard]] luisa::dxil::ValueId emit_f32_to_bf16(luisa::dxil::ValueId value,
                                                        const luisa::compute::Type *bf16_type) noexcept;
    // Adds one device capability the emitted module really depends on (used by the
    // intrinsics whose requirement is decided at the call site, e.g. the SM 6.4 dot
    // products).
    void record_required_feature(DxilTargetFeatureMask feature) noexcept {
        _required_features |= feature;
    }
    // The shader model this module is emitted for (the minimum the reachable XIR
    // really needs, never the device maximum).
    [[nodiscard]] luisa::dxil::ShaderModel shader_model() const noexcept { return _shader_model; }
    // Writes one byte of an aligned 32-bit word of a *buffer* through a masked
    // compare-exchange loop, so concurrent writers of neighbouring bytes never
    // clobber each other. `byte_value` is the 0..255 image of the byte.
    void emit_buffer_byte_store(const DxilAddress &address, uint32_t byte_offset,
                                luisa::dxil::ValueId byte_value) noexcept;

    // -----------------------------------------------------------------------
    // Helpers shared by the translation units.
    // -----------------------------------------------------------------------
    void add_error(luisa::string_view stage, luisa::string message) noexcept;
    void add_error_at(const xir::Instruction *instruction, luisa::string message) noexcept;

    static constexpr uint32_t kRayQueryScratchWords = 16u;
    [[nodiscard]] luisa::dxil::ValueId ray_query_scratch_alloca() const noexcept {
        return _ray_query_scratch_alloca;
    }
    [[nodiscard]] const DxilResourcePlan &resources() const noexcept { return _resources; }
    [[nodiscard]] const DxilUniformPlan &uniforms() const noexcept { return _uniforms; }
    [[nodiscard]] DxilTypePlan &types() noexcept { return _types; }
    [[nodiscard]] const DxilTarget &target() const noexcept { return _target; }
    [[nodiscard]] luisa::uint3 block_size() const noexcept { return _block_size; }
    [[nodiscard]] FunctionScope *current_scope() noexcept { return _current_scope; }
    // Wave size the emitted module really asks for (`WaveSize` metadata): the
    // kernel-declared `allowed_warp_size()` when the target can honour it,
    // otherwise the device default. Empty when the module carries no metadata.
    [[nodiscard]] luisa::optional<luisa::dxil::WaveSize> wave_size() const noexcept {
        return _wave_size;
    }
    // Target requirements the emitted module really depends on (wave operations,
    // 64-bit atomics, wave-size control). Reported through
    // `DxilResult::required_target_features`.
    [[nodiscard]] DxilTargetFeatureMask required_target_features() const noexcept {
        return _required_features;
    }
    // Records that the module contains a `dx.op.unary` `Exp`/`Log`, which forces
    // the float32 denorm mode to `Any` (see `emit()` for the driver reason).
    void mark_uses_exp_or_log() noexcept { _uses_exp_or_log = true; }

    // -----------------------------------------------------------------------
    // Strict versus fast math policy (plan 04 §4)
    // -----------------------------------------------------------------------
    //
    // `strict_math()` is true for every compile without `enable_fast_math`. Such a
    // compile installs `set_disable_math_refactoring(true)` and marks the source
    // operations and component expansions that must survive the optimizer with
    // DXIL `precise` metadata; it never attaches a fast-math flag to an operation.
    [[nodiscard]] bool strict_math() const noexcept { return !_option.enable_fast_math; }
    // Attaches DXIL `precise` metadata (a no-op in a fast-math compile).
    void mark_precise(luisa::dxil::ValueId value) noexcept {
        if (strict_math() && static_cast<bool>(value)) { _builder.mark_precise(value); }
    }
    // Marks `value` precise and returns it, for the "produce and protect" idiom.
    [[nodiscard]] luisa::dxil::ValueId strict(luisa::dxil::ValueId value) noexcept {
        mark_precise(value);
        return value;
    }

    // Convert between the register representation (`bool` = i1) and the memory
    // representation (`bool` = i32) of one Luisa value type, recursively.
    [[nodiscard]] luisa::dxil::ValueId to_memory_value(const luisa::compute::Type *type,
                                                      luisa::dxil::ValueId value) noexcept;
    [[nodiscard]] luisa::dxil::ValueId to_register_value(const luisa::compute::Type *type,
                                                        luisa::dxil::ValueId value) noexcept;

    // Assembles a vector value from one builder value per lane. A scalar result
    // returns the single lane unchanged.
    [[nodiscard]] luisa::dxil::ValueId assemble_lanes(const luisa::compute::Type *type,
                                                     luisa::span<const luisa::dxil::ValueId> lanes) noexcept;
    [[nodiscard]] luisa::dxil::ValueId assemble_lanes(luisa::dxil::TypeId vector_type,
                                                     luisa::span<const luisa::dxil::ValueId> lanes) noexcept;
    // Aggregate insertion helper: `insertvalue` at one index path, fail-closed.
    [[nodiscard]] luisa::dxil::ValueId insert_value_at(luisa::dxil::ValueId aggregate,
                                                       luisa::dxil::ValueId value,
                                                       uint32_t index) noexcept;
    [[nodiscard]] luisa::dxil::ValueId extract_value_at(luisa::dxil::ValueId aggregate,
                                                        uint32_t index) noexcept;

private:
    luisa::compute::Function _ast_kernel;
    // The module the emitted kernel belongs to: the debug policy helpers walk it to
    // decide whether any printer resource is needed at all.
    const xir::Module *_module{nullptr};
    const xir::FunctionDefinition &_kernel;
    DxilRasterStage *_raster;
    const luisa::compute::ShaderOption &_option;
    const DxilTarget &_target;
    // Minimum shader model the reachable XIR really requires (plan 00 §3.1).
    luisa::dxil::ShaderModel _shader_model;
    const DxilUniformPlan &_uniforms;
    const DxilResourcePlan &_resources;

    // Target requirements the emitted module accumulated while lowering it. It is
    // declared before the type plan because the plan records a capability bit when it
    // materializes the corresponding type (`Native16Bit`, `Float64`, `Native8Bit`).
    DxilTargetFeatureMask _required_features{DxilTargetFeatureMask::None};

    luisa::dxil::Builder _builder;
    DxilTypePlan _types;
    luisa::vector<DxilDiagnostic> _diagnostics;
    luisa::uint3 _block_size{0u, 0u, 0u};
    // Effective wave size of this compile (M3b).
    luisa::optional<luisa::dxil::WaveSize> _wave_size{};

    luisa::dxil::FunctionId _entry_function{};
    luisa::dxil::BlockId _entry_block{};
    luisa::dxil::BlockId _exit_block{};
    luisa::dxil::BlockId _body_block{};

    // Declared resources and their entry-cached handles.
    luisa::dxil::ResourceId _dsp_c_resource{};
    luisa::dxil::ResourceId _global_resource{};
    bool _has_global_resource{false};
    luisa::dxil::ValueId _dsp_c_handle{};
    luisa::dxil::ValueId _global_handle{};
    // The fixed 16-entry sampler heap (`s0`, space 1), declared only when a
    // reachable sampling instruction exists.
    luisa::dxil::ResourceId _sampler_heap_resource{};
    bool _has_sampler_heap{false};
    // M4a: the two printer UAVs (`u` registers, space 0), declared only when
    // `_resources.has_printers`. `_print_buffer_handle` is the raw byte-address view
    // the records are written through; `_print_counter_handle` the atomic bump
    // allocator.
    luisa::dxil::ResourceId _print_counter_resource{};
    luisa::dxil::ResourceId _print_buffer_resource{};
    bool _has_printer_resources{false};
    luisa::dxil::ValueId _print_counter_handle{};
    luisa::dxil::ValueId _print_buffer_handle{};
    // Deterministic print registration table, in emission order.
    vstd::vector<std::pair<vstd::string, luisa::compute::Type const *>> _printers;
    // Printer slot of the `LC OOB access` report (slot 0 when the module has any
    // guardable access).
    luisa::optional<uint32_t> _oob_printer_index;
    luisa::unordered_map<size_t, luisa::dxil::ResourceId> _argument_resources;
    luisa::unordered_map<size_t, luisa::dxil::ValueId> _argument_handles;
    // M4c: acceleration-structure descriptors and handles, keyed by AST argument
    // index. A read-only accel owns a TLAS SRV *and* an instance-buffer SRV, which
    // is why they cannot share `_argument_resources`/`_argument_handles`.
    luisa::unordered_map<size_t, luisa::dxil::ResourceId> _accel_tlas_resources;
    luisa::unordered_map<size_t, luisa::dxil::ResourceId> _accel_inst_resources;
    luisa::unordered_map<size_t, luisa::dxil::ValueId> _accel_tlas_handles;
    luisa::unordered_map<size_t, luisa::dxil::ValueId> _accel_inst_handles;
    // Live inline-ray-query objects of the *current* function, keyed by the XIR
    // value that owns one: the `RAY_TRACING_QUERY_ALL/ANY` initializer and (for the
    // alloca form) the LOCAL object it is stored into.
    luisa::unordered_map<const xir::Value *, DxilRayQueryState> _ray_queries;
    // Entry-block "not terminated" flag of every query initializer of the current
    // function, pre-declared by `declare_allocas()` (LLVM requires an alloca in the
    // function entry block, and the entry block is already terminated when the
    // initializer is emitted).
    luisa::unordered_map<const xir::Instruction *, luisa::dxil::ValueId> _ray_query_proceed_slots;
    luisa::dxil::ValueId _ray_query_scratch_alloca{};
    luisa::dxil::ValueId _coop_scratch_a{};
    luisa::dxil::ValueId _coop_scratch_b{};
    uint32_t _coop_scratch_dim{0u};
    // Global bindless descriptor heaps keyed by `DxilResourceKind` (the three
    // `Bindless*Heap` enumerators).
    luisa::unordered_map<uint32_t, luisa::dxil::ResourceId> _bindless_heap_resources;
    // Direct texture declarations/handles, keyed by AST argument index. A
    // READ_WRITE texture has distinct SRV and UAV resources and handles.
    luisa::unordered_map<size_t, luisa::dxil::ResourceId> _texture_resources;
    luisa::unordered_map<size_t, luisa::dxil::ValueId> _texture_handles;
    luisa::unordered_map<size_t, luisa::dxil::ValueId> _texture_uav_handles;
    luisa::unordered_map<const xir::Value *, size_t> _resource_argument_indices;
    luisa::unordered_map<const xir::Value *, DxilBufferResource> _buffer_resources;
    // Intraprocedural uniformity proofs, cached per XIR function.
    luisa::unordered_map<const xir::Function *, xir::UniformityAnalysis> _uniformity;

    // Dispatch metadata and global thread ids, materialized once.
    luisa::dxil::ValueId _dispatch_size[3]{};
    luisa::dxil::ValueId _kernel_id{};
    luisa::dxil::ValueId _thread_id[3]{};


    // Value/block maps.
    luisa::unordered_map<const xir::Value *, luisa::dxil::ValueId> _values;
    luisa::unordered_map<const xir::Value *, DxilAddress> _addresses;
    luisa::unordered_map<const xir::BasicBlock *, luisa::dxil::BlockId> _blocks;
    luisa::unordered_map<const xir::BasicBlock *, luisa::dxil::BlockId> _block_exits;
    luisa::unordered_map<uint32_t, luisa::dxil::ValueId> _special_registers;
    luisa::vector<const xir::BasicBlock *> _emission_order;
    // Block of the XIR block currently being emitted (its split chain entry).
    const xir::BasicBlock *_current_xir_block{nullptr};
    // Per-XIR-basic-block cache of resolved bindless descriptors, typed slot
    // bases, and resource handles. Cleared on entry and exit of `emit_block`
    // so cached SSA handles stay strictly dominated within one XIR basic block.
    struct BindlessDescriptorCacheEntry {
        size_t ast_arg_index{0u};
        DxilResourceKind heap_kind{DxilResourceKind::BindlessBufferHeap};
        const xir::Value *slot_operand{nullptr};
        BindlessDescriptor descriptor{};
    };
    struct BindlessTypedBaseCacheEntry {
        size_t ast_arg_index{0u};
        luisa::dxil::ValueId base_index{};
    };
    struct BindlessHandleCacheEntry {
        DxilResourceKind heap_kind{DxilResourceKind::BindlessBufferHeap};
        luisa::dxil::ValueId descriptor_index{};
        bool non_uniform{false};
        luisa::dxil::ValueId handle{};
    };
    luisa::vector<BindlessDescriptorCacheEntry> _block_bindless_descriptors;
    luisa::vector<BindlessTypedBaseCacheEntry> _block_bindless_typed_bases;
    luisa::vector<BindlessHandleCacheEntry> _block_bindless_handles;
    void clear_block_bindless_cache() noexcept;

    // Declared allocas of the current function.
    luisa::unordered_map<const xir::Value *, DxilAddress> _allocas;
    luisa::unordered_map<const xir::Instruction *, DxilAddress> _extract_scratch_allocas;
    uint64_t _shared_memory_bytes{0u};
    uint32_t _shared_global_count{0u};

    // Multi-function emission state (M2a). `_reachable_callables` is frozen in
    // callee-before-caller order; `_function_ids` is filled by the predeclaration
    // pass so any call site (kernel or callable) resolves before any body exists.
    luisa::vector<const xir::CallableFunction *> _reachable_callables;
    luisa::unordered_map<const xir::Function *, luisa::dxil::FunctionId> _function_ids;
    luisa::vector<FunctionScope> _callable_scopes;
    FunctionScope *_current_scope{nullptr};

    bool _succeeded{false};
    // Set by `MathEmit::unary` whenever the module gains a `dx.op.unary`
    // `Exp`/`Log`; the denorm mode is decided after all bodies are emitted.
    bool _uses_exp_or_log{false};
};

}// namespace lc::dxil