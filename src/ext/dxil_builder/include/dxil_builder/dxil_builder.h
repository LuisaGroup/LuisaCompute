#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include <luisa/core/basic_types.h>
#include <luisa/core/concepts.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include <dxil_builder/dxil_config.h>
#include <dxil_builder/dxil_opcodes.h>
#include <dxil_builder/dxil_options.h>
#include <dxil_builder/dxil_resources.h>
#include <dxil_builder/dxil_types.h>

namespace luisa::dxil {

// Stateful, single-module SSA IR builder for DXIL, modeled after spv::Builder
// and following the lc_api conventions:
//   * one instance owns one module (luisa::unique_ptr<Impl> PImpl, noncopyable),
//   * every public method is noexcept and value-returning methods are
//     [[nodiscard]],
//   * failures are reported through structured result objects
//     (BuildResult / ValidationResult / DisassembleResult) instead of exceptions,
//   * only luisa::* containers/types appear in the public surface.
//
// The canonical DXIL target triple ("dxil-ms-dx") and data layout
// ("e-m:e-p:32:32-i1:32-i8:8-i16:16-i32:32-i64:64-f16:16-f32:32-f64:64-n8:16:32:64")
// are installed by the constructor.
class LUISA_DXIL_BUILDER_API Builder : public luisa::concepts::Noncopyable {

public:
    // =======================================================================
    // 4.1 Lifecycle & target configuration
    // =======================================================================

    explicit Builder(ShaderModel model, luisa::string_view module_name = "luisa_dxil") noexcept;
    ~Builder() noexcept;
    Builder(Builder &&) noexcept;
    Builder &operator=(Builder &&) noexcept;

    // Target / shader model / global flags
    [[nodiscard]] ShaderModel shader_model() const noexcept;
    // Canonical DXIL data layout installed by the constructor.
    [[nodiscard]] static luisa::string_view default_data_layout() noexcept;
    void set_validator_version(uint32_t major, uint32_t minor) noexcept;
    void set_use_min_precision(bool enable) noexcept;        // native 16-bit (false on SM 6.2+) vs min-precision (true)
    void set_disable_math_refactoring(bool disable) noexcept;// IEEE strictness / no-fast-math
    void set_all_resources_bound(bool enable) noexcept;
    void set_resources_may_alias(bool enable) noexcept;
    void set_denorm_mode(DenormMode mode) noexcept;
    void set_auto_binding_space(uint32_t space) noexcept;// for lib_6_* auto-binding
    void set_data_layout(luisa::string_view dl) noexcept;// defaults to the DXIL canonical data layout

    // Entry point & stage properties
    void set_entry_function(FunctionId fn, luisa::string_view export_name = {}) noexcept;
    void set_compute_props(luisa::uint3 num_threads,
                           luisa::optional<WaveSize> wave_size = luisa::nullopt) noexcept;
    void set_compute_props(uint32_t num_threads_x, uint32_t num_threads_y, uint32_t num_threads_z,
                           luisa::optional<WaveSize> wave_size = luisa::nullopt) noexcept;
    void set_pixel_props(const PixelShaderProps &props) noexcept;
    void set_geometry_props(const GeometryShaderProps &props) noexcept;
    void set_hull_props(const HullShaderProps &props, FunctionId patch_constant_fn) noexcept;
    void set_domain_props(const DomainShaderProps &props) noexcept;
    void set_mesh_props(const MeshShaderProps &props) noexcept;
    void set_amplification_props(const AmplificationShaderProps &props) noexcept;
    void set_ray_tracing_entry_props(FunctionId fn, const RayTracingProps &props) noexcept;// lib_6_3+
    void add_subobject(const SubobjectDesc &subobject) noexcept;                           // DXR state subobjects

    // =======================================================================
    // 4.2 Type constructors (mirrors spv::Builder::make*Type)
    // =======================================================================

    [[nodiscard]] TypeId make_void_type() noexcept;
    [[nodiscard]] TypeId make_bool_type() noexcept;                             // i1
    [[nodiscard]] TypeId make_int_type(uint32_t bit_width) noexcept;            // i8, i16, i32, i64
    [[nodiscard]] TypeId make_float_type(uint32_t bit_width) noexcept;          // half (16), float (32), double (64)
    [[nodiscard]] TypeId make_vector_type(TypeId elem, uint32_t count) noexcept;// <= 4; legalized by Scalarizer
    [[nodiscard]] TypeId make_array_type(TypeId elem, uint64_t count) noexcept;
    [[nodiscard]] TypeId make_pointer_type(TypeId pointee,
                                           AddressSpace addr_space = AddressSpace::Default) noexcept;
    [[nodiscard]] TypeId make_struct_type(luisa::span<const TypeId> members,
                                          luisa::string_view name = {},
                                          bool is_packed = false) noexcept;
    [[nodiscard]] TypeId make_struct_type_with_annotations(luisa::span<const StructFieldDesc> fields,
                                                           luisa::string_view name) noexcept;// populates DxilTypeSystem
    [[nodiscard]] TypeId make_function_type(TypeId ret_type,
                                            luisa::span<const TypeId> param_types) noexcept;

    // DXIL built-in opaque/aggregate types (cached from hlsl::OP)
    [[nodiscard]] TypeId handle_type() noexcept;                  // %dx.types.Handle
    [[nodiscard]] TypeId resource_properties_type() noexcept;     // %dx.types.ResourceProperties (SM 6.6+)
    [[nodiscard]] TypeId res_ret_type(TypeId elem_type) noexcept; // %dx.types.ResRet.<ty>
    [[nodiscard]] TypeId cbuf_ret_type(TypeId elem_type) noexcept;// %dx.types.CBufRet.<ty>
    [[nodiscard]] TypeId dimensions_type() noexcept;              // %dx.types.Dimensions
    [[nodiscard]] TypeId split_double_type() noexcept;            // %dx.types.splitdouble

    // =======================================================================
    // 4.3 Constants & globals
    // =======================================================================

    [[nodiscard]] ValueId make_bool_constant(bool value) noexcept;
    [[nodiscard]] ValueId make_int_constant(uint32_t bit_width, uint64_t value, bool is_signed = false) noexcept;
    [[nodiscard]] ValueId make_float16_constant(luisa::half value) noexcept;
    [[nodiscard]] ValueId make_float16_bits_constant(uint16_t ieee754_bits) noexcept;
    // Bit-exact IEEE-754 constant constructors: the sign of -0.0, the +/-inf
    // exponents and the *payload* of a quiet/signalling NaN are preserved
    // verbatim (no host FPU round trip, no NaN canonicalization).
    [[nodiscard]] ValueId make_float32_bits_constant(uint32_t ieee754_bits) noexcept;
    [[nodiscard]] ValueId make_float64_bits_constant(uint64_t ieee754_bits) noexcept;
    // Value-passing variants; they reinterpret the host bits with std::memcpy,
    // so they are bit-exact as well (NaN payloads / -0.0 survive).
    [[nodiscard]] ValueId make_float_constant(float value) noexcept;
    [[nodiscard]] ValueId make_double_constant(double value) noexcept;
    [[nodiscard]] ValueId make_undef(TypeId type) noexcept;
    [[nodiscard]] ValueId make_null_constant(TypeId type) noexcept;// zeroinitializer
    [[nodiscard]] ValueId make_struct_constant(TypeId struct_type, luisa::span<const ValueId> elements) noexcept;
    [[nodiscard]] ValueId make_array_constant(TypeId array_type, luisa::span<const ValueId> elements) noexcept;
    [[nodiscard]] ValueId make_vector_constant(luisa::span<const ValueId> elements) noexcept;

    // Groupshared (addrspace 3) and static constant globals (addrspace 0)
    [[nodiscard]] ValueId add_group_shared_global(TypeId type, luisa::string_view name, uint32_t align = 0u) noexcept;
    [[nodiscard]] ValueId add_static_global(TypeId type, luisa::string_view name,
                                            ValueId initializer = {}, bool is_constant = false,
                                            uint32_t align = 0u) noexcept;

    // =======================================================================
    // 4.4 Resources, signatures & root signatures
    // =======================================================================

    // Resource declarations -> registers in DxilModule + creates global resource symbol
    [[nodiscard]] ResourceId add_cbuffer(const CBufferDesc &desc) noexcept;
    [[nodiscard]] ResourceId add_srv(const SRVDesc &desc) noexcept;
    [[nodiscard]] ResourceId add_uav(const UAVDesc &desc) noexcept;
    [[nodiscard]] ResourceId add_sampler(const SamplerDesc &desc) noexcept;

    // Handle creation (low-level DXIL; DxilLowerCreateHandleForLib finalizes bindings & IDs).
    // Supports SM 6.0-6.5 (CreateHandle / CreateHandleForLib) and SM 6.6+
    // (CreateHandleFromBinding / CreateHandleFromHeap + AnnotateHandle).
    [[nodiscard]] ValueId create_resource_handle(ResourceId resource, ValueId array_index = {},
                                                 bool non_uniform = false) noexcept;
    [[nodiscard]] ValueId create_handle_from_heap(ValueId heap_index, bool is_sampler_heap,
                                                  bool non_uniform = false) noexcept;
    [[nodiscard]] ValueId annotate_handle(ValueId handle, const ResourcePropertiesDesc &props) noexcept;

    // Shader I/O signatures (for vs/ps/gs/hs/ds/ms; computes don't need I/O signatures)
    [[nodiscard]] uint32_t add_input_signature_element(const SignatureElementDesc &desc) noexcept;
    [[nodiscard]] uint32_t add_output_signature_element(const SignatureElementDesc &desc) noexcept;
    [[nodiscard]] uint32_t add_patch_constant_signature_element(const SignatureElementDesc &desc) noexcept;
    [[nodiscard]] bool pack_signatures() noexcept;// invokes hlsl::AllocateDxilInputOutputs

    // Root signature (raw serialized bytes OR structured descriptor)
    void set_serialized_root_signature(luisa::span<const std::byte> bytes) noexcept;
    [[nodiscard]] bool set_root_signature(const RootSignatureDesc &desc) noexcept;

    // =======================================================================
    // 4.5 Functions, basic blocks & control flow
    // =======================================================================

    [[nodiscard]] FunctionId make_function(TypeId fn_type, luisa::string_view name,
                                           Linkage linkage = Linkage::Internal,
                                           bool always_inline = false) noexcept;
    [[nodiscard]] ValueId function_param(FunctionId fn, uint32_t index) const noexcept;

    [[nodiscard]] BlockId make_block(FunctionId fn, luisa::string_view name = {}) noexcept;
    void set_build_point(BlockId block) noexcept;
    [[nodiscard]] BlockId build_point() const noexcept;
    [[nodiscard]] bool is_current_block_terminated() const noexcept;

    // Terminators & PHI
    void create_branch(BlockId target) noexcept;
    void create_cond_branch(ValueId cond, BlockId true_block, BlockId false_block) noexcept;
    [[nodiscard]] ValueId create_switch(ValueId cond, BlockId default_block, uint32_t num_cases_hint = 0u) noexcept;
    void add_switch_case(ValueId switch_inst, ValueId case_const, BlockId target) noexcept;
    void create_return(ValueId value = {}) noexcept;
    void create_unreachable() noexcept;

    [[nodiscard]] ValueId create_phi(TypeId type, uint32_t reserved_incoming = 2u,
                                     luisa::string_view name = {}) noexcept;
    void add_phi_incoming(ValueId phi, ValueId value, BlockId pred_block) noexcept;

    // Loop metadata helpers (e.g. [unroll], [unroll(N)], [loop] consumed by the
    // DXIL loop unroll pass).
    void attach_loop_unroll_metadata(BlockId latch_block, LoopUnrollHint hint, uint32_t count = 0u) noexcept;

    // =======================================================================
    // 4.6 SSA instructions & dx.op.* intrinsic builders
    // =======================================================================

    // Fast-math & precise control (mirrors SpvBuilder precision tracking)
    void set_default_fast_math_flags(FastMathFlags flags) noexcept;
    void mark_precise(ValueId value) noexcept;// emits precise metadata propagated by DxilPrecisePropagatePass

    // Core LLVM SSA operations (delegating to the internal IRBuilder)
    [[nodiscard]] ValueId create_alloca(TypeId type, ValueId array_size = {}, uint32_t align = 0u,
                                        luisa::string_view name = {}) noexcept;
    [[nodiscard]] ValueId create_load(ValueId ptr, uint32_t align = 0u, bool is_volatile = false,
                                      luisa::string_view name = {}) noexcept;
    void create_store(ValueId val, ValueId ptr, uint32_t align = 0u, bool is_volatile = false) noexcept;
    [[nodiscard]] ValueId create_gep(TypeId elem_type, ValueId ptr, luisa::span<const ValueId> indices,
                                     bool in_bounds = true) noexcept;
    [[nodiscard]] ValueId create_bin_op(BinaryOp op, ValueId lhs, ValueId rhs, FastMathFlags fmf = {},
                                        luisa::string_view name = {}) noexcept;
    [[nodiscard]] ValueId create_unary_op(UnaryOp op, ValueId operand, FastMathFlags fmf = {},
                                          luisa::string_view name = {}) noexcept;
    [[nodiscard]] ValueId create_cmp(CmpPred pred, ValueId lhs, ValueId rhs,
                                     luisa::string_view name = {}) noexcept;
    [[nodiscard]] ValueId create_cast(CastOp op, ValueId val, TypeId dest_type,
                                      luisa::string_view name = {}) noexcept;
    [[nodiscard]] ValueId create_select(ValueId cond, ValueId true_val, ValueId false_val,
                                        luisa::string_view name = {}) noexcept;
    [[nodiscard]] ValueId create_extract_value(ValueId agg, luisa::span<const uint32_t> indices,
                                               luisa::string_view name = {}) noexcept;
    [[nodiscard]] ValueId create_insert_value(ValueId agg, ValueId val, luisa::span<const uint32_t> indices,
                                              luisa::string_view name = {}) noexcept;
    [[nodiscard]] ValueId create_extract_element(ValueId vec, ValueId idx,
                                                 luisa::string_view name = {}) noexcept;
    [[nodiscard]] ValueId create_insert_element(ValueId vec, ValueId val, ValueId idx,
                                                luisa::string_view name = {}) noexcept;
    [[nodiscard]] ValueId create_call(FunctionId callee, luisa::span<const ValueId> args,
                                      luisa::string_view name = {}) noexcept;
    [[nodiscard]] ValueId create_atomic_rmw(AtomicOp op, ValueId ptr, ValueId val,
                                            AtomicOrdering ord = AtomicOrdering::Monotonic) noexcept;// TGSM atomics
    [[nodiscard]] ValueId create_atomic_cmp_xchg(ValueId ptr, ValueId cmp, ValueId new_val) noexcept;// TGSM CAS

    // Generic DXIL intrinsic call (covers every dx.op.* opcode via hlsl::OP::GetOpFunc).
    // Automatically prepends i32(opcode), resolves overload mangling
    // (e.g. dx.op.threadId.i32), and applies DXIL readnone/readonly/convergent
    // attributes.
    [[nodiscard]] ValueId create_dxil_op(DxilOpCode op, TypeId overload_type,
                                         luisa::span<const ValueId> args,
                                         luisa::string_view name = {}) noexcept;

    // Ergonomic typed DXIL wrappers (high-frequency shader operations)
    [[nodiscard]] ValueId create_thread_id(uint32_t component) noexcept;
    [[nodiscard]] ValueId create_group_id(uint32_t component) noexcept;
    [[nodiscard]] ValueId create_thread_id_in_group(uint32_t component) noexcept;
    [[nodiscard]] ValueId create_flattened_thread_id_in_group() noexcept;
    [[nodiscard]] ValueId create_load_input(uint32_t sig_id, ValueId row_idx, uint8_t col_idx,
                                            ValueId vertex_idx = {}) noexcept;
    void create_store_output(uint32_t sig_id, ValueId row_idx, uint8_t col_idx, ValueId value) noexcept;
    [[nodiscard]] ValueId create_cbuffer_load_legacy(ValueId handle, ValueId reg_index,
                                                     TypeId overload_type) noexcept;
    [[nodiscard]] ValueId create_buffer_load(ValueId handle, ValueId index, ValueId element_offset,
                                             TypeId overload_type) noexcept;
    void create_buffer_store(ValueId handle, ValueId index, ValueId element_offset,
                             std::array<ValueId, 4u> values, uint8_t write_mask,
                             TypeId overload_type) noexcept;
    [[nodiscard]] ValueId create_raw_buffer_load(ValueId handle, ValueId index, ValueId element_offset,
                                                 uint8_t mask, uint32_t alignment,
                                                 TypeId overload_type) noexcept;
    void create_raw_buffer_store(ValueId handle, ValueId index, ValueId element_offset,
                                 std::array<ValueId, 4u> values, uint8_t mask, uint32_t alignment,
                                 TypeId overload_type) noexcept;
    [[nodiscard]] ValueId create_texture_load(ValueId handle, ValueId mip_or_sample,
                                              std::array<ValueId, 3u> coord,
                                              std::array<ValueId, 3u> offset,
                                              TypeId overload_type) noexcept;
    void create_texture_store(ValueId handle, std::array<ValueId, 3u> coord,
                              std::array<ValueId, 4u> values, uint8_t mask,
                              TypeId overload_type) noexcept;
    [[nodiscard]] ValueId create_texture_sample(DxilOpCode sample_op, ValueId tex_handle,
                                                ValueId samp_handle, const TextureSampleArgs &args,
                                                TypeId overload_type) noexcept;
    [[nodiscard]] ValueId create_atomic_bin_op(ValueId handle, AtomicOp op,
                                               std::array<ValueId, 3u> coord, ValueId value) noexcept;
    [[nodiscard]] ValueId create_atomic_compare_exchange(ValueId handle, std::array<ValueId, 3u> coord,
                                                         ValueId cmp, ValueId new_val) noexcept;
    void create_barrier(BarrierMode mode) noexcept;
    [[nodiscard]] ValueId create_wave_op(DxilOpCode wave_op, TypeId overload_type,
                                         luisa::span<const ValueId> args) noexcept;

    // =======================================================================
    // 4.7 Compilation, validation & disassembly entry points
    // =======================================================================

    // Full pipeline: Optimize -> Legalize -> Finalize -> EmitMetadata -> Bitcode
    // -> Container -> Validate+Hash
    [[nodiscard]] BuildResult build(const BuildOptions &options = {}) noexcept;

    // Granular debugging / inspection utilities
    [[nodiscard]] luisa::string dump_pre_opt_ir() const noexcept;// raw IR before optimization passes

    // Standalone static utilities (usable on any DXIL container or raw bitcode blob)
    [[nodiscard]] static ValidationResult validate(luisa::span<const std::byte> container_bytes,
                                                   bool update_hash_in_place = false) noexcept;
    [[nodiscard]] static luisa::vector<std::byte> sign_retail_hash(luisa::span<const std::byte> container_bytes) noexcept;
    [[nodiscard]] static DisassembleResult disassemble(luisa::span<const std::byte> container_or_bitcode_bytes) noexcept;
    [[nodiscard]] static DxilCostResult analyze_cost(
        luisa::span<const std::byte> container_or_bitcode_bytes,
        const DxilCostOptions &options = {}) noexcept;

    // =======================================================================
    // RAII structured control-flow helpers (analogous to spv::Builder::If)
    // =======================================================================

    // Usage:
    //   Builder::If selection{builder, condition};
    //   ... then-block code ...
    //   selection.make_begin_else();
    //   ... else-block code ...
    //   selection.make_end_if();
    // The destructor closes a still-open selection, so early returns are safe.
    class LUISA_DXIL_BUILDER_API If : public luisa::concepts::Noncopyable {
    public:
        // Emits `cond_br(condition, then_block, else_block)` in the current block,
        // creates the then/else/merge blocks and moves the build point into the
        // then block.
        If(Builder &builder, ValueId condition) noexcept;
        // Same, but with caller-provided blocks (for manual nesting).
        If(Builder &builder, ValueId condition,
           BlockId then_block, BlockId else_block, BlockId merge_block) noexcept;
        ~If() noexcept;
        If(If &&) noexcept = delete;
        If &operator=(If &&) noexcept = delete;

        // Branches to the merge block (unless the then block is already
        // terminated) and moves the build point into the else block.
        void make_begin_else() noexcept;
        // Branches to the merge block (unless the current block is already
        // terminated) and moves the build point into the merge block.
        void make_end_if() noexcept;

        [[nodiscard]] BlockId condition_block() const noexcept { return _condition_block; }
        [[nodiscard]] BlockId then_block() const noexcept { return _then_block; }
        [[nodiscard]] BlockId else_block() const noexcept { return _else_block; }
        [[nodiscard]] BlockId merge_block() const noexcept { return _merge_block; }
        [[nodiscard]] bool in_else() const noexcept { return _in_else; }
        [[nodiscard]] bool is_ended() const noexcept { return _ended; }

    private:
        Builder *_builder{nullptr};
        BlockId _condition_block{};
        BlockId _then_block{};
        BlockId _else_block{};
        BlockId _merge_block{};
        bool _in_else{false};
        bool _ended{true};
    };

    // Usage:
    //   Builder::Loop loop{builder};          // br header; build point = header
    //   ... emit loop PHIs and the condition in the header block ...
    //   loop.make_begin_body(condition);      // build point = body
    //   ... body code ...
    //   loop.make_continue();                 // br latch; build point = latch
    //   ... (optional) latch code, e.g. induction update ...
    //   loop.make_back_edge();                // br header (with loop metadata);
    //                                         // build point = merge block
    // The destructor closes a still-open loop, so early returns are safe.
    class LUISA_DXIL_BUILDER_API Loop : public luisa::concepts::Noncopyable {
    public:
        // Creates the header/body/latch/merge blocks and branches from the
        // current block to the header.
        explicit Loop(Builder &builder, luisa::string_view name = {}) noexcept;
        ~Loop() noexcept;
        Loop(Loop &&) noexcept = delete;
        Loop &operator=(Loop &&) noexcept = delete;

        [[nodiscard]] BlockId header_block() const noexcept { return _header_block; }
        [[nodiscard]] BlockId body_block() const noexcept { return _body_block; }
        [[nodiscard]] BlockId latch_block() const noexcept { return _latch_block; }
        [[nodiscard]] BlockId merge_block() const noexcept { return _merge_block; }

        // Terminates the header with `cond_br(condition, body, merge)` and moves
        // the build point into the body block.
        void make_begin_body(ValueId condition) noexcept;
        // Terminates the current block with `br latch` and moves the build point
        // into the latch block.
        void make_continue() noexcept;
        // Emits an unconditional exit branch (`br merge`) from the current open
        // block without closing the loop guard, so it can be called inside
        // nested `If` arms as well as directly in the loop body.
        void make_break() noexcept;
        // Terminates the latch with `br header`, attaching the requested loop
        // unroll metadata, and moves the build point into the merge block.
        void make_back_edge(LoopUnrollHint hint = LoopUnrollHint::None, uint32_t count = 0u) noexcept;
        // Closes the loop if it is still open (idempotent).
        void make_end_loop() noexcept;

        [[nodiscard]] bool is_ended() const noexcept { return _ended; }

    private:
        Builder *_builder{nullptr};
        BlockId _header_block{};
        BlockId _body_block{};
        BlockId _latch_block{};
        BlockId _merge_block{};
        bool _body_started{false};
        bool _ended{true};
    };

private:
    struct Impl;
    luisa::unique_ptr<Impl> _impl;
};

}// namespace luisa::dxil
