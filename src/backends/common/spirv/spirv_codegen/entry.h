#pragma once

#include "../../storage_buffer_metadata.h"
#include "../../shader_cost/shader_cost_types.h"
#include <luisa/core/stl/optional.h>

#include <luisa/core/binary_io.h>
#include <luisa/ast/function.h>
#include <luisa/vstl/common.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/function.h>
#include <luisa/xir/special_register.h>
#include <luisa/core/string_scratch.h>
#include <SPIRV/SpvBuilder.h>
#include <luisa/runtime/rhi/resource.h>
#include "property.h"
#include <luisa/xir/op.h>
#include <luisa/ast/usage.h>
#include <luisa/xir/passes/uniformity_analysis.h>
#include "aggregate_index.h"
#include "atomic_buffer_plan.h"
#include "argument_usage.h"
#include "bindless_usage.h"
#include "control_flow_optimization.h"
#include "control_flow_plan.h"
#include "kernel_argument_role.h"
#include "runtime_target_plan.h"
#include "target_features.h"

namespace lc::raster {
struct Plan;
struct StageModules;
}// namespace lc::raster

namespace lc::spirv {
using namespace luisa;
using namespace luisa::compute;

// Glslang's SPIR-V builder hands instruction ownership around through
// std::unique_ptr, while luisa::make_unique yields eastl::unique_ptr when the
// bundled STL is enabled (both default deleters plain-delete the instruction).
// Transfer the handle into a std::unique_ptr so call sites compile with either
// STL. The plain delete is safe only because spv::Instruction inherits
// vstd::IOperatorNewBase (spvIR.h): its class-specific operator delete returns
// the object to the same luisa allocator that luisa::make_unique allocated it
// from, instead of the system free.
template<typename T>
[[nodiscard]] auto to_std_unique_ptr(luisa::unique_ptr<T> ptr) noexcept {
    return std::unique_ptr<T>{ptr.release()};
}

struct SpirvKernelArgumentLayoutPlan;
struct SpirvRasterStage;
struct SpirvRasterResult;

struct SpirvResult {
    using Properties = vstd::vector<Property>;
    std::vector<uint32_t> spv_bin;
    Properties properties;
    vstd::vector<std::pair<Variable, Usage>> argument_usages;
    // Parallel to argument_usages. Native Vulkan persists these exact roles
    // per argument so optional accel descriptors are never inferred by
    // greedily inspecting the following argument's property.
    vstd::vector<SpirvKernelArgumentRoleMask> argument_roles;
    vstd::vector<std::pair<vstd::string, luisa::compute::Type const *>> printers;
    luisa::vector<std::byte> constant_ubo_data;
    SpirvTargetFeatureMask required_target_features{};
    SpirvTargetFeatureMask2 required_target_features2{};
    // Minimum SPIR-V version (header word encoding, default SPIR-V 1.2 =
    // 0x00010200) required by the emitted module.
    uint32_t min_spirv_version{0x00010200u};
    bool useTex2DBindless{false};
    bool useTex3DBindless{false};
    // Global unbounded buffer heap only. Per-array metadata is represented by
    // SPIRVBindlessBufferMetadata properties and may exist without this heap.
    bool useBufferBindless{false};
    uint32_t push_constant_size{32u};
    luisa::optional<lc::cost::KernelStatsReport> cost_report;
};
class SpirvCodegenEntry {

public:
    struct PrintInfo {
        const Type *type;
        size_t index;
    };
    using PrintFormatVector = luisa::vector<std::pair<luisa::string, const Type *>>;

private:
    StringScratch &_scratch;
    SpirvRasterStage *_raster{};
    luisa::unique_ptr<spv::Builder> _builder_ptr;
    spv::SpvBuildLogger _logger;
    spv::Builder &_builder;// reference to *_builder_ptr

    luisa::unordered_map<const Type *, spv::Id> _type_map;
    luisa::unordered_map<const Type *, spv::Id> _sampled_image_type_map;
    luisa::unordered_map<const Type *, spv::Id> _storage_image_type_map;
    luisa::unordered_map<const xir::Value *, spv::Id> _value_map;
    luisa::unordered_map<const xir::Function *, spv::Function *> _function_map;
    // Immutable logical block entries. Once a function plan is bound, entries
    // are never replaced even if an instruction creates additional blocks.
    luisa::unordered_map<const xir::BasicBlock *, spv::Block *> _block_map;
    luisa::unordered_map<const xir::BasicBlock *, spv::Block *> _block_tail;
    luisa::unordered_set<const xir::BasicBlock *> _emitted_blocks;
    luisa::unordered_set<spv::Block *> _registered_physical_blocks;
    luisa::vector<spv::Block *> _synthetic_blocks;
    luisa::unique_ptr<ControlFlowPlan> _control_flow_plan;
    // Backend-owned loop-control literals, frozen beside the physical
    // control-flow plan. Never consulted to invent or redirect an edge.
    luisa::unique_ptr<ControlFlowOptimizationPlan> _control_flow_optimization;
    const xir::BasicBlock *_current_xir_block{nullptr};
    // A Loop.prepare XIR block whose non-phi instructions can expand into
    // multiple physical blocks emits its OpLoopMerge in the prepare entry
    // block and branches to a continuation block before emitting the
    // remaining prepare payload. The terminator emission then skips the
    // already emitted OpLoopMerge for this exact prepare block.
    const xir::BasicBlock *_preemitted_loop_merge_prepare{nullptr};

    static constexpr size_t invalid_phi_node_index = ~size_t{0u};
    struct DeferredPhiNodeIncoming {
        size_t order{0u};
        const xir::Value *logical_value{nullptr};
        const xir::BasicBlock *logical_predecessor{nullptr};
        size_t child_node_index{invalid_phi_node_index};
        spv::Id resolved_value{spv::NoResult};
        spv::Id resolved_predecessor{spv::NoResult};
        bool resolved{false};
    };
    struct DeferredPhiNode {
        spv::Instruction *instruction{nullptr};
        spv::Block *block{nullptr};
        luisa::vector<DeferredPhiNodeIncoming> incomings;
    };
    struct DeferredPhi {
        luisa::vector<DeferredPhiNode> nodes;
        luisa::unordered_map<size_t, size_t> forwarding_node_indices;
        size_t result_node_index{invalid_phi_node_index};
    };
    struct DeferredPhiIncomingRef {
        const xir::PhiInst *phi{nullptr};
        size_t node_index{invalid_phi_node_index};
        size_t incoming_index{invalid_phi_node_index};
    };
    luisa::unordered_map<const xir::PhiInst *, DeferredPhi> _deferred_phis;
    luisa::unordered_map<const xir::BasicBlock *, luisa::vector<DeferredPhiIncomingRef>>
        _deferred_phi_incomings_by_predecessor;

    luisa::unordered_map<const xir::PrintInst *, PrintInfo> _print_info;
    PrintFormatVector _print_formats;
    luisa::vector<const xir::Instruction *> _control_flow_stack;
    bool _allow_indirect_dispatch;
    bool _requires_printing{false};
    SpirvResult::Properties _properties;
    size_t _dispatch_property_index{};
    uint32_t _dispatch_register{};
    luisa::vector<spv::Id> _property_ids;
    static constexpr size_t invalid_resource_property_index = ~size_t{0u};
    // A logical kernel resource may require multiple Vulkan descriptors. The
    // indices below refer to `_properties`; `_kernel_resource_property_id`
    // owns the separate `_property_ids` indexing convention.
    struct KernelResourceBinding {
        Type::Tag type_tag{};
        Usage usage{Usage::NONE};
        bool requires_accel_traversal_descriptor{false};
        bool requires_accel_instance_buffer{false};
        bool requires_bindless_buffer_metadata{false};
        bool requires_buffer_coherence{false};
        size_t read_property_index{invalid_resource_property_index};
        size_t write_property_index{invalid_resource_property_index};
        size_t accel_instance_property_index{invalid_resource_property_index};
        size_t bindless_buffer_metadata_property_index{
            invalid_resource_property_index};
    };
    luisa::vector<KernelResourceBinding> _kernel_resource_bindings;
    bool _has_argument_buffer{false};
    spv::Id _argument_buffer_id{spv::NoResult};
    spv::Id _indirect_dispatch_buffer_id{spv::NoResult};
    spv::Id _print_counter_id{spv::NoResult};
    spv::Id _print_buffer_id{spv::NoResult};
    struct DispatchMetadataState {
        spv::Id packed{spv::NoResult};
        spv::Id dispatch_x{spv::NoResult};
        spv::Id dispatch_y{spv::NoResult};
        spv::Id dispatch_z{spv::NoResult};
        spv::Id dispatch_id{spv::NoResult};
    } _dispatch_metadata;
    // A surviving callable that directly reads dispatch metadata, or forwards
    // it to another callable, receives one backend-private trailing uint4
    // parameter. This is explicit SSA; kernel-local IDs never cross functions.
    luisa::unordered_set<const xir::Function *>
        _functions_requiring_dispatch_metadata;
    size_t _buffer_metadata_offset{0u};
    luisa::unordered_map<spv::Id, uint32_t> _direct_buffer_metadata_indices;
    // Push-constant direct-buffer bias fast path (V2): the push-constant block
    // carries one uint32 word per resource metadata slot after the fixed 32
    // bytes. Zero disables the fast path and keeps every bias load in _Global.
    uint32_t _push_constant_bias_words{0u};
    luisa::unordered_set<uint32_t> _push_constant_buffer_bias_slots;
    [[nodiscard]] bool _uses_push_constant_buffer_bias(spv::Id buffer) const noexcept {
        if (_push_constant_bias_words == 0u || buffer == spv::NoResult) { return false; }
        auto metadata = _direct_buffer_metadata_indices.find(buffer);
        return metadata != _direct_buffer_metadata_indices.end() &&
               _push_constant_buffer_bias_slots.contains(metadata->second);
    }
    // A bound direct byte-buffer view has a compile-time logical offset. The
    // Vulkan descriptor base is at least uint32-aligned, so gcd(offset, 4)
    // also divides its runtime descriptor-relative bias. Unbound resources
    // deliberately have no entry: their view offset remains runtime data.
    luisa::unordered_map<const xir::Argument *, size_t>
        _bound_direct_buffer_bias_alignments;
    luisa::unordered_map<spv::Id, spv::Id> _bindless_buffer_metadata_ids;
    bool _use_tex2d_bindless{false};
    bool _use_tex3d_bindless{false};
    bool _use_buffer_bindless{false};
    bool _use_buffer_bindless_metadata{false};
    bool _enable_fast_math{false};
    bool _enable_debug_info{false};
    // Whether the shader builder may lower an exact splat composite to
    // SPV_EXT_replicated_composites. Kept here so emission sites that must keep
    // an ordinary composite can temporarily turn it off.
    bool _use_replicated_composites{false};
    SpirvTargetFeatures _target_features{};
    SpirvRuntimeTargetPlan _runtime_target_plan{};
    bool _runtime_target_plan_installed{false};
    SpirvTargetFeatureMask _required_target_features{};
    SpirvTargetFeatureMask2 _required_target_features2{};
    bool _uses_float8{false};
    bool _uses_cooperative_vector{false};
    // VK_NV_cooperative_vector and VK_EXT_cooperative_vector have different
    // SPIR-V encodings. When both bits are enabled NV keeps precedence so the
    // existing NV artifact path stays byte-identical; EXT is selected only when
    // EXT is enabled and NV is not.
    [[nodiscard]] bool _use_ext_cooperative_vector() const noexcept {
        return !_target_features.cooperative_vector &&
                _target_features.cooperative_vector_ext;
    }
    bool _uses_8bit_storage_buffer{false};
    bool _uses_8bit_uniform_storage{false};
    bool _uses_8bit_push_constant{false};
    bool _uses_16bit_storage_buffer{false};
    bool _uses_16bit_uniform_storage{false};
    bool _uses_16bit_push_constant{false};
    spv::Id _buffer_heap_id{spv::NoResult};
    spv::Id _buffer_heap_u2_id{spv::NoResult};
    spv::Id _buffer_heap_u4_id{spv::NoResult};
    uint32_t _buffer_heap_space_index{0u};
    uint32_t _buffer_heap_register_index{0u};
    uint32_t _buffer_heap_array_size{0u};
    bool _buffer_heap_non_writable{false};
    spv::Id _tex2d_heap_id{spv::NoResult};
    spv::Id _tex3d_heap_id{spv::NoResult};
    spv::Id _glsl450{spv::NoResult};
    spv::Instruction *_entry_point_inst{nullptr};
    luisa::vector<spv::Id> _deferred_entry_point_interface_ids;
    luisa::unordered_set<spv::Id> _entry_point_interface_ids;
    spv::Id _global_invocation_id_var{spv::NoResult};
    luisa::uint3 _kernel_block_size{0u};
    luisa::unordered_map<spv::BuiltIn, spv::Id> _builtin_var_map;
    luisa::unordered_map<spv::Id, bool> _is_storage_image_map;
    struct RayQueryState {
        spv::Id initial_ray{spv::NoResult};
        spv::Id proceed_state{spv::NoResult};
        spv::Id cached_t_max{spv::NoResult};
        spv::Id cached_t_max_valid{spv::NoResult};
    };
    luisa::unordered_map<spv::Id, RayQueryState> _ray_query_states;
    struct DirectBufferMetadataCacheEntry {
        spv::Id buffer{spv::NoResult};
        uint32_t field{0u};
        uint32_t target_width{0u};
        spv::Id value{spv::NoResult};
    };
    struct DirectBufferElementBiasCacheEntry {
        spv::Id buffer{spv::NoResult};
        uint64_t element_stride{0u};
        uint32_t target_width{0u};
        spv::Id value{spv::NoResult};
    };
    spv::Block *_hoist_block{nullptr};
    luisa::vector<DirectBufferMetadataCacheEntry> _cached_direct_buffer_metadata;
    luisa::vector<DirectBufferElementBiasCacheEntry> _cached_direct_buffer_element_bias;
    luisa::unordered_map<const xir::Function *, luisa::vector<bool>> _callable_arg_used;
    SpirvFunctionArgumentAnalysisMap _function_argument_usage;
    SpirvUniqueResourceOriginMap
        _unique_resource_origins;
    luisa::unordered_set<const Type *> _needs_atomic_buffer_types;
    luisa::unordered_map<const Type *, SpirvAtomicBufferStoragePlan>
        _atomic_buffer_storage_plans;
    bool _atomic_buffer_plan_installed{false};
    luisa::unordered_map<const Type *, spv::Id> _laid_out_type_map;
    luisa::compute::xir::UniformityAnalysis _uniformity;

    spv::Id _constant_ubo_var{spv::NoResult};
    struct ConstantUBOMemberInfo {
        uint32_t member_index{0u};
        bool packed_scalar_vec4{false};
    };
    // Constant identity, rather than a 64-bit content hash, owns the mapping.
    // Hash collisions must never redirect one XIR constant to another UBO
    // member with different bytes.
    luisa::unordered_map<const xir::Constant *, ConstantUBOMemberInfo>
        _ubo_constant_member_indices;
    luisa::vector<std::byte> _constant_ubo_data;
    luisa::vector<const xir::Constant *> _ubo_array_constants;
    bool _has_constant_ubo{false};

private:
    enum class BufferIndexUnit : uint8_t {
        ELEMENT,
        BYTE
    };

    enum class BindlessHeapWidth : uint8_t {
        U1 = 1u,
        U2 = 2u,
        U4 = 4u
    };

    struct BindlessBufferBinding {
        spv::Id slot_index{spv::NoResult};
        spv::Id descriptor_index{spv::NoResult};
        bool nonuniform{false};
        // An alignment selection resolves both arms' heap pointers in its
        // header, so the per-XIR-block cache remains valid after the merge.
        spv::Block *heap_access_block{nullptr};
    };

    // Per-XIR-basic-block cache of resolved bindless buffer descriptors and
    // metadata loads. Cleared at every `_emit_block` boundary and function
    // reset so SSA IDs never cross basic blocks or violate dominance.
    struct BindlessBufferBindingCacheEntry {
        spv::Id bindless_array{spv::NoResult};
        const xir::Value *slot{nullptr};
        bool nonuniform{false};
        BindlessBufferBinding binding{};
    };
    struct BindlessHeapAccessChainCacheEntry {
        spv::Id descriptor_index{spv::NoResult};
        BindlessHeapWidth width{BindlessHeapWidth::U1};
        bool nonuniform{false};
        spv::Id buffer{spv::NoResult};
    };
    struct BindlessBufferSlotWordCacheEntry {
        spv::Id bindless_array{spv::NoResult};
        spv::Id slot_index{spv::NoResult};
        spv::Id base_word{spv::NoResult};
    };
    struct BindlessBufferMetadataCacheEntry {
        spv::Id bindless_array{spv::NoResult};
        spv::Id slot_index{spv::NoResult};
        uint32_t field{0u};
        uint32_t target_width{0u};
        spv::Id value{spv::NoResult};
    };
    luisa::vector<BindlessBufferBindingCacheEntry> _block_bindless_buffer_bindings;
    luisa::vector<BindlessHeapAccessChainCacheEntry> _block_bindless_heap_access_chains;
    luisa::vector<BindlessBufferSlotWordCacheEntry> _block_bindless_buffer_slot_words;
    luisa::vector<BindlessBufferMetadataCacheEntry> _block_bindless_buffer_metadata;
    void _clear_block_bindless_cache() noexcept;

    struct BindlessTextureBinding {
        spv::Id image{spv::NoResult};
        spv::Id packed{spv::NoResult};
        bool nonuniform{false};
    };

    struct InstructionUsageAnalysis {
        luisa::unordered_set<const Type *> used_types;
        luisa::unordered_set<const xir::Constant *> used_constants;
        luisa::vector<const xir::Function *> used_functions_post_order;
        SpirvBindlessResourceUsage bindless_resources;
    };
    void _analyze_instruction_usage(
        const xir::Function *function,
        InstructionUsageAnalysis &analysis) noexcept;
    // Frozen by _prepare_stage and reused by descriptor planning and emission.
    InstructionUsageAnalysis _usage;
    void _analyze_module_usage(const xir::Module *module) noexcept;
    void _emit(const xir::Module *module, luisa::span<const Function::Binding> bindings) noexcept;
    void _install_atomic_buffer_plan(
        const SpirvAtomicBufferModulePlan &plan) noexcept;
    void _install_runtime_target_plan(
        const SpirvRuntimeTargetPlan &plan) noexcept;
    [[nodiscard]] bool _buffer_uses_word_storage(const Type *type) noexcept;

    spv::Id _convert_type(const Type *type, Usage usage) noexcept;
    spv::Id _convert_laid_out_type(const Type *type) noexcept;
    void _mark_8bit_storage_usage(const Type *type, spv::StorageClass storage) noexcept;
    void _mark_16bit_storage_usage(const Type *type, spv::StorageClass storage) noexcept;
    spv::Id _emit_literal(const Type *type, const void *data) noexcept;
    spv::Id _emit_constant(const xir::Constant *c) noexcept;
    spv::Id _emit_alloca(const xir::AllocaInst *alloca) noexcept;
    spv::Id _emit_value(const xir::Value *value) noexcept;
    [[nodiscard]] spv::Block *_emit_dispatch_metadata_prologue(
        spv::Function *function) noexcept;
    void _set_dispatch_metadata(spv::Id packed) noexcept;
    [[nodiscard]] static bool _is_indirect_dispatch_type(
        const Type *type) noexcept;
    [[nodiscard]] static bool _is_kernel_resource_argument(
        const xir::Argument *argument) noexcept;
    enum class PropertyRole : uint8_t {
        ORDINARY,
        ARGUMENT_BUFFER,
        BINDLESS_ARRAY,
        BINDLESS_TEXTURE_2D_HEAP,
        BINDLESS_TEXTURE_3D_HEAP,
        PRINT_COUNTER,
        PRINT_BUFFER,
    };
    struct PropertyEmission {
        const Type *element_type;
        luisa::string name;
        PropertyRole role;
        bool xir_written{true};
    };
    struct BindingPlan {
        vstd::vector<PropertyEmission> emissions;
        bool may_alias_writes{};
        bool use_cooperative_operations{};
    };
    void _emit_bindings(const BindingPlan &plan);
    [[nodiscard]] static int _compare_ubo_constants(const xir::Constant *lhs, const xir::Constant *rhs) noexcept;
    void _reject_stage(luisa::string_view phase, luisa::string message) noexcept;
    [[nodiscard]] bool _validate_stage(luisa::span<const uint32_t> words, luisa::string_view phase,
                                       luisa::string_view label, uint64_t hash) noexcept;
    void _prepare_stage(Function kernel, const xir::Module *module, const ShaderOption &option,
                        SpirvTargetFeatures target, SpirvResult &result);
    void _build_stage(Function kernel, const xir::Module *module, const ShaderOption &option,
                      SpirvResult &result, bool write_stats_file = true);
    void _emit_raster_interface(spv::Function *function) noexcept;
    [[nodiscard]] spv::Id _raster_helper() noexcept;
    [[nodiscard]] spv::Block *_begin_raster_write() noexcept;
    void _end_raster_write(spv::Block *merge) noexcept;
    void _emit_raster_return(const xir::Value *value) noexcept;
    void _emit_raster_print(const xir::PrintInst *inst) noexcept;
    void _emit_raster_op(const xir::ThreadGroupInst *inst) noexcept;
    [[nodiscard]] bool _defer_raster_projection(const xir::Value *value, spv::Id offset) noexcept;
    [[nodiscard]] bool _emit_raster_projection(const xir::ArithmeticInst *inst) noexcept;
    [[nodiscard]] BindingPlan _plan_bindings(
        Function kernel,
        luisa::span<const std::pair<Variable, Usage>> argument_usages,
        const xir::FunctionDefinition *xir_kernel);
    [[nodiscard]] spv::Block *_xir_block_entry(const xir::BasicBlock *bb) const noexcept;
    [[nodiscard]] spv::Block *_physical_block(ControlFlowPlan::Target target) const noexcept;
    [[nodiscard]] spv::Block *_create_physical_block(spv::Function *function = nullptr) noexcept;
    void _register_physical_block(spv::Block *block, bool already_appended) noexcept;
    void _set_current_tail(spv::Block *block) noexcept;
    void _register_entry_point_interface(spv::Id id) noexcept;
    void _require_target_feature(SpirvTargetFeatureMask feature,
                                 bool supported) noexcept;
    void _require_target_feature2(SpirvTargetFeatureMask2 feature,
                                  bool supported) noexcept;
    // Lazily declares and loads a SPIR-V Input builtin variable of `type`.
    // The variable identity is cached in `_builtin_var_map`; each call emits a
    // fresh load at the current build point so dominance is never violated.
    [[nodiscard]] spv::Id _load_builtin(spv::BuiltIn builtin, spv::Id type) noexcept;
    // Mirrors the shader builder's replicated-composite policy. `false` forces
    // ordinary Op*Composite/Op*CompositeConstruct emission, which is required
    // for any composite shape that SPV_EXT_replicated_composites does not admit
    // and is the fallback when the device did not negotiate the feature.
    void _set_use_replicated_composites(bool enabled) noexcept;
    // VK_KHR_opacity_micromap (KHR spelling): declares the capability and the
    // OpacityMicromapIdKHR execution mode of a ray-query entry point. A no-op
    // unless the device enabled `target_feature::ray_tracing_opacity_micromap`.
    void _emit_opacity_micromap_execution_mode(spv::Function *function) noexcept;
    void _require_sampled_image_array_indexing(bool nonuniform) noexcept;
    void _require_storage_buffer_array_indexing(bool nonuniform) noexcept;
    void _require_subgroup_type(const Type *type,
                                luisa::string_view operation) noexcept;

    void _predeclare_allocas(const xir::FunctionDefinition *def) noexcept;
    void _validate_ray_query_lifetimes(const xir::FunctionDefinition *def) const noexcept;
    void _predeclare_phis() noexcept;
    void _resolve_phi_incomings_from_predecessor(const xir::BasicBlock *predecessor) noexcept;
    void _finalize_phis() noexcept;
    void _emit_phi_inst(const xir::PhiInst *instruction) noexcept;
    void _prepare_control_flow_plan(const xir::FunctionDefinition *def) noexcept;
    void _emit_compute_prologue(const xir::KernelFunction *kernel, spv::Function *function) noexcept;
    [[nodiscard]] spv::Id _emit_raster_register(xir::DerivedSpecialRegisterTag tag) noexcept;
    void _emit_kernel(
        const xir::FunctionDefinition *kernel,
        const SpirvKernelArgumentLayoutPlan &argument_layout) noexcept;
    void _emit_callable(const xir::CallableFunction *callable, const xir::Module *module) noexcept;
    void _reset_function_codegen_state() noexcept;
    void _emit_function_blocks(const xir::FunctionDefinition *def) noexcept;
    void _analyze_function_argument_usage(const xir::Module *module) noexcept;
    Usage _function_argument_usage_of(const xir::Function *function,
                                      const xir::Argument *argument) const noexcept;
    Usage _resource_argument_binding_usage(const xir::Argument *argument) const noexcept;
    bool _emit_block(const xir::BasicBlock *bb) noexcept;
    void _emit_instruction(const xir::Instruction *inst) noexcept;
    void _emit_print_inst(const xir::PrintInst *inst) noexcept;
    [[nodiscard]] spv::Block *_resolve_branch_target(const xir::BasicBlock *bb) const noexcept;

    void _emit_if_inst(const xir::IfInst *inst) noexcept;
    void _emit_loop_inst(const xir::LoopInst *inst) noexcept;
    void _emit_simple_loop_inst(const xir::SimpleLoopInst *inst) noexcept;
    void _emit_switch_inst(const xir::SwitchInst *inst) noexcept;
    void _emit_loop_merge(
        const ControlFlowPlan::LoopRegion &region) noexcept;
    void _emit_branch_inst(const xir::BranchInst *inst) noexcept;
    void _emit_conditional_branch_inst(const xir::ConditionalBranchInst *inst) noexcept;
    void _emit_arithmetic_inst(const xir::ArithmeticInst *inst) noexcept;
    void _emit_atomic_inst(const xir::AtomicInst *inst) noexcept;
    // `ptr` must address `integer_type`, the same-width integer view of the
    // float storage (`float_type`). 32-bit word-storage buffers pass their
    // uint32 pointer directly; a typed float64 buffer passes a bit-cast uint64
    // pointer, because SPIR-V compare-exchange only accepts integer pointers.
    spv::Id _emit_float_atomic_cas_loop(
        spv::Id ptr, spv::Id val, spv::Id float_type, spv::Id integer_type,
        xir::AtomicOp op, spv::Id scope, spv::Id load_semantics,
        spv::Id equal_semantics, spv::Id unequal_semantics) noexcept;
    void _emit_ray_query_traversal_to_completion(
        spv::Id ray_query) noexcept;
    void _emit_resource_query_inst(const xir::ResourceQueryInst *inst) noexcept;
    void _emit_resource_read_inst(const xir::ResourceReadInst *inst) noexcept;
    void _emit_resource_write_inst(const xir::ResourceWriteInst *inst) noexcept;
    [[nodiscard]] spv::Id _emit_cooperative_array_pointer(spv::Id buffer) noexcept;
    // Returns a pointer to one scalar element of the Buffer/BindlessBuffer
    // StorageBuffer block at the given byte offset for SPV_EXT_cooperative_vector
    // matrix instructions, which require a pointer to scalar/vector storage rather
    // than the runtime-array pointer accepted by NV cooperative-vector opcodes.
    [[nodiscard]] spv::Id _emit_cooperative_element_pointer_ext(spv::Id buffer, spv::Id byte_offset) noexcept;
    [[nodiscard]] bool _bindless_index_is_nonuniform(
        const xir::Value *index,
        xir::BindlessResourceAccess access) const noexcept;
    [[nodiscard]] spv::Id _load_bindless_slot_word(
        spv::Id bindless_array, spv::Id slot_index,
        uint32_t stride_words, uint32_t field_word,
        bool nonuniform) noexcept;
    [[nodiscard]] spv::Id _ensure_buffer_heap_u2() noexcept;
    [[nodiscard]] spv::Id _ensure_buffer_heap_u4() noexcept;
    [[nodiscard]] spv::Id _resolve_bindless_heap_buffer(
        const BindlessBufferBinding &binding,
        BindlessHeapWidth width = BindlessHeapWidth::U1) noexcept;
    [[nodiscard]] BindlessBufferBinding _load_bindless_buffer_binding(
        spv::Id bindless_array, const xir::Value *slot,
        xir::BindlessResourceAccess access) noexcept;
    spv::Id _emit_typed_bindless_access(
        spv::Id bindless_array, BindlessBufferBinding binding, spv::Id index,
        const Type *type, spv::Id store_value = spv::NoResult) noexcept;
    [[nodiscard]] BindlessTextureBinding _load_bindless_texture_binding(
        spv::Id bindless_array, const xir::Value *slot,
        bool is_2d, xir::BindlessResourceAccess access) noexcept;
    spv::Id _emit_buffer_read(spv::Id buffer, spv::Id index, const Type *read_type, const Type *buffer_type, BufferIndexUnit index_unit, spv::MemoryAccessMask memory_access = spv::MemoryAccessMask::MaskNone, size_t byte_index_alignment = 1u, const BindlessBufferBinding *bindless_binding = nullptr) noexcept;
    spv::Id _emit_buffer_read_impl(spv::Id buffer, spv::Id byte_offset, const Type *elem_type, size_t byte_alignment, spv::MemoryAccessMask memory_access = spv::MemoryAccessMask::MaskNone, const BindlessBufferBinding *bindless_binding = nullptr) noexcept;
    void _emit_buffer_write(spv::Id buffer, spv::Id index, spv::Id value, const Type *value_type, const Type *buffer_type, BufferIndexUnit index_unit, spv::MemoryAccessMask memory_access = spv::MemoryAccessMask::MaskNone, size_t byte_index_alignment = 1u, const BindlessBufferBinding *bindless_binding = nullptr) noexcept;
    void _emit_buffer_write_impl(spv::Id buffer, spv::Id byte_offset, spv::Id value, const Type *elem_type, size_t byte_alignment, spv::MemoryAccessMask memory_access = spv::MemoryAccessMask::MaskNone, const BindlessBufferBinding *bindless_binding = nullptr) noexcept;
    void _emit_buffer_write_word_masked(spv::Id buffer, spv::Id word_index, spv::Id value, spv::Id mask, bool nonuniform = false) noexcept;
    [[nodiscard]] spv::Id _load_direct_buffer_metadata(
        spv::Id buffer, StorageBufferMetadataField field,
        spv::Id target_type) noexcept;
    [[nodiscard]] spv::Id _load_direct_buffer_element_bias(
        spv::Id buffer, uint64_t element_stride,
        spv::Id address_type) noexcept;
    [[nodiscard]] spv::Id _load_bindless_buffer_metadata(
        spv::Id bindless_array, spv::Id slot_index,
        StorageBufferMetadataField field,
        spv::Id target_type) noexcept;
    [[nodiscard]] size_t _direct_buffer_bias_alignment(
        const xir::Value *resource) const noexcept;
    [[nodiscard]] spv::Id _add_direct_buffer_bias(
        spv::Id buffer, spv::Id byte_offset) noexcept;
    [[nodiscard]] spv::Id _add_bindless_buffer_bias(
        spv::Id bindless_array, spv::Id slot_index,
        spv::Id byte_offset, xir::BindlessResourceAccess access) noexcept;
    void _emit_thread_group_inst(const xir::ThreadGroupInst *inst) noexcept;
    void _emit_ray_query_object_read_inst(const xir::RayQueryObjectReadInst *inst) noexcept;
    void _emit_ray_query_object_write_inst(const xir::RayQueryObjectWriteInst *inst) noexcept;
    [[nodiscard]] spv::Id _emit_ray_query_current_t_max(spv::Id rq_obj) noexcept;
    void _emit_ray_query_loop_inst(const xir::RayQueryLoopInst *inst) noexcept;
    void _emit_ray_query_dispatch_inst(const xir::RayQueryDispatchInst *inst) noexcept;
    [[nodiscard]] static bool _is_ray_query_type(const Type *type) noexcept;
    [[nodiscard]] static const Type *_ray_query_initial_ray_type() noexcept;
    [[nodiscard]] const RayQueryState &_ray_query_state(spv::Id query_object) const noexcept;
    [[nodiscard]] const KernelResourceBinding &_kernel_resource_binding(
        const xir::Argument *argument) const noexcept;
    [[nodiscard]] spv::Id _kernel_resource_property_id(
        size_t property_index) const noexcept;
    spv::Id _resolve_resource_argument(const xir::Argument *arg) noexcept;
    spv::Id _resolve_writable_resource(const xir::Value *resource) noexcept;
    spv::Id _resolve_accel_instance_buffer(const xir::Value *accel) noexcept;
    spv::Id _load_texture(spv::Id tex_var) noexcept;
    [[nodiscard]] std::vector<spv::Id> _emit_aggregate_access_indices(
        const SpirvAggregateIndexPlan &plan) noexcept;
    spv::Id _create_access_chain(spv::StorageClass storage, spv::Id base, const std::vector<spv::Id> &indices, bool nonuniform = false) noexcept;
          spv::Id _ensure_type(spv::Id value, spv::Id target_type) noexcept;
      // Software BF16 (shader_bfloat16 == false) bit-level conversions.
      // The register image is the raw uint16 payload; both helpers preserve
      // scalar/vector shape from `value` and match luisa::bfloat16 exactly.
      spv::Id _bfloat16_to_float32_sw(spv::Id value) noexcept;
      spv::Id _float32_to_bfloat16_sw(spv::Id value, spv::Id target_type) noexcept;

public:
    SpirvCodegenEntry(StringScratch &scratch, bool allow_indirect) noexcept;
    ~SpirvCodegenEntry() noexcept;
    [[nodiscard]] auto move_print_formats() && noexcept { return std::move(_print_formats); }
    [[nodiscard]] static SpirvRasterResult compile_raster(
        const raster::Plan &plan, const ShaderOption &option,
        SpirvTargetFeatures target_features = {}, const raster::StageModules *modules = nullptr) noexcept;
    static SpirvResult compile_spirv(
        Function kernel, const ShaderOption &option,
        SpirvTargetFeatures target_features = {},
        bool write_stats_file = true,
        bool allow_indirect_dispatch = true);
    struct SpirvDispatchVariantPair {
        SpirvResult direct;
        SpirvResult indirect;
    };
    // Compiles the direct-only and indirect-capable SPIR-V variants from one
    // AST-to-XIR lowering. Both variants share argument bindings except for the
    // trailing indirect-dispatch property in the indirect variant. When
    // direct_dispatch_only is requested the indirect result stays empty
    // and the direct result carries the shared runtime descriptor table.
    [[nodiscard]] static SpirvDispatchVariantPair compile_spirv_dispatch_variants(
        Function kernel, const ShaderOption &option,
        SpirvTargetFeatures target_features = {},
        bool write_stats_file = true);
    // Direct native-XIR entry used by backend conformance tests and tools that
    // already own a legalized module. The AST function still defines the
    // external kernel ABI and descriptor bindings.
    static SpirvResult compile_spirv_xir(
        Function kernel, const xir::Module *module,
        const ShaderOption &option,
        SpirvTargetFeatures target_features = {},
        bool write_stats_file = true,
        bool allow_indirect_dispatch = true);

private:
    [[nodiscard]] vstd::vector<std::pair<Variable, Usage>>
    _collect_kernel_argument_usages(Function kernel, const xir::Module *module) const noexcept;
    [[nodiscard]] vstd::vector<SpirvKernelArgumentRoleMask>
    _collect_kernel_argument_roles(Function kernel, const xir::Module *module) noexcept;
};

}// namespace lc::spirv
