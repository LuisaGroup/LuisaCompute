#include "emit.h"

#include <algorithm>
#include <array>
#include <utility>

#include <luisa/core/stl/format.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/special_register.h>
#include <luisa/xir/undefined.h>

namespace lc::dxil {

using namespace luisa;
using namespace luisa::compute;

// ---------------------------------------------------------------------------
// `SYNCHRONIZE_SUBGROUP` (`sync_subgroup()`) on DXIL: no-op reconvergence marker
// ---------------------------------------------------------------------------
// The wave/thread-group emitter (`wave.cpp`) lowers `SYNCHRONIZE_SUBGROUP` as an
// explicit wave-reconvergence marker with NO emitted instruction and NO memory
// fence guarantee. The rationale and the upgrade checklist are documented here
// as well as at the lowering site:
//   * `luisa::dxil::BarrierMode` (`src/ext/dxil_builder/include/dxil_builder/
//     dxil_types.h`) has NO wave-only execution or memory barrier mode: it only
//     exposes `SyncThreadGroup`, `UAVFenceGlobal`, `UAVFenceThreadGroup` and
//     `TGSMFence`, so `dx.op.barrier` cannot synchronize a single subgroup.
//   * Emitting `SyncThreadGroup` would deadlock whenever `sync_subgroup()` runs
//     under divergent control flow (the normal reason to use a wave barrier).
//   * `DxilFinalizeModule` strips LLVM `Attribute::Convergent` and DXIL relies on
//     `hlsl::OP::IsDxilOpWave` to identify wave operations, so a plain no-op
//     marker has no implicit execution/memory ordering contract.
//   * Therefore this backend does not provide a subgroup memory fence; the
//     operation is only a wave-reconvergence marker / no-op.
// Upgrade checklist when DXC/DXIL gains a native wave-only barrier or
// memory-ordering flag:
//   [ ] extend `BarrierMode` in `dxil_types.h` (or add a `dx.op` opcode in
//       `dxil_opcodes.h`),
//   [ ] verify/update `hlsl::OP::IsDxilOpWave` and the required validator
//       version / shader model in `select_required_shader_model`,
//   [ ] add a `DxilTargetFeatureMask` bit and wire it through `FeatureCheck` /
//       `ShaderSerializer`,
//   [ ] update `wave.cpp` lowering and the `sync_subgroup` dialect/codegen/GPU
//       tests to assert the new barrier/fence semantics under divergence.
// ---------------------------------------------------------------------------

namespace {

[[nodiscard]] std::array<uint32_t, 1u> single_index(uint32_t index) noexcept {
    return std::array<uint32_t, 1u>{index};
}

}// namespace

DxilCodegenContext::DxilCodegenContext(luisa::compute::Function ast_kernel,
                                       const xir::Module *module,
                                       const xir::FunctionDefinition &kernel,
                                       const luisa::compute::ShaderOption &option,
                                       const DxilTarget &target,
                                       luisa::dxil::ShaderModel shader_model,
                                       const DxilUniformPlan &uniforms,
                                       const DxilResourcePlan &resources,
                                       DxilRasterStage *raster_stage) noexcept
    : _ast_kernel{ast_kernel},
      _module{module},
      _kernel{kernel},
      _raster{raster_stage},
      _option{option},
      _target{target},
      _shader_model{shader_model},
      _uniforms{uniforms},
      _resources{resources},
      _builder{shader_model, "luisa_dxil"},
      _types{_builder, target.emulate_8bit, &_required_features},
      _block_size{raster_stage ? make_uint3(1u) : static_cast<const xir::KernelFunction &>(kernel).block_size()} {
    // A native 8-bit module is a DXIL 1.9 module: the `i8` value type only exists from
    // DXIL 1.9 on, so the container must declare the matching validator version even
    // when the target snapshot carries the older 1.7 default.
    auto validator_minor = target.validator_minor;
    if (!target.emulate_8bit && shader_model.at_least(6u, 9u) && validator_minor < 9u) {
        validator_minor = 9u;
    }
    // Shader Model 6.8 encodes every `WaveSize` record with tag 23
    // (`kDxilRangedWaveSizeTag`, three values Min/Max/Preferred), which requires
    // validator 1.8.
    if (shader_model.at_least(6u, 8u) && validator_minor < 8u) {
        validator_minor = 8u;
    }
    _builder.set_validator_version(target.validator_major, validator_minor);
    // The native profile never relies on min-precision float conversions.
    _builder.set_use_min_precision(false);
    // Legacy DXC always compiles with `-all_resources_bound`, and the DirectX
    // backend binds every descriptor a kernel can reach for the lifetime of the
    // PSO (the root signature is created with the complete argument list, and a
    // bindless heap never shrinks). Advertising the flag to the runtime lets the
    // driver skip its own out-of-bounds/`ResourceDescriptorHeap` fallbacks.
    _builder.set_all_resources_bound(true);
    // Preserve binary32 subnormals on SM 6.2+ for strict (non-fast-math)
    // shaders (matches IEEE-754 boundary behavior for ldexp/fmod). Fast-math
    // shaders use `Any` (DXC's default) consistently across all kernels so a
    // device's fast-math denorm behavior does not flip depending on whether a
    // kernel happens to emit SFU/transcendental unary ops.
    if (!option.enable_fast_math && target.max_shader_model.at_least(6u, 2u)) {
        _builder.set_denorm_mode(luisa::dxil::DenormMode::Preserve);
    }
    // Distinct buffer arguments may bind overlapping views of one resource, and a
    // volatile access must never be reordered against another access to the same
    // memory (plan 04 §5.1).
    _builder.set_resources_may_alias(resources.resources_may_alias);
    // Strict versus fast math (plan 04 §4). A strict compile installs the DXIL
    // `DisableMathRefactoring` shader flag, which also makes the builder stop
    // attaching fast-math flags to any later floating-point operation; a fast-math
    // compile installs instead the one documented flag set (no NaN/Inf/signed-zero
    // assumptions are needed by any source operation, but reassociation and
    // contraction are permitted, which is what `enable_fast_math` means).
    if (option.enable_fast_math) {
        _builder.set_default_fast_math_flags(luisa::dxil::FastMathFlags::fast());
    } else {
        _builder.set_disable_math_refactoring(true);
    }
    // -----------------------------------------------------------------------
    // M3b: effective wave size
    // -----------------------------------------------------------------------
    // A kernel-declared `allowed_warp_size()` (DSL `set_warp_size`) becomes the
    // module's `WaveSize` metadata, which only exists from Shader Model 6.6 on. The
    // ABI validator already rejected an illegal request and the target snapshot
    // already carries the device default, so the remaining work is to let the
    // kernel win and to record that the emitted module depends on wave-size
    // control.
      if (_raster) { return; }
      _wave_size = shader_model.at_least(6u, 6u) ? target.default_wave_size : luisa::nullopt;
      // A range request is carried by the target's ranged `WaveSize` record;
      // `allowed_warp_size()` only reports a single-lane request. The backend
      // has already downgraded an unsupported hint to the device default.
      auto subgroup_config = ast_kernel.subgroup_config();
      if (subgroup_config.mode == SubgroupSizeMode::Required &&
          subgroup_config.is_range() &&
          shader_model.at_least(6u, 8u)) {
          _wave_size = luisa::dxil::WaveSize{
              .min_lanes = static_cast<uint32_t>(subgroup_config.min_lanes),
              .max_lanes = static_cast<uint32_t>(subgroup_config.max_lanes),
              .preferred_lanes = static_cast<uint32_t>(subgroup_config.preferred_lanes)};
      } else if (auto allowed = ast_kernel.allowed_warp_size();
                 allowed.has_value() ||
                 (subgroup_config.mode == SubgroupSizeMode::Required &&
                  subgroup_config.min_lanes == 0u &&
                  subgroup_config.max_lanes == 0u &&
                  subgroup_config.preferred_lanes != 0u)) {
          auto lanes = allowed.has_value() ?
                           static_cast<uint32_t>(*allowed) :
                           static_cast<uint32_t>(subgroup_config.preferred_lanes);
          if (luisa::dxil::WaveSize::is_valid_lane_count(lanes) &&
              lanes >= target.wave_lane_count_min &&
              lanes <= target.wave_lane_count_max &&
              shader_model.at_least(6u, 6u)) {
              _wave_size = luisa::dxil::WaveSize{.lane_count = lanes};
          }
      }
    // Any emitted `WaveSize`/`WaveSizeRange` record is a real dependency on the
    // device wave-size-control capability, whether it came from the kernel's
    // `allowed_warp_size()` or from the target's device default.
    if (_wave_size.has_value() && shader_model.at_least(6u, 6u)) {
        _required_features |= DxilTargetFeatureMask::WaveSizeControl;
    }
}

bool DxilCodegenContext::has_errors() const noexcept {
    for (auto &&diagnostic : _diagnostics) {
        if (diagnostic.severity == DxilDiagnosticSeverity::Error) { return true; }
    }
    return false;
}

void DxilCodegenContext::add_error(luisa::string_view stage, luisa::string message) noexcept {
    _diagnostics.emplace_back(DxilDiagnostic{
        .severity = DxilDiagnosticSeverity::Error,
        .stage = luisa::string{stage},
        .message = std::move(message)});
}

void DxilCodegenContext::add_error_at(const xir::Instruction *instruction,
                                      luisa::string message) noexcept {
    if (instruction != nullptr) {
        auto identifier = instruction->intrinsic_identifier();
        message = luisa::format("{} [{}]", message, identifier);
    }
    add_error("codegen", std::move(message));
}

luisa::vector<const xir::BasicBlock *>
DxilCodegenContext::compute_reverse_post_order(
    const xir::FunctionDefinition *definition) const noexcept {
    luisa::vector<const xir::BasicBlock *> post_order;
    auto *entry = definition == nullptr ? nullptr : definition->body_block();
    if (entry == nullptr) { return post_order; }
    struct Frame {
        const xir::BasicBlock *block{nullptr};
        luisa::vector<const xir::BasicBlock *> successors;
        size_t next{0u};
    };
    luisa::vector<Frame> stack;
    luisa::unordered_set<const xir::BasicBlock *> visited;
    auto push = [&stack](const xir::BasicBlock *block) {
        Frame frame;
        frame.block = block;
        block->traverse_successors(false, [&frame](const xir::BasicBlock *successor) noexcept {
            frame.successors.emplace_back(successor);
        });
        stack.emplace_back(std::move(frame));
    };
    visited.emplace(entry);
    push(entry);
    while (!stack.empty()) {
        auto index = stack.size() - 1u;
        if (stack[index].next < stack[index].successors.size()) {
            auto *successor = stack[index].successors[stack[index].next++];
            if (successor != nullptr && visited.emplace(successor).second) {
                push(successor);
            }
        } else {
            post_order.emplace_back(stack[index].block);
            stack.pop_back();
        }
    }
    std::reverse(post_order.begin(), post_order.end());
    return post_order;
}

bool DxilCodegenContext::emit() noexcept {
    if (_block_size.x == 0u || _block_size.y == 0u || _block_size.z == 0u) {
        add_error("codegen", "the kernel block size has a zero dimension");
        return false;
    }
    // M4a: a debug shader that can hit a runtime range check registers its
    // `LC OOB access` report *first*, so the violation report is always printer slot 0
    // - exactly like the legacy HLSL path - and can never be confused with a user
    // print site.
    if (is_debug_oob_check_enabled(_option) &&
        module_has_oob_checkable_access(_ast_kernel, _module)) {
        (void)ensure_oob_printer_index();
    }
    // The callable graph is frozen before anything is declared: its order is the
    // predeclaration order and the body emission order, so two compiles of the
    // same module produce identical DXIL.
    collect_reachable_callables();
    FunctionScope kernel_scope;
    kernel_scope.function = &_kernel;
    kernel_scope.definition = &_kernel;
    kernel_scope.is_kernel = true;
    kernel_scope.emission_order = compute_reverse_post_order(&_kernel);
    if (kernel_scope.emission_order.empty()) {
        add_error("codegen", "the kernel has no reachable basic block");
        return false;
    }
    if (!create_module_frame()) { return false; }
    kernel_scope.function_id = _entry_function;
    declare_callable_functions();
    if (has_errors()) { return false; }
    if (!emit_function_body(kernel_scope)) { return false; }
    _callable_scopes.reserve(_reachable_callables.size());
    for (auto *callable : _reachable_callables) {
        auto fn_it = _function_ids.find(callable);
        if (fn_it == _function_ids.end()) {
            add_error("codegen",
                      "internal error: a reachable callable has no predeclared DXIL "
                      "function");
            return false;
        }
        _callable_scopes.emplace_back();
        auto &scope = _callable_scopes.back();
        scope.function = callable;
        scope.definition = callable;
        scope.is_kernel = false;
        scope.function_id = fn_it->second;
        scope.emission_order = compute_reverse_post_order(callable);
        if (scope.emission_order.empty()) {
            add_error("codegen",
                      luisa::format("outlined callable #{} has no reachable basic block",
                                    _callable_scopes.size() - 1u));
            return false;
        }
        if (!emit_function_body(scope)) { return false; }
    }
    _current_scope = nullptr;
    _emission_order.clear();
    // The float32 denorm mode is decided once every body (kernel and reachable
    // callables) has been emitted. NVIDIA D3D12 drivers reject
    // `CreateComputePipelineState` with E_OUTOFMEMORY for a shader that combines
    // `fp32-denorm-mode="preserve"` with SFU/transcendental `dx.op.unary` ops
    // (`Exp`, `Log`, `Sqrt`, `Rsqrt`, trig/hyperbolic), so such a module uses
    // `Any` (DXC's default). Shaders without those ops keep the `Preserve` mode
    // installed by the constructor, i.e. binary32 subnormals stay intact for
    // `fmod`, `ldexp`, and IEEE-754 boundary behavior on SM 6.2+.
    if (_uses_exp_or_log) {
        _builder.set_denorm_mode(luisa::dxil::DenormMode::Any);
    }
    _succeeded = !has_errors();
    return _succeeded;
}

bool DxilCodegenContext::emit_function_body(FunctionScope &scope) noexcept {
    _current_scope = &scope;
    _emission_order = scope.emission_order;
    declare_xir_blocks();
    if (has_errors()) { return false; }
    // M4a: the printer handles of `@main`'s entry block never dominate an outlined
    // callee, so a callable that can print (or guard) materializes its own pair in its
    // own entry block and restores the kernel's handles afterwards: `@main` is emitted
    // first, and its handles must stay valid for the rest of the compile.
    auto saved_counter_handle = _print_counter_handle;
    auto saved_buffer_handle = _print_buffer_handle;
    auto restore_printer_handles = [&]() noexcept {
        _print_counter_handle = saved_counter_handle;
        _print_buffer_handle = saved_buffer_handle;
    };
    if (scope.is_kernel) {
        // Dispatch metadata and the global thread ids exist before any special
        // register is materialized, so DISPATCH_ID/DISPATCH_SIZE/KERNEL_ID can be
        // built from them. All of this lives in the kernel entry block, which is
        // exactly why a callable that reads a special register must be inlined by
        // the normalizer instead of being emitted as an outlined function.
        materialize_global_values(_entry_block);
        declare_phi_nodes();
        // The alloca prologue must run before the bounds guard terminates the
        // entry block: LLVM requires every alloca of a function in its entry block.
        if (_uniforms.raw_alignment) { emit_uniform_argument_loads(); }
        declare_allocas();
        if (_raster) {
            _builder.set_build_point(_entry_block);
            _builder.create_branch(_body_block);
            _builder.set_build_point(_exit_block);
            _builder.create_return();
            _builder.set_build_point(_body_block);
        } else {
            emit_dispatch_bounds_guard();
        }
        if (!_uniforms.raw_alignment) { emit_uniform_argument_loads(); }
    } else {
        declare_phi_nodes();
        // A callable materializes its constants, undef values and special
        // registers in its own entry block, which dominates every reachable block
        // of the outlined function.
        if (auto entry_it = _blocks.find(_emission_order.front()); entry_it != _blocks.end()) {
            materialize_global_values(entry_it->second);
            // M4a: the printer handles of `@main`'s entry block never dominate an
            // outlined callee, so a callable that can print or guard materializes its
            // own pair here. It runs after the PHI declaration (LLVM requires every
            // PHI node at the very top of its block) and before the alloca prologue.
            if (_has_printer_resources) { materialize_printer_handles(); }
        }
        declare_allocas();
    }
    if (has_errors()) { return false; }
    for (auto *block : scope.emission_order) {
        emit_block(block);
    }
// PHI incoming edges are patched after every block of *this* function exists,
    // so a back edge can name a value that is defined later in program order.
    patch_phi_incoming();
    _current_scope = nullptr;
    restore_printer_handles();
    // `_addresses` keeps the reference-parameter images that were registered by
    // the callable predeclaration pass, so it is *not* cleared here; the map is
    // keyed by XIR value identity, which is unique across the whole module.
    return !has_errors();
}

void DxilCodegenContext::declare_xir_blocks() noexcept {
    auto *entry = _emission_order.front();
    auto is_kernel = _current_scope != nullptr && _current_scope->is_kernel;
    auto function_id = _current_scope == nullptr ? luisa::dxil::FunctionId{} :
                                                  _current_scope->function_id;
    for (auto i = size_t{0u}; i < _emission_order.size(); ++i) {
        auto *block = _emission_order[i];
        if (is_kernel && block == entry) {
            // The kernel entry block continues in the prologue body block, so
            // the uniform loads emitted there dominate every kernel instruction.
            _blocks.emplace(block, _body_block);
        } else {
            auto name = (!is_kernel && i == 0u) ?
                            luisa::string{"entry"} :
                            luisa::format("bb{}", i);
            auto id = _builder.make_block(function_id, name);
            if (!id) {
                add_error("codegen", luisa::format("failed to create basic block {}", i));
                continue;
            }
            _blocks.emplace(block, id);
        }
    }
    // Every XIR block starts out ending in exactly the block it was mapped to.
    for (auto &&[block, id] : _blocks) {
        _block_exits.insert_or_assign(block, id);
    }
}

void DxilCodegenContext::materialize_global_values(luisa::dxil::BlockId block) noexcept {
    // Constants, undefined values and special registers never depend on a
    // specific block, so they are all materialized in the entry block. Doing
    // this up front lets the PHI patching phase add incoming edges without
    // needing an open block.
    _builder.set_build_point(block);
    luisa::unordered_set<const xir::Value *> visited;
    auto visit = [&](const xir::Value *value) noexcept {
        if (value == nullptr || !visited.emplace(value).second) { return; }
        auto tag = value->derived_value_tag();
        if (tag == xir::DerivedValueTag::CONSTANT ||
            tag == xir::DerivedValueTag::UNDEFINED ||
            tag == xir::DerivedValueTag::SPECIAL_REGISTER) {
            (void)emit_value(value);
        }
    };
    for (auto *block : _emission_order) {
        for (auto *instruction : block->instructions()) {
            for (auto i = 0u; i < instruction->operand_count(); ++i) {
                visit(instruction->operand(i));
            }
        }
    }
}

void DxilCodegenContext::declare_phi_nodes() noexcept {
    for (auto *block : _emission_order) {
        auto block_it = _blocks.find(block);
        if (block_it == _blocks.end()) { continue; }
        _builder.set_build_point(block_it->second);
        for (auto *instruction : block->instructions()) {
            if (instruction->derived_instruction_tag() !=
                xir::DerivedInstructionTag::PHI) {
                continue;
            }
            auto *phi = static_cast<const xir::PhiInst *>(instruction);
            auto type = _types.register_type(phi->type());
            if (!type) {
                add_error_at(instruction,
                             luisa::format("PHI value type '{}' is not representable: {}",
                                           phi->type() == nullptr ? "<null>" :
                                                                    phi->type()->description(),
                                           dxil_type_rejection_reason(phi->type())));
                continue;
            }
            auto value = _builder.create_phi(
                type, static_cast<uint32_t>(phi->incoming_count()));
            if (!value) {
                add_error_at(instruction, "failed to create the PHI node");
                continue;
            }
            _values.emplace(instruction, value);
        }
    }
}

void DxilCodegenContext::clear_block_bindless_cache() noexcept {
    _block_bindless_descriptors.clear();
    _block_bindless_typed_bases.clear();
    _block_bindless_handles.clear();
}

void DxilCodegenContext::emit_block(const xir::BasicBlock *block) noexcept {
    auto block_it = _blocks.find(block);
    if (block_it == _blocks.end()) {
        add_error("codegen", "internal error: a reachable basic block has no DXIL block");
        return;
    }
    _current_xir_block = block;
    clear_block_bindless_cache();
    _builder.set_build_point(block_it->second);
    for (auto *instruction : block->instructions()) {
        auto tag = instruction->derived_instruction_tag();
        if (tag == xir::DerivedInstructionTag::PHI) { continue; }
        if (_values.contains(instruction)) { continue; }
        auto value = emit_instruction(instruction);
        if (value) { _values.emplace(instruction, value); }
    }
    clear_block_bindless_cache();
    _current_xir_block = nullptr;
}

void DxilCodegenContext::patch_phi_incoming() noexcept {
    // Counts how many LLVM CFG edges `pred_block` emitted to `target_block`.
    // XIR stores one PhiIncoming per unique predecessor block, while LLVM IR
    // requires one incoming entry per CFG edge (e.g. two distinct switch cases
    // targeting the same non-default block).
    auto emitted_edge_count = [](const xir::BasicBlock *pred_block,
                                 const xir::BasicBlock *target_block) noexcept -> size_t {
        if (pred_block == nullptr || target_block == nullptr) { return 1u; }
        auto *term = pred_block->terminator();
        if (term == nullptr) { return 1u; }
        switch (term->derived_instruction_tag()) {
            case xir::DerivedInstructionTag::INDEXED_BRANCH: {
                auto *br = static_cast<const xir::IndexedBranchTerminatorInstruction *>(term);
                if (br->default_block() == target_block) {
                    // Cases targeting `default_block` are omitted during emission.
                    return 1u;
                }
                auto count = size_t{0u};
                for (auto i = size_t{0u}; i < br->case_count(); ++i) {
                    if (br->case_block(i) == target_block) { ++count; }
                }
                return count > 0u ? count : 1u;
            }
            default:
                return 1u;
        }
    };
    for (auto *block : _emission_order) {
        for (auto *instruction : block->instructions()) {
            if (instruction->derived_instruction_tag() !=
                xir::DerivedInstructionTag::PHI) {
                continue;
            }
            auto *phi = static_cast<const xir::PhiInst *>(instruction);
            auto value_it = _values.find(instruction);
            if (value_it == _values.end()) { continue; }
            for (auto i = size_t{0u}; i < phi->incoming_count(); ++i) {
                auto incoming = phi->incoming(i);
                auto value = emit_value(incoming.value);
                auto predecessor = incoming.block == nullptr ?
                                       luisa::dxil::BlockId{} :
                                       block_exit_id(incoming.block);
                if (!value || !predecessor) {
                    add_error_at(instruction,
                                 luisa::format("PHI incoming edge {} cannot be resolved "
                                               "for the native DXIL target",
                                               i));
                    continue;
                }
                auto phi_entries_for_pred = size_t{0u};
                for (auto j = size_t{0u}; j < phi->incoming_count(); ++j) {
                    if (phi->incoming(j).block == incoming.block) {
                        ++phi_entries_for_pred;
                    }
                }
                auto repeat = phi_entries_for_pred == 1u ?
                                  emitted_edge_count(incoming.block, block) :
                                  size_t{1u};
                for (auto r = size_t{0u}; r < repeat; ++r) {
                    _builder.add_phi_incoming(value_it->second, value, predecessor);
                }
            }
        }
    }
}

luisa::dxil::BlockId DxilCodegenContext::block_id(const xir::BasicBlock *block) noexcept {
    if (block == nullptr) { return {}; }
    auto it = _blocks.find(block);
    if (it == _blocks.end()) {
        add_error("codegen",
                  "a branch targets a basic block that is not reachable from the "
                  "kernel entry");
        return {};
    }
    return it->second;
}

luisa::dxil::BlockId DxilCodegenContext::block_exit_id(const xir::BasicBlock *block) noexcept {
    if (block == nullptr) { return {}; }
    if (auto it = _block_exits.find(block); it != _block_exits.end()) {
        return it->second;
    }
    return block_id(block);
}

luisa::dxil::BlockId DxilCodegenContext::split_block_here(const xir::BasicBlock *block,
                                                          luisa::string_view name) noexcept {
    auto function_id = _current_scope == nullptr ? luisa::dxil::FunctionId{} :
                                                  _current_scope->function_id;
    if (!function_id) {
        add_error("codegen", "cannot split a block outside a DXIL function");
        return {};
    }
    auto id = _builder.make_block(function_id, name);
    if (!id) {
        add_error("codegen", "failed to create a continuation block");
        return {};
    }
    if (block != nullptr) { _block_exits.insert_or_assign(block, id); }
    _builder.set_build_point(id);
    return id;
}

luisa::dxil::ValueId DxilCodegenContext::emit_value(const xir::Value *value) noexcept {
    if (value == nullptr) { return {}; }
    if (auto it = _values.find(value); it != _values.end()) { return it->second; }
    luisa::dxil::ValueId result{};
    switch (value->derived_value_tag()) {
        case xir::DerivedValueTag::CONSTANT: {
            auto *constant = static_cast<const xir::Constant *>(value);
            result = _types.emit_constant(constant->type(), constant->data());
            if (!result) {
                add_error("codegen",
                          luisa::format("constant of type '{}' cannot be emitted for "
                                        "the native DXIL target: {}",
                                        constant->type() == nullptr ? "<null>" :
                                                                      constant->type()->description(),
                                        dxil_type_rejection_reason(constant->type())));
            }
            break;
        }
        case xir::DerivedValueTag::UNDEFINED: {
            auto type = _types.register_type(value->type());
            if (!type) {
                add_error("codegen",
                          luisa::format("undefined value of type '{}' is not "
                                        "representable: {}",
                                        value->type() == nullptr ? "<null>" :
                                                                   value->type()->description(),
                                        dxil_type_rejection_reason(value->type())));
                break;
            }
            // DXIL validation forbids reading uninitialized values (`undef`) in
            // arithmetic/select instructions (`InstrNoReadingUninitialized`) and
            // storing `undef` into UAVs (`InstrUndefinedValueForUAVStore`), and
            // LLVM O1 can fold `undef` loop-exit branches into dead loops.
            // Materialize XIR `Undefined` as a typed zero constant instead.
            result = _builder.make_null_constant(type);
            break;
        }
        case xir::DerivedValueTag::SPECIAL_REGISTER: {
            auto *reg = static_cast<const xir::SpecialRegister *>(value);
            result = emit_special_register(reg->derived_special_register_tag());
            break;
        }
        case xir::DerivedValueTag::ARGUMENT:
            add_error("codegen",
                      luisa::format("kernel argument '{}' was used before its prologue "
                                    "load",
                                    value->type() == nullptr ? "<null>" :
                                                               value->type()->description()));
            break;
        case xir::DerivedValueTag::INSTRUCTION: {
            auto *instruction = static_cast<const xir::Instruction *>(value);
            add_error("codegen",
                      luisa::format("an instruction value ({} of type '{}') is used "
                                    "before its definition block was emitted "
                                    "(dominance violation)",
                                    xir::to_string(instruction->derived_instruction_tag()),
                                    value->type() == nullptr ?
                                        "<null>" :
                                        value->type()->description()));
            break;
        }
        case xir::DerivedValueTag::FUNCTION:
        case xir::DerivedValueTag::BASIC_BLOCK:
            add_error("codegen", "functions and basic blocks are not values");
            break;
    }
    if (result) { _values.emplace(value, result); }
    return result;
}

luisa::dxil::ValueId DxilCodegenContext::emit_special_register(
    xir::DerivedSpecialRegisterTag tag) noexcept {
    // Dispatch metadata is materialized once in the kernel entry block, so a
    // special register read from an outlined callable has no dominating value to
    // reuse. Normalization inlines exactly those callables; on the exact-XIR path
    // the dialect validator rejects the callable.
    if (_current_scope != nullptr && !_current_scope->is_kernel) {
        add_error("codegen",
                  luisa::format("special register '{}' is read inside an outlined "
                                "callable; a callable using dispatch/thread builtins "
                                "must be inlined before the native DXIL handoff",
                                xir::to_string(tag)));
        return {};
    }
      auto key = static_cast<uint32_t>(tag);
      if (auto it = _special_registers.find(key); it != _special_registers.end()) {
          return it->second;
      }
      if (_raster) {
          // A raster (VS/PS) stage has no thread group / `numthreads` / dispatch
          // grid, so the compute-only special registers have no legal DXIL
          // lowering there. `SUBGROUP_ID`/`SUBGROUP_COUNT` are compute-only as
          // well: `dx.op.getGroupWaveIndex/Count` (SM 6.10) is
          // Compute|Mesh|Amplification|Node and the portable fallback uses
          // `dx.op.flattenedThreadIdInGroup`.
          switch (tag) {
              case xir::DerivedSpecialRegisterTag::THREAD_ID:
              case xir::DerivedSpecialRegisterTag::BLOCK_ID:
              case xir::DerivedSpecialRegisterTag::DISPATCH_ID:
              case xir::DerivedSpecialRegisterTag::BLOCK_SIZE:
              case xir::DerivedSpecialRegisterTag::DISPATCH_SIZE:
              case xir::DerivedSpecialRegisterTag::SUBGROUP_COUNT:
              case xir::DerivedSpecialRegisterTag::SUBGROUP_ID:
                  add_error("codegen",
                            luisa::format("special register '{}' is compute-only and has no "
                                          "DXIL vertex/pixel stage equivalent",
                                          xir::to_string(tag)));
                  return {};
              default: break;
          }
      }
      auto info = classify_special_register_tag(tag);
    if (!info.accepted()) {
        add_error("codegen",
                  luisa::format("special register '{}' is not supported by the native "
                                "DXIL profile: {}",
                                xir::to_string(tag), info.reason));
        return {};
    }
    auto i32 = _builder.make_int_type(32u);
    auto void_type = _builder.make_void_type();
    auto uint3_type = _builder.make_vector_type(i32, 3u);
    luisa::dxil::ValueId result{};
    switch (tag) {
        case xir::DerivedSpecialRegisterTag::THREAD_ID: {
            std::array<luisa::dxil::ValueId, 3u> lanes{
                _builder.create_thread_id_in_group(0u),
                _builder.create_thread_id_in_group(1u),
                _builder.create_thread_id_in_group(2u)};
            result = assemble_lanes(uint3_type, luisa::span<const luisa::dxil::ValueId>{lanes.data(), lanes.size()});
            break;
        }
        case xir::DerivedSpecialRegisterTag::BLOCK_ID: {
            std::array<luisa::dxil::ValueId, 3u> lanes{
                _builder.create_group_id(0u),
                _builder.create_group_id(1u),
                _builder.create_group_id(2u)};
            result = assemble_lanes(uint3_type, luisa::span<const luisa::dxil::ValueId>{lanes.data(), lanes.size()});
            break;
        }
        case xir::DerivedSpecialRegisterTag::DISPATCH_ID: {
            std::array<luisa::dxil::ValueId, 3u> lanes{
                _thread_id[0], _thread_id[1], _thread_id[2]};
            result = assemble_lanes(uint3_type, luisa::span<const luisa::dxil::ValueId>{lanes.data(), lanes.size()});
            break;
        }
        case xir::DerivedSpecialRegisterTag::DISPATCH_SIZE: {
            std::array<luisa::dxil::ValueId, 3u> lanes{
                _dispatch_size[0], _dispatch_size[1], _dispatch_size[2]};
            result = assemble_lanes(uint3_type, luisa::span<const luisa::dxil::ValueId>{lanes.data(), lanes.size()});
            break;
        }
        case xir::DerivedSpecialRegisterTag::KERNEL_ID: {
            result = _kernel_id;
            break;
        }
        case xir::DerivedSpecialRegisterTag::BLOCK_SIZE: {
            std::array<luisa::dxil::ValueId, 3u> lanes{
                _builder.make_int_constant(32u, _block_size.x),
                _builder.make_int_constant(32u, _block_size.y),
                _builder.make_int_constant(32u, _block_size.z)};
            result = assemble_lanes(uint3_type, luisa::span<const luisa::dxil::ValueId>{lanes.data(), lanes.size()});
            break;
        }
        case xir::DerivedSpecialRegisterTag::WARP_LANE_ID:
        case xir::DerivedSpecialRegisterTag::WARP_SIZE: {
            // M3b: `dx.op.waveGetLaneIndex` / `dx.op.waveGetLaneCount`, both of
            // which are `void`-overloaded wave intrinsics that return one `i32`.
            result = emit_wave_scalar_op(
                tag == xir::DerivedSpecialRegisterTag::WARP_LANE_ID ?
                    luisa::dxil::DxilOpCode::WaveGetLaneIndex :
                    luisa::dxil::DxilOpCode::WaveGetLaneCount,
                void_type, {});
            break;
        }
        case xir::DerivedSpecialRegisterTag::SUBGROUP_COUNT:
        case xir::DerivedSpecialRegisterTag::SUBGROUP_ID: {
            // SM 6.10 has the native group-relative wave queries
            // (`dx.op.getGroupWaveCount` / `dx.op.getGroupWaveIndex`). The
            // `select_required_shader_model` pass lifts the module to SM 6.10
            // whenever the target can provide it, so `_shader_model` is the
            // authoritative gate. On SM 6.0-6.9 the portable arithmetic form is
            // exact as well: `ceil(block_threads / lane_count)` for the count and
            // `flattened_thread_id / lane_count` for the index (D3D12 forms waves
            // from consecutive linear thread indices in a thread group).
            if (_shader_model.at_least(6u, 10u)) {
                record_required_feature(DxilTargetFeatureMask::GroupWaveId);
                result = emit_wave_scalar_op(
                    tag == xir::DerivedSpecialRegisterTag::SUBGROUP_COUNT ?
                        luisa::dxil::DxilOpCode::GetGroupWaveCount :
                        luisa::dxil::DxilOpCode::GetGroupWaveIndex,
                    void_type, {});
                break;
            }
            auto lane_count = emit_wave_scalar_op(
                luisa::dxil::DxilOpCode::WaveGetLaneCount, void_type, {});
            if (!lane_count) {
                add_error("codegen", "failed to read the wave lane count for the subgroup query");
                break;
            }
            if (tag == xir::DerivedSpecialRegisterTag::SUBGROUP_COUNT) {
                auto threads = uint64_t{_block_size.x} * uint64_t{_block_size.y} *
                               uint64_t{_block_size.z};
                auto total = _builder.make_int_constant(32u, threads);
                auto one = _builder.make_int_constant(32u, 1u);
                auto lane_minus_one = _builder.create_bin_op(luisa::dxil::BinaryOp::Sub,
                                                             lane_count, one);
                auto numerator = _builder.create_bin_op(luisa::dxil::BinaryOp::Add,
                                                        total, lane_minus_one);
                if (!lane_minus_one || !numerator) {
                    add_error("codegen", "failed to compute the subgroup count numerator");
                    break;
                }
                result = _builder.create_bin_op(luisa::dxil::BinaryOp::UDiv,
                                                numerator, lane_count);
            } else {
                auto flattened = _builder.create_flattened_thread_id_in_group();
                if (!flattened) {
                    add_error("codegen", "failed to read the flattened group thread index");
                    break;
                }
                result = _builder.create_bin_op(luisa::dxil::BinaryOp::UDiv,
                                                flattened, lane_count);
            }
            if (!result) {
                add_error("codegen", "failed to compute the subgroup query");
            }
            break;
        }
        case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_EQ:
        case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_GE:
        case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_GT:
        case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_LE:
        case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_LT: {
            auto lane_id = emit_wave_scalar_op(luisa::dxil::DxilOpCode::WaveGetLaneIndex,
                                               void_type, {});
            auto lane_count = emit_wave_scalar_op(luisa::dxil::DxilOpCode::WaveGetLaneCount,
                                                  void_type, {});
            if (!lane_id || !lane_count) {
                add_error("codegen", "failed to read the wave lane index/count for the lane mask");
                break;
            }
            result = emit_warp_lane_mask(tag, lane_id, lane_count);
            break;
        }
        case xir::DerivedSpecialRegisterTag::RASTER_OBJECT_ID:
        case xir::DerivedSpecialRegisterTag::RASTER_BARYCENTRICS:
        case xir::DerivedSpecialRegisterTag::RASTER_FRONT_FACING:
        case xir::DerivedSpecialRegisterTag::RASTER_BASE_INSTANCE:
            add_error("codegen",
                      luisa::format("special register '{}' is not implemented in the "
                                    "native DXIL profile",
                                    xir::to_string(tag)));
            break;
    }
    if (result) { _special_registers.emplace(key, result); }
    return result;
}

luisa::dxil::ValueId DxilCodegenContext::assemble_lanes(
    const luisa::compute::Type *type,
    luisa::span<const luisa::dxil::ValueId> lanes) noexcept {
    if (type == nullptr) { return {}; }
    if (lanes.empty()) {
        add_error("codegen", "cannot assemble a value with no lane");
        return {};
    }
    if (lanes.size() == 1u) { return lanes.front(); }
    auto vector_type = _types.register_type(type);
    if (!vector_type) {
        add_error("codegen",
                  luisa::format("vector type '{}' is not representable: {}",
                                type->description(),
                                dxil_type_rejection_reason(type)));
        return {};
    }
    return assemble_lanes(vector_type, lanes);
}

luisa::dxil::ValueId DxilCodegenContext::assemble_lanes(
    luisa::dxil::TypeId vector_type,
    luisa::span<const luisa::dxil::ValueId> lanes) noexcept {
    if (!vector_type || lanes.empty()) { return {}; }
    if (lanes.size() == 1u) { return lanes.front(); }
    auto result = _builder.make_undef(vector_type);
    for (auto i = 0u; i < lanes.size(); ++i) {
        auto index = _builder.make_int_constant(32u, i);
        result = _builder.create_insert_element(result, lanes[i], index);
        if (!result) {
            add_error("codegen", "failed to assemble a vector lane");
            return {};
        }
    }
    return result;
}

luisa::dxil::ValueId DxilCodegenContext::insert_value_at(luisa::dxil::ValueId aggregate,
                                                         luisa::dxil::ValueId value,
                                                         uint32_t index) noexcept {
    auto indices = single_index(index);
    return _builder.create_insert_value(aggregate, value,
                                        luisa::span<const uint32_t>{indices.data(),
                                                                    indices.size()});
}

luisa::dxil::ValueId DxilCodegenContext::extract_value_at(luisa::dxil::ValueId aggregate,
                                                          uint32_t index) noexcept {
    auto indices = single_index(index);
    return _builder.create_extract_value(aggregate,
                                         luisa::span<const uint32_t>{indices.data(),
                                                                     indices.size()});
}

// ---------------------------------------------------------------------------
// Register <-> memory conversions (recursive, `bool` = i1 <-> i32)
// ---------------------------------------------------------------------------
luisa::dxil::ValueId DxilCodegenContext::to_memory_value(const luisa::compute::Type *type,
                                                         luisa::dxil::ValueId value) noexcept {
    if (!value || type == nullptr) { return {}; }
    if (!is_dxil_value_type(type)) { return {}; }
    if (!_types.contains_bool(type)) { return value; }
    auto i32 = _builder.make_int_type(32u);
    if (type->is_scalar()) {
        auto memory = _types.memory_type(type);
        return _builder.create_cast(luisa::dxil::CastOp::ZExt, value, memory);
    }
    if (type->is_vector()) {
        auto memory = _types.memory_type(type);
        if (!memory) { return {}; }
        return _builder.create_cast(luisa::dxil::CastOp::ZExt, value, memory);
    }
    // Aggregate: convert every logical member and rebuild the aggregate.
    auto register_type = _types.register_type(type);
    if (!register_type) { return {}; }
    auto result = _builder.make_undef(register_type);
    auto count = type->is_matrix() || type->is_array() || type->is_cooperative_vector() ?
                     type->dimension() :
                     static_cast<uint32_t>(type->members().size());
    for (auto i = 0u; i < count; ++i) {
        auto member = extract_value_at(value, i);
        auto offset = uint32_t{0u};
        auto *member_type = static_cast<const Type *>(nullptr);
        if (!member || !dxil_aggregate_member(type, i, DxilLayoutKind::Memory,
                                              offset, member_type)) {
            return {};
        }
        auto converted = to_memory_value(member_type, member);
        if (!converted) { return {}; }
        result = insert_value_at(result, converted, i);
        if (!result) { return {}; }
    }
    return result;
}

luisa::dxil::ValueId DxilCodegenContext::to_register_value(const luisa::compute::Type *type,
                                                           luisa::dxil::ValueId value) noexcept {
    if (!value || type == nullptr) { return {}; }
    if (!is_dxil_value_type(type)) { return {}; }
    if (!_types.contains_bool(type)) { return value; }
    if (type->is_scalar()) {
        auto zero = _builder.make_int_constant(32u, 0u);
        return _builder.create_cmp(luisa::dxil::CmpPred::ICmpNE, value, zero);
    }
    if (type->is_vector()) {
        auto memory = _types.memory_type(type);
        if (!memory) { return {}; }
        auto zero = _builder.make_null_constant(memory);
        return _builder.create_cmp(luisa::dxil::CmpPred::ICmpNE, value, zero);
    }
    auto register_type = _types.register_type(type);
    if (!register_type) { return {}; }
    auto result = _builder.make_undef(register_type);
    auto count = type->is_matrix() || type->is_array() || type->is_cooperative_vector() ?
                     type->dimension() :
                     static_cast<uint32_t>(type->members().size());
    for (auto i = 0u; i < count; ++i) {
        auto member = extract_value_at(value, i);
        auto offset = uint32_t{0u};
        auto *member_type = static_cast<const Type *>(nullptr);
        if (!member || !dxil_aggregate_member(type, i, DxilLayoutKind::Memory,
                                              offset, member_type)) {
            return {};
        }
        auto converted = to_register_value(member_type, member);
        if (!converted) { return {}; }
        result = insert_value_at(result, converted, i);
        if (!result) { return {}; }
    }
    return result;
}

// ---------------------------------------------------------------------------
// M4d-2: the software BF16 <-> binary32 conversion pair
// ---------------------------------------------------------------------------
namespace {

// Scalar-or-vector lane count of a `bfloat16` payload type, and the matching DXIL
// vector type of one scalar width (the conversion works on `f32`/`i32`).
[[nodiscard]] luisa::dxil::TypeId bf16_lane_vector_type(luisa::dxil::Builder &builder,
                                                       luisa::dxil::TypeId scalar,
                                                       uint32_t lanes) noexcept {
    return lanes <= 1u ? scalar : builder.make_vector_type(scalar, lanes);
}

}// namespace

luisa::dxil::ValueId DxilCodegenContext::emit_bf16_to_f32(
    luisa::dxil::ValueId value, const luisa::compute::Type *bf16_type) noexcept {
    if (!value || bf16_type == nullptr || !dxil_has_bfloat16_element(bf16_type)) {
        return {};
    }
    auto i32 = _builder.make_int_type(32u);
    auto f32 = _builder.make_float_type(32u);
    auto widen_lane = [&](luisa::dxil::ValueId lane) noexcept -> luisa::dxil::ValueId {
        // Exact: a BF16 payload is the top half of its binary32 value, and `zext`
        // keeps all 16 bits (a `sext` would corrupt the sign for a negative value).
        auto wide = _builder.create_cast(luisa::dxil::CastOp::ZExt, lane, i32);
        if (!wide) { return {}; }
        auto shifted = _builder.create_bin_op(luisa::dxil::BinaryOp::Shl, wide,
                                              _builder.make_int_constant(32u, 16u));
        if (!shifted) { return {}; }
        return _builder.create_cast(luisa::dxil::CastOp::BitCast, shifted, f32);
    };
    auto lanes = dxil_lane_count(bf16_type);
    if (lanes <= 1u) {
        auto result = widen_lane(value);
        if (!result) {
            add_error("codegen", "failed to widen a bfloat16 value to binary32");
        }
        return result;
    }
    luisa::vector<luisa::dxil::ValueId> widened;
    widened.reserve(lanes);
    for (auto i = uint32_t{0u}; i < lanes; ++i) {
        auto lane = _builder.create_extract_element(
            value, _builder.make_int_constant(32u, i));
        if (!lane) {
            add_error("codegen", "failed to extract a bfloat16 vector lane");
            return {};
        }
        auto wide = widen_lane(lane);
        if (!wide) {
            add_error("codegen", "failed to widen a bfloat16 vector lane to binary32");
            return {};
        }
        widened.emplace_back(wide);
    }
    return assemble_lanes(bf16_lane_vector_type(_builder, f32, lanes),
                          luisa::span<const luisa::dxil::ValueId>{widened.data(),
                                                                  widened.size()});
}

luisa::dxil::ValueId DxilCodegenContext::emit_f32_to_bf16(
    luisa::dxil::ValueId value, const luisa::compute::Type *bf16_type) noexcept {
    if (!value || bf16_type == nullptr || !dxil_has_bfloat16_element(bf16_type)) {
        return {};
    }
    auto i32 = _builder.make_int_type(32u);
    auto i16 = _builder.make_int_type(16u);
    auto narrow_lane = [&](luisa::dxil::ValueId lane) noexcept -> luisa::dxil::ValueId {
        auto u = _builder.create_cast(luisa::dxil::CastOp::BitCast, lane, i32);
        if (!u) { return {}; }
        auto abs_bits = _builder.create_bin_op(luisa::dxil::BinaryOp::And, u,
                                               _builder.make_int_constant(32u, 0x7fffffffu));
        auto is_nan = _builder.create_cmp(luisa::dxil::CmpPred::ICmpUGT, abs_bits,
                                          _builder.make_int_constant(32u, 0x7f800000u));
        auto hi = _builder.create_bin_op(luisa::dxil::BinaryOp::LShr, u,
                                         _builder.make_int_constant(32u, 16u));
        // A NaN stays a quiet NaN with a non-zero payload: the exponent bits are
        // all ones and the quiet bit is forced on.
        auto nan_bf = _builder.create_bin_op(luisa::dxil::BinaryOp::Or, hi,
                                             _builder.make_int_constant(32u, 0x0040u));
        auto lsb = _builder.create_bin_op(luisa::dxil::BinaryOp::And, hi,
                                          _builder.make_int_constant(32u, 1u));
        auto biased = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, u,
                                             _builder.make_int_constant(32u, 0x7fffu));
        auto with_tie = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, biased, lsb);
        auto rounded = _builder.create_bin_op(luisa::dxil::BinaryOp::LShr, with_tie,
                                              _builder.make_int_constant(32u, 16u));
        if (!is_nan || !nan_bf || !rounded) { return {}; }
        auto selected = _builder.create_select(is_nan, nan_bf, rounded);
        if (!selected) { return {}; }
        return _builder.create_cast(luisa::dxil::CastOp::Trunc, selected, i16);
    };
    auto lanes = dxil_lane_count(bf16_type);
    if (lanes <= 1u) {
        auto result = narrow_lane(value);
        if (!result) {
            add_error("codegen", "failed to narrow a binary32 value to bfloat16");
        }
        return result;
    }
    luisa::vector<luisa::dxil::ValueId> narrowed;
    narrowed.reserve(lanes);
    for (auto i = uint32_t{0u}; i < lanes; ++i) {
        auto lane = _builder.create_extract_element(
            value, _builder.make_int_constant(32u, i));
        if (!lane) {
            add_error("codegen", "failed to extract a binary32 vector lane");
            return {};
        }
        auto narrow = narrow_lane(lane);
        if (!narrow) {
            add_error("codegen", "failed to narrow a binary32 vector lane to bfloat16");
            return {};
        }
        narrowed.emplace_back(narrow);
    }
    auto vector_type = _types.register_type(bf16_type);
    if (!vector_type) {
        add_error("codegen", "the bfloat16 vector type has no DXIL representation");
        return {};
    }
    return assemble_lanes(vector_type,
                          luisa::span<const luisa::dxil::ValueId>{narrowed.data(),
                                                                  narrowed.size()});
}

}// namespace lc::dxil