#include "resource_plan.h"

#include <luisa/ast/type_registry.h>

#include <limits>

#include <luisa/core/stl/format.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/special_register.h>

#include "target.h"// `is_dxil_res_may_alias_forced`
#include "type.h"

namespace lc::dxil {

namespace {

using luisa::compute::Function;
using luisa::compute::Type;
using luisa::compute::Usage;

[[nodiscard]] constexpr Usage usage_or(Usage lhs, Usage rhs) noexcept {
    return static_cast<Usage>(static_cast<uint32_t>(lhs) | static_cast<uint32_t>(rhs));
}

[[nodiscard]] bool usage_has_write(Usage usage) noexcept {
    return (static_cast<uint32_t>(usage) & static_cast<uint32_t>(Usage::WRITE)) != 0u;
}

[[nodiscard]] const xir::FunctionDefinition *find_kernel(const xir::Module *module) noexcept {
    if (module == nullptr) { return nullptr; }
    for (auto *function : module->function_list()) {
        if (function->derived_function_tag() == xir::DerivedFunctionTag::KERNEL ||
            function->derived_function_tag() == xir::DerivedFunctionTag::RASTER_STAGE) {
            return function->definition();
        }
    }
    return nullptr;
}

// Exact read/write usage plus volatility of one XIR kernel argument over the
// kernel-reachable CFG. A resource argument is referenced directly by the
// resource instruction that consumes it (the normalizer specializes every call
// site that would take it as a parameter), so an operand match is exact.
//
// The structure also records the texture/bindless facts that decide the physical
// DX binding of an argument (plans 03 §2 and 04 §6): a direct texture is an SRV
// unless it is written, a bindless array owns one slot-table SRV and requires one
// global descriptor heap per resource family it reaches, and any sampling
// instruction requires the fixed 16-entry sampler heap.
struct DxilArgumentUsage {
    Usage usage{Usage::NONE};
    bool volatile_access{false};
    bool sampled{false};
    bool bindless_typed{false};
    bool bindless_buffer{false};
    bool bindless_texture2d{false};
    bool bindless_texture3d{false};
    // M4c: the acceleration structure is *traced* (the inline ray query reads the
    // TLAS SRV). A writable accel binds only the instance-buffer UAV, so tracing
    // and mutating one accel in the same dispatch cannot be represented.
    bool accel_traced{false};
};

[[nodiscard]] DxilArgumentUsage scan_argument_usage(const xir::FunctionDefinition *kernel,
                                                    const xir::Argument *argument) noexcept {
    DxilArgumentUsage result;
    if (kernel == nullptr || argument == nullptr) { return result; }
    kernel->traverse_basic_blocks(
        xir::BasicBlockTraversalOrder::REVERSE_POST_ORDER,
        [&](const xir::BasicBlock *block) noexcept {
            for (auto *instruction : block->instructions()) {
                if (instruction->operand_count() == 0u) {
                    continue;
                }
                if (instruction->derived_instruction_tag() == xir::DerivedInstructionTag::RESOURCE_READ) {
                    auto *read = static_cast<const xir::ResourceReadInst *>(instruction);
                    if (read->op() == xir::ResourceReadOp::COOPERATIVE_MUL_ADD &&
                        read->operand_count() > 2u &&
                        read->operand(2u) == argument) {
                        result.usage = usage_or(result.usage, Usage::READ);
                    }
                }
                if (instruction->operand(0u) != argument) {
                    continue;
                }
                switch (instruction->derived_instruction_tag()) {
                    case xir::DerivedInstructionTag::RESOURCE_READ: {
                        result.usage = usage_or(result.usage, Usage::READ);
                        auto *read = static_cast<const xir::ResourceReadInst *>(instruction);
                        switch (read->op()) {
                            case xir::ResourceReadOp::BUFFER_VOLATILE_READ:
                            case xir::ResourceReadOp::BYTE_BUFFER_VOLATILE_READ:
                                result.volatile_access = true;
                                break;
                            case xir::ResourceReadOp::BINDLESS_BUFFER_READ:
                            case xir::ResourceReadOp::BINDLESS_BYTE_BUFFER_READ:
                                result.bindless_buffer = true;
                                break;
                            case xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ:
                            case xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ_LEVEL:
                                result.bindless_texture2d = true;
                                break;
                            case xir::ResourceReadOp::BINDLESS_TEXTURE3D_READ:
                            case xir::ResourceReadOp::BINDLESS_TEXTURE3D_READ_LEVEL:
                                result.bindless_texture3d = true;
                                break;
                            default: break;
                        }
                        if (xir::is_bindless_resource_op(read->op()) &&
                            read->bindless_access().typed) {
                            result.bindless_typed = true;
                        }
                        break;
                    }
                    case xir::DerivedInstructionTag::RESOURCE_WRITE: {
                        result.usage = usage_or(result.usage, Usage::WRITE);
                        auto *write = static_cast<const xir::ResourceWriteInst *>(instruction);
                        switch (write->op()) {
                            case xir::ResourceWriteOp::BUFFER_VOLATILE_WRITE:
                            case xir::ResourceWriteOp::BYTE_BUFFER_VOLATILE_WRITE:
                                result.volatile_access = true;
                                break;
                            case xir::ResourceWriteOp::BINDLESS_BUFFER_WRITE:
                            case xir::ResourceWriteOp::BINDLESS_BYTE_BUFFER_WRITE:
                                result.bindless_buffer = true;
                                break;
                            default: break;
                        }
                        if (xir::is_bindless_resource_op(write->op()) &&
                            write->bindless_access().typed) {
                            result.bindless_typed = true;
                        }
                        break;
                    }
                    case xir::DerivedInstructionTag::RESOURCE_QUERY: {
                        auto *query = static_cast<const xir::ResourceQueryInst *>(instruction);
                        auto op = query->op();
                        // M4c: hardware acceleration-structure queries. The two
                        // *traversal* forms read the TLAS, the instance accessors and
                        // `ACCEL_SIZE` read the instance stream; either way the
                        // argument is only read.
                        switch (op) {
                            case xir::ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST:
                            case xir::ResourceQueryOp::RAY_TRACING_TRACE_ANY:
                            case xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL:
                            case xir::ResourceQueryOp::RAY_TRACING_QUERY_ANY:
                                result.usage = usage_or(result.usage, Usage::READ);
                                result.accel_traced = true;
                                break;
                            case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_TRANSFORM:
                            case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_USER_ID:
                            case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_VISIBILITY_MASK:
                            case xir::ResourceQueryOp::ACCEL_SIZE:
                                result.usage = usage_or(result.usage, Usage::READ);
                                break;
                            default: break;
                        }
                        if (xir::is_bindless_resource_op(op)) {
                            if (query->bindless_access().typed) {
                                result.bindless_typed = true;
                            }
                            switch (op) {
                                case xir::ResourceQueryOp::BINDLESS_BUFFER_SIZE:
                                case xir::ResourceQueryOp::BINDLESS_BYTE_BUFFER_SIZE:
                                    result.bindless_buffer = true;
                                    break;
                                case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE:
                                case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE_LEVEL:
                                    result.bindless_texture2d = true;
                                    break;
                                case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE:
                                case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE_LEVEL:
                                    result.bindless_texture3d = true;
                                    break;
                                default: break;
                            }
                            if (op >= xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE &&
                                op <= xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER) {
                                // A sampling operation needs the sampler heap *and* the
                                // descriptor heap of its own texture family.
                                result.sampled = true;
                                if (op <= xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL ||
                                    (op >= xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER &&
                                     op <= xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER)) {
                                    result.bindless_texture2d = true;
                                } else {
                                    result.bindless_texture3d = true;
                                }
                            }
                        } else {
                            switch (op) {
                                case xir::ResourceQueryOp::TEXTURE2D_SIZE:
                                case xir::ResourceQueryOp::TEXTURE3D_SIZE: break;
                                default:
                                    if (op >= xir::ResourceQueryOp::TEXTURE2D_SAMPLE &&
                                        op <= xir::ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD_LEVEL) {
                                        result.sampled = true;
                                    }
                                    break;
                            }
                        }
                        break;
                    }
                    case xir::DerivedInstructionTag::ATOMIC: {
                        // An atomic reads and writes its target (plan 03 §5.2). A buffer
                        // argument used *only* by an atomic must therefore still be bound
                        // as a UAV: without this the descriptor plan would declare a
                        // read-only SRV and the emitted `atomicBinOp` would fail the DXIL
                        // validator (the emitter additionally fails closed when the
                        // resolved resource is not a UAV).
                        auto *atomic = static_cast<const xir::AtomicInst *>(instruction);
                        auto *target = atomic->operand(0u);
                        auto *target_type = target == nullptr ? nullptr : target->type();
                        if (target_type != nullptr && target_type->is_buffer()) {
                            result.usage = usage_or(result.usage, Usage::WRITE);
                        }
                        break;
                    }
                    default: break;
                }
            }
        });
    return result;
}
[[nodiscard]] DxilChannelType texture_channel(const Type *element) noexcept {
    if (element != nullptr && element->is_int32()) { return DxilChannelType::Int32; }
    if (element != nullptr && element->is_uint32()) { return DxilChannelType::Uint32; }
    return DxilChannelType::Float32;
}

}// namespace

DxilResourcePlan plan_resources(Function kernel,
                                const xir::Module *module,
                                const DxilUniformPlan &uniforms,
                                const DxilTarget &target,
                                bool needs_printers) noexcept {
    DxilResourcePlan plan;
    if (!kernel) {
        plan.valid = false;
        plan.diagnostic = "resource planning requires a non-empty AST kernel";
        return plan;
    }
    if (!uniforms.valid) {
        plan.valid = false;
        plan.diagnostic = luisa::format("resource planning requires a valid argument block: {}",
                                        uniforms.diagnostic);
        return plan;
    }
    plan.type_md5 = lc::shader_abi::get_type_md5(kernel);

    auto xir_kernel = find_kernel(module);
    luisa::vector<const xir::Argument *> xir_arguments;
    if (xir_kernel != nullptr) {
        for (auto *argument : xir_kernel->arguments()) {
            xir_arguments.emplace_back(argument);
        }
    }

    // -----------------------------------------------------------------------
    // Property [0]: the implicit `uint4` dispatch metadata root constant.
    // -----------------------------------------------------------------------
    // `space_index = 4` is the dword count of the constant-value root
    // parameter, not a register space: the DX runtime reads exactly that field
    // to build the root signature entry (hlsl codegen_utils/property.cpp).
    plan.properties.emplace_back(lc::shader_abi::Property{
        lc::shader_abi::ShaderVariableType::ConstantValue,
        4u, 0u, 1u});
    plan.resources.emplace_back(DxilResourceEntry{
        .kind = DxilResourceKind::DispatchMetadata,
        .ast_arg_index = ~size_t{0u},
        .register_index = 0u,
        .register_space = 0u,
        .raw = false,
        .struct_stride = 16u,
        .element_type = nullptr,
        .name = luisa::string{"dsp_c"}});

    // -----------------------------------------------------------------------
    // Property [1]: the sampler heap. Always present so that every later
    // property index matches the DX `LCCmdBuffer`/`RootSigLayout` contract.
    // -----------------------------------------------------------------------
    plan.properties.emplace_back(lc::shader_abi::Property{
        lc::shader_abi::ShaderVariableType::SamplerHeap,
        1u, 0u, 16u});

    // -----------------------------------------------------------------------
    // Property [2]: the linear argument block, only when it carries bytes.
    // -----------------------------------------------------------------------
    if (uniforms.total_size_bytes > 0u) {
        plan.has_argument_block = true;
        plan.properties.emplace_back(lc::shader_abi::Property{
            lc::shader_abi::ShaderVariableType::StructuredBuffer,
            0u, 0u, 1u});
        plan.resources.emplace_back(DxilResourceEntry{
            .kind = DxilResourceKind::ArgumentBlock,
            .ast_arg_index = ~size_t{0u},
            .register_index = 0u,
            .register_space = 0u,
            .raw = false,
            .struct_stride = static_cast<uint32_t>(uniforms.total_size_bytes),
            .element_type = nullptr,
            .name = luisa::string{"_Global"}});
        plan.srv_count = 1u;// t0 is taken by `_Global`
    } else if (uniforms.validation_word_count != 0u) {
        plan.valid = false;
        plan.diagnostic = "the resource trailer requires the _Global argument buffer";
        return plan;
    }

    auto arguments = kernel.arguments();
    plan.argument_usages.reserve(arguments.size());

    // -----------------------------------------------------------------------
    // Pass 1: exact per-argument usage, and the global bindless/sampler demand.
    // -----------------------------------------------------------------------
    // The global bindless heaps are properties [2 (+)] - *before* every kernel
    // argument property - so their presence has to be known before the argument
    // loop emits anything (`CodegenUtility::GenerateBindless` runs immediately
    // after `_Global`, and `RootSigLayout::find_kernel_arg_property_offset`
    // depends on that order).
    luisa::vector<DxilArgumentUsage> scanned_usages;
    scanned_usages.reserve(arguments.size());
    auto wants_buffer_heap = false;
    auto wants_tex2d_heap = false;
    auto wants_tex3d_heap = false;
    for (auto i = 0u; i < arguments.size(); ++i) {
        auto scanned = i < xir_arguments.size() ?
                           scan_argument_usage(xir_kernel, xir_arguments[i]) :
                           DxilArgumentUsage{};
        if (scanned.sampled) { plan.uses_sampler_heap = true; }
        auto *type = arguments[i].type();
        if (type != nullptr && type->is_bindless_array()) {
            wants_buffer_heap |= scanned.bindless_buffer;
            wants_tex2d_heap |= scanned.bindless_texture2d;
            wants_tex3d_heap |= scanned.bindless_texture3d;
        }
        scanned_usages.emplace_back(scanned);
    }
    if ((wants_buffer_heap || wants_tex2d_heap || wants_tex3d_heap) &&
        !target.enable_bindless) {
        plan.valid = false;
        plan.diagnostic =
            "the kernel reaches a bindless resource access, but the native "
            "XIR-to-DXIL target has enable_bindless == false";
        return plan;
    }

    // -----------------------------------------------------------------------
    // Global bindless descriptor heaps, in the exact DX binding order:
    // buffer (`ByteAddressBuffer[]`), 2D (`Texture2D<float4>[]`), 3D
    // (`Texture3D<float4>[]`). Every heap is an unbounded SRV table at `t0`,
    // `space 1 + index` (`GenerateBindless` allocates the spaces starting at 1).
    // -----------------------------------------------------------------------
    auto add_bindless_heap = [&](DxilResourceKind kind, bool wanted, luisa::string_view name) noexcept {
        if (!wanted) { return; }
        auto space = static_cast<uint32_t>(plan.bindless_heaps.size()) + 1u;
        plan.properties.emplace_back(lc::shader_abi::Property{
            kind == DxilResourceKind::BindlessBufferHeap ?
                lc::shader_abi::ShaderVariableType::SRVBufferHeap :
                lc::shader_abi::ShaderVariableType::SRVTextureHeap,
            space, 0u, std::numeric_limits<uint32_t>::max()});
        plan.bindless_heaps.emplace_back(DxilBindlessHeap{
            .kind = kind,
            .register_index = 0u,
            .register_space = space,
            .name = luisa::string{name}});
    };
    add_bindless_heap(DxilResourceKind::BindlessBufferHeap, wants_buffer_heap, "bdls_buffer_heap");
    add_bindless_heap(DxilResourceKind::BindlessTexture2DHeap, wants_tex2d_heap, "bdls_tex2d_heap");
    add_bindless_heap(DxilResourceKind::BindlessTexture3DHeap, wants_tex3d_heap, "bdls_tex3d_heap");

    // -----------------------------------------------------------------------
    // Per-kernel-argument resources, in AST argument order.
    // -----------------------------------------------------------------------
    // Pre-DXIL-6.9 devices bind a one-byte element as a raw (byte address) view,
    // DXIL 6.9+ devices as a structured view with stride 1 (Shader.cpp:228). Both
    // address the element by its byte offset, so the emitter uses one form; only
    // the descriptor form differs and is decided here.
    auto one_byte_is_structured = target.max_shader_model.at_least(6u, 9u);
    for (auto i = 0u; i < arguments.size(); ++i) {
        auto argument = arguments[i];
        auto type = argument.type();
        auto ast_usage = kernel.variable_usage(argument.uid());
        auto &&scanned = scanned_usages[i];
        auto usage = usage_or(ast_usage, scanned.usage);
        if (is_indirect_dispatch_buffer_type(type)) {
            // The dispatch-record buffer is always written, so the DX runtime has to
            // transition it to UNORDERED_ACCESS even when the AST usage flags are
            // (unexpectedly) empty.
            usage = usage_or(usage, Usage::WRITE);
        }
        plan.argument_usages.emplace_back(argument, usage);
        if (type == nullptr) {
            plan.valid = false;
            plan.diagnostic = luisa::format("kernel argument {} has no type", i);
            return plan;
        }
        if (is_indirect_dispatch_buffer_type(type)) {
            // -----------------------------------------------------------------
            // M3c: `IndirectDispatchBuffer`. DirectX consumes the host's `uint`
            // record layout directly through `ExecuteIndirect`, so the shader sees
            // one writable `RWStructuredBuffer<uint>` (stride 4, one element) at the
            // next UAV register and writes the 1-word count header plus the 7-word
            // records as plain 32-bit stores. The capacity is *never* queried with
            // `GetDimensions` (a root UAV carries no view size): it comes from the
            // compile-time binding for a captured buffer, or from this argument's
            // `_Global` trailer word for an unbound one.
            auto register_index = plan.uav_count++;
            plan.properties.emplace_back(lc::shader_abi::Property{
                lc::shader_abi::ShaderVariableType::RWStructuredBuffer,
                0u, register_index, 1u});
            DxilResourceEntry entry{
                .kind = DxilResourceKind::BufferUAV,
                .ast_arg_index = i,
                .register_index = register_index,
                .register_space = 0u,
                .raw = false,
                .struct_stride = 4u,
                .element_type = luisa::compute::Type::of<uint32_t>(),
                .name = luisa::format("indirect_dispatch_{}", register_index)};
            if (auto *word = uniforms.trailer_word(i)) {
                entry.trailer_byte_offset = word->byte_offset;
            }
            if (kernel.tag() == Function::Tag::KERNEL && i < kernel.bound_arguments().size()) {
                auto &&binding = kernel.bound_arguments()[i];
                if (auto *buffer_binding =
                        luisa::get_if<Function::BufferBinding>(&binding)) {
                    // For this type `size` is the slot capacity, not a byte count
                    // (`ShaderInvokeBase::encode` passes `buffer.capacity()`).
                    entry.indirect_fixed_capacity =
                        static_cast<uint32_t>(buffer_binding->size);
                }
            }
            plan.resources.emplace_back(std::move(entry));
            continue;
        }
        if (!type->is_resource()) {
            if (auto reason = dxil_type_rejection_reason(type); !reason.empty()) {
                plan.valid = false;
                plan.diagnostic = luisa::format(
                    "kernel argument {} ('{}') is not representable in the native "
                    "XIR-to-DXIL profile: {}",
                    i, type->description(), reason);
                return plan;
            }
            continue;
        }
        if (type->is_texture()) {
            // -----------------------------------------------------------------
            // Direct `Texture2D<T>`/`Texture3D<T>` (plan 04 §6.1).
            // -----------------------------------------------------------------
            auto dimension = static_cast<uint32_t>(type->dimension());
            auto writable = usage_has_write(usage);
            auto readable = (luisa::to_underlying(usage) &
                             luisa::to_underlying(Usage::READ)) != 0u;
            if (!readable && !writable) { readable = true; }
            auto element = type->element();
            if (element == nullptr) {
                plan.valid = false;
                plan.diagnostic = luisa::format(
                    "kernel texture argument {} has no element type", i);
                return plan;
            }
            // DXGI has no BF16 texture format, so a `bfloat16` texture element
            // fails closed instead of being bound as a binary32 (or binary16) view.
            if (dxil_has_bfloat16_element(element)) {
                plan.valid = false;
                plan.diagnostic = luisa::format(
                    "kernel texture argument {} ('{}') has a bfloat16 element type, "
                    "which has no DXGI texture format",
                    i, type->description());
                return plan;
            }
            luisa::optional<uint32_t> fixed_base_level;
            if (kernel.tag() == Function::Tag::KERNEL && i < kernel.bound_arguments().size()) {
                if (auto binding = luisa::get_if<Function::TextureBinding>(
                        &kernel.bound_arguments()[i])) {
                    fixed_base_level = binding->level;
                }
            }
            // Sampling requires an SRV and storage writes require a UAV. The DX
            // runtime already binds two descriptors for a READ_WRITE texture, so
            // declare both roles in that exact order instead of rejecting a legal
            // read/sample-plus-write kernel.
            if (readable) {
                auto register_index = plan.srv_count++;
                plan.properties.emplace_back(lc::shader_abi::Property{
                    lc::shader_abi::ShaderVariableType::SRVTextureHeap,
                    0u, register_index, 1u});
                DxilResourceEntry entry{
                    .kind = DxilResourceKind::TextureSRV,
                    .ast_arg_index = i,
                    .register_index = register_index,
                    .register_space = 0u,
                    .raw = false,
                    .struct_stride = 0u,
                    .element_type = element,
                    .texture_dimension = dimension,
                    .channel = texture_channel(element),
                    .name = luisa::format("tex_srv_{}d{}", dimension, register_index)};
                entry.texture_fixed_base_level = fixed_base_level;
                if (auto *word = uniforms.trailer_word(i)) {
                    entry.trailer_byte_offset = word->byte_offset;
                }
                plan.resources.emplace_back(std::move(entry));
            }
            if (writable) {
                auto register_index = plan.uav_count++;
                plan.properties.emplace_back(lc::shader_abi::Property{
                    lc::shader_abi::ShaderVariableType::UAVTextureHeap,
                    0u, register_index, 1u});
                DxilResourceEntry entry{
                    .kind = DxilResourceKind::TextureUAV,
                    .ast_arg_index = i,
                    .register_index = register_index,
                    .register_space = 0u,
                    .raw = false,
                    .struct_stride = 0u,
                    .element_type = element,
                    .texture_dimension = dimension,
                    .channel = texture_channel(element),
                    .name = luisa::format("tex_uav_{}d{}", dimension, register_index)};
                entry.texture_fixed_base_level = fixed_base_level;
                if (auto *word = uniforms.trailer_word(i)) {
                    entry.trailer_byte_offset = word->byte_offset;
                }
                plan.resources.emplace_back(std::move(entry));
            }
            continue;
        }
        if (type->is_bindless_array()) {
            // -----------------------------------------------------------------
            // `BindlessArray`: one slot-table SRV at the next SRV register. The
            // runtime binds `BindlessArray::BindlessBuffer()` there with element
            // stride 4 (`RootSigLayout`), so the shader sees one `uint` stream:
            //  - MULTIPLE: 3 words per slot {buffer, tex2D, tex3D};
            //  - typed: one word (word 0) holding the global-heap base index.
            // -----------------------------------------------------------------
            auto register_index = plan.srv_count++;
            plan.properties.emplace_back(lc::shader_abi::Property{
                lc::shader_abi::ShaderVariableType::StructuredBuffer,
                0u, register_index, 1u});
            DxilResourceEntry entry{
                .kind = DxilResourceKind::BindlessSlotTable,
                .ast_arg_index = i,
                .register_index = register_index,
                .register_space = 0u,
                .raw = false,
                .struct_stride = 4u,
                .element_type = luisa::compute::Type::of<uint32_t>(),
                .bindless_typed = scanned.bindless_typed,
                .bindless_uses_buffer = scanned.bindless_buffer,
                .bindless_uses_texture2d = scanned.bindless_texture2d,
                .bindless_uses_texture3d = scanned.bindless_texture3d,
                .name = luisa::format("bdls_table_{}", register_index)};
            if (auto *word = uniforms.trailer_word(i)) {
                entry.trailer_byte_offset = word->byte_offset;
            }
            plan.resources.emplace_back(std::move(entry));
            continue;
        }
        if (type->is_accel()) {
            // -----------------------------------------------------------------
            // M4c: `Accel` (hardware DXR 1.1 acceleration structure).
            //
            // The DX runtime binds one *or* two descriptors for an accel argument
            // (`LCCmdBuffer.cpp:1069-1075`):
            //  * read-only: the TLAS descriptor followed by the instance-buffer
            //    view, so the shader can trace *and* read the instance records;
            //  * writable: only the instance-buffer view as a UAV, because a
            //    writable accel owns no TLAS SRV at all.
            // The software fallback traversal has a different instance-buffer ABI,
            // so it is rejected here instead of binding the wrong layout.
            // -----------------------------------------------------------------
            if (target.use_fallback_rtx) {
                plan.valid = false;
                plan.diagnostic = luisa::format(
                    "kernel argument {} ('{}') is an acceleration structure, but the "
                    "native XIR-to-DXIL target selected the software fallback RTX "
                    "traversal, whose instance-buffer ABI differs from the hardware "
                    "DXR layout this compiler emits",
                    i, type->description());
                return plan;
            }
            auto writable = usage_has_write(usage);
            if (writable && scanned.accel_traced) {
                plan.valid = false;
                plan.diagnostic = luisa::format(
                    "kernel acceleration-structure argument {} ('{}') is both traced and "
                    "mutated in the same DirectX compute dispatch; a writable "
                    "acceleration argument binds only the instance-buffer UAV and no "
                    "TLAS SRV, so split the kernel into a traversal pass and a mutation "
                    "pass",
                    i, type->description());
                return plan;
            }
            if (scanned.accel_traced && !target.enable_ray_query) {
                plan.valid = false;
                plan.diagnostic = luisa::format(
                    "kernel argument {} ('{}') is traced by an inline ray query, but the "
                    "native XIR-to-DXIL target has enable_ray_query == false",
                    i, type->description());
                return plan;
            }
            if (writable) {
                auto inst_reg = plan.uav_count++;
                plan.properties.emplace_back(lc::shader_abi::Property{
                    lc::shader_abi::ShaderVariableType::RWStructuredBuffer,
                    0u, inst_reg, 1u});
                DxilResourceEntry entry{
                    .kind = DxilResourceKind::AccelInstanceUAV,
                    .ast_arg_index = i,
                    .register_index = inst_reg,
                    .register_space = 0u,
                    .raw = false,
                    .struct_stride = kDxAccelInstanceStride,
                    .element_type = nullptr,
                    .name = luisa::format("accel_inst_uav_{}", inst_reg)};
                if (auto *word = uniforms.trailer_word(i)) {
                    entry.trailer_byte_offset = word->byte_offset;
                }
                plan.resources.emplace_back(std::move(entry));
            } else {
                auto tlas_reg = plan.srv_count++;
                plan.properties.emplace_back(lc::shader_abi::Property{
                    lc::shader_abi::ShaderVariableType::StructuredBuffer,
                    0u, tlas_reg, 1u});
                DxilResourceEntry tlas_entry{
                    .kind = DxilResourceKind::AccelTLAS,
                    .ast_arg_index = i,
                    .register_index = tlas_reg,
                    .register_space = 0u,
                    .raw = false,
                    .struct_stride = 0u,
                    .element_type = nullptr,
                    .name = luisa::format("accel_tlas_{}", tlas_reg)};
                if (auto *word = uniforms.trailer_word(i)) {
                    tlas_entry.trailer_byte_offset = word->byte_offset;
                }
                plan.resources.emplace_back(std::move(tlas_entry));
                auto inst_reg = plan.srv_count++;
                plan.properties.emplace_back(lc::shader_abi::Property{
                    lc::shader_abi::ShaderVariableType::StructuredBuffer,
                    0u, inst_reg, 1u});
                DxilResourceEntry inst_entry{
                    .kind = DxilResourceKind::AccelInstanceSRV,
                    .ast_arg_index = i,
                    .register_index = inst_reg,
                    .register_space = 0u,
                    .raw = false,
                    .struct_stride = kDxAccelInstanceStride,
                    .element_type = nullptr,
                    .name = luisa::format("accel_inst_srv_{}", inst_reg)};
                if (auto *word = uniforms.trailer_word(i)) {
                    inst_entry.trailer_byte_offset = word->byte_offset;
                }
                plan.resources.emplace_back(std::move(inst_entry));
            }
            continue;
        }
        if (!type->is_buffer()) {
            plan.valid = false;
            plan.diagnostic = luisa::format(
                "kernel argument {} ('{}') is a resource kind the native XIR-to-DXIL "
                "profile does not bind; only buffers, textures, bindless arrays and "
                "acceleration structures have a descriptor form",
                i, type->description());
            return plan;
        }
        auto element = type->element();
        if (element != nullptr) {
            if (auto reason = dxil_type_rejection_reason(element); !reason.empty()) {
                plan.valid = false;
                plan.diagnostic = luisa::format(
                    "kernel buffer argument {} ('{}') has element type '{}', which the "
                    "native XIR-to-DXIL profile cannot load or store: {}",
                    i, type->description(), element->description(), reason);
                return plan;
            }
        }
        // Physical raw/structured rule (plan 03 §5.1): a byte-sized element (a
        // `void` buffer, or a 1-byte element such as `bool`) is addressed by byte
        // offset. The runtime binds it as a raw view before DXIL 6.9 and as a
        // structured view with stride 1 on DXIL 6.9+, which is the same byte
        // addressing; every other element is a structured view whose stride is
        // exactly the Luisa element size.
        auto one_byte_element = element != nullptr && element->size() == 1u;
        // A `void` element is always a raw view (the host sets
        // `SavedArgument::is_raw_byte_buffer` for it). A one-byte element is raw
        // before DXIL 6.9 and a stride-1 structured view afterwards; both are
        // addressed by byte offset, so the emitted access is identical.
        auto raw = element == nullptr || (one_byte_element && !one_byte_is_structured);
        auto stride = element == nullptr ? 0u :
                      one_byte_element ? (one_byte_is_structured ? 1u : 0u) :
                                         static_cast<uint32_t>(element->size());
        auto writable = usage_has_write(usage);
        auto register_index = writable ? plan.uav_count++ : plan.srv_count++;
        plan.properties.emplace_back(lc::shader_abi::Property{
            writable ? lc::shader_abi::ShaderVariableType::RWStructuredBuffer :
                       lc::shader_abi::ShaderVariableType::StructuredBuffer,
            0u, register_index, 1u});
        DxilResourceEntry entry{
            .kind = writable ? DxilResourceKind::BufferUAV : DxilResourceKind::BufferSRV,
            .ast_arg_index = i,
            .register_index = register_index,
            .register_space = 0u,
            .raw = raw,
            .struct_stride = stride,
            .globally_coherent = scanned.volatile_access,
            .volatile_access = scanned.volatile_access,
            .element_type = element,
            .name = luisa::format("{}_{}", writable ? "uav" : "srv", register_index)};
        if (auto *word = uniforms.trailer_word(i)) {
            entry.trailer_byte_offset = word->byte_offset;
        }
        if (kernel.tag() == Function::Tag::KERNEL && i < kernel.bound_arguments().size()) {
            // M4a: a captured buffer carries its element count at compile time, so a
            // debug out-of-range check needs no trailer word for it. The value is
            // exactly what `LCCmdBuffer` would push into the trailer
            // (`element_size > 0 ? size / element_size : size`).
            if (auto *buffer_binding =
                    luisa::get_if<Function::BufferBinding>(&kernel.bound_arguments()[i])) {
                auto element_size = element == nullptr ? size_t{0u} : element->size();
                entry.fixed_element_bound = static_cast<uint32_t>(
                    element_size > 0u ? buffer_binding->size / element_size :
                                        buffer_binding->size);
            }
        }
        plan.resources.emplace_back(std::move(entry));
    }
    // Aliasing model of the emitted module (plan 04 §5.1).
    //
    // Distinct, non-volatile UAV *arguments* are treated as non-aliasing, which is
    // DXC's default (`ResMayAlias = false`, only `-res-may-alias` turns it on):
    // keeping `DxilModule::GetResMayAlias()` false is what lets the O2+ pipeline
    // schedule `DxilSimpleGVNHoist`/`GVNHoist` and hoist redundant UAV loads out of
    // loops. A kernel that really can alias keeps the conservative model:
    //
    // * any volatile access anywhere in the kernel (`volatile_read`/`volatile_write`,
    //   which is also what a `globally_coherent` argument implies), because a
    //   volatile access must never be reordered against another access to the same
    //   memory;
    // * the printer UAVs (below), because `printf` writes an implicit side buffer
    //   that no argument describes;
    // * `LUISA_DXIL_RES_MAY_ALIAS=1`, which forces the conservative model on every
    //   kernel so a user (or a debugging session) can rule the hoisting passes out
    //   instead of blaming them.
    plan.resources_may_alias = is_dxil_res_may_alias_forced();
    for (auto &&entry : plan.resources) {
        if (entry.volatile_access) { plan.resources_may_alias = true; }
    }

    // -----------------------------------------------------------------------
    // M4a: the printer UAVs, appended *after* every kernel argument property.
    // -----------------------------------------------------------------------
    // `_printCounter` is a one-element `RWStructuredBuffer<uint>` (stride 4, no raw
    // view) and `_printBuffer` a one-element `RWByteAddressBuffer` (raw view): that
    // is exactly the pair `RootSigLayout.h:238-251` resolves with
    // `{element_stride = 4, force_raw = false}` and `{element_stride = 0,
    // force_raw = true}`, and exactly the two views `LCCmdBuffer.cpp:1133-1157`
    // allocates and binds after the kernel arguments. Both are `u`-register UAVs in
    // `space 0`.
    if (needs_printers) {
        plan.print_counter_register = plan.uav_count++;
        plan.properties.emplace_back(lc::shader_abi::Property{
            lc::shader_abi::ShaderVariableType::RWStructuredBuffer,
            0u, plan.print_counter_register, 1u});
        plan.print_buffer_register = plan.uav_count++;
        plan.properties.emplace_back(lc::shader_abi::Property{
            lc::shader_abi::ShaderVariableType::RWStructuredBuffer,
            0u, plan.print_buffer_register, 1u});
        plan.has_printers = true;
        // Every invocation reserves a record and then writes it, and the offset comes
        // from an atomic on a *different* resource, so the two printer UAVs must never
        // be assumed disjoint from the kernel's arguments or from each other.
        plan.resources_may_alias = true;
    }
    return plan;
}


// ---------------------------------------------------------------------------
// Minimum required shader model (plan 00 §3.1)
// ---------------------------------------------------------------------------
namespace {

// Kernel-reachable function definitions in callee-before-caller order. The walk is
// the same one the emitter and the policy helpers use, so "reachable" means the
// same thing in all of them.
void collect_model_definitions(const xir::FunctionDefinition *definition,
                               luisa::unordered_set<const xir::Function *> &visited,
                               luisa::vector<const xir::FunctionDefinition *> &post_order) noexcept {
    if (definition == nullptr) { return; }
    struct ModelFrame {
        const xir::FunctionDefinition *definition{nullptr};
        luisa::vector<const xir::CallableFunction *> callees;
        size_t next{0u};
    };
    auto gather = [](const xir::FunctionDefinition *function) noexcept {
        luisa::vector<const xir::CallableFunction *> result;
        if (function == nullptr) { return result; }
        function->traverse_basic_blocks(
            xir::BasicBlockTraversalOrder::REVERSE_POST_ORDER,
            [&result](const xir::BasicBlock *block) noexcept {
                for (auto *instruction : block->instructions()) {
                    if (instruction->derived_instruction_tag() !=
                        xir::DerivedInstructionTag::CALL) {
                        continue;
                    }
                    auto *call = static_cast<const xir::CallInst *>(instruction);
                    auto *callee = call->callee();
                    if (callee == nullptr ||
                        callee->derived_function_tag() !=
                            xir::DerivedFunctionTag::CALLABLE) {
                        continue;
                    }
                    result.emplace_back(static_cast<const xir::CallableFunction *>(callee));
                }
            });
        return result;
    };
    luisa::vector<ModelFrame> stack;
    visited.emplace(definition);
    stack.emplace_back(ModelFrame{definition, gather(definition), 0u});
    while (!stack.empty()) {
        auto &frame = stack.back();
        if (frame.next < frame.callees.size()) {
            auto *callee = frame.callees[frame.next++];
            if (visited.emplace(callee).second) {
                stack.emplace_back(ModelFrame{callee, gather(callee), 0u});
            }
            continue;
        }
        auto *current = frame.definition;
        stack.pop_back();
        post_order.emplace_back(current);
    }
}

// True when one reachable definition mentions an 8-bit integer anywhere: in an
// argument, in an instruction result or in one of its operands.
[[nodiscard]] bool definition_mentions_8bit(const xir::FunctionDefinition *definition) noexcept {
    if (definition == nullptr) { return false; }
    for (auto *argument : definition->arguments()) {
        if (argument != nullptr && dxil_contains_byte_scalar(argument->type())) { return true; }
    }
    auto found = false;
    definition->traverse_basic_blocks(
        xir::BasicBlockTraversalOrder::REVERSE_POST_ORDER,
        [&found](const xir::BasicBlock *block) noexcept {
            for (auto *instruction : block->instructions()) {
                if (found) { return; }
                if (dxil_contains_byte_scalar(instruction->type())) {
                    found = true;
                    return;
                }
                for (auto i = size_t{0u}; i < instruction->operand_count(); ++i) {
                    auto *operand = instruction->operand(i);
                    if (operand != nullptr && dxil_contains_byte_scalar(operand->type())) {
                        found = true;
                        return;
                    }
                }
            }
        });
    return found;
}

// Only operations lowered to retry loops need helper-lane detection.
[[nodiscard]] bool definition_has_cas_loop(const xir::FunctionDefinition *definition) noexcept {
    if (!definition) { return false; }
    bool found = false;
    definition->traverse_basic_blocks(
        xir::BasicBlockTraversalOrder::REVERSE_POST_ORDER,
        [&](const xir::BasicBlock *block) noexcept {
            for (auto *inst : block->instructions()) {
                if (found) { return; }
                if (inst->derived_instruction_tag() == xir::DerivedInstructionTag::RESOURCE_WRITE) {
                    auto op = static_cast<const xir::ResourceWriteInst *>(inst)->op();
                    if (op == xir::ResourceWriteOp::COOPERATIVE_OUTER_PRODUCT_ACCUMULATE ||
                        op == xir::ResourceWriteOp::COOPERATIVE_VECTOR_ACCUMULATE) {
                        found = true;
                        return;
                    }
                    if (inst->operand_count() < 3u || !inst->operand(0u) || !inst->operand(0u)->type() ||
                        !inst->operand(0u)->type()->is_buffer() || !inst->operand(2u)) { continue; }
                    auto type = inst->operand(2u)->type();
                    found = type && (dxil_contains_bool(type) || dxil_contains_byte_scalar(type));
                } else if (inst->derived_instruction_tag() == xir::DerivedInstructionTag::ATOMIC) {
                    auto type = inst->type();
                    if (!type) { continue; }
                    auto op = static_cast<const xir::AtomicInst *>(inst)->op();
                    found = dxil_scalar_bit_width(type) < 32u ||
                            (type->is_float() && op != xir::AtomicOp::EXCHANGE && op != xir::AtomicOp::COMPARE_EXCHANGE);
                }
            }
        });
    return found;
}

  // True when one reachable definition contains a 64-bit atomic, i.e. one of the SM
  // 6.6 `Int64Atomics` forms.
  [[nodiscard]] bool definition_has_int64_atomic(const xir::FunctionDefinition *definition) noexcept {
      if (definition == nullptr) { return false; }
      auto found = false;
      definition->traverse_basic_blocks(
          xir::BasicBlockTraversalOrder::REVERSE_POST_ORDER,
          [&found](const xir::BasicBlock *block) noexcept {
              for (auto *instruction : block->instructions()) {
                  if (found) { return; }
                  if (instruction->derived_instruction_tag() !=
                      xir::DerivedInstructionTag::ATOMIC) {
                      continue;
                  }
                  auto *type = instruction->type();
                  if (type != nullptr && type->is_scalar() &&
                      dxil_scalar_bit_width(type) == 64u) {
                      found = true;
                      return;
                  }
              }
          });
      return found;
  }

  // Feature requirements that decide the minimum shader model:
  //  * `wave_match`        - `WARP_MATCH_ANY` needs SM 6.5 `dx.op.waveMatch`;
  //  * `wave_multi_prefix` - `WARP_MULTI_PREFIX_*` uses SM 6.5
  //    `dx.op.waveMultiPrefix*` when the target provides SM 6.5, otherwise the
  //    SM 6.0 ballot/shuffle software fallback;
  //  * `quad_vote`         - unused by current codegen (`QUAD_ALL`/`QUAD_ANY`
  //    lower via two SM 6.0 `WaveActiveBallot` calls for sparse active-quad
  //    correctness across all shader models);
  //  * `group_wave_id`     - `SUBGROUP_COUNT`/`SUBGROUP_ID` uses SM 6.10
  //    `dx.op.getGroupWaveCount`/`getGroupWaveIndex` when the target provides
  //    SM 6.10, otherwise the portable arithmetic fallback.
  struct DefinitionWaveModelNeeds {
      bool wave_match{false};
      bool wave_multi_prefix{false};
      bool group_wave_id{false};
  };

  void collect_wave_model_needs(const xir::FunctionDefinition *definition,
                                DefinitionWaveModelNeeds &needs) noexcept {
      if (definition == nullptr) { return; }
      definition->traverse_instructions([&](const xir::Instruction *instruction) noexcept {
          if (instruction->derived_instruction_tag() ==
              xir::DerivedInstructionTag::THREAD_GROUP) {
              auto op = static_cast<const xir::ThreadGroupInst *>(instruction)->op();
              switch (op) {
                  case xir::ThreadGroupOp::WARP_MATCH_ANY:
                      needs.wave_match = true;
                      break;
                  case xir::ThreadGroupOp::WARP_MULTI_PREFIX_SUM:
                  case xir::ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT:
                  case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND:
                  case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_OR:
                  case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_XOR:
                  case xir::ThreadGroupOp::WARP_MULTI_PREFIX_COUNT_BITS:
                      needs.wave_multi_prefix = true;
                      break;
                  case xir::ThreadGroupOp::QUAD_ALL:
                  case xir::ThreadGroupOp::QUAD_ANY:
                      // Lowered via SM 6.0 WaveActiveBallot; no SM 6.7 lift needed.
                      break;
                  default: break;
              }
          }
          for (auto i = 0u; i < instruction->operand_count(); ++i) {
              auto *operand = instruction->operand(i);
              if (operand == nullptr ||
                  operand->derived_value_tag() != xir::DerivedValueTag::SPECIAL_REGISTER) {
                  continue;
              }
              auto tag = static_cast<const xir::SpecialRegister *>(operand)
                             ->derived_special_register_tag();
              if (tag == xir::DerivedSpecialRegisterTag::SUBGROUP_COUNT ||
                  tag == xir::DerivedSpecialRegisterTag::SUBGROUP_ID) {
                  needs.group_wave_id = true;
              }
          }
      });
  }

}// namespace

bool select_required_shader_model(luisa::compute::Function kernel,
                                  const xir::Module *module,
                                  const DxilTarget &target,
                                  const DxilResourcePlan &resources,
                                  luisa::dxil::ShaderModel &model,
                                  luisa::string &diagnostic) noexcept {
    model = target.min_shader_model;
    diagnostic.clear();
    if (module == nullptr) {
        diagnostic = "the required shader model needs a non-null XIR module";
        return false;
    }
    auto *xir_kernel = find_kernel(module);
    if (xir_kernel == nullptr) {
        diagnostic = "the XIR module has no kernel definition";
        return false;
    }
    luisa::unordered_set<const xir::Function *> visited;
    luisa::vector<const xir::FunctionDefinition *> definitions;
    collect_model_definitions(xir_kernel, visited, definitions);
    auto uses_8bit = false;
    auto uses_int64_atomic = false;
    auto pixel = xir_kernel->derived_function_tag() == xir::DerivedFunctionTag::RASTER_STAGE &&
                 static_cast<const xir::RasterStageFunction *>(xir_kernel)->stage() == xir::RasterStage::FRAGMENT;
      auto needs_helper = resources.has_printers;
      auto discard = false;
      auto side_effect = false;
      auto wave_needs = DefinitionWaveModelNeeds{};
      for (auto *definition : definitions) {
          uses_8bit = uses_8bit || definition_mentions_8bit(definition);
          collect_wave_model_needs(definition, wave_needs);
          if (pixel && !needs_helper) {
            needs_helper = definition_has_cas_loop(definition);
            if (!needs_helper) {
                definition->traverse_instructions([&](const xir::Instruction *inst) noexcept {
                    auto tag = inst->derived_instruction_tag();
                    discard |= tag == xir::DerivedInstructionTag::RASTER_DISCARD;
                    side_effect |= tag == xir::DerivedInstructionTag::RESOURCE_WRITE || tag == xir::DerivedInstructionTag::ATOMIC;
                });
                needs_helper = discard && side_effect;
            }
        }
        uses_int64_atomic = uses_int64_atomic || definition_has_int64_atomic(definition);
    }
    // A stride-1 structured buffer is the SM 6.9 one-byte resource form
    // (`Shader.cpp` writes `StructureByteStride = 1` on such a device, and the DXIL
    // validator/driver has no stride-1 structured buffer before 6.9).
    auto uses_stride1 = false;
    for (auto &&entry : resources.resources) {
        if (!entry.raw && entry.struct_stride == 1u) {
            uses_stride1 = true;
            break;
        }
    }
    // Wave-size metadata only exists from Shader Model 6.6 on, and a ranged
    // `WaveSize(min, max, preferred)` is a Shader Model 6.8 feature. A
    // kernel-pinned `allowed_warp_size()` overrides a device default range with
    // a single lane count, exactly as `DxilCodegenContext` resolves `_wave_size`.
    auto supports_6_6 = target.max_shader_model.at_least(6u, 6u);
    auto subgroup_config = kernel ? kernel.subgroup_config() : luisa::compute::SubgroupConfig{};
    auto required_range = subgroup_config.mode == luisa::compute::SubgroupSizeMode::Required &&
                          subgroup_config.is_range();
    auto required_preferred_only = subgroup_config.mode == luisa::compute::SubgroupSizeMode::Required &&
                                   subgroup_config.min_lanes == 0u &&
                                   subgroup_config.max_lanes == 0u &&
                                   subgroup_config.preferred_lanes != 0u;
    auto wave_size_requested = xir_kernel->derived_function_tag() == xir::DerivedFunctionTag::KERNEL &&
                               (target.default_wave_size.has_value() ||
                                (kernel && (kernel.allowed_warp_size().has_value() ||
                                            required_range ||
                                            required_preferred_only)));
    auto ranged_wave_size = false;
    if (xir_kernel->derived_function_tag() == xir::DerivedFunctionTag::KERNEL) {
        if (required_range) {
            ranged_wave_size = true;
        } else if (target.default_wave_size.has_value()) {
            auto const &wave_size = *target.default_wave_size;
            auto overridden = false;
            if (kernel) {
                if (auto allowed = kernel.allowed_warp_size()) {
                    auto lanes = static_cast<uint32_t>(*allowed);
                    overridden = luisa::dxil::WaveSize::is_valid_lane_count(lanes) &&
                                lanes >= target.wave_lane_count_min &&
                                lanes <= target.wave_lane_count_max &&
                                supports_6_6;
                }
            }
            ranged_wave_size = !overridden && wave_size.lane_count == 0u &&
                               wave_size.max_lanes > wave_size.min_lanes;
        }
    }
      auto needs_6_6 = uses_int64_atomic ||
                       ((wave_size_requested || (pixel && needs_helper)) && supports_6_6);
      auto needs_6_8 = ranged_wave_size;
      auto needs_6_9 = uses_stride1 || (uses_8bit && !target.emulate_8bit);
      // SM 6.5 `WaveMatch` has no software fallback, so `WARP_MATCH_ANY` always
      // lifts the required model to 6.5 (and fails closed when the target cannot
      // provide it). `WaveMultiPrefix*` and `GetGroupWave*` are only emitted when
      // the target can provide their shader model; otherwise the SM 6.0/portable
      // fallbacks are used without lifting the model.
      auto supports_6_5 = target.max_shader_model.at_least(6u, 5u);
      auto supports_6_10 = target.max_shader_model.at_least(6u, 10u);
      auto needs_6_5 = wave_needs.wave_match ||
                       (wave_needs.wave_multi_prefix && supports_6_5);
      auto needs_6_10 = wave_needs.group_wave_id && supports_6_10;
      auto model_reason = luisa::string_view{};
      // Check SM 6.10 before 6.9: 6.10 is the highest shader model and must win
      // when a kernel needs both a 6.9 feature (stride-1 buffer or native 8-bit)
      // and the native 6.10 group wave queries.
      if (needs_6_10 && !model.at_least(6u, 10u)) {
          model = luisa::dxil::ShaderModel::cs(6u, 10u);
          model_reason = "SM 6.10 group wave count/index";
      } else if (needs_6_9 && !model.at_least(6u, 9u)) {
          model = luisa::dxil::ShaderModel::cs(6u, 9u);
          model_reason = uses_stride1 ?
                             luisa::string_view{"stride-1 structured buffer"} :
                             luisa::string_view{"native 8-bit integers"};
      } else if (needs_6_8 && !model.at_least(6u, 8u)) {
          model = luisa::dxil::ShaderModel::cs(6u, 8u);
          model_reason = "SM 6.8 ranged wave size";
      } else if (needs_6_6 && !model.at_least(6u, 6u)) {
          model = luisa::dxil::ShaderModel::cs(6u, 6u);
          model_reason = "SM 6.6 64-bit atomics or wave-size metadata";
      } else if (needs_6_5 && !model.at_least(6u, 5u)) {
          model = luisa::dxil::ShaderModel::cs(6u, 5u);
          model_reason = "SM 6.5 wave match/multi-prefix";
      }
      if (!target.max_shader_model.at_least(model.major, model.minor)) {
          auto prefix = pixel ? "ps" : xir_kernel->isa<xir::RasterStageFunction>() ? "vs" : "cs";
          if (model_reason.empty()) {
              model_reason = "the required shader model";
          }
          diagnostic = luisa::format(
              "the reachable shader requires {}_{}_{} ({}), but the selected target "
              "provides at most {}_{}_{}",
              prefix, model.major, model.minor,
              model_reason,
              prefix, target.max_shader_model.major, target.max_shader_model.minor);
          return false;
      }
      return true;
  }
}// namespace lc::dxil