#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

#include <luisa/ast/function.h>
#include <luisa/ast/usage.h>
#include <luisa/ast/variable.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/rhi/resource.h>// `luisa::compute::ShaderOption`
#include <luisa/vstl/common.h>
#include <luisa/vstl/md5.h>
#include <luisa/vstl/vector.h>
#include <luisa/xir/module.h>

#include "../../shader_abi/shader_property.h"
#include "../../shader_abi/type_md5.h"

#include "layout.h"
#include "target.h"

// Immutable descriptor plan of one native DXIL compile.
//
// The plan is the exact contract the DX runtime already implements for the
// legacy HLSL codegen (`03_abi_types_and_control_flow.md` §2): the property list
// order, the register indices and the DXIL resource descriptions must agree,
// otherwise a dispatch reads a descriptor the backend never bound.
namespace lc::dxil {

namespace xir = luisa::compute::xir;

enum class DxilResourceKind : uint8_t {
    // `dsp_c`: `uint4 {dispatch_size.xyz, kernel_id}` at `b0, space 0`.
    DispatchMetadata,
    // `_Global`: the linear argument block at `t0, space 0`.
    ArgumentBlock,
    // A read-only kernel buffer argument (`StructuredBuffer`/`ByteAddressBuffer`).
    BufferSRV,
    // A writable kernel buffer argument (`RWStructuredBuffer`/`RWByteAddressBuffer`).
    BufferUAV,
    // A direct `Texture2D<T>`/`Texture3D<T>` argument bound as an SRV
    // (`SRVTextureHeap`, `t` register, `space 0`, `array_size = 1`).
    TextureSRV,
    // A direct `Texture2D<T>`/`Texture3D<T>` argument bound as a UAV
    // (`UAVTextureHeap`, `u` register, `space 0`, `array_size = 1`).
    TextureUAV,
    // A `BindlessArray` argument: its slot table at `t` register, `space 0`,
    // `array_size = 1` (element stride 4, i.e. `StructuredBuffer<uint>`).
    BindlessSlotTable,
    // Global bindless descriptor heaps. They are *not* kernel arguments: each is a
    // single unbounded descriptor-table entry over `device->global_heap`
    // (`space 1..3`, `t0`), exactly as `CommandBuffer.cpp` binds them
    // (`bindless_count()` copies of one `DescriptorHeapView`).
    BindlessBufferHeap,
    BindlessTexture2DHeap,
    BindlessTexture3DHeap,
    // M4c: a *read-only* `Accel` argument binds two SRVs, exactly like
    // `LCCmdBuffer.cpp:1069-1075` binds the TLAS descriptor followed by the
    // instance buffer view:
    //  * `AccelTLAS`: the `RTAccelerationStructure` SRV the inline ray query traces
    //    (`t` register, `space 0`, `array_size = 1`);
    //  * `AccelInstanceSRV`: the `_MeshInst` instance stream as a
    //    `StructuredBuffer<_MeshInst>` SRV (structure stride 64 bytes), which
    //    answers `ACCEL_SIZE`, `instance_transform`, `instance_user_id` and
    //    `instance_visibility_mask`.
    AccelTLAS,
    AccelInstanceSRV,
    // M4c: a *writable* `Accel` argument binds one `RWStructuredBuffer<_MeshInst>`
    // UAV (structure stride 64 bytes) and no TLAS SRV: the runtime binds only the
    // instance-buffer view for a `Usage::WRITE` accel
    // (`LCCmdBuffer.cpp:1069-1075`), so a writable acceleration structure can be
    // mutated but never traced in the same dispatch.
    AccelInstanceUAV,
};

// M4c: exact byte stride of one `_MeshInst` instance record: three `float4`
// rows, the packed `{InstanceID:24, InstanceMask:8}` / `{Contribution:24,
// Flags:8}` words and the two-word acceleration-structure pointer
// (`hlsl_header.bytes`: `struct _MeshInst`).
constexpr uint32_t kDxAccelInstanceStride = 64u;

// Component type of a direct texture argument (`Image<T>`/`Volume<T>`), matching
// `Image<T>::element()`.
enum class DxilChannelType : uint8_t {
    Float32,
    Int32,
    Uint32,
};

struct DxilResourceEntry {
    DxilResourceKind kind{DxilResourceKind::DispatchMetadata};
    // AST argument index, or `~size_t{0}` for an internally created resource.
    size_t ast_arg_index{~size_t{0u}};
    uint32_t register_index{0u};
    uint32_t register_space{0u};
    // Structured/byte-address layout of a buffer resource.
    bool raw{false};
    uint32_t struct_stride{0u};
    // Set when a volatile buffer operation touches this resource: the DXIL UAV
    // must carry `is_globally_coherent` and the module must allow aliasing.
    bool globally_coherent{false};
    // Set when at least one reachable volatile buffer operation touches it.
    bool volatile_access{false};
    // Byte offset of this argument's resource-size word inside `_Global`, or
    // `~size_t{0}` when the shader has no trailer for it.
    size_t trailer_byte_offset{~size_t{0u}};
    // Captured textures know their view base mip at compile time. Unbound
    // textures read the same value from `trailer_byte_offset` instead.
    luisa::optional<uint32_t> texture_fixed_base_level{};
    // M3c: compile-time slot capacity of a *captured* `IndirectDispatchBuffer`
    // (`Function::BufferBinding::size`, which carries the slot count rather than a
    // byte size for that type). Unbound arguments leave it empty: their capacity is
    // read from the trailer word at run time.
    luisa::optional<uint32_t> indirect_fixed_capacity{};
    // M4a: compile-time *element* count of a captured buffer argument
    // (`Function::BufferBinding::size / element->size()`, exactly the value the DX
    // runtime would push into the `_Global` validation trailer word). Unbound
    // arguments leave it empty: their bound is read from the trailer word at run
    // time. `type->element() == nullptr` (a `ByteBuffer`) stores the byte size,
    // matching `LCCmdBuffer`'s `arg->struct_size == 0` branch.
    luisa::optional<uint32_t> fixed_element_bound{};
    // Element type of a kernel buffer argument (null for internal resources).
    const luisa::compute::Type *element_type{nullptr};
    // Dimension (2 or 3) of a direct texture argument; zero for every other kind.
    uint32_t texture_dimension{0u};
    // Channel type of a direct texture argument.
    DxilChannelType channel{DxilChannelType::Float32};
    // BindlessArray slot-table facts, all read off the reachable XIR.
    bool bindless_typed{false};
    bool bindless_uses_buffer{false};
    bool bindless_uses_texture2d{false};
    bool bindless_uses_texture3d{false};
    luisa::string name;
};

// Number of descriptors the DX runtime's global SRV/UAV descriptor heap holds
// (`Device.cpp`: `D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV` with 1,000,000
// descriptors, the Tier-3 maximum). The *property* of a global bindless heap is
// unbounded (`array_size = ~0u`) because that is what the root signature declares,
// but a DXIL resource array must carry a finite bound so that an indexed
// `createHandle` is a well-defined in-bounds GEP; this is the largest descriptor
// index the runtime can ever produce, so the bound is exact.
constexpr uint32_t kDxBindlessHeapCapacity = 1000000u;

// One global bindless descriptor heap in the exact property order the DX runtime
// binds (`CommandBuffer.cpp`: buffer heap, then the 2D heap, then the 3D heap).
struct DxilBindlessHeap {
    DxilResourceKind kind{DxilResourceKind::BindlessBufferHeap};
    // `SRVBufferHeap`/`SRVTextureHeap` register and space: `t0`, `space 1 + index`.
    uint32_t register_index{0u};
    uint32_t register_space{1u};
    luisa::string name;
};

struct DxilResourcePlan {
    // Property list in the exact DX runtime order.
    vstd::vector<lc::shader_abi::Property> properties;
    // Descriptor descriptions parallel to `properties[2..]` (plus `dsp_c`, which
    // is the `properties[0]` constant-value root parameter).
    luisa::vector<DxilResourceEntry> resources;
    // Read/write barrier source, parallel to the AST kernel arguments.
    vstd::vector<std::pair<luisa::compute::Variable, luisa::compute::Usage>> argument_usages;
    // Global bindless descriptor heaps, in property/DX-binding order (buffer,
    // texture2D, texture3D). `bindless_count()` is exactly what
    // `ComputeShader::compile_native_dxil` persists and what `CommandBuffer.cpp`
    // pushes as `DescriptorHeapView(device->global_heap)`.
    luisa::vector<DxilBindlessHeap> bindless_heaps;
    // The three `DxilResult::use_*_bindless` flags are derived from this list.
    [[nodiscard]] uint32_t bindless_count() const noexcept {
        return static_cast<uint32_t>(bindless_heaps.size());
    }
    [[nodiscard]] bool uses_bindless_heap(DxilResourceKind kind) const noexcept {
        for (auto &&heap : bindless_heaps) {
            if (heap.kind == kind) { return true; }
        }
        return false;
    }
    // True when any reachable sampling instruction exists: the fixed 16-entry
    // `SamplerHeap` (`s0`, `space 1`) must then be declared in the DXIL module.
    bool uses_sampler_heap{false};
    // Canonical argument type identity.
    vstd::MD5 type_md5{};
    uint32_t srv_count{0u};
    uint32_t uav_count{0u};
    bool has_argument_block{false};
    // True when the shader has >= 2 buffer UAVs or any volatile buffer access:
    // distinct arguments may bind overlapping views of one resource.
    bool resources_may_alias{false};
    // M4a: the two printer UAVs (`_printCounter`, `_printBuffer`) are appended to
    // the property list *after* every kernel argument, exactly like the legacy
    // HLSL path (`RootSigLayout::find_kernel_arg_property_offset`,
    // `LCCmdBuffer`'s printer readback).
    bool has_printers{false};
    uint32_t print_counter_register{0u};
    uint32_t print_buffer_register{0u};
    bool valid{true};
    luisa::string diagnostic;

    [[nodiscard]] const DxilResourceEntry *find(size_t ast_arg_index) const noexcept {
        for (auto &&entry : resources) {
            if (entry.ast_arg_index == ast_arg_index) { return &entry; }
        }
        return nullptr;
    }

    // M4c: one specific descriptor of an argument. A read-only `Accel` argument
    // owns two entries (`AccelTLAS` + `AccelInstanceSRV`), so the emitter must be
    // able to name the one it needs. Both carry the same
    // `trailer_byte_offset`, which is why the plain `find(ast_arg_index)` above
    // is still the right answer for `emit_resource_oob_bound`.
    [[nodiscard]] const DxilResourceEntry *find(size_t ast_arg_index,
                                               DxilResourceKind kind) const noexcept {
        for (auto &&entry : resources) {
            if (entry.ast_arg_index == ast_arg_index && entry.kind == kind) {
                return &entry;
            }
        }
        return nullptr;
    }

    [[nodiscard]] const DxilBindlessHeap *find_bindless_heap(DxilResourceKind kind) const noexcept {
        for (auto &&heap : bindless_heaps) {
            if (heap.kind == kind) { return &heap; }
        }
        return nullptr;
    }
};

// Builds the descriptor plan for one AST kernel against the already laid out
// argument block. `module` may be null only when `emit_usage_from_xir` is false
// (the AST-held `variable_usage` flags are then the sole source of read/write
// information).
//
// `needs_printers` appends the two printer UAVs (`_printCounter`, `_printBuffer`)
// after every kernel argument property, in the exact order
// `RootSigLayout`/`LCCmdBuffer` expect (`RootSigLayout.h:238-251`,
// `LCCmdBuffer.cpp:1133-1157`).
[[nodiscard]] DxilResourcePlan plan_resources(luisa::compute::Function kernel,
                                             const xir::Module *module,
                                             const DxilUniformPlan &uniforms,
                                             const DxilTarget &target,
                                             bool needs_printers = false) noexcept;

// ---------------------------------------------------------------------------
// M4a: shared debug/printer policy
// ---------------------------------------------------------------------------
//
// One byte capacity for the printer payload, matching the DX runtime's
// `get_temp_default_buffer(1024 * 1024)` in `LCCmdBuffer.cpp`. A record whose
// reservation no longer fits is dropped on the device (the counter keeps growing,
// the store is skipped), so the host always receives a valid, non-corrupt prefix.
constexpr uint32_t kDxPrintBufferCapacityBytes = 1024u * 1024u;

// Debug out-of-range checks are a *debug build* feature (the legacy DX/Vulkan
// behaviour): a release build never emits them, whatever the shader option says.
// A debug build emits them only for `enable_debug_info`, which is what the caller
// opted into.
[[nodiscard]] inline bool is_debug_oob_check_enabled(
    const luisa::compute::ShaderOption &option) noexcept {
#ifndef NDEBUG
    return option.enable_debug_info;
#else
    (void)option;
    return false;
#endif
}

// Reachability-aware module scans. All three walk exactly the definitions and
// blocks the emitter consumes (kernel plus kernel-reachable callables, reverse
// post order), so a `PRINT`/`ASSERT`/guardable access in an unreachable callable
// never creates a descriptor.
[[nodiscard]] bool module_has_print(const xir::Module *module) noexcept;
[[nodiscard]] bool module_has_assert(const xir::Module *module) noexcept;

// True when any kernel-reachable instruction needs a runtime bounds check:
//  * a direct buffer read/write or buffer atomic whose argument is a bound
//    argument with a trailer word or a captured `BufferBinding`;
//  * a bindless read/query on an *unbound* (trailer-backed) bindless array;
//  * a `GEP` with a dynamic `ArrayElement` step on a `Private`/`GroupShared`
//    object;
//  * an `ATOMIC` on `GroupShared` with a dynamic `ArrayElement` step;
//  * an `EXTRACT`/`INSERT` with a dynamic `ArrayElement` step on an array.
[[nodiscard]] bool module_has_oob_checkable_access(luisa::compute::Function kernel,
                                                   const xir::Module *module) noexcept;

// True iff the emitted module needs the printer resources at all: a print site, a
// debug assertion, or (in a debug build) at least one guardable access.
[[nodiscard]] bool module_needs_printers(luisa::compute::Function kernel,
                                         const xir::Module *module,
                                         const luisa::compute::ShaderOption &option) noexcept;

// ---------------------------------------------------------------------------
// Minimum required shader model (plan 00 §3.1)
// ---------------------------------------------------------------------------
//
// Codegen never selects the device maximum: it computes the *minimum* model the
// reachable XIR and the frozen descriptor plan really need, so a plain binary32
// kernel on an SM 6.9 device stays a `cs_6_5` module:
//
//  * `target.min_shader_model` (typically `cs_6_5`) is the floor;
//  * `cs_6_6` when the module contains a 64-bit atomic (`Int64Atomics`) or asks for
//    an explicit wave size (`WaveSizeControl`: `target.default_wave_size` or a
//    kernel `allowed_warp_size()`), i.e. exactly the SM 6.6-only capabilities;
//  * `cs_6_9` when native 8-bit registers are used (`emulate_8bit == false` *and* the
//    reachable module really mentions an 8-bit type), or when the descriptor plan
//    declares a stride-1 structured buffer (the `StructureByteStride = 1` view is the
//    SM 6.9 one-byte buffer form `Shader.cpp:241` writes on such a device).
//
// Returns false (with `diagnostic`) when the requirement exceeds
// `target.max_shader_model`, so a target that cannot provide it fails closed instead
// of emitting a module the runtime would reject.
[[nodiscard]] bool select_required_shader_model(luisa::compute::Function kernel,
                                                const xir::Module *module,
                                                const DxilTarget &target,
                                                const DxilResourcePlan &resources,
                                                luisa::dxil::ShaderModel &model,
                                                luisa::string &diagnostic) noexcept;

}// namespace lc::dxil