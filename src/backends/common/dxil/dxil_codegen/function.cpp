#include "emit.h"
#include "../../xir/read_only_projection.h"

#include <array>
#include <algorithm>
#include <limits>

#include <luisa/core/stl/format.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/ray_query.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/special_register.h>
#include "aggregate_index.h"
#include "ray_query_lifetime.h"

namespace lc::dxil {

using namespace luisa;
using namespace luisa::compute;

namespace {

[[nodiscard]] const DxilResourceEntry *find_resource(const DxilResourcePlan &plan,
                                                     DxilResourceKind kind) noexcept {
    for (auto &&entry : plan.resources) {
        if (entry.kind == kind) { return &entry; }
    }
    return nullptr;
}

[[nodiscard]] std::array<uint32_t, 1u> lane_index(uint32_t index) noexcept {
    return std::array<uint32_t, 1u>{index};
}

// The largest shared-memory allocation one thread group may reserve
// (D3D12 `D3D12_CS_TGSM_REGISTER_COUNT`, 8192 dwords = 32 KiB).
constexpr uint64_t k_max_group_shared_bytes = 32ull * 1024ull;

}// namespace

bool DxilCodegenContext::create_module_frame() noexcept {
    auto void_type = _builder.make_void_type();
    auto function_type = _builder.make_function_type(
        void_type, luisa::span<const luisa::dxil::TypeId>{});
    _entry_function = _builder.make_function(function_type, "main");
    if (!_entry_function) {
        add_error("codegen", "failed to create the DXIL entry function");
        return false;
    }
    _entry_block = _builder.make_block(_entry_function, "entry");
    _exit_block = _builder.make_block(_entry_function, "exit");
    _body_block = _builder.make_block(_entry_function, "body");
    if (!_entry_block || !_exit_block || !_body_block) {
        add_error("codegen", "failed to create the DXIL entry basic blocks");
        return false;
    }
    _builder.set_build_point(_entry_block);
    _builder.set_entry_function(_entry_function, "main");
    // `_wave_size` is the effective wave size of this compile: the kernel-declared
    // `allowed_warp_size()` when the target can honour it, otherwise the device
    // default (M3b).
    if (!_raster) {
        _builder.set_compute_props(_block_size, _wave_size);
    } else if (shader_model().kind == luisa::dxil::ShaderKind::Pixel) {
        _builder.set_pixel_props({});
    }
    declare_resources();
    if (has_errors()) { return false; }
    emit_dispatch_metadata();
    return !has_errors();
}

void DxilCodegenContext::declare_resources() noexcept {
    auto i32 = _builder.make_int_type(32u);
    // -----------------------------------------------------------------------
    // b0, space 0: `dsp_c`, the implicit dispatch metadata constant buffer.
    // -----------------------------------------------------------------------
    std::array<luisa::dxil::TypeId, 4u> dsp_members{i32, i32, i32, i32};
    auto dsp_layout = _builder.make_struct_type(
        luisa::span<const luisa::dxil::TypeId>{dsp_members.data(), dsp_members.size()},
        "dsp_c_layout");
    auto dsp_entry = find_resource(_resources, DxilResourceKind::DispatchMetadata);
    luisa::dxil::CBufferDesc cbuffer;
    cbuffer.name = luisa::string{dsp_entry == nullptr ? luisa::string_view{"dsp_c"} :
                                                        luisa::string_view{dsp_entry->name}};
    cbuffer.struct_type = dsp_layout;
    cbuffer.size_in_bytes = 16u;
    cbuffer.reg_slot = dsp_entry == nullptr ? 0u : dsp_entry->register_index;
    cbuffer.reg_space = dsp_entry == nullptr ? 0u : dsp_entry->register_space;
    cbuffer.range_size = 1u;
    _dsp_c_resource = _builder.add_cbuffer(cbuffer);
    if (!_dsp_c_resource) {
        add_error("codegen", "failed to declare the dsp_c constant buffer");
    }

    // -----------------------------------------------------------------------
    // t0, space 0: `_Global`, the linear argument block.
    // -----------------------------------------------------------------------
    if (auto *block_entry = find_resource(_resources, DxilResourceKind::ArgumentBlock)) {
        auto stride = block_entry->struct_stride == 0u ? 4u : block_entry->struct_stride;
        luisa::dxil::SRVDesc srv;
        srv.name = luisa::string{block_entry->name};
        if (_uniforms.raw_alignment) {
            // Byte addressing has no structured-element stride limit.
            srv.kind = luisa::dxil::ResourceKind::RawBuffer;
            srv.comp_type = luisa::dxil::CompType::I32;
        } else {
            srv.kind = luisa::dxil::ResourceKind::StructuredBuffer;
            srv.comp_type = luisa::dxil::CompType::Invalid;
            srv.struct_type_or_elem_type = _builder.make_array_type(i32, stride / 4u);
            srv.struct_stride = stride;
        }
        srv.reg_slot = block_entry->register_index;
        srv.reg_space = block_entry->register_space;
        srv.range_size = 1u;
        _global_resource = _builder.add_srv(srv);
        if (!_global_resource) {
            add_error("codegen", "failed to declare the _Global argument buffer");
        } else {
            _has_global_resource = true;
        }
    }

    // -----------------------------------------------------------------------
    // One SRV/UAV per kernel buffer argument.
    // -----------------------------------------------------------------------
    for (auto &&entry : _resources.resources) {
        if (entry.kind != DxilResourceKind::BufferSRV &&
            entry.kind != DxilResourceKind::BufferUAV) {
            continue;
        }
        if (entry.raw) {
            // Byte address buffer: no element type, byte stride handled by the
            // shader through explicit offsets.
            auto kind = luisa::dxil::ResourceKind::RawBuffer;
            auto comp_type = luisa::dxil::CompType::I32;
            if (entry.kind == DxilResourceKind::BufferSRV) {
                luisa::dxil::SRVDesc srv;
                srv.name = luisa::string{entry.name};
                srv.kind = kind;
                srv.comp_type = comp_type;
                srv.reg_slot = entry.register_index;
                srv.reg_space = entry.register_space;
                srv.range_size = 1u;
                auto resource = _builder.add_srv(srv);
                if (!resource) {
                    add_error("codegen", luisa::format(
                                             "failed to declare the raw SRV for kernel "
                                             "argument {}",
                                             entry.ast_arg_index));
                } else {
                    _argument_resources.emplace(entry.ast_arg_index, resource);
                }
            } else {
                luisa::dxil::UAVDesc uav;
                uav.name = luisa::string{entry.name};
                uav.kind = kind;
                uav.comp_type = comp_type;
                uav.reg_slot = entry.register_index;
                uav.reg_space = entry.register_space;
                uav.range_size = 1u;
                uav.is_globally_coherent = entry.globally_coherent;
                auto resource = _builder.add_uav(uav);
                if (!resource) {
                    add_error("codegen", luisa::format(
                                             "failed to declare the raw UAV for kernel "
                                             "argument {}",
                                             entry.ast_arg_index));
                } else {
                    _argument_resources.emplace(entry.ast_arg_index, resource);
                }
            }
            continue;
        }
        auto element_type = _types.register_type(entry.element_type);
        if (!element_type) {
            add_error("codegen", luisa::format(
                                     "the element type of kernel buffer argument {} is "
                                     "not representable: {}",
                                     entry.ast_arg_index,
                                     dxil_type_rejection_reason(entry.element_type)));
            continue;
        }
        if (entry.kind == DxilResourceKind::BufferSRV) {
            luisa::dxil::SRVDesc srv;
            srv.name = luisa::string{entry.name};
            srv.kind = luisa::dxil::ResourceKind::StructuredBuffer;
            srv.comp_type = luisa::dxil::CompType::Invalid;
            srv.struct_type_or_elem_type = element_type;
            srv.struct_stride = entry.struct_stride;
            srv.reg_slot = entry.register_index;
            srv.reg_space = entry.register_space;
            srv.range_size = 1u;
            auto resource = _builder.add_srv(srv);
            if (!resource) {
                add_error("codegen", luisa::format(
                                         "failed to declare the structured SRV for "
                                         "kernel argument {}",
                                         entry.ast_arg_index));
            } else {
                _argument_resources.emplace(entry.ast_arg_index, resource);
            }
        } else {
            luisa::dxil::UAVDesc uav;
            uav.name = luisa::string{entry.name};
            uav.kind = luisa::dxil::ResourceKind::StructuredBuffer;
            uav.comp_type = luisa::dxil::CompType::Invalid;
            uav.struct_type_or_elem_type = element_type;
            uav.struct_stride = entry.struct_stride;
            uav.reg_slot = entry.register_index;
            uav.reg_space = entry.register_space;
            uav.range_size = 1u;
            uav.is_globally_coherent = entry.globally_coherent;
            auto resource = _builder.add_uav(uav);
            if (!resource) {
                add_error("codegen", luisa::format(
                                         "failed to declare the structured UAV for "
                                         "kernel argument {}",
                                         entry.ast_arg_index));
            } else {
                _argument_resources.emplace(entry.ast_arg_index, resource);
            }
        }
    }

    // -----------------------------------------------------------------------
    // M4c: acceleration-structure arguments.
    // -----------------------------------------------------------------------
    // A read-only `Accel` declares the TLAS SRV the inline ray query traces plus
    // the `_MeshInst` instance stream as a structured SRV (stride 64); a writable
    // one declares only the instance stream, as a structured UAV. That is exactly
    // the descriptor pair `LCCmdBuffer.cpp:1069-1075` binds for an accel argument.
    for (auto &&entry : _resources.resources) {
        if (entry.kind != DxilResourceKind::AccelTLAS &&
            entry.kind != DxilResourceKind::AccelInstanceSRV &&
            entry.kind != DxilResourceKind::AccelInstanceUAV) {
            continue;
        }
        if (entry.kind == DxilResourceKind::AccelTLAS) {
            luisa::dxil::SRVDesc srv;
            srv.name = luisa::string{entry.name};
            srv.kind = luisa::dxil::ResourceKind::RTAccelerationStructure;
            // The DXIL validator rejects an `RTAccelerationStructure` descriptor
            // whose component type is `Invalid`, so the (unused) channel is pinned
            // to `i32`.
            srv.comp_type = luisa::dxil::CompType::I32;
            srv.reg_slot = entry.register_index;
            srv.reg_space = entry.register_space;
            srv.range_size = 1u;
            auto resource = _builder.add_srv(srv);
            if (!resource) {
                add_error("codegen", luisa::format(
                                         "failed to declare the TLAS SRV of kernel "
                                         "acceleration argument {}",
                                         entry.ast_arg_index));
            } else {
                _accel_tlas_resources.emplace(entry.ast_arg_index, resource);
            }
            continue;
        }
        auto stride = entry.struct_stride == 0u ? kDxAccelInstanceStride :
                                                  entry.struct_stride;
        if (entry.kind == DxilResourceKind::AccelInstanceSRV) {
            luisa::dxil::SRVDesc srv;
            srv.name = luisa::string{entry.name};
            srv.kind = luisa::dxil::ResourceKind::StructuredBuffer;
            srv.comp_type = luisa::dxil::CompType::Invalid;
            srv.struct_type_or_elem_type = i32;
            srv.struct_stride = stride;
            srv.reg_slot = entry.register_index;
            srv.reg_space = entry.register_space;
            srv.range_size = 1u;
            auto resource = _builder.add_srv(srv);
            if (!resource) {
                add_error("codegen", luisa::format(
                                         "failed to declare the instance-buffer SRV of "
                                         "kernel acceleration argument {}",
                                         entry.ast_arg_index));
            } else {
                _accel_inst_resources.emplace(entry.ast_arg_index, resource);
            }
        } else {
            luisa::dxil::UAVDesc uav;
            uav.name = luisa::string{entry.name};
            uav.kind = luisa::dxil::ResourceKind::StructuredBuffer;
            uav.comp_type = luisa::dxil::CompType::Invalid;
            uav.struct_type_or_elem_type = i32;
            uav.struct_stride = stride;
            uav.reg_slot = entry.register_index;
            uav.reg_space = entry.register_space;
            uav.range_size = 1u;
            auto resource = _builder.add_uav(uav);
            if (!resource) {
                add_error("codegen", luisa::format(
                                         "failed to declare the instance-buffer UAV of "
                                         "kernel acceleration argument {}",
                                         entry.ast_arg_index));
            } else {
                _accel_inst_resources.emplace(entry.ast_arg_index, resource);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Global bindless descriptor heaps (M3a).
    // -----------------------------------------------------------------------
    // Each heap is one unbounded SRV descriptor table over the device's global
    // descriptor heap: `ByteAddressBuffer[]` for buffers (`DXGI_FORMAT_R32_TYPELESS`
    // + `D3D12_BUFFER_SRV_FLAG_RAW` on the host), `Texture2D<float4>[]` and
    // `Texture3D<float4>[]` for the two texture families - exactly the
    // declarations `GenerateBindless` emits for the legacy HLSL path.
    for (auto &&heap : _resources.bindless_heaps) {
        auto key = static_cast<uint32_t>(heap.kind);
        luisa::dxil::SRVDesc srv;
        srv.name = luisa::string{heap.name};
        srv.reg_slot = heap.register_index;
        srv.reg_space = heap.register_space;
        // The root signature declares the table unbounded, but the DXIL resource
        // array must have a finite bound so the indexed `createHandle` is an
        // in-bounds GEP; `kDxBindlessHeapCapacity` is the descriptor-heap size, so
        // the bound admits exactly every index the runtime can bind.
        srv.range_size = kDxBindlessHeapCapacity;
        switch (heap.kind) {
            case DxilResourceKind::BindlessBufferHeap:
                srv.kind = luisa::dxil::ResourceKind::RawBuffer;
                srv.comp_type = luisa::dxil::CompType::I32;
                break;
            case DxilResourceKind::BindlessTexture2DHeap:
                srv.kind = luisa::dxil::ResourceKind::Texture2D;
                srv.comp_type = luisa::dxil::CompType::F32;
                break;
            case DxilResourceKind::BindlessTexture3DHeap:
                srv.kind = luisa::dxil::ResourceKind::Texture3D;
                srv.comp_type = luisa::dxil::CompType::F32;
                break;
            default:
                add_error("codegen", luisa::format(
                                         "internal error: bindless heap '{}' has a "
                                         "non-bindless resource kind",
                                         heap.name));
                continue;
        }
        auto resource = _builder.add_srv(srv);
        if (!resource) {
            add_error("codegen", luisa::format(
                                     "failed to declare the bindless heap '{}'",
                                     heap.name));
        } else {
            _bindless_heap_resources.emplace(key, resource);
        }
    }

    // -----------------------------------------------------------------------
    // Direct textures and bindless slot tables (M3a).
    // -----------------------------------------------------------------------
    for (auto &&entry : _resources.resources) {
        if (entry.kind != DxilResourceKind::TextureSRV &&
            entry.kind != DxilResourceKind::TextureUAV &&
            entry.kind != DxilResourceKind::BindlessSlotTable) {
            continue;
        }
        auto channel = [&entry] {
            switch (entry.channel) {
                case DxilChannelType::Int32: return luisa::dxil::CompType::I32;
                case DxilChannelType::Uint32: return luisa::dxil::CompType::U32;
                case DxilChannelType::Float32: break;
            }
            return luisa::dxil::CompType::F32;
        };
        if (entry.kind == DxilResourceKind::BindlessSlotTable) {
            // The runtime binds the slot table as a `uint` stream (element stride
            // 4), so the shader sees a structured view of one 32-bit word.
            luisa::dxil::SRVDesc srv;
            srv.name = luisa::string{entry.name};
            srv.kind = luisa::dxil::ResourceKind::StructuredBuffer;
            srv.comp_type = luisa::dxil::CompType::Invalid;
            srv.struct_type_or_elem_type = i32;
            srv.struct_stride = entry.struct_stride == 0u ? 4u : entry.struct_stride;
            srv.reg_slot = entry.register_index;
            srv.reg_space = entry.register_space;
            srv.range_size = 1u;
            auto resource = _builder.add_srv(srv);
            if (!resource) {
                add_error("codegen", luisa::format(
                                         "failed to declare the bindless slot table of "
                                         "kernel argument {}",
                                         entry.ast_arg_index));
            } else {
                _argument_resources.emplace(entry.ast_arg_index, resource);
            }
            continue;
        }
        auto kind = entry.texture_dimension == 3u ?
                        luisa::dxil::ResourceKind::Texture3D :
                        luisa::dxil::ResourceKind::Texture2D;
        if (entry.kind == DxilResourceKind::TextureSRV) {
            luisa::dxil::SRVDesc srv;
            srv.name = luisa::string{entry.name};
            srv.kind = kind;
            srv.comp_type = channel();
            srv.reg_slot = entry.register_index;
            srv.reg_space = entry.register_space;
            srv.range_size = 1u;
            auto resource = _builder.add_srv(srv);
            if (!resource) {
                add_error("codegen", luisa::format(
                                         "failed to declare the texture SRV of kernel "
                                         "argument {}",
                                         entry.ast_arg_index));
            } else {
                _texture_resources.emplace(
                    (entry.ast_arg_index << 8u) |
                        static_cast<size_t>(entry.kind),
                    resource);
            }
        } else {
            luisa::dxil::UAVDesc uav;
            uav.name = luisa::string{entry.name};
            uav.kind = kind;
            uav.comp_type = channel();
            uav.reg_slot = entry.register_index;
            uav.reg_space = entry.register_space;
            uav.range_size = 1u;
            auto resource = _builder.add_uav(uav);
            if (!resource) {
                add_error("codegen", luisa::format(
                                         "failed to declare the texture UAV of kernel "
                                         "argument {}",
                                         entry.ast_arg_index));
            } else {
                _texture_resources.emplace(
                    (entry.ast_arg_index << 8u) |
                        static_cast<size_t>(entry.kind),
                    resource);
            }
        }
    }

    // -----------------------------------------------------------------------
    // The fixed 16-entry sampler heap (`s0`, `space 1`), declared only when a
    // reachable sampling instruction exists. `properties[1]` always reserves the
    // root-signature slot, but a DXIL module that never samples must not declare
    // an unused sampler array.
    // -----------------------------------------------------------------------
    if (_resources.uses_sampler_heap) {
        luisa::dxil::SamplerDesc sampler;
        sampler.name = luisa::string{"samplers"};
        sampler.kind = luisa::dxil::SamplerKind::Default;
        sampler.reg_slot = 0u;
        sampler.reg_space = 1u;
        sampler.range_size = 16u;
        _sampler_heap_resource = _builder.add_sampler(sampler);
        if (!_sampler_heap_resource) {
            add_error("codegen", "failed to declare the 16-entry sampler heap");
        } else {
            _has_sampler_heap = true;
        }
    }

    // -----------------------------------------------------------------------
    // M4a: the printer UAVs, declared *after* every kernel argument so their `u`
    // registers are exactly the ones the resource plan reserved.
    // -----------------------------------------------------------------------
    // `_printCounter` is a one-element structured UAV of one 32-bit word
    // (`RWStructuredBuffer<uint>`, stride 4). `_printBuffer` is the raw byte-address
    // view the records are written through (`RWByteAddressBuffer`). Together they are
    // the two properties `RootSigLayout.h:238-251` expects and the two views
    // `LCCmdBuffer.cpp:1133-1157` binds; both carry `element_stride`/`force_raw` from
    // the root signature only, so the DXIL descriptors are the plain forms below.
    if (_resources.has_printers) {
        luisa::dxil::UAVDesc counter;
        counter.name = luisa::string{"_printCounter"};
        counter.kind = luisa::dxil::ResourceKind::StructuredBuffer;
        counter.comp_type = luisa::dxil::CompType::Invalid;
        counter.struct_type_or_elem_type = i32;
        counter.struct_stride = 4u;
        counter.reg_slot = _resources.print_counter_register;
        counter.reg_space = 0u;
        counter.range_size = 1u;
        _print_counter_resource = _builder.add_uav(counter);
        luisa::dxil::UAVDesc buffer;
        buffer.name = luisa::string{"_printBuffer"};
        buffer.kind = luisa::dxil::ResourceKind::RawBuffer;
        buffer.comp_type = luisa::dxil::CompType::I32;
        buffer.reg_slot = _resources.print_buffer_register;
        buffer.reg_space = 0u;
        buffer.range_size = 1u;
        _print_buffer_resource = _builder.add_uav(buffer);
        if (!_print_counter_resource || !_print_buffer_resource) {
            add_error("codegen", "failed to declare the printer UAVs");
        } else {
            _has_printer_resources = true;
        }
    }
}

void DxilCodegenContext::emit_dispatch_metadata() noexcept {
    auto i32 = _builder.make_int_type(32u);
    // The annotation is emitted only when the *selected* module model provides it;
    // a cs_6_5 module on an SM 6.9 device keeps the legacy handle form.
    auto needs_annotate = shader_model().at_least(6u, 6u);
    auto annotate_if_needed = [&](luisa::dxil::ValueId handle,
                                  const luisa::dxil::ResourcePropertiesDesc &props,
                                  luisa::string_view label) noexcept -> luisa::dxil::ValueId {
        if (!handle || !needs_annotate) { return handle; }
        auto annotated = _builder.annotate_handle(handle, props);
        if (!annotated) {
            add_error("codegen", luisa::format("failed to annotate the SM 6.6+ resource handle for {}", label));
            return {};
        }
        return annotated;
    };

    {
        auto raw_handle = _builder.create_resource_handle(_dsp_c_resource);
        if (!raw_handle) {
            add_error("codegen", "failed to create the dsp_c resource handle");
            return;
        }
        luisa::dxil::ResourcePropertiesDesc props{};
        props.res_class = luisa::dxil::ResourceClass::CBuffer;
        props.kind = luisa::dxil::ResourceKind::CBuffer;
        _dsp_c_handle = annotate_if_needed(raw_handle, props, "dsp_c");
        if (!_dsp_c_handle) { return; }
    }
    if (_has_global_resource) {
        auto raw_handle = _builder.create_resource_handle(_global_resource);
        if (!raw_handle) {
            add_error("codegen", "failed to create the _Global resource handle");
            return;
        }
        auto *block_entry = find_resource(_resources, DxilResourceKind::ArgumentBlock);
        auto stride = (block_entry == nullptr || block_entry->struct_stride == 0u) ?
                          4u :
                          block_entry->struct_stride;
        luisa::dxil::ResourcePropertiesDesc props{};
        props.res_class = luisa::dxil::ResourceClass::SRV;
        props.kind = _uniforms.raw_alignment ? luisa::dxil::ResourceKind::RawBuffer :
                               luisa::dxil::ResourceKind::StructuredBuffer;
        props.struct_stride = _uniforms.raw_alignment ? 0u : stride;
        _global_handle = annotate_if_needed(raw_handle, props, "_Global");
        if (!_global_handle) { return; }
    }
    for (auto &&entry : _resources.resources) {
        if (entry.kind != DxilResourceKind::BufferSRV &&
            entry.kind != DxilResourceKind::BufferUAV) {
            continue;
        }
        auto res_it = _argument_resources.find(entry.ast_arg_index);
        if (res_it == _argument_resources.end()) { continue; }
        auto raw_handle = _builder.create_resource_handle(res_it->second);
        if (!raw_handle) {
            add_error("codegen", luisa::format(
                                     "failed to create the resource handle for kernel "
                                     "argument {}",
                                     entry.ast_arg_index));
            continue;
        }
        luisa::dxil::ResourcePropertiesDesc props{};
        props.res_class = entry.kind == DxilResourceKind::BufferUAV ?
                              luisa::dxil::ResourceClass::UAV :
                              luisa::dxil::ResourceClass::SRV;
        props.kind = entry.raw ?
                         luisa::dxil::ResourceKind::RawBuffer :
                         luisa::dxil::ResourceKind::StructuredBuffer;
        props.struct_stride = entry.raw ? 0u : entry.struct_stride;
        // SM 6.6+ carries the coherence property on the handle; the descriptor
        // itself carries it on every shader model.
        props.is_uav_globally_coherent = entry.globally_coherent;
        auto handle = annotate_if_needed(raw_handle, props, entry.name);
        if (!handle) { continue; }
        _argument_handles.emplace(entry.ast_arg_index, handle);
    }
    // -----------------------------------------------------------------------
    // Direct textures and bindless slot tables (M3a).
    // -----------------------------------------------------------------------
    for (auto &&entry : _resources.resources) {
        if (entry.kind != DxilResourceKind::TextureSRV &&
            entry.kind != DxilResourceKind::TextureUAV &&
            entry.kind != DxilResourceKind::BindlessSlotTable) {
            continue;
        }
        auto resource_key = (entry.ast_arg_index << 8u) |
                            static_cast<size_t>(entry.kind);
        auto res_it = entry.kind == DxilResourceKind::BindlessSlotTable ?
                          _argument_resources.find(entry.ast_arg_index) :
                          _texture_resources.find(resource_key);
        if ((entry.kind == DxilResourceKind::BindlessSlotTable &&
             res_it == _argument_resources.end()) ||
            (entry.kind != DxilResourceKind::BindlessSlotTable &&
             res_it == _texture_resources.end())) {
            continue;
        }
        auto raw_handle = _builder.create_resource_handle(res_it->second);
        if (!raw_handle) {
            add_error("codegen", luisa::format(
                                     "failed to create the resource handle of kernel "
                                     "argument {}",
                                     entry.ast_arg_index));
            continue;
        }
        luisa::dxil::ResourcePropertiesDesc props{};
        auto is_uav = entry.kind == DxilResourceKind::TextureUAV;
        props.res_class = is_uav ? luisa::dxil::ResourceClass::UAV :
                                   luisa::dxil::ResourceClass::SRV;
        if (entry.kind == DxilResourceKind::BindlessSlotTable) {
            props.kind = luisa::dxil::ResourceKind::StructuredBuffer;
            props.struct_stride = entry.struct_stride == 0u ? 4u : entry.struct_stride;
        } else {
            props.kind = entry.texture_dimension == 3u ?
                             luisa::dxil::ResourceKind::Texture3D :
                             luisa::dxil::ResourceKind::Texture2D;
            props.comp_type = entry.channel == DxilChannelType::Int32 ?
                                  luisa::dxil::CompType::I32 :
                              entry.channel == DxilChannelType::Uint32 ?
                                  luisa::dxil::CompType::U32 :
                                  luisa::dxil::CompType::F32;
            props.comp_count = 4u;
        }
        auto handle = annotate_if_needed(raw_handle, props, entry.name);
        if (!handle) { continue; }
        _argument_handles.emplace(entry.ast_arg_index, handle);
        if (entry.kind == DxilResourceKind::TextureUAV) {
            _texture_uav_handles.emplace(entry.ast_arg_index, handle);
        } else if (entry.kind == DxilResourceKind::TextureSRV) {
            _texture_handles.emplace(entry.ast_arg_index, handle);
        }
    }
    // -----------------------------------------------------------------------
    // M4c: acceleration-structure handles.
    // -----------------------------------------------------------------------
    // The TLAS handle is the `%dx.types.Handle` the inline ray query traces
    // (`dx.op.rayQuery_TraceRayInline`), the instance handle the structured view
    // the `_MeshInst` accessors read or write. Both live in the kernel entry block
    // and are keyed by AST argument index, exactly like the buffer handles.
    for (auto &&entry : _resources.resources) {
        if (entry.kind != DxilResourceKind::AccelTLAS &&
            entry.kind != DxilResourceKind::AccelInstanceSRV &&
            entry.kind != DxilResourceKind::AccelInstanceUAV) {
            continue;
        }
        auto is_tlas = entry.kind == DxilResourceKind::AccelTLAS;
        auto &resources = is_tlas ? _accel_tlas_resources : _accel_inst_resources;
        auto res_it = resources.find(entry.ast_arg_index);
        if (res_it == resources.end()) { continue; }
        auto raw_handle = _builder.create_resource_handle(res_it->second);
        if (!raw_handle) {
            add_error("codegen", luisa::format(
                                     "failed to create the {} handle of kernel "
                                     "acceleration argument {}",
                                     is_tlas ? "TLAS" : "instance-buffer",
                                     entry.ast_arg_index));
            continue;
        }
        luisa::dxil::ResourcePropertiesDesc props{};
        props.res_class = entry.kind == DxilResourceKind::AccelInstanceUAV ?
                              luisa::dxil::ResourceClass::UAV :
                              luisa::dxil::ResourceClass::SRV;
        props.kind = is_tlas ?
                         luisa::dxil::ResourceKind::RTAccelerationStructure :
                         luisa::dxil::ResourceKind::StructuredBuffer;
        props.struct_stride = is_tlas ? 0u : (entry.struct_stride == 0u ?
                                                 kDxAccelInstanceStride :
                                                 entry.struct_stride);
        auto handle = annotate_if_needed(raw_handle, props, entry.name);
        if (!handle) { continue; }
        auto &handles = is_tlas ? _accel_tlas_handles : _accel_inst_handles;
        handles.emplace(entry.ast_arg_index, handle);
    }

    // -----------------------------------------------------------------------
    // The bindless descriptor heaps. A bindless access creates an *indexed*
    // handle from the heap resource (`create_resource_handle(heap, index,
    // non_uniform)`), charged with `annotate_handle` on SM 6.6+ at the access
    // site, so no heap-level handle is materialized here.
    // -----------------------------------------------------------------------
    // Every resource argument value *is* its handle, so any instruction that
    // consumes the argument resolves it through the ordinary value map. The
    // addressing form of a buffer argument is frozen here as well.
    luisa::vector<const xir::Argument *> xir_arguments;
    for (auto *argument : _kernel.arguments()) {
        xir_arguments.emplace_back(argument);
    }
    for (auto &&pair : _argument_handles) {
        if (pair.first < xir_arguments.size()) {
            auto *argument = xir_arguments[pair.first];
            _values.emplace(argument, pair.second);
            _resource_argument_indices.emplace(argument, pair.first);
            auto *entry = _resources.find(pair.first);
            if (entry == nullptr ||
                (entry->kind != DxilResourceKind::BufferSRV &&
                 entry->kind != DxilResourceKind::BufferUAV)) {
                continue;
            }
            auto one_byte_element = entry->element_type != nullptr &&
                                    entry->element_type->size() == 1u;
            DxilBufferResource resource{
                .handle = pair.second,
                .stride = entry->raw ? 0u : entry->struct_stride,
                .element_alignment = entry->element_type == nullptr ?
                                         4u :
                                         static_cast<uint32_t>(entry->element_type->alignment()),
                .byte_addressed = entry->raw || one_byte_element};
resource.element_alignment = std::max(resource.element_alignment, 1u);
              _buffer_resources.emplace(argument, resource);
          }
      }
      // M4c: an acceleration argument owns no single "the" handle, so its two
      // descriptors are registered here. `_resource_argument_indices` is what
      // `emit_resource_oob_bound` (the debug instance-index guard and
      // `ACCEL_SIZE`) resolves, so every accel argument must be present even when
      // it is only mutated. The value map entry names the instance stream, which is
      // the one descriptor every accel form owns.
      for (auto &&pair : _accel_inst_handles) {
          if (pair.first >= xir_arguments.size()) { continue; }
          auto *argument = xir_arguments[pair.first];
          _values.emplace(argument, pair.second);
          _resource_argument_indices.emplace(argument, pair.first);
      }
      for (auto &&pair : _accel_tlas_handles) {
          if (pair.first >= xir_arguments.size()) { continue; }
          _resource_argument_indices.emplace(xir_arguments[pair.first], pair.first);
      }
    // dsp_c is `uint4 {dispatch_size.x, dispatch_size.y, dispatch_size.z, kernel_id}`.
    auto zero = _builder.make_int_constant(32u, 0u);
    auto metadata = _builder.create_cbuffer_load_legacy(_dsp_c_handle, zero, i32);
    if (!metadata) {
        add_error("codegen", "failed to load the dispatch metadata constant buffer");
        return;
    }
    if (_raster) {
        emit_raster_inputs(metadata);
        if (_has_printer_resources) { materialize_printer_handles(); }
        return;
    }
    for (auto i = 0u; i < 3u; ++i) {
        auto indices = lane_index(i);
        _dispatch_size[i] = _builder.create_extract_value(
            metadata, luisa::span<const uint32_t>{indices.data(), indices.size()});
    }
    auto kernel_index = lane_index(3u);
    _kernel_id = _builder.create_extract_value(
        metadata, luisa::span<const uint32_t>{kernel_index.data(), kernel_index.size()});
    for (auto i = 0u; i < 3u; ++i) {
        _thread_id[i] = _builder.create_thread_id(i);
    }
    // M4a: the printer handles live in `@main`'s entry block, so every kernel
    // instruction that prints or guards dominates them. An outlined callable that
    // prints materializes its own pair (see `emit_function_body`).
    if (_has_printer_resources) {
        materialize_printer_handles();
    }
}

void DxilCodegenContext::emit_dispatch_bounds_guard() noexcept {
    // Declaring the kernel PHI nodes moves the build point into the last block,
    // so the guard must explicitly return to the prologue entry block.
    _builder.set_build_point(_entry_block);
    // Out-of-bounds threads leave through a dedicated exit block instead of
    // executing the kernel body: the guard is an unsigned `>=` comparison
    // against the dispatch size, exactly like the legacy HLSL prologue.
    auto out_of_bounds_x = _builder.create_cmp(luisa::dxil::CmpPred::ICmpUGE,
                                               _thread_id[0], _dispatch_size[0]);
    auto out_of_bounds_y = _builder.create_cmp(luisa::dxil::CmpPred::ICmpUGE,
                                               _thread_id[1], _dispatch_size[1]);
    auto out_of_bounds_z = _builder.create_cmp(luisa::dxil::CmpPred::ICmpUGE,
                                               _thread_id[2], _dispatch_size[2]);
    auto out_of_bounds_xy = _builder.create_bin_op(luisa::dxil::BinaryOp::Or,
                                                   out_of_bounds_x, out_of_bounds_y);
    auto out_of_bounds = _builder.create_bin_op(luisa::dxil::BinaryOp::Or,
                                                out_of_bounds_xy, out_of_bounds_z);
    if (!out_of_bounds) {
        add_error("codegen", "failed to build the dispatch bounds guard");
        return;
    }
    _builder.create_cond_branch(out_of_bounds, _exit_block, _body_block);
    _builder.set_build_point(_exit_block);
    _builder.create_return();
    _builder.set_build_point(_body_block);
}

void DxilCodegenContext::declare_allocas() noexcept {
    auto is_kernel = _current_scope != nullptr && _current_scope->is_kernel;
    auto function_id = _current_scope == nullptr ? luisa::dxil::FunctionId{} :
                                                   _current_scope->function_id;
    if (!function_id) {
        add_error("codegen", "the alloca prologue has no DXIL function");
        return;
    }
    // M4c: the inline-ray-query state is function-local (the lifetime validator
    // forbids a query object from crossing a function boundary), so both maps are
    // rebuilt from scratch for every emitted function.
    _ray_queries.clear();
    _ray_query_proceed_slots.clear();
    _ray_query_scratch_alloca = {};
    _coop_scratch_a = {};
    _coop_scratch_b = {};
    _coop_scratch_dim = 0u;
    // Every LOCAL alloca of the function is materialized in the function entry
    // block, so LLVM's entry-block alloca invariant holds no matter which block
    // the XIR `alloca` instruction sits in (plan 03 §6).
    auto entry = is_kernel ? _entry_block : _blocks[_emission_order.front()];
    if (!entry) {
        add_error("codegen", "the alloca prologue has no entry block");
        return;
    }
    _builder.set_build_point(entry);
    if (needs_discard_flag()) {
        // Thread the same lane-private flag through outlined calls. Values
        // defined in main cannot be used directly inside the discard helper.
        auto &flag = _current_scope->discarded;
        if (is_kernel) {
            flag = _builder.create_alloca(_builder.make_int_type(32u), {}, 4u, "discarded");
            _builder.create_store(_builder.make_int_constant(32u, 0u), flag, 4u);
        } else {
            flag = _builder.function_param(function_id, 0u);
        }
    }
    // The LOCAL allocas of *this* function, zero-initialized at the end of the
    // prologue when statically indexed. `_allocas` accumulates across functions
    // (it is keyed by XIR value identity), so the prologue keeps its own
    // per-function list.
    luisa::vector<std::pair<const xir::Instruction *, DxilAddress>> local_allocas;
    for (auto *block : _emission_order) {
        for (auto *instruction : block->instructions()) {
            if (instruction->derived_instruction_tag() !=
                xir::DerivedInstructionTag::ALLOCA) {
                continue;
            }
auto *alloca = static_cast<const xir::AllocaInst *>(instruction);
              auto *type = alloca->type();
              // M4c: an opaque ray-query object has no DXIL memory form at all. The
              // query lowers to the `i32` handle of `dx.op.allocateRayQuery` plus one
              // entry-block proceed slot (below), so there is nothing to allocate for
              // the object itself.
              if (is_dxil_ray_query_type(type)) { continue; }
              auto layout = DxilTypeLayout{};
            auto diagnostic = luisa::string{};
            if (!dxil_type_layout(type, DxilLayoutKind::Memory, layout, diagnostic)) {
                add_error_at(instruction,
                             luisa::format("cannot allocate '{}': {}",
                                           type == nullptr ? "<null>" : type->description(),
                                           diagnostic));
                continue;
            }
            if (layout.size == 0u || layout.alignment == 0u) {
                add_error_at(instruction,
                             luisa::format("cannot allocate '{}': the layout is empty",
                                           type == nullptr ? "<null>" : type->description()));
                continue;
            }
            auto alignment = std::max(layout.alignment, 4u);
            if (alloca->is_shared()) {
                // A SHARED alloca becomes a zero-initialized address-space-3
                // (TGSM) global with a deterministic name.
                auto words = (static_cast<uint64_t>(layout.size) + 3ull) / 4ull;
                auto array = _builder.make_array_type(_builder.make_int_type(32u), words);
                auto name = luisa::format("tgsm_{}", _shared_global_count++);
                auto object = _builder.add_group_shared_global(array, name, alignment);
                if (!object) {
                    add_error_at(instruction, "failed to declare the thread-group global");
                    continue;
                }
                auto global = object;
                _shared_memory_bytes += words * 4ull;
                if (_shared_memory_bytes > k_max_group_shared_bytes) {
                    add_error_at(instruction,
                                 luisa::format("thread-group memory overflow: the kernel "
                                               "reserves {} byte(s) but one thread group "
                                               "may address at most {}",
                                               _shared_memory_bytes,
                                               k_max_group_shared_bytes));
                    continue;
                }
                DxilAddress address{
                    .kind = DxilAddress::Kind::GroupShared,
                    .base = global,
                    .stride = 0u,
                    .constant_bytes = 0u,
                    .alignment = alignment,
                    .object_words = static_cast<uint32_t>(words),
                    .layout = DxilLayoutKind::Memory};
                _values.emplace(instruction, global);
                _addresses.emplace(instruction, address);
                continue;
            }
            // A LOCAL alloca is a word-granular image: DXIL forbids 8-bit memory
            // objects below SM 6.9, and every leaf of the memory layout is 4 or 8
            // bytes wide, so `[words x i32]` is the exact storage form.
            auto i32 = _builder.make_int_type(32u);
            auto words = builder_byte_array_size(layout.size) / 4ull;
            auto array = _builder.make_array_type(i32, words);
            auto pointer = _builder.create_alloca(array, {}, alignment,
                                                  luisa::format("local_{}",
                                                                _allocas.size()));
            if (!pointer) {
                add_error_at(instruction, "failed to emit the alloca");
                continue;
            }
            DxilAddress address{
                .kind = DxilAddress::Kind::Private,
                .base = pointer,
                .stride = 0u,
                .constant_bytes = 0u,
                .alignment = alignment,
                .object_words = static_cast<uint32_t>(words),
                .layout = DxilLayoutKind::Memory};
            _values.emplace(instruction, pointer);
            _addresses.emplace(instruction, address);
            _allocas.emplace(instruction, address);
            local_allocas.emplace_back(instruction, address);
        }
        // Predeclare entry-block scratch allocas for large (>64-element) dynamic
        // aggregate EXTRACT instructions so emit_aggregate_op never has to append
        // an alloca to an already-terminated entry block.
        for (auto *instruction : block->instructions()) {
            if (instruction->derived_instruction_tag() !=
                xir::DerivedInstructionTag::ARITHMETIC) {
                continue;
            }
            auto *arith = static_cast<const xir::ArithmeticInst *>(instruction);
            if (arith->op() != xir::ArithmeticOp::EXTRACT || arith->operand_count() < 2u) {
                continue;
            }
            auto *base_operand = arith->operand(0u);
            auto *base_type = base_operand == nullptr ? nullptr : base_operand->type();
            luisa::vector<const xir::Value *> index_operands;
            index_operands.reserve(arith->operand_count() - 1u);
            for (auto i = size_t{1u}; i < arith->operand_count(); ++i) {
                index_operands.emplace_back(arith->operand(i));
            }
            DxilAggregateWalk walk;
            luisa::string diagnostic;
            if (!plan_aggregate_index(
                    base_type,
                    luisa::span<const xir::Value *const>{index_operands.data(), index_operands.size()},
                    arith->type(), DxilLayoutKind::Memory, walk, diagnostic)) {
                continue;
            }
            for (auto &&step : walk.steps) {
                if (!step.dynamic || step.kind == DxilAggregateStepKind::VectorLane) {
                    continue;
                }
                if (step.level == nullptr || step.level->dimension() <= 64u) { continue; }
                if (_uniforms.raw_alignment && xir_codegen::projected_from(base_operand, [&](const xir::Value *value) {
                        auto it = _addresses.find(value);
                        return it != _addresses.end() && it->second.kind == DxilAddress::Kind::ArgumentBlock;
                    })) { break; }
                auto layout = DxilTypeLayout{};
                auto layout_diag = luisa::string{};
                if (!dxil_type_layout(step.level, DxilLayoutKind::Memory, layout, layout_diag) ||
                    layout.size == 0u) {
                    continue;
                }
                auto alignment = std::max(layout.alignment, 4u);
                auto i32 = _builder.make_int_type(32u);
                auto words = builder_byte_array_size(layout.size) / 4ull;
                auto array = _builder.make_array_type(i32, words);
                auto pointer = _builder.create_alloca(
                    array, {}, alignment,
                    luisa::format("extract_scratch_{}", _extract_scratch_allocas.size()));
                if (!pointer) {
                    add_error_at(instruction, "failed to emit the extract scratch alloca");
                    break;
                }
                DxilAddress address{
                    .kind = DxilAddress::Kind::Private,
                    .base = pointer,
                    .stride = 0u,
                    .constant_bytes = 0u,
                    .alignment = alignment,
                    .object_words = static_cast<uint32_t>(words),
                    .layout = DxilLayoutKind::Memory};
_extract_scratch_allocas.emplace(instruction, address);
                  break;
              }
          }
      }
      // -----------------------------------------------------------------------
      // M4c: the "not terminated" proceed flag of every inline ray query.
      // -----------------------------------------------------------------------
      // `is_terminated()` is the only mutable query state (the handle and the
      // original `TMin` stay SSA values), and it must live in memory because
      // `proceed()`/`terminate()` write it from arbitrary blocks. LLVM requires
      // every alloca in the function entry block and that block is already
      // terminated by the time a query initializer is emitted, so the slot is
    // declared here, once per initializer, with an explicit initial value that
    // `emit_ray_query_init` may overwrite at the real initialization site.
    // Also pre-allocate one reusable entry-block `[16 x i32]` scratch image
    // whenever any ray-tracing / instance-transform instruction needs a Ray or
    // float4x4 aggregate spill, so even O0 loops never emit a non-entry alloca.
    auto needs_ray_query_scratch = false;
    auto max_coop_dim = uint32_t{0u};
    if (auto i32 = _builder.make_int_type(32u)) {
        for (auto *block : _emission_order) {
            for (auto *instruction : block->instructions()) {
                switch (instruction->derived_instruction_tag()) {
                    case xir::DerivedInstructionTag::RESOURCE_READ: {
                        auto *read = static_cast<const xir::ResourceReadInst *>(instruction);
                        auto op = read->op();
                        if (op == xir::ResourceReadOp::COOPERATIVE_MUL ||
                            op == xir::ResourceReadOp::COOPERATIVE_MUL_ADD) {
                            auto input_idx = op == xir::ResourceReadOp::COOPERATIVE_MUL_ADD ? 4u : 2u;
                            if (read->type() != nullptr) {
                                max_coop_dim = std::max(max_coop_dim, static_cast<uint32_t>(read->type()->dimension()));
                            }
                            if (read->operand_count() > input_idx && read->operand(input_idx)->type() != nullptr) {
                                max_coop_dim = std::max(max_coop_dim, static_cast<uint32_t>(read->operand(input_idx)->type()->dimension()));
                            }
                        }
                        break;
                    }
                    case xir::DerivedInstructionTag::RESOURCE_QUERY: {
                        auto op = static_cast<const xir::ResourceQueryInst *>(instruction)->op();
                        if (op == xir::ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST ||
                            op == xir::ResourceQueryOp::RAY_TRACING_TRACE_ANY ||
                            op == xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL ||
                            op == xir::ResourceQueryOp::RAY_TRACING_QUERY_ANY ||
                            op == xir::ResourceQueryOp::RAY_TRACING_INSTANCE_TRANSFORM) {
                            needs_ray_query_scratch = true;
                        }
                        break;
                    }
                    case xir::DerivedInstructionTag::RESOURCE_WRITE: {
                        auto *write = static_cast<const xir::ResourceWriteInst *>(instruction);
                        auto op = write->op();
                        if (op == xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_TRANSFORM) {
                            needs_ray_query_scratch = true;
                        } else if (op == xir::ResourceWriteOp::COOPERATIVE_OUTER_PRODUCT_ACCUMULATE) {
                            if (write->operand_count() > 2u && write->operand(2u)->type() != nullptr) {
                                max_coop_dim = std::max(max_coop_dim, static_cast<uint32_t>(write->operand(2u)->type()->dimension()));
                            }
                            if (write->operand_count() > 3u && write->operand(3u)->type() != nullptr) {
                                max_coop_dim = std::max(max_coop_dim, static_cast<uint32_t>(write->operand(3u)->type()->dimension()));
                            }
                        } else if (op == xir::ResourceWriteOp::COOPERATIVE_VECTOR_ACCUMULATE) {
                            if (write->operand_count() > 2u && write->operand(2u)->type() != nullptr) {
                                max_coop_dim = std::max(max_coop_dim, static_cast<uint32_t>(write->operand(2u)->type()->dimension()));
                            }
                        }
                        break;
                    }
                    case xir::DerivedInstructionTag::RAY_QUERY_OBJECT_READ: {
                        auto op = static_cast<const xir::RayQueryObjectReadInst *>(instruction)->op();
                        if (op == xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_WORLD_SPACE_RAY ||
                            op == xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_CANDIDATE_OBJECT_SPACE_RAY) {
                            needs_ray_query_scratch = true;
                        }
                        break;
                    }
                    default: break;
                }
                if (!is_dxil_ray_query_initializer(instruction)) { continue; }
                auto pointer = _builder.create_alloca(
                    i32, {}, 4u,
                    luisa::format("rq_proceed_{}",
                                  _ray_query_proceed_slots.size()));
                if (!pointer) {
                    add_error_at(instruction,
                                 "failed to emit the ray-query proceed slot");
                    continue;
                }
                _builder.create_store(_builder.make_int_constant(32u, 0u), pointer, 4u);
                _ray_query_proceed_slots.emplace(instruction, pointer);
            }
        }
    }
    if (max_coop_dim > 0u) {
        auto i32 = _builder.make_int_type(32u);
        auto arr = _builder.make_array_type(i32, max_coop_dim);
        _coop_scratch_a = _builder.create_alloca(arr, {}, 4u, "coop_scratch_a");
        _coop_scratch_b = _builder.create_alloca(arr, {}, 4u, "coop_scratch_b");
        _coop_scratch_dim = max_coop_dim;
    }
    if (needs_ray_query_scratch) {
        if (auto scratch_image = _types.image_type(kRayQueryScratchWords)) {
            _ray_query_scratch_alloca = _builder.create_alloca(
                scratch_image, {}, 16u, "rq_scratch");
            if (!_ray_query_scratch_alloca) {
                add_error("codegen",
                          "failed to allocate the entry-block ray-query scratch image");
            }
        }
    }
    if (has_errors()) { return; }
    if (is_kernel) {
        _builder.set_build_point(_body_block);
    }
    // Zero-initialize statically-indexed LOCAL alloca words so partially-written
    // aggregates (e.g. float3 padding slots) and conditionally-initialized DSL
    // locals never promote to LLVM `undef` and trigger DXIL uninitialized-read
    // or undefined-UAV-store validation failures. Overwritten words on
    // statically-indexed allocas are removed by SROA/DSE at O1+.
    // Dynamically-indexed LOCAL arrays cannot be promoted by SROA/DSE, so
    // emitting O(words) scalar zero stores in the prologue would survive into
    // final DXIL and stall every thread invocation; like SPIR-V/CUDA, `Local<T>`
    // arrays are uninitialized on declaration.
    if (!local_allocas.empty()) {
        luisa::unordered_set<const xir::Value *> dynamically_indexed_allocas;
        for (auto *block : _emission_order) {
            for (auto *instruction : block->instructions()) {
                if (instruction->derived_instruction_tag() !=
                    xir::DerivedInstructionTag::GEP) {
                    continue;
                }
                auto *gep = static_cast<const xir::GEPInst *>(instruction);
                auto has_dynamic_index = false;
                for (auto i = size_t{0u}; i < gep->index_count(); ++i) {
                    auto *idx = gep->index(i);
                    if (idx != nullptr && !idx->isa<xir::Constant>()) {
                        has_dynamic_index = true;
                        break;
                    }
                }
                if (!has_dynamic_index) { continue; }
                const xir::Value *root = gep->base();
                while (root != nullptr && root->isa<xir::GEPInst>()) {
                    root = static_cast<const xir::GEPInst *>(root)->base();
                }
                if (root != nullptr) {
                    dynamically_indexed_allocas.emplace(root);
                }
            }
        }
        auto zero = _builder.make_int_constant(32u, 0u);
        for (auto &&[inst, addr] : local_allocas) {
            if (dynamically_indexed_allocas.contains(inst)) { continue; }
            for (uint32_t w = 0u; w < addr.object_words; ++w) {
                emit_store_word(addr, w * 4u, zero);
            }
        }
    }
}

uint64_t DxilCodegenContext::builder_byte_array_size(uint32_t size) noexcept {
    // Round the byte image up to a whole number of 32-bit words so every
    // word-granular access (the boolean read/modify/write of a bit-exact physical
    // image) stays inside the object.
    return (static_cast<uint64_t>(size) + 3ull) / 4ull * 4ull;
}

DxilAddress DxilCodegenContext::argument_block_address() noexcept {
    auto alignment = _uniforms.raw_alignment;
    return {.kind = alignment ? DxilAddress::Kind::ArgumentBlock : DxilAddress::Kind::StructuredBuffer,
            .handle = _global_handle,
            .base = _builder.make_int_constant(32u, 0u),
            .stride = alignment ? 0u : static_cast<uint32_t>(_uniforms.total_size_bytes),
            .alignment = alignment ? alignment : 4u,
            .layout = DxilLayoutKind::Physical};
}

void DxilCodegenContext::emit_uniform_argument_loads() noexcept {
    luisa::vector<const xir::Argument *> xir_arguments;
    for (auto *argument : _kernel.arguments()) {
        xir_arguments.emplace_back(argument);
    }
    if (_uniforms.placements.empty()) { return; }
    if (!_has_global_resource) {
        add_error("codegen",
                  "the kernel takes uniform arguments but no _Global buffer was planned");
        return;
    }
    _builder.set_build_point(_body_block);
    auto global_address = argument_block_address();
    for (auto &&placement : _uniforms.placements) {
        if (placement.ast_arg_index >= xir_arguments.size()) {
            add_error("codegen",
                      luisa::format("the argument block refers to kernel argument {}, "
                                    "which does not exist",
                                    placement.ast_arg_index));
            continue;
        }
        auto *type = placement.type;
        if (!is_dxil_value_type(type)) {
            add_error("codegen",
                      luisa::format("kernel argument {} ('{}') is not representable: {}",
                                    placement.ast_arg_index,
                                    type == nullptr ? "<null>" : type->description(),
                                    dxil_type_rejection_reason(type)));
            continue;
        }
        if (_uniforms.raw_alignment) {
            auto address = global_address;
            address.constant_bytes = static_cast<uint32_t>(placement.byte_offset);
            if (defer_argument_projection(xir_arguments[placement.ast_arg_index], address)) { continue; }
        }
        auto value = emit_load_value(global_address, type,
                                     static_cast<uint32_t>(placement.byte_offset));
        if (!value) {
            add_error("codegen",
                      luisa::format("failed to load kernel argument {} from the "
                                    "argument block at byte offset {}",
                                    placement.ast_arg_index, placement.byte_offset));
            continue;
        }
        _values.emplace(xir_arguments[placement.ast_arg_index], value);
    }
}

// ---------------------------------------------------------------------------
// Multi-function emission: outlined callables (M2a)
// ---------------------------------------------------------------------------
namespace {

// Every callable called by a *reachable* instruction of `definition`, in
// instruction order. Orphan blocks are excluded because their calls never
// execute; a callable reached only from an orphan block must not be emitted.
[[nodiscard]] luisa::vector<const xir::CallableFunction *>
collect_callees(const xir::FunctionDefinition *definition) noexcept {
    luisa::vector<const xir::CallableFunction *> callees;
    if (definition == nullptr) { return callees; }
    definition->traverse_basic_blocks(
        xir::BasicBlockTraversalOrder::REVERSE_POST_ORDER,
        [&callees](const xir::BasicBlock *block) noexcept {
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
                callees.emplace_back(
                    static_cast<const xir::CallableFunction *>(callee));
            }
        });
    return callees;
}

}// namespace

void DxilCodegenContext::collect_reachable_callables() noexcept {
    _reachable_callables.clear();
    // Iterative post-order DFS from the kernel: a callee is appended before its
    // caller, and the visit order follows call-site order, so the emitted
    // function order is a pure function of the XIR module (never a hash order).
    struct Frame {
        const xir::FunctionDefinition *definition{nullptr};
        luisa::vector<const xir::CallableFunction *> callees;
        size_t next{0u};
    };
    luisa::vector<Frame> stack;
    luisa::unordered_set<const xir::Function *> visited;
    visited.emplace(&_kernel);
    stack.emplace_back(Frame{&_kernel, collect_callees(&_kernel), 0u});
    while (!stack.empty()) {
        auto &frame = stack.back();
        if (frame.next < frame.callees.size()) {
            auto *callee = frame.callees[frame.next++];
            if (visited.emplace(callee).second) {
                stack.emplace_back(
                    Frame{callee, collect_callees(callee), 0u});
            }
            continue;
        }
        auto *definition = frame.definition;
        stack.pop_back();
        if (definition != &_kernel) {
            _reachable_callables.emplace_back(
                static_cast<const xir::CallableFunction *>(definition));
        }
    }
}

void DxilCodegenContext::declare_callable_functions() noexcept {
    for (auto index = size_t{0u}; index < _reachable_callables.size(); ++index) {
        auto *callable = _reachable_callables[index];
        luisa::vector<const xir::Argument *> arguments;
        for (auto *argument : callable->arguments()) {
            arguments.emplace_back(argument);
        }
        luisa::vector<luisa::dxil::TypeId> parameter_types;
        auto hidden = needs_discard_flag() ? 1u : 0u;
        parameter_types.reserve(arguments.size() + hidden);
        if (hidden) {
            parameter_types.emplace_back(_builder.make_pointer_type(_builder.make_int_type(32u), static_cast<luisa::dxil::AddressSpace>(0u)));
        }
        auto failed = false;
        for (auto *argument : arguments) {
            luisa::dxil::TypeId type{};
            switch (argument->derived_argument_tag()) {
                case xir::DerivedArgumentTag::VALUE:
                    type = _types.register_type(argument->type());
                    break;
                case xir::DerivedArgumentTag::REFERENCE: {
                    // A reference formal is the *word image* of its pointee in the
                    // caller's thread-local storage (address space 0). Passing the
                    // image (rather than a bare `i32*`) is what lets the callee GEP
                    // inside the object: DXIL rejects a GEP that leaves the object
                    // its base pointer provably designates. TGSM and resource
                    // references are inlined by the normalizer.
                    auto layout = DxilTypeLayout{};
                    auto diagnostic = luisa::string{};
                    if (!dxil_type_layout(argument->type(), DxilLayoutKind::Memory,
                                          layout, diagnostic)) {
                        add_error("codegen",
                                  luisa::format("outlined callable #{} has a reference "
                                                "parameter with an unaddressable pointee "
                                                "'{}': {}",
                                                index,
                                                argument->type() == nullptr ?
                                                    "<null>" :
                                                    argument->type()->description(),
                                                diagnostic));
                        failed = true;
                        break;
                    }
                    auto words = builder_byte_array_size(layout.size) / 4ull;
                    type = _builder.make_pointer_type(
                        _types.image_type(static_cast<uint32_t>(words)),
                        static_cast<luisa::dxil::AddressSpace>(0u));
                    break;
                }
                case xir::DerivedArgumentTag::RESOURCE:
                    add_error("codegen",
                              luisa::format("outlined callable #{} takes a resource "
                                            "argument; resource arguments must be "
                                            "specialized into their call sites before "
                                            "the native DXIL handoff",
                                            index));
                    failed = true;
                    break;
            }
            if (!type) {
                add_error("codegen",
                          luisa::format("outlined callable #{} has a parameter of type "
                                        "'{}', which has no DXIL function ABI: {}",
                                        index,
                                        argument->type() == nullptr ?
                                            "<null>" :
                                            argument->type()->description(),
                                        dxil_type_rejection_reason(argument->type())));
                failed = true;
            }
            parameter_types.emplace_back(type);
        }
        if (failed) { continue; }
        // A callable with a null `type()` returns void (the AST/XIR registry
        // represents `void` as the null type).
        luisa::dxil::TypeId return_type = _builder.make_void_type();
        if (auto *ret = callable->type()) {
            return_type = _types.register_type(ret);
            if (!return_type) {
                add_error("codegen",
                          luisa::format("outlined callable #{} returns '{}', which has "
                                        "no DXIL return ABI: {}",
                                        index, ret->description(),
                                        dxil_type_rejection_reason(ret)));
                continue;
            }
        }
        auto function_type = _builder.make_function_type(return_type, parameter_types);
        if (!function_type) {
            add_error("codegen",
                      luisa::format("failed to build the DXIL function type of "
                                    "outlined callable #{}",
                                    index));
            continue;
        }
        auto function_id = _builder.make_function(
            function_type, luisa::format("xir_callable{}", index),
            luisa::dxil::Linkage::Internal, hidden != 0u || (_raster && std::any_of(arguments.begin(), arguments.end(), [](auto arg) { return arg->is_reference(); })));
        if (!function_id) {
            add_error("codegen",
                      luisa::format("failed to declare outlined callable #{}", index));
            continue;
        }
        _function_ids.emplace(callable, function_id);
        for (auto argument_index = size_t{0u}; argument_index < arguments.size();
             ++argument_index) {
            auto *argument = arguments[argument_index];
            auto parameter = _builder.function_param(
                function_id, static_cast<uint32_t>(argument_index) + hidden);
            if (!parameter) {
                add_error("codegen",
                          luisa::format("failed to bind parameter {} of outlined "
                                        "callable #{}",
                                        argument_index, index));
                continue;
            }
            _values.emplace(argument, parameter);
            if (argument->derived_argument_tag() == xir::DerivedArgumentTag::REFERENCE) {
                auto *type = argument->type();
                auto layout = DxilTypeLayout{};
                auto diagnostic = luisa::string{};
                auto alignment = 4u;
                if (dxil_type_layout(type, DxilLayoutKind::Memory, layout, diagnostic)) {
                    alignment = std::max(layout.alignment, 4u);
                }
                auto words = builder_byte_array_size(layout.size) / 4ull;
                _addresses.emplace(argument, DxilAddress{
                                                 .kind = DxilAddress::Kind::Private,
                                                 .base = parameter,
                                                 .stride = 0u,
                                                 .constant_bytes = 0u,
                                                 .alignment = alignment,
                                                 .object_words = static_cast<uint32_t>(words),
                                                 .layout = DxilLayoutKind::Memory});
            }
        }
    }
}

}// namespace lc::dxil