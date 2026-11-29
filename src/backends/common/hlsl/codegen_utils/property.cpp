// Bindless Resources & Register Management

#include "../hlsl_codegen.h"
#include "../shader_property.h"
#include "../register_indexer.h"
#include "../codegen_stack_data.h"
#include <algorithm>
#include <limits>

// Forward declarations for types used in this file
namespace luisa::compute {
class Type;
}// namespace luisa::compute

namespace lc::hlsl {
struct CodegenResult;
struct RegisterIndexer;
class CodegenStackData;
// `Property` and `ShaderVariableType` are aliases of the target-neutral
// `lc::shader_abi` definitions, so they can no longer be forward-declared here.
}// namespace lc::hlsl

namespace lc::hlsl {

// Generate bindless resource bindings
void CodegenUtility::GenerateBindless(
    CodegenResult::Properties &properties,
    vstd::StringBuilder &str,
    bool isSpirV,
    uint &bind_count) {
    uint table_idx = isSpirV ? 2 : 1;
    auto add_prop = [&](ShaderVariableType svt) {
        properties.emplace_back(
            Property{
                svt,
                table_idx,
                0u, std::numeric_limits<uint>::max()});
    };

    if (opt->useBufferBindless) {
        if (opt->noRegister) {
            str << "ByteAddressBuffer bdls[];\n";
        } else {
            str << "ByteAddressBuffer bdls[]:register(t0,space"sv << vstd::to_string(table_idx) << ");\n"sv;
        }
        add_prop(ShaderVariableType::SRVBufferHeap);
        table_idx++;
        bind_count += 1;
    }
    if (opt->useTex2DBindless) {
        if (opt->noRegister) {
            str << "Texture2D<float4> _BindlessTex[];\n";
        } else {
            str << "Texture2D<float4> _BindlessTex[]:register(t0,space"sv << vstd::to_string(table_idx) << ");"sv;
        }
        add_prop(ShaderVariableType::SRVTextureHeap);
        table_idx++;
        str << CodegenUtility::ReadInternalHLSLFile("tex2d_bindless");
        bind_count += 1;
    }
    if (opt->useTex3DBindless) {
        if (opt->noRegister) {
            str << "Texture3D<float4> _BindlessTex3D[];\n"sv;
        } else {
            str << "Texture3D<float4> _BindlessTex3D[]:register(t0,space"sv << vstd::to_string(table_idx) << ");"sv;
        }
        add_prop(ShaderVariableType::SRVTextureHeap);
        table_idx++;
        str << CodegenUtility::ReadInternalHLSLFile("tex3d_bindless");
        bind_count += 1;
    }
}

// Preprocess properties before codegen
void CodegenUtility::PreprocessCodegenProperties(
    CodegenResult::Properties &properties,
    vstd::StringBuilder &varData,
    RegisterIndexer &registerCount,
    bool cbufferNonEmpty, bool isRaster, bool isSpirv, uint &bind_count) {
    // 1,0,0
    registerCount.init();
    if (isSpirv) {
        properties.emplace_back(
            Property{
                ShaderVariableType::ConstantValue,
                0,
                0,
                1});
    } else {
        if (!isRaster) {
            properties.emplace_back(
                Property{
                    ShaderVariableType::ConstantValue,
                    4,
                    0,
                    1});
        }
    }
    properties.emplace_back(
        Property{
            ShaderVariableType::SamplerHeap,
            1u,
            0u,
            16u});
    if (cbufferNonEmpty) {
        registerCount.get(2)++;
        properties.emplace_back(
            Property{
                ShaderVariableType::StructuredBuffer,
                0,
                0u,
                1});
        bind_count += 2;
    }
    GenerateBindless(properties, varData, isSpirv, bind_count);
}

namespace detail {
[[nodiscard]] static auto can_accum_grad(const Type *t) noexcept {
    auto tt = t->tag();
    if (tt == Type::Tag::FLOAT16 ||
        tt == Type::Tag::FLOAT32 ||
        tt == Type::Tag::FLOAT64 ||
        tt == Type::Tag::STRUCTURE) {
        return true;
    }
    if (tt == Type::Tag::ARRAY ||
        tt == Type::Tag::VECTOR ||
        tt == Type::Tag::MATRIX) {
        return can_accum_grad(t->element());
    }
    return false;
}
}// namespace detail

// Postprocess final result
void CodegenUtility::PostprocessCodegenProperties(vstd::StringBuilder &finalResult, bool use_autodiff) {
    if (!opt->customStruct.empty()) {
        auto declStruct = [&](auto &&v) {
            finalResult << "struct " << v->GetStructName() << "{\n"
                        << v->GetStructDesc() << "};\n";
            // accum grad while using autodiff
            if (use_autodiff) {
                auto accum_grad = [&s = finalResult](luisa::string_view access, const Type *t) noexcept {
                    if (t->is_structure() || t->is_array()) {
                        s << luisa::format("_accum_grad_{:016X}(x_grad{}, dx{});\n", t->hash(), access, access);
                    } else {
                        s << luisa::format("_accum_grad(x_grad{}, dx{});\n", access, access);
                    }
                };
                if (auto t = v->GetType(); t->is_structure() || t->is_array()) {
                    auto vk_ref = opt->isSpirv ? "[[vk::ext_reference]] "sv : ""sv;
                    finalResult << luisa::format("void _accum_grad_{:016X}({}inout {} x_grad, {} dx){{\n",
                                                 t->hash(), vk_ref, v->GetStructName(), v->GetStructName());
                    if (t->is_structure()) {
                        for (auto i = 0u; i < t->members().size(); i++) {
                            if (auto m = t->members()[i]; detail::can_accum_grad(m)) {
                                if (auto packed = GetPackedStructMember(t, i)) {
                                    vstd::StringBuilder memberType;
                                    GetTypeName(*m, memberType, Usage::NONE, true);
                                    auto suffix = packed_kind_suffix(packed->kind);
                                    finalResult << luisa::format(
                                        "{0} _g{1}=_lc_pack_get_{2}(x_grad.v{3},{4});"
                                        "_accum_grad(_g{1},_lc_pack_get_{2}(dx.v{3},{4}));"
                                        "x_grad.v{3}=_lc_pack_set_{2}(x_grad.v{3},{4},_g{1});\n",
                                        memberType.view(), i, suffix, packed->word_index, packed->byte_offset);
                                } else {
                                    accum_grad(luisa::format(".v{}", i), m);
                                }
                            }
                        }
                    } else if (detail::can_accum_grad(t->element())) {
                        finalResult << luisa::format("for(uint i=0;i<{};++i){{", t->dimension());
                        accum_grad(luisa::format(".v[i]"), t->element());
                        finalResult << "}\n";
                    }
                    finalResult << "}\n";
                }
            }
        };
        for (auto v : opt->customStructVector) {
            declStruct(v);
        }
        for (auto v : opt->customStructVectorAliased) {
            declStruct(v);
        }
    }
    vstd::vector<SharedVar> ordered_shared;
    ordered_shared.reserve(opt->sharedVariable.size());
    for (auto &&kv : opt->sharedVariable) {
        ordered_shared.emplace_back(kv);
    }
    std::sort(ordered_shared.begin(), ordered_shared.end(), [](SharedVar const &lhs, SharedVar const &rhs) noexcept {
        if (lhs.func.hash() != rhs.func.hash()) {
            return lhs.func.hash() < rhs.func.hash();
        }
        return lhs.var.uid() < rhs.var.uid();
    });
    for (auto &&kv : ordered_shared) {
        finalResult << "groupshared "sv;
        GetTypeName(*kv.var.type()->element(), finalResult, Usage::READ, false);
        finalResult << ' ';
        GetVariableName(kv.func, kv.var, finalResult);
        finalResult << '[';
        vstd::to_string(kv.var.type()->dimension(), finalResult);
        finalResult << "];\n"sv;
    }
}

// Add debug printer for struct types
uint CodegenUtility::AddPrinter(vstd::string_view name, luisa::compute::Type const *structType) {
    auto z = opt->printer.size();
    opt->printer.emplace_back(name, structType);
    return z;
}

// Generate property bindings
void CodegenUtility::CodegenProperties(
    CodegenResult::Properties &properties,
    vstd::StringBuilder &varData,
    Function kernel,
    uint offset,
    RegisterIndexer &registerCount,
    uint &bind_count) {
    enum class RegisterType : uint8_t {
        CBV,
        UAV,
        SRV
    };
    auto Writable = [&](Variable const &v) {
        return (static_cast<uint>(kernel.variable_usage(v.uid())) & static_cast<uint>(Usage::WRITE)) != 0;
    };
    auto args = kernel.arguments();
    auto globally_coherent_iter = opt->globallyCoherentBuffers.find(kernel.builder());
    for (auto &&i : vstd::ptr_range(args.data() + offset, args.size() - offset)) {
        auto usage = kernel.variable_usage(i.uid());
        auto usage_bits = luisa::to_underlying(usage);
        auto reads = (usage_bits & luisa::to_underlying(Usage::READ)) != 0u ||
                     usage == Usage::NONE;
        auto writes = (usage_bits & luisa::to_underlying(Usage::WRITE)) != 0u;
        auto split_texture_views =
            opt->isSpirv && i.type()->is_texture() && reads && writes;
        auto print = [&](ShaderVariableType property_type) {
            auto declaration_usage = split_texture_views ?
                                         (property_type == ShaderVariableType::UAVTextureHeap ?
                                              Usage::WRITE :
                                              Usage::READ) :
                                         usage;
            if (i.type()->is_buffer() || i.type()->is_texture()) {
                bool use_globallycoherent = false;
                auto attris = i.type()->member_attributes();
                if (!attris.empty()) {
                    for (auto &a : attris) {
                        if ((to_underlying(declaration_usage) & to_underlying(Usage::WRITE)) != 0) {
                            if (a.key == "cache"sv) {
                                if (a.value == "coherent"sv) {
                                    use_globallycoherent = true;
                                }
                            }
                        }
                    }
                }
                use_globallycoherent |=
                    (globally_coherent_iter &&
                     globally_coherent_iter.value().contains(i.uid()));

                if (use_globallycoherent &&
                    (luisa::to_underlying(declaration_usage) &
                     luisa::to_underlying(Usage::WRITE)) != 0u) {
                    varData << "globallycoherent "sv;
                }
            }
            GetTypeName(*i.type(), varData, declaration_usage);
            varData << ' ';
            GetVariableName(kernel, i, varData);
            if (split_texture_views &&
                property_type == ShaderVariableType::UAVTextureHeap) {
                varData << "_rw"sv;
            }
        };
        auto printInstBuffer = [&]<bool writable>() {
            if (opt->fallback_rtx) {
                // The fallback instance buffer is a stream of uint4, one 8-uint4
                // record per instance (fallback_rtx_layout.h): the traversal and
                // the instance accessors of fallback_rtx_header.bytes read it
                // directly, so no `_MeshInst` struct is involved.
                if constexpr (writable)
                    varData << "RWStructuredBuffer<uint4> "sv;
                else
                    varData << "StructuredBuffer<uint4> "sv;
            } else {
                if constexpr (writable)
                    varData << "RWStructuredBuffer<_MeshInst> "sv;
                else
                    varData << "StructuredBuffer<_MeshInst> "sv;
            }
            GetVariableName(kernel, i, varData);
            varData << "Inst"sv;
        };
        auto genArg = [&]<RegisterType regisT, bool rtBuffer = false, bool writable = false>(ShaderVariableType sT, char v) {
            auto &&r = registerCount.get((uint8_t)regisT);
            Property prop = {
                .type = sT,
                .space_index = 0,
                .register_index = r,
                .array_size = 1};
            if constexpr (rtBuffer) {
                printInstBuffer.operator()<writable>();
                properties.emplace_back(prop);
            } else {
                print(sT);
                properties.emplace_back(prop);
            }
            if (!opt->noRegister) {
                varData << ":register("sv << v;
                vstd::to_string(r, varData);
                varData << ");\n"sv;
            } else {
                varData << ";\n"sv;
            }
            r++;
            switch (sT) {
                case ShaderVariableType::ConstantBuffer:
                case ShaderVariableType::StructuredBuffer:
                case ShaderVariableType::RWStructuredBuffer:
                case ShaderVariableType::SPIRVAccelInstance:
                case ShaderVariableType::SPIRVAccelInstanceRW:
                case ShaderVariableType::ConstantValue:
                case ShaderVariableType::SamplerHeap:
                    bind_count += 2;
                    break;
                case ShaderVariableType::SRVTextureHeap:
                case ShaderVariableType::UAVTextureHeap:
                case ShaderVariableType::SRVBufferHeap:
                case ShaderVariableType::UAVBufferHeap:
                case ShaderVariableType::CBVBufferHeap:
                case ShaderVariableType::SPIRVAccel:
                    bind_count += 1;
                    break;
                default: break;
            }
        };
        // Software ray tracing: the `accel` argument also carries the absolute
        // uint4 offset of its tree's region inside the acceleration buffer, as a
        // single 32-bit root constant (`SetComputeRoot32BitConstants` on DX, the
        // push-constant block on the SPIR-V route).  The value is *not* a
        // property of the shader: the fallback storage grows by reallocating, so
        // the command encoder resolves it from `FallbackRtxDevice::binding()`
        // every time it writes the argument's descriptors.
        auto printFallbackAccelBase = [&]() {
            auto r = registerCount.get((uint8_t)RegisterType::CBV);
            properties.emplace_back(
                Property{
                    .type = ShaderVariableType::ConstantValue,
                    .space_index = opt->isSpirv ? 0u : 1u,
                    .register_index = opt->isSpirv ? 0u : r,
                    .array_size = 1u});
            if (!opt->isSpirv) {
                // The SPIR-V route carries the region base inside the
                // push-constant block it already declares (entry_points.cpp
                // appends `uint <argname>Base;` per fallback `accel` argument,
                // at the offset the command encoder writes them to: 32 + 4 * i,
                // see stream.cpp), so only the DX route needs a buffer of its
                // own here - written as root constants.  Either way the
                // `ConstantValue` property above is the marker that tells the
                // encoder the block holds one more 32-bit word for this
                // argument.
                if (opt->noRegister) {
                    varData << "cbuffer _LCFallbackAccelBase{uint "sv;
                } else {
                    varData << "cbuffer _LCFallbackAccelBase:register(b"sv;
                    vstd::to_string(r, varData);
                    varData << "){uint "sv;
                }
                GetVariableName(kernel, i, varData);
                varData << "Base;};\n"sv;
                r++;
            }
            bind_count += 2;
        };
        switch (i.type()->tag()) {
            case Type::Tag::TEXTURE:
                if (split_texture_views) {
                    // Vulkan uses distinct sampled and storage descriptors for
                    // a texture that is both read and written. Keep them
                    // adjacent and in runtime-consumption order.
                    genArg.operator()<RegisterType::SRV>(
                        ShaderVariableType::SRVTextureHeap, 't');
                    genArg.operator()<RegisterType::UAV>(
                        ShaderVariableType::UAVTextureHeap, 'u');
                } else if (writes) {
                    genArg.operator()<RegisterType::UAV>(ShaderVariableType::UAVTextureHeap, 'u');
                } else {
                    genArg.operator()<RegisterType::SRV>(ShaderVariableType::SRVTextureHeap, 't');
                }
                break;
            case Type::Tag::BUFFER: {
                if (Writable(i)) {
                    genArg.operator()<RegisterType::UAV>(ShaderVariableType::RWStructuredBuffer, 'u');
                } else {
                    genArg.operator()<RegisterType::SRV>(ShaderVariableType::StructuredBuffer, 't');
                }
            } break;
            case Type::Tag::BINDLESS_ARRAY:
                genArg.operator()<RegisterType::SRV>(ShaderVariableType::StructuredBuffer, 't');
                break;
            case Type::Tag::ACCEL: {
                if (opt->fallback_rtx) {
                    // Software ray tracing.  The two views of
                    // fallback_rtx_layout.h go into the two registers the native
                    // argument already owns, plus the heap slot of the tree's own
                    // region:
                    //
                    //   accel            StructuredBuffer<uint> (the TLAS'
                    //                    bindless heap - the slot table of its
                    //                    `BindlessArray`; a traversal resolves
                    //                    every region of the tree through it and
                    //                    indexes each region relatively)
                    //   <argname>Inst    StructuredBuffer<uint4> /
                    //                    RWStructuredBuffer<uint4> (the instance
                    //                    buffer, element 0 = the tree's first
                    //                    record)
                    //   <argname>Base    uint (the heap slot of the tree's own
                    //                    region, `heap_tlas_slot`)
                    //
                    // A heap entry is a view that starts at the region it names,
                    // so a TLAS may reference a BLAS laid out before it without
                    // indexing a descriptor backwards - the reason the old ABI
                    // had to bind the whole acceleration buffer at offset 0 and
                    // carry an absolute region offset (fallback_rtx_header.bytes).
                    if (reads && writes) {
                        LUISA_ERROR(
                            "The fallback ray tracing "
                            "(DeviceConfigExt::use_fallback_rtx()) cannot bind an "
                            "`accel` argument that is both traced and written: "
                            "the ABI has one acceleration view and one instance "
                            "view per argument, and a written argument binds only "
                            "the latter.  Split the shader into a tracing kernel "
                            "and an update kernel.");
                    }
                    if (writes) {
                        genArg.operator()<RegisterType::UAV, true, true>(
                            ShaderVariableType::RWStructuredBuffer, 'u');
                    } else {
                        genArg.operator()<RegisterType::SRV>(
                            ShaderVariableType::StructuredBuffer, 't');
                        genArg.operator()<RegisterType::SRV, true>(
                            ShaderVariableType::StructuredBuffer, 't');
                    }
                    printFallbackAccelBase();
                    break;
                }
                if (!opt->isSpirv) {
                    // Keep the established DXIL ABI: its command encoder
                    // currently binds either the traversal resource plus the
                    // instance buffer, or only the writable instance buffer.
                    // The dual-role contract below is Vulkan/SPIR-V-specific.
                    if (Writable(i)) {
                        genArg.operator()<RegisterType::UAV, true, true>(
                            ShaderVariableType::RWStructuredBuffer, 'u');
                    } else {
                        genArg.operator()<RegisterType::SRV>(
                            ShaderVariableType::StructuredBuffer, 't');
                        genArg.operator()<RegisterType::SRV, true>(
                            ShaderVariableType::StructuredBuffer, 't');
                    }
                    break;
                }
                if (reads) {
                    genArg.operator()<RegisterType::SRV>(
                        ShaderVariableType::SPIRVAccel, 't');
                }
                if (writes) {
                    genArg.operator()<RegisterType::UAV, true, true>(
                        ShaderVariableType::SPIRVAccelInstanceRW, 'u');
                } else {
                    genArg.operator()<RegisterType::SRV, true>(
                        ShaderVariableType::SPIRVAccelInstance, 't');
                }
                break;
            }
            case Type::Tag::CUSTOM: {
                if (i.type()->description() == "LC_IndirectDispatchBuffer"sv) {
                    genArg.operator()<RegisterType::UAV>(ShaderVariableType::RWStructuredBuffer, 'u');
                }
            } break;
            default: break;
        }
    }
    if (kernel.requires_printing()) {
        auto &&r = registerCount.get((uint8_t)RegisterType::UAV);
        {
            Property prop = {
                .type = ShaderVariableType::RWStructuredBuffer,
                .space_index = 0,
                .register_index = r,
                .array_size = 1};
            properties.emplace_back(prop);
            if (opt->noRegister) {
                varData << "RWStructuredBuffer<uint> _printCounter;\n";
            } else {
                varData << "RWStructuredBuffer<uint> _printCounter:register(u"sv;
            }
            vstd::to_string(r, varData);
            varData << ");\n"sv;
            r += 1;
        }
        {
            Property prop = {
                .type = ShaderVariableType::RWStructuredBuffer,
                .space_index = 0,
                .register_index = r,
                .array_size = 1};
            properties.emplace_back(prop);
            if (opt->noRegister) {
                varData << "RWByteAddressBuffer _printBuffer;\n";
            } else {
                varData << "RWByteAddressBuffer _printBuffer:register(u"sv;
            }
            vstd::to_string(r, varData);
            varData << ");\n"sv;
            r += 1;
        }
        bind_count += 4;
    }
}

}// namespace lc::hlsl
