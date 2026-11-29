#pragma once
#include <luisa/core/basic_traits.h>

// Target-neutral shader binding metadata.
//
// `ShaderVariableType`/`Property` describe how one shader argument is bound by
// the *device ABI* (a root-signature table on DirectX, a descriptor set/binding
// on Vulkan) and how the shader sees it.  Nothing in here is specific to any
// code generator or to HLSL: the legacy HLSL codegen, the native SPIR-V code
// generators and the native DX root-signature layout all share these
// definitions, so this module must stay free of `lc::hlsl` and of DXC.
namespace lc::shader_abi {
using namespace luisa;
enum class ShaderVariableType : uint8_t {
    ConstantBuffer,    // e.g. cbuffer MyConstantBuffer : register(b0)
    SRVTextureHeap,    // e.g. Texture2D<float4> textures[] : register(t0, space1)
    UAVTextureHeap,    // e.g. RWTexture2D<float4> textures[] : register(u0, space1)
    SRVBufferHeap,     // e.g. StructuredBuffer<MyStruct> buffers[] : register(t0, space1)
    UAVBufferHeap,     // e.g. RWStructuredBuffer<MyStruct> buffers[] : register(u0, space1)
    CBVBufferHeap,     // e.g. ConstantBuffer<MyStruct> cbuffers[] : register(b0, space1)
    SamplerHeap,       // e.g. SamplerState samplers[16] : register(s0)
    StructuredBuffer,  // e.g. StructuredBuffer<MyStruct> : register(t0)
    RWStructuredBuffer,// e.g. RWStructuredBuffer<MyStruct> : register(u0)
    ConstantValue,     // e.g. uint value : register(b0)
    // spirv-only
    SPIRVAccel,                 // acceleration-structure descriptor
    SPIRVAccelInstance,         // read-only acceleration-structure instance buffer
    SPIRVAccelInstanceRW,       // writable acceleration-structure instance buffer
    SPIRVBindlessBufferMetadata,// per-slot descriptor bias and logical size
    SPIRVIndirectDispatch       // GPU-authored logical dispatch metadata
};
struct Property {
    ShaderVariableType type;
    uint space_index;
    uint register_index;
    uint array_size;
};
}// namespace lc::shader_abi