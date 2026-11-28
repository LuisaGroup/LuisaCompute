#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

#include <luisa/core/basic_types.h>
#include <luisa/core/stl/hash.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include <dxil_builder/dxil_config.h>
#include <dxil_builder/dxil_types.h>

namespace luisa::dxil {

// ===========================================================================
// Struct layout annotations (hlsl::DxilStructAnnotation)
// ===========================================================================

struct StructFieldDesc {
    luisa::string name;
    TypeId type{};
    uint32_t offset_in_bytes{0u};
    CompType comp_type{CompType::Invalid};
    uint32_t rows{1u};
    uint32_t cols{1u};
    bool is_matrix{false};
    bool is_row_major{false};
    uint32_t matrix_stride_in_bytes{0u};
};

// ===========================================================================
// Resource declarations (hlsl::DxilCBuffer / DxilResource / DxilSampler)
// ===========================================================================

struct CBufferDesc {
    luisa::string name;
    TypeId struct_type{};
    uint32_t size_in_bytes{0u};
    uint32_t reg_slot{0u};
    uint32_t reg_space{0u};
    uint32_t range_size{1u};
};

struct SRVDesc {
    luisa::string name;
    ResourceKind kind{ResourceKind::Invalid};
    CompType comp_type{CompType::Invalid};
    // Structured/typed element type; TypeId{} for raw buffers and textures
    // whose element type is fully described by comp_type.
    TypeId struct_type_or_elem_type{};
    uint32_t struct_stride{0u};
    uint32_t reg_slot{0u};
    uint32_t reg_space{0u};
    uint32_t range_size{1u};
    uint32_t sample_count{0u};
};

struct UAVDesc {
    luisa::string name;
    ResourceKind kind{ResourceKind::Invalid};
    CompType comp_type{CompType::Invalid};
    TypeId struct_type_or_elem_type{};
    uint32_t struct_stride{0u};
    uint32_t reg_slot{0u};
    uint32_t reg_space{0u};
    uint32_t range_size{1u};
    bool is_globally_coherent{false};
    bool has_counter{false};
    bool is_rov{false};
    uint32_t sample_count{0u};
};

struct SamplerDesc {
    luisa::string name;
    SamplerKind kind{SamplerKind::Default};
    uint32_t reg_slot{0u};
    uint32_t reg_space{0u};
    uint32_t range_size{1u};
};

// Physical properties carried by a DXIL handle (hlsl::DxilResourceProperties,
// used by dx.op.annotateHandle on SM 6.6+).
struct ResourcePropertiesDesc {
    ResourceClass res_class{ResourceClass::Invalid};
    ResourceKind kind{ResourceKind::Invalid};
    CompType comp_type{CompType::Invalid};
    uint8_t comp_count{4u};
    uint32_t struct_stride{0u};
    bool is_uav_globally_coherent{false};
    bool is_uav_counter{false};
    bool is_uav_rov{false};
    SamplerKind sampler_kind{SamplerKind::Default};
};

// ===========================================================================
// Shader I/O signature elements (hlsl::DxilSignatureElement)
// ===========================================================================

struct SignatureElementDesc {
    luisa::string semantic_name;
    uint32_t semantic_index{0u};
    SemanticKind kind{SemanticKind::Arbitrary};
    CompType comp_type{CompType::F32};
    InterpolationMode interp_mode{InterpolationMode::Undefined};
    uint32_t rows{1u};
    uint32_t cols{4u};
    int32_t start_row{-1};
    int32_t start_col{-1};
    uint32_t stream{0u};// geometry shader output stream
};

// ===========================================================================
// Texture sampling arguments
// ===========================================================================

struct TextureSampleArgs {
    std::array<ValueId, 4u> coord{};
    std::array<ValueId, 3u> offset{};
    ValueId lod_or_bias{};// mip level or bias
    std::array<ValueId, 3u> ddx{};
    std::array<ValueId, 3u> ddy{};
    ValueId clamp{};      // LOD clamp (sample variants with clamp)
    ValueId compare_val{};// comparison value for SampleCmp* variants
};

// ===========================================================================
// Shader stage properties (hlsl::DxilFunctionProps)
// ===========================================================================

struct PixelShaderProps {
    bool early_depth_stencil{false};// `earlydepthstencil` attribute
};

struct GeometryShaderProps {
    InputPrimitive input_primitive{InputPrimitive::Undefined};
    uint32_t max_vertex_count{0u};
    uint32_t instance_count{1u};
    // One topology per output stream (streams 0..3)
    std::array<PrimitiveTopology, 4u> stream_primitive_topologies{
        PrimitiveTopology::Undefined, PrimitiveTopology::Undefined,
        PrimitiveTopology::Undefined, PrimitiveTopology::Undefined};
};

struct HullShaderProps {
    TessellatorDomain domain{TessellatorDomain::Undefined};
    TessellatorPartitioning partition{TessellatorPartitioning::Undefined};
    TessellatorOutputPrimitive output_primitive{TessellatorOutputPrimitive::Undefined};
    uint32_t input_control_points{0u};
    uint32_t output_control_points{0u};
    float max_tess_factor{0.0f};
};

struct DomainShaderProps {
    TessellatorDomain domain{TessellatorDomain::Undefined};
    uint32_t input_control_points{0u};
};

struct MeshShaderProps {
    uint32_t max_vertex_count{0u};
    uint32_t max_primitive_count{0u};
    MeshOutputTopology output_topology{MeshOutputTopology::Undefined};
    uint32_t payload_size_in_bytes{0u};
    luisa::uint3 num_threads{luisa::uint3::one()};// [numthreads(x, y, z)]
};

struct AmplificationShaderProps {
    uint32_t payload_size_in_bytes{0u};
    luisa::uint3 num_threads{luisa::uint3::one()};// [numthreads(x, y, z)]
};

struct RayTracingProps {
    RayTracingShaderKind kind{RayTracingShaderKind::ClosestHit};
    uint32_t payload_size{0u};  // 0 = inferred from the entry signature
    uint32_t attribute_size{0u};// intersection shaders only
};

// ===========================================================================
// DXR subobjects (hlsl::DxilSubobject)
// ===========================================================================

// Mirrors hlsl::DXIL::SubobjectKind.
enum class SubobjectKind : uint32_t {
    StateObjectConfig = 0u,
    GlobalRootSignature = 1u,
    LocalRootSignature = 2u,
    SubobjectToExportsAssociation = 8u,
    RaytracingShaderConfig = 9u,
    RaytracingPipelineConfig = 10u,
    HitGroup = 11u,
    RaytracingPipelineConfig1 = 12u,
};

// Mirrors hlsl::DXIL::StateObjectFlags.
enum class StateObjectFlags : uint32_t {
    AllowLocalDependenciesOnExternalDefinitions = 0x1u,
    AllowExternalDependenciesOnLocalDefinitions = 0x2u,
    AllowStateObjectAdditions = 0x4u,
};

// Mirrors hlsl::DXIL::RaytracingPipelineFlags.
enum class RaytracingPipelineFlags : uint32_t {
    None = 0x0u,
    SkipTriangles = 0x100u,
    SkipProceduralPrimitives = 0x200u,
    AllowOpacityMicromaps = 0x400u,
};

// Mirrors hlsl::DXIL::HitGroupType.
enum class HitGroupType : uint32_t {
    Triangle = 0x0u,
    ProceduralPrimitive = 0x1u,
};

[[nodiscard]] constexpr StateObjectFlags operator|(StateObjectFlags lhs, StateObjectFlags rhs) noexcept {
    return static_cast<StateObjectFlags>(static_cast<uint32_t>(lhs) | static_cast<uint32_t>(rhs));
}

constexpr StateObjectFlags &operator|=(StateObjectFlags &lhs, StateObjectFlags rhs) noexcept {
    return lhs = lhs | rhs;
}

[[nodiscard]] constexpr RaytracingPipelineFlags operator|(RaytracingPipelineFlags lhs, RaytracingPipelineFlags rhs) noexcept {
    return static_cast<RaytracingPipelineFlags>(static_cast<uint32_t>(lhs) | static_cast<uint32_t>(rhs));
}

constexpr RaytracingPipelineFlags &operator|=(RaytracingPipelineFlags &lhs, RaytracingPipelineFlags rhs) noexcept {
    return lhs = lhs | rhs;
}

// One DXR state subobject. `kind` selects which of the payload fields below are
// meaningful (a flat layout keeps the type trivially inspectable and copyable).
struct SubobjectDesc {
    luisa::string name;
    SubobjectKind kind{SubobjectKind::StateObjectConfig};

    // StateObjectConfig
    StateObjectFlags state_object_flags{static_cast<StateObjectFlags>(0u)};

    // GlobalRootSignature / LocalRootSignature: serialized root signature bytes
    luisa::vector<std::byte> root_signature;
    // Optional root signature text (pass-through for RDAT/debug info)
    luisa::string root_signature_text;

    // SubobjectToExportsAssociation
    luisa::string associated_subobject;
    luisa::vector<luisa::string> exports;

    // RaytracingShaderConfig
    uint32_t max_payload_size{0u};
    uint32_t max_attribute_size{0u};

    // RaytracingPipelineConfig / RaytracingPipelineConfig1
    uint32_t max_trace_recursion_depth{0u};
    RaytracingPipelineFlags pipeline_flags{RaytracingPipelineFlags::None};

    // HitGroup
    HitGroupType hit_group_type{HitGroupType::Triangle};
    luisa::string any_hit;
    luisa::string closest_hit;
    luisa::string intersection;
};

// ===========================================================================
// Root signatures (hlsl::DxilRootSignature)
// ===========================================================================

// Mirrors hlsl::DxilRootSignatureVersion.
enum class RootSignatureVersion : uint32_t {
    Version_1_0 = 1u,
    Version_1_1 = 2u,
};

// Mirrors hlsl::DxilRootSignatureFlags.
enum class RootSignatureFlags : uint32_t {
    None = 0x0u,
    AllowInputAssemblerInputLayout = 0x1u,
    DenyVertexShaderRootAccess = 0x2u,
    DenyHullShaderRootAccess = 0x4u,
    DenyDomainShaderRootAccess = 0x8u,
    DenyGeometryShaderRootAccess = 0x10u,
    DenyPixelShaderRootAccess = 0x20u,
    AllowStreamOutput = 0x40u,
    LocalRootSignature = 0x80u,
    DenyAmplificationShaderRootAccess = 0x100u,
    DenyMeshShaderRootAccess = 0x200u,
    CBVSRVUAVHeapDirectlyIndexed = 0x400u,
    SamplerHeapDirectlyIndexed = 0x800u,
    AllowLowTierReservedHwCbLimit = 0x80000000u,
};

[[nodiscard]] constexpr RootSignatureFlags operator|(RootSignatureFlags lhs, RootSignatureFlags rhs) noexcept {
    return static_cast<RootSignatureFlags>(static_cast<uint32_t>(lhs) | static_cast<uint32_t>(rhs));
}

[[nodiscard]] constexpr RootSignatureFlags operator&(RootSignatureFlags lhs, RootSignatureFlags rhs) noexcept {
    return static_cast<RootSignatureFlags>(static_cast<uint32_t>(lhs) & static_cast<uint32_t>(rhs));
}

constexpr RootSignatureFlags &operator|=(RootSignatureFlags &lhs, RootSignatureFlags rhs) noexcept {
    return lhs = lhs | rhs;
}

[[nodiscard]] constexpr bool has_flag(RootSignatureFlags value, RootSignatureFlags flag) noexcept {
    return (static_cast<uint32_t>(value) & static_cast<uint32_t>(flag)) != 0u;
}

// Mirrors hlsl::DxilShaderVisibility.
enum class ShaderVisibility : uint32_t {
    All = 0u,
    Vertex = 1u,
    Hull = 2u,
    Domain = 3u,
    Geometry = 4u,
    Pixel = 5u,
    Amplification = 6u,
    Mesh = 7u,
};

// Mirrors hlsl::DxilDescriptorRangeType.
enum class DescriptorRangeType : uint32_t {
    SRV = 0u,
    UAV = 1u,
    CBV = 2u,
    Sampler = 3u,
};

// Mirrors hlsl::DxilRootParameterType.
enum class RootParameterType : uint32_t {
    DescriptorTable = 0u,
    Constants32Bit = 1u,
    CBV = 2u,
    SRV = 3u,
    UAV = 4u,
};

// Mirrors hlsl::DxilDescriptorRangeFlags (root signature 1.1).
enum class DescriptorRangeFlags : uint32_t {
    None = 0x0u,
    DescriptorsVolatile = 0x1u,
    DataVolatile = 0x2u,
    DataStaticWhileSetAtExecute = 0x4u,
    DataStatic = 0x8u,
    DescriptorsStaticKeepingBufferBoundsChecks = 0x10000u,
};

// Mirrors hlsl::DxilFilter.
enum class Filter : uint32_t {
    MinMagMipPoint = 0x0u,
    MinMagPointMipLinear = 0x1u,
    MinPointMagLinearMipPoint = 0x4u,
    MinPointMagMipLinear = 0x5u,
    MinLinearMagMipPoint = 0x10u,
    MinLinearMagPointMipLinear = 0x11u,
    MinMagLinearMipPoint = 0x14u,
    MinMagMipLinear = 0x15u,
    Anisotropic = 0x55u,
    ComparisonMinMagMipPoint = 0x80u,
    ComparisonMinMagPointMipLinear = 0x81u,
    ComparisonMinPointMagLinearMipPoint = 0x84u,
    ComparisonMinPointMagMipLinear = 0x85u,
    ComparisonMinLinearMagMipPoint = 0x90u,
    ComparisonMinLinearMagPointMipLinear = 0x91u,
    ComparisonMinMagLinearMipPoint = 0x94u,
    ComparisonMinMagMipLinear = 0x95u,
    ComparisonAnisotropic = 0xd5u,
    MinimumMinMagMipPoint = 0x100u,
    MinimumMinMagPointMipLinear = 0x101u,
    MinimumMinPointMagLinearMipPoint = 0x104u,
    MinimumMinPointMagMipLinear = 0x105u,
    MinimumMinLinearMagMipPoint = 0x110u,
    MinimumMinLinearMagPointMipLinear = 0x111u,
    MinimumMinMagLinearMipPoint = 0x114u,
    MinimumMinMagMipLinear = 0x115u,
    MinimumAnisotropic = 0x155u,
    MaximumMinMagMipPoint = 0x180u,
    MaximumMinMagPointMipLinear = 0x181u,
    MaximumMinPointMagLinearMipPoint = 0x184u,
    MaximumMinPointMagMipLinear = 0x185u,
    MaximumMinLinearMagMipPoint = 0x190u,
    MaximumMinLinearMagPointMipLinear = 0x191u,
    MaximumMinMagLinearMipPoint = 0x194u,
    MaximumMinMagMipLinear = 0x195u,
    MaximumAnisotropic = 0x1d5u,
};

// Mirrors hlsl::DxilTextureAddressMode.
enum class TextureAddressMode : uint32_t {
    Wrap = 1u,
    Mirror = 2u,
    Clamp = 3u,
    Border = 4u,
    MirrorOnce = 5u,
};

// Mirrors hlsl::DxilComparisonFunc.
enum class ComparisonFunc : uint32_t {
    None = 0u,
    Never = 1u,
    Less = 2u,
    Equal = 3u,
    LessEqual = 4u,
    Greater = 5u,
    NotEqual = 6u,
    GreaterEqual = 7u,
    Always = 8u,
};

// Mirrors hlsl::DxilStaticBorderColor.
enum class StaticBorderColor : uint32_t {
    TransparentBlack = 0u,
    OpaqueBlack = 1u,
    OpaqueWhite = 2u,
    OpaqueBlackUint = 3u,
    OpaqueWhiteUint = 4u,
};

// One descriptor range of a descriptor table (hlsl::DxilDescriptorRange1).
struct DescriptorRange {
    DescriptorRangeType range_type{DescriptorRangeType::SRV};
    uint32_t num_descriptors{1u};// 0xFFFFFFFFu = unbounded
    uint32_t base_shader_register{0u};
    uint32_t register_space{0u};
    uint32_t offset_in_descriptors_from_table_start{0u};// 0xFFFFFFFFu = append
    DescriptorRangeFlags flags{DescriptorRangeFlags::None};
};

// One root parameter (hlsl::DxilRootParameter1). The payload fields used depend
// on `parameter_type`; the static factory helpers below fill them correctly.
struct RootParameterDesc {
    RootParameterType parameter_type{RootParameterType::DescriptorTable};
    ShaderVisibility visibility{ShaderVisibility::All};

    // DescriptorTable
    luisa::vector<DescriptorRange> ranges;

    // Constants32Bit
    uint32_t num_32bit_values{0u};

    // CBV / SRV / UAV root descriptors
    uint32_t shader_register{0u};
    uint32_t register_space{0u};

    [[nodiscard]] static RootParameterDesc root_constants(uint32_t shader_register,
                                                          uint32_t register_space,
                                                          uint32_t num_32bit_values,
                                                          ShaderVisibility visibility = ShaderVisibility::All) noexcept {
        RootParameterDesc desc;
        desc.parameter_type = RootParameterType::Constants32Bit;
        desc.visibility = visibility;
        desc.shader_register = shader_register;
        desc.register_space = register_space;
        desc.num_32bit_values = num_32bit_values;
        return desc;
    }

    [[nodiscard]] static RootParameterDesc root_cbv(uint32_t shader_register,
                                                    uint32_t register_space = 0u,
                                                    ShaderVisibility visibility = ShaderVisibility::All) noexcept {
        RootParameterDesc desc;
        desc.parameter_type = RootParameterType::CBV;
        desc.visibility = visibility;
        desc.shader_register = shader_register;
        desc.register_space = register_space;
        return desc;
    }

    [[nodiscard]] static RootParameterDesc root_srv(uint32_t shader_register,
                                                    uint32_t register_space = 0u,
                                                    ShaderVisibility visibility = ShaderVisibility::All) noexcept {
        RootParameterDesc desc;
        desc.parameter_type = RootParameterType::SRV;
        desc.visibility = visibility;
        desc.shader_register = shader_register;
        desc.register_space = register_space;
        return desc;
    }

    [[nodiscard]] static RootParameterDesc root_uav(uint32_t shader_register,
                                                    uint32_t register_space = 0u,
                                                    ShaderVisibility visibility = ShaderVisibility::All) noexcept {
        RootParameterDesc desc;
        desc.parameter_type = RootParameterType::UAV;
        desc.visibility = visibility;
        desc.shader_register = shader_register;
        desc.register_space = register_space;
        return desc;
    }

    [[nodiscard]] static RootParameterDesc descriptor_table(luisa::vector<DescriptorRange> ranges,
                                                            ShaderVisibility visibility = ShaderVisibility::All) noexcept {
        RootParameterDesc desc;
        desc.parameter_type = RootParameterType::DescriptorTable;
        desc.visibility = visibility;
        desc.ranges = std::move(ranges);
        return desc;
    }
};

// One static sampler (hlsl::DxilStaticSamplerDesc).
struct StaticSamplerDesc {
    Filter filter{Filter::Anisotropic};
    TextureAddressMode address_u{TextureAddressMode::Clamp};
    TextureAddressMode address_v{TextureAddressMode::Clamp};
    TextureAddressMode address_w{TextureAddressMode::Clamp};
    float mip_lod_bias{0.0f};
    uint32_t max_anisotropy{16u};
    ComparisonFunc comparison_func{ComparisonFunc::Never};
    StaticBorderColor border_color{StaticBorderColor::TransparentBlack};
    float min_lod{0.0f};
    float max_lod{3.402823466e+38f};
    uint32_t shader_register{0u};
    uint32_t register_space{0u};
    ShaderVisibility visibility{ShaderVisibility::All};
};

// A whole root signature (hlsl::DxilVersionedRootSignatureDesc).
struct RootSignatureDesc {
    RootSignatureVersion version{RootSignatureVersion::Version_1_1};
    luisa::vector<RootParameterDesc> parameters;
    luisa::vector<StaticSamplerDesc> static_samplers;
    RootSignatureFlags flags{RootSignatureFlags::AllowInputAssemblerInputLayout};

    [[nodiscard]] bool is_valid() const noexcept {
        if (version != RootSignatureVersion::Version_1_0 &&
            version != RootSignatureVersion::Version_1_1) {
            return false;
        }
        for (auto i = 0u; i < parameters.size(); i++) {
            const auto &param = parameters[i];
            switch (param.parameter_type) {
                case RootParameterType::DescriptorTable:
                    if (param.ranges.empty()) { return false; }
                    break;
                case RootParameterType::Constants32Bit:
                    if (param.num_32bit_values == 0u) { return false; }
                    break;
                case RootParameterType::CBV:
                case RootParameterType::SRV:
                case RootParameterType::UAV: break;
                default: return false;
            }
        }
        return true;
    }
};

}// namespace luisa::dxil
