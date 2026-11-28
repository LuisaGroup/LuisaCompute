#pragma once

#include <compare>
#include <cstdint>

#include <luisa/core/basic_types.h>
#include <luisa/core/stl/hash.h>

namespace luisa::dxil {

// ===========================================================================
// Opaque hashable handles
// ===========================================================================
//
// Dense index handles into the builder-owned tables; the internal IR pointers
// never leak into the public API. They are trivially copyable, comparable and
// hashable through luisa::hash<T> (via the v.hash() detection in
// <luisa/core/stl/hash.h>) as well as vstd::HashMap (memcmp on trivially
// copyable types).

struct TypeId {
    uint32_t id{0u};
    [[nodiscard]] constexpr explicit operator bool() const noexcept { return id != 0u; }
    [[nodiscard]] uint64_t hash() const noexcept { return luisa::hash_value(id); }
    [[nodiscard]] constexpr auto operator<=>(const TypeId &) const noexcept = default;
};

struct ValueId {
    uint32_t id{0u};
    [[nodiscard]] constexpr explicit operator bool() const noexcept { return id != 0u; }
    [[nodiscard]] uint64_t hash() const noexcept { return luisa::hash_value(id); }
    [[nodiscard]] constexpr auto operator<=>(const ValueId &) const noexcept = default;
};

struct FunctionId {
    uint32_t id{0u};
    [[nodiscard]] constexpr explicit operator bool() const noexcept { return id != 0u; }
    [[nodiscard]] uint64_t hash() const noexcept { return luisa::hash_value(id); }
    [[nodiscard]] constexpr auto operator<=>(const FunctionId &) const noexcept = default;
};

struct BlockId {
    uint32_t id{0u};
    [[nodiscard]] constexpr explicit operator bool() const noexcept { return id != 0u; }
    [[nodiscard]] uint64_t hash() const noexcept { return luisa::hash_value(id); }
    [[nodiscard]] constexpr auto operator<=>(const BlockId &) const noexcept = default;
};

struct ResourceId {
    uint32_t id{0u};
    [[nodiscard]] constexpr explicit operator bool() const noexcept { return id != 0u; }
    [[nodiscard]] uint64_t hash() const noexcept { return luisa::hash_value(id); }
    [[nodiscard]] constexpr auto operator<=>(const ResourceId &) const noexcept = default;
};

// ===========================================================================
// Shader kinds and shader models
// ===========================================================================

// Mirrors hlsl::DXIL::ShaderKind (which must match D3D11_SHADER_VERSION_TYPE).
// The ray tracing kinds (values 7..12) are modeled by RayTracingShaderKind; the
// values here are kept identical to hlsl::DXIL::ShaderKind so that conversions
// in the implementation are plain static_casts.
enum class ShaderKind : uint32_t {
    Pixel = 0u,
    Vertex = 1u,
    Geometry = 2u,
    Hull = 3u,
    Domain = 4u,
    Compute = 5u,
    Library = 6u,
    Mesh = 13u,
    Amplification = 14u,
    Node = 15u,
    Invalid = 16u,
};

// Mirrors hlsl::DXIL::ShaderKind values 7..12.
enum class RayTracingShaderKind : uint32_t {
    RayGeneration = 7u,
    Intersection = 8u,
    AnyHit = 9u,
    ClosestHit = 10u,
    Miss = 11u,
    Callable = 12u,
    Invalid = 16u,
};

// A DXIL shader target (e.g. cs_6_0, ps_6_5, lib_6_3, ms_6_5).
struct ShaderModel {

    // Highest shader model recognized by the vendored DXIL validator.
    static constexpr uint32_t kHighestMajor = 6u;
    static constexpr uint32_t kHighestMinor = 11u;

    ShaderKind kind{ShaderKind::Invalid};
    uint32_t major{0u};
    uint32_t minor{0u};

    [[nodiscard]] constexpr bool is_valid() const noexcept {
        if (kind == ShaderKind::Invalid) { return false; }
        if (major < 6u) { return false; }
        return major > kHighestMajor || (minor <= kHighestMinor);
    }

    [[nodiscard]] constexpr bool is_library() const noexcept { return kind == ShaderKind::Library; }
    [[nodiscard]] constexpr bool is_compute() const noexcept { return kind == ShaderKind::Compute; }
    [[nodiscard]] constexpr bool is_mesh() const noexcept { return kind == ShaderKind::Mesh; }
    [[nodiscard]] constexpr bool is_amplification() const noexcept { return kind == ShaderKind::Amplification; }
    [[nodiscard]] constexpr bool is_node() const noexcept { return kind == ShaderKind::Node; }

    // Pixel/Vertex/Geometry/Hull/Domain/Mesh/Amplification (as in
    // hlsl::DxilFunctionProps::IsGraphics).
    [[nodiscard]] constexpr bool is_graphics() const noexcept {
        return kind == ShaderKind::Pixel || kind == ShaderKind::Vertex ||
               kind == ShaderKind::Geometry || kind == ShaderKind::Hull ||
               kind == ShaderKind::Domain || kind == ShaderKind::Mesh ||
               kind == ShaderKind::Amplification;
    }

    // library shaders may carry ray tracing entry points
    [[nodiscard]] constexpr bool is_ray_tracing() const noexcept { return is_library(); }

    [[nodiscard]] constexpr bool at_least(uint32_t required_major, uint32_t required_minor = 0u) const noexcept {
        return major > required_major || (major == required_major && minor >= required_minor);
    }

    [[nodiscard]] constexpr auto operator<=>(const ShaderModel &) const noexcept = default;

    [[nodiscard]] static constexpr ShaderModel cs(uint32_t major = 6u, uint32_t minor = 0u) noexcept {
        return {ShaderKind::Compute, major, minor};
    }
    [[nodiscard]] static constexpr ShaderModel vs(uint32_t major = 6u, uint32_t minor = 0u) noexcept {
        return {ShaderKind::Vertex, major, minor};
    }
    [[nodiscard]] static constexpr ShaderModel ps(uint32_t major = 6u, uint32_t minor = 0u) noexcept {
        return {ShaderKind::Pixel, major, minor};
    }
    [[nodiscard]] static constexpr ShaderModel gs(uint32_t major = 6u, uint32_t minor = 0u) noexcept {
        return {ShaderKind::Geometry, major, minor};
    }
    [[nodiscard]] static constexpr ShaderModel hs(uint32_t major = 6u, uint32_t minor = 0u) noexcept {
        return {ShaderKind::Hull, major, minor};
    }
    [[nodiscard]] static constexpr ShaderModel ds(uint32_t major = 6u, uint32_t minor = 0u) noexcept {
        return {ShaderKind::Domain, major, minor};
    }
    [[nodiscard]] static constexpr ShaderModel ms(uint32_t major = 6u, uint32_t minor = 5u) noexcept {
        return {ShaderKind::Mesh, major, minor};
    }
    [[nodiscard]] static constexpr ShaderModel as(uint32_t major = 6u, uint32_t minor = 5u) noexcept {
        return {ShaderKind::Amplification, major, minor};
    }
    [[nodiscard]] static constexpr ShaderModel lib(uint32_t major = 6u, uint32_t minor = 3u) noexcept {
        return {ShaderKind::Library, major, minor};
    }
    [[nodiscard]] static constexpr ShaderModel node(uint32_t major = 6u, uint32_t minor = 8u) noexcept {
        return {ShaderKind::Node, major, minor};
    }
};

// ===========================================================================
// Component / resource / signature description concepts
// ===========================================================================

// Mirrors hlsl::CompType::Kind (hlsl::DXIL::ComponentType).
enum class CompType : uint32_t {
    Invalid = 0u,
    I1 = 1u,
    I16 = 2u,
    U16 = 3u,
    I32 = 4u,
    U32 = 5u,
    I64 = 6u,
    U64 = 7u,
    F16 = 8u,
    F32 = 9u,
    F64 = 10u,
    SNormF16 = 11u,
    UNormF16 = 12u,
    SNormF32 = 13u,
    UNormF32 = 14u,
    SNormF64 = 15u,
    UNormF64 = 16u,
    PackedS8x32 = 17u,
    PackedU8x32 = 18u,
    I8 = 19u,
    U8 = 20u,
    F8_E4M3FN = 21u,
    F8_E5M2 = 22u,
};

// Size of one component in bits (0 for Invalid and packed types).
[[nodiscard]] constexpr uint32_t comp_type_bit_width(CompType type) noexcept {
    switch (type) {
        case CompType::I1: return 1u;
        case CompType::I8:
        case CompType::U8:
        case CompType::F8_E4M3FN:
        case CompType::F8_E5M2: return 8u;
        case CompType::I16:
        case CompType::U16:
        case CompType::F16:
        case CompType::SNormF16:
        case CompType::UNormF16: return 16u;
        case CompType::I32:
        case CompType::U32:
        case CompType::F32:
        case CompType::SNormF32:
        case CompType::UNormF32:
        case CompType::PackedS8x32:
        case CompType::PackedU8x32: return 32u;
        case CompType::I64:
        case CompType::U64:
        case CompType::F64:
        case CompType::SNormF64:
        case CompType::UNormF64: return 64u;
        case CompType::Invalid: break;
    }
    return 0u;
}

[[nodiscard]] constexpr bool is_float_comp_type(CompType type) noexcept {
    return type == CompType::F16 || type == CompType::F32 || type == CompType::F64 ||
           type == CompType::SNormF16 || type == CompType::UNormF16 ||
           type == CompType::SNormF32 || type == CompType::UNormF32 ||
           type == CompType::SNormF64 || type == CompType::UNormF64 ||
           type == CompType::F8_E4M3FN || type == CompType::F8_E5M2;
}

[[nodiscard]] constexpr bool is_integer_comp_type(CompType type) noexcept {
    return type == CompType::I1 || type == CompType::I8 || type == CompType::U8 ||
           type == CompType::I16 || type == CompType::U16 ||
           type == CompType::I32 || type == CompType::U32 ||
           type == CompType::I64 || type == CompType::U64 ||
           type == CompType::PackedS8x32 || type == CompType::PackedU8x32;
}

// Mirrors hlsl::DXIL::ResourceClass.
enum class ResourceClass : uint32_t {
    SRV = 0u,
    UAV = 1u,
    CBuffer = 2u,
    Sampler = 3u,
    Invalid = 4u,
};

// Mirrors hlsl::DXIL::ResourceKind (values are 1:1 with DXC).
enum class ResourceKind : uint32_t {
    Invalid = 0u,
    Texture1D = 1u,
    Texture2D = 2u,
    Texture2DMS = 3u,
    Texture3D = 4u,
    TextureCube = 5u,
    Texture1DArray = 6u,
    Texture2DArray = 7u,
    Texture2DMSArray = 8u,
    TextureCubeArray = 9u,
    TypedBuffer = 10u,
    RawBuffer = 11u,
    StructuredBuffer = 12u,
    CBuffer = 13u,
    Sampler = 14u,
    TBuffer = 15u,
    RTAccelerationStructure = 16u,
    FeedbackTexture2D = 17u,
    FeedbackTexture2DArray = 18u,
    NumEntries = 19u,
};

// Whether the resource kind denotes a texture (feedback textures excluded, as
// hlsl::DXIL::IsAnyTexture).
[[nodiscard]] constexpr bool is_texture(ResourceKind kind) noexcept {
    return kind >= ResourceKind::Texture1D && kind <= ResourceKind::TextureCubeArray;
}

[[nodiscard]] constexpr bool is_array_texture(ResourceKind kind) noexcept {
    return kind >= ResourceKind::Texture1DArray && kind <= ResourceKind::TextureCubeArray;
}

[[nodiscard]] constexpr bool is_multisample_texture(ResourceKind kind) noexcept {
    return kind == ResourceKind::Texture2DMS || kind == ResourceKind::Texture2DMSArray;
}

[[nodiscard]] constexpr bool is_texture_cube(ResourceKind kind) noexcept {
    return kind == ResourceKind::TextureCube || kind == ResourceKind::TextureCubeArray;
}

// Mirrors hlsl::DXIL::SamplerKind.
enum class SamplerKind : uint32_t {
    Default = 0u,
    Comparison = 1u,
    Mono = 2u,
    Invalid = 3u,
};

// Mirrors hlsl::DXIL::SemanticKind (values are 1:1 with DXC).
enum class SemanticKind : uint32_t {
    Arbitrary = 0u,
    VertexID = 1u,
    InstanceID = 2u,
    Position = 3u,
    RenderTargetArrayIndex = 4u,
    ViewPortArrayIndex = 5u,
    ClipDistance = 6u,
    CullDistance = 7u,
    OutputControlPointID = 8u,
    DomainLocation = 9u,
    PrimitiveID = 10u,
    GSInstanceID = 11u,
    SampleIndex = 12u,
    IsFrontFace = 13u,
    Coverage = 14u,
    InnerCoverage = 15u,
    Target = 16u,
    Depth = 17u,
    DepthLessEqual = 18u,
    DepthGreaterEqual = 19u,
    StencilRef = 20u,
    DispatchThreadID = 21u,
    GroupID = 22u,
    GroupIndex = 23u,
    GroupThreadID = 24u,
    TessFactor = 25u,
    InsideTessFactor = 26u,
    ViewID = 27u,
    Barycentrics = 28u,
    ShadingRate = 29u,
    CullPrimitive = 30u,
    StartVertexLocation = 31u,
    StartInstanceLocation = 32u,
    Invalid = 33u,
};

// Mirrors hlsl::DXIL::InterpolationMode (must match D3D_INTERPOLATION_MODE).
enum class InterpolationMode : uint32_t {
    Undefined = 0u,
    Constant = 1u,
    Linear = 2u,
    LinearCentroid = 3u,
    LinearNoperspective = 4u,
    LinearNoperspectiveCentroid = 5u,
    LinearSample = 6u,
    LinearNoperspectiveSample = 7u,
    Invalid = 8u,
};

// Mirrors hlsl::DXIL::Float32DenormMode.
enum class DenormMode : uint32_t {
    Any = 0u,
    Preserve = 1u,
    FTZ = 2u,
};

// Mirrors hlsl::DXIL::AddressSpace / the k*AddrSpace constants.
enum class AddressSpace : uint32_t {
    Default = 0u,
    DeviceMemory = 1u,
    CBuffer = 2u,
    GroupShared = 3u,
    GenericPointer = 4u,
    ImmediateCBuffer = 5u,
};

// Linkage of a function definition (maps to llvm::GlobalValue::LinkageTypes).
enum class Linkage : uint32_t {
    External = 0u,
    Internal = 1u,
    Private = 2u,
};

// Loop unroll hint consumed by the DXIL loop unroll pass.
enum class LoopUnrollHint : uint32_t {
    None = 0u,
    Full = 1u,
    Count = 2u,
    Disable = 3u,
};

// Fast-math flags applied to floating-point instructions.
struct FastMathFlags {
    bool unsafe_algebra{false};
    bool no_nans{false};
    bool no_infs{false};
    bool no_signed_zeros{false};
    bool allow_reciprocal{false};

    [[nodiscard]] static constexpr FastMathFlags fast() noexcept {
        return {true, true, true, true, true};
    }
    [[nodiscard]] static constexpr FastMathFlags precise() noexcept { return {}; }
    [[nodiscard]] constexpr auto operator<=>(const FastMathFlags &) const noexcept = default;
};

// ===========================================================================
// SSA instruction selection enums
// ===========================================================================

enum class BinaryOp : uint32_t {
    Add = 0u,
    Sub = 1u,
    Mul = 2u,
    UDiv = 3u,
    SDiv = 4u,
    URem = 5u,
    SRem = 6u,
    Shl = 7u,
    LShr = 8u,
    AShr = 9u,
    And = 10u,
    Or = 11u,
    Xor = 12u,
    FAdd = 13u,
    FSub = 14u,
    FMul = 15u,
    FDiv = 16u,
    FRem = 17u,
};

[[nodiscard]] constexpr bool is_floating_point_binary_op(BinaryOp op) noexcept {
    return op >= BinaryOp::FAdd && op <= BinaryOp::FRem;
}

enum class UnaryOp : uint32_t {
    FNeg = 0u,
    Neg = 1u,
    Not = 2u,
};

// Comparison predicates (mirrors llvm::CmpInst::Predicate ordering).
enum class CmpPred : uint32_t {
    ICmpEQ = 0u,
    ICmpNE = 1u,
    ICmpUGT = 2u,
    ICmpUGE = 3u,
    ICmpULT = 4u,
    ICmpULE = 5u,
    ICmpSGT = 6u,
    ICmpSGE = 7u,
    ICmpSLT = 8u,
    ICmpSLE = 9u,
    FCmpOEQ = 10u,
    FCmpOGT = 11u,
    FCmpOGE = 12u,
    FCmpOLT = 13u,
    FCmpOLE = 14u,
    FCmpONE = 15u,
    FCmpORD = 16u,
    FCmpUNO = 17u,
    FCmpUEQ = 18u,
    FCmpUGT = 19u,
    FCmpUGE = 20u,
    FCmpULT = 21u,
    FCmpULE = 22u,
    FCmpUNE = 23u,
};

[[nodiscard]] constexpr bool is_floating_point_cmp(CmpPred pred) noexcept {
    return pred >= CmpPred::FCmpOEQ;
}

enum class CastOp : uint32_t {
    Trunc = 0u,
    ZExt = 1u,
    SExt = 2u,
    FPToUI = 3u,
    FPToSI = 4u,
    UIToFP = 5u,
    SIToFP = 6u,
    FPTrunc = 7u,
    FPExt = 8u,
    BitCast = 9u,
    PtrToInt = 10u,
    IntToPtr = 11u,
    AddrSpaceCast = 12u,
};

// Mirrors hlsl::DXIL::AtomicBinOpCode.
enum class AtomicOp : uint32_t {
    Add = 0u,
    And = 1u,
    Or = 2u,
    Xor = 3u,
    IMin = 4u,
    IMax = 5u,
    UMin = 6u,
    UMax = 7u,
    Exchange = 8u,
};

enum class AtomicOrdering : uint32_t {
    Monotonic = 0u,
    Acquire = 1u,
    Release = 2u,
    AcquireRelease = 3u,
    SequentiallyConsistent = 4u,
};

// ===========================================================================
// Barrier modes (hlsl::DXIL::BarrierMode)
// ===========================================================================

enum class BarrierMode : uint32_t {
    SyncThreadGroup = 0x00000001u,
    UAVFenceGlobal = 0x00000002u,
    UAVFenceThreadGroup = 0x00000004u,
    TGSMFence = 0x00000008u,
};

[[nodiscard]] constexpr BarrierMode operator|(BarrierMode lhs, BarrierMode rhs) noexcept {
    return static_cast<BarrierMode>(static_cast<uint32_t>(lhs) | static_cast<uint32_t>(rhs));
}

[[nodiscard]] constexpr BarrierMode operator&(BarrierMode lhs, BarrierMode rhs) noexcept {
    return static_cast<BarrierMode>(static_cast<uint32_t>(lhs) & static_cast<uint32_t>(rhs));
}

constexpr BarrierMode &operator|=(BarrierMode &lhs, BarrierMode rhs) noexcept {
    return lhs = lhs | rhs;
}

[[nodiscard]] constexpr bool has_flag(BarrierMode value, BarrierMode flag) noexcept {
    return (static_cast<uint32_t>(value) & static_cast<uint32_t>(flag)) != 0u;
}

// ===========================================================================
// Wave size specification (hlsl::DxilWaveSize semantics)
// ===========================================================================

struct WaveSize {
    uint32_t lane_count{0u};     // SM 6.6/6.7 single wave size; 0 = unspecified
    uint32_t min_lanes{0u};      // SM 6.8+ range: minimum
    uint32_t max_lanes{0u};      // SM 6.8+ range: maximum
    uint32_t preferred_lanes{0u};// SM 6.8+ range: preferred

    // Valid wave sizes are powers of two in [4, 128].
    [[nodiscard]] static constexpr bool is_valid_lane_count(uint32_t lanes) noexcept {
        return lanes >= 4u && lanes <= 128u && (lanes & (lanes - 1u)) == 0u;
    }

    [[nodiscard]] constexpr bool is_valid() const noexcept {
        if (lane_count == 0u) {
            // undefined, or a SM 6.8+ range
            if (min_lanes == 0u) { return max_lanes == 0u && preferred_lanes == 0u; }
            if (!is_valid_lane_count(min_lanes)) { return false; }
            if (max_lanes == 0u) { return preferred_lanes == 0u; }
            if (!is_valid_lane_count(max_lanes) || max_lanes <= min_lanes) { return false; }
            if (preferred_lanes == 0u) { return true; }
            return is_valid_lane_count(preferred_lanes) &&
                   preferred_lanes >= min_lanes && preferred_lanes <= max_lanes;
        }
        // a single required wave size cannot be combined with a range
        if (!is_valid_lane_count(lane_count)) { return false; }
        return min_lanes == 0u && max_lanes == 0u && preferred_lanes == 0u;
    }

    [[nodiscard]] constexpr auto operator<=>(const WaveSize &) const noexcept = default;
};

// ===========================================================================
// Geometry / tessellation / mesh pipeline constants
// ===========================================================================

// Mirrors hlsl::DXIL::InputPrimitive (must match D3D_PRIMITIVE).
enum class InputPrimitive : uint32_t {
    Undefined = 0u,
    Point = 1u,
    Line = 2u,
    Triangle = 3u,
    LineWithAdjacency = 6u,
    TriangleWithAdjacency = 7u,
    ControlPointPatch1 = 8u,
    ControlPointPatch2 = 9u,
    ControlPointPatch3 = 10u,
    ControlPointPatch4 = 11u,
    ControlPointPatch5 = 12u,
    ControlPointPatch6 = 13u,
    ControlPointPatch7 = 14u,
    ControlPointPatch8 = 15u,
    ControlPointPatch9 = 16u,
    ControlPointPatch10 = 17u,
    ControlPointPatch11 = 18u,
    ControlPointPatch12 = 19u,
    ControlPointPatch13 = 20u,
    ControlPointPatch14 = 21u,
    ControlPointPatch15 = 22u,
    ControlPointPatch16 = 23u,
    ControlPointPatch17 = 24u,
    ControlPointPatch18 = 25u,
    ControlPointPatch19 = 26u,
    ControlPointPatch20 = 27u,
    ControlPointPatch21 = 28u,
    ControlPointPatch22 = 29u,
    ControlPointPatch23 = 30u,
    ControlPointPatch24 = 31u,
    ControlPointPatch25 = 32u,
    ControlPointPatch26 = 33u,
    ControlPointPatch27 = 34u,
    ControlPointPatch28 = 35u,
    ControlPointPatch29 = 36u,
    ControlPointPatch30 = 37u,
    ControlPointPatch31 = 38u,
    ControlPointPatch32 = 39u,
};

// Mirrors hlsl::DXIL::PrimitiveTopology (must match D3D_PRIMITIVE_TOPOLOGY).
enum class PrimitiveTopology : uint32_t {
    Undefined = 0u,
    PointList = 1u,
    LineList = 2u,
    LineStrip = 3u,
    TriangleList = 4u,
    TriangleStrip = 5u,
};

// Mirrors hlsl::DXIL::TessellatorDomain (must match D3D_TESSELLATOR_DOMAIN).
enum class TessellatorDomain : uint32_t {
    Undefined = 0u,
    IsoLine = 1u,
    Tri = 2u,
    Quad = 3u,
};

// Mirrors hlsl::DXIL::TessellatorPartitioning.
enum class TessellatorPartitioning : uint32_t {
    Undefined = 0u,
    Integer = 1u,
    Pow2 = 2u,
    FractionalOdd = 3u,
    FractionalEven = 4u,
};

// Mirrors hlsl::DXIL::TessellatorOutputPrimitive.
enum class TessellatorOutputPrimitive : uint32_t {
    Undefined = 0u,
    Point = 1u,
    Line = 2u,
    TriangleCW = 3u,
    TriangleCCW = 4u,
};

// Mirrors hlsl::DXIL::MeshOutputTopology (line list vs triangle list is
// implied by the emitted primitive count).
enum class MeshOutputTopology : uint32_t {
    Undefined = 0u,
    Line = 1u,
    Triangle = 2u,
};

}// namespace luisa::dxil
