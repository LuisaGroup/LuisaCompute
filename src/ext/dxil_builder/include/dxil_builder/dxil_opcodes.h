#pragma once

// DXIL core operation codes (dx.op.*), extracted 1:1 from the
// hlsl::DXIL::OpCode table in DXC's include/dxc/DXIL/DxilConstants.h
// (the // OPCODE-ENUM:BEGIN .. // OPCODE-ENUM:END CoreOps block).
// Every enumerator value is identical to hlsl::DXIL::OpCode; the vendored
// implementation is expected to static_assert this table against DxilConstants.h.

#include <cstdint>

namespace luisa::dxil {

// DXIL core operations.
enum class DxilOpCode : uint32_t {
    // Enumeration for CoreOps DXIL operations
    Reserved0 = 226u,
    Reserved1 = 227u,
    Reserved10 = 236u,
    Reserved11 = 237u,
    Reserved2 = 228u,
    Reserved3 = 229u,
    Reserved4 = 230u,
    Reserved5 = 231u,
    Reserved6 = 232u,
    Reserved7 = 233u,
    Reserved8 = 234u,
    Reserved9 = 235u,
    ReservedA0 = 259u,
    ReservedA1 = 260u,
    ReservedA2 = 261u,
    ReservedB28 = 290u,
    ReservedB29 = 291u,
    ReservedB30 = 292u,
    ReservedC0 = 293u,
    ReservedC1 = 294u,
    ReservedC2 = 295u,
    ReservedC3 = 296u,
    ReservedC4 = 297u,
    ReservedC5 = 298u,
    ReservedC6 = 299u,
    ReservedC7 = 300u,
    ReservedC8 = 301u,
    ReservedC9 = 302u,
    ReservedD0 = 305u,
    ReservedD1 = 306u,
    ReservedD2 = 307u,
    ReservedD3 = 308u,
    // Amplification shader instructions
    DispatchMesh = 173u,
    // AnyHit Terminals
    AcceptHitAndEndSearch = 156u,
    IgnoreHit = 155u,
    // Binary float
    FMax = 35u,
    FMin = 36u,
    // Binary int with two outputs
    IMul = 41u,
    // Binary int
    IMax = 37u,
    IMin = 38u,
    // Binary uint with carry or borrow
    UAddc = 44u,
    USubb = 45u,
    // Binary uint with two outputs
    UDiv = 43u,
    UMul = 42u,
    // Binary uint
    UMax = 39u,
    UMin = 40u,
    // Bitcasts with different sizes
    BitcastF16toI16 = 125u,
    BitcastF32toI32 = 127u,
    BitcastF64toI64 = 129u,
    BitcastI16toF16 = 124u,
    BitcastI32toF32 = 126u,
    BitcastI64toF64 = 128u,
    // Comparison Samples
    SampleCmpBias = 255u,
    SampleCmpGrad = 254u,
    // Compute/Mesh/Amplification/Node shader
    FlattenedThreadIdInGroup = 96u,
    GroupId = 94u,
    ThreadId = 93u,
    ThreadIdInGroup = 95u,
    // Create/Annotate Node Handles
    AllocateNodeOutputRecords = 238u,
    AnnotateNodeHandle = 249u,
    AnnotateNodeRecordHandle = 251u,
    CreateNodeInputRecordHandle = 250u,
    CreateNodeOutputHandle = 247u,
    IndexNodeHandle = 248u,
    // Debugging
    DebugBreak = 343u,
    IsDebuggingEnabled = 344u,
    // Derivatives
    CalculateLOD = 81u,
    DerivCoarseX = 83u,
    DerivCoarseY = 84u,
    DerivFineX = 85u,
    DerivFineY = 86u,
    // Domain and hull shader
    LoadOutputControlPoint = 103u,
    LoadPatchConstant = 104u,
    // Domain shader
    DomainLocation = 105u,
    // Dot product with accumulate
    Dot2AddHalf = 162u,
    Dot4AddI8Packed = 163u,
    Dot4AddU8Packed = 164u,
    // Dot
    Dot2 = 54u,
    Dot3 = 55u,
    Dot4 = 56u,
    FDot = 311u,
    // Double precision
    LegacyDoubleToFloat = 132u,
    LegacyDoubleToSInt32 = 133u,
    LegacyDoubleToUInt32 = 134u,
    MakeDouble = 101u,
    SplitDouble = 102u,
    // Extended Command Information
    StartInstanceLocation = 257u,
    StartVertexLocation = 256u,
    // Geometry shader
    CutStream = 98u,
    EmitStream = 97u,
    EmitThenCutStream = 99u,
    GSInstanceID = 100u,
    // Get Pointer to Node Record in Address Space 6
    GetNodeRecordPtr = 239u,
    // Get handle from heap
    AnnotateHandle = 216u,
    CreateHandleFromBinding = 217u,
    CreateHandleFromHeap = 218u,
    // Graphics shader
    ViewID = 138u,
    // Group Wave Ops
    GetGroupWaveCount = 313u,
    GetGroupWaveIndex = 312u,
    // Helper Lanes
    IsHelperLane = 221u,
    // Hull shader
    OutputControlPointID = 107u,
    StorePatchConstant = 106u,
    // Hull, Domain and Geometry shaders
    PrimitiveID = 108u,
    // Indirect Shader Invocation
    CallShader = 159u,
    ReportHit = 158u,
    TraceRay = 157u,
    // Inline Ray Query
    AllocateRayQuery = 178u,
    AllocateRayQuery2 = 258u,
    RayQuery_Abort = 181u,
    RayQuery_CandidateClusterID = 315u,
    RayQuery_CandidateGeometryIndex = 203u,
    RayQuery_CandidateInstanceContributionToHitGroupIndex = 214u,
    RayQuery_CandidateInstanceID = 202u,
    RayQuery_CandidateInstanceIndex = 201u,
    RayQuery_CandidateObjectRayDirection = 206u,
    RayQuery_CandidateObjectRayOrigin = 205u,
    RayQuery_CandidateObjectToWorld3x4 = 186u,
    RayQuery_CandidatePrimitiveIndex = 204u,
    RayQuery_CandidateProceduralPrimitiveNonOpaque = 190u,
    RayQuery_CandidateTriangleBarycentrics = 193u,
    RayQuery_CandidateTriangleFrontFace = 191u,
    RayQuery_CandidateTriangleObjectPosition = 319u,
    RayQuery_CandidateTriangleRayT = 199u,
    RayQuery_CandidateType = 185u,
    RayQuery_CandidateWorldToObject3x4 = 187u,
    RayQuery_CommitNonOpaqueTriangleHit = 182u,
    RayQuery_CommitProceduralPrimitiveHit = 183u,
    RayQuery_CommittedClusterID = 316u,
    RayQuery_CommittedGeometryIndex = 209u,
    RayQuery_CommittedInstanceContributionToHitGroupIndex = 215u,
    RayQuery_CommittedInstanceID = 208u,
    RayQuery_CommittedInstanceIndex = 207u,
    RayQuery_CommittedObjectRayDirection = 212u,
    RayQuery_CommittedObjectRayOrigin = 211u,
    RayQuery_CommittedObjectToWorld3x4 = 188u,
    RayQuery_CommittedPrimitiveIndex = 210u,
    RayQuery_CommittedRayT = 200u,
    RayQuery_CommittedStatus = 184u,
    RayQuery_CommittedTriangleBarycentrics = 194u,
    RayQuery_CommittedTriangleFrontFace = 192u,
    RayQuery_CommittedTriangleObjectPosition = 320u,
    RayQuery_CommittedWorldToObject3x4 = 189u,
    RayQuery_Proceed = 180u,
    RayQuery_RayFlags = 195u,
    RayQuery_RayTMin = 198u,
    RayQuery_TraceRayInline = 179u,
    RayQuery_WorldRayDirection = 197u,
    RayQuery_WorldRayOrigin = 196u,
    // Legacy floating-point
    LegacyF16ToF32 = 131u,
    LegacyF32ToF16 = 130u,
    // Library create handle from resource struct (like HL intrinsic)
    CreateHandleForLib = 160u,
    // Linear Algebra Operations
    LinAlgConvert = 341u,
    LinAlgCopyConvertMatrix = 324u,
    LinAlgFillMatrix = 323u,
    LinAlgMatVecMul = 336u,
    LinAlgMatVecMulAdd = 337u,
    LinAlgMatrixAccumulate = 335u,
    LinAlgMatrixAccumulateToDescriptor = 338u,
    LinAlgMatrixAccumulateToMemory = 339u,
    LinAlgMatrixGetCoordinate = 328u,
    LinAlgMatrixGetElement = 329u,
    LinAlgMatrixLength = 327u,
    LinAlgMatrixLoadFromDescriptor = 325u,
    LinAlgMatrixLoadFromMemory = 326u,
    LinAlgMatrixMultiply = 334u,
    LinAlgMatrixMultiplyAccumulate = 322u,
    LinAlgMatrixOuterProduct = 340u,
    LinAlgMatrixQueryAccumulatorLayout = 333u,
    LinAlgMatrixSetElement = 330u,
    LinAlgMatrixStoreToDescriptor = 331u,
    LinAlgMatrixStoreToMemory = 332u,
    LinAlgVectorAccumulateToDescriptor = 342u,
    // Mesh shader instructions
    EmitIndices = 169u,
    GetMeshPayload = 170u,
    SetMeshOutputCounts = 168u,
    StorePrimitiveOutput = 172u,
    StoreVertexOutput = 171u,
    // Other
    CycleCounterLegacy = 109u,
    // Packing intrinsics
    Pack4x8 = 220u,
    // Pixel shader
    AttributeAtVertex = 137u,
    Coverage = 91u,
    Discard = 82u,
    EvalCentroid = 89u,
    EvalSampleIndex = 88u,
    EvalSnapped = 87u,
    InnerCoverage = 92u,
    SampleIndex = 90u,
    // Quad Wave Ops
    QuadOp = 123u,
    QuadReadLaneAt = 122u,
    QuadVote = 222u,
    // Quaternary
    Bfi = 53u,
    // Ray Dispatch Arguments
    DispatchRaysDimensions = 146u,
    DispatchRaysIndex = 145u,
    // Ray Transforms
    ObjectToWorld = 151u,
    WorldToObject = 152u,
    // Ray Vectors
    WorldRayDirection = 148u,
    WorldRayOrigin = 147u,
    // Ray object space Vectors
    ObjectRayDirection = 150u,
    ObjectRayOrigin = 149u,
    // RayT
    RayTCurrent = 154u,
    RayTMin = 153u,
    // Raytracing System Values
    TriangleObjectPosition = 318u,
    // Raytracing hit uint System Values
    HitKind = 143u,
    // Raytracing object space uint System Values, raytracing tier 1.1
    GeometryIndex = 213u,
    // Raytracing object space uint System Values
    InstanceID = 141u,
    InstanceIndex = 142u,
    PrimitiveIndex = 161u,
    // Raytracing uint System Values
    ClusterID = 314u,
    RayFlags = 144u,
    // Resources - gather
    TextureGather = 73u,
    TextureGatherCmp = 74u,
    TextureGatherRaw = 223u,
    // Resources - sample
    RenderTargetGetSampleCount = 77u,
    RenderTargetGetSamplePosition = 76u,
    Sample = 60u,
    SampleBias = 61u,
    SampleCmp = 64u,
    SampleCmpLevel = 224u,
    SampleCmpLevelZero = 65u,
    SampleGrad = 63u,
    SampleLevel = 62u,
    Texture2DMSGetSamplePosition = 75u,
    // Resources
    BufferLoad = 68u,
    BufferStore = 69u,
    BufferUpdateCounter = 70u,
    CBufferLoad = 58u,
    CBufferLoadLegacy = 59u,
    CheckAccessFullyMapped = 71u,
    CreateHandle = 57u,
    GetDimensions = 72u,
    RawBufferLoad = 139u,
    RawBufferStore = 140u,
    RawBufferVectorLoad = 303u,
    RawBufferVectorStore = 304u,
    TextureLoad = 66u,
    TextureStore = 67u,
    TextureStoreSample = 225u,
    // Sampler Feedback
    WriteSamplerFeedback = 174u,
    WriteSamplerFeedbackBias = 175u,
    WriteSamplerFeedbackGrad = 177u,
    WriteSamplerFeedbackLevel = 176u,
    // Shader Execution Reordering
    HitObject_Attributes = 289u,
    HitObject_ClusterID = 317u,
    HitObject_FromRayQuery = 263u,
    HitObject_FromRayQueryWithAttrs = 264u,
    HitObject_GeometryIndex = 281u,
    HitObject_HitKind = 285u,
    HitObject_InstanceID = 283u,
    HitObject_InstanceIndex = 282u,
    HitObject_Invoke = 267u,
    HitObject_IsHit = 270u,
    HitObject_IsMiss = 269u,
    HitObject_IsNop = 271u,
    HitObject_LoadLocalRootTableConstant = 288u,
    HitObject_MakeMiss = 265u,
    HitObject_MakeNop = 266u,
    HitObject_ObjectRayDirection = 278u,
    HitObject_ObjectRayOrigin = 277u,
    HitObject_ObjectToWorld3x4 = 279u,
    HitObject_PrimitiveIndex = 284u,
    HitObject_RayFlags = 272u,
    HitObject_RayTCurrent = 274u,
    HitObject_RayTMin = 273u,
    HitObject_SetShaderTableIndex = 287u,
    HitObject_ShaderTableIndex = 286u,
    HitObject_TraceRay = 262u,
    HitObject_TriangleObjectPosition = 321u,
    HitObject_WorldRayDirection = 276u,
    HitObject_WorldRayOrigin = 275u,
    HitObject_WorldToObject3x4 = 280u,
    MaybeReorderThread = 268u,
    // Synchronization
    AtomicBinOp = 78u,
    AtomicCompareExchange = 79u,
    Barrier = 80u,
    BarrierByMemoryHandle = 245u,
    BarrierByMemoryType = 244u,
    BarrierByNodeRecordHandle = 246u,
    // Temporary, indexable, input, output registers
    LoadInput = 4u,
    MinPrecXRegLoad = 2u,
    MinPrecXRegStore = 3u,
    StoreOutput = 5u,
    TempRegLoad = 0u,
    TempRegStore = 1u,
    // Tertiary float
    FMad = 46u,
    Fma = 47u,
    // Tertiary int
    IMad = 48u,
    Ibfe = 51u,
    Msad = 50u,
    // Tertiary uint
    UMad = 49u,
    Ubfe = 52u,
    // Unary float - rounding
    Round_ne = 26u,
    Round_ni = 27u,
    Round_pi = 28u,
    Round_z = 29u,
    // Unary float
    Acos = 15u,
    Asin = 16u,
    Atan = 17u,
    Cos = 12u,
    Exp = 21u,
    FAbs = 6u,
    Frc = 22u,
    Hcos = 18u,
    Hsin = 19u,
    Htan = 20u,
    IsFinite = 10u,
    IsInf = 9u,
    IsNaN = 8u,
    IsNormal = 11u,
    Log = 23u,
    Rsqrt = 25u,
    Saturate = 7u,
    Sin = 13u,
    Sqrt = 24u,
    Tan = 14u,
    // Unary int
    Bfrev = 30u,
    Countbits = 31u,
    FirstbitLo = 32u,
    FirstbitSHi = 34u,
    // Unary uint
    FirstbitHi = 33u,
    // Unpacking intrinsics
    Unpack4x8 = 219u,
    // Vector reduce to scalar
    VectorReduceAnd = 309u,
    VectorReduceOr = 310u,
    // Wave
    WaveActiveAllEqual = 115u,
    WaveActiveBallot = 116u,
    WaveActiveBit = 120u,
    WaveActiveOp = 119u,
    WaveAllBitCount = 135u,
    WaveAllTrue = 114u,
    WaveAnyTrue = 113u,
    WaveGetLaneCount = 112u,
    WaveGetLaneIndex = 111u,
    WaveIsFirstLane = 110u,
    WaveMatch = 165u,
    WaveMultiPrefixBitCount = 167u,
    WaveMultiPrefixOp = 166u,
    WavePrefixBitCount = 136u,
    WavePrefixOp = 121u,
    WaveReadLaneAt = 117u,
    WaveReadLaneFirst = 118u,
    // Work Graph intrinsics
    FinishedCrossGroupSharing = 243u,
    GetInputRecordCount = 242u,
    GetRemainingRecursionLevels = 253u,
    IncrementOutputCount = 240u,
    NodeOutputIsValid = 252u,
    OutputComplete = 241u,
    NumOpCodes_Dxil_1_0 = 137u,
    NumOpCodes_Dxil_1_1 = 139u,
    NumOpCodes_Dxil_1_2 = 141u,
    NumOpCodes_Dxil_1_3 = 162u,
    NumOpCodes_Dxil_1_4 = 165u,
    NumOpCodes_Dxil_1_5 = 216u,
    NumOpCodes_Dxil_1_6 = 222u,
    NumOpCodes_Dxil_1_7 = 226u,
    NumOpCodes_Dxil_1_8 = 258u,
    NumOpCodes_Dxil_1_9 = 312u,
    NumOpCodes_Dxil_1_10 = 345u,
    NumOpCodes = 345u,
    Invalid = 4294967295u,
};

// Underlying integer value of a DXIL operation code.
[[nodiscard]] constexpr uint32_t to_uint(DxilOpCode op) noexcept {
    return static_cast<uint32_t>(op);
}

}// namespace luisa::dxil
