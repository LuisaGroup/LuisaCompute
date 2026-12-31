#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <luisa/core/stl/string.h>

namespace lc::spirv {

// Persistent SPIR-V artifacts store target requirements as this named bitset.
// The values are an ABI: append new bits, but never reorder or reuse old ones.
// In particular, do not serialize SpirvTargetFeatures itself or derive these
// values from its bool-field order.
using SpirvTargetFeatureMask = uint64_t;

// The shared 64-bit ABI has only one unused bit left (bit 63, reserved as the
// unknown-bit sentinel) and is also part of compute cache identities. Graphics
// stages extend it in the raster section.
using SpirvRasterFeatureMask = uint32_t;
namespace raster_feature {
inline constexpr SpirvRasterFeatureMask kFragmentShaderBarycentric = 1u << 0u;
inline constexpr SpirvRasterFeatureMask kGeometryShader = 1u << 1u;
inline constexpr SpirvRasterFeatureMask kSampleRateShading = 1u << 2u;
inline constexpr SpirvRasterFeatureMask kVertexPipelineStoresAndAtomics = 1u << 3u;
inline constexpr SpirvRasterFeatureMask kFragmentStoresAndAtomics = 1u << 4u;
inline constexpr SpirvRasterFeatureMask kShaderDemoteToHelperInvocation = 1u << 5u;
inline constexpr auto kCapabilityMask = kFragmentShaderBarycentric | kGeometryShader | kSampleRateShading |
                                        kShaderDemoteToHelperInvocation;
inline constexpr auto kKnownMask = kCapabilityMask | kVertexPipelineStoresAndAtomics | kFragmentStoresAndAtomics;
}// namespace raster_feature

namespace target_feature {

inline constexpr SpirvTargetFeatureMask sampled_image_array_dynamic_indexing = 0x0000000000000001ull;
inline constexpr SpirvTargetFeatureMask sampled_image_array_non_uniform_indexing = 0x0000000000000002ull;
inline constexpr SpirvTargetFeatureMask shader_resource_min_lod = 0x0000000000000004ull;
inline constexpr SpirvTargetFeatureMask shader_buffer_float32_atomics = 0x0000000000000008ull;
inline constexpr SpirvTargetFeatureMask shader_buffer_float32_atomic_add = 0x0000000000000010ull;
inline constexpr SpirvTargetFeatureMask shader_buffer_float32_atomic_min_max = 0x0000000000000020ull;
inline constexpr SpirvTargetFeatureMask shader_shared_float32_atomics = 0x0000000000000040ull;
inline constexpr SpirvTargetFeatureMask shader_shared_float32_atomic_add = 0x0000000000000080ull;
inline constexpr SpirvTargetFeatureMask shader_shared_float32_atomic_min_max = 0x0000000000000100ull;
inline constexpr SpirvTargetFeatureMask subgroup_basic = 0x0000000000000200ull;
inline constexpr SpirvTargetFeatureMask subgroup_vote = 0x0000000000000400ull;
inline constexpr SpirvTargetFeatureMask subgroup_arithmetic = 0x0000000000000800ull;
inline constexpr SpirvTargetFeatureMask subgroup_ballot = 0x0000000000001000ull;
inline constexpr SpirvTargetFeatureMask subgroup_shuffle = 0x0000000000002000ull;
inline constexpr SpirvTargetFeatureMask subgroup_extended_types = 0x0000000000004000ull;
inline constexpr SpirvTargetFeatureMask storage_image_read_without_format = 0x0000000000008000ull;
inline constexpr SpirvTargetFeatureMask storage_image_write_without_format = 0x0000000000010000ull;
inline constexpr SpirvTargetFeatureMask shader_float8 = 0x0000000000020000ull;
inline constexpr SpirvTargetFeatureMask shader_float16 = 0x0000000000040000ull;
inline constexpr SpirvTargetFeatureMask shader_float64 = 0x0000000000080000ull;
inline constexpr SpirvTargetFeatureMask shader_int8 = 0x0000000000100000ull;
inline constexpr SpirvTargetFeatureMask shader_int16 = 0x0000000000200000ull;
inline constexpr SpirvTargetFeatureMask shader_int64 = 0x0000000000400000ull;
inline constexpr SpirvTargetFeatureMask storage_buffer_8bit_access = 0x0000000000800000ull;
inline constexpr SpirvTargetFeatureMask uniform_storage_buffer_8bit_access = 0x0000000001000000ull;
inline constexpr SpirvTargetFeatureMask storage_buffer_16bit_access = 0x0000000002000000ull;
inline constexpr SpirvTargetFeatureMask uniform_storage_buffer_16bit_access = 0x0000000004000000ull;
inline constexpr SpirvTargetFeatureMask ray_query = 0x0000000008000000ull;
inline constexpr SpirvTargetFeatureMask sampler_anisotropy = 0x0000000010000000ull;
inline constexpr SpirvTargetFeatureMask shader_buffer_int64_atomics = 0x0000000020000000ull;
inline constexpr SpirvTargetFeatureMask shader_shared_int64_atomics = 0x0000000040000000ull;
inline constexpr SpirvTargetFeatureMask descriptor_indexing = 0x0000000080000000ull;
inline constexpr SpirvTargetFeatureMask runtime_descriptor_array = 0x0000000100000000ull;
inline constexpr SpirvTargetFeatureMask descriptor_binding_partially_bound = 0x0000000200000000ull;
inline constexpr SpirvTargetFeatureMask storage_buffer_array_non_uniform_indexing = 0x0000000400000000ull;
inline constexpr SpirvTargetFeatureMask descriptor_binding_sampled_image_update_after_bind = 0x0000000800000000ull;
inline constexpr SpirvTargetFeatureMask descriptor_binding_storage_buffer_update_after_bind = 0x0000001000000000ull;
inline constexpr SpirvTargetFeatureMask storage_buffer_array_dynamic_indexing = 0x0000002000000000ull;
inline constexpr SpirvTargetFeatureMask shader_device_clock = 0x0000004000000000ull;
inline constexpr SpirvTargetFeatureMask buffer_device_address = 0x0000008000000000ull;
inline constexpr SpirvTargetFeatureMask shader_untyped_pointers = 0x0000010000000000ull;
inline constexpr SpirvTargetFeatureMask cooperative_vector = 0x0000020000000000ull;
inline constexpr SpirvTargetFeatureMask shader_bfloat16 = 0x0000040000000000ull;

// ---- optional shader capability extensions -------------------------------
// One bit per negotiated shader capability extension of the Vulkan backend
// (see src/backends/vk/vk_shader_capabilities.h). A bit may only be required by
// an artifact that really contains the corresponding SPIR-V declaration, so
// codegen records it at the exact emission site through that planner instead of
// deriving it from the device.
//
// VK_KHR_shader_fma: OpFmaKHR (SPV_KHR_fma). The float32 form stays in the v1
// mask for ABI compatibility; the float16/float64 forms are appended to the v2
// mask because OpCapability FMAKHR is shared by all three widths.
inline constexpr SpirvTargetFeatureMask shader_fma_float32 = 0x0000080000000000ull;
// VK_EXT_shader_64bit_indexing: the Shader64BitIndexingEXT capability and
// execution mode of SPV_EXT_shader_64bit_indexing.
inline constexpr SpirvTargetFeatureMask shader_64bit_indexing = 0x0000100000000000ull;
// VK_EXT_shader_uniform_buffer_unsized_array: OpTypeRuntimeArray as the last
// member of a uniform block. The extension reuses existing SPIR-V capabilities,
// so this bit describes a Vulkan feature requirement with no OpCapability.
inline constexpr SpirvTargetFeatureMask shader_uniform_buffer_unsized_array = 0x0000200000000000ull;
// VK_EXT_shader_long_vector: LongVectorEXT vectors longer than four components.
inline constexpr SpirvTargetFeatureMask shader_long_vector = 0x0000400000000000ull;
// VK_EXT_shader_subgroup_partitioned: GroupNonUniformPartitionedEXT and
// OpGroupNonUniformPartitionEXT.
inline constexpr SpirvTargetFeatureMask shader_subgroup_partitioned = 0x0000800000000000ull;
// VK_EXT_shader_split_barrier: SplitBarrierEXT with
// OpControlBarrierArriveEXT/OpControlBarrierWaitEXT.
inline constexpr SpirvTargetFeatureMask shader_split_barrier = 0x0001000000000000ull;
// VK_EXT_shader_ocp_microscaling_types: the OCP microscaling scalar types
// (Float4EXT/Float6EXT/Float8UnsignedE8M0EXT/MXInt8EXT). The extension enables
// whichever of those physical feature bits the driver reports.
inline constexpr SpirvTargetFeatureMask shader_ocp_microscaling_types = 0x0002000000000000ull;
// VK_KHR_shader_constant_data: ConstantDataKHR with OpConstantDataKHR /
// OpSpecConstantDataKHR.
inline constexpr SpirvTargetFeatureMask shader_constant_data = 0x0004000000000000ull;
// VK_KHR_shader_abort: AbortKHR with OpAbortKHR.
inline constexpr SpirvTargetFeatureMask shader_abort = 0x0008000000000000ull;
// VK_KHR_opacity_micromap, KHR spelling only: a module that traverses an
// acceleration structure carrying an opacity micromap must declare
// `OpCapability RayTracingOpacityMicromapExecutionModeKHR` and
// `OpExecutionModeId OpacityMicromapIdKHR` with an OpSpecConstantTrue operand.
// VK_EXT_opacity_micromap (the alias) needs neither, so the bit is only ever set
// when the KHR name is the negotiated one.
inline constexpr SpirvTargetFeatureMask ray_tracing_opacity_micromap = 0x0010000000000000ull;
// VK_VALVE_shader_mixed_float_dot_product: DotProductFloat16AccFloat32VALVE
// with OpFDot2MixAcc32VALVE (SPV_VALVE_mixed_float_dot_product). The backend
// negotiates only the shaderMixedFloatDotProductFloat16AccFloat32 bit, so the
// requirement is exactly the FP16-input/FP32-accumulator form.
inline constexpr SpirvTargetFeatureMask shader_mixed_float_dot_product_float16_acc_float32 = 0x0020000000000000ull;
// VK_EXT_shader_replicated_composites: ReplicatedCompositesEXT with
// OpConstantCompositeReplicateEXT / OpCompositeConstructReplicateEXT
// (SPV_EXT_replicated_composites). The bit describes a pure instruction-size
// optimization: an artifact that does not contain a replicated instruction must
// not record it.
inline constexpr SpirvTargetFeatureMask shader_replicated_composites = 0x0040000000000000ull;
// VK_KHR_shader_expect_assume: ExpectAssumeKHR with OpAssumeTrueKHR /
// OpExpectKHR (SPV_KHR_expect_assume). Covers both the backend-owned
// dispatch-bounds predicate and user-level dsl::assume / dsl::expect hints.
// Vulkan float controls, 32-bit: whether the module may declare the matching
// SPIR-V execution mode. VUID-VkShaderModuleCreateInfo-pCode-08740 requires the
// device property to be VK_TRUE, so an artifact records the bit only when the
// mode is really declared.
inline constexpr SpirvTargetFeatureMask denorm_preserve_float32 = 0x0100000000000000ull;
inline constexpr SpirvTargetFeatureMask denorm_flush_float32 = 0x0200000000000000ull;
inline constexpr SpirvTargetFeatureMask shader_expect_assume = 0x0080000000000000ull;
// VK_KHR_shader_integer_dot_product (Vulkan 1.3 core, `shaderIntegerDotProduct`):
// OpSDot/OpUDot/OpSUDot with PackedVectorFormat4x8Bit and the two capabilities
// DotProductKHR + DotProductInput4x8BitPackedKHR (SPV_KHR_integer_dot_product).
// Codegen lowers XIR DOT4X8/DOT4X8_U/DOT4X8_SU to those instructions only when
// this bit is enabled, and otherwise emits an exact portable bitfield-extract
// multiply-accumulate, so the bit is required by exactly the modules that
// contain an integer dot-product instruction.
inline constexpr SpirvTargetFeatureMask shader_integer_dot_product = 0x0400000000000000ull;
// VK_KHR_cooperative_matrix / VK_NV_cooperative_matrix: CooperativeMatrixKHR
// (6022) / CooperativeMatrixNV (5357) with the OpTypeCooperativeMatrix* and
// OpCooperativeMatrix* instructions. Nothing in this tree emits them yet, but
// the bit keeps native shader reflection fail-closed: a module that declares a
// cooperative-matrix capability may only load on a logical device that really
// negotiated one of the two extensions.
inline constexpr SpirvTargetFeatureMask cooperative_matrix = 0x0800000000000000ull;
// Float64 atomics. SPIR-V has no float compare-exchange at any width, and
// Vulkan logical addressing forbids the pointer bit-cast a 64-bit integer
// alias would need, so a typed float64 element can only be updated through
// the native float64 forms of VK_EXT_shader_atomic_float. Each device
// feature is its own bit: OpAtomicExchange needs <storage>Float64Atomics,
// and OpAtomicFAddEXT needs <storage>Float64AtomicAdd. Float64
// compare-exchange and min/max have no negotiable form here and fail
// closed at emission.
inline constexpr SpirvTargetFeatureMask shader_buffer_float64_atomics = 0x1000000000000000ull;
inline constexpr SpirvTargetFeatureMask shader_buffer_float64_atomic_add = 0x2000000000000000ull;
// VK_EXT_cooperative_vector (cross-vendor): CooperativeVectorEXT /
// CooperativeVectorTrainingEXT with SPV_EXT_cooperative_vector. Kept separate
// from cooperative_vector (VK_NV_cooperative_vector) because the two
// extensions are distinct Vulkan features with different SPIR-V encodings and
// instructions; an EXT artifact must not load on an NV-only device and vice
// versa.
inline constexpr SpirvTargetFeatureMask cooperative_vector_ext = 0x4000000000000000ull;

inline constexpr SpirvTargetFeatureMask known_mask =
    0x000000ffffffffffull | shader_untyped_pointers | cooperative_vector |
    shader_bfloat16 | shader_fma_float32 | shader_64bit_indexing |
    shader_uniform_buffer_unsized_array | shader_long_vector |
    shader_subgroup_partitioned | shader_split_barrier |
    shader_ocp_microscaling_types | shader_constant_data | shader_abort |
    ray_tracing_opacity_micromap |
    shader_mixed_float_dot_product_float16_acc_float32 |
    shader_replicated_composites | shader_expect_assume |
  denorm_preserve_float32 | denorm_flush_float32 |
  shader_integer_dot_product | cooperative_matrix |
  shader_buffer_float64_atomics |
  shader_buffer_float64_atomic_add |
  cooperative_vector_ext;
}// namespace target_feature

// Second 64-bit persistent VM policy/subgroup requirement bitset. The v1
// SpirvTargetFeatureMask above is kept completely untouched; new subgroup and
// execution-policy requirements are appended here so old artifacts and their
// canonical mask values never change meaning.
using SpirvTargetFeatureMask2 = uint64_t;

namespace target_feature_v2 {

// Core Vulkan subgroup operations (VkSubgroupFeatureFlagBits).
inline constexpr SpirvTargetFeatureMask2 subgroup_shuffle_relative = 1ull << 0;
inline constexpr SpirvTargetFeatureMask2 subgroup_clustered = 1ull << 1;
inline constexpr SpirvTargetFeatureMask2 subgroup_quad = 1ull << 2;
// SPV_KHR_subgroup_rotate.
inline constexpr SpirvTargetFeatureMask2 subgroup_rotate = 1ull << 3;
inline constexpr SpirvTargetFeatureMask2 subgroup_rotate_clustered = 1ull << 4;
// SPV_KHR_quad_control.
inline constexpr SpirvTargetFeatureMask2 subgroup_quad_control = 1ull << 5;
// SPV_KHR_subgroup_uniform_control_flow.
inline constexpr SpirvTargetFeatureMask2 subgroup_uniform_control_flow = 1ull << 6;
// SPV_KHR_maximal_reconvergence.
inline constexpr SpirvTargetFeatureMask2 maximal_reconvergence = 1ull << 7;
// VK_KHR_shader_clock: shaderSubgroupClock.
inline constexpr SpirvTargetFeatureMask2 subgroup_clock = 1ull << 8;
// VK_EXT_shader_subgroup_partitioned spelling (distinct from the legacy
// VK_NV_shader_subgroup_partitioned alias).
inline constexpr SpirvTargetFeatureMask2 subgroup_partitioned_ext = 1ull << 9;
// VK_KHR_shader_fma: OpFmaKHR (SPV_KHR_fma) result widths. OpCapability FMAKHR
// does not distinguish widths, so each width has its own persistent bit and
// binary reflection derives them from the OpFmaKHR result types.
inline constexpr SpirvTargetFeatureMask2 shader_fma_float16 = 1ull << 10;
inline constexpr SpirvTargetFeatureMask2 shader_fma_float64 = 1ull << 11;
// VK_KHR_shader_bfloat16: shaderBFloat16DotProduct (BFloat16DotProductKHR with
// OpDot on bfloat16 vectors).
inline constexpr SpirvTargetFeatureMask2 shader_bfloat16_dot_product = 1ull << 12;
}// namespace target_feature_v2

inline constexpr SpirvTargetFeatureMask2 kKnownSpirvTargetFeatureMask2 =
    target_feature_v2::subgroup_shuffle_relative |
    target_feature_v2::subgroup_clustered |
    target_feature_v2::subgroup_quad |
    target_feature_v2::subgroup_rotate |
    target_feature_v2::subgroup_rotate_clustered |
    target_feature_v2::subgroup_quad_control |
    target_feature_v2::subgroup_uniform_control_flow |
    target_feature_v2::maximal_reconvergence |
    target_feature_v2::subgroup_clock |
    target_feature_v2::subgroup_partitioned_ext |
    target_feature_v2::shader_fma_float16 |
    target_feature_v2::shader_fma_float64 |
    target_feature_v2::shader_bfloat16_dot_product;

namespace target_feature_v2 {
inline constexpr SpirvTargetFeatureMask2 known_mask =
    kKnownSpirvTargetFeatureMask2;
}// namespace target_feature_v2

struct SpirvTargetFeatureDescription {
    SpirvTargetFeatureMask bit{};
    luisa::string_view name{};
};

inline constexpr std::array spirv_target_feature_descriptions{
    SpirvTargetFeatureDescription{target_feature::sampled_image_array_dynamic_indexing, "shaderSampledImageArrayDynamicIndexing"},
    SpirvTargetFeatureDescription{target_feature::sampled_image_array_non_uniform_indexing, "shaderSampledImageArrayNonUniformIndexing"},
    SpirvTargetFeatureDescription{target_feature::shader_resource_min_lod, "shaderResourceMinLod"},
    SpirvTargetFeatureDescription{target_feature::shader_buffer_float32_atomics, "shaderBufferFloat32Atomics"},
    SpirvTargetFeatureDescription{target_feature::shader_buffer_float32_atomic_add, "shaderBufferFloat32AtomicAdd"},
    SpirvTargetFeatureDescription{target_feature::shader_buffer_float32_atomic_min_max, "shaderBufferFloat32AtomicMinMax"},
    SpirvTargetFeatureDescription{target_feature::shader_shared_float32_atomics, "shaderSharedFloat32Atomics"},
    SpirvTargetFeatureDescription{target_feature::shader_shared_float32_atomic_add, "shaderSharedFloat32AtomicAdd"},
    SpirvTargetFeatureDescription{target_feature::shader_shared_float32_atomic_min_max, "shaderSharedFloat32AtomicMinMax"},
    SpirvTargetFeatureDescription{target_feature::subgroup_basic, "subgroupBasic"},
    SpirvTargetFeatureDescription{target_feature::subgroup_vote, "subgroupVote"},
    SpirvTargetFeatureDescription{target_feature::subgroup_arithmetic, "subgroupArithmetic"},
    SpirvTargetFeatureDescription{target_feature::subgroup_ballot, "subgroupBallot"},
    SpirvTargetFeatureDescription{target_feature::subgroup_shuffle, "subgroupShuffle"},
    SpirvTargetFeatureDescription{target_feature::subgroup_extended_types, "shaderSubgroupExtendedTypes"},
    SpirvTargetFeatureDescription{target_feature::storage_image_read_without_format, "shaderStorageImageReadWithoutFormat"},
    SpirvTargetFeatureDescription{target_feature::storage_image_write_without_format, "shaderStorageImageWriteWithoutFormat"},
    SpirvTargetFeatureDescription{target_feature::shader_float8, "shaderFloat8"},
    SpirvTargetFeatureDescription{target_feature::shader_float16, "shaderFloat16"},
    SpirvTargetFeatureDescription{target_feature::shader_float64, "shaderFloat64"},
    SpirvTargetFeatureDescription{target_feature::shader_int8, "shaderInt8"},
    SpirvTargetFeatureDescription{target_feature::shader_int16, "shaderInt16"},
    SpirvTargetFeatureDescription{target_feature::shader_int64, "shaderInt64"},
    SpirvTargetFeatureDescription{target_feature::storage_buffer_8bit_access, "storageBuffer8BitAccess"},
    SpirvTargetFeatureDescription{target_feature::uniform_storage_buffer_8bit_access, "uniformAndStorageBuffer8BitAccess"},
    SpirvTargetFeatureDescription{target_feature::storage_buffer_16bit_access, "storageBuffer16BitAccess"},
    SpirvTargetFeatureDescription{target_feature::uniform_storage_buffer_16bit_access, "uniformAndStorageBuffer16BitAccess"},
    SpirvTargetFeatureDescription{target_feature::ray_query, "rayQuery"},
    SpirvTargetFeatureDescription{target_feature::sampler_anisotropy, "samplerAnisotropy"},
    SpirvTargetFeatureDescription{target_feature::shader_buffer_int64_atomics, "shaderBufferInt64Atomics"},
    SpirvTargetFeatureDescription{target_feature::shader_shared_int64_atomics, "shaderSharedInt64Atomics"},
    SpirvTargetFeatureDescription{target_feature::descriptor_indexing, "descriptorIndexing"},
    SpirvTargetFeatureDescription{target_feature::runtime_descriptor_array, "runtimeDescriptorArray"},
    SpirvTargetFeatureDescription{target_feature::descriptor_binding_partially_bound, "descriptorBindingPartiallyBound"},
    SpirvTargetFeatureDescription{target_feature::storage_buffer_array_non_uniform_indexing, "shaderStorageBufferArrayNonUniformIndexing"},
    SpirvTargetFeatureDescription{target_feature::descriptor_binding_sampled_image_update_after_bind, "descriptorBindingSampledImageUpdateAfterBind"},
    SpirvTargetFeatureDescription{target_feature::descriptor_binding_storage_buffer_update_after_bind, "descriptorBindingStorageBufferUpdateAfterBind"},
    SpirvTargetFeatureDescription{target_feature::storage_buffer_array_dynamic_indexing, "shaderStorageBufferArrayDynamicIndexing"},
    SpirvTargetFeatureDescription{target_feature::shader_device_clock, "shaderDeviceClock"},
    SpirvTargetFeatureDescription{target_feature::buffer_device_address, "bufferDeviceAddress"},
    SpirvTargetFeatureDescription{target_feature::shader_untyped_pointers, "shaderUntypedPointers"},
    SpirvTargetFeatureDescription{target_feature::cooperative_vector, "cooperativeVector"},
    SpirvTargetFeatureDescription{target_feature::shader_bfloat16, "shaderBFloat16Type"},
    SpirvTargetFeatureDescription{target_feature::shader_fma_float32, "shaderFmaFloat32"},
    SpirvTargetFeatureDescription{target_feature::shader_64bit_indexing, "shader64BitIndexing"},
    SpirvTargetFeatureDescription{target_feature::shader_uniform_buffer_unsized_array, "shaderUniformBufferUnsizedArray"},
    SpirvTargetFeatureDescription{target_feature::shader_long_vector, "shaderLongVector"},
    SpirvTargetFeatureDescription{target_feature::shader_subgroup_partitioned, "shaderSubgroupPartitioned"},
    SpirvTargetFeatureDescription{target_feature::shader_split_barrier, "shaderSplitBarrier"},
    SpirvTargetFeatureDescription{target_feature::shader_ocp_microscaling_types, "shaderOCPMicroscalingTypes"},
    SpirvTargetFeatureDescription{target_feature::shader_constant_data, "shaderConstantData"},
    SpirvTargetFeatureDescription{target_feature::shader_abort, "shaderAbort"},
    SpirvTargetFeatureDescription{target_feature::ray_tracing_opacity_micromap, "rayTracingOpacityMicromapExecutionMode"},
    SpirvTargetFeatureDescription{target_feature::shader_mixed_float_dot_product_float16_acc_float32, "shaderMixedFloatDotProductFloat16AccFloat32"},
    SpirvTargetFeatureDescription{target_feature::shader_replicated_composites, "shaderReplicatedComposites"},
    SpirvTargetFeatureDescription{target_feature::shader_expect_assume, "shaderExpectAssume"},
      SpirvTargetFeatureDescription{target_feature::denorm_preserve_float32, "shaderDenormPreserveFloat32"},
      SpirvTargetFeatureDescription{target_feature::denorm_flush_float32, "shaderDenormFlushToZeroFloat32"},
      SpirvTargetFeatureDescription{target_feature::shader_integer_dot_product, "shaderIntegerDotProduct"},
      SpirvTargetFeatureDescription{target_feature::cooperative_matrix, "cooperativeMatrix"},
 SpirvTargetFeatureDescription{target_feature::shader_buffer_float64_atomics, "shaderBufferFloat64Atomics"},
 SpirvTargetFeatureDescription{target_feature::shader_buffer_float64_atomic_add, "shaderBufferFloat64AtomicAdd"},
 SpirvTargetFeatureDescription{target_feature::cooperative_vector_ext, "cooperativeVectorEXT"},};

[[nodiscard]] constexpr luisa::string_view spirv_target_feature_name(
    SpirvTargetFeatureMask bit) noexcept {
    for (auto feature : spirv_target_feature_descriptions) {
        if (feature.bit == bit) { return feature.name; }
    }
    return {};
}

struct SpirvTargetFeatureList {
    std::array<SpirvTargetFeatureDescription,
               spirv_target_feature_descriptions.size()>
        features{};
    std::size_t count{};
    SpirvTargetFeatureMask unknown_bits{};

    [[nodiscard]] constexpr auto begin() const noexcept {
        return features.begin();
    }
    [[nodiscard]] constexpr auto end() const noexcept {
        return features.begin() + count;
    }
};

[[nodiscard]] constexpr SpirvTargetFeatureList list_spirv_target_features(
    SpirvTargetFeatureMask mask) noexcept {
    SpirvTargetFeatureList result{
        .unknown_bits = mask & ~target_feature::known_mask};
    for (auto feature : spirv_target_feature_descriptions) {
        if ((mask & feature.bit) != 0u) {
            result.features[result.count++] = feature;
        }
    }
    return result;
}

struct SpirvTargetFeatureRequirementCheck {
    SpirvTargetFeatureMask unknown_required_bits{};
    SpirvTargetFeatureMask missing_required_bits{};

    [[nodiscard]] constexpr explicit operator bool() const noexcept {
        return unknown_required_bits == 0u &&
               missing_required_bits == 0u;
    }
};

[[nodiscard]] constexpr SpirvTargetFeatureRequirementCheck
check_spirv_target_feature_requirements(
    SpirvTargetFeatureMask required,
    SpirvTargetFeatureMask enabled) noexcept {
    auto known_required = required & target_feature::known_mask;
    return {
        .unknown_required_bits = required & ~target_feature::known_mask,
        .missing_required_bits = known_required & ~enabled};
}

namespace detail {

[[nodiscard]] constexpr bool valid_spirv_target_feature_descriptions() noexcept {
    SpirvTargetFeatureMask described{};
    for (auto feature : spirv_target_feature_descriptions) {
        if (feature.bit == 0u ||
            (feature.bit & (feature.bit - 1u)) != 0u ||
            feature.name.empty() ||
            (described & feature.bit) != 0u) {
            return false;
        }
        described |= feature.bit;
    }
    return described == target_feature::known_mask;
}

}// namespace detail

static_assert(detail::valid_spirv_target_feature_descriptions());

struct SpirvTargetFeature2Description {
    SpirvTargetFeatureMask2 bit{};
    luisa::string_view name{};
};

inline constexpr std::array spirv_target_feature2_descriptions{
    SpirvTargetFeature2Description{target_feature_v2::subgroup_shuffle_relative, "subgroupShuffleRelative"},
    SpirvTargetFeature2Description{target_feature_v2::subgroup_clustered, "subgroupClustered"},
    SpirvTargetFeature2Description{target_feature_v2::subgroup_quad, "subgroupQuad"},
    SpirvTargetFeature2Description{target_feature_v2::subgroup_rotate, "subgroupRotate"},
    SpirvTargetFeature2Description{target_feature_v2::subgroup_rotate_clustered, "subgroupRotateClustered"},
    SpirvTargetFeature2Description{target_feature_v2::subgroup_quad_control, "subgroupQuadControl"},
    SpirvTargetFeature2Description{target_feature_v2::subgroup_uniform_control_flow, "subgroupUniformControlFlow"},
    SpirvTargetFeature2Description{target_feature_v2::maximal_reconvergence, "maximalReconvergence"},
    SpirvTargetFeature2Description{target_feature_v2::subgroup_clock, "shaderSubgroupClock"},
    SpirvTargetFeature2Description{target_feature_v2::subgroup_partitioned_ext, "shaderSubgroupPartitionedEXT"},
    SpirvTargetFeature2Description{target_feature_v2::shader_fma_float16, "shaderFmaFloat16"},
    SpirvTargetFeature2Description{target_feature_v2::shader_fma_float64, "shaderFmaFloat64"},
    SpirvTargetFeature2Description{target_feature_v2::shader_bfloat16_dot_product, "shaderBFloat16DotProduct"},};

[[nodiscard]] constexpr luisa::string_view spirv_target_feature2_name(
    SpirvTargetFeatureMask2 bit) noexcept {
    for (auto feature : spirv_target_feature2_descriptions) {
        if (feature.bit == bit) { return feature.name; }
    }
    return {};
}

[[nodiscard]] constexpr SpirvTargetFeatureMask2 unknown_target_feature_bits2(
    SpirvTargetFeatureMask2 mask) noexcept {
    return mask & ~kKnownSpirvTargetFeatureMask2;
}

struct SpirvTargetFeature2List {
    std::array<SpirvTargetFeature2Description,
               spirv_target_feature2_descriptions.size()>
        features{};
    std::size_t count{};
    SpirvTargetFeatureMask2 unknown_bits{};

    [[nodiscard]] constexpr auto begin() const noexcept {
        return features.begin();
    }
    [[nodiscard]] constexpr auto end() const noexcept {
        return features.begin() + count;
    }
};

[[nodiscard]] constexpr SpirvTargetFeature2List describe_target_feature_mask2(
    SpirvTargetFeatureMask2 mask) noexcept {
    SpirvTargetFeature2List result{
        .unknown_bits = unknown_target_feature_bits2(mask)};
    for (auto feature : spirv_target_feature2_descriptions) {
        if ((mask & feature.bit) != 0u) {
            result.features[result.count++] = feature;
        }
    }
    return result;
}

struct SpirvTargetFeatureRequirementCheck2 {
    SpirvTargetFeatureMask2 unknown_required_bits{};
    SpirvTargetFeatureMask2 missing_required_bits{};

    [[nodiscard]] constexpr explicit operator bool() const noexcept {
        return unknown_required_bits == 0u &&
               missing_required_bits == 0u;
    }
};

[[nodiscard]] constexpr SpirvTargetFeatureRequirementCheck2
check_spirv_target_feature_requirements2(
    SpirvTargetFeatureMask2 required,
    SpirvTargetFeatureMask2 enabled) noexcept {
    auto known_required = required & kKnownSpirvTargetFeatureMask2;
    return {
        .unknown_required_bits = unknown_target_feature_bits2(required),
        .missing_required_bits = known_required & ~enabled};
}

namespace detail {

[[nodiscard]] constexpr bool valid_spirv_target_feature2_descriptions() noexcept {
    SpirvTargetFeatureMask2 described{};
    for (auto feature : spirv_target_feature2_descriptions) {
        if (feature.bit == 0u ||
            (feature.bit & (feature.bit - 1u)) != 0u ||
            feature.name.empty() ||
            (described & feature.bit) != 0u) {
            return false;
        }
        described |= feature.bit;
    }
    return described == kKnownSpirvTargetFeatureMask2;
}

}// namespace detail

static_assert(detail::valid_spirv_target_feature2_descriptions());

}// namespace lc::spirv
