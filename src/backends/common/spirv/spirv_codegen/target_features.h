#pragma once

#include <cstdint>

#include <luisa/xir/op.h>

#include "../../shader_cost/shader_cost_types.h"
#include "target_feature_mask.h"

namespace lc::spirv {

// This is a code-generation preference, not a Vulkan feature bit. Keep the
// physical/logical-device feature snapshot truthful and let the Vulkan
// backend select this policy independently from extension enablement.
enum class SpirvBufferFloat32AtomicRmwPolicy : uint8_t {
    NATIVE_IF_SUPPORTED,
    PREFER_WORD_CAS,
};

// How `xir::ArithmeticOp::ROUND` is lowered.
//
// GLSL.std.450 `Round` is the single-instruction form, but its tie-breaking
// direction is implementation-defined by that specification and at least one
// shipping driver rounds halves to even. XIR ROUND has the C `round()` contract
// (halves away from zero, signed zero preserved), so the portable sequence stays
// the default and the native form is an explicit, per-device codegen policy that
// only a qualified device may select.
//
// Like the float-atomic policy above this is a code-generation preference, not a
// Vulkan feature bit: it must be part of the shader cache identity.
enum class SpirvRoundPolicy : uint8_t {
    PORTABLE_SEQUENCE,
    NATIVE_GLSL_ROUND,
};

// These bits describe features enabled on the target logical device, not just
// features supported by its physical device. For features represented here,
// codegen may emit optional SPIR-V instructions and capabilities only when the
// corresponding bit is true.
struct SpirvTargetFeatures {
    // Cost-model architecture profile derived from the physical device.
    lc::cost::TargetArchProfile profile{lc::cost::TargetArchProfile::GenericGPU};
    bool sampled_image_array_dynamic_indexing{false};
    bool sampled_image_array_non_uniform_indexing{false};
    bool sampler_anisotropy{false};
    bool shader_resource_min_lod{false};
    bool storage_image_read_without_format{false};
    bool storage_image_write_without_format{false};
    bool ray_query{false};
    // KHR spelling of VK_KHR_opacity_micromap: ray-query modules also declare the
    // OpacityMicromapIdKHR execution mode.
    bool ray_tracing_opacity_micromap{false};
    bool shader_float8{false};
    bool shader_bfloat16{false};
    bool shader_float16{false};
    bool shader_float64{false};
    bool shader_int8{false};
    bool shader_int16{false};
    bool shader_int64{false};
    bool storage_buffer_8bit_access{false};
    bool uniform_storage_buffer_8bit_access{false};
    bool storage_buffer_16bit_access{false};
    bool uniform_storage_buffer_16bit_access{false};
    bool shader_buffer_float32_atomics{false};
    bool shader_buffer_float32_atomic_add{false};
    bool shader_buffer_float32_atomic_min_max{false};
    bool shader_shared_float32_atomics{false};
    bool shader_shared_float32_atomic_add{false};
    bool shader_shared_float32_atomic_min_max{false};
    bool subgroup_basic{false};
    bool subgroup_vote{false};
    bool subgroup_arithmetic{false};
    bool subgroup_ballot{false};
    bool subgroup_shuffle{false};
    bool subgroup_extended_types{false};
    bool shader_buffer_int64_atomics{false};
    bool shader_shared_int64_atomics{false};
    // Float64 atomics: SPIR-V has no float compare-exchange at any width, and
    // Vulkan logical addressing forbids the pointer bit-cast a 64-bit integer
    // alias would need, so a typed float64 element can only be updated through
    // these native forms. Each is a separate device feature.
    bool shader_buffer_float64_atomics{false};
    bool shader_buffer_float64_atomic_add{false};
    bool descriptor_indexing{false};
    bool runtime_descriptor_array{false};
    bool descriptor_binding_partially_bound{false};
    bool storage_buffer_array_non_uniform_indexing{false};
    bool descriptor_binding_sampled_image_update_after_bind{false};
    bool descriptor_binding_storage_buffer_update_after_bind{false};
    bool storage_buffer_array_dynamic_indexing{false};
    bool shader_device_clock{false};
    bool buffer_device_address{false};
    bool shader_untyped_pointers{false};
    bool cooperative_vector{false};
    // VK_EXT_cooperative_vector: independent from the NV extension above; an
    // EXT module must never be validated against an NV-only device mask or vice
    // versa.
    bool cooperative_vector_ext{false};
    // Optional shader capability extensions (VK_KHR/EXT_shader_*). Codegen may
    // only emit their instructions and OpCapability declarations when the
    // matching bit is true; see vk/vk_shader_capabilities.h for the negotiated
    // extension state that produces them.
    bool shader_fma_float32{false};
    bool shader_64bit_indexing{false};
    bool shader_uniform_buffer_unsized_array{false};
    bool shader_long_vector{false};
    bool shader_subgroup_partitioned{false};
    bool shader_split_barrier{false};
    bool shader_ocp_microscaling_types{false};
    bool shader_constant_data{false};
    bool shader_abort{false};
    bool shader_mixed_float_dot_product_float16_acc_float32{false};
    // VK_EXT_shader_replicated_composites: the shader builder may lower an exact
    // splat constant/construct to a single replicated-composite instruction.
    bool shader_replicated_composites{false};
    // VK_KHR_shader_expect_assume: OpExpectKHR / OpAssumeTrueKHR may be
    // emitted for both the backend-owned dispatch-bounds predicate and
    // user-level dsl::expect / dsl::assume hints.
    bool shader_expect_assume{false};
    // Vulkan float controls for 32-bit floats: the device reports
    // shaderDenormPreserveFloat32 / shaderDenormFlushToZeroFloat32, i.e. a module
    // may declare the matching SPIR-V execution mode. When neither is supported
    // the codegen declares none and the driver default applies.
    bool denorm_preserve_float32{false};
    bool denorm_flush_float32{false};
    // VK_KHR_shader_integer_dot_product (core in Vulkan 1.3): the device
    // reported shaderIntegerDotProduct == VK_TRUE, so a module may declare
    // DotProductKHR/DotProductInput4x8BitPackedKHR and emit OpSDot/OpUDot/
    // OpSUDot with PackedVectorFormat4x8Bit. When it is false, integer dot
    // products lower to the portable exact bitfield sequence instead.
    bool shader_integer_dot_product{false};
    // VK_KHR_cooperative_matrix / VK_NV_cooperative_matrix: the logical device
    // enabled cooperativeMatrix, so a module may declare CooperativeMatrixKHR
    // (or CooperativeMatrixNV) and use the OpTypeCooperativeMatrix*/
    // OpCooperativeMatrix* instructions.
    bool cooperative_matrix{false};
    bool fragment_shader_barycentric{false};
    bool geometry_shader{false};
    bool sample_rate_shading{false};
    bool vertex_pipeline_stores_and_atomics{false};
    bool fragment_stores_and_atomics{false};
    bool shader_demote_to_helper_invocation{false};
    // Second persistent mask (SpirvTargetFeatureMask2): subgroup operations
    // and execution-mode policies that have no bit left in the v1 mask.
    bool subgroup_shuffle_relative{false};
    bool subgroup_clustered{false};
    bool subgroup_quad{false};
    bool subgroup_rotate{false};
    bool subgroup_rotate_clustered{false};
    bool subgroup_quad_control{false};
    bool subgroup_uniform_control_flow{false};
    bool maximal_reconvergence{false};
    bool subgroup_clock{false};
    bool subgroup_partitioned_ext{false};
    // Width-specific OpFmaKHR requirements (v2 mask bits 10/11).
    bool shader_fma_float16{false};
    bool shader_fma_float64{false};
    // Native BFloat16DotProductKHR OpDot (v2 mask bit 12).
    bool shader_bfloat16_dot_product{false};
    SpirvBufferFloat32AtomicRmwPolicy buffer_float32_atomic_rmw_policy{
        SpirvBufferFloat32AtomicRmwPolicy::NATIVE_IF_SUPPORTED};
    // Default to the contract-preserving portable sequence; see SpirvRoundPolicy.
    SpirvRoundPolicy round_policy{SpirvRoundPolicy::PORTABLE_SEQUENCE};

    [[nodiscard]] constexpr SpirvTargetFeatureMask enabled_mask() const noexcept {
        SpirvTargetFeatureMask mask{};
        auto enable = [&mask](bool enabled,
                              SpirvTargetFeatureMask bit) noexcept {
            if (enabled) { mask |= bit; }
        };
        enable(sampled_image_array_dynamic_indexing,
               target_feature::sampled_image_array_dynamic_indexing);
        enable(sampled_image_array_non_uniform_indexing,
               target_feature::sampled_image_array_non_uniform_indexing);
        enable(shader_resource_min_lod,
               target_feature::shader_resource_min_lod);
        enable(shader_buffer_float32_atomics,
               target_feature::shader_buffer_float32_atomics);
        enable(shader_buffer_float32_atomic_add,
               target_feature::shader_buffer_float32_atomic_add);
        enable(shader_buffer_float32_atomic_min_max,
               target_feature::shader_buffer_float32_atomic_min_max);
        enable(shader_shared_float32_atomics,
               target_feature::shader_shared_float32_atomics);
        enable(shader_shared_float32_atomic_add,
               target_feature::shader_shared_float32_atomic_add);
        enable(shader_shared_float32_atomic_min_max,
               target_feature::shader_shared_float32_atomic_min_max);
        enable(subgroup_basic, target_feature::subgroup_basic);
        enable(subgroup_vote, target_feature::subgroup_vote);
        enable(subgroup_arithmetic, target_feature::subgroup_arithmetic);
        enable(subgroup_ballot, target_feature::subgroup_ballot);
        enable(subgroup_shuffle, target_feature::subgroup_shuffle);
        enable(subgroup_extended_types,
               target_feature::subgroup_extended_types);
        enable(storage_image_read_without_format,
               target_feature::storage_image_read_without_format);
        enable(storage_image_write_without_format,
               target_feature::storage_image_write_without_format);
        enable(shader_float8, target_feature::shader_float8);
        enable(shader_bfloat16, target_feature::shader_bfloat16);
        enable(shader_float16, target_feature::shader_float16);
        enable(shader_float64, target_feature::shader_float64);
        enable(shader_int8, target_feature::shader_int8);
        enable(shader_int16, target_feature::shader_int16);
        enable(shader_int64, target_feature::shader_int64);
        enable(storage_buffer_8bit_access,
               target_feature::storage_buffer_8bit_access);
        enable(uniform_storage_buffer_8bit_access,
               target_feature::uniform_storage_buffer_8bit_access);
        enable(storage_buffer_16bit_access,
               target_feature::storage_buffer_16bit_access);
        enable(uniform_storage_buffer_16bit_access,
               target_feature::uniform_storage_buffer_16bit_access);
        enable(ray_query, target_feature::ray_query);
        enable(ray_tracing_opacity_micromap,
               target_feature::ray_tracing_opacity_micromap);
        enable(sampler_anisotropy, target_feature::sampler_anisotropy);
        enable(shader_buffer_int64_atomics,
               target_feature::shader_buffer_int64_atomics);
        enable(shader_shared_int64_atomics,
               target_feature::shader_shared_int64_atomics);
        enable(shader_buffer_float64_atomics,
               target_feature::shader_buffer_float64_atomics);
        enable(shader_buffer_float64_atomic_add,
               target_feature::shader_buffer_float64_atomic_add);
        enable(descriptor_indexing, target_feature::descriptor_indexing);
        enable(runtime_descriptor_array,
               target_feature::runtime_descriptor_array);
        enable(descriptor_binding_partially_bound,
               target_feature::descriptor_binding_partially_bound);
        enable(storage_buffer_array_non_uniform_indexing,
               target_feature::storage_buffer_array_non_uniform_indexing);
        enable(descriptor_binding_sampled_image_update_after_bind,
               target_feature::descriptor_binding_sampled_image_update_after_bind);
        enable(descriptor_binding_storage_buffer_update_after_bind,
               target_feature::descriptor_binding_storage_buffer_update_after_bind);
        enable(storage_buffer_array_dynamic_indexing,
               target_feature::storage_buffer_array_dynamic_indexing);
        enable(shader_device_clock, target_feature::shader_device_clock);
        enable(buffer_device_address,
               target_feature::buffer_device_address);
        enable(shader_untyped_pointers,
               target_feature::shader_untyped_pointers);
        enable(cooperative_vector,
               target_feature::cooperative_vector);
        enable(cooperative_vector_ext,
               target_feature::cooperative_vector_ext);
        enable(shader_fma_float32,
               target_feature::shader_fma_float32);
        enable(shader_64bit_indexing,
               target_feature::shader_64bit_indexing);
        enable(shader_uniform_buffer_unsized_array,
               target_feature::shader_uniform_buffer_unsized_array);
        enable(shader_long_vector,
               target_feature::shader_long_vector);
        enable(shader_subgroup_partitioned,
               target_feature::shader_subgroup_partitioned);
        enable(shader_split_barrier,
               target_feature::shader_split_barrier);
        enable(shader_ocp_microscaling_types,
               target_feature::shader_ocp_microscaling_types);
        enable(shader_constant_data,
               target_feature::shader_constant_data);
        enable(shader_abort,
               target_feature::shader_abort);
        enable(shader_mixed_float_dot_product_float16_acc_float32,
               target_feature::shader_mixed_float_dot_product_float16_acc_float32);
        enable(shader_replicated_composites,
               target_feature::shader_replicated_composites);
        enable(shader_expect_assume,
               target_feature::shader_expect_assume);
        enable(denorm_preserve_float32,
               target_feature::denorm_preserve_float32);
        enable(denorm_flush_float32,
               target_feature::denorm_flush_float32);
        enable(shader_integer_dot_product,
               target_feature::shader_integer_dot_product);
        enable(cooperative_matrix,
               target_feature::cooperative_matrix);
        return mask;
    }

    [[nodiscard]] constexpr SpirvRasterFeatureMask enabled_raster_mask() const noexcept {
        return (fragment_shader_barycentric ? raster_feature::kFragmentShaderBarycentric : 0u) |
               (geometry_shader ? raster_feature::kGeometryShader : 0u) |
               (sample_rate_shading ? raster_feature::kSampleRateShading : 0u) |
               (vertex_pipeline_stores_and_atomics ? raster_feature::kVertexPipelineStoresAndAtomics : 0u) |
               (fragment_stores_and_atomics ? raster_feature::kFragmentStoresAndAtomics : 0u) |
               (shader_demote_to_helper_invocation ? raster_feature::kShaderDemoteToHelperInvocation : 0u);
    }

    [[nodiscard]] constexpr SpirvTargetFeatureMask2 enabled_mask2() const noexcept {
        SpirvTargetFeatureMask2 mask{};
        auto enable = [&mask](bool enabled,
                              SpirvTargetFeatureMask2 bit) noexcept {
            if (enabled) { mask |= bit; }
        };
        enable(subgroup_shuffle_relative,
               target_feature_v2::subgroup_shuffle_relative);
        enable(subgroup_clustered,
               target_feature_v2::subgroup_clustered);
        enable(subgroup_quad,
               target_feature_v2::subgroup_quad);
        enable(subgroup_rotate,
               target_feature_v2::subgroup_rotate);
        enable(subgroup_rotate_clustered,
               target_feature_v2::subgroup_rotate_clustered);
        enable(subgroup_quad_control,
               target_feature_v2::subgroup_quad_control);
        enable(subgroup_uniform_control_flow,
               target_feature_v2::subgroup_uniform_control_flow);
        enable(maximal_reconvergence,
               target_feature_v2::maximal_reconvergence);
        enable(subgroup_clock,
               target_feature_v2::subgroup_clock);
        enable(subgroup_partitioned_ext,
               target_feature_v2::subgroup_partitioned_ext);
        enable(shader_fma_float16,
               target_feature_v2::shader_fma_float16);
        enable(shader_fma_float64,
               target_feature_v2::shader_fma_float64);
        enable(shader_bfloat16_dot_product,
               target_feature_v2::shader_bfloat16_dot_product);
        return mask;
    }

    constexpr void apply_enabled_mask2(
        SpirvTargetFeatureMask2 mask) noexcept {
        auto has = [mask](SpirvTargetFeatureMask2 bit) noexcept {
            return (mask & bit) != 0u;
        };
        subgroup_shuffle_relative =
            has(target_feature_v2::subgroup_shuffle_relative);
        subgroup_clustered =
            has(target_feature_v2::subgroup_clustered);
        subgroup_quad =
            has(target_feature_v2::subgroup_quad);
        subgroup_rotate =
            has(target_feature_v2::subgroup_rotate);
        subgroup_rotate_clustered =
            has(target_feature_v2::subgroup_rotate_clustered);
        subgroup_quad_control =
            has(target_feature_v2::subgroup_quad_control);
        subgroup_uniform_control_flow =
            has(target_feature_v2::subgroup_uniform_control_flow);
        maximal_reconvergence =
            has(target_feature_v2::maximal_reconvergence);
        subgroup_clock =
            has(target_feature_v2::subgroup_clock);
        subgroup_partitioned_ext =
            has(target_feature_v2::subgroup_partitioned_ext);
        shader_fma_float16 =
            has(target_feature_v2::shader_fma_float16);
        shader_fma_float64 =
            has(target_feature_v2::shader_fma_float64);
        shader_bfloat16_dot_product =
            has(target_feature_v2::shader_bfloat16_dot_product);
    }

    [[nodiscard]] static constexpr SpirvTargetFeatures from_enabled_mask2(
        SpirvTargetFeatureMask2 mask2) noexcept {
        SpirvTargetFeatures features{};
        features.apply_enabled_mask2(mask2);
        return features;
    }

    [[nodiscard]] static constexpr SpirvTargetFeatures from_enabled_mask(
        SpirvTargetFeatureMask mask, SpirvRasterFeatureMask raster,
        SpirvTargetFeatureMask2 mask2) noexcept {
        auto features = from_enabled_mask(mask, raster);
        features.apply_enabled_mask2(mask2);
        return features;
    }

    [[nodiscard]] static constexpr SpirvTargetFeatures from_enabled_mask(
        SpirvTargetFeatureMask mask, SpirvRasterFeatureMask raster = 0u) noexcept {
        auto has = [mask](SpirvTargetFeatureMask bit) noexcept {
            return (mask & bit) != 0u;
        };
        return {
            .sampled_image_array_dynamic_indexing =
                has(target_feature::sampled_image_array_dynamic_indexing),
            .sampled_image_array_non_uniform_indexing =
                has(target_feature::sampled_image_array_non_uniform_indexing),
            .sampler_anisotropy = has(target_feature::sampler_anisotropy),
            .shader_resource_min_lod =
                has(target_feature::shader_resource_min_lod),
            .storage_image_read_without_format =
                has(target_feature::storage_image_read_without_format),
            .storage_image_write_without_format =
                has(target_feature::storage_image_write_without_format),
            .ray_query = has(target_feature::ray_query),
            .ray_tracing_opacity_micromap =
                has(target_feature::ray_tracing_opacity_micromap),
            .shader_float8 = has(target_feature::shader_float8),
            .shader_bfloat16 = has(target_feature::shader_bfloat16),
            .shader_float16 = has(target_feature::shader_float16),
            .shader_float64 = has(target_feature::shader_float64),
            .shader_int8 = has(target_feature::shader_int8),
            .shader_int16 = has(target_feature::shader_int16),
            .shader_int64 = has(target_feature::shader_int64),
            .storage_buffer_8bit_access =
                has(target_feature::storage_buffer_8bit_access),
            .uniform_storage_buffer_8bit_access =
                has(target_feature::uniform_storage_buffer_8bit_access),
            .storage_buffer_16bit_access =
                has(target_feature::storage_buffer_16bit_access),
            .uniform_storage_buffer_16bit_access =
                has(target_feature::uniform_storage_buffer_16bit_access),
            .shader_buffer_float32_atomics =
                has(target_feature::shader_buffer_float32_atomics),
            .shader_buffer_float32_atomic_add =
                has(target_feature::shader_buffer_float32_atomic_add),
            .shader_buffer_float32_atomic_min_max =
                has(target_feature::shader_buffer_float32_atomic_min_max),
            .shader_shared_float32_atomics =
                has(target_feature::shader_shared_float32_atomics),
            .shader_shared_float32_atomic_add =
                has(target_feature::shader_shared_float32_atomic_add),
            .shader_shared_float32_atomic_min_max =
                has(target_feature::shader_shared_float32_atomic_min_max),
            .subgroup_basic = has(target_feature::subgroup_basic),
            .subgroup_vote = has(target_feature::subgroup_vote),
            .subgroup_arithmetic = has(target_feature::subgroup_arithmetic),
            .subgroup_ballot = has(target_feature::subgroup_ballot),
            .subgroup_shuffle = has(target_feature::subgroup_shuffle),
            .subgroup_extended_types =
                has(target_feature::subgroup_extended_types),
            .shader_buffer_int64_atomics =
                has(target_feature::shader_buffer_int64_atomics),
            .shader_shared_int64_atomics =
                has(target_feature::shader_shared_int64_atomics),
            .shader_buffer_float64_atomics =
                has(target_feature::shader_buffer_float64_atomics),
            .shader_buffer_float64_atomic_add =
                has(target_feature::shader_buffer_float64_atomic_add),
            .descriptor_indexing = has(target_feature::descriptor_indexing),
            .runtime_descriptor_array =
                has(target_feature::runtime_descriptor_array),
            .descriptor_binding_partially_bound =
                has(target_feature::descriptor_binding_partially_bound),
            .storage_buffer_array_non_uniform_indexing =
                has(target_feature::storage_buffer_array_non_uniform_indexing),
            .descriptor_binding_sampled_image_update_after_bind =
                has(target_feature::descriptor_binding_sampled_image_update_after_bind),
            .descriptor_binding_storage_buffer_update_after_bind =
                has(target_feature::descriptor_binding_storage_buffer_update_after_bind),
            .storage_buffer_array_dynamic_indexing =
                has(target_feature::storage_buffer_array_dynamic_indexing),
            .shader_device_clock =
                has(target_feature::shader_device_clock),
            .buffer_device_address =
                has(target_feature::buffer_device_address),
            .shader_untyped_pointers =
                has(target_feature::shader_untyped_pointers),
            .cooperative_vector =
                has(target_feature::cooperative_vector),
            .cooperative_vector_ext =
                has(target_feature::cooperative_vector_ext),
            .shader_fma_float32 =
                has(target_feature::shader_fma_float32),
            .shader_64bit_indexing =
                has(target_feature::shader_64bit_indexing),
            .shader_uniform_buffer_unsized_array =
                has(target_feature::shader_uniform_buffer_unsized_array),
            .shader_long_vector =
                has(target_feature::shader_long_vector),
            .shader_subgroup_partitioned =
                has(target_feature::shader_subgroup_partitioned),
            .shader_split_barrier =
                has(target_feature::shader_split_barrier),
            .shader_ocp_microscaling_types =
                has(target_feature::shader_ocp_microscaling_types),
            .shader_constant_data =
                has(target_feature::shader_constant_data),
            .shader_abort =
                has(target_feature::shader_abort),
            .shader_mixed_float_dot_product_float16_acc_float32 =
                has(target_feature::shader_mixed_float_dot_product_float16_acc_float32),
            .shader_replicated_composites =
                has(target_feature::shader_replicated_composites),
            .shader_expect_assume =
                  has(target_feature::shader_expect_assume),
              .denorm_preserve_float32 =
                  has(target_feature::denorm_preserve_float32),
              .denorm_flush_float32 =
                  has(target_feature::denorm_flush_float32),
              .shader_integer_dot_product =
                  has(target_feature::shader_integer_dot_product),
            .cooperative_matrix = has(target_feature::cooperative_matrix),
            .fragment_shader_barycentric = (raster & raster_feature::kFragmentShaderBarycentric) != 0u,
            .geometry_shader = (raster & raster_feature::kGeometryShader) != 0u,
            .sample_rate_shading = (raster & raster_feature::kSampleRateShading) != 0u,
            .vertex_pipeline_stores_and_atomics = (raster & raster_feature::kVertexPipelineStoresAndAtomics) != 0u,
            .fragment_stores_and_atomics = (raster & raster_feature::kFragmentStoresAndAtomics) != 0u,
            .shader_demote_to_helper_invocation = (raster & raster_feature::kShaderDemoteToHelperInvocation) != 0u};
    }
};

enum class SpirvFloatAtomicStorage : uint8_t {
    BUFFER,
    SHARED,
};

enum class SpirvFloatAtomicImplementation : uint8_t {
    // Integer-proxy lowerings: the atomic is issued against an integer view of
    // the same storage. For a uint32 word-ABI Buffer that view is the buffer
    // itself; for typed float64 storage it is one bit-cast uint64 alias of the
    // 8-byte element. Both are exact because the proxy has the element's width.
    WORD_EXCHANGE,
    WORD_COMPARE_EXCHANGE,
    WORD_CAS,
    NATIVE_EXCHANGE,
    NATIVE_ADD,
    NATIVE_MIN_MAX,
    UNSUPPORTED_WIDTH,
    UNSUPPORTED_OPERATION,
    UNSUPPORTED_REPRESENTATION,
    UNSUPPORTED_FEATURE,
    // No negotiated target feature can make this form legal (the SPIR-V or
    // Vulkan contract itself has no such operation for the element type).
    UNSUPPORTED_EXTENSION,
};

[[nodiscard]] constexpr SpirvFloatAtomicImplementation plan_spirv_float_atomic(
    luisa::compute::xir::AtomicOp op, uint32_t bit_width,
    SpirvFloatAtomicStorage storage,
    SpirvTargetFeatures features) noexcept {
    namespace xir = luisa::compute::xir;
    if (bit_width == 64u) {
        // SPIR-V has no float compare-exchange at any width, and Vulkan's
        // logical addressing forbids the pointer bit-cast that a 64-bit integer
        // alias would need ("Instruction may not have a logical pointer
        // operand"), so a typed float64 element can only be updated through the
        // native float64 forms of VK_EXT_shader_atomic_float. This backend
        // negotiates the buffer features only; shared float64 atomics have no
        // capable device in the supported set and fail closed.
        if (storage != SpirvFloatAtomicStorage::BUFFER) {
            // No shared float64 atomic feature is negotiated by this backend.
            return SpirvFloatAtomicImplementation::UNSUPPORTED_EXTENSION;
        }
        auto native_exchange = features.shader_buffer_float64_atomics;
        auto native_add = features.shader_buffer_float64_atomic_add;

        switch (op) {
            case xir::AtomicOp::EXCHANGE:
                return native_exchange ?
                           SpirvFloatAtomicImplementation::NATIVE_EXCHANGE :
                           SpirvFloatAtomicImplementation::UNSUPPORTED_FEATURE;
            case xir::AtomicOp::FETCH_ADD:
            case xir::AtomicOp::FETCH_SUB:
                return native_add ?
                           SpirvFloatAtomicImplementation::NATIVE_ADD :
                           SpirvFloatAtomicImplementation::UNSUPPORTED_FEATURE;
            case xir::AtomicOp::COMPARE_EXCHANGE:
            case xir::AtomicOp::FETCH_MIN:
            case xir::AtomicOp::FETCH_MAX:
                // Compare-exchange has no float SPIR-V form, and the float64
                // min/max form of SPV_EXT_shader_atomic_float_min_max is not
                // negotiable through a target feature here (no driver in the
                // supported set exposes it).
                return SpirvFloatAtomicImplementation::UNSUPPORTED_EXTENSION;
            default:
                return SpirvFloatAtomicImplementation::UNSUPPORTED_OPERATION;
        }
    }
    if (bit_width != 32u) {
        return SpirvFloatAtomicImplementation::UNSUPPORTED_WIDTH;
    }
    if (storage == SpirvFloatAtomicStorage::BUFFER) {
        switch (op) {
            case xir::AtomicOp::EXCHANGE:
                return features.shader_buffer_float32_atomics ?
                           SpirvFloatAtomicImplementation::NATIVE_EXCHANGE :
                           SpirvFloatAtomicImplementation::WORD_EXCHANGE;
            case xir::AtomicOp::COMPARE_EXCHANGE:
                return SpirvFloatAtomicImplementation::WORD_COMPARE_EXCHANGE;
            case xir::AtomicOp::FETCH_ADD:
            case xir::AtomicOp::FETCH_SUB:
                return features.buffer_float32_atomic_rmw_policy ==
                               SpirvBufferFloat32AtomicRmwPolicy::
                                   NATIVE_IF_SUPPORTED &&
                           features.shader_buffer_float32_atomic_add ?
                           SpirvFloatAtomicImplementation::NATIVE_ADD :
                           SpirvFloatAtomicImplementation::WORD_CAS;
            case xir::AtomicOp::FETCH_MIN:
            case xir::AtomicOp::FETCH_MAX:
                return features.buffer_float32_atomic_rmw_policy ==
                               SpirvBufferFloat32AtomicRmwPolicy::
                                   NATIVE_IF_SUPPORTED &&
                           features.shader_buffer_float32_atomic_min_max ?
                           SpirvFloatAtomicImplementation::NATIVE_MIN_MAX :
                           SpirvFloatAtomicImplementation::WORD_CAS;
            default:
                return SpirvFloatAtomicImplementation::UNSUPPORTED_OPERATION;
        }
    }
    switch (op) {
        case xir::AtomicOp::EXCHANGE:
            return features.shader_shared_float32_atomics ?
                       SpirvFloatAtomicImplementation::NATIVE_EXCHANGE :
                       SpirvFloatAtomicImplementation::UNSUPPORTED_FEATURE;
        case xir::AtomicOp::FETCH_ADD:
        case xir::AtomicOp::FETCH_SUB:
            return features.shader_shared_float32_atomic_add ?
                       SpirvFloatAtomicImplementation::NATIVE_ADD :
                       SpirvFloatAtomicImplementation::UNSUPPORTED_FEATURE;
        case xir::AtomicOp::FETCH_MIN:
        case xir::AtomicOp::FETCH_MAX:
            return features.shader_shared_float32_atomic_min_max ?
                       SpirvFloatAtomicImplementation::NATIVE_MIN_MAX :
                       SpirvFloatAtomicImplementation::UNSUPPORTED_FEATURE;
        case xir::AtomicOp::COMPARE_EXCHANGE:
            return SpirvFloatAtomicImplementation::UNSUPPORTED_REPRESENTATION;
        default:
            return SpirvFloatAtomicImplementation::UNSUPPORTED_OPERATION;
    }
}

// Plans solely from the enabled Vulkan feature bits. Atomic-buffer planning
// uses this to distinguish a required word fallback from a vendor preference:
// a typed int64 atomic in the same Buffer<T> must win over a word-CAS
// preference, while a genuinely unavailable native operation still conflicts.
[[nodiscard]] constexpr SpirvFloatAtomicImplementation
plan_spirv_float_atomic_capability_driven(
    luisa::compute::xir::AtomicOp op, uint32_t bit_width,
    SpirvFloatAtomicStorage storage,
    SpirvTargetFeatures features) noexcept {
    features.buffer_float32_atomic_rmw_policy =
        SpirvBufferFloat32AtomicRmwPolicy::NATIVE_IF_SUPPORTED;
    return plan_spirv_float_atomic(
        op, bit_width, storage, features);
}

[[nodiscard]] constexpr bool spirv_float_atomic_implementation_is_native(
    SpirvFloatAtomicImplementation implementation) noexcept {
    return implementation == SpirvFloatAtomicImplementation::NATIVE_EXCHANGE ||
           implementation == SpirvFloatAtomicImplementation::NATIVE_ADD ||
           implementation == SpirvFloatAtomicImplementation::NATIVE_MIN_MAX;
}

enum class SpirvAtomicBufferStoragePlan : uint8_t {
    TYPED,
    WORD,
    CONFLICT,
};

struct SpirvAtomicBufferStorageRequirements {
    bool contains_bool{false};
    bool requires_word_storage_layout{false};
    bool has_float32_word_fallback{false};
      bool prefers_float32_word_fallback{false};
      // A 64-bit atomic leaf: int64/uint64, and also float64, which lowers
      // through a 64-bit integer view of the same storage.
      bool has_int64_atomic{false};
};

[[nodiscard]] constexpr SpirvAtomicBufferStoragePlan
plan_spirv_atomic_buffer_storage(
    SpirvAtomicBufferStorageRequirements requirements) noexcept {
    auto requires_word = requirements.contains_bool ||
                         requirements.requires_word_storage_layout ||
                         requirements.has_float32_word_fallback;
    auto requires_typed = requirements.has_int64_atomic;
    if (requires_word && requires_typed) {
        return SpirvAtomicBufferStoragePlan::CONFLICT;
    }
    if (requires_typed) { return SpirvAtomicBufferStoragePlan::TYPED; }
    if (requires_word) { return SpirvAtomicBufferStoragePlan::WORD; }
    if (requirements.prefers_float32_word_fallback) {
        return SpirvAtomicBufferStoragePlan::WORD;
    }
    return SpirvAtomicBufferStoragePlan::TYPED;
}

}// namespace lc::spirv
