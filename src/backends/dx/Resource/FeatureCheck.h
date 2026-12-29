#pragma once
#include <d3dx12.h>

namespace lc::dx {

// Forward declaration
class Device;

/// FeatureCheck class for querying DirectX 12 GPU capabilities
/// This class provides a centralized way to check hardware feature support
/// including bindless binding, ray-tracing, wave operations, and cooperative vectors.
class FeatureCheck {
public:
    struct FeatureFlags {
        // Resource binding tier 3 is required for bindless (full tier 3 support)
        bool bindless_binding_supported : 1;
        // Ray-query support (Tier 1.1 or higher)
        bool raytracing_supported : 1;
        // DXR clustered geometry and PTLAS (Tier 2.0 or the standalone
        // ClustersAndPTLASSupported capability).
        bool cluster_acceleration_structure_supported : 1;
        // Wave/Warp operations support (WaveLaneCountMax > 0)
        bool wave_operation_supported : 1;
        // Enhanced barriers support (D3D12_OPTIONS12)
        bool enhanced_barriers_supported : 1;
        bool unrestricted_texture_copy : 1;
        bool barycentrics_supported : 1;
        // Mesh shader support (D3D12_OPTIONS7)
        bool mesh_shader_supported : 1;
        // Work graph support (D3D12_OPTIONS21)
        bool work_graph_supported : 1;
        // 64-bit integer atomics (`Int64ShaderOps`, SM 6.6+). The bit already
        // carries the shader-model requirement of the DXIL 64-bit atomic forms.
        bool int64_atomics_supported : 1;
        // 64-bit integer atomics on group-shared (TGSM) memory
        // (`AtomicInt64OnGroupSharedSupported`, SM 6.6+). Implies
        // `int64_atomics_supported`.
        bool int64_group_shared_atomics_supported : 1;
        // M4d-1: native 16-bit shader operations
        // (`D3D12_FEATURE_DATA_D3D12_OPTIONS4::Native16BitShaderOpsSupported`). The
        // DXIL `half`/`i16` arithmetic (and therefore every `Native16Bit` artifact)
        // needs it.
        bool native_16bit_supported : 1;
        // M4d-1: hardware double-precision shader operations
        // (`D3D12_FEATURE_DATA_D3D12_OPTIONS::DoublePrecisionFloatShaderOps`), i.e.
        // the `Float64` artifact requirement.
        bool float64_supported : 1;
        // Optional: additional flags for future expansion
    };

private:
    FeatureFlags _flags{};
    uint _wave_lane_count_min{0};
    uint _wave_lane_count_max{0};
    uint _wave_total_lane_count{0};
    D3D12_RAYTRACING_TIER _raytracing_tier{D3D12_RAYTRACING_TIER_NOT_SUPPORTED};
    D3D12_CONSERVATIVE_RASTERIZATION_TIER _conservative_raster_tier{D3D12_CONSERVATIVE_RASTERIZATION_TIER_NOT_SUPPORTED};
    D3D12_WORK_GRAPHS_TIER _work_graphs_tier{D3D12_WORK_GRAPHS_TIER_NOT_SUPPORTED};
    D3D12_WAVE_MMA_TIER _wave_mma_tier{D3D12_WAVE_MMA_TIER_NOT_SUPPORTED};
    D3D_SHADER_MODEL _highest_shader_model{D3D_SHADER_MODEL_6_0};
    // Raw capability bits, resolved against the probed shader model at the end of
    // `check()`.
    bool _int64_shader_ops{false};
    bool _int64_group_shared_atomics{false};

public:
    /// Constructor - initializes and queries all feature support from the device
    void check(Device const *device);

    /// Default constructor - all features marked as unsupported
    FeatureCheck() = default;

    [[nodiscard]] bool unrestricted_texture_copy() const noexcept {
        return _flags.unrestricted_texture_copy;
    }

    /// Check if bindless binding is supported (Resource Binding Tier 3)
    [[nodiscard]] bool bindless_binding_supported() const noexcept {
        return _flags.bindless_binding_supported;
    }

    /// Check if ray-query is supported (requires Raytracing Tier 1.1)
    [[nodiscard]] bool raytracing_supported() const noexcept {
        return _flags.raytracing_supported;
    }

    /// Check if DXR cluster acceleration structures are supported.
    [[nodiscard]] bool cluster_acceleration_structure_supported() const noexcept {
        return _flags.cluster_acceleration_structure_supported;
    }

    /// Check if wave/warp operations are supported
    [[nodiscard]] bool wave_operation_supported() const noexcept {
        return _flags.wave_operation_supported;
    }

    [[nodiscard]] bool barycentrics_supported() const noexcept { return _flags.barycentrics_supported; }

    /// Check if enhanced barriers are supported
    [[nodiscard]] bool enhanced_barriers_supported() const noexcept {
        return _flags.enhanced_barriers_supported;
    }

    /// Check if mesh shader is supported
    [[nodiscard]] bool mesh_shader_supported() const noexcept {
        return _flags.mesh_shader_supported;
    }

    /// Check if work graph is supported
    [[nodiscard]] bool work_graph_supported() const noexcept {
        return _flags.work_graph_supported;
    }

    /// Highest D3D12 shader model supported by the runtime and driver
    [[nodiscard]] D3D_SHADER_MODEL highest_shader_model() const noexcept {
        return _highest_shader_model;
    }

    /// Whether Shader Model 6.9 (native 8-bit integer scalar/buffer types) is supported
    [[nodiscard]] bool shader_model_6_9_supported() const noexcept {
        return static_cast<uint>(_highest_shader_model) >= 0x69u;
    }
    /// Whether Shader Model 6.8 (ranged WaveSize metadata tag 23) is supported
    [[nodiscard]] bool shader_model_6_8_supported() const noexcept {
        return static_cast<uint>(_highest_shader_model) >= 0x68u;
    }
    /// Whether Shader Model 6.6 (64-bit integer atomics) is supported
    bool shader_model_6_6_supported() const noexcept {
        return static_cast<uint>(_highest_shader_model) >= 0x66u;
    }
    /// Whether Shader Model 6.4 (the packed/half dot-product forms) is supported
    bool shader_model_6_4_supported() const noexcept {
        return static_cast<uint>(_highest_shader_model) >= 0x64u;
    }

    // -----------------------------------------------------------------------
    // M4d-1: exact artifact-feature reconciliation
    //
    // Every predicate below answers "can this device run a module that recorded the
    // matching `DxilTargetFeatureMask` bit?", so `ShaderSerializer` can reconcile a
    // persisted artifact against the active device without guessing.
    // -----------------------------------------------------------------------

    /// Native 8-bit integer scalar/buffer types (`Native8Bit`, SM 6.9+).
    [[nodiscard]] bool native_8bit_supported() const noexcept {
        return shader_model_6_9_supported();
    }
    /// Native 16-bit shader operations (`Native16Bit`).
    [[nodiscard]] bool native_16bit_supported() const noexcept {
        return _flags.native_16bit_supported;
    }
    /// Hardware double precision (`Float64`).
    [[nodiscard]] bool float64_supported() const noexcept {
        return _flags.float64_supported;
    }
    /// `dx.op.dot2AddHalf` (`Dot2AddHalf`): the SM 6.4 binary16 dot product. There is
    /// no dedicated D3D12 capability bit (verified against `d3d12.h`), so the shader
    /// model is the exact gate.
    [[nodiscard]] bool dot2_add_half_supported() const noexcept {
        return shader_model_6_4_supported();
    }
    /// `dx.op.dot4Add{I8,U8}Packed` (`Dot4AddPacked`): the SM 6.4 packed integer dot
    /// product, gated on the shader model for the same reason.
    [[nodiscard]] bool dot4_add_packed_supported() const noexcept {
        return shader_model_6_4_supported();
    }

    /// Whether SM 6.6 64-bit integer atomics on UAV memory are supported
    /// (`D3D12_FEATURE_DATA_D3D12_OPTIONS1::Int64ShaderOps` *and* SM 6.6).
    [[nodiscard]] bool int64_atomics_supported() const noexcept {
        return _flags.int64_atomics_supported;
    }

    /// Whether 64-bit integer atomics on group-shared (TGSM) memory are supported
    /// (`D3D12_FEATURE_DATA_D3D12_OPTIONS9::AtomicInt64OnGroupSharedSupported`).
    [[nodiscard]] bool int64_group_shared_atomics_supported() const noexcept {
        return _flags.int64_group_shared_atomics_supported;
    }

    /// Get minimum wave lane count
    [[nodiscard]] uint wave_lane_count_min() const noexcept {
        return _wave_lane_count_min;
    }

    /// Get maximum wave lane count
    [[nodiscard]] uint wave_lane_count_max() const noexcept {
        return _wave_lane_count_max;
    }

    /// Total lane count reported by D3D12_FEATURE_DATA_D3D12_OPTIONS1
    [[nodiscard]] uint wave_total_lane_count() const noexcept {
        return _wave_total_lane_count;
    }

    /// Wave matrix multiply-accumulate tier (D3D12_OPTIONS9)
    [[nodiscard]] D3D12_WAVE_MMA_TIER wave_mma_tier() const noexcept {
        return _wave_mma_tier;
    }

    [[nodiscard]] bool conservative_raster_supported() const noexcept {
        return _conservative_raster_tier != D3D12_CONSERVATIVE_RASTERIZATION_TIER_NOT_SUPPORTED;
    }

    /// Get ray-tracing tier level
    [[nodiscard]] D3D12_RAYTRACING_TIER raytracing_tier() const noexcept {
        return _raytracing_tier;
    }

    /// Get work graphs tier level
    [[nodiscard]] D3D12_WORK_GRAPHS_TIER work_graphs_tier() const noexcept {
        return _work_graphs_tier;
    }

    /// Get all feature flags as a struct
    [[nodiscard]] FeatureFlags &flags() noexcept {
        return _flags;
    }
};

}// namespace lc::dx
