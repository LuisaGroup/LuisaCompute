#include <Resource/FeatureCheck.h>
#include <DXRuntime/Device.h>
#include <luisa/core/logging.h>

namespace lc::dx {

void FeatureCheck::check(Device const *device) {
    if (!device || !device->device) {
        return;
    }

    auto d3d_device = device->device.Get();
    D3D12_FEATURE_DATA_D3D12_OPTIONS3 options3{};
    _flags.barycentrics_supported = SUCCEEDED(d3d_device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS3, &options3, sizeof(options3))) &&
                                    options3.BarycentricsSupported;

    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS13 caps{};
        _flags.unrestricted_texture_copy =
            SUCCEEDED(d3d_device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS13, &caps, sizeof(caps))) &&
            caps.UnrestrictedBufferTextureCopyPitchSupported;
    }

    // Check Resource Binding Tier for bindless support (Tier 3 required for full bindless)
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS options = {};
        HRESULT hr = d3d_device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &options, sizeof(options));
        _conservative_raster_tier = SUCCEEDED(hr) ? options.ConservativeRasterizationTier :
                                                   D3D12_CONSERVATIVE_RASTERIZATION_TIER_NOT_SUPPORTED;
        if (SUCCEEDED(hr)) {
            _flags.bindless_binding_supported = (options.ResourceBindingTier >= D3D12_RESOURCE_BINDING_TIER_3);
            // M4d-1: hardware double precision, which is exactly what a `Float64`
            // DXIL artifact depends on.
            _flags.float64_supported = options.DoublePrecisionFloatShaderOps != FALSE;
        } else {
            _flags.bindless_binding_supported = false;
            _flags.float64_supported = false;
        }
    }
    // M4d-1: native 16-bit shader operations (D3D12_OPTIONS4). A `Native16Bit`
    // artifact (half/i16 arithmetic) cannot run without it.
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS4 options4 = {};
        HRESULT hr = d3d_device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4,
                                                    &options4, sizeof(options4));
        _flags.native_16bit_supported =
            SUCCEEDED(hr) && options4.Native16BitShaderOpsSupported != FALSE;
    }

    // Check Ray-Tracing support (Tier 1.0 for accel structure, Tier 1.1 for ray query)
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS5 options5 = {};
        HRESULT hr = d3d_device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &options5, sizeof(options5));
        if (SUCCEEDED(hr)) {
            _raytracing_tier = options5.RaytracingTier;
            _flags.raytracing_supported = (options5.RaytracingTier >= D3D12_RAYTRACING_TIER_1_0) && (options5.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1);
        } else {
            _raytracing_tier = D3D12_RAYTRACING_TIER_NOT_SUPPORTED;
            _flags.raytracing_supported = false;
        }
    }

    // DXR 2.0 is cumulative, but Tier 1.1 devices can expose clustered
    // geometry and PTLAS independently through OPTIONS_RAYTRACING2.
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS_RAYTRACING2 options = {};
        HRESULT hr = d3d_device->CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS_RAYTRACING2, &options, sizeof(options));
        _flags.cluster_acceleration_structure_supported =
            _flags.raytracing_supported &&
            (_raytracing_tier >= D3D12_RAYTRACING_TIER_2_0 ||
             (SUCCEEDED(hr) && options.ClustersAndPTLASSupported));
        LUISA_VERBOSE("DXR capability probe: tier={}, OPTIONS_RAYTRACING2 hr=0x{:08x}, "
                   "ClustersAndPTLASSupported={}, enabled={}.",
                   static_cast<uint>(_raytracing_tier), static_cast<uint32_t>(hr),
                   options.ClustersAndPTLASSupported != FALSE,
                   static_cast<bool>(_flags.cluster_acceleration_structure_supported));
    }

    // Check Wave/Warp operations support
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS1 options1 = {};
        HRESULT hr = d3d_device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &options1, sizeof(options1));
        if (SUCCEEDED(hr)) {
            _wave_lane_count_min = options1.WaveLaneCountMin;
            _wave_lane_count_max = options1.WaveLaneCountMax;
            _wave_total_lane_count = options1.TotalLaneCount;
            _flags.wave_operation_supported =
                (options1.WaveOps != FALSE && options1.WaveLaneCountMax > 0);
            // OPTIONS1 also reports whether 64-bit integer atomic operations are
            // available. The hardware bit alone is not enough: the DXIL 64-bit
            // atomic forms are Shader Model 6.6, so the capability is only
            // reported when the device also exposes that model (the shader-model
            // probe below runs afterwards, so the final value is resolved at the
            // end of `check`).
            _int64_shader_ops = options1.Int64ShaderOps != FALSE;
        } else {
            _wave_lane_count_min = 0;
            _wave_lane_count_max = 0;
            _wave_total_lane_count = 0;
            _flags.wave_operation_supported = false;
            _int64_shader_ops = false;
        }
    }

    // Check 64-bit integer atomics on group-shared memory and WaveMMA (D3D12_OPTIONS9)
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS9 options9 = {};
        HRESULT hr = d3d_device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS9, &options9, sizeof(options9));
        if (SUCCEEDED(hr)) {
            _int64_group_shared_atomics = options9.AtomicInt64OnGroupSharedSupported != FALSE;
            _wave_mma_tier = options9.WaveMMATier;
        } else {
            _int64_group_shared_atomics = false;
            _wave_mma_tier = D3D12_WAVE_MMA_TIER_NOT_SUPPORTED;
        }
    }

    // Check Enhanced Barriers support
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS12 options12 = {};
        HRESULT hr = d3d_device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, &options12, sizeof(options12));
        if (SUCCEEDED(hr)) {
            _flags.enhanced_barriers_supported = options12.EnhancedBarriersSupported;
        } else {
            _flags.enhanced_barriers_supported = false;
        }
    }

    // Check Mesh Shader support
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS7 options7 = {};
        HRESULT hr = d3d_device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS7, &options7, sizeof(options7));
        if (SUCCEEDED(hr)) {
            _flags.mesh_shader_supported = (options7.MeshShaderTier >= D3D12_MESH_SHADER_TIER_1);
        } else {
            _flags.mesh_shader_supported = false;
        }
    }

    // Check Work Graph support (D3D12_OPTIONS21)
    {
        D3D12_FEATURE_DATA_D3D12_OPTIONS21 options21 = {};
        HRESULT hr = d3d_device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS21, &options21, sizeof(options21));
        if (SUCCEEDED(hr)) {
            _work_graphs_tier = options21.WorkGraphsTier;
            _flags.work_graph_supported = (options21.WorkGraphsTier >= D3D12_WORK_GRAPHS_TIER_1_0);
        } else {
            _work_graphs_tier = D3D12_WORK_GRAPHS_TIER_NOT_SUPPORTED;
            _flags.work_graph_supported = false;
        }
    }

    // Check highest supported Shader Model (needed to decide whether SM 6.9
    // native 8-bit types can be submitted to CreateComputePipelineState or must
    // be emulated in SM 6.5/6.6 HLSL). Probe every released model with hex
    // casts so the probe does not depend on optional SDK enum spellings.
    {
        _highest_shader_model = D3D_SHADER_MODEL_6_0;
        constexpr uint32_t kCandidateShaderModels[] = {
            0x6bu, 0x6au, 0x69u, 0x68u, 0x67u, 0x66u,
            0x65u, 0x64u, 0x63u, 0x62u, 0x61u, 0x60u};
        for (uint32_t candidate : kCandidateShaderModels) {
            D3D12_FEATURE_DATA_SHADER_MODEL sm{static_cast<D3D_SHADER_MODEL>(candidate)};
            if (SUCCEEDED(d3d_device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm)))) {
                _highest_shader_model = sm.HighestShaderModel;
                break;
            }
        }
    }

    // Resolve the 64-bit atomic capabilities against the shader model that was
    // just probed: both the hardware bits and SM 6.6 are required, and a
    // group-shared (TGSM) 64-bit atomic also needs the plain 64-bit atomic form.
    _flags.int64_atomics_supported =
        _int64_shader_ops && shader_model_6_6_supported();
    _flags.int64_group_shared_atomics_supported =
        _flags.int64_atomics_supported && _int64_group_shared_atomics;
}

}// namespace lc::dx
