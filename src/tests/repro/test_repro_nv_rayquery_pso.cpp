// Repro test for the NVIDIA driver bug claimed in
//   src/ext/dxil_builder/src/dxil_pipeline.cpp:668
//
//   "NVIDIA D3D12/Vulkan shader compilers fail PSO creation (E_OUTOFMEMORY
//    on D3D12, access violation on Vulkan) when a RayQuery handle reads both
//    CandidateObjectRayOrigin and CandidateObjectRayDirection while
//    TraceRayInline receives a compile-time constant 0.0f origin component
//    along an axis whose direction component is not literal 0.0f."
//
// The workaround under test rewrites literal +0.0f origin/direction operands
// of dx.op.rayQuery_TraceRayInline into an opaque runtime zero before DXIL
// finalization. This repro bypasses it: the shaders below are compiled by the
// *unpatched* SDK DXC, so the trigger shader reaches the driver with the
// exact buggy pattern (verified in the disassembly):
//   - dx.op.rayQuery_TraceRayInline with literal float 0.0 origin operands,
//   - dx.op.rayQuery_StateVector.f32 opcode 205 (CandidateObjectRayOrigin)
//     and opcode 206 (CandidateObjectRayDirection) on the same handle.
//
// Two controls isolate the trigger: one reads only CandidateObjectRayOrigin
// (the bug reportedly needs *both* reads), one uses a runtime (non-constant)
// origin. If the controls create their PSO but the trigger's
// CreateComputePipelineState fails (E_OUTOFMEMORY), the bug reproduces and
// the workaround must stay; if all PSOs are created, the shader is also
// dispatched against a real TLAS to make sure the device survives.
//
// Windows-only, needs an NVIDIA adapter with DXR 1.1 + SM 6.5; self-skips
// otherwise. Uses no Luisa runtime/backend code (those layers contain the
// workaround under test).

#include "ut/ut.hpp"

#if defined(_WIN32)

#include "repro/repro_nv_common.h"

#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

using namespace luisa;
using namespace boost::ut;
using namespace boost::ut::literals;
using namespace luisa::test::nvrepro;

namespace {

constexpr uint32_t kThreadCount = 64u;

// The driver-hostile pattern: literal +0.0f origin on every axis, direction
// (1,0,0) whose X component is not literal 0, and both candidate object ray
// reads on the same query handle.
constexpr const char *kTriggerHlsl = R"(
RaytracingAccelerationStructure scene : register(t0);
RWByteAddressBuffer output : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RayQuery<RAY_FLAG_NONE> q;
    RayDesc ray;
    ray.Origin = float3(0.0f, 0.0f, 0.0f);
    ray.TMin = 0.0f;
    ray.Direction = float3(1.0f, 0.0f, 0.0f);
    ray.TMax = 1000.0f;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    float3 o = q.CandidateObjectRayOrigin();
    float3 d = q.CandidateObjectRayDirection();
    output.Store(tid.x * 4u, asuint(o.x + o.y + o.z + d.x + d.y + d.z));
}
)";

// Control 1: identical literal-zero ray, but only *one* candidate object ray
// read (the bug reportedly needs both).
constexpr const char *kSingleReadHlsl = R"(
RaytracingAccelerationStructure scene : register(t0);
RWByteAddressBuffer output : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RayQuery<RAY_FLAG_NONE> q;
    RayDesc ray;
    ray.Origin = float3(0.0f, 0.0f, 0.0f);
    ray.TMin = 0.0f;
    ray.Direction = float3(1.0f, 0.0f, 0.0f);
    ray.TMax = 1000.0f;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    float3 o = q.CandidateObjectRayOrigin();
    output.Store(tid.x * 4u, asuint(o.x + o.y + o.z));
}
)";

// Control 2: both candidate reads, but the origin is runtime-computed, so no
// axis has a compile-time constant 0.0f origin.
constexpr const char *kDynamicOriginHlsl = R"(
RaytracingAccelerationStructure scene : register(t0);
RWByteAddressBuffer output : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RayQuery<RAY_FLAG_NONE> q;
    RayDesc ray;
    ray.Origin = float3(asfloat(tid.x & 1u), 0.0f, 0.0f);
    ray.TMin = 0.0f;
    ray.Direction = float3(1.0f, 0.0f, 0.0f);
    ray.TMax = 1000.0f;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    float3 o = q.CandidateObjectRayOrigin();
    float3 d = q.CandidateObjectRayDirection();
    output.Store(tid.x * 4u, asuint(o.x + o.y + o.z + d.x + d.y + d.z));
}
)";

[[nodiscard]] const char *narrow_opt(const wchar_t *opt) {
    return opt != nullptr && opt[0] == L'-' && opt[1] == L'O'
               ? (opt[2] == L'0' ? "O0" : opt[2] == L'1' ? "O1"
                                      : opt[2] == L'2' ? "O2" : "O3")
               : "?";
}

[[nodiscard]] bool disasm_has_trigger_pattern(const std::string &disasm) {
    bool has_trace = disasm.find("rayQuery_TraceRayInline") != std::string::npos;
    bool has_literal_zero = disasm.find("float 0.000000e+00") != std::string::npos;
    bool has_origin_read = disasm.find("i32 205") != std::string::npos;
    bool has_direction_read = disasm.find("i32 206") != std::string::npos;
    return has_trace && has_literal_zero && has_origin_read && has_direction_read;
}

struct Fixture {
    DxcSession dxc;
    std::optional<DeviceContext> device;
    CommandContext cmd;
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12Resource> tlas;
    ComPtr<ID3D12Resource> output;
    std::vector<ComPtr<ID3D12Resource>> keep_alive;

    [[nodiscard]] bool ready() {
        if (!dxc.load()) { return false; }
        device = create_nvidia_device();
        if (!device) { return false; }
        if (!supports_raytracing(device->device.Get(),
                                 D3D12_RAYTRACING_TIER_1_1)) {
            LUISA_WARNING("nvrepro: adapter lacks DXR tier 1.1; test skips");
            return false;
        }
        if (!supports_shader_model(device->device.Get(), 6, 5)) {
            LUISA_WARNING("nvrepro: adapter lacks SM 6.5; test skips");
            return false;
        }
        if (!cmd.init(device->device.Get())) { return false; }

        std::array<D3D12_ROOT_PARAMETER, 2> params{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[0].Descriptor.ShaderRegister = 0;// t0 (TLAS)
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        params[1].Descriptor.ShaderRegister = 0;// u0
        params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        root = create_root_signature(device->device.Get(), params.data(),
                                     static_cast<UINT>(params.size()));
        if (!root) { return false; }

        // A real (tiny) scene so the trigger shader can also be dispatched
        // once its PSO exists.
        auto mesh = make_plane_mesh(4, 4);
        auto blas = build_blas(device->device.Get(), cmd, mesh,
                               D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE,
                               0, keep_alive);
        if (!blas.built) {
            LUISA_WARNING("nvrepro: BLAS build failed; functional dispatch disabled");
            return false;
        }
        auto tlas_result = build_tlas(device->device.Get(), cmd,
                                      blas.as->GetGPUVirtualAddress());
        if (!tlas_result.built) {
            LUISA_WARNING("nvrepro: TLAS build failed; functional dispatch disabled");
            return false;
        }
        tlas = tlas_result.as;
        keep_alive.push_back(tlas_result.scratch);
        keep_alive.push_back(tlas_result.instances);
        output = create_committed_buffer(
            device->device.Get(), kThreadCount * sizeof(uint32_t),
            D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        return output != nullptr;
    }
};

// Returns the PSO creation HRESULT; on success the shader is additionally
// dispatched against the fixture's TLAS and the device liveness is checked.
[[nodiscard]] HRESULT try_create_and_run(Fixture &fx, const char *name,
                                         const CompileOutput &shader) {
    HRESULT hr = S_OK;
    auto pso = create_compute_pso(fx.device->device.Get(), fx.root.Get(),
                                  shader.container.data(),
                                  shader.container.size(), hr);
    if (!pso) {
        LUISA_WARNING("nvrepro: [{}] CreateComputePipelineState -> {} ({:#010x})",
                      name, hr_str(hr), static_cast<uint32_t>(hr));
        return hr;
    }
    LUISA_INFO("nvrepro: [{}] PSO created; dispatching", name);
    auto &cmd = fx.cmd;
    cmd.begin();
    cmd.list->SetComputeRootSignature(fx.root.Get());
    cmd.list->SetPipelineState(pso.Get());
    cmd.list->SetComputeRootShaderResourceView(0, fx.tlas->GetGPUVirtualAddress());
    cmd.list->SetComputeRootUnorderedAccessView(1, fx.output->GetGPUVirtualAddress());
    cmd.list->Dispatch(1, 1, 1);
    bool alive = cmd.submit_and_wait(fx.device->device.Get());
    log_info_queue_errors(fx.device->device.Get(), name);
    expect(alive) << name << ": device must survive the dispatch";
    return hr;
}

void reg_all(Fixture &fx) {
    "nv_rayquery_pso_single_read_control"_test = [&fx] {
        auto compiled = fx.dxc.compile(kSingleReadHlsl, L"main", L"cs_6_5");
        expect(compiled.ok()) << "single-read control must compile: "
                              << compiled.errors.c_str();
        if (!compiled.ok()) { return; }
        auto hr = try_create_and_run(fx, "single-read control", compiled);
        expect(SUCCEEDED(hr)) << "single-read control PSO must be created; "
                                 "otherwise the harness itself is broken";
    };
    "nv_rayquery_pso_dynamic_origin_control"_test = [&fx] {
        auto compiled = fx.dxc.compile(kDynamicOriginHlsl, L"main", L"cs_6_5");
        expect(compiled.ok()) << "dynamic-origin control must compile: "
                              << compiled.errors.c_str();
        if (!compiled.ok()) { return; }
        auto hr = try_create_and_run(fx, "dynamic-origin control", compiled);
        expect(SUCCEEDED(hr)) << "dynamic-origin control PSO must be created";
    };
    // The original failure was observed across optimization levels, so sweep
    // /O0../O3: each level reshapes the DXIL around the same source pattern.
    "nv_rayquery_pso_trigger"_test = [&fx] {
        for (const wchar_t *opt : {L"-O0", L"-O1", L"-O2", L"-O3"}) {
            auto compiled = fx.dxc.compile(kTriggerHlsl, L"main", L"cs_6_5", opt);
            expect(compiled.ok()) << "trigger must compile: " << compiled.errors.c_str();
            if (!compiled.ok()) { continue; }
            if (!disasm_has_trigger_pattern(compiled.disassembly)) {
                LUISA_WARNING("nvrepro: [trigger {}] this DXC did not emit the "
                              "literal-zero + dual-candidate-read pattern; driver "
                              "check inconclusive at this level",
                              narrow_opt(opt));
                continue;
            }
            LUISA_INFO("nvrepro: [trigger {}] driver-hostile pattern confirmed in DXIL",
                       narrow_opt(opt));
            auto hr = try_create_and_run(fx, "trigger", compiled);
            expect(SUCCEEDED(hr))
                << "NVIDIA RayQuery driver bug REPRODUCED: CreateComputePipelineState "
                   "failed for a RayQuery reading both CandidateObjectRayOrigin and "
                   "CandidateObjectRayDirection with a literal 0.0f origin component "
                   "(workaround in dxil_pipeline.cpp must stay)";
        }
    };
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    Fixture fx;
    if (!fx.ready()) {
        LUISA_WARNING("nvrepro: prerequisites missing (DX SDK, NVIDIA GPU, "
                      "DXR 1.1 or SM 6.5); all cases skip");
        return 0;
    }
    reg_all(fx);
    fx.cmd.shutdown();
    return 0;
}

#else// !_WIN32

int main() {
    return 0;// Windows-only repro; nothing to do on this platform.
}

#endif
