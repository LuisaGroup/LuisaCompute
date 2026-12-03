// End-to-end companion to test_repro_nv_rayquery_pso.cpp.
//
// test_repro_nv_rayquery_pso.cpp repros the *driver* bug claimed in
// src/ext/dxil_builder/src/dxil_pipeline.cpp:668 with raw D3D12 + unpatched
// SDK DXC. This test instead drives the *Luisa pipeline itself*: a DSL kernel
// whose DXIL contains exactly the workaround's trigger pattern --
// dx.op.rayQuery_TraceRayInline with a compile-time constant +0.0f origin
// component (x) whose direction component is not literal 0.0f, plus reads of
// BOTH RayQuery_CandidateObjectRayOrigin and RayQuery_CandidateObjectRayDirection
// on the same query handle (via ProceduralCandidate::object_ray()).
//
// With the workaround active (the default) the literal zero is rewritten to
// an opaque runtime zero and the kernel compiles and traces correctly. The
// test therefore PASSES on a healthy pipeline; it only fails when the NVIDIA
// driver bug actually fires (PSO creation failure / device loss), i.e. when
// the workaround is disabled or insufficient.
//
// Usage: test_repro_nv_rayquery_dsl dx
//
// Registered without CTest labels: it needs an NVIDIA DX backend at runtime.

#include "ut/ut.hpp"
#include "test_device.h"

#include <array>
#include <cmath>
#include <cstring>

#include <luisa/luisa-compute.h>
#include <luisa/dsl/sugar.h>

using namespace luisa;
using namespace luisa::compute;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

void test_dsl_rayquery_const_zero_origin(Device &device) {
    auto stream = device.create_stream();

    // One procedural (AABB) primitive centered at the origin; identity
    // instance transform so the candidate object ray equals the world ray.
    const std::array aabbs{AABB{{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}}};
    auto aabb_buffer = device.create_buffer<AABB>(aabbs.size());
    stream << aabb_buffer.copy_from(luisa::span{aabbs}) << synchronize();
    auto procedural = device.create_procedural_primitive(aabb_buffer.view());
    auto accel = device.create_accel();
    accel.emplace_back(procedural);
    stream << procedural.build()
           << accel.build()
           << synchronize();

    auto results = device.create_buffer<float4>(3u);

    // origin.x is a compile-time constant 0.0f while direction.x (0.1f) is
    // not literal 0.0f -- the exact trigger axis from the workaround comment.
    Kernel1D kernel = [](AccelVar accel, BufferFloat4 results) noexcept {
        auto ray = make_ray(
            make_float3(0.0f, 0.25f, 3.0f),
            make_float3(0.1f, 0.0f, -1.0f),
            0.0f, 100.0f);
        auto committed =
            accel.traverse(ray, {})
                .on_procedural_candidate(
                    [&](ProceduralCandidate &candidate) noexcept {
                        // Reads BOTH CandidateObjectRayOrigin and
                        // CandidateObjectRayDirection on this handle.
                        auto object = candidate.object_ray();
                        results.write(
                            0u, make_float4(object->origin(), object->t_min()));
                        results.write(
                            1u, make_float4(object->direction(), object->t_max()));
                        // The box's near face z=1 is hit at t=2 along the
                        // unnormalized direction.
                        candidate.commit(2.0f);
                    })
                .trace();
        results.write(
            2u, make_float4(committed->distance(),
                            cast<float>(committed->hit_type), 0.0f, 0.0f));
    };

    auto shader = device.compile(kernel);
    std::array<float4, 3> host{};
    stream << shader(accel, results).dispatch(1u)
           << results.copy_to(luisa::span{host})
           << synchronize();

    LUISA_INFO("dsl rayquery: object origin=({}, {}, {}), t_min={}", host[0].x,
               host[0].y, host[0].z, host[0].w);
    LUISA_INFO("dsl rayquery: object direction=({}, {}, {}), t_max={}", host[1].x,
               host[1].y, host[1].z, host[1].w);
    LUISA_INFO("dsl rayquery: committed distance={}, hit_type={}", host[2].x,
               host[2].y);

    constexpr float tolerance = 1.0e-4f;
    // Hit at t = 2.0 -> point (0.2, 0.25, 1.0) on the box's near face.
    expect(std::abs(host[2].x - 2.0f) < tolerance)
        << "committed distance must be 2.0, got " << host[2].x;
    expect(static_cast<uint>(host[2].y) ==
           static_cast<uint>(HitType::Procedural))
        << "hit type must be Procedural (manual commit)";
    // Identity instance: object ray == world ray.
    expect(std::abs(host[0].x - 0.0f) < tolerance &&
           std::abs(host[0].y - 0.25f) < tolerance &&
           std::abs(host[0].z - 3.0f) < tolerance)
        << "candidate object ray origin must equal the world ray origin";
    expect(std::abs(host[1].x - 0.1f) < tolerance &&
           std::abs(host[1].y - 0.0f) < tolerance &&
           std::abs(host[1].z + 1.0f) < tolerance)
        << "candidate object ray direction must equal the world ray direction";
}

}// namespace

int main(int argc, char *argv[]) {
    auto dc = luisa::test::create_device_from_ut(argc, argv);
    if (!dc) { return 0; }
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    "nv_rayquery_dsl_const_zero_origin"_test = [&] {
        test_dsl_rayquery_const_zero_origin(dc->device);
    };
    return 0;
}
