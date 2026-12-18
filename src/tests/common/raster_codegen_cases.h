#pragma once

#include <luisa/luisa-compute.h>
#include <luisa/dsl/raster/raster_kernel.h>
#include <raster_plan.h>

struct RasterPositionalInput {
    luisa::float2 xy;
    luisa::uint key;
};
LUISA_STRUCT(RasterPositionalInput, xy, key) {};

struct RasterInterpolationInputs {
    luisa::float4 position;
    float center, linear, centroid, centroid_linear, sample, sample_linear;
    luisa::uint flat;
    LUISA_RASTER_VARYING_INTERPOLATION(
        CENTER_PERSPECTIVE, CENTER_NO_PERSPECTIVE, CENTROID_PERSPECTIVE,
        CENTROID_NO_PERSPECTIVE, SAMPLE_PERSPECTIVE, SAMPLE_NO_PERSPECTIVE, FLAT)
};
LUISA_STRUCT(RasterInterpolationInputs, position, center, linear, centroid, centroid_linear, sample, sample_linear, flat) {};

namespace luisa::test {
using namespace luisa::compute;

template<typename V, typename P, typename Check>
void check_raster_plan(V &vertex, P &pixel, Check &&check) {
    MeshFormat mesh;
    mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F}});
    RasterKernel<V, P> kernel{vertex, pixel};
    auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), {});
    boost::ut::expect(plan.diagnostic.empty()) << plan.diagnostic;
    if (plan.diagnostic.empty()) { check(plan); }
}

template<typename Check>
void check_primitive_bindless(Check &&check) {
    RasterStageKernel vertex = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
    Callable index = [](UInt i) noexcept { return i + 1u; };
    Callable primitive = []() noexcept { return kernel_id() + 2u; };
    for (auto mode : {0u, 1u, 2u, 3u}) {
        RasterStageKernel pixel = [&](Float4 p, BindlessVar heap) noexcept {
            UInt slot = kernel_id();
            if (mode == 1u) { slot = slot + 1u; }
            if (mode == 2u) { slot = index(slot); }
            if (mode == 3u) { slot = primitive(); }
            return heap.buffer<uint>(slot).read(0u);
        };
        check_raster_plan(vertex, pixel, check);
    }
}

template<typename Check>
void check_raster_helper_loops(Check &&check) {
    RasterStageKernel vertex = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
    for (bool discard : {false, true}) {
        RasterStageKernel pixel = [discard](Float4 p, BufferVar<uint8_t> bytes, ByteBufferVar raw, BufferFloat sums) noexcept {
            auto xy = make_uint2(p.xy());
            if (discard) {
                $if (((xy.x ^ xy.y) & 1u) == 0u) { raster_discard(); };
            }
            auto dx = ddx(p.x);
            auto dy = ddy(p.y);
            auto i = xy.y * 64u + xy.x;
            bytes.write(i, static_cast<uint8_t>(0x5a));
            raw.write(i, static_cast<uint8_t>(0x5a));
            auto old = sums.atomic(i).fetch_add(1.25f);
            return make_float4(dx, dy, old, 1.f);
        };
        check_raster_plan(vertex, pixel, [&](const lc::raster::Plan &plan) { check(plan, discard); });
    }
}

template<typename Check>
void check_raster_positional_input(Check &&check) {
    MeshFormat mesh;
    mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Position, PixelFormat::RG32F},
                                          VertexAttribute{VertexAttributeType::Normal, PixelFormat::R32UInt}});
    RasterStageKernel vs = [](Var<RasterPositionalInput> v) noexcept {
        return make_float4(v.xy, select(1.f, 0.f, v.key == 0xf1234567u), 1.f);
    };
    RasterStageKernel ps = [](Float4 p) noexcept { return p; };
    RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
    auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), {});
    boost::ut::expect(plan.diagnostic.empty()) << plan.diagnostic;
    if (plan.diagnostic.empty()) { check(plan); }
}

template<typename Check>
void check_raster_interpolation(Check &&check) {
    RasterStageKernel vs = [](Var<AppData> a) noexcept {
        Var<RasterInterpolationInputs> v;
        v.position = make_float4(a.position, 1.f);
        v.center = a.position.x;
        v.linear = a.position.y;
        v.centroid = a.position.z;
        v.centroid_linear = a.position.x;
        v.sample = a.position.y;
        v.sample_linear = a.position.z;
        v.flat = a.vertex_id;
        return v;
    };
    RasterStageKernel ps = [](Var<RasterInterpolationInputs> v) noexcept {
        return make_float4(v.center + v.linear, v.centroid + v.centroid_linear,
                           v.sample + v.sample_linear, cast<float>(v.flat));
    };
    check_raster_plan(vs, ps, check);
}

template<typename Check>
void check_raster_control_flow(Check &&check) {
    RasterStageKernel vs = [](Var<AppData> a) noexcept { return make_float4(a.position, 1.f); };
    RasterStageKernel ps = [](Float4 p) noexcept {
        auto gradient = ddx(p.x);
        Float color = 0.f;
        $switch (cast<uint>(p.x) % 4u) {
            $case (0u) {
                raster_set_z_depth(.1f);
                color = gradient;
            };
            $case (1u) {
                raster_set_z_depth(.2f);
                color = p.z;
            };
            $case (2u) { raster_discard(); };
            $default {
                raster_set_z_depth(.3f);
                color = p.y;
            };
        };
        return make_float4(color);
    };
    check_raster_plan(vs, ps, check);
}
}// namespace luisa::test
