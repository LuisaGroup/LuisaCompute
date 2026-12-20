#include "ut/ut.hpp"
#if defined(_WIN32) && defined(LUISA_ENABLE_XIR)
#include <luisa/backends/ext/dx_config_ext.h>
#endif
#if __has_include(<vulkan/vulkan_core.h>)
#include <luisa/backends/ext/vk_config_ext.h>
#endif
#include "native_xir_raster.h"

struct PrepassInput {
    float4 xyzw;
};
LUISA_STRUCT(PrepassInput, xyzw) {};

struct InterpolationPayload {
    float4 position;
    float smooth;
    float linear;
    float centroid;
    float centroid_linear;
    float sample;
    float sample_linear;
    uint2 flat;
    int signed_id;
    half2 narrow;
    LUISA_RASTER_VARYING_INTERPOLATION(
        CENTER_PERSPECTIVE, CENTER_NO_PERSPECTIVE, CENTROID_PERSPECTIVE,
        CENTROID_NO_PERSPECTIVE, SAMPLE_PERSPECTIVE, SAMPLE_NO_PERSPECTIVE,
        FLAT, DEFAULT, DEFAULT)
};
LUISA_STRUCT(InterpolationPayload, position, smooth, linear, centroid, centroid_linear,
             sample, sample_linear, flat, signed_id, narrow) {};

struct BlendOutputs {
    float4 first, second;
};
LUISA_STRUCT(BlendOutputs, first, second) {};

struct MultipleTargets {
    float4 first;
    float4 second;
    uint2 ids;
    int4 signed_ids;
    half2 narrow;
    float scalar;
    float2 coords;
    half4 last;
};
LUISA_STRUCT(MultipleTargets, first, second, ids, signed_ids, narrow, scalar, coords, last) {};

namespace {

void run_compute_lines_reversed_z(Device &device, luisa::string_view backend) {
    constexpr auto line_count = 4u;
    auto ext = device.extension<RasterExt>();
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    auto front = device.create_buffer<float4>(3u);
    auto lines = device.create_buffer<float4>(2u * line_count);
    auto depth_readback = device.create_buffer<float>(pixels);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto depth = device.create_depth_buffer(DepthFormat::D32, make_uint2(extent));
    auto produce = device.compile(Kernel1D{[](BufferFloat4 vertices, Float flip) noexcept {
        auto n = dispatch_id().x;
        auto row = cast<float>((n / 2u) * 12u + 8u);
        auto y = flip * (1.f - (2.f * row + 1.f) / static_cast<float>(extent));
        vertices.write(n, make_float4(select(-1.25f, 1.25f, (n & 1u) != 0u), y, .5f, 1.f));
    }});
    auto read = device.compile(Kernel2D{[](ImageFloat src, BufferFloat dst) noexcept {
        auto p = dispatch_id().xy();
        dst.write(p.y * extent + p.x, src.read(p).x);
    }});
    RasterStageKernel vs = [](Var<AppData> p) noexcept { return make_float4(p.position, 1.f); };
    RasterStageKernel fs = [](Float4, Float4 color) noexcept { return color; };
    auto shader = device.compile(RasterKernel<decltype(vs), decltype(fs)>{vs, fs}, mesh);
    auto front_points = screen_triangle(backend);
    for (auto &p : front_points) { p.z = .8f; }
    stream << front.copy_from(luisa::span{front_points});
    auto clear = make_float4(.125f, .25f, .5f, 1.f);
    auto occluder = make_float4(.75f, .25f, .125f, 1.f);
    auto source = make_float4(.5f, 1.f, .25f, .25f);
    auto blended = source * source.w + clear * (1.f - source.w);
    auto front_state = depth_state();
    front_state.depth_state.comparison = Comparison::Greater;
    auto line_state = front_state;
    line_state.topology = TopologyType::Line;
    line_state.depth_state.write = false;
    line_state.blend_state = {true, BlendOp::Add, BlendWeight::PrimAlpha, BlendWeight::OneMinusPrimAlpha};
    Colors wire{};
    for (auto fill : {FillMode::WireFrame, FillMode::Solid}) {
        line_state.fill_mode = fill;
        luisa::vector<RasterMesh> scene;
        scene.emplace_back(std::array{VertexBufferView{lines}}, 2u * line_count, 1u, object_id);
        CommandList commands;
        commands << depth.clear(0.f) << ext->clear_render_target(target.view(), clear)
                 << shader(occluder).draw(triangle(front), mesh, {0u, 0u, extent / 2u, extent}, front_state, &depth, target)
                 << produce(lines, backend == "vk" ? -1.f : 1.f).dispatch(2u * line_count)
                 << shader(source).draw(std::move(scene), mesh, {0u, 0u, extent, extent}, line_state, &depth, target)
                 << read(depth.to_img(), depth_readback).dispatch(extent, extent);
        Colors color{};
        Depths z{};
        stream << commands.commit() << target.copy_to(luisa::span{color}) << depth_readback.copy_to(luisa::span{z}) << synchronize();
        auto errors = 0u;
        for (auto i = 0u; i < pixels; ++i) {
            auto left = i % extent < extent / 2u;
            auto row = i / extent;
            auto on_line = row >= 8u && (row - 8u) % 12u == 0u && (row - 8u) / 12u < line_count;
            auto expected = left ? occluder : on_line ? blended : clear;
            if ((!all(color[i] == expected) || z[i] != (left ? .8f : 0.f)) && errors++ == 0u) {
                LUISA_WARNING("Line pixel ({}, {}) color {} expected {} depth {}", i % extent, row, color[i], expected, z[i]);
            }
        }
        expect(errors == 0u) << errors;
        if (fill == FillMode::WireFrame) { wire = color; }
        else { expect(std::memcmp(wire.data(), color.data(), sizeof(color)) == 0); }
    }
}

void run_bindless_attachments(Device &device) {
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    auto vertices = device.create_buffer<float4>(3u);
    auto source = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto depth = device.create_depth_buffer(DepthFormat::D32, make_uint2(extent));
    auto ext = device.extension<RasterExt>();
    auto heap = device.create_bindless_array(3u);
    RasterStageKernel vs = [](Var<AppData> a) noexcept { return make_float4(a.position.xy(), .5f, 1.f); };
    RasterStageKernel ps = [](Float4 p, BindlessVar h) noexcept { return h.tex2d(0u).read(make_uint2(p.xy())); };
    auto draw = device.compile(RasterKernel<decltype(vs), decltype(ps)>{vs, ps}, mesh);
    stream << vertices.copy_from(luisa::span{fullscreen}) << ext->clear_render_target(source.view(), make_float4(.5f))
           << heap.emplace_on_update(0u, source, Sampler::point_edge()).update() << synchronize();
    // Reuse the same shader and formats before and after the attachments
    // enter the heap. The shader only ever samples slot zero.
    for (bool resident : {false, true}) {
        if (resident) {
            heap.emplace_on_update(1u, target, Sampler::point_edge());
            heap.emplace_tex2d_handle_on_update(2u, depth.to_img().handle(), Sampler::point_edge());
            stream << heap.update() << synchronize();
        }
        for (auto mode : {0u, 1u, 3u}) {
            auto state = depth_state();
            state.depth_state.enable_depth = mode == 3u;
            state.blend_state = {mode == 1u, BlendOp::Add, BlendWeight::One, BlendWeight::One};
            Colors out{};
            stream << depth.clear(.75f) << ext->clear_render_target(target.view(), make_float4(.25f))
                   << draw(heap).draw(triangle(vertices), mesh, Viewport{0u, 0u, extent, extent}, state,
                                      mode == 3u ? &depth : nullptr, target)
                   << draw(heap).draw(triangle(vertices), mesh, Viewport{0u, 0u, extent, extent}, state,
                                      mode == 3u ? &depth : nullptr, target)
                   << target.copy_to(luisa::span{out}) << synchronize();
            auto expected = make_float4(mode == 1u ? 1.25f : .5f);
            expect(std::ranges::all_of(out, [&](float4 v) { return all(v == expected); })) << mode << resident;
        }
    }
}

void run_sampled_depth(Device &device) {
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    auto vertices = device.create_buffer<float4>(3u);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto depth = device.create_depth_buffer(DepthFormat::D32, make_uint2(extent));
    auto heap = device.create_bindless_array(1u);
    heap.emplace_tex2d_handle_on_update(0u, depth.to_img().handle(), Sampler::point_edge());
    stream << vertices.copy_from(luisa::span{fullscreen}) << depth.clear(.75f) << heap.update() << synchronize();
    RasterStageKernel vs = [](Var<AppData> a) noexcept { return make_float4(a.position.xy(), .5f, 1.f); };
    RasterStageKernel direct = [](Float4 p, ImageFloat z) noexcept { return make_float4(z.read(make_uint2(p.xy())).x); };
    RasterStageKernel indirect = [](Float4 p, BindlessVar b) noexcept { return make_float4(b.tex2d(0u).read(make_uint2(p.xy())).x); };
    auto read = device.compile(RasterKernel<decltype(vs), decltype(direct)>{vs, direct}, mesh);
    auto sample = device.compile(RasterKernel<decltype(vs), decltype(indirect)>{vs, indirect}, mesh);
    auto ext = device.extension<RasterExt>();
    auto vp = Viewport{0u, 0u, extent, extent};
    Colors result{};
    auto check = [&](auto &shader, auto view) {
        for (auto comparison : {Comparison::Always, Comparison::Less, Comparison::Greater}) {
            bool attached = comparison != Comparison::Always;
            auto state = depth_state();
            state.depth_state = {.enable_depth = attached, .comparison = comparison, .write = false};
            stream << ext->clear_render_target(target.view(), make_float4(-1.f))
                   << shader(view).draw(triangle(vertices), mesh, vp, state, attached ? &depth : nullptr, target)
                   << target.copy_to(luisa::span{result}) << synchronize();
            auto expected = make_float4(comparison == Comparison::Greater ? -1.f : .75f);
            expect(std::ranges::all_of(result, [&](auto v) { return all(v == expected); }))
                << "sampled read-only depth" << static_cast<uint>(comparison) << result.front().x;
        }
    };
    check(read, depth.to_img());
    check(sample, heap);
    // Reuse a mesh with an extra color stream for a position-only prepass.
    auto prepass_mesh = position_mesh();
    prepass_mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Color, PixelFormat::RGBA32F}});
    RasterStageKernel position = [](Var<PrepassInput> input) noexcept { return make_float4(input.xyzw.xy(), .375f, 1.f); };
    RasterStageKernel no_color = [](Float4) noexcept {};
    auto prepass = device.compile(RasterKernel<decltype(position), decltype(no_color)>{position, no_color}, prepass_mesh);
    luisa::vector<RasterMesh> geometry;
    geometry.emplace_back(std::array{VertexBufferView{vertices}, VertexBufferView{vertices}}, 3u, 1u, object_id);
    auto read_state = depth_state();
    read_state.depth_state.write = false;
    stream << depth.clear(1.f)
           << prepass().draw(std::move(geometry), prepass_mesh, vp, depth_state(), &depth)
           << read(depth.to_img()).draw(triangle(vertices), mesh, vp, read_state, &depth, target)
           << target.copy_to(luisa::span{result}) << synchronize();
    expect(std::ranges::all_of(result, [](auto v) { return all(v == make_float4(.375f)); })) << "interpolated depth prepass";
    // Reuse one attachment across writable and read-only views in one list.
    auto state = depth_state();
    state.depth_state.write = false;
    Colors second{};
    stream << depth.clear(.875f)
           << read(depth.to_img()).draw(triangle(vertices), mesh, vp, state, &depth, target)
           << target.copy_to(luisa::span{result})
           << depth.clear(.625f)
           << sample(heap).draw(triangle(vertices), mesh, vp, state, &depth, target)
           << target.copy_to(luisa::span{second}) << synchronize();
    expect(std::ranges::all_of(result, [](auto v) { return all(v == make_float4(.875f)); }));
    expect(std::ranges::all_of(second, [](auto v) { return all(v == make_float4(.625f)); }));
    auto compute = device.create_stream(StreamTag::COMPUTE);
    auto out = device.create_buffer<float>(1u);
    auto probe = device.compile(Kernel1D{[](BindlessVar b, BufferFloat dst) noexcept {
        dst.write(0u, b.tex2d(0u).read(make_uint2(0u)).x);
    }});
    float z{};
    stream << depth.clear(.25f) << synchronize();
    compute << probe(heap, out).dispatch(1u) << out.copy_to(&z) << synchronize();
    expect(z == .25f);
    stream << depth.clear(.5f) << synchronize();
}

void run_depth_stencil(Device &device, luisa::string_view backend) {
    auto ext = device.extension<RasterExt>();
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    auto vertices = device.create_buffer<float4>(3u);
    auto samples = device.create_buffer<float>(pixels);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent * 2u, extent * 2u, 2u, false, true);
    auto mip = target.view(1u);
    auto read = device.compile(Kernel2D{[](ImageFloat image, BufferFloat out) noexcept {
        auto xy = dispatch_id().xy();
        out.write(xy.x + xy.y * extent, image.read(xy).x);
    }});
    RasterStageKernel vertex = [](Var<AppData> v) noexcept {
        return make_float4(v.position.xy(), .75f, 1.f);
    };
    RasterStageKernel depth_only = [](Float4 p) noexcept {
        $if (p.x < 32.f) {
            raster_set_z_depth(.4375f);
        }
        $else {
            raster_set_z_depth(.5625f);
        };
    };
    RasterStageKernel le = [](Float4 p) noexcept {
        raster_set_z_depth_less_equal(.5f);
        return make_float4(.125f, .25f, .5f, 1.f);
    };
    RasterStageKernel color = [](Float4 p, Float4 rgba) noexcept { return rgba; };
    RasterKernel<decltype(vertex), decltype(depth_only)> kernel{vertex, depth_only};
    auto only = device.compile(kernel, mesh);
    auto test = device.compile(RasterKernel<decltype(vertex), decltype(le)>{vertex, le}, mesh);
    auto paint = device.compile(RasterKernel<decltype(vertex), decltype(color)>{vertex, color}, mesh);
    constexpr auto name = "raster_depth_stencil.bin";
    device.compile_to(kernel, mesh, name);
    auto loaded = device.load_raster_shader<>(name);
    expect(static_cast<bool>(loaded));
    if (!loaded) { return; }
    auto clear = make_float4(.75f, .75f, .75f, .75f);
    Colors colors{};
    Depths depths{};
    auto state = depth_state();
    Viewport vp{7u, 13u, 41u, 27u};
    Viewport full{0u, 0u, extent, extent};
    auto points = screen_triangle(backend);
    stream << vertices.copy_from(luisa::span{points});
    for (auto format : {DepthFormat::D16, DepthFormat::D32, DepthFormat::D24S8, DepthFormat::D32S8A24}) {
        auto depth = device.create_depth_buffer(format, make_uint2(extent));
        auto readback = [&] {
            stream << read(depth.to_img(), samples).dispatch(extent, extent)
                   << samples.copy_to(luisa::span{depths}) << mip.copy_to(luisa::span{colors}) << synchronize();
        };
        for (auto program : {&only, &loaded}) {
            auto less = state;
            less.depth_state.comparison = Comparison::Less;
            stream << depth.clear(1.f) << ext->clear_render_target(mip, clear)
                   << (*program)().draw(triangle(vertices), mesh, vp, state, &depth)
                   << test().draw(triangle(vertices), mesh, vp, less, &depth, mip);
            readback();
            auto failures = 0u;
            for (auto i = 0u; i < pixels; ++i) {
                auto x = i % extent;
                auto y = i / extent;
                auto inside = x >= 7u && x < 48u && y >= 13u && y < 40u;
                auto z = inside ? (x < 32u ? .4375f : .5f) : 1.f;
                auto rgba = inside && x >= 32u ? make_float4(.125f, .25f, .5f, 1.f) : clear;
                failures += !(std::abs(depths[i] - z) < .00002f && all(abs(colors[i] - rgba) < .00001f));
            }
            expect(failures == 0u) << "depth-only / less-equal / mip" << static_cast<uint32_t>(format) << failures;
        }
        // Reuse one shader across read -> write -> read. A read-only pass
        // must preserve depth for a subsequent draw and a sampled readback.
        auto readonly = state;
        readonly.depth_state = {.enable_depth = true, .comparison = Comparison::Greater, .write = false};
        auto first = make_float4(.25f);
        auto second = make_float4(.5f);
        auto outside = make_float4(.875f);
        stream << depth.clear(.25f) << ext->clear_render_target(mip, clear)
               << paint(first).draw(triangle(vertices), mesh, full, readonly, &depth, mip)
               << paint(second).draw(triangle(vertices), mesh, vp, state, &depth, mip)
               << paint(outside).draw(triangle(vertices), mesh, full, readonly, &depth, mip);
        readback();
        auto mismatches = 0u;
        for (auto i = 0u; i < pixels; ++i) {
            auto x = i % extent;
            auto y = i / extent;
            auto inside = x >= 7u && x < 48u && y >= 13u && y < 40u;
            mismatches += !(all(abs(colors[i] - (inside ? second : outside)) < .00001f) &&
                            std::abs(depths[i] - (inside ? .75f : .25f)) < .00002f);
        }
        expect(mismatches == 0u) << "read-only depth preservation" << static_cast<uint32_t>(format) << mismatches;
        if (format == DepthFormat::D16 || format == DepthFormat::D32) { continue; }
        // First write the low nibble on front faces only. A back-face pass
        // replaces the high nibble. Two compares differ only by dynamic ref.
        auto write = state;
        write.depth_state = {};
        auto &s = write.stencil_state;
        s.enable_stencil = true;
        s.read_mask = 0xffu;
        s.write_mask = 0x0fu;
        s.front_face_op = {.pass_op = StencilOp::Replace, .comparison = Comparison::Always};
        s.reference = 0x65u;
        auto high = write;
        high.front_counter_clockwise = false;
        high.stencil_state.front_face_op = {};
        high.stencil_state.back_face_op = s.front_face_op;
        high.stencil_state.write_mask = 0xf0u;
        high.stencil_state.reference = 0xa9u;
        auto equal = write;
        equal.stencil_state.front_face_op = {.comparison = Comparison::Equal};
        equal.stencil_state.reference = 0xa5u;
        equal.stencil_state.front_face_op.pass_op = StencilOp::Keep;
        auto fail = equal;
        fail.stencil_state.reference = 0xa9u;
        auto success = make_float4(.75f, .25f, .5f, 1.f);
        stream << depth.clear(.25f) << ext->clear_render_target(mip, clear)
               << paint(clear).draw(triangle(vertices), mesh, vp, write, &depth, mip)
               << paint(clear).draw(triangle(vertices), mesh, full, high, &depth, mip)
               << paint(success).draw(triangle(vertices), mesh, full, equal, &depth, mip)
               << paint(make_float4(1.f)).draw(triangle(vertices), mesh, full, fail, &depth, mip);
        readback();
        auto failures = 0u;
        for (auto i = 0u; i < pixels; ++i) {
            auto x = i % extent;
            auto y = i / extent;
            auto inside = x >= 7u && x < 48u && y >= 13u && y < 40u;
            failures += !(all(abs(colors[i] - (inside ? success : clear)) < .00001f) && std::abs(depths[i] - .25f) < .00001f);
        }
        expect(failures == 0u) << "stencil masks, face and dynamic reference" << static_cast<uint32_t>(format) << failures;
        // Clear only the low nibble. Keep must have preserved 0xa5 above.
        auto zero = equal;
        zero.stencil_state.front_face_op.pass_op = StencilOp::Zero;
        auto zeroed = equal;
        zeroed.stencil_state.reference = 0xa0u;
        stream << paint(clear).draw(triangle(vertices), mesh, full, zero, &depth, mip)
               << paint(success).draw(triangle(vertices), mesh, full, zeroed, &depth, mip);
        readback();
        expect(std::all_of(colors.begin(), colors.end(), [&](float4 c) { return all(abs(c - success) < .00001f); }));

        // Replace only on the selected failure path. Probe with an equal
        // comparison over the whole surface, including the untouched border.
        for (auto depth_fail : {false, true}) {
            auto reject = write;
            reject.depth_state = {.enable_depth = true, .comparison = depth_fail ? Comparison::Never : Comparison::Always, .write = true};
            auto &stencil = reject.stencil_state;
            stencil.write_mask = 0xffu;
            stencil.reference = depth_fail ? 0x72u : 0x31u;
            stencil.front_face_op = {
                .stencil_fail_op = depth_fail ? StencilOp::Keep : StencilOp::Replace,
                .depth_fail_op = depth_fail ? StencilOp::Replace : StencilOp::Keep,
                .comparison = depth_fail ? Comparison::Always : Comparison::Never};
            auto probe = equal;
            probe.stencil_state.reference = stencil.reference;
            stream << ext->clear_render_target(mip, clear)
                   << paint(first).draw(triangle(vertices), mesh, vp, reject, &depth, mip)
                   << paint(success).draw(triangle(vertices), mesh, full, probe, &depth, mip);
            readback();
            failures = 0u;
            for (auto i = 0u; i < pixels; ++i) {
                auto x = i % extent;
                auto y = i / extent;
                auto inside = x >= 7u && x < 48u && y >= 13u && y < 40u;
                failures += !(all(colors[i] == (inside ? success : clear)) && std::abs(depths[i] - .25f) < .00001f);
            }
            expect(failures == 0u) << (depth_fail ? "depth_fail_op" : "stencil_fail_op") << failures;
        }
    }
}

void run_interpolation(Device &device) {
    auto mesh = position_mesh();
    RasterStageKernel vertex = [](Var<AppData> v) noexcept {
        Var<InterpolationPayload> p;
        auto b = select(0.f, 1.f, v.vertex_id == 1u);
        auto w = 1.f + 3.f * b;
        p.position = make_float4(v.position.xy() * w, .25f * w, w);
        p.smooth = b;
        p.linear = b;
        p.centroid = b;
        p.centroid_linear = b;
        p.sample = b;
        p.sample_linear = b;
        p.flat = make_uint2(v.vertex_id, v.instance_id);
        p.signed_id = -cast<int>(raster_object_id());
        p.narrow = cast<half2>(make_float2(b, .5f));
        return p;
    };
    RasterStageKernel fragment = [](Var<InterpolationPayload> p) noexcept {
        Var<MultipleTargets> out;
        out.first = make_float4(p.smooth, p.linear, p.centroid, p.centroid_linear);
        out.second = make_float4(p.sample, p.sample_linear, p.position.zw());
        out.ids = p.flat;
        out.signed_ids = make_int4(p.signed_id, -1, 0, 42);
        out.narrow = p.narrow;
        out.scalar = p.position.x;
        out.coords = p.position.xy();
        out.last = make_half4(half{.25f}, half{.5f}, half{.75f}, half{1.f});
        return out;
    };
    auto shader = device.compile(RasterKernel<decltype(vertex), decltype(fragment)>{vertex, fragment},
                                 mesh, ShaderOption{.enable_cache = false});
    auto vertices = device.create_buffer<float4>(3u);
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto make_color = [&](PixelStorage storage) {
        return device.create_image<float>(storage, extent, extent, 1u, false, true);
    };
    auto a = make_color(PixelStorage::FLOAT4);
    auto b = make_color(PixelStorage::FLOAT4);
    auto c = device.create_image<uint>(PixelStorage::INT2, extent, extent, 1u, false, true);
    auto d = device.create_image<int>(PixelStorage::INT4, extent, extent, 1u, false, true);
    auto e = make_color(PixelStorage::HALF2);
    auto f = make_color(PixelStorage::FLOAT1);
    auto g = make_color(PixelStorage::FLOAT2);
    auto h = make_color(PixelStorage::HALF4);
    luisa::vector<float4> first(pixels), second(pixels);
    luisa::vector<uint2> ids(pixels);
    luisa::vector<int4> signed_ids(pixels);
    luisa::vector<half2> narrow(pixels);
    luisa::vector<float> scalar(pixels);
    luisa::vector<float2> coords(pixels);
    luisa::vector<half4> last(pixels);
    luisa::vector<RasterMesh> scene;
    scene.emplace_back(std::array{VertexBufferView{vertices}}, 3u, 1u, object_id, 0, base_instance);
    RasterState state{};
    state.cull_mode = CullMode::None;
    stream << vertices.copy_from(luisa::span{fullscreen})
           << shader().draw(std::move(scene), mesh, Viewport{0u, 0u, extent, extent}, state, nullptr, a, b, c, d, e, f, g, h)
           << a.copy_to(luisa::span{first}) << b.copy_to(luisa::span{second})
           << c.copy_to(luisa::span{ids}) << d.copy_to(luisa::span{signed_ids})
           << e.copy_to(luisa::span{narrow}) << f.copy_to(luisa::span{scalar})
           << g.copy_to(luisa::span{coords}) << h.copy_to(luisa::span{last}) << synchronize();
    std::array<uint32_t, 8u> failures{};
    for (auto i = 0u; i < pixels; ++i) {
        auto xy = make_float2(i % extent, i / extent) + .5f;
        auto linear = xy.x / (2.f * extent);
        auto reciprocal_w = 1.f - .75f * linear;
        auto smooth = .25f * linear / reciprocal_w;
        failures[0] += !all(abs(first[i] - make_float4(smooth, linear, smooth, linear)) < .00001f);
        failures[1] += !all(abs(second[i] - make_float4(smooth, linear, .25f, reciprocal_w)) < .00001f);
        failures[2] += !all(ids[i] == make_uint2(0u, base_instance));
        failures[3] += !all(signed_ids[i] == make_int4(-static_cast<int>(object_id), -1, 0, 42));
        failures[4] += !all(abs(make_float2(narrow[i]) - make_float2(smooth, .5f)) < .0003f);
        failures[5] += std::abs(scalar[i] - xy.x) > .00001f;
        failures[6] += !all(abs(coords[i] - xy) < .00001f);
        failures[7] += !all(abs(make_float4(last[i]) - make_float4(.25f, .5f, .75f, 1.f)) < .00001f);
    }
    if (failures[0] || failures[1]) {
        auto k = pixels / 2u + extent / 2u;
        LUISA_WARNING("Interpolation at (32, 32) center {}, sample and position {}.", first[k], second[k]);
    }
    for (auto i = 0u; i < failures.size(); ++i) {
        expect(failures[i] == 0u) << "MRT" << i << "mismatched pixels" << failures[i];
    }
}

void run_pipeline_states(Device &device, luisa::string_view backend) {
    auto ext = device.extension<RasterExt>();
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    auto vertices = device.create_buffer<float4>(6u);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    RasterStageKernel vertex = [](Var<AppData> v, Float z) noexcept {
        return make_float4(v.position.xy(), z, 1.f);
    };
    RasterStageKernel fragment = [](Float4 p, Float4 value) noexcept {
        return value + make_float4(cast<float>(kernel_id()), 0.f, 0.f, 0.f);
    };
    auto shader = device.compile(RasterKernel<decltype(vertex), decltype(fragment)>{vertex, fragment}, mesh);
    auto clear = make_float4(.875f, .5f, .25f, .125f);
    auto color = make_float4(.25f, .5f, .75f, .25f);
    Colors image{};
    RasterState state{};
    state.front_counter_clockwise = true;
    auto draw = [&](uint32_t count, float z = 0.f) {
        luisa::vector<RasterMesh> scene;
        scene.emplace_back(std::array{VertexBufferView{vertices}}, count, 1u, 0u);
        stream << ext->clear_render_target(target.view(), clear)
               << shader(z, color).draw(std::move(scene), mesh, Viewport{0u, 0u, extent, extent}, state, nullptr, target)
               << target.copy_to(luisa::span{image}) << synchronize();
    };
    auto verify = [&](float4 expected) {
        auto errors = std::count_if(image.begin(), image.end(), [&](float4 actual) {
            return !all(abs(actual - expected) < .00001f);
        });
        if (errors) { LUISA_WARNING("Raster state output {}, expected {}.", image[pixels / 2u], expected); }
        expect(errors == 0) << "incorrect pipeline-state pixels" << errors;
    };
    auto face = screen_triangle(backend);
    std::array two{face[0], face[1], face[2], face[0], face[1], face[2]};
    stream << vertices.copy_from(luisa::span{two});
    draw(6u);
    verify(color + make_float4(1.f, 0.f, 0.f, 0.f));
    state.cull_mode = CullMode::Front;
    draw(3u);
    verify(clear);
    state.cull_mode = CullMode::None;
    draw(3u, 1.5f);
    verify(clear);
    if (supported(device, "depth_clamp")) {
        state.depth_clip = false;
        draw(3u, 1.5f);
        verify(color);
        state.depth_clip = true;
    }
    state.blend_state = {true, BlendOp::Add, BlendWeight::PrimAlpha, BlendWeight::OneMinusPrimAlpha};
    draw(3u);
    verify(color * color.w + clear * (1.f - color.w));
    state.blend_state = {true, BlendOp::Add, BlendWeight::PrimColor, BlendWeight::OneMinusPrimColor};
    draw(3u);
    verify(color * color + clear * (1.f - color));
    state.blend_state = {true, BlendOp::Add, BlendWeight::ImgColor, BlendWeight::OneMinusImgColor};
    draw(3u);
    verify(color * clear + clear * (1.f - clear));
    state.blend_state = {true, BlendOp::Subtract, BlendWeight::One, BlendWeight::One};
    draw(3u);
    verify(color - clear);
    state.blend_state.op = BlendOp::Min;
    draw(3u);
    verify(min(color, clear));
    state.blend_state.op = BlendOp::Max;
    draw(3u);
    verify(max(color, clear));
    state.blend_state = {};
    auto at = [flip = backend == "vk" ? -1.f : 1.f](float x, float y) {
        return make_float4((2.f * x + 1.f) / extent - 1.f, flip * (1.f - (2.f * y + 1.f) / extent), 0.f, 1.f);
    };
    std::array shapes{at(8.f, 8.f), at(8.f, 55.f), at(55.f, 55.f), at(0.f, 0.f), at(0.f, 0.f), at(0.f, 0.f)};
    stream << vertices.copy_from(luisa::span{shapes});
    auto filled = [&](uint x, uint y) { return all(abs(image[y * extent + x] - color) < .00001f); };
    state.topology = TopologyType::Point;
    draw(1u);
    expect(filled(8u, 8u));
    expect(std::count_if(image.begin(), image.end(), [&](auto c) { return all(abs(c - color) < .00001f); }) == 1);
    state.topology = TopologyType::Line;
    draw(2u);
    auto solid_line = image;
    state.fill_mode = FillMode::WireFrame;
    draw(2u);
    expect(std::memcmp(solid_line.data(), image.data(), sizeof(image)) == 0);
    auto line = true;
    for (auto y = 9u; y < 55u; ++y) {
        line = line && filled(8u, y) && !filled(7u, y) && !filled(9u, y);
    }
    expect(line);
    state.topology = TopologyType::Triangle;
    state.fill_mode = FillMode::Solid;
    draw(3u);
    expect(filled(18u, 40u));
    if (!supported(device, "fill_mode_non_solid")) { return; }
    state.fill_mode = FillMode::WireFrame;
    draw(3u);
    expect(!filled(18u, 40u) && filled(8u, 28u) && filled(26u, 55u));
}

void run_conservative_raster(Device &device) {
    auto mesh = position_mesh();
    RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
    RasterStageKernel ps = [](Float4) noexcept { return make_float4(1.f); };
    auto shader = device.compile(RasterKernel<decltype(vs), decltype(ps)>{vs, ps}, mesh);
    auto ext = device.extension<RasterExt>();
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto vertices = device.create_buffer<float4>(3u);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    // The triangle lies 1/8 to 3/8 of a pixel above the center row boundary.
    // It intersects a row of pixel squares without touching any sample center.
    constexpr float dy = .25f / extent;
    constexpr std::array sliver{make_float4(-.75f, dy, .5f, 1.f),
                               make_float4(.75f, dy, .5f, 1.f),
                               make_float4(-.75f, 3.f * dy, .5f, 1.f)};
    stream << vertices.copy_from(luisa::span{sliver});
    Colors image{};
    auto coverage = [&](bool conservative) {
        RasterState state{.cull_mode = CullMode::None, .conservative = conservative};
        stream << ext->clear_render_target(target.view(), make_float4(0.f))
               << shader().draw(triangle(vertices), mesh, Viewport{0u, 0u, extent, extent}, state, nullptr, target)
               << target.copy_to(luisa::span{image}) << synchronize();
        return std::count_if(image.begin(), image.end(), [](float4 c) { return c.x > .5f; });
    };
    auto regular = coverage(false);
    expect(regular == 0) << "ordinary sliver coverage" << regular;
    if (!supported(device, "conservative_raster")) { return; }
    auto conservative = coverage(true);
    expect(conservative > 0) << "conservative sliver coverage";
    expect(coverage(false) == 0) << "restoring ordinary coverage";
    LUISA_INFO("Sliver coverage in pixels, ordinary={} conservative={}", regular, conservative);
}

void run_adjacent_draws(Device &device) {
    auto ext = device.extension<RasterExt>();
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    RasterStageKernel vertex = [](Var<AppData> v) noexcept {
        Var<NativeVaryings> out;
        out.position = make_float4(v.position.xyz(), 1.f);
        out.uv = v.position.xy();
        out.instance = raster_base_instance();
        return out;
    };
    RasterStageKernel fragment = [](Var<NativeVaryings> p, BufferFloat source, Float bias) noexcept {
        return make_float4(p.position.z, source.read(0u) + bias, cast<float>(raster_object_id()),
                           cast<float>(p.instance));
    };
    auto shader = device.compile(RasterKernel<decltype(vertex), decltype(fragment)>{vertex, fragment}, mesh);
    auto vertices = device.create_buffer<float4>(6u);
    auto indices = device.create_buffer<uint>(6u);
    auto data = device.create_buffer<float>(2u);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    std::array points{fullscreen[0], fullscreen[1], fullscreen[2], fullscreen[0], fullscreen[1], fullscreen[2]};
    for (auto i = 3u; i < points.size(); ++i) { points[i].z = .75f; }
    std::array order{0u, 1u, 2u, 3u, 4u, 5u};
    std::array values{2.f, 17.f};
    auto list = CommandList::create();
    list << vertices.copy_from(luisa::span{points}) << indices.copy_from(luisa::span{order})
         << data.copy_from(luisa::span{values}) << ext->clear_render_target(target.view(), make_float4(0.f));
    RasterState state{};
    state.cull_mode = CullMode::None;
    Colors expected{};
    auto stripe = [&](uint32_t i, bool add, bool empty) {
        auto slot = (i / 2u) % 2u;
        auto bias = static_cast<float>(i / 3u);
        auto id = 12u + i;
        auto base = 8u - i;
        auto offset = (i % 2u) * 3u;
        state.blend_state = {add, BlendOp::Add, BlendWeight::One, BlendWeight::One};
        Viewport vp{i * 8u, 0u, 8u, extent};
        luisa::vector<RasterMesh> scene;
        if (!empty) {
            if (i < 4u) {
                scene.emplace_back(std::array{VertexBufferView{vertices}}, indices.view(offset, 3u), 1u, id, 0, base);
            } else {
                scene.emplace_back(std::array{VertexBufferView{vertices.view(offset, 3u)}}, 3u, 1u, id, 0, base);
            }
            auto color = make_float4(offset ? .75f : 0.f, values[slot] + bias,
                                     static_cast<float>(id), static_cast<float>(base));
            for (auto y = 0u; y < extent; ++y) {
                for (auto x = vp.start.x; x < vp.start.x + vp.size.x; ++x) {
                    auto &pixel = expected[y * extent + x];
                    pixel = add ? pixel + color : color;
                }
            }
        }
        list << shader(data.view(slot, 1u), bias).draw(std::move(scene), mesh, vp, state, nullptr, target);
    };
    stripe(7u, true, true);
    for (auto i = 0u; i < 8u; ++i) { stripe(i, false, false); }
    stripe(0u, false, true);
    stripe(6u, true, false);
    stripe(7u, true, false);
    stripe(1u, false, true);
    Colors result{};
    list << target.copy_to(luisa::span{result});
    stream << list.commit() << synchronize();
    auto errors = 0u;
    for (auto i = 0u; i < pixels; ++i) {
        if (!all(abs(result[i] - expected[i]) < .00001f)) {
            if (!errors) { LUISA_WARNING("Adjacent draw pixel {} got {}, expected {}.", i, result[i], expected[i]); }
            ++errors;
        }
    }
    expect(errors == 0u) << errors << "incorrect adjacent draw pixels";
}

void run_blend_barrier(Device &device) {
    auto ext = device.extension<RasterExt>();
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
    RasterStageKernel ps = [](Float4 p, BufferUInt history) noexcept {
        auto xy = make_uint2(p.xy());
        auto index = xy.y * extent + xy.x;
        UInt value = 1u;
        $if (raster_object_id() == 2u) { value = history.read(index) + 2u; };
        history.write(index, value);
        Var<BlendOutputs> result;
        result.first = make_float4(cast<float>(value));
        result.second = make_float4(cast<float>(value * 2u));
        return result;
    };
    auto shader = device.compile(RasterKernel<decltype(vs), decltype(ps)>{vs, ps}, mesh);
    auto vertices = device.create_buffer<float4>(3u);
    auto history = device.create_buffer<uint>(pixels);
    auto a = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto b = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    RasterState state{};
    state.cull_mode = CullMode::None;
    state.blend_state = {true, BlendOp::Add, BlendWeight::One, BlendWeight::One};
    Viewport vp{0u, 0u, extent, extent};
    Colors first{}, second{};
    std::array<uint, pixels> zero{};
    // A read-after-write dependency between otherwise compatible draws requires a UAV barrier.
    stream << vertices.copy_from(luisa::span{fullscreen}) << history.copy_from(luisa::span{zero})
           << ext->clear_render_target(a.view(), make_float4(0.f))
           << ext->clear_render_target(b.view(), make_float4(0.f))
           << shader(history).draw(triangle(vertices, 1u), mesh, vp, state, nullptr, a, b)
           << shader(history).draw(triangle(vertices, 2u), mesh, vp, state, nullptr, a, b)
           << a.copy_to(luisa::span{first}) << b.copy_to(luisa::span{second}) << synchronize();
    auto failed = 0u;
    for (auto i = 0u; i < pixels; ++i) {
        failed += !all(abs(first[i] - make_float4(4.f)) < .00001f) ||
                  !all(abs(second[i] - make_float4(8.f)) < .00001f);
    }
    expect(failed == 0u) << "MRT blend and UAV barrier" << failed << first[0].x << second[0].x;
}

void run_preserve_first_draw(Device &device) {
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    auto vertices = device.create_buffer<float4>(3u);
    auto make_target = [&] {
        return device.create_image<float>(PixelStorage::FLOAT4, extent * 2u, extent * 2u, 2u, false, true);
    };
    auto uploaded = make_target();
    auto copied = make_target();
    auto computed = make_target();
    auto async_computed = make_target();
    auto producer = device.compile(Kernel2D{[](ImageFloat dst) noexcept {
        auto xy = dispatch_id().xy();
        dst.write(xy, make_float4(make_float2(xy), 3.f, 4.f));
    }});
    RasterStageKernel vertex = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
    RasterStageKernel fragment = [](Float4 p) noexcept { return make_float4(p.xy(), 5.f, 6.f); };
    auto shader = device.compile(RasterKernel<decltype(vertex), decltype(fragment)>{vertex, fragment}, mesh);
    Colors initial{};
    for (auto i = 0u; i < pixels; ++i) { initial[i] = make_float4(i % extent, i / extent, 3.f, 4.f); }
    auto src = uploaded.view(1u);
    stream << vertices.copy_from(luisa::span{fullscreen}) << src.copy_from(luisa::span{initial})
           << copied.view(1u).copy_from(src) << producer(computed.view(1u)).dispatch(extent, extent) << synchronize();
    RasterState state{};
    state.cull_mode = CullMode::None;
    auto compute = device.create_stream(StreamTag::COMPUTE);
    compute << producer(async_computed.view(1u)).dispatch(extent, extent) << synchronize();
    for (auto target : {src, copied.view(1u), computed.view(1u), async_computed.view(1u)}) {
        Colors result{};
        stream << shader().draw(triangle(vertices), mesh, Viewport{8u, 16u, 40u, 24u}, state, nullptr, target)
               << target.copy_to(luisa::span{result}) << synchronize();
        auto errors = 0u;
        for (auto i = 0u; i < pixels; ++i) {
            auto x = i % extent;
            auto y = i / extent;
            auto expected = x >= 8u && x < 48u && y >= 16u && y < 40u ?
                                make_float4(x + .5f, y + .5f, 5.f, 6.f) :
                                initial[i];
            if (!all(abs(result[i] - expected) < .00001f)) { ++errors; }
        }
        expect(errors == 0u) << errors << "incorrect pixels after the first partial draw";
    }
}

}// namespace

int main(int argc, char **argv) {
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
    auto backend = luisa::test::backend_name_from_ut(argc, argv);
    if (!backend) { return 0; }
    // Run before opening the default device. Volk dispatch tables are global.
    "sampled_depth_alternate_barriers"_test = [&] {
        MemoryBinaryIO io;
        DeviceConfig config{.binary_io = &io};
#if defined(_WIN32) && defined(LUISA_ENABLE_XIR)
        if (*backend == "dx") {
            struct Enhanced final : DirectXDeviceConfigExt {
                bool UseEnhancedBarrier() const noexcept override { return true; }
            };
            config.extension = luisa::make_unique<Enhanced>();
        }
#endif
#if __has_include(<vulkan/vulkan_core.h>)
        if (*backend == "vk") {
            struct Classic final : VulkanDeviceConfigExt {
                bool enable_unified_image_layouts() const noexcept override { return false; }
            };
            config.extension = luisa::make_unique<Classic>();
        }
#endif
        if (!config.extension) { return; }
        auto alternate = luisa::test::create_device_from_ut(argc, argv, &config, validation_enabled());
        expect(alternate.has_value());
        if (alternate) {
            run_sampled_depth(alternate->device);
        }
    };
    MemoryBinaryIO io;
    DeviceConfig config{.binary_io = &io};
    auto dc = luisa::test::create_device_from_ut(argc, argv, &config, validation_enabled());
    if (!dc) { return 1; }
    auto &device = dc->device;
    "raster_preserve_first_draw"_test = [&] { run_preserve_first_draw(device); };
    "conservative_raster"_test = [&] { run_conservative_raster(device); };
    "bindless_attachments"_test = [&] {
        run_bindless_attachments(device);
    };
    "dx_srgb_target"_test = [&] {
        if (*backend != "dx") { return; }
        auto stream = device.create_stream(StreamTag::GRAPHICS);
        auto vertices = device.create_buffer<float4>(3u);
        auto mesh = position_mesh();
        auto target = device.create_image<float>(PixelStorage::BYTE4_SRGB, extent, extent, 1u, false, true);
        RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
        RasterStageKernel ps = [](Float4) noexcept { return make_float4(.5f, 0.f, 1.f, 1.f); };
        auto shader = device.compile(RasterKernel<decltype(vs), decltype(ps)>{vs, ps}, mesh);
        std::array<uint8_t, pixels * 4u> bytes{};
        stream << vertices.copy_from(luisa::span{fullscreen})
               << shader().draw(triangle(vertices), mesh, {0u, 0u, extent, extent}, RasterState{.cull_mode = CullMode::None}, nullptr, target)
               << target.copy_to(bytes.data()) << synchronize();
        expect(bytes[0] >= 187u && bytes[0] <= 188u && bytes[1] == 0u && bytes[2] == 255u && bytes[3] == 255u);
    };
    "adjacent_draws"_test = [&] { run_adjacent_draws(device); };
    "mrt_blend_and_uav_barrier"_test = [&] {
        if (supported(device, "fragment_stores_and_atomics")) { run_blend_barrier(device); }
    };
    "pipeline_states"_test = [&] {
        if (supported(device, "geometry_shader")) { run_pipeline_states(device, *backend); }
    };
    "interpolation_and_mrt"_test = [&] {
        auto limit = device.query("max_color_attachments");
        uint32_t count{};
        std::from_chars(limit.data(), limit.data() + limit.size(), count);
        if (count < 8u) {
            LUISA_INFO("Skipping eight color targets, device limit is {}.", count);
            return;
        }
        if (supported(device, "sample_rate_shading") && supported(device, "shader_float16")) { run_interpolation(device); }
    };
    "sampled_read_only_depth"_test = [&] { run_sampled_depth(device); };
    "compute_lines_reversed_z"_test = [&] { run_compute_lines_reversed_z(device, *backend); };
    "depth_stencil"_test = [&] { run_depth_stencil(device, *backend); };
}
