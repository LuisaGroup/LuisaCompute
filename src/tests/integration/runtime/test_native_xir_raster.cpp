#include "ut/ut.hpp"
#if defined(_WIN32) && defined(LUISA_ENABLE_XIR)
#include <luisa/backends/ext/dx_config_ext.h>
#endif
#include "native_xir_raster.h"
#include <luisa/backends/ext/command_reorder_ext.h>

struct StreamPayload {
    float4 position;
    float4 attribute;
    float4 basis;
    uint4 ids;
    LUISA_RASTER_VARYING_INTERPOLATION(FLAT, FLAT, FLAT)
};
LUISA_STRUCT(StreamPayload, position, attribute, basis, ids) {};

struct StreamColors {
    float4 attribute;
    float4 basis;
    float4 ids;
};
LUISA_STRUCT(StreamColors, attribute, basis, ids) {};

struct CompactColors {
    float4 first;
    float4 second;
};
LUISA_STRUCT(CompactColors, first, second) {};

namespace {

void check_pixels(const Colors &output, const Depths &depth, float threshold, bool front, bool visible) {
    auto mismatches = 0u;
    auto first = pixels;
    for (auto i = 0u; i < pixels; ++i) {
        // The three clip vertices map exactly to (0,H), (2W,H), (0,-H).
        auto b = (static_cast<float>(i % extent) + 0.5f) / (2.f * extent);
        auto c = (extent - static_cast<float>(i / extent) - 0.5f) / (2.f * extent);
        auto a = 1.f - b - c;
        auto covered = visible && a <= threshold;
        auto expected = covered ? make_float4(a, b, .25f + 4.f / extent + .05f, front ? 1.f : .5f) :
                                  make_float4(0.f);
        if (!all(abs(output[i] - expected) < 0.0001f) ||
            std::abs(depth[i] - (covered ? .375f : 1.f)) > 0.00001f) {
            first = std::min(first, i);
            ++mismatches;
        }
    }
    if (mismatches) {
        LUISA_WARNING("Raster mismatches {}. First pixel ({}, {}) color {} depth {}. Center {} depth {}.",
                      mismatches, first % extent, first / extent, output[first], depth[first],
                      output[pixels / 2u + extent / 2u], depth[pixels / 2u + extent / 2u]);
    }
    expect(mismatches == 0u) << mismatches << " incorrect color/depth pixels";
}

void run_pair(Device &device, MemoryBinaryIO &io, luisa::string_view backend) {
    auto ext = device.extension<RasterExt>();
    LUISA_ASSERT(ext, "Native XIR raster extension unavailable.");
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    RasterStageKernel vertex = [](Var<AppData> input, Float scale, BufferUInt gate) noexcept {
        Var<NativeVaryings> v;
        auto factor = select(0.f, scale, raster_object_id() == gate.read(0u));
        v.position = make_float4(input.position.xy() * factor, 0.f, 1.f);
        v.uv = input.position.xy();
        v.instance = input.instance_id + raster_base_instance();
        return v;
    };
    RasterStageKernel fragment = [](Var<NativeVaryings> input, Float threshold,
                                    ImageFloat source, ArrayFloat<1024u> values) noexcept {
        auto bary = raster_barycentrics();
        auto gradient = abs(ddx(input.uv.x)) + abs(ddy(input.uv.y));
        $if ((bary.x > threshold) | (input.instance != 2u * base_instance) |
             (raster_object_id() != object_id) | (kernel_id() != 0u)) {
            raster_discard();
        };
        raster_set_z_depth_greater_equal(.375f);
        return make_float4(bary.xy(), source.read(make_uint2(0u)).x + gradient + (values[1023u] + values[input.instance + 1008u]) * .05f,
                           select(.5f, 1.f, raster_is_front_face()));
    };
    RasterKernel<decltype(vertex), decltype(fragment)> kernel{vertex, fragment};
    auto shader = device.compile(kernel, mesh, ShaderOption{.enable_cache = false});
    auto vertices = device.create_buffer<float4>(3u);
    auto indices = device.create_buffer<uint>(3u);
    auto gate = device.create_buffer<uint>(1u);
    auto source = device.create_depth_buffer(DepthFormat::D32, make_uint2(1u));
    auto depth = device.create_depth_buffer(DepthFormat::D32, make_uint2(extent));
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto samples = device.create_buffer<float>(pixels);
    Kernel2D copy_depth = [](ImageFloat image, BufferFloat buffer) noexcept {
        auto xy = dispatch_id().xy();
        buffer.write(xy.y * extent + xy.x, image.read(xy).x);
    };
    auto read = device.compile(copy_depth);
    auto points = screen_triangle(backend);
    std::array order{0u, 1u, 2u};
    std::array ids{object_id};
    Constants values{};
    values[1022u] = values[1023u] = .5f;
    Colors output{};
    Depths depths{};
    stream << vertices.copy_from(luisa::span{points}) << indices.copy_from(luisa::span{order})
           << gate.copy_from(luisa::span{ids}) << source.clear(.25f);
    std::array views{VertexBufferView{vertices}};
    auto draw = [&](auto &program, bool indexed, bool ccw, uint instance) {
        auto state = depth_state();
        state.front_counter_clockwise = ccw;
        luisa::vector<RasterMesh> scene;
        if (indexed) {
            scene.emplace_back(views, indices.view(), 1u, object_id, 0, instance);
        } else {
            scene.emplace_back(views, 3u, 1u, object_id, 0, instance);
        }
        stream << depth.clear(1.f) << ext->clear_render_target(target.view(), make_float4(0.f))
               << program(1.f, gate, .72f, source.to_img(), values)
                      .draw(std::move(scene), mesh, Viewport{0u, 0u, extent, extent}, state, &depth, target)
               << target.copy_to(luisa::span{output})
               << read(depth.to_img(), samples).dispatch(extent, extent)
               << samples.copy_to(luisa::span{depths}) << synchronize();
        check_pixels(output, depths, .72f, ccw, instance == base_instance);
    };
    draw(shader, true, true, base_instance);
    auto reference = output;
    draw(shader, false, false, base_instance);
    draw(shader, true, true, base_instance + 1u);
    auto cached = checked_compile(backend, io, false, [&] { return device.compile(kernel, mesh); });
    draw(cached, true, true, base_instance);
    auto hit = checked_compile(backend, io, true, [&] { return device.compile(kernel, mesh); });
    draw(hit, true, true, base_instance);
    constexpr auto name = "raster_pair.bin";
    device.compile_to(kernel, mesh, name);
    auto loaded = device.load_raster_shader<float, Buffer<uint>, float, Image<float>, Constants>(name);
    expect(static_cast<bool>(loaded));
    if (loaded) {
        draw(loaded, true, true, base_instance);
        expect(std::memcmp(output.data(), reference.data(), sizeof(output)) == 0);
    }
    auto rejects = [&](auto types) {
        auto mismatch = ext->load_raster_shader(types, name);
        expect(!mismatch.valid());
        if (mismatch.valid()) { ext->destroy_raster_shader(mismatch.handle); }
    };
    rejects(std::array{Type::of<float>()});
    std::array types{Type::of<float>(), Type::of<Buffer<uint>>(), Type::of<float>(),
                     Type::of<Image<float>>(), Type::of<Constants>()};
    auto wrong = types;
    wrong[1] = Type::of<Buffer<int>>();
    rejects(wrong);

    auto artifact = io.read_shader_bytecode(name);
    expect(artifact && artifact->length() > 512u);
    if (!artifact || artifact->length() <= 512u) { return; }
    luisa::vector<std::byte> bytes(artifact->length());
    artifact->read(luisa::span<std::byte>{bytes});
    auto corrupt = [&](size_t size) {
        static_cast<void>(io.write_shader_bytecode(name, {bytes.data(), size}));
        rejects(types);
    };
    corrupt(5u);
    corrupt(bytes.size() - 1u);
    bytes.push_back(std::byte{});
    corrupt(bytes.size());
    bytes.pop_back();
    for (auto index : {size_t{0u}, bytes.size() / 2u, bytes.size() - 1u}) {
        bytes[index] ^= std::byte{1u};
        corrupt(bytes.size());
        bytes[index] ^= std::byte{1u};
    }
    ShaderOption repair{};
    repair.enable_cache = true;
    repair.name = name;
    auto rebuilt = device.compile(kernel, mesh, repair);
    draw(rebuilt, true, true, base_instance);
    auto repaired = device.load_raster_shader<float, Buffer<uint>, float, Image<float>, Constants>(name);
    expect(static_cast<bool>(repaired));
    if (repaired) {
        draw(repaired, true, true, base_instance);
        expect(std::memcmp(output.data(), reference.data(), sizeof(output)) == 0);
    }
}

void run_reordered_uniforms(Device &device) {
    auto reorder = device.extension<CommandReorderExt>();
    auto initial = reorder->command_reorder_enabled();
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    auto uploaded = device.create_buffer<float4>(3u);
    auto resident = device.create_buffer<float4>(3u);
    auto first = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto second = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
    RasterStageKernel wide = [](Float4 p, Float4 a, Float4 b) noexcept { return a + b; };
    RasterStageKernel scalar = [](Float4, Float a) noexcept { return make_float4(a); };
    RasterStageKernel tail = [](Float4 p, Var<uint8_t> x) noexcept { return make_float4(cast<float>(x)); };
    auto a = device.compile(RasterKernel<decltype(vs), decltype(wide)>{vs, wide}, mesh);
    auto b = device.compile(RasterKernel<decltype(vs), decltype(scalar)>{vs, scalar}, mesh);
    auto c = device.compile(RasterKernel<decltype(vs), decltype(tail)>{vs, tail}, mesh);
    RasterState state{};
    state.cull_mode = CullMode::None;
    Viewport vp{0u, 0u, extent, extent};
    std::array<float4, 3u> positions{};
    Colors x{}, y{};
    stream << resident.copy_from(luisa::span{fullscreen}) << synchronize();
    for (bool enabled : {false, true, false, true}) {
        reorder->set_command_reorder_enabled(enabled);
        auto forced_off = std::getenv("LUISA_DISABLE_COMMAND_REORDER");
        expect(reorder->command_reorder_enabled() == (enabled && !(forced_off && std::strcmp(forced_off, "1") == 0)));
        // The independent four-byte draw can move before the dependent
        // 32-byte draw. The vertex upload follows the uniforms in the heap.
        stream << device.extension<RasterExt>()->clear_render_target(first.view(), make_float4(0.f)) << synchronize();
        stream << uploaded.copy_from(luisa::span{fullscreen})
               << a(make_float4(1.f), make_float4(7.f)).draw(triangle(uploaded), mesh, vp, state, nullptr, first)
               << b(2.f).draw(triangle(resident), mesh, vp, state, nullptr, second)
               << uploaded.copy_to(luisa::span{positions}) << first.copy_to(luisa::span{x})
               << second.copy_to(luisa::span{y}) << synchronize();
        for (auto i = 0u; i < 3u; ++i) { expect(all(positions[i] == fullscreen[i])); }
        expect(std::ranges::all_of(x, [](auto v) { return all(v == make_float4(8.f)); }));
        expect(std::ranges::all_of(y, [](auto v) { return all(v == make_float4(2.f)); }));
        stream << c(uint8_t{91u}).draw(triangle(resident), mesh, vp, state, nullptr, second)
               << second.copy_to(luisa::span{y}) << synchronize();
        expect(std::ranges::all_of(y, [](auto v) { return all(v == make_float4(91.f)); }));
    }
    reorder->set_command_reorder_enabled(initial);
}

void run_compaction(Device &device) {
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
    RasterStageKernel single = [](Float4, Float value) noexcept { return make_float4(value); };
    RasterStageKernel pair = [](Float4, Float value) noexcept {
        Var<CompactColors> colors;
        colors.first = make_float4(value);
        colors.second = make_float4(value + 4.f);
        return colors;
    };
    auto before = device.compile(RasterKernel<decltype(vs), decltype(single)>{vs, single}, mesh);
    auto after = device.compile(RasterKernel<decltype(vs), decltype(pair)>{vs, pair}, mesh);
    auto vertices = device.create_buffer<float4>(3u);
    auto indices = device.create_buffer<Triangle>(1u);
    std::array faces{Triangle{0u, 1u, 2u}};
    stream << vertices.copy_from(luisa::span{fullscreen}) << indices.copy_from(luisa::span{faces}) << synchronize();
    auto blas = device.create_mesh(vertices, indices, AccelOption{.allow_compaction = true});
    auto first = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto second = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    RasterState state{};
    state.cull_mode = CullMode::None;
    Colors x{}, y{};
    // The BLAS size readback splits one submission into two native lists.
    // Reuse slot zero and introduce slot one only after the split.
    CommandList list;
    list << before(3.f).draw(triangle(vertices), mesh, {0u, 0u, extent, extent}, state, nullptr, first)
         << blas.build()
         << after(7.f).draw(triangle(vertices), mesh, {0u, 0u, extent / 2u, extent}, state, nullptr, first, second);
    stream << list.commit() << first.copy_to(luisa::span{x}) << second.copy_to(luisa::span{y}) << synchronize();
    expect(x.front().x == 7.f && x.back().x == 3.f && y.front().x == 11.f);
}

void run_streams(Device &device) {
    MeshFormat mesh;
    using A = VertexAttributeType;
    using F = PixelFormat;
    mesh.emplace_vertex_stream(std::array{VertexAttribute{A::Position, F::RG32F}});
    mesh.emplace_vertex_stream(std::array{
        VertexAttribute{A::UV2, F::RG16F}, VertexAttribute{A::Color, F::RGBA8UNorm},
        VertexAttribute{A::UV0, F::RG16SInt}, VertexAttribute{A::UV1, F::RG16UInt}});
    mesh.emplace_vertex_stream(std::array{VertexAttribute{A::Normal, F::RGBA8SInt},
                                          VertexAttribute{A::Tangent, F::R10G10B10A2UNorm}});
    mesh.emplace_vertex_stream(std::array{VertexAttribute{A::UV3, F::RG8UInt}});
    RasterStageKernel vertex = [](Var<AppData> v) noexcept {
        Var<StreamPayload> p;
        p.position = make_float4(v.position, 1.f);
        p.attribute = make_float4(v.uv[0].x + v.uv[0].y, v.uv[1].x + v.uv[1].y,
                                  v.uv[2].x + v.uv[2].y, v.uv[3].x + v.uv[3].y);
        p.basis = v.color + v.tangent + make_float4(v.normal, v.position.z);
        p.ids = make_uint4(v.vertex_id, v.instance_id, raster_base_instance(), raster_object_id());
        return p;
    };
    RasterStageKernel fragment = [](Var<StreamPayload> p) noexcept {
        auto side = select(0u, 1u, p.position.x >= 32.f);
        auto instance = select(0u, 1u, p.position.y >= 32.f);
        $if ((raster_object_id() != 10u + side) | (p.ids.y != p.ids.z + instance)) { raster_discard(); };
        Var<StreamColors> out;
        out.attribute = p.attribute;
        out.basis = p.basis;
        out.ids = cast<float4>(p.ids);
        return out;
    };
    auto shader = device.compile(RasterKernel<decltype(vertex), decltype(fragment)>{vertex, fragment}, mesh);
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto narrow = device.create_buffer<float2>(5u);
    auto wide = device.create_buffer<float4>(4u);
    auto data = device.create_buffer<uint4>(4u);
    auto basis = device.create_buffer<uint2>(4u);
    auto uv = device.create_buffer<uint>(4u);
    auto index = device.create_buffer<uint>(4u);
    std::array xy{make_float2(0.f), make_float2(0.f), make_float2(-1.f, -1.f), make_float2(3.f, -1.f), make_float2(-1.f, 3.f)};
    std::array xyzw{make_float4(0.f), fullscreen[0], fullscreen[1], fullscreen[2]};
    std::array<uint4, 4u> packed{};
    packed.fill(make_uint4(0x38003400u, 0xff804000u, 0x0007fffeu, 0x0003fffdu));
    std::array<uint2, 4u> vectors{};
    vectors.fill(make_uint2(0x7f0403ffu, 0xc00003ffu));
    std::array coords{0u, 0x2145u, 0x2145u, 0x2145u};
    std::array order{0u, 2u, 3u, 4u};
    stream << narrow.copy_from(luisa::span{xy}) << wide.copy_from(luisa::span{xyzw})
           << data.copy_from(luisa::span{packed}) << basis.copy_from(luisa::span{vectors})
           << uv.copy_from(luisa::span{coords}) << index.copy_from(luisa::span{order});
    std::array views{VertexBufferView{narrow.view(1u, 4u)}, VertexBufferView{data},
                     VertexBufferView{basis}, VertexBufferView{uv}};
    luisa::vector<RasterMesh> scene;
    scene.emplace_back(views, 3u, 2u, 10u, 1, 23u);
    views.front() = VertexBufferView{wide};
    scene.emplace_back(views, index.view(1u, 3u), 2u, 11u, -1, 34u);
    auto make_target = [&] { return device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true); };
    auto a = make_target();
    auto b = make_target();
    auto c = make_target();
    auto state = depth_state();
    state.depth_state = {};
    Colors attributes{}, bases{}, ids{};
    stream << shader().draw(std::move(scene), mesh, Viewport{0u, 0u, extent, extent}, state, nullptr, a, b, c)
           << a.copy_to(luisa::span{attributes}) << b.copy_to(luisa::span{bases})
           << c.copy_to(luisa::span{ids}) << synchronize();
    auto failures = 0u;
    for (auto i = 0u; i < pixels; ++i) {
        auto right = i % extent >= 32u;
        auto base = right ? 34.f : 23.f;
        auto instance = base + (i / extent >= 32u ? 1.f : 0.f);
        auto expected = make_float4(1.f, instance, base, right ? 11.f : 10.f);
        if (!all(abs(attributes[i] - make_float4(5.f, 65536.f, .75f, 102.f)) < .00001f) ||
            !all(abs(bases[i] - make_float4(0.f, 3.f + 64.f / 255.f, 4.f + 128.f / 255.f, 2.f)) < .00001f) ||
            !all(abs(ids[i] - expected) < .00001f)) {
            if (!failures) {
                LUISA_WARNING("Vertex streams at pixel {}. UV {} basis {} IDs {}, expected {}.",
                              i, attributes[i], bases[i], ids[i], expected);
            }
            ++failures;
        }
    }
    expect(failures == 0u) << "multi-stream attributes and draw offsets" << failures;

    // Keep normal, color and both UV sets separate so conversion errors
    // cannot cancel in the sums checked by the first mesh.
    MeshFormat formats;
    formats.emplace_vertex_stream(std::array{VertexAttribute{A::Position, F::RGBA32F}});
    formats.emplace_vertex_stream(std::array{VertexAttribute{A::Normal, F::RGBA16F},
                                             VertexAttribute{A::Color, F::RGBA16UNorm}});
    formats.emplace_vertex_stream(std::array{VertexAttribute{A::UV0, F::R32UInt},
                                             VertexAttribute{A::UV1, F::R8UNorm}});
    RasterStageKernel unpack = [](Var<AppData> v) noexcept {
        Var<StreamPayload> p;
        p.position = make_float4(v.position, 1.f);
        p.attribute = make_float4(v.normal, v.uv[1].x);
        p.basis = v.color;
        p.ids = make_uint4(cast<uint2>(v.uv[0]), cast<uint>(v.uv[1].y), 0u);
        return p;
    };
    RasterStageKernel store = [](Var<StreamPayload> p) noexcept {
        Var<StreamColors> out;
        out.attribute = p.attribute;
        out.basis = p.basis;
        out.ids = cast<float4>(p.ids);
        return out;
    };
    auto check = device.compile(RasterKernel<decltype(unpack), decltype(store)>{unpack, store}, formats);
    packed.fill(make_uint4(0xb8003400u, 0x40003c00u, 0x55550000u, 0xffffaaaau));
    vectors.fill(make_uint2(65539u, 0x80u));
    luisa::vector<RasterMesh> converted;
    converted.emplace_back(std::array{VertexBufferView{wide.view(1u, 3u)}, VertexBufferView{data}, VertexBufferView{basis}},
                           3u, 1u, 0u);
    stream << data.copy_from(luisa::span{packed}) << basis.copy_from(luisa::span{vectors})
           << check().draw(std::move(converted), formats, Viewport{0u, 0u, extent, extent}, state, nullptr, a, b, c)
           << a.copy_to(luisa::span{attributes}) << b.copy_to(luisa::span{bases})
           << c.copy_to(luisa::span{ids}) << synchronize();
    failures = 0u;
    for (auto i = 0u; i < pixels; ++i) {
        if (!all(abs(attributes[i] - make_float4(.25f, -.5f, 1.f, 128.f / 255.f)) < .00001f) ||
            !all(abs(bases[i] - make_float4(0.f, 1.f / 3.f, 2.f / 3.f, 1.f)) < .00001f) ||
            !all(ids[i] == make_float4(65539.f, 0.f, 0.f, 0.f))) {
            if (!failures) { LUISA_WARNING("Converted vertex attributes {} {} {}.", attributes[i], bases[i], ids[i]); }
            ++failures;
        }
    }
    expect(failures == 0u) << "RGBA16F, RGBA16UNorm, R32UInt and R8UNorm vertex formats" << failures;

    auto integer_mesh = position_mesh();
    integer_mesh.emplace_vertex_stream(std::array{VertexAttribute{A::Color, F::R10G10B10A2UInt}});
    RasterStageKernel color = [](Var<StreamPayload> p) noexcept { return p.basis; };
    auto integer = device.compile(RasterKernel<decltype(unpack), decltype(color)>{unpack, color}, integer_mesh);
    coords.fill(17u | (513u << 10u) | (1023u << 20u) | (2u << 30u));
    luisa::vector<RasterMesh> packed_scene;
    packed_scene.emplace_back(std::array{VertexBufferView{wide.view(1u, 3u)}, VertexBufferView{uv}}, 3u, 1u, 0u);
    stream << uv.copy_from(luisa::span{coords})
           << integer().draw(std::move(packed_scene), integer_mesh, Viewport{0u, 0u, extent, extent}, state, nullptr, a)
           << a.copy_to(luisa::span{attributes}) << synchronize();
    expect(std::ranges::all_of(attributes, [](float4 v) { return all(v == make_float4(17.f, 513.f, 1023.f, 2.f)); }))
        << luisa::format("R10G10B10A2UInt vertex channels {}", attributes[0]);
}

void run_callables(Device &device, luisa::string_view backend) {
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    auto vertices = device.create_buffer<float4>(3u);
    auto depth = device.create_depth_buffer(DepthFormat::D32, make_uint2(extent));
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto ext = device.extension<RasterExt>();
    Callable identify = []() noexcept { return raster_base_instance() + raster_object_id() + kernel_id(); };
    Callable shade = [](Float2 xy, Float threshold) noexcept {
        auto slope = ddx(xy.x) + ddy(xy.y);
        $if (xy.x < threshold) { raster_discard(); };
        raster_set_z_depth(.25f);
        return make_float4(raster_barycentrics().yz(), slope, select(-1.f, 1.f, raster_is_front_face()));
    };
    Callable forward = [&](Float2 xy, Float threshold) noexcept {
        return shade(xy, threshold) + make_float4(0.f, 0.f, 0.f, cast<float>(kernel_id()));
    };
    RasterStageKernel vs = [&](Var<AppData> a) noexcept {
        Var<NativeVaryings> v;
        v.position = make_float4(a.position, 1.f);
        v.uv = a.position.xy();
        v.instance = identify();
        return v;
    };
    RasterStageKernel ps = [&](Var<NativeVaryings> v, Float threshold) noexcept {
        auto color = forward(v.position.xy(), threshold);
        $if (v.instance != object_id + base_instance) { raster_discard(); };
        return color;
    };
    auto shader = device.compile(RasterKernel<decltype(vs), decltype(ps)>{vs, ps}, mesh,
                                 ShaderOption{.enable_cache = false});
    auto read = device.compile(Kernel2D{[](ImageFloat image, BufferFloat out) noexcept {
        auto xy = dispatch_id().xy();
        out.write(xy.x + xy.y * extent, image.read(xy).x);
    }});
    auto samples = device.create_buffer<float>(pixels);
    Colors colors{};
    Depths depths{};
    luisa::vector<RasterMesh> scene;
    scene.emplace_back(std::array{VertexBufferView{vertices}}, 3u, 1u, object_id, 0, base_instance);
    auto points = screen_triangle(backend);
    stream << vertices.copy_from(luisa::span{points}) << depth.clear(1.f)
           << ext->clear_render_target(target.view(), make_float4(0.f))
           << shader(17.f).draw(std::move(scene), mesh, Viewport{0u, 0u, extent, extent}, depth_state(), &depth, target)
           << read(depth.to_img(), samples).dispatch(extent, extent)
           << target.copy_to(luisa::span{colors}) << samples.copy_to(luisa::span{depths}) << synchronize();
    auto errors = 0u;
    for (auto i = 0u; i < pixels; ++i) {
        auto x = (i % extent) + .5f;
        auto y = (i / extent) + .5f;
        auto expected = x < 17.f ? make_float4(0.f) : make_float4(x / (extent * 2u), .5f - y / (extent * 2u), 2.f, 1.f);
        if (!all(abs(colors[i] - expected) < .0001f) || std::abs(depths[i] - (x < 17.f ? 1.f : .25f)) > .00001f) {
            if (!errors) { LUISA_WARNING("Callable pixel {} got {} depth {}.", i, colors[i], depths[i]); }
            ++errors;
        }
    }
    expect(errors == 0u) << errors << "incorrect pixels after stage callable inlining";
}

void run_full_root(Device &device, MemoryBinaryIO &io) {
    using Table = std::array<float, 16384u>;
    static_assert(sizeof(Table) == 65536u);
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    RasterStageKernel vertex = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
    RasterStageKernel fragment = [](Float4 p, ArrayFloat<16384u> table) noexcept {
        auto i = (cast<uint>(p.x) % 8u + cast<uint>(p.y) * 8u) * 32u;
        return make_float4(table[0u], table[i], table[i + 31u], table[16383u]);
    };
    RasterKernel<decltype(vertex), decltype(fragment)> kernel{vertex, fragment};
    auto vertices = device.create_buffer<float4>(3u);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    stream << vertices.copy_from(luisa::span{fullscreen});
    Table table{};
    for (auto i = 0u; i < table.size(); ++i) { table[i] = static_cast<float>(i + 1u); }
    auto draw = [&](auto &shader) {
        // Adjacent pairs are identical. Other than the last word, even
        // distinct blocks compare equal all the way to the 64 KiB limit.
        constexpr std::array tails{1.f, 1.f, 2.f, 2.f, 1.f, 4.f, 4.f, 3.f};
        RasterState state{};
        state.cull_mode = CullMode::None;
        auto list = CommandList::create();
        list << device.extension<RasterExt>()->clear_render_target(target.view(), make_float4(0.f));
        for (auto i = 0u; i < tails.size(); ++i) {
            table.back() = tails[i];
            list << shader(table).draw(triangle(vertices), mesh, Viewport{i * 8u, 0u, 8u, extent},
                                       state, nullptr, target);
        }
        Colors result{};
        list << target.copy_to(luisa::span{result});
        stream << list.commit() << synchronize();
        auto errors = 0u;
        for (auto i = 0u; i < pixels; ++i) {
            auto index = (i % 8u + i / extent * 8u) * 32u;
            auto tail = tails[i % extent / 8u];
            auto expected = make_float4(table.front(), table[index],
                                        index + 32u == table.size() ? tail : table[index + 31u], tail);
            if (!all(abs(result[i] - expected) < .00001f)) { ++errors; }
        }
        expect(errors == 0u) << errors << "incorrect 64 KiB uniform pixels";
    };
    auto shader = device.compile(kernel, mesh, ShaderOption{.enable_cache = false});
    draw(shader);
    constexpr auto name = "raster_full_root.bin";
    device.compile_to(kernel, mesh, name);
    // A handful of dynamic loads must not materialize a 16k-element array.
    auto bytecode = io.read_shader_bytecode(name);
    expect(bytecode && bytecode->length() < sizeof(Table));
    auto loaded = device.load_raster_shader<Table>(name);
    expect(static_cast<bool>(loaded));
    if (loaded) { draw(loaded); }
}

void run_stage_constants(Device &device, MemoryBinaryIO &io, luisa::string_view backend) {
    std::array<float, 257u> vs_table{}, ps_table{};
    std::array<uint, 64u> common{};
    for (auto i = 0u; i < vs_table.size(); ++i) {
        vs_table[i] = static_cast<float>(2u * i + 3u);
        ps_table[i] = static_cast<float>(4u * i + 5u);
    }
    for (auto i = 0u; i < common.size(); ++i) { common[i] = i * 7u + 2u; }
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    RasterStageKernel vertex = [&](Var<AppData> v) noexcept {
        Constant<float> values{vs_table};
        Constant<uint> offsets{common};
        Var<NativeVaryings> out;
        out.position = make_float4(v.position, 1.f);
        out.uv = make_float2(values[raster_object_id()], values[256u - raster_object_id()]);
        out.instance = offsets[raster_object_id()];
        return out;
    };
    RasterStageKernel fragment = [&](Var<NativeVaryings> p) noexcept {
        Constant<float> values{ps_table};
        Constant<uint> offsets{common};
        auto xy = make_uint2(p.position.xy());
        return make_float4(p.uv, values[(xy.x + xy.y * extent) % 257u],
                           cast<float>(p.instance + offsets[xy.x]));
    };
    RasterKernel<decltype(vertex), decltype(fragment)> kernel{vertex, fragment};
    auto vertices = device.create_buffer<float4>(3u);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    stream << vertices.copy_from(luisa::span{fullscreen});
    auto draw = [&](auto &shader) {
        RasterState state{};
        state.cull_mode = CullMode::None;
        Colors result{};
        stream << device.extension<RasterExt>()->clear_render_target(target.view(), make_float4(0.f))
               << shader().draw(triangle(vertices), mesh, Viewport{0u, 0u, extent, extent}, state, nullptr, target)
               << target.copy_to(luisa::span{result}) << synchronize();
        auto errors = 0u;
        for (auto i = 0u; i < pixels; ++i) {
            auto expected = make_float4(vs_table[object_id], vs_table[256u - object_id],
                                        ps_table[i % 257u], static_cast<float>(common[object_id] + common[i % extent]));
            if (!all(abs(result[i] - expected) < .001f)) { ++errors; }
        }
        expect(errors == 0u) << errors << "incorrect stage constant pixels";
    };
    ShaderOption option{.enable_debug_info = true};
    auto shader = checked_compile(backend, io, false, [&] { return device.compile(kernel, mesh, option); });
    draw(shader);
    auto hit = checked_compile(backend, io, true, [&] { return device.compile(kernel, mesh, option); });
    draw(hit);
    constexpr auto name = "raster_stage_constants.bin";
    device.compile_to(kernel, mesh, name, option);
    auto loaded = device.load_raster_shader<>(name);
    expect(static_cast<bool>(loaded));
    if (loaded) { draw(loaded); }
}

void run_control_flow(Device &device, MemoryBinaryIO &io, luisa::string_view backend) {
    auto mesh = position_mesh();
    RasterStageKernel vertex = [](Var<AppData> a) noexcept { return make_float4(a.position, 1.f); };
    RasterStageKernel pixel = [](Float4 p, UInt n) noexcept {
        auto dx = ddx(p.x);
        auto key = cast<uint>(p.x) % 4u;
        Float value = 0.f;
        $switch (key) {
            $case (0u) {
                value = dx;
                raster_set_z_depth(.125f);
            };
            $case (1u) {
                value = 2.f;
                raster_set_z_depth(.25f);
            };
            $case (2u) { raster_discard(); };
            $default {
                value = 4.f;
                raster_set_z_depth(.5f);
            };
        };
        $for (i, n) { value += cast<float>(i); };
        return make_float4(value, .25f, .5f, 1.f);
    };
    RasterKernel<decltype(vertex), decltype(pixel)> kernel{vertex, pixel};
    auto cold = checked_compile(backend, io, false, [&] { return device.compile(kernel, mesh); });
    auto hot = checked_compile(backend, io, true, [&] { return device.compile(kernel, mesh); });
    if (!cold || !hot) { return; }
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto vertices = device.create_buffer<float4>(3u);
    auto depth_values = device.create_buffer<float>(pixels);
    auto read = device.compile(Kernel2D{[](ImageFloat image, BufferFloat out) noexcept {
        auto xy = dispatch_id().xy();
        out.write(xy.x + xy.y * extent, image.read(xy).x);
    }});
    stream << vertices.copy_from(luisa::span{fullscreen});
    // Reuse one compiled shader while independently varying the attachment formats.
    for (auto ds : {DepthFormat::D32, DepthFormat::D16}) {
        auto depth = device.create_depth_buffer(ds, make_uint2(extent));
        for (auto rt : {PixelStorage::FLOAT4, PixelStorage::HALF4}) {
            auto target = device.create_image<float>(rt, extent, extent, 1u, false, true);
            auto n = rt == PixelStorage::FLOAT4 ? 3u : 0u;
            std::array<half4, pixels> halves{};
            Colors colors{};
            Depths depths{};
            stream << depth.clear(1.f) << device.extension<RasterExt>()->clear_render_target(target.view(), make_float4(0.f))
                   << hot(n).draw(triangle(vertices), mesh, {0u, 0u, extent, extent}, depth_state(), &depth, target)
                   << read(depth.to_img(), depth_values).dispatch(extent, extent)
                   << depth_values.copy_to(luisa::span{depths});
            if (rt == PixelStorage::FLOAT4) {
                stream << target.copy_to(luisa::span{colors}) << synchronize();
            } else {
                stream << target.copy_to(luisa::span{halves}) << synchronize();
                for (auto i = 0u; i < pixels; ++i) { colors[i] = make_float4(halves[i]); }
            }
            auto failures = 0u;
            for (auto i = 0u; i < pixels; ++i) {
                auto k = i % 4u;
                auto value = static_cast<float>(k + 1u);
                auto rgba = k == 2u ? make_float4(0.f) : make_float4(value + (n ? 3.f : 0.f), .25f, .5f, 1.f);
                failures += !all(abs(colors[i] - rgba) < .00001f) ||
                            std::abs(depths[i] - (k == 2u ? 1.f : value * .125f)) > .00002f;
            }
            expect(failures == 0u) << failures << "switch, loop, discard and depth";
        }
    }
}

}// namespace

int main(int argc, char **argv) {
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
    auto backend = luisa::test::backend_name_from_ut(argc, argv);
    if (!backend) { return 0; }
#if defined(_WIN32) && defined(LUISA_ENABLE_XIR)
    "dx_raster_blas_compaction_enhanced"_test = [&] {
        if (*backend != "dx") { return; }
        struct Enhanced final : DirectXDeviceConfigExt {
            [[nodiscard]] bool UseEnhancedBarrier() const noexcept override { return true; }
        };
        DeviceConfig config{.extension = luisa::make_unique<Enhanced>()};
        auto dc = luisa::test::create_device_from_ut(argc, argv, &config, validation_enabled());
        expect(dc.has_value());
        if (dc && supported(dc->device, "ray_query")) { run_compaction(dc->device); }
    };
#endif
    MemoryBinaryIO io;
    DeviceConfig config{.binary_io = &io};
    auto dc = luisa::test::create_device_from_ut(argc, argv, &config, validation_enabled());
    if (!dc) { return 1; }
    auto &device = dc->device;
    "raster_control_flow_and_pipeline_formats"_test = [&] { run_control_flow(device, io, *backend); };
    "raster_stage_pair"_test = [&] {
        if (supported(device, "raster_barycentrics") && supported(device, "geometry_shader")) { run_pair(device, io, *backend); }
    };
    "raster_stage_constants"_test = [&] { run_stage_constants(device, io, *backend); };
    "raster_full_root"_test = [&] { run_full_root(device, io); };
    "raster_callables"_test = [&] {
        if (supported(device, "raster_barycentrics") && supported(device, "geometry_shader")) { run_callables(device, *backend); }
    };
    "vertex_streams"_test = [&] { run_streams(device); };
    "raster_reordered_uniforms"_test = [&] { run_reordered_uniforms(device); };
    "dx_raster_blas_compaction"_test = [&] {
        if (*backend == "dx" && supported(device, "ray_query")) { run_compaction(device); }
    };
}
