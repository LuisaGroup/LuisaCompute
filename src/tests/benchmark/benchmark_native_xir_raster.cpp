// benchmark_native_xir_raster <dx|vk> [draw-rounds=15] [compile-rounds=5]
// Each scene records an independent draw command. Host timings include encoding, clears,
// submission and synchronization. Readback is outside the measured interval.
#include "memory_binary_io.h"
#include <luisa/luisa-compute.h>
#include <luisa/backends/ext/raster_ext.hpp>
#include <luisa/dsl/raster/raster_kernel.h>
#include <luisa/core/clock.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <numeric>

using namespace luisa;
using namespace luisa::compute;

namespace {

void report(const char *metric, uint32_t draws, luisa::vector<double> &samples) {
    std::sort(samples.begin(), samples.end());
    auto percentile = [&](double q) {
        auto index = (samples.size() - 1u) * q;
        auto lo = static_cast<size_t>(index);
        auto hi = std::min(lo + 1u, samples.size() - 1u);
        return samples[lo] + (index - lo) * (samples[hi] - samples[lo]);
    };
    auto mean = std::accumulate(samples.begin(), samples.end(), 0.) / samples.size();
    std::printf("%-16s %6u %6zu %10.3f %10.3f %10.3f %10.3f %10.3f %10.3f\n",
                metric, draws, samples.size(), samples.front(), percentile(.25),
                percentile(.5), mean, percentile(.75), samples.back());
}

constexpr std::array kTriangle{make_float4(-1.f, -1.f, 0.f, 1.f), make_float4(3.f, -1.f, 0.f, 1.f),
                               make_float4(-1.f, 3.f, 0.f, 1.f)};
using Table = std::array<float, 1024u>;

[[nodiscard]] uint64_t number(luisa::string_view text) noexcept {
    uint64_t value{};
    auto end = text.data() + text.size();
    auto parsed = std::from_chars(text.data(), end, value);
    LUISA_ASSERT(parsed.ec == std::errc{} && parsed.ptr == end, "Invalid benchmark number.");
    return value;
}

struct Workload {
    const char *name;
    uint32_t width;
    uint32_t draws;
    bool single_scene;
    bool additive;
    bool changing{false};
};

template<typename Encode, typename Verify>
void measure_batches(Device &device, Stream &stream, uint32_t rounds, Workload work,
                     Image<float> &target, const DepthBuffer *depth, Encode &&encode, Verify &&verify) {
    auto ext = device.extension<RasterExt>();
    auto batch = [&] {
        luisa::Clock clock;
        auto list = CommandList::create(4u + (work.single_scene ? 1u : work.draws));
        list << ext->clear_render_target(target.view(), make_float4(0.f));
        if (depth) { list << depth->clear(.5f); }
        encode(list, work.draws);
        stream << list.commit() << synchronize();
        return clock.toc();
    };
    for (auto i = 0u; i < 3u; ++i) { batch(); }
    verify(work.draws);
    luisa::vector<double> samples(rounds);
    for (auto &ms : samples) { ms = batch(); }
    verify(work.draws);
    report(work.name, work.draws, samples);
}

template<typename Bind>
void measure_draws(Device &device, Stream &stream, uint32_t rounds, const MeshFormat &mesh,
                   const Buffer<float4> &vertices, const Bind &bind, Workload work) {
    auto width = work.width;
    auto target = device.create_image<float>(PixelStorage::FLOAT4, width, width, 1u, false, true);
    std::array views{VertexBufferView{vertices}};
    RasterState state{};
    state.cull_mode = CullMode::None;
    state.blend_state = {work.additive, BlendOp::Add, BlendWeight::One, BlendWeight::One};
    Viewport vp{0u, 0u, width, width};
    Table values{};
    Table alternate{};
    for (auto i = 0u; i < values.size(); ++i) {
        values[i] = static_cast<float>(i & 7u);
        alternate[i] = values[i] + 11.f;
    }
    auto table = [&](uint32_t i) -> const Table & {
        return work.changing && (i & 1u) ? alternate : values;
    };
    auto submit = [&](CommandList &list, uint32_t first, uint32_t count) {
        luisa::vector<RasterMesh> scene;
        scene.reserve(count);
        for (auto i = first; i < first + count; ++i) { scene.emplace_back(views, 3u, 1u, i); }
        list << bind(table(first), first).draw(std::move(scene), mesh, vp, state, nullptr, target);
    };
    auto encode = [&](CommandList &list, uint32_t count) {
        if (work.single_scene) {
            submit(list, 0u, count);
        } else {
            for (auto i = 0u; i < count; ++i) { submit(list, i, 1u); }
        }
    };
    auto verify = [&](uint32_t count) {
        luisa::vector<float4> colors(static_cast<size_t>(width) * width);
        stream << target.copy_to(luisa::span{colors}) << synchronize();
        auto n = work.additive ? static_cast<float>(count) : 1.f;
        float sum = 0.f;
        for (auto i = work.additive ? 0u : count - 1u; i < count; ++i) { sum += table(i)[i & 1023u]; }
        for (auto y = 0u; y < width; ++y) {
            for (auto x = 0u; x < width; ++x) {
                auto expected = make_float4((x + .5f) * n, (y + .5f) * n, sum, n);
                auto actual = colors[y * width + x];
                LUISA_ASSERT(all(abs(actual - expected) < .0001f), "{} pixel ({}, {}) was {}, expected {}.",
                             work.name, x, y, actual, expected);
            }
        }
    };
    measure_batches(device, stream, rounds, work, target, nullptr, encode, verify);
}

void measure_mixed(Device &device, Stream &stream, uint32_t rounds, const MeshFormat &mesh,
                   const Buffer<float4> &vertices) {
    constexpr auto kExtent = 128u;
    constexpr auto kDrawCount = 256u;
    constexpr auto kViewSize = 64u;
    constexpr auto kViews = 16u;
    auto target = device.create_image<float>(PixelStorage::FLOAT4, kExtent, kExtent, 1u, false, true);
    auto depth = device.create_depth_buffer(DepthFormat::D24S8, make_uint2(kExtent));
    auto texture = device.create_image<float>(PixelStorage::FLOAT4, kExtent, kExtent);
    auto buffer = device.create_buffer<float>(kViewSize * kViews);
    luisa::vector<float4> texels(kExtent * kExtent);
    std::array<float, kViewSize * kViews> values{};
    for (auto i = 0u; i < values.size(); ++i) { values[i] = static_cast<float>((i * 13u + (i >> 6u)) % 251u); }
    for (auto y = 0u; y < kExtent; ++y) {
        for (auto x = 0u; x < kExtent; ++x) {
            texels[y * kExtent + x] = make_float4(static_cast<float>(x), static_cast<float>(y),
                                                  static_cast<float>(x ^ y), 1.f);
        }
    }
    stream << texture.copy_from(luisa::span{texels}) << buffer.copy_from(luisa::span{values}) << synchronize();
    RasterStageKernel vs = [](Var<AppData> v, Float z) noexcept {
        return make_float4(v.position.xy(), z, 1.f);
    };
    RasterStageKernel ps = [](Float4 p, BufferFloat data, ImageFloat source, Float bias) noexcept {
        auto xy = make_uint2(p.xy());
        auto value = data.read((xy.x + xy.y * 3u + raster_object_id()) & 63u);
        return source.read(xy) + make_float4(value, bias, value + bias, 0.f);
    };
    auto shader = device.compile(RasterKernel<decltype(vs), decltype(ps)>{vs, ps}, mesh, ShaderOption{.enable_cache = false});
    LUISA_ASSERT(shader, "Mixed workload compilation failed.");
    auto encode = [&](CommandList &list, uint32_t count) {
        RasterState state{};
        state.cull_mode = CullMode::None;
        state.blend_state = {true, BlendOp::Add, BlendWeight::One, BlendWeight::One};
        state.depth_state.enable_depth = true;
        auto &stencil = state.stencil_state;
        stencil.enable_stencil = true;
        stencil.front_face_op.comparison = stencil.back_face_op.comparison = Comparison::Equal;
        stencil.read_mask = 1u;
        for (auto i = 0u; i < count; ++i) {
            // Swap between two PSOs every four draws. Every draw updates
            // the view, both stages' uniforms and dynamic stencil reference.
            auto less = (i & 4u) == 0u;
            state.depth_state.comparison = less ? Comparison::Less : Comparison::Greater;
            stencil.reference = static_cast<uint8_t>(i);
            auto pass = i % 17u != 16u;
            auto z = ((less == pass) ? .25f : .75f) + static_cast<float>(i) / 4096.f;
            auto view = buffer.view((i % kViews) * kViewSize, kViewSize);
            luisa::vector<RasterMesh> scene;
            scene.emplace_back(std::array{VertexBufferView{vertices}}, 3u, 1u, i);
            list << shader(z, view, texture, static_cast<float>(i + 1u))
                        .draw(std::move(scene), mesh, Viewport{0u, 0u, kExtent, kExtent}, state, &depth, target);
        }
    };
    auto verify = [&](uint32_t count) {
        luisa::vector<float4> output(texels.size());
        stream << target.copy_to(luisa::span{output}) << synchronize();
        for (auto y = 0u; y < kExtent; ++y) {
            for (auto x = 0u; x < kExtent; ++x) {
                auto offset = y * kExtent + x;
                auto sum = make_float4(0.f);
                // The cleared stencil rejects odd draws. Every seventeenth
                // draw fails the depth comparison against the clear value.
                for (auto i = 0u; i < count; i += 2u) {
                    if (i % 17u == 16u) { continue; }
                    auto v = values[(i % kViews) * kViewSize + (x + y * 3u + i) % kViewSize];
                    auto bias = static_cast<float>(i + 1u);
                    sum += texels[offset] + make_float4(v, bias, v + bias, 0.f);
                }
                LUISA_ASSERT(all(abs(output[offset] - sum) < .0001f), "Mixed pixel ({}, {}) was {}, expected {}.",
                             x, y, output[offset], sum);
            }
        }
    };
    measure_batches(device, stream, rounds, {"mixed", kExtent, kDrawCount, false, true},
                    target, &depth, encode, verify);
}

}// namespace

int main(int argc, char **argv) {
    if (argc < 2 || argc > 4 || (std::strcmp(argv[1], "dx") && std::strcmp(argv[1], "vk"))) {
        std::fprintf(stderr, "Expected <dx|vk> [draw-rounds] [compile-rounds]\n");
        return 1;
    }
    auto draws = argc > 2 ? number(argv[2]) : 15u;
    auto compiles = argc > 3 ? number(argv[3]) : 5u;
    LUISA_ASSERT(draws && draws <= 1000u && compiles && compiles <= 1000u, "Expected round counts in [1, 1000].");
    auto rounds = static_cast<uint32_t>(draws);
    luisa::test::MemoryBinaryIO io;
    DeviceConfig config{.binary_io = &io};
    Context context{argv[0]};
    auto device = context.create_device(argv[1], &config);
    MeshFormat mesh;
    mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F}});
    RasterStageKernel vertex = [](Var<AppData> v, Float scale) noexcept {
        return make_float4(v.position.xy() * scale, 0.f, 1.f);
    };
    RasterStageKernel fragment = [](Float4 position, ArrayFloat<1024u> table) noexcept {
        return make_float4(position.xy(), table[raster_object_id() & 1023u], 1.f);
    };
    RasterKernel<decltype(vertex), decltype(fragment)> kernel{vertex, fragment};
    std::printf("Native XIR raster (%s), milliseconds per operation or batch\n", argv[1]);
    std::printf("%-16s %6s %6s %10s %10s %10s %10s %10s %10s\n",
                "workload", "draws", "rounds", "min", "p25", "median", "mean", "p75", "max");
    luisa::vector<double> cold(compiles), hot(compiles);
    for (auto i = 0u; i < compiles; ++i) {
        io.clear_shader_cache();
        auto reads = io.cache_read_count;
        auto writes = io.cache_write_count;
        luisa::Clock clock;
        auto miss = device.compile(kernel, mesh);
        cold[i] = clock.toc();
        LUISA_ASSERT(miss && io.cache_read_count == reads + 1u && io.cache_write_count == writes + 1u,
                     "Expected a cold shader cache miss. Disable source dumps while benchmarking.");
        clock.tic();
        auto hit = device.compile(kernel, mesh);
        hot[i] = clock.toc();
        LUISA_ASSERT(hit && io.cache_read_count == reads + 2u && io.cache_write_count == writes + 1u,
                     "Expected a shader cache hit.");
    }
    report("compile cold", 0u, cold);
    report("compile hot", 0u, hot);
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto vertices = device.create_buffer<float4>(3u);
    auto shader = device.compile(kernel, mesh, ShaderOption{.enable_cache = false});
    stream << vertices.copy_from(luisa::span{kTriangle}) << synchronize();
    for (auto work : {Workload{"commands", 32u, 512u, false, true},
                      Workload{"changing", 32u, 512u, false, true, true},
                      Workload{"scene", 32u, 512u, true, true},
                      Workload{"fill", 1024u, 32u, true, false}}) {
        measure_draws(device, stream, rounds, mesh, vertices, [&](const Table &data, uint32_t) { return shader(1.f, data); }, work);
    }

    // A view change must update both the descriptor and its offset/size
    // metadata. The captured and fixed-view workloads keep both unchanged.
    auto values = device.create_buffer<float>(2048u);
    std::array<float, 2048u> data{};
    for (auto i = 0u; i < data.size(); ++i) {
        data[i] = static_cast<float>(i & 7u) + (i >= 1024u ? 11.f : 0.f);
    }
    stream << values.copy_from(luisa::span{data}) << synchronize();
    RasterStageKernel passthrough = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
    RasterStageKernel read = [](Float4 p, BufferFloat b) noexcept {
        return make_float4(p.xy(), b.read(raster_object_id() & 1023u), 1.f);
    };
    auto dynamic = device.compile(RasterKernel<decltype(passthrough), decltype(read)>{passthrough, read}, mesh);
    for (auto work : {Workload{"buffer", 32u, 512u, false, true},
                      Workload{"subviews", 32u, 512u, false, true, true}}) {
        measure_draws(device, stream, rounds, mesh, vertices, [&](const Table &, uint32_t i) { return dynamic(values.view(work.changing && (i & 1u) ? 1024u : 0u, 1024u)); }, work);
    }
    RasterStageKernel capture = [&](Float4 p) noexcept {
        return make_float4(p.xy(), values->read(raster_object_id() & 1023u), 1.f);
    };
    auto fixed = device.compile(RasterKernel<decltype(passthrough), decltype(capture)>{passthrough, capture}, mesh);
    measure_draws(device, stream, rounds, mesh, vertices,
                  [&](const Table &, uint32_t) { return fixed(); }, {"captured", 32u, 512u, false, true});
    measure_mixed(device, stream, rounds, mesh, vertices);
}
