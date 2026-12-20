#pragma once

#include "memory_binary_io.h"
#include "test_device.h"
#include <luisa/luisa-compute.h>
#include <luisa/backends/ext/raster_ext.hpp>
#include <luisa/dsl/raster/raster_kernel.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>

using namespace luisa;
using namespace luisa::compute;
using boost::ut::expect;
using boost::ut::operator""_test;

struct NativeVaryings {
    float4 position;
    float2 uv;
    uint instance;
    LUISA_RASTER_VARYING_INTERPOLATION(CENTER_PERSPECTIVE, FLAT)
};
LUISA_STRUCT(NativeVaryings, position, uv, instance) {};

namespace {

constexpr auto extent = 64u;
constexpr auto pixels = extent * extent;
constexpr auto object_id = 37u;
constexpr auto base_instance = 7u;
using Constants = std::array<float, 1024u>;
using Colors = std::array<float4, pixels>;
using Depths = std::array<float, pixels>;

[[nodiscard]] MeshFormat position_mesh() {
    MeshFormat mesh;
    mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F}});
    return mesh;
}

[[nodiscard]] RasterState depth_state() {
    RasterState state{};
    state.cull_mode = CullMode::None;
    state.front_counter_clockwise = true;
    state.depth_state = {.enable_depth = true, .comparison = Comparison::Always, .write = true};
    return state;
}

constexpr std::array fullscreen{make_float4(-1.f, -1.f, 0.f, 1.f), make_float4(3.f, -1.f, 0.f, 1.f),
                                make_float4(-1.f, 3.f, 0.f, 1.f)};

// Match the same framebuffer positions and winding on both backends.
// The validation layer can hide Device::backend_name(). Use the test argument.
[[nodiscard]] inline auto screen_triangle(luisa::string_view backend) {
    auto points = fullscreen;
    if (backend == "vk") {
        for (auto &p : points) { p.y = -p.y; }
    }
    return points;
}

[[nodiscard]] luisa::vector<RasterMesh> triangle(const Buffer<float4> &vertices, uint32_t id = object_id) {
    luisa::vector<RasterMesh> scene;
    scene.emplace_back(std::array{VertexBufferView{vertices}}, 3u, 1u, id);
    return scene;
}

using luisa::test::MemoryBinaryIO;

[[nodiscard]] bool supported(Device &device, luisa::string_view feature) {
    if (device.query(feature) == "true") { return true; }
    LUISA_INFO("Skipping raster case requiring {}.", feature);
    return false;
}

[[nodiscard]] bool validation_enabled() {
    auto value = std::getenv("LUISA_ENABLE_VALIDATION");
    return value && std::strcmp(value, "1") == 0;
}

// Count only the compilation itself. A draw can separately populate a PSO
// cache, and a source dump must bypass the shader cache even on a warm run.
template<typename Compile>
auto checked_compile(luisa::string_view backend, MemoryBinaryIO &io, bool hit, Compile &&compile) {
    auto reads = io.cache_read_count;
    auto writes = io.cache_write_count;
    auto shader = compile();
    expect(static_cast<bool>(shader));
    auto dx = backend == "dx";
    auto dumping = [dx](const char *name) {
        auto value = std::getenv(name);
        auto flag = value ? luisa::string_view{value} : luisa::string_view{};
        return flag == "1" || (dx && (flag == "true" || flag == "TRUE" || flag == "on" || flag == "ON"));
    };
    auto bypass = dumping("LUISA_DUMP_SOURCE") || (dx && dumping("LUISA_DUMP_DXIL"));
    expect(io.cache_read_count == reads + (bypass ? 0u : 1u)) << "shader cache reads" << io.cache_read_count - reads;
    expect(io.cache_write_count == writes + (hit && !bypass ? 0u : 1u)) << "shader cache writes" << io.cache_write_count - writes;
    return shader;
}

}// namespace
