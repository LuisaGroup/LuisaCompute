// benchmark_native_xir_raster <dx|vk> [draw-rounds=15] [compile-rounds=5]
//     [--case <ALL|name1,name2,...>] [--json <path>] [--stats-dir <dir>]
//     [--inner-repeats <N>] [--profile-scope]
//
// Each workload runs a warmup, performs readback verification outside the
// measured interval, then samples steady-state batches. Host timings include
// encoding, clears, submission and synchronization unless a GPU-bound workload
// repeats its draw(s) inside one command list (--inner-repeats, 16 by default
// for GPU-bound cases) to amortize the ~0.1 ms synchronize latency.
#include "memory_binary_io.h"
#include <luisa/luisa-compute.h>
#include <luisa/backends/ext/debug_capture_ext.hpp>
#include <luisa/backends/ext/native_shader_ext.h>
#include <luisa/backends/ext/raster_ext.hpp>
#include <luisa/dsl/raster/raster_kernel.h>
#include <luisa/core/clock.h>
#include <luisa/runtime/bindless_array.h>
#include <luisa/runtime/raster/depth_buffer.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

using namespace luisa;
using namespace luisa::compute;
using luisa::test::MemoryBinaryIO;

// ---------------------------------------------------------------------------
// DSL structures (must live at global scope for the registration macros)
// ---------------------------------------------------------------------------

struct GeometryVertexInput {
    float4 position;
    float4 normal;
    float4 tangent;
    float4 color;
    float4 uv0;
    [[nodiscard]] static auto luisa_compute_member_attributes() noexcept {
        return std::array<Attribute, 5u>{
            Attribute{"position", ""},
            Attribute{"normal", ""},
            Attribute{"tangent", ""},
            Attribute{"color", ""},
            Attribute{"uv0", ""}};
    }
};
LUISA_STRUCT(GeometryVertexInput, position, normal, tangent, color, uv0) {};

struct GeometryVaryings {
    float4 position;
    float3 normal;
    float3 tangent;
    float2 uv;
    float4 color;
    LUISA_RASTER_VARYING_INTERPOLATION(
        CENTER_PERSPECTIVE, CENTER_NO_PERSPECTIVE,
        CENTROID_PERSPECTIVE, FLAT)
};
LUISA_STRUCT(GeometryVaryings, position, normal, tangent, uv, color) {};

struct MrtOutputs {
    float4 target0;
    float4 target1;
};
LUISA_STRUCT(MrtOutputs, target0, target1) {};

struct alignas(16u) GUIMeshVertex {
    float4 position;
    float4 normal;
    float4 tangent;
    float4 color;
};
static_assert(sizeof(GUIMeshVertex) == 64u);
LUISA_STRUCT(GUIMeshVertex, position, normal, tangent, color) {
    [[nodiscard]] auto pixel() const noexcept { return position.xy(); }
    [[nodiscard]] auto clip_min() const noexcept { return normal.xy(); }
    [[nodiscard]] auto clip_max() const noexcept { return make_float2(normal.z, normal.w); }
    [[nodiscard]] auto tex_uv() const noexcept { return tangent.xy(); }
    [[nodiscard]] auto tex_id() const noexcept { return tangent.z; }
    [[nodiscard]] auto rgba() const noexcept { return color; }
};

struct GUIVarying {
    float4 position;
    float2 uv;
    float4 color;
    float2 clip_min;
    float2 clip_max;
    float tex_id;
    float2 screen;
};
LUISA_STRUCT(GUIVarying, position, uv, color, clip_min, clip_max, tex_id, screen) {};

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr std::array kTriangle{make_float4(-1.f, -1.f, 0.f, 1.f), make_float4(3.f, -1.f, 0.f, 1.f),
                               make_float4(-1.f, 3.f, 0.f, 1.f)};
using Table = std::array<float, 1024u>;

// ---------------------------------------------------------------------------
// Small host utilities
// ---------------------------------------------------------------------------

[[nodiscard]] uint64_t number(luisa::string_view text) noexcept {
    uint64_t value{};
    auto end = text.data() + text.size();
    auto parsed = std::from_chars(text.data(), end, value);
    LUISA_ASSERT(parsed.ec == std::errc{} && parsed.ptr == end, "Invalid benchmark number.");
    return value;
}

[[nodiscard]] std::string timestamp_utc() noexcept {
    auto now = std::chrono::system_clock::now();
    auto time = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
#if defined(_WIN32)
    gmtime_s(&tm, &time);
#else
    gmtime_r(&time, &tm);
#endif
    char buffer[64]{};
    std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buffer;
}

[[nodiscard]] std::string json_escape(std::string_view text) noexcept {
    std::string result;
    result.reserve(text.size() + 8u);
    for (char c : text) {
        auto u = static_cast<unsigned char>(c);
        switch (c) {
            case '"': result.append("\\\""); break;
            case '\\': result.append("\\\\"); break;
            case '\b': result.append("\\b"); break;
            case '\f': result.append("\\f"); break;
            case '\n': result.append("\\n"); break;
            case '\r': result.append("\\r"); break;
            case '\t': result.append("\\t"); break;
            default:
                if (u < 0x20u) {
                    char buf[7]{'\\', 'u', '0', '0',
                                "0123456789abcdef"[(u >> 4u) & 0xfu],
                                "0123456789abcdef"[u & 0xfu], '\0'};
                    result.append(buf);
                } else {
                    result.push_back(c);
                }
                break;
        }
    }
    return result;
}

struct TimingSummary {
    double min{0.};
    double p25{0.};
    double median{0.};
    double mean{0.};
    double p75{0.};
    double max{0.};
    uint32_t samples{0u};
};

[[nodiscard]] TimingSummary summarize(luisa::vector<double> samples) noexcept {
    TimingSummary result;
    if (samples.empty()) { return result; }
    std::sort(samples.begin(), samples.end());
    auto percentile = [&](double q) noexcept {
        auto index = (samples.size() - 1u) * q;
        auto lo = static_cast<size_t>(index);
        auto hi = std::min(lo + 1u, samples.size() - 1u);
        return samples[lo] + (index - lo) * (samples[hi] - samples[lo]);
    };
    result.samples = static_cast<uint32_t>(samples.size());
    result.min = samples.front();
    result.p25 = percentile(.25);
    result.median = percentile(.5);
    result.mean = std::accumulate(samples.begin(), samples.end(), 0.) / static_cast<double>(samples.size());
    result.p75 = percentile(.75);
    result.max = samples.back();
    return result;
}

void print_metric_row(const char *metric, uint64_t draws, uint32_t rounds,
                      const TimingSummary &t) noexcept {
    std::printf("%-32s %6llu %6u %10.3f %10.3f %10.3f %10.3f %10.3f %10.3f\n",
                metric, static_cast<unsigned long long>(draws), rounds,
                t.min, t.p25, t.median, t.mean, t.p75, t.max);
    std::fflush(stdout);
}

// ---------------------------------------------------------------------------
// CLI options and results
// ---------------------------------------------------------------------------

struct Options {
    std::string backend;
    uint32_t draw_rounds{15u};
    uint32_t compile_rounds{5u};
    uint32_t inner_repeats_override{0u};
    bool profile_scope{false};
    bool help{false};
    std::string json_path;
    std::string stats_dir;
    std::vector<std::string> cases;
};

[[nodiscard]] bool parse_options(int argc, char **argv, Options &options) noexcept {
    if (argc < 2) { return false; }
    options.backend = argv[1];
    if (options.backend != "dx" && options.backend != "vk") { return false; }
    auto draws_seen = false;
    auto compiles_seen = false;
    auto add_cases = [&](std::string_view text) noexcept {
        size_t start = 0u;
        while (start <= text.size()) {
            auto comma = text.find(',', start);
            auto end = comma == std::string_view::npos ? text.size() : comma;
            if (end > start) {
                options.cases.emplace_back(text.substr(start, end - start));
            }
            if (comma == std::string_view::npos) { break; }
            start = comma + 1u;
        }
    };
    for (int i = 2; i < argc; ++i) {
        std::string_view arg{argv[i]};
        auto need_value = [&](const char *flag) noexcept -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "error: %s requires a value\n", flag);
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--case") {
            auto value = need_value("--case");
            if (value == nullptr) { return false; }
            add_cases(value);
        } else if (arg == "--json") {
            auto value = need_value("--json");
            if (value == nullptr) { return false; }
            options.json_path = value;
        } else if (arg == "--stats-dir") {
            auto value = need_value("--stats-dir");
            if (value == nullptr) { return false; }
            options.stats_dir = value;
        } else if (arg == "--inner-repeats") {
            auto value = need_value("--inner-repeats");
            if (value == nullptr) { return false; }
            auto parsed = number(value);
            if (parsed == 0u || parsed > 10000u) {
                std::fprintf(stderr, "error: --inner-repeats expects a value in [1, 10000]\n");
                return false;
            }
            options.inner_repeats_override = static_cast<uint32_t>(parsed);
        } else if (arg == "--profile-scope") {
            options.profile_scope = true;
        } else if (arg == "--help" || arg == "-h") {
            std::printf("Usage: benchmark_native_xir_raster <dx|vk> [draw-rounds=15] [compile-rounds=5]\n"
                        "       [--case <ALL|name1,name2,...>] [--json <path>]\n"
                        "       [--stats-dir <dir>] [--inner-repeats <N>] [--profile-scope]\n");
            options.help = true;
            return false;
        } else if (!arg.empty() && arg[0] != '-') {
            auto value = number(arg);
            if (!draws_seen) {
                options.draw_rounds = static_cast<uint32_t>(value);
                draws_seen = true;
            } else if (!compiles_seen) {
                options.compile_rounds = static_cast<uint32_t>(value);
                compiles_seen = true;
            } else {
                std::fprintf(stderr, "error: unexpected positional argument '%s'\n", argv[i]);
                return false;
            }
        } else {
            std::fprintf(stderr, "error: unknown option '%s'\n", argv[i]);
            return false;
        }
    }
    if (options.draw_rounds == 0u || options.draw_rounds > 1000u ||
        options.compile_rounds == 0u || options.compile_rounds > 1000u) {
        std::fprintf(stderr, "error: expected round counts in [1, 1000]\n");
        return false;
    }
    return true;
}

[[nodiscard]] bool case_selected(const Options &options, std::string_view name) noexcept {
    if (options.cases.empty()) { return true; }
    for (auto &&filter : options.cases) {
        if (filter == "ALL" || filter == "all" || filter == name) { return true; }
        if (filter == "ps_alu_derivative_discard" &&
            (name == "ps_alu_no_discard" || name == "ps_alu_with_discard" ||
             name == "ps_alu_tile_discard_no_deriv" || name == "ps_alu_tile_discard_pre_deriv")) {
            return true;
        }
        if (filter == "ps_tex_bindless_mrt" &&
            (name == "ps_tex_direct_tex" || name == "ps_tex_bindless_divergent" ||
             name == "ps_tex_late_z_write" || name == "ps_z_occluded_early_z" ||
             name == "ps_z_occluded_late_z")) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] std::string stats_file_for(const std::string &stats_dir,
                                         std::string_view case_name) noexcept {
    if (stats_dir.empty()) { return {}; }
    std::string path = stats_dir;
    if (!path.empty() && path.back() != '/' && path.back() != '\\') {
        path.push_back('/');
    }
    path.append(case_name);
    path.append(".stats.json");
    return path;
}

struct CaseResult {
    std::string name;
    std::string category;
    std::string unit;
    std::string note;
    std::string stats_path;
    double workload_units{0.0};
    double throughput{0.0};
    double ms_batch_median{0.0};
    double ms_per_unit_median{0.0};
    uint32_t draws_per_unit{0u};
    uint32_t inner_repeats{1u};
    uint32_t rounds{0u};
    TimingSummary batch_timing;
    TimingSummary unit_timing;
    TimingSummary compile_cold;
    TimingSummary compile_hot;
    bool has_compile{false};
    double glsl_compile_ms{0.0};
    double shader_load_ms{0.0};
};

// ---------------------------------------------------------------------------
// Compile timing and PSO-creation timing
// ---------------------------------------------------------------------------

template<typename CompileFn>
void measure_compile_rounds(MemoryBinaryIO &io, uint32_t rounds,
                            const std::string &stats_path, CompileFn &&compile,
                            TimingSummary &cold_out, TimingSummary &hot_out,
                            bool strict_cache = true) noexcept {
    auto dump_enabled = []() noexcept {
        for (auto name : {"LUISA_DUMP_SOURCE", "LUISA_DUMP_DXIL", "LUISA_DUMP_SPV",
                          "LUISA_SHADER_MANIFEST"}) {
            auto value = std::getenv(name);
            if (value != nullptr && value[0] != '\0' &&
                std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 &&
                std::strcmp(value, "FALSE") != 0 && std::strcmp(value, "off") != 0 &&
                std::strcmp(value, "OFF") != 0) {
                return true;
            }
        }
        return false;
    }();
    luisa::vector<double> cold(rounds);
    luisa::vector<double> hot(rounds);
    for (auto i = 0u; i < rounds; ++i) {
        io.clear_shader_cache();
        ShaderOption cold_option{};
        cold_option.enable_cache = true;
        if (!stats_path.empty()) {
            cold_option.stats_file_path = luisa::string{stats_path.c_str()};
        }
        auto reads = io.cache_read_count;
        auto writes = io.cache_write_count;
        luisa::Clock clock;
        auto shader = compile(cold_option);
        cold[i] = clock.toc();
        LUISA_ASSERT(shader, "Benchmark workload compilation failed.");
        if (!dump_enabled) {
            if (stats_path.empty()) {
                if (strict_cache) {
                    LUISA_ASSERT(io.cache_read_count == reads + 1u,
                                 "Expected a cold shader cache miss (reads {} -> {}).",
                                 reads, io.cache_read_count);
                } else {
                    LUISA_ASSERT(io.cache_read_count > reads,
                                 "Expected a cold shader cache read.");
                }
            } else {
                LUISA_ASSERT(io.cache_read_count == reads,
                             "Stats output should bypass the shader cache read.");
            }
            if (strict_cache) {
                LUISA_ASSERT(io.cache_write_count == writes + 1u,
                             "Expected a cold shader cache write (writes {} -> {}).",
                             writes, io.cache_write_count);
            } else {
                LUISA_ASSERT(io.cache_write_count > writes,
                             "Expected a cold shader cache write.");
            }
        }
        ShaderOption hot_option{};
        hot_option.enable_cache = true;
        auto hot_reads = io.cache_read_count;
        auto hot_writes = io.cache_write_count;
        clock.tic();
        auto hit = compile(hot_option);
        hot[i] = clock.toc();
        if (!dump_enabled) {
            LUISA_ASSERT(hit && io.cache_read_count > hot_reads &&
                             io.cache_write_count == hot_writes,
                         "Expected a hot shader cache hit.");
        } else {
            LUISA_ASSERT(hit, "Hot benchmark compilation failed while dumping.");
        }
    }
    cold_out = summarize(std::move(cold));
    hot_out = summarize(std::move(hot));
}

template<typename Kernel>
[[nodiscard]] auto compile_raster_with_stats(
    Device &device, const Kernel &kernel, const MeshFormat &mesh,
    const std::string &stats_path) noexcept {
    ShaderOption option{};
    option.enable_cache = false;
    if (!stats_path.empty()) {
        option.stats_file_path = luisa::string{stats_path.c_str()};
    }
    auto shader = device.compile(kernel, mesh, option);
    LUISA_ASSERT(static_cast<bool>(shader), "Raster shader compilation failed.");
    return shader;
}

template<typename Kernel>
[[nodiscard]] auto compile_compute_with_stats(
    Device &device, const Kernel &kernel, const std::string &stats_path) noexcept {
    ShaderOption option{};
    option.enable_cache = false;
    if (!stats_path.empty()) {
        option.stats_file_path = luisa::string{stats_path.c_str()};
    }
    auto shader = device.compile(kernel, option);
    LUISA_ASSERT(static_cast<bool>(shader), "Compute shader compilation failed.");
    return shader;
}

// ---------------------------------------------------------------------------
// Batch measurement
// ---------------------------------------------------------------------------

struct BatchConfig {
    uint32_t draws_per_unit{1u};
    uint32_t command_capacity{1u};
    bool gpu_bound{false};
    bool clear_each_repeat{false};
    uint32_t default_inner_repeats{16u};
    std::string unit;
    double workload_units{0.0};
};

template<typename ClearFn, typename EncodeFn, typename VerifyFn>
void measure_batches(Device &device, Stream &stream, uint32_t rounds,
                     const Options &options, const char *name, const char *category,
                     const BatchConfig &cfg, ClearFn &&clear, EncodeFn &&encode,
                     VerifyFn &&verify, CaseResult &result) {
    auto inner = options.inner_repeats_override != 0u
                     ? options.inner_repeats_override
                     : (cfg.gpu_bound ? cfg.default_inner_repeats : 1u);
    if (inner == 0u) { inner = 1u; }
    auto batch = [&]() noexcept {
        luisa::Clock clock;
        auto commands_per_repeat = std::max(cfg.command_capacity, 1u);
        auto capacity = 4u + static_cast<size_t>(inner) * (1u + commands_per_repeat);
        auto list = CommandList::create(capacity);
        clear(list);
        for (auto r = 0u; r < inner; ++r) {
            if (r > 0u && cfg.clear_each_repeat) { clear(list); }
            encode(list, cfg.draws_per_unit);
        }
        stream << list.commit() << synchronize();
        return clock.toc();
    };
    for (auto i = 0u; i < 3u; ++i) { static_cast<void>(batch()); }
    verify(cfg.draws_per_unit);
    luisa::vector<double> samples(rounds);
    for (auto &ms : samples) { ms = batch(); }
    verify(cfg.draws_per_unit);
    if (options.profile_scope) {
        if (auto capture_ext = device.extension<DebugCaptureExt>(); capture_ext != nullptr) {
            DebugCaptureOption capture_option{};
            auto scope = capture_ext->create_scope(name, stream, capture_option);
            capture_ext->start_capture(scope);
            static_cast<void>(batch());
            capture_ext->stop_capture();
        } else {
            LUISA_WARNING("--profile-scope requested but backend has no DebugCaptureExt.");
        }
    }
    result.name = name;
    result.category = category;
    result.unit = cfg.unit;
    result.workload_units = cfg.workload_units;
    result.draws_per_unit = cfg.draws_per_unit;
    result.inner_repeats = inner;
    result.rounds = rounds;
    result.batch_timing = summarize(samples);
    for (auto &ms : samples) { ms /= static_cast<double>(inner); }
    result.unit_timing = summarize(samples);
    result.ms_batch_median = result.batch_timing.median;
    result.ms_per_unit_median = result.unit_timing.median;
    result.throughput = cfg.workload_units > 0.0 && result.ms_per_unit_median > 0.0
                            ? cfg.workload_units * 1000.0 / result.ms_per_unit_median
                            : 0.0;
    print_metric_row(name, cfg.draws_per_unit, rounds, result.unit_timing);
}

// ---------------------------------------------------------------------------
// Host CPU reference math helpers
// ---------------------------------------------------------------------------

struct CpuV3 {
    float x{0.f};
    float y{0.f};
    float z{0.f};
};

[[nodiscard]] inline CpuV3 cv_add(CpuV3 a, CpuV3 b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
[[nodiscard]] inline CpuV3 cv_sub(CpuV3 a, CpuV3 b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
[[nodiscard]] inline CpuV3 cv_scale(CpuV3 a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
[[nodiscard]] inline CpuV3 cv_mix3(CpuV3 a, float wa, CpuV3 b, float wb, CpuV3 c, float wc) noexcept {
    return {a.x * wa + b.x * wb + c.x * wc,
            a.y * wa + b.y * wb + c.y * wc,
            a.z * wa + b.z * wb + c.z * wc};
}
[[nodiscard]] inline float cv_dot(CpuV3 a, CpuV3 b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
[[nodiscard]] inline CpuV3 cv_norm(CpuV3 v) noexcept {
    auto len = std::sqrt(cv_dot(v, v));
    auto inv = len > 0.f ? 1.f / len : 0.f;
    return cv_scale(v, inv);
}

[[nodiscard]] inline CpuV3 transform_point(luisa::float4x4 const &m, CpuV3 v, float w) noexcept {
    return {
        m[0].x * v.x + m[1].x * v.y + m[2].x * v.z + m[3].x * w,
        m[0].y * v.x + m[1].y * v.y + m[2].y * v.z + m[3].y * w,
        m[0].z * v.x + m[1].z * v.y + m[2].z * v.z + m[3].z * w};
}

[[nodiscard]] inline luisa::float4x4 make_geometry_model_matrix() noexcept {
    return luisa::float4x4{
        make_float4(1.f, 0.f, 0.05f, 0.f),
        make_float4(0.f, 1.f, -0.04f, 0.f),
        make_float4(0.f, 0.f, 1.f, 0.f),
        make_float4(0.f, 0.f, 0.5f, 1.f)};
}

[[nodiscard]] inline luisa::float4x4 make_geometry_view_proj(bool vk) noexcept {
    return luisa::float4x4{
        make_float4(1.f, 0.f, 0.f, 0.f),
        make_float4(0.f, vk ? -1.f : 1.f, 0.f, 0.f),
        make_float4(0.f, 0.f, 1.f, 0.f),
        make_float4(0.f, 0.f, 0.f, 1.f)};
}

constexpr uint32_t kGeometryCells = 256u;
constexpr uint32_t kGeometryDimension = kGeometryCells + 1u;
constexpr uint32_t kGeometryTriangles = kGeometryCells * kGeometryCells * 2u;
constexpr uint32_t kGeometryExtent = 1024u;

[[nodiscard]] GeometryVertexInput make_geometry_vertex(uint32_t cx, uint32_t cy) noexcept {
    auto fx = static_cast<float>(cx) / static_cast<float>(kGeometryCells);
    auto fy = static_cast<float>(cy) / static_cast<float>(kGeometryCells);
    auto x = -1.f + 2.f * fx;
    auto y = 1.f - 2.f * fy;
    GeometryVertexInput v{};
    v.position = make_float4(x, y, 0.f, 1.f);
    v.normal = make_float4(.35f * x, .25f * y, 1.f, 0.f);
    v.tangent = make_float4(1.f, .35f * x + .25f * y, -.25f * x, 0.f);
    v.color = make_float4(.25f, .5f, .75f, 1.f);
    v.uv0 = make_float4((x + 1.f) * .5f, (y + 1.f) * .5f, 0.f, 1.f);
    return v;
}

struct CpuGeometryVertexOut {
    CpuV3 normal;
    CpuV3 tangent;
    float2 uv;
    float4 color;
};

[[nodiscard]] inline CpuGeometryVertexOut cpu_geometry_vs(
    GeometryVertexInput const &v, luisa::float4x4 const &model,
    luisa::float4x4 const &view_proj) noexcept {
    static_cast<void>(view_proj);
    auto n = cv_norm(transform_point(model, {v.normal.x, v.normal.y, v.normal.z}, 0.f));
    auto t = cv_norm(transform_point(model, {v.tangent.x, v.tangent.y, v.tangent.z}, 0.f));
    t = cv_norm(cv_sub(t, cv_scale(n, cv_dot(n, t))));
    return {n, t, v.uv0.xy(), v.color};
}

[[nodiscard]] inline float4 cpu_geometry_expected(
    uint32_t px, uint32_t py, luisa::float4x4 const &model,
    luisa::float4x4 const &view_proj) noexcept {
    auto cell_x = px / 4u;
    auto cell_y = py / 4u;
    auto u = (static_cast<float>(px % 4u) + .5f) * .25f;
    auto v = (static_cast<float>(py % 4u) + .5f) * .25f;
    auto a = cpu_geometry_vs(make_geometry_vertex(cell_x, cell_y), model, view_proj);
    auto b = cpu_geometry_vs(make_geometry_vertex(cell_x + 1u, cell_y), model, view_proj);
    auto c = cpu_geometry_vs(make_geometry_vertex(cell_x, cell_y + 1u), model, view_proj);
    auto d = cpu_geometry_vs(make_geometry_vertex(cell_x + 1u, cell_y + 1u), model, view_proj);
    CpuV3 n;
    CpuV3 t;
    float2 uv;
    float4 color;
    if (u + v <= 1.f) {
        auto wa = 1.f - u - v;
        auto wb = u;
        auto wc = v;
        n = cv_mix3(a.normal, wa, b.normal, wb, c.normal, wc);
        t = cv_mix3(a.tangent, wa, b.tangent, wb, c.tangent, wc);
        uv = make_float2(a.uv.x * wa + b.uv.x * wb + c.uv.x * wc,
                         a.uv.y * wa + b.uv.y * wb + c.uv.y * wc);
        color = a.color;
    } else {
        auto wd = u + v - 1.f;
        auto wb = 1.f - v;
        auto wc = 1.f - u;
        n = cv_mix3(d.normal, wd, b.normal, wb, c.normal, wc);
        t = cv_mix3(d.tangent, wd, b.tangent, wb, c.tangent, wc);
        uv = make_float2(d.uv.x * wd + b.uv.x * wb + c.uv.x * wc,
                         d.uv.y * wd + b.uv.y * wb + c.uv.y * wc);
        color = d.color;
    }
    n = cv_norm(n);
    t = cv_norm(t);
    auto s = std::clamp(cv_dot(n, t), -1.f, 1.f) * .5f + .5f;
    return make_float4(color.x * (uv.x * .5f + .25f),
                       color.y * (uv.y * .5f + .25f),
                       color.z * s, color.w);
}

struct CpuTexture {
    uint32_t size{0u};
    luisa::vector<float4> pixels;
};

[[nodiscard]] CpuTexture make_cpu_texture(uint32_t id, uint32_t size) noexcept {
    CpuTexture tex;
    tex.size = size;
    tex.pixels.resize(static_cast<size_t>(size) * size);
    for (auto y = 0u; y < size; ++y) {
        for (auto x = 0u; x < size; ++x) {
            auto fx = (static_cast<float>(x) + .5f) / static_cast<float>(size);
            auto fy = (static_cast<float>(y) + .5f) / static_cast<float>(size);
            tex.pixels[static_cast<size_t>(y) * size + x] =
                make_float4((static_cast<float>(id) + 1.f) / 16.f, fx, fy, 1.f);
        }
    }
    return tex;
}

[[nodiscard]] inline float4 cpu_tex_fetch(CpuTexture const &tex, int x, int y) noexcept {
    auto n = static_cast<int>(tex.size);
    x %= n;
    if (x < 0) { x += n; }
    y %= n;
    if (y < 0) { y += n; }
    return tex.pixels[static_cast<size_t>(y * n + x)];
}

[[nodiscard]] inline float4 cpu_sample_texture(CpuTexture const &tex, float u, float v) noexcept {
    auto size = static_cast<float>(tex.size);
    auto fx = u * size - .5f;
    auto fy = v * size - .5f;
    auto x0 = static_cast<int>(std::floor(fx));
    auto y0 = static_cast<int>(std::floor(fy));
    auto tx = fx - static_cast<float>(x0);
    auto ty = fy - static_cast<float>(y0);
    auto c00 = cpu_tex_fetch(tex, x0, y0);
    auto c10 = cpu_tex_fetch(tex, x0 + 1, y0);
    auto c01 = cpu_tex_fetch(tex, x0, y0 + 1);
    auto c11 = cpu_tex_fetch(tex, x0 + 1, y0 + 1);
    auto top = make_float4(c00.x + (c10.x - c00.x) * tx,
                           c00.y + (c10.y - c00.y) * tx,
                           c00.z + (c10.z - c00.z) * tx,
                           c00.w + (c10.w - c00.w) * tx);
    auto bottom = make_float4(c01.x + (c11.x - c01.x) * tx,
                              c01.y + (c11.y - c01.y) * tx,
                              c01.z + (c11.z - c01.z) * tx,
                              c01.w + (c11.w - c01.w) * tx);
    return make_float4(top.x + (bottom.x - top.x) * ty,
                       top.y + (bottom.y - top.y) * ty,
                       top.z + (bottom.z - top.z) * ty,
                       top.w + (bottom.w - top.w) * ty);
}

// ---- GGX pixel workload reference ----------------------------------------

[[nodiscard]] std::array<luisa::float4, 16u> make_alu_lights() noexcept {
    std::array<luisa::float4, 16u> lights{};
    for (auto i = 0u; i < lights.size(); ++i) {
        auto angle = (static_cast<float>(i) + .5f) * (2.f * kPi / 16.f);
        auto z = .35f + .075f * static_cast<float>(i % 3) * 2.f;
        auto r = std::sqrt(std::max(1e-6f, 1.f - z * z));
        auto x = r * std::cos(angle);
        auto y = r * std::sin(angle);
        auto len = std::sqrt(x * x + y * y + z * z);
        lights[i] = make_float4(x / len, y / len, z / len,
                                .5f + .25f * static_cast<float>(i % 5));
    }
    return lights;
}

[[nodiscard]] inline bool cpu_alu_discard(uint32_t px, uint32_t py) noexcept {
    auto checker = (((px >> 2u) ^ (py >> 2u)) & 1u) == 0u;
    auto threshold = ((px * 3u + py * 5u) % 17u) < 3u;
    return checker || threshold;
}

[[nodiscard]] float4 cpu_alu_shade(
    uint32_t px, uint32_t py, bool derivative_filter,
    const std::array<luisa::float4, 16u> &lights) noexcept {
    auto qx = static_cast<float>(px) * (1.f / 2048.f);
    auto qy = static_cast<float>(py) * (1.f / 2048.f);
    CpuV3 raw_n{2.f * qx - 1.f, 1.f - 2.f * qy, 1.25f};
    auto rough_raw = .35f + .25f * qx + .2f * qy;
    CpuV3 base{.15f + .5f * qx, .2f + .3f * qy, .25f};
    CpuV3 n;
    float rough;
    if (derivative_filter) {
        CpuV3 filtered{raw_n.x + .25f / 1024.f, raw_n.y + .25f / 1024.f, raw_n.z};
        n = cv_norm(filtered);
        rough = std::clamp(rough_raw + .45f / 2048.f, .05f, 1.f);
    } else {
        n = cv_norm(raw_n);
        rough = std::clamp(rough_raw, .05f, 1.f);
    }
    CpuV3 V{0.f, 0.f, 1.f};
    auto NdotV = std::max(cv_dot(n, V), 1e-4f);
    auto alpha = rough * rough;
    auto a2 = alpha * alpha;
    CpuV3 sum{0.f, 0.f, 0.f};
    for (auto &&light : lights) {
        CpuV3 L = cv_norm({light.x, light.y, light.z});
        CpuV3 H = cv_norm(cv_add(V, L));
        auto NdotL = std::max(cv_dot(n, L), 0.f);
        auto NdotH = std::max(cv_dot(n, H), 0.f);
        auto VdotH = std::max(cv_dot(V, H), 0.f);
        auto denom = NdotH * NdotH * (a2 - 1.f) + 1.f;
        auto D = a2 / (kPi * denom * denom);
        auto om = 1.f - VdotH;
        auto om2 = om * om;
        auto om5 = om2 * om2 * om;
        auto F = .04f + (1.f - .04f) * om5;
        auto k = rough + 1.f;
        k = k * k / 8.f;
        auto Gv = NdotV / (NdotV * (1.f - k) + k);
        auto Gl = NdotL / (NdotL * (1.f - k) + k);
        auto G = Gv * Gl;
        auto spec_scale = D * G / (4.f * NdotL * NdotV + 1e-4f);
        CpuV3 spec{F * spec_scale, F * spec_scale, F * spec_scale};
        CpuV3 diff{(1.f - F) * base.x / kPi,
                   (1.f - F) * base.y / kPi,
                   (1.f - F) * base.z / kPi};
        sum = cv_add(sum, cv_scale(cv_add(diff, spec), NdotL * light.w));
    }
    return make_float4(sum.x, sum.y, sum.z, 1.f);
}

// ---- GUI scene reference --------------------------------------------------

struct GuiQuad {
    float x0{0.f}, y0{0.f}, x1{0.f}, y1{0.f};
    float clip_min_x{0.f}, clip_min_y{0.f}, clip_max_x{0.f}, clip_max_y{0.f};
    float u0{0.f}, v0{0.f}, u1{1.f}, v1{1.f};
    float4 color{};
    uint32_t tex_id{0u};
};

struct GuiScene {
    luisa::vector<GuiQuad> quads;
    luisa::vector<GUIMeshVertex> vertices;
};

constexpr uint32_t kGuiExtentX = 1920u;
constexpr uint32_t kGuiExtentY = 1080u;
constexpr uint32_t kGuiQuads = 2000u;
constexpr uint32_t kGuiBatches = 32u;
constexpr uint32_t kGuiTextureSize = 256u;

[[nodiscard]] GuiScene make_gui_scene() noexcept {
    GuiScene scene;
    scene.quads.reserve(kGuiQuads);
    scene.vertices.reserve(static_cast<size_t>(kGuiQuads) * 6u);
    // 16 large translucent panels.
    for (auto i = 0u; i < 16u; ++i) {
        auto col = i % 4u;
        auto row = i / 4u;
        GuiQuad q;
        q.x0 = 8.f + static_cast<float>(col) * 478.f;
        q.y0 = 8.f + static_cast<float>(row) * 266.f;
        q.x1 = q.x0 + 464.f;
        q.y1 = q.y0 + 252.f;
        q.clip_min_x = 0.f;
        q.clip_min_y = 0.f;
        q.clip_max_x = static_cast<float>(kGuiExtentX);
        q.clip_max_y = static_cast<float>(kGuiExtentY);
        q.u0 = 0.f;
        q.v0 = 0.f;
        q.u1 = 1.f;
        q.v1 = 1.f;
        q.color = make_float4(.08f + .02f * static_cast<float>(col),
                              .10f + .02f * static_cast<float>(row),
                              .18f, .85f);
        q.tex_id = (i % 3u) == 0u ? 1u + (i % 4u) : 0u;
        scene.quads.emplace_back(q);
    }
    // 1984 UI widgets laid out on a grid.
    for (auto i = 0u; i < kGuiQuads - 16u; ++i) {
        auto col = i % 44u;
        auto row = i / 44u;
        auto x0 = 4.f + static_cast<float>(col) * 43.f + static_cast<float>((i * 7u) % 5u);
        auto y0 = 4.f + static_cast<float>(row) * 23.f + static_cast<float>((i * 3u) % 3u);
        auto w = 30.f + static_cast<float>((i * 11u) % 12u);
        auto h = 13.f + static_cast<float>((i * 5u) % 7u);
        GuiQuad q;
        q.x0 = x0;
        q.y0 = y0;
        q.x1 = std::min(x0 + w, static_cast<float>(kGuiExtentX - 2u));
        q.y1 = std::min(y0 + h, static_cast<float>(kGuiExtentY - 2u));
        q.clip_min_x = 0.f;
        q.clip_min_y = 0.f;
        q.clip_max_x = static_cast<float>(kGuiExtentX);
        q.clip_max_y = static_cast<float>(kGuiExtentY);
        if (i % 7u == 0u) {
            q.clip_max_x = x0 + .5f * (q.x1 - x0) + .25f;
        }
        if (i % 11u == 0u) {
            q.clip_max_y = y0 + .6f * (q.y1 - y0) + .25f;
        }
        if (i % 19u == 0u) {
            q.clip_min_x = x0 + .3f * (q.x1 - x0) + .5f + .125f;
        }
        q.u0 = 0.f;
        q.v0 = 0.f;
        q.u1 = 1.f;
        q.v1 = 1.f;
        auto r = static_cast<float>((i * 13u + 7u) & 255u) / 255.f;
        auto g = static_cast<float>((i * 29u + 17u) & 255u) / 255.f;
        auto b = static_cast<float>((i * 53u + 31u) & 255u) / 255.f;
        auto a = (i % 5u) == 0u ? .5f : ((i % 3u) == 0u ? .8f : 1.f);
        q.color = make_float4(.15f + .7f * r, .15f + .7f * g, .15f + .7f * b, a);
        q.tex_id = (i % 6u) == 0u ? 1u + (i % 4u) : 0u;
        scene.quads.emplace_back(q);
    }
    auto push_vertex = [&](GuiQuad const &q, float px, float py, float u, float v) noexcept {
        GUIMeshVertex vert{};
        vert.position = make_float4(px, py, 0.f, 0.f);
        vert.normal = make_float4(q.clip_min_x, q.clip_min_y, q.clip_max_x, q.clip_max_y);
        vert.tangent = make_float4(u, v, static_cast<float>(q.tex_id), 0.f);
        vert.color = q.color;
        scene.vertices.emplace_back(vert);
    };
    for (auto &&q : scene.quads) {
        // Triangle 1: TL, TR, BL. Triangle 2: TR, BR, BL.
        push_vertex(q, q.x0, q.y0, q.u0, q.v0);
        push_vertex(q, q.x1, q.y0, q.u1, q.v0);
        push_vertex(q, q.x0, q.y1, q.u0, q.v1);
        push_vertex(q, q.x1, q.y0, q.u1, q.v0);
        push_vertex(q, q.x1, q.y1, q.u1, q.v1);
        push_vertex(q, q.x0, q.y1, q.u0, q.v1);
    }
    return scene;
}

[[nodiscard]] float4 cpu_gui_expected(
    uint32_t px, uint32_t py, GuiScene const &scene,
    const std::array<CpuTexture, 5u> &textures) noexcept {
    auto dst = make_float4(.05f, .06f, .07f, 1.f);
    auto cx = static_cast<float>(px) + .5f;
    auto cy = static_cast<float>(py) + .5f;
    for (auto &&q : scene.quads) {
        if (!(cx > q.x0 && cx < q.x1 && cy > q.y0 && cy < q.y1)) { continue; }
        if (cx < q.clip_min_x - .5f || cy < q.clip_min_y - .5f ||
            cx > q.clip_max_x - .5f || cy > q.clip_max_y - .5f) {
            continue;
        }
        auto tx = (cx - q.x0) / (q.x1 - q.x0);
        auto ty = (cy - q.y0) / (q.y1 - q.y0);
        auto u = q.u0 + (q.u1 - q.u0) * tx;
        auto v = q.v0 + (q.v1 - q.v0) * ty;
        auto s = make_float4(1.f);
        if (q.tex_id != 0u) {
            s = cpu_sample_texture(textures[q.tex_id], u, v);
        }
        auto c = make_float4(q.color.x * s.x, q.color.y * s.y,
                             q.color.z * s.z, q.color.w * s.w);
        auto out = make_float4(c.x * c.w, c.y * c.w, c.z * c.w, c.w);
        auto inv = 1.f - out.w;
        dst = make_float4(out.x + dst.x * inv, out.y + dst.y * inv,
                          out.z + dst.z * inv, out.w + dst.w * inv);
    }
    return dst;
}

// ---------------------------------------------------------------------------
// Legacy host / RHI workloads
// ---------------------------------------------------------------------------

struct Workload {
    const char *name;
    uint32_t width;
    uint32_t draws;
    bool single_scene;
    bool additive;
    bool changing{false};
};

template<typename Bind>
void measure_draws(Device &device, Stream &stream, uint32_t rounds,
                   const Options &options, const MeshFormat &mesh,
                   const Buffer<float4> &vertices, const Bind &bind,
                   Workload work, CaseResult &result) {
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
        for (auto i = first; i < first + count; ++i) {
            scene.emplace_back(views, 3u, 1u, i);
        }
        list << bind(table(first), first).draw(std::move(scene), mesh, vp, state, nullptr, target);
    };
    auto encode = [&](CommandList &list, uint32_t count) {
        if (work.single_scene) {
            submit(list, 0u, count);
        } else {
            for (auto i = 0u; i < count; ++i) { submit(list, i, 1u); }
        }
    };
    auto clear = [&](CommandList &list) {
        auto ext = device.extension<RasterExt>();
        list << ext->clear_render_target(target.view(), make_float4(0.f));
    };
    auto verify = [&](uint32_t count) {
        luisa::vector<float4> colors(static_cast<size_t>(width) * width);
        stream << target.copy_to(luisa::span{colors}) << synchronize();
        auto n = work.additive ? static_cast<float>(count) : 1.f;
        float sum = 0.f;
        for (auto i = work.additive ? 0u : count - 1u; i < count; ++i) {
            sum += table(i)[i & 1023u];
        }
        for (auto y = 0u; y < width; ++y) {
            for (auto x = 0u; x < width; ++x) {
                auto expected = make_float4((x + .5f) * n, (y + .5f) * n, sum, n);
                auto actual = colors[y * width + x];
                LUISA_ASSERT(all(abs(actual - expected) < .0001f),
                             "{} pixel ({}, {}) was {}, expected {}.",
                             work.name, x, y, actual, expected);
            }
        }
    };
    BatchConfig cfg;
    cfg.draws_per_unit = work.draws;
    cfg.command_capacity = work.single_scene ? 1u : work.draws;
    cfg.gpu_bound = false;
    cfg.unit = "draws";
    cfg.workload_units = work.draws;
    measure_batches(device, stream, rounds, options, work.name, "host_rhi",
                    cfg, clear, encode, verify, result);
    result.note = work.single_scene
                      ? luisa::format("single draw command with {} meshes", work.draws)
                      : luisa::format("{} separate draw commands", work.draws);
}

void measure_mixed(Device &device, Stream &stream, uint32_t rounds,
                   const Options &options, MemoryBinaryIO &io,
                   const MeshFormat &mesh, const Buffer<float4> &vertices,
                   CaseResult &result) {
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
    for (auto i = 0u; i < values.size(); ++i) {
        values[i] = static_cast<float>((i * 13u + (i >> 6u)) % 251u);
    }
    for (auto y = 0u; y < kExtent; ++y) {
        for (auto x = 0u; x < kExtent; ++x) {
            texels[y * kExtent + x] = make_float4(static_cast<float>(x), static_cast<float>(y),
                                                  static_cast<float>(x ^ y), 1.f);
        }
    }
    stream << texture.copy_from(luisa::span{texels})
           << buffer.copy_from(luisa::span{values}) << synchronize();
    RasterStageKernel vs = [](Var<AppData> v, Float z) noexcept {
        return make_float4(v.position.xy(), z, 1.f);
    };
    RasterStageKernel ps = [](Float4 p, BufferFloat data, ImageFloat source, Float bias) noexcept {
        auto xy = make_uint2(p.xy());
        auto value = data.read((xy.x + xy.y * 3u + raster_object_id()) & 63u);
        return source.read(xy) + make_float4(value, bias, value + bias, 0.f);
    };
    RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
    auto stats_path = stats_file_for(options.stats_dir, "mixed");
    result.stats_path = stats_path;
    if (options.compile_rounds > 0u) {
        measure_compile_rounds(
            io, options.compile_rounds, stats_path,
            [&](const ShaderOption &opt) noexcept {
                return static_cast<bool>(device.compile(kernel, mesh, opt));
            },
            result.compile_cold, result.compile_hot);
        result.has_compile = true;
    }
    auto shader = compile_raster_with_stats(device, kernel, mesh, stats_path);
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
            auto less = (i & 4u) == 0u;
            state.depth_state.comparison = less ? Comparison::Less : Comparison::Greater;
            stencil.reference = static_cast<uint8_t>(i);
            auto pass = i % 17u != 16u;
            auto z = ((less == pass) ? .25f : .75f) + static_cast<float>(i) / 4096.f;
            auto view = buffer.view((i % kViews) * kViewSize, kViewSize);
            luisa::vector<RasterMesh> scene;
            scene.emplace_back(std::array{VertexBufferView{vertices}}, 3u, 1u, i);
            list << shader(z, view, texture, static_cast<float>(i + 1u))
                        .draw(std::move(scene), mesh, Viewport{0u, 0u, kExtent, kExtent},
                              state, &depth, target);
        }
    };
    auto clear = [&](CommandList &list) {
        auto ext = device.extension<RasterExt>();
        list << ext->clear_render_target(target.view(), make_float4(0.f))
             << depth.clear(.5f);
    };
    auto verify = [&](uint32_t count) {
        luisa::vector<float4> output(texels.size());
        stream << target.copy_to(luisa::span{output}) << synchronize();
        for (auto y = 0u; y < kExtent; ++y) {
            for (auto x = 0u; x < kExtent; ++x) {
                auto offset = y * kExtent + x;
                auto sum = make_float4(0.f);
                for (auto i = 0u; i < count; i += 2u) {
                    if (i % 17u == 16u) { continue; }
                    auto v = values[(i % kViews) * kViewSize + (x + y * 3u + i) % kViewSize];
                    auto bias = static_cast<float>(i + 1u);
                    sum += texels[offset] + make_float4(v, bias, v + bias, 0.f);
                }
                LUISA_ASSERT(all(abs(output[offset] - sum) < .0001f),
                             "Mixed pixel ({}, {}) was {}, expected {}.",
                             x, y, output[offset], sum);
            }
        }
    };
    BatchConfig cfg;
    cfg.draws_per_unit = kDrawCount;
    cfg.command_capacity = kDrawCount;
    cfg.gpu_bound = false;
    cfg.unit = "draws";
    cfg.workload_units = kDrawCount;
    measure_batches(device, stream, rounds, options, "mixed", "host_rhi",
                    cfg, clear, encode, verify, result);
    result.note = "256 draws with PSO/stencil/depth state changes";
}

// ---------------------------------------------------------------------------
// Workload: vs_geometry_heavy (131072 indexed triangles, 1024x1024)
// ---------------------------------------------------------------------------

void build_geometry_buffers(Device &device, Stream &stream,
                            Buffer<GeometryVertexInput> &vertices,
                            Buffer<uint> &indices) noexcept {
    luisa::vector<GeometryVertexInput> vertex_data(static_cast<size_t>(kGeometryDimension) * kGeometryDimension);
    for (auto cy = 0u; cy < kGeometryDimension; ++cy) {
        for (auto cx = 0u; cx < kGeometryDimension; ++cx) {
            vertex_data[static_cast<size_t>(cy) * kGeometryDimension + cx] = make_geometry_vertex(cx, cy);
        }
    }
    luisa::vector<uint> index_data(static_cast<size_t>(kGeometryTriangles) * 3u);
    auto out = index_data.begin();
    for (auto cy = 0u; cy < kGeometryCells; ++cy) {
        for (auto cx = 0u; cx < kGeometryCells; ++cx) {
            auto a = cy * kGeometryDimension + cx;
            auto b = a + 1u;
            auto c = a + kGeometryDimension;
            auto d = c + 1u;
            *out++ = a;
            *out++ = b;
            *out++ = c;
            *out++ = b;
            *out++ = d;
            *out++ = c;
        }
    }
    vertices = device.create_buffer<GeometryVertexInput>(vertex_data.size());
    indices = device.create_buffer<uint>(index_data.size());
    stream << vertices.copy_from(luisa::span{vertex_data})
           << indices.copy_from(luisa::span{index_data}) << synchronize();
}

[[nodiscard]] MeshFormat geometry_mesh_format() noexcept {
    MeshFormat mesh;
    mesh.emplace_vertex_stream(std::array{
        VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F},
        VertexAttribute{VertexAttributeType::Normal, PixelFormat::RGBA32F},
        VertexAttribute{VertexAttributeType::Tangent, PixelFormat::RGBA32F},
        VertexAttribute{VertexAttributeType::Color, PixelFormat::RGBA32F},
        VertexAttribute{VertexAttributeType::UV0, PixelFormat::RGBA32F}});
    return mesh;
}

void verify_geometry_target(Device &device, Stream &stream,
                            const Image<float> &target, bool vk) noexcept {
    luisa::vector<float4> pixels(static_cast<size_t>(kGeometryExtent) * kGeometryExtent);
    stream << target.copy_to(luisa::span{pixels}) << synchronize();
    for (auto i = 0u; i < pixels.size(); ++i) {
        LUISA_ASSERT(std::abs(pixels[i].w - 1.f) < 0.5f,
                     "vs_geometry_heavy uncovered pixel {} (alpha {}).", i, pixels[i].w);
    }
    auto model = make_geometry_model_matrix();
    auto view_proj = make_geometry_view_proj(vk);
    for (auto y = 11u; y < kGeometryExtent; y += 73u) {
        for (auto x = 17u; x < kGeometryExtent; x += 79u) {
            auto expected = cpu_geometry_expected(x, y, model, view_proj);
            auto actual = pixels[static_cast<size_t>(y) * kGeometryExtent + x];
            LUISA_ASSERT(all(abs(actual - expected) < .003f),
                         "vs_geometry_heavy pixel ({}, {}) was {}, expected {}.",
                         x, y, actual, expected);
        }
    }
}

void run_vs_geometry_heavy(Device &device, Stream &stream, MemoryBinaryIO &io,
                           const Options &options, CaseResult &result) {
    auto vk = options.backend == "vk";
    auto mesh = geometry_mesh_format();
    auto vertices = device.create_buffer<GeometryVertexInput>(1u);
    auto indices = device.create_buffer<uint>(1u);
    build_geometry_buffers(device, stream, vertices, indices);
    auto model = make_geometry_model_matrix();
    auto view_proj = make_geometry_view_proj(vk);

    RasterStageKernel vs = [](Var<GeometryVertexInput> v, Float4x4 model,
                              Float4x4 view_proj) noexcept {
        auto world = model * make_float4(v.position.xyz(), 1.f);
        auto clip = view_proj * world;
        auto n = normalize((model * make_float4(v.normal.xyz(), 0.f)).xyz());
        auto t = normalize((model * make_float4(v.tangent.xyz(), 0.f)).xyz());
        t = normalize(t - n * dot(n, t));
        Var<GeometryVaryings> o;
        o.position = clip;
        o.normal = n;
        o.tangent = t;
        o.uv = v.uv0.xy();
        o.color = v.color;
        return o;
    };
    RasterStageKernel ps = [](Var<GeometryVaryings> v) noexcept {
        auto n = normalize(v.normal);
        auto t = normalize(v.tangent);
        auto s = clamp(dot(n, t), -1.f, 1.f) * .5f + .5f;
        return v.color * make_float4(v.uv * .5f + .25f, s, 1.f);
    };
    RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
    auto stats_path = stats_file_for(options.stats_dir, "vs_geometry_heavy");
    result.stats_path = stats_path;
    if (options.compile_rounds > 0u) {
        measure_compile_rounds(
            io, options.compile_rounds, stats_path,
            [&](const ShaderOption &opt) noexcept {
                return static_cast<bool>(device.compile(kernel, mesh, opt));
            },
            result.compile_cold, result.compile_hot);
        result.has_compile = true;
    }
    auto shader = compile_raster_with_stats(device, kernel, mesh, stats_path);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, kGeometryExtent, kGeometryExtent, 1u, false, true);
    std::array views{VertexBufferView{vertices}};
    RasterState state{};
    state.cull_mode = CullMode::None;
    Viewport vp{0u, 0u, kGeometryExtent, kGeometryExtent};
    auto encode = [&](CommandList &list, uint32_t) {
        luisa::vector<RasterMesh> scene;
        scene.emplace_back(views, indices.view(), 1u, 0u);
        list << shader(model, view_proj).draw(std::move(scene), mesh, vp, state, nullptr, target);
    };
    auto clear = [&](CommandList &list) {
        auto ext = device.extension<RasterExt>();
        list << ext->clear_render_target(target.view(), make_float4(0.f));
    };
    auto verify = [&](uint32_t) { verify_geometry_target(device, stream, target, vk); };
    BatchConfig cfg;
    cfg.draws_per_unit = 1u;
    cfg.command_capacity = 1u;
    cfg.gpu_bound = true;
    cfg.default_inner_repeats = 16u;
    cfg.unit = "triangles";
    cfg.workload_units = static_cast<double>(kGeometryTriangles);
    measure_batches(device, stream, options.draw_rounds, options,
                    "vs_geometry_heavy", "gpu_raster", cfg, clear, encode, verify, result);
    result.note = "131072 indexed triangles, 1024x1024, 5 vertex attributes";
}

// ---- Native GLSL counterpart (Vulkan) -------------------------------------

constexpr const char *kGeometryGlslVs = R"(#version 450
layout(location = 0) in vec4 in_position;
layout(location = 1) in vec4 in_normal;
layout(location = 2) in vec4 in_tangent;
layout(location = 3) in vec4 in_color;
layout(location = 4) in vec4 in_uv0;
layout(push_constant) uniform Push {
    mat4 model;
    mat4 view_proj;
} u;
layout(location = 0) out vec3 v_normal;
layout(location = 1) noperspective out vec3 v_tangent;
layout(location = 2) centroid out vec2 v_uv;
layout(location = 3) flat out vec4 v_color;
void main() {
    vec4 world = u.model * vec4(in_position.xyz, 1.0);
    vec4 clip = u.view_proj * world;
    vec3 n = normalize((u.model * vec4(in_normal.xyz, 0.0)).xyz);
    vec3 t = normalize((u.model * vec4(in_tangent.xyz, 0.0)).xyz);
    t = normalize(t - n * dot(n, t));
    gl_Position = clip;
    v_normal = n;
    v_tangent = t;
    v_uv = in_uv0.xy;
    v_color = in_color;
}
)";

constexpr const char *kGeometryGlslPs = R"(#version 450
layout(location = 0) in vec3 v_normal;
layout(location = 1) noperspective in vec3 v_tangent;
layout(location = 2) centroid in vec2 v_uv;
layout(location = 3) flat in vec4 v_color;
layout(location = 0) out vec4 o_color;
void main() {
    vec3 n = normalize(v_normal);
    vec3 t = normalize(v_tangent);
    float s = clamp(dot(n, t), -1.0, 1.0) * 0.5 + 0.5;
    o_color = v_color * vec4(v_uv * 0.5 + 0.25, s, 1.0);
}
)";

void run_vs_geometry_heavy_native(Device &device, Stream &stream,
                                  const Options &options, CaseResult &result) {
    auto ext = device.extension<NativeShaderExt>();
    if (ext == nullptr) {
        LUISA_WARNING("Skipping vs_geometry_heavy_native_glsl: no NativeShaderExt.");
        return;
    }
    auto mesh = geometry_mesh_format();
    auto vertices = device.create_buffer<GeometryVertexInput>(1u);
    auto indices = device.create_buffer<uint>(1u);
    build_geometry_buffers(device, stream, vertices, indices);
    auto model = make_geometry_model_matrix();
    auto view_proj = make_geometry_view_proj(true);

    NativeRasterShaderCompileInfo info;
    info.vertex.language = NativeShaderLanguage::GLSL;
    info.vertex.source = kGeometryGlslVs;
    info.vertex.entry_point = "main";
    info.vertex.push_constant_size = 128u;
    info.pixel.language = NativeShaderLanguage::GLSL;
    info.pixel.source = kGeometryGlslPs;
    info.pixel.entry_point = "main";
    info.pixel.push_constant_size = 0u;

    luisa::vector<double> compile_samples;
    if (options.compile_rounds > 0u) {
        compile_samples.resize(options.compile_rounds);
        for (auto i = 0u; i < options.compile_rounds; ++i) {
            luisa::Clock clock;
            auto compiled = ext->compile_raster(info);
            compile_samples[i] = clock.toc();
            LUISA_ASSERT(compiled.ok(), "Native geometry GLSL compile failed: {}", compiled.error);
        }
        result.glsl_compile_ms = summarize(compile_samples).median;
    }
    auto compiled = ext->compile_raster(info);
    LUISA_ASSERT(compiled.ok(), "Native geometry GLSL compile failed: {}", compiled.error);
    luisa::Clock load_clock;
    auto metadata = ext->load_raster(compiled);
    result.shader_load_ms = load_clock.toc();
    LUISA_ASSERT(metadata.valid(), "Native geometry GLSL load failed.");
    NativeRasterShader shader{*ext, std::move(metadata)};

    auto target = device.create_image<float>(PixelStorage::FLOAT4, kGeometryExtent, kGeometryExtent, 1u, false, true);
    std::array views{VertexBufferView{vertices}};
    RasterState state{};
    state.cull_mode = CullMode::None;
    Viewport vp{0u, 0u, kGeometryExtent, kGeometryExtent};
    auto encode = [&](CommandList &list, uint32_t) {
        luisa::vector<RasterMesh> scene;
        scene.emplace_back(views, indices.view(), 1u, 0u);
        auto launcher = shader.launcher();
        launcher.add_uniform(model).add_uniform(view_proj);
        list << std::move(launcher).draw(std::move(scene), mesh, vp, state, nullptr, target);
    };
    auto clear = [&](CommandList &list) {
        auto raster_ext = device.extension<RasterExt>();
        list << raster_ext->clear_render_target(target.view(), make_float4(0.f));
    };
    auto verify = [&](uint32_t) { verify_geometry_target(device, stream, target, true); };
    BatchConfig cfg;
    cfg.draws_per_unit = 1u;
    cfg.command_capacity = 1u;
    cfg.gpu_bound = true;
    cfg.default_inner_repeats = 16u;
    cfg.unit = "triangles";
    cfg.workload_units = static_cast<double>(kGeometryTriangles);
    measure_batches(device, stream, options.draw_rounds, options,
                    "vs_geometry_heavy_native_glsl", "gpu_native_glsl",
                    cfg, clear, encode, verify, result);
    result.note = "hand-written GLSL 450 VS+PS via NativeShaderExt";
}

// ---------------------------------------------------------------------------
// Workload: ps_alu_derivative_discard (2048x2048 GGX + derivatives + discard)
// ---------------------------------------------------------------------------

constexpr uint32_t kAluExtent = 2048u;

void run_ps_alu_variant(Device &device, Stream &stream, MemoryBinaryIO &io,
                        const Options &options, bool with_discard, CaseResult &result) {
    auto name = with_discard ? "ps_alu_with_discard" : "ps_alu_no_discard";
    auto mesh = MeshFormat{};
    mesh.emplace_vertex_stream(std::array{
        VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F}});
    auto vertices = device.create_buffer<float4>(3u);
    auto points = kTriangle;
    if (options.backend == "vk") {
        for (auto &p : points) { p.y = -p.y; }
    }
    stream << vertices.copy_from(luisa::span{points}) << synchronize();
    auto lights = device.create_buffer<float4>(16u);
    auto light_data = make_alu_lights();
    stream << lights.copy_from(luisa::span{light_data}) << synchronize();
    auto target = device.create_image<float>(PixelStorage::FLOAT4, kAluExtent, kAluExtent, 1u, false, true);

    RasterStageKernel vs = [](Var<AppData> v) noexcept {
        return make_float4(v.position.xy(), 0.5f, 1.f);
    };
    RasterStageKernel ps_no_discard = [](Float4 p, BufferFloat4 lights) noexcept {
        auto q = (p.xy() - .5f) * (1.f / 2048.f);
        auto raw_n = make_float3(2.f * q.x - 1.f, 1.f - 2.f * q.y, 1.25f);
        auto n = normalize(raw_n + abs(ddx(raw_n)) * .25f + abs(ddy(raw_n)) * .25f);
        auto rough_raw = .35f + .25f * q.x + .2f * q.y;
        auto rough = clamp(rough_raw + abs(ddx(rough_raw)) + abs(ddy(rough_raw)), .05f, 1.f);
        auto base = make_float3(.15f + .5f * q.x, .2f + .3f * q.y, .25f);
        auto V = make_float3(0.f, 0.f, 1.f);
        auto NdotV = max(dot(n, V), 1e-4f);
        auto alpha = rough * rough;
        auto a2 = alpha * alpha;
        auto sum = def(make_float3(0.f));
        $for (i, 16u) {
            auto light = lights.read(i);
            auto L = normalize(light.xyz());
            auto H = normalize(V + L);
            auto NdotL = max(dot(n, L), 0.f);
            auto NdotH = max(dot(n, H), 0.f);
            auto VdotH = max(dot(V, H), 0.f);
            auto denom = NdotH * NdotH * (a2 - 1.f) + 1.f;
            auto D = a2 / (3.14159265358979323846f * denom * denom);
            auto om = 1.f - VdotH;
            auto om2 = om * om;
            auto om5 = om2 * om2 * om;
            auto F = .04f + (1.f - .04f) * om5;
            auto k = rough + 1.f;
            k = k * k / 8.f;
            auto Gv = NdotV / (NdotV * (1.f - k) + k);
            auto Gl = NdotL / (NdotL * (1.f - k) + k);
            auto G = Gv * Gl;
            auto spec_scale = D * G / (4.f * NdotL * NdotV + 1e-4f);
            auto spec = make_float3(F * spec_scale);
            auto diff = (1.f - F) * base / 3.14159265358979323846f;
            sum += (diff + spec) * (NdotL * light.w);
        };
        return make_float4(sum, 1.f);
    };
    RasterStageKernel ps_with_discard = [](Float4 p, BufferFloat4 lights) noexcept {
        auto xy = make_uint2(p.xy());
        auto checker = (((xy.x >> 2u) ^ (xy.y >> 2u)) & 1u) == 0u;
        auto threshold = ((xy.x * 3u + xy.y * 5u) % 17u) < 3u;
        $if (checker | threshold) { raster_discard(); };
        auto q = (p.xy() - .5f) * (1.f / 2048.f);
        auto raw_n = make_float3(2.f * q.x - 1.f, 1.f - 2.f * q.y, 1.25f);
        auto n = normalize(raw_n + abs(ddx(raw_n)) * .25f + abs(ddy(raw_n)) * .25f);
        auto rough_raw = .35f + .25f * q.x + .2f * q.y;
        auto rough = clamp(rough_raw + abs(ddx(rough_raw)) + abs(ddy(rough_raw)), .05f, 1.f);
        auto base = make_float3(.15f + .5f * q.x, .2f + .3f * q.y, .25f);
        auto V = make_float3(0.f, 0.f, 1.f);
        auto NdotV = max(dot(n, V), 1e-4f);
        auto alpha = rough * rough;
        auto a2 = alpha * alpha;
        auto sum = def(make_float3(0.f));
        $for (i, 16u) {
            auto light = lights.read(i);
            auto L = normalize(light.xyz());
            auto H = normalize(V + L);
            auto NdotL = max(dot(n, L), 0.f);
            auto NdotH = max(dot(n, H), 0.f);
            auto VdotH = max(dot(V, H), 0.f);
            auto denom = NdotH * NdotH * (a2 - 1.f) + 1.f;
            auto D = a2 / (3.14159265358979323846f * denom * denom);
            auto om = 1.f - VdotH;
            auto om2 = om * om;
            auto om5 = om2 * om2 * om;
            auto F = .04f + (1.f - .04f) * om5;
            auto k = rough + 1.f;
            k = k * k / 8.f;
            auto Gv = NdotV / (NdotV * (1.f - k) + k);
            auto Gl = NdotL / (NdotL * (1.f - k) + k);
            auto G = Gv * Gl;
            auto spec_scale = D * G / (4.f * NdotL * NdotV + 1e-4f);
            auto spec = make_float3(F * spec_scale);
            auto diff = (1.f - F) * base / 3.14159265358979323846f;
            sum += (diff + spec) * (NdotL * light.w);
        };
        return make_float4(sum, 1.f);
    };
    RasterStageKernel ps = with_discard ? ps_with_discard : ps_no_discard;
    RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
    auto stats_path = stats_file_for(options.stats_dir, name);
    result.stats_path = stats_path;
    if (options.compile_rounds > 0u) {
        measure_compile_rounds(
            io, options.compile_rounds, stats_path,
            [&](const ShaderOption &opt) noexcept {
                return static_cast<bool>(device.compile(kernel, mesh, opt));
            },
            result.compile_cold, result.compile_hot);
        result.has_compile = true;
    }
    auto shader = compile_raster_with_stats(device, kernel, mesh, stats_path);
    std::array views{VertexBufferView{vertices}};
    RasterState state{};
    state.cull_mode = CullMode::None;
    Viewport vp{0u, 0u, kAluExtent, kAluExtent};
    auto encode = [&](CommandList &list, uint32_t) {
        luisa::vector<RasterMesh> scene;
        scene.emplace_back(views, 3u, 1u, 0u);
        list << shader(lights).draw(std::move(scene), mesh, vp, state, nullptr, target);
    };
    auto clear = [&](CommandList &list) {
        auto ext = device.extension<RasterExt>();
        list << ext->clear_render_target(target.view(), make_float4(-2.f, -3.f, -4.f, -5.f));
    };
    auto verify = [&](uint32_t) {
        luisa::vector<float4> pixels(static_cast<size_t>(kAluExtent) * kAluExtent);
        stream << target.copy_to(luisa::span{pixels}) << synchronize();
        for (auto y = 0u; y < kAluExtent; ++y) {
            for (auto x = 0u; x < kAluExtent; ++x) {
                auto actual = pixels[static_cast<size_t>(y) * kAluExtent + x];
                auto killed = with_discard && cpu_alu_discard(x, y);
                if (killed) {
                    LUISA_ASSERT(actual.w == -5.f,
                                 "ps_alu discarded pixel ({}, {}) was written: {}.",
                                 x, y, actual);
                } else {
                    LUISA_ASSERT(actual.w == 1.f,
                                 "ps_alu kept pixel ({}, {}) was missing: {}.",
                                 x, y, actual);
                }
            }
        }
        for (auto i = 0u; i < 128u; ++i) {
            auto x = (i * 37u + 13u) % kAluExtent;
            auto y = (i * 91u + 7u) % kAluExtent;
            if (with_discard && cpu_alu_discard(x, y)) { continue; }
            auto expected = cpu_alu_shade(x, y, true, light_data);
            auto actual = pixels[static_cast<size_t>(y) * kAluExtent + x];
            auto tolerance = 2e-3f + 2e-3f * std::max({std::abs(expected.x), std::abs(expected.y), std::abs(expected.z)});
            LUISA_ASSERT(all(abs(actual - expected) <= make_float4(tolerance, tolerance, tolerance, 1e-4f)),
                         "ps_alu pixel ({}, {}) was {}, expected {}.",
                         x, y, actual, expected);
        }
    };
    BatchConfig cfg;
    cfg.draws_per_unit = 1u;
    cfg.command_capacity = 1u;
    cfg.gpu_bound = true;
    cfg.default_inner_repeats = 16u;
    cfg.unit = "pixels";
    cfg.workload_units = static_cast<double>(kAluExtent) * kAluExtent;
    measure_batches(device, stream, options.draw_rounds, options,
                    name, "gpu_raster", cfg, clear, encode, verify, result);
    result.note = with_discard ? "16-light GGX + ddx/ddy + checker/threshold discard"
                               : "16-light GGX + ddx/ddy";
}

constexpr const char *kAluGlslVs = R"(#version 450
layout(location = 0) in vec4 in_position;
void main() {
    gl_Position = vec4(in_position.xyz, 1.0);
}
)";

constexpr const char *kAluGlslPs = R"(#version 450
layout(set = 0, binding = 0) readonly buffer Lights {
    vec4 lights[];
};
layout(location = 0) out vec4 o_color;
const float PI = 3.14159265358979323846;
void main() {
    vec2 q = (gl_FragCoord.xy - 0.5) / 2048.0;
    vec3 raw_n = vec3(2.0 * q.x - 1.0, 1.0 - 2.0 * q.y, 1.25);
    vec3 dn = abs(dFdxFine(raw_n)) * 0.25 + abs(dFdyFine(raw_n)) * 0.25;
    float rough_raw = 0.35 + 0.25 * q.x + 0.2 * q.y;
    float drough = abs(dFdxFine(rough_raw)) + abs(dFdyFine(rough_raw));
    ivec2 xy = ivec2(floor(gl_FragCoord.xy));
    bool checker = ((((xy.x >> 2) ^ (xy.y >> 2)) & 1) == 0);
    bool threshold = (((xy.x * 3 + xy.y * 5) % 17) < 3);
    if (checker || threshold) { discard; }
    vec3 n = normalize(raw_n + dn);
    float rough = clamp(rough_raw + drough, 0.05, 1.0);
    vec3 base_color = vec3(0.15 + 0.5 * q.x, 0.2 + 0.3 * q.y, 0.25);
    vec3 V = vec3(0.0, 0.0, 1.0);
    float NdotV = max(dot(n, V), 1e-4);
    float alpha = rough * rough;
    float a2 = alpha * alpha;
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 16; ++i) {
        vec4 light = lights[i];
        vec3 L = normalize(light.xyz);
        vec3 H = normalize(V + L);
        float NdotL = max(dot(n, L), 0.0);
        float NdotH = max(dot(n, H), 0.0);
        float VdotH = max(dot(V, H), 0.0);
        float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
        float D = a2 / (PI * denom * denom);
        float om = 1.0 - VdotH;
        float om2 = om * om;
        float om5 = om2 * om2 * om;
        float F = 0.04 + (1.0 - 0.04) * om5;
        float k = rough + 1.0;
        k = k * k / 8.0;
        float Gv = NdotV / (NdotV * (1.0 - k) + k);
        float Gl = NdotL / (NdotL * (1.0 - k) + k);
        float G = Gv * Gl;
        float spec_scale = D * G / (4.0 * NdotL * NdotV + 1e-4);
        vec3 spec = vec3(F * spec_scale);
        vec3 diff = (1.0 - F) * base_color / PI;
        sum += (diff + spec) * (NdotL * light.w);
    }
    o_color = vec4(sum, 1.0);
}
)";

void run_ps_alu_native(Device &device, Stream &stream,
                       const Options &options, CaseResult &result) {
    auto ext = device.extension<NativeShaderExt>();
    if (ext == nullptr) {
        LUISA_WARNING("Skipping ps_alu_native_glsl: no NativeShaderExt.");
        return;
    }
    MeshFormat mesh;
    mesh.emplace_vertex_stream(std::array{
        VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F}});
    auto vertices = device.create_buffer<float4>(3u);
    auto points = kTriangle;
    for (auto &p : points) { p.y = -p.y; }
    stream << vertices.copy_from(luisa::span{points}) << synchronize();
    auto lights = device.create_buffer<float4>(16u);
    auto light_data = make_alu_lights();
    stream << lights.copy_from(luisa::span{light_data}) << synchronize();
    auto target = device.create_image<float>(PixelStorage::FLOAT4, kAluExtent, kAluExtent, 1u, false, true);

    NativeRasterShaderCompileInfo info;
    info.vertex.language = NativeShaderLanguage::GLSL;
    info.vertex.source = kAluGlslVs;
    info.vertex.entry_point = "main";
    info.vertex.push_constant_size = 0u;
    info.pixel.language = NativeShaderLanguage::GLSL;
    info.pixel.source = kAluGlslPs;
    info.pixel.entry_point = "main";
    info.pixel.push_constant_size = 0u;

    luisa::vector<double> compile_samples;
    if (options.compile_rounds > 0u) {
        compile_samples.resize(options.compile_rounds);
        for (auto i = 0u; i < options.compile_rounds; ++i) {
            luisa::Clock clock;
            auto compiled = ext->compile_raster(info);
            compile_samples[i] = clock.toc();
            LUISA_ASSERT(compiled.ok(), "Native ALU GLSL compile failed: {}", compiled.error);
        }
        result.glsl_compile_ms = summarize(compile_samples).median;
    }
    auto compiled = ext->compile_raster(info);
    LUISA_ASSERT(compiled.ok(), "Native ALU GLSL compile failed: {}", compiled.error);
    LUISA_ASSERT(compiled.bindings.size() == 1u, "Expected one SSBO binding for native ALU shader.");
    luisa::Clock load_clock;
    auto metadata = ext->load_raster(compiled);
    result.shader_load_ms = load_clock.toc();
    LUISA_ASSERT(metadata.valid(), "Native ALU GLSL load failed.");
    NativeRasterShader shader{*ext, std::move(metadata)};

    std::array views{VertexBufferView{vertices}};
    RasterState state{};
    state.cull_mode = CullMode::None;
    Viewport vp{0u, 0u, kAluExtent, kAluExtent};
    auto encode = [&](CommandList &list, uint32_t) {
        luisa::vector<RasterMesh> scene;
        scene.emplace_back(views, 3u, 1u, 0u);
        auto launcher = shader.launcher();
        launcher.add_buffer_by_index(0u, lights.view(), Usage::READ);
        list << std::move(launcher).draw(std::move(scene), mesh, vp, state, nullptr, target);
    };
    auto clear = [&](CommandList &list) {
        auto raster_ext = device.extension<RasterExt>();
        list << raster_ext->clear_render_target(target.view(), make_float4(-2.f, -3.f, -4.f, -5.f));
    };
    auto verify = [&](uint32_t) {
        luisa::vector<float4> pixels(static_cast<size_t>(kAluExtent) * kAluExtent);
        stream << target.copy_to(luisa::span{pixels}) << synchronize();
        for (auto y = 0u; y < kAluExtent; ++y) {
            for (auto x = 0u; x < kAluExtent; ++x) {
                auto actual = pixels[static_cast<size_t>(y) * kAluExtent + x];
                auto killed = cpu_alu_discard(x, y);
                LUISA_ASSERT(actual.w == (killed ? -5.f : 1.f),
                             "ps_alu_native_glsl pixel ({}, {}) mask mismatch: {}.",
                             x, y, actual);
            }
        }
        for (auto i = 0u; i < 128u; ++i) {
            auto x = (i * 53u + 19u) % kAluExtent;
            auto y = (i * 67u + 11u) % kAluExtent;
            if (cpu_alu_discard(x, y)) { continue; }
            auto expected = cpu_alu_shade(x, y, true, light_data);
            auto actual = pixels[static_cast<size_t>(y) * kAluExtent + x];
            auto tolerance = 3e-3f + 3e-3f * std::max({std::abs(expected.x), std::abs(expected.y), std::abs(expected.z)});
            LUISA_ASSERT(all(abs(actual - expected) <= make_float4(tolerance, tolerance, tolerance, 1e-4f)),
                         "ps_alu_native_glsl pixel ({}, {}) was {}, expected {}.",
                         x, y, actual, expected);
        }
    };
    BatchConfig cfg;
    cfg.draws_per_unit = 1u;
    cfg.command_capacity = 1u;
    cfg.gpu_bound = true;
    cfg.default_inner_repeats = 16u;
    cfg.unit = "pixels";
    cfg.workload_units = static_cast<double>(kAluExtent) * kAluExtent;
    measure_batches(device, stream, options.draw_rounds, options,
                    "ps_alu_native_glsl", "gpu_native_glsl",
                    cfg, clear, encode, verify, result);
    result.note = "hand-written GLSL 450 PS with SSBO and discard";
}

void run_ps_alu_compute(Device &device, Stream &stream, MemoryBinaryIO &io,
                        const Options &options, CaseResult &result) {
    auto lights = device.create_buffer<float4>(16u);
    auto light_data = make_alu_lights();
    stream << lights.copy_from(luisa::span{light_data}) << synchronize();
    auto target = device.create_image<float>(PixelStorage::FLOAT4, kAluExtent, kAluExtent, 1u, false, true);

    Kernel2D kernel = [](ImageFloat dst, BufferFloat4 lights) noexcept {
        auto xy = dispatch_id().xy();
        auto q = make_float2(xy) * (1.f / 2048.f);
        auto raw_n = make_float3(2.f * q.x - 1.f, 1.f - 2.f * q.y, 1.25f);
        auto n = normalize(raw_n);
        auto rough_raw = .35f + .25f * q.x + .2f * q.y;
        auto rough = clamp(rough_raw, .05f, 1.f);
        auto base = make_float3(.15f + .5f * q.x, .2f + .3f * q.y, .25f);
        auto V = make_float3(0.f, 0.f, 1.f);
        auto NdotV = max(dot(n, V), 1e-4f);
        auto alpha = rough * rough;
        auto a2 = alpha * alpha;
        auto sum = def(make_float3(0.f));
        $for (i, 16u) {
            auto light = lights.read(i);
            auto L = normalize(light.xyz());
            auto H = normalize(V + L);
            auto NdotL = max(dot(n, L), 0.f);
            auto NdotH = max(dot(n, H), 0.f);
            auto VdotH = max(dot(V, H), 0.f);
            auto denom = NdotH * NdotH * (a2 - 1.f) + 1.f;
            auto D = a2 / (3.14159265358979323846f * denom * denom);
            auto om = 1.f - VdotH;
            auto om2 = om * om;
            auto om5 = om2 * om2 * om;
            auto F = .04f + (1.f - .04f) * om5;
            auto k = rough + 1.f;
            k = k * k / 8.f;
            auto Gv = NdotV / (NdotV * (1.f - k) + k);
            auto Gl = NdotL / (NdotL * (1.f - k) + k);
            auto G = Gv * Gl;
            auto spec_scale = D * G / (4.f * NdotL * NdotV + 1e-4f);
            auto spec = make_float3(F * spec_scale);
            auto diff = (1.f - F) * base / 3.14159265358979323846f;
            sum += (diff + spec) * (NdotL * light.w);
        };
        dst.write(xy, make_float4(sum, 1.f));
    };
    auto stats_path = stats_file_for(options.stats_dir, "ps_alu_compute_ref");
    result.stats_path = stats_path;
    if (options.compile_rounds > 0u) {
        measure_compile_rounds(
            io, options.compile_rounds, stats_path,
            [&](const ShaderOption &opt) noexcept {
                return static_cast<bool>(device.compile(kernel, opt));
            },
            result.compile_cold, result.compile_hot, false);
        result.has_compile = true;
    }
    auto shader = compile_compute_with_stats(device, kernel, stats_path);
    auto encode = [&](CommandList &list, uint32_t) {
        list << shader(target, lights).dispatch(kAluExtent, kAluExtent);
    };
    auto clear = [](CommandList &) {};
    auto verify = [&](uint32_t) {
        luisa::vector<float4> pixels(static_cast<size_t>(kAluExtent) * kAluExtent);
        stream << target.copy_to(luisa::span{pixels}) << synchronize();
        for (auto i = 0u; i < 128u; ++i) {
            auto x = (i * 41u + 9u) % kAluExtent;
            auto y = (i * 89u + 3u) % kAluExtent;
            auto expected = cpu_alu_shade(x, y, false, light_data);
            auto actual = pixels[static_cast<size_t>(y) * kAluExtent + x];
            auto tolerance = 2e-3f + 2e-3f * std::max({std::abs(expected.x), std::abs(expected.y), std::abs(expected.z)});
            LUISA_ASSERT(all(abs(actual - expected) <= make_float4(tolerance, tolerance, tolerance, 1e-4f)),
                         "ps_alu_compute_ref pixel ({}, {}) was {}, expected {}.",
                         x, y, actual, expected);
        }
    };
    BatchConfig cfg;
    cfg.draws_per_unit = 1u;
    cfg.command_capacity = 1u;
    cfg.gpu_bound = true;
    cfg.default_inner_repeats = 16u;
    cfg.unit = "pixels";
    cfg.workload_units = static_cast<double>(kAluExtent) * kAluExtent;
    measure_batches(device, stream, options.draw_rounds, options,
                    "ps_alu_compute_ref", "gpu_compute",
                    cfg, clear, encode, verify, result);
    result.note = "Kernel2D GGX roofline (no derivatives, no discard)";
}

// Warp-coherent 32x32 tile discard (50% of screen discarded in full 32x32 blocks):
// - with_pre_deriv = false: no quad ops in shader -> tests true hardware warp early-exit;
// - with_pre_deriv = true: ddx/ddy computed BEFORE raster_discard() (zero quad ops after discard)
//   -> tests whether whole-stage quad protection forces discarded warps back into the GGX loop.
void run_ps_alu_tile_discard(Device &device, Stream &stream, MemoryBinaryIO &io,
                             const Options &options, bool with_pre_deriv, CaseResult &result) {
    auto name = with_pre_deriv ? "ps_alu_tile_discard_pre_deriv" : "ps_alu_tile_discard_no_deriv";
    auto mesh = MeshFormat{};
    mesh.emplace_vertex_stream(std::array{
        VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F}});
    auto vertices = device.create_buffer<float4>(3u);
    auto points = kTriangle;
    if (options.backend == "vk") {
        for (auto &p : points) { p.y = -p.y; }
    }
    stream << vertices.copy_from(luisa::span{points}) << synchronize();
    auto lights = device.create_buffer<float4>(16u);
    auto light_data = make_alu_lights();
    stream << lights.copy_from(luisa::span{light_data}) << synchronize();
    auto target = device.create_image<float>(PixelStorage::FLOAT4, kAluExtent, kAluExtent, 1u, false, true);

    RasterStageKernel vs = [](Var<AppData> v) noexcept {
        return make_float4(v.position.xy(), 0.5f, 1.f);
    };
    RasterStageKernel ps_no_deriv = [](Float4 p, BufferFloat4 lights) noexcept {
        auto xy = make_uint2(p.xy());
        auto tile_kill = (((xy.x >> 5u) ^ (xy.y >> 5u)) & 1u) == 0u;
        $if (tile_kill) { raster_discard(); };
        auto q = (p.xy() - .5f) * (1.f / 2048.f);
        auto raw_n = make_float3(2.f * q.x - 1.f, 1.f - 2.f * q.y, 1.25f);
        auto n = normalize(raw_n);
        auto rough = clamp(.35f + .25f * q.x + .2f * q.y, .05f, 1.f);
        auto base = make_float3(.15f + .5f * q.x, .2f + .3f * q.y, .25f);
        auto V = make_float3(0.f, 0.f, 1.f);
        auto NdotV = max(dot(n, V), 1e-4f);
        auto alpha = rough * rough;
        auto a2 = alpha * alpha;
        auto sum = def(make_float3(0.f));
        $for (i, 16u) {
            auto light = lights.read(i);
            auto L = normalize(light.xyz());
            auto H = normalize(V + L);
            auto NdotL = max(dot(n, L), 0.f);
            auto NdotH = max(dot(n, H), 0.f);
            auto VdotH = max(dot(V, H), 0.f);
            auto denom = NdotH * NdotH * (a2 - 1.f) + 1.f;
            auto D = a2 / (3.14159265358979323846f * denom * denom);
            auto om = 1.f - VdotH;
            auto om2 = om * om;
            auto om5 = om2 * om2 * om;
            auto F = .04f + (1.f - .04f) * om5;
            auto k = rough + 1.f;
            k = k * k / 8.f;
            auto Gv = NdotV / (NdotV * (1.f - k) + k);
            auto Gl = NdotL / (NdotL * (1.f - k) + k);
            auto G = Gv * Gl;
            auto spec_scale = D * G / (4.f * NdotL * NdotV + 1e-4f);
            auto spec = make_float3(F * spec_scale);
            auto diff = (1.f - F) * base / 3.14159265358979323846f;
            sum += (diff + spec) * (NdotL * light.w);
        };
        return make_float4(sum, 1.f);
    };
    RasterStageKernel ps_pre_deriv = [](Float4 p, BufferFloat4 lights) noexcept {
        auto q = (p.xy() - .5f) * (1.f / 2048.f);
        auto raw_n = make_float3(2.f * q.x - 1.f, 1.f - 2.f * q.y, 1.25f);
        auto dn = abs(ddx(raw_n)) * .25f + abs(ddy(raw_n)) * .25f;
        auto rough_raw = .35f + .25f * q.x + .2f * q.y;
        auto dr = abs(ddx(rough_raw)) + abs(ddy(rough_raw));
        auto xy = make_uint2(p.xy());
        auto tile_kill = (((xy.x >> 5u) ^ (xy.y >> 5u)) & 1u) == 0u;
        $if (tile_kill) { raster_discard(); };
        auto n = normalize(raw_n + dn);
        auto rough = clamp(rough_raw + dr, .05f, 1.f);
        auto base = make_float3(.15f + .5f * q.x, .2f + .3f * q.y, .25f);
        auto V = make_float3(0.f, 0.f, 1.f);
        auto NdotV = max(dot(n, V), 1e-4f);
        auto alpha = rough * rough;
        auto a2 = alpha * alpha;
        auto sum = def(make_float3(0.f));
        $for (i, 16u) {
            auto light = lights.read(i);
            auto L = normalize(light.xyz());
            auto H = normalize(V + L);
            auto NdotL = max(dot(n, L), 0.f);
            auto NdotH = max(dot(n, H), 0.f);
            auto VdotH = max(dot(V, H), 0.f);
            auto denom = NdotH * NdotH * (a2 - 1.f) + 1.f;
            auto D = a2 / (3.14159265358979323846f * denom * denom);
            auto om = 1.f - VdotH;
            auto om2 = om * om;
            auto om5 = om2 * om2 * om;
            auto F = .04f + (1.f - .04f) * om5;
            auto k = rough + 1.f;
            k = k * k / 8.f;
            auto Gv = NdotV / (NdotV * (1.f - k) + k);
            auto Gl = NdotL / (NdotL * (1.f - k) + k);
            auto G = Gv * Gl;
            auto spec_scale = D * G / (4.f * NdotL * NdotV + 1e-4f);
            auto spec = make_float3(F * spec_scale);
            auto diff = (1.f - F) * base / 3.14159265358979323846f;
            sum += (diff + spec) * (NdotL * light.w);
        };
        return make_float4(sum, 1.f);
    };
    RasterStageKernel ps = with_pre_deriv ? ps_pre_deriv : ps_no_deriv;
    RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
    auto stats_path = stats_file_for(options.stats_dir, name);
    result.stats_path = stats_path;
    if (options.compile_rounds > 0u) {
        measure_compile_rounds(
            io, options.compile_rounds, stats_path,
            [&](const ShaderOption &opt) noexcept {
                return static_cast<bool>(device.compile(kernel, mesh, opt));
            },
            result.compile_cold, result.compile_hot);
        result.has_compile = true;
    }
    auto shader = compile_raster_with_stats(device, kernel, mesh, stats_path);
    std::array views{VertexBufferView{vertices}};
    RasterState state{};
    state.cull_mode = CullMode::None;
    Viewport vp{0u, 0u, kAluExtent, kAluExtent};
    auto encode = [&](CommandList &list, uint32_t) {
        luisa::vector<RasterMesh> scene;
        scene.emplace_back(views, 3u, 1u, 0u);
        list << shader(lights).draw(std::move(scene), mesh, vp, state, nullptr, target);
    };
    auto clear = [&](CommandList &list) {
        auto ext = device.extension<RasterExt>();
        list << ext->clear_render_target(target.view(), make_float4(-2.f, -3.f, -4.f, -5.f));
    };
    auto verify = [&](uint32_t) {
        luisa::vector<float4> pixels(static_cast<size_t>(kAluExtent) * kAluExtent);
        stream << target.copy_to(luisa::span{pixels}) << synchronize();
        for (auto i = 0u; i < 128u; ++i) {
            auto x = (i * 43u + 5u) % kAluExtent;
            auto y = (i * 71u + 9u) % kAluExtent;
            auto killed = (((x >> 5u) ^ (y >> 5u)) & 1u) == 0u;
            auto actual = pixels[static_cast<size_t>(y) * kAluExtent + x];
            if (killed) {
                LUISA_ASSERT(actual.w == -5.f, "{} killed pixel ({}, {}) written: {}.", name, x, y, actual);
            } else {
                auto expected = cpu_alu_shade(x, y, with_pre_deriv, light_data);
                auto tolerance = 2e-3f + 2e-3f * std::max({std::abs(expected.x), std::abs(expected.y), std::abs(expected.z)});
                LUISA_ASSERT(all(abs(actual - expected) <= make_float4(tolerance, tolerance, tolerance, 1e-4f)),
                             "{} pixel ({}, {}) was {}, expected {}.", name, x, y, actual, expected);
            }
        }
    };
    BatchConfig cfg;
    cfg.draws_per_unit = 1u;
    cfg.command_capacity = 1u;
    cfg.gpu_bound = true;
    cfg.default_inner_repeats = 16u;
    cfg.unit = "pixels";
    cfg.workload_units = static_cast<double>(kAluExtent) * kAluExtent;
    measure_batches(device, stream, options.draw_rounds, options,
                    name, "gpu_raster", cfg, clear, encode, verify, result);
    result.note = with_pre_deriv
                      ? "32x32 warp-coherent 50% tile discard AFTER ddx/ddy, before 16-light GGX"
                      : "32x32 warp-coherent 50% tile discard, no ddx/ddy, before 16-light GGX";
}

// ---------------------------------------------------------------------------
// Workload: ps_tex_bindless_mrt (1024x1024 MRT + D32)
// ---------------------------------------------------------------------------

enum class TexVariant {
    DirectTex,
    BindlessDivergent,
    LateZWrite,
};

[[nodiscard]] inline uint32_t tex_slot_for(uint32_t x, uint32_t y, uint32_t object_id) noexcept {
    return (object_id + (x >> 6u) + (y >> 6u) * 3u) & 15u;
}

void run_ps_tex_variant(Device &device, Stream &stream, MemoryBinaryIO &io,
                        const Options &options, TexVariant variant, CaseResult &result) {
    constexpr uint32_t kExtent = 1024u;
    constexpr uint32_t kTexCount = 16u;
    const char *name = variant == TexVariant::DirectTex ? "ps_tex_direct_tex"
                        : variant == TexVariant::BindlessDivergent ? "ps_tex_bindless_divergent"
                                                                   : "ps_tex_late_z_write";
    auto vk = options.backend == "vk";
    MeshFormat mesh;
    mesh.emplace_vertex_stream(std::array{
        VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F}});
    auto vertices = device.create_buffer<float4>(3u);
    auto points = kTriangle;
    if (vk) {
        for (auto &p : points) { p.y = -p.y; }
    }
    auto target0 = device.create_image<float>(PixelStorage::FLOAT4, kExtent, kExtent, 1u, false, true);
    auto target1 = device.create_image<float>(PixelStorage::FLOAT4, kExtent, kExtent, 1u, false, true);
    auto depth = device.create_depth_buffer(DepthFormat::D32, make_uint2(kExtent));
    auto depth_readout = device.create_buffer<float>(static_cast<size_t>(kExtent) * kExtent);

    std::array<CpuTexture, kTexCount> cpu_textures;
    for (auto i = 0u; i < kTexCount; ++i) {
        cpu_textures[i] = make_cpu_texture(i, 256u);
    }
    auto direct_gpu_tex = device.create_image<float>(PixelStorage::FLOAT4, 256u, 256u, 1u, false, true);
    luisa::vector<Image<float>> gpu_textures;
    gpu_textures.reserve(kTexCount);
    BindlessArray heap;
    stream << vertices.copy_from(luisa::span{points})
           << direct_gpu_tex.copy_from(luisa::span<const float4>{
                  cpu_textures[0].pixels.data(), cpu_textures[0].pixels.size()});
    if (variant == TexVariant::BindlessDivergent) {
        heap = device.create_bindless_array(kTexCount);
        for (auto i = 0u; i < kTexCount; ++i) {
            gpu_textures.emplace_back(
                device.create_image<float>(PixelStorage::FLOAT4, 256u, 256u, 1u, false, true));
            stream << gpu_textures.back().copy_from(luisa::span<const float4>{
                cpu_textures[i].pixels.data(), cpu_textures[i].pixels.size()});
            heap.emplace_on_update(i, gpu_textures.back(), Sampler::linear_linear_repeat());
        }
        stream << heap.update();
    }
    stream << synchronize();

    RasterStageKernel vs = [](Var<AppData> v) noexcept {
        return make_float4(v.position.xy(), .5f, 1.f);
    };
    RasterStageKernel ps_direct = [](Float4 p, ImageFloat tex) noexcept {
        auto s = tex.sample(p.xy() * (1.f / 1024.f), SamplerFilter::LINEAR_LINEAR, SamplerAddress::REPEAT);
        Var<MrtOutputs> o;
        o.target0 = s;
        o.target1 = make_float4(1.f - s.x, s.y * .5f, s.z, 1.f);
        return o;
    };
    RasterStageKernel ps_late = [](Float4 p, ImageFloat tex) noexcept {
        raster_set_z_depth(p.z);
        auto s = tex.sample(p.xy() * (1.f / 1024.f), SamplerFilter::LINEAR_LINEAR, SamplerAddress::REPEAT);
        Var<MrtOutputs> o;
        o.target0 = s;
        o.target1 = make_float4(1.f - s.x, s.y * .5f, s.z, 1.f);
        return o;
    };
    RasterStageKernel ps_bindless = [](Float4 p, BindlessVar heap) noexcept {
        auto xy = make_uint2(p.xy());
        auto tex_id = (raster_object_id() + (xy.x >> 6u) + (xy.y >> 6u) * 3u) & 15u;
        auto s = heap.tex2d(tex_id).sample(p.xy() * (1.f / 1024.f));
        Var<MrtOutputs> o;
        o.target0 = s;
        o.target1 = make_float4(1.f - s.x, s.y * .5f, s.z, 1.f);
        return o;
    };

    auto stats_path = stats_file_for(options.stats_dir, name);
    result.stats_path = stats_path;
    RasterState state{};
    state.cull_mode = CullMode::None;
    state.depth_state = {.enable_depth = true, .comparison = Comparison::LessEqual, .write = true};
    Viewport vp{0u, 0u, kExtent, kExtent};
    std::array views{VertexBufferView{vertices}};
    auto clear = [&](CommandList &list) {
        auto ext = device.extension<RasterExt>();
        list << ext->clear_render_target(target0.view(), make_float4(-2.f, -3.f, -4.f, -5.f))
             << ext->clear_render_target(target1.view(), make_float4(-6.f, -7.f, -8.f, -9.f))
             << depth.clear(1.f);
    };
    Kernel2D read_depth = [](ImageFloat z, BufferFloat dst) noexcept {
        auto xy = dispatch_id().xy();
        dst.write(xy.y * 1024u + xy.x, z.read(xy).x);
    };
    auto depth_reader = device.compile(read_depth);
    auto verify_sampled = [&](auto &&sample_at) {
        luisa::vector<float4> out0(static_cast<size_t>(kExtent) * kExtent);
        luisa::vector<float4> out1(static_cast<size_t>(kExtent) * kExtent);
        luisa::vector<float> depth_out(static_cast<size_t>(kExtent) * kExtent);
        stream << target0.copy_to(luisa::span{out0})
               << target1.copy_to(luisa::span{out1})
               << depth_reader(depth.to_img(), depth_readout).dispatch(kExtent, kExtent)
               << depth_readout.copy_to(luisa::span{depth_out})
               << synchronize();
        for (auto y = 0u; y < kExtent; ++y) {
            for (auto x = 0u; x < kExtent; ++x) {
                auto i = static_cast<size_t>(y) * kExtent + x;
                auto s = sample_at(x, y);
                auto e0 = s;
                auto e1 = make_float4(1.f - s.x, s.y * .5f, s.z, 1.f);
                auto a0 = out0[i];
                auto a1 = out1[i];
                if (!(all(abs(a0 - e0) < .03f) && all(abs(a1 - e1) < .03f))) {
                    LUISA_ASSERT(false, "{} MRT mismatch at ({}, {}): {}, {} expected {}, {}.",
                                 name, x, y, a0, a1, e0, e1);
                }
                LUISA_ASSERT(std::abs(depth_out[i] - .5f) < 1e-4f,
                             "{} depth at ({}, {}) was {}, expected 0.5.",
                             name, x, y, depth_out[i]);
            }
        }
    };

    if (variant == TexVariant::BindlessDivergent) {
        RasterKernel<decltype(vs), decltype(ps_bindless)> kernel{vs, ps_bindless};
        if (options.compile_rounds > 0u) {
            measure_compile_rounds(
                io, options.compile_rounds, stats_path,
                [&](const ShaderOption &opt) noexcept {
                    return static_cast<bool>(device.compile(kernel, mesh, opt));
                },
                result.compile_cold, result.compile_hot);
            result.has_compile = true;
        }
        auto shader = compile_raster_with_stats(device, kernel, mesh, stats_path);
        auto encode = [&](CommandList &list, uint32_t) {
            luisa::vector<RasterMesh> scene;
            scene.emplace_back(views, 3u, 1u, 5u);
            list << shader(heap).draw(std::move(scene), mesh, vp, state, &depth, target0, target1);
        };
        auto verify = [&](uint32_t) {
            verify_sampled([&](uint32_t x, uint32_t y) noexcept {
                auto slot = tex_slot_for(x, y, 5u);
                return cpu_sample_texture(cpu_textures[slot],
                                          (static_cast<float>(x) + .5f) / 1024.f,
                                          (static_cast<float>(y) + .5f) / 1024.f);
            });
        };
        BatchConfig cfg;
        cfg.draws_per_unit = 1u;
        cfg.command_capacity = 1u;
        cfg.gpu_bound = true;
        cfg.default_inner_repeats = 16u;
        cfg.unit = "pixels";
        cfg.workload_units = static_cast<double>(kExtent) * kExtent;
        measure_batches(device, stream, options.draw_rounds, options,
                        name, "gpu_raster", cfg, clear, encode, verify, result);
        result.note = "16-texture BindlessArray divergent sample, 2x FLOAT4 MRT + D32";
    } else {
        auto late = variant == TexVariant::LateZWrite;
        if (late) {
            RasterKernel<decltype(vs), decltype(ps_late)> kernel{vs, ps_late};
            if (options.compile_rounds > 0u) {
                measure_compile_rounds(
                    io, options.compile_rounds, stats_path,
                    [&](const ShaderOption &opt) noexcept {
                        return static_cast<bool>(device.compile(kernel, mesh, opt));
                    },
                    result.compile_cold, result.compile_hot);
                result.has_compile = true;
            }
            auto shader = compile_raster_with_stats(device, kernel, mesh, stats_path);
            auto encode = [&](CommandList &list, uint32_t) {
                luisa::vector<RasterMesh> scene;
                scene.emplace_back(views, 3u, 1u, 0u);
                list << shader(direct_gpu_tex).draw(std::move(scene), mesh, vp, state, &depth, target0, target1);
            };
            auto verify = [&](uint32_t) {
                verify_sampled([&](uint32_t x, uint32_t y) noexcept {
                    return cpu_sample_texture(cpu_textures[0],
                                              (static_cast<float>(x) + .5f) / 1024.f,
                                              (static_cast<float>(y) + .5f) / 1024.f);
                });
            };
            BatchConfig cfg;
            cfg.draws_per_unit = 1u;
            cfg.command_capacity = 1u;
            cfg.gpu_bound = true;
            cfg.default_inner_repeats = 16u;
            cfg.unit = "pixels";
            cfg.workload_units = static_cast<double>(kExtent) * kExtent;
            measure_batches(device, stream, options.draw_rounds, options,
                            name, "gpu_raster", cfg, clear, encode, verify, result);
            result.note = "Image<float> bilinear sample + PS raster_set_z_depth (late-Z)";
        } else {
            RasterKernel<decltype(vs), decltype(ps_direct)> kernel{vs, ps_direct};
            if (options.compile_rounds > 0u) {
                measure_compile_rounds(
                    io, options.compile_rounds, stats_path,
                    [&](const ShaderOption &opt) noexcept {
                        return static_cast<bool>(device.compile(kernel, mesh, opt));
                    },
                    result.compile_cold, result.compile_hot);
                result.has_compile = true;
            }
            auto shader = compile_raster_with_stats(device, kernel, mesh, stats_path);
            auto encode = [&](CommandList &list, uint32_t) {
                luisa::vector<RasterMesh> scene;
                scene.emplace_back(views, 3u, 1u, 0u);
                list << shader(direct_gpu_tex).draw(std::move(scene), mesh, vp, state, &depth, target0, target1);
            };
            auto verify = [&](uint32_t) {
                verify_sampled([&](uint32_t x, uint32_t y) noexcept {
                    return cpu_sample_texture(cpu_textures[0],
                                              (static_cast<float>(x) + .5f) / 1024.f,
                                              (static_cast<float>(y) + .5f) / 1024.f);
                });
            };
            BatchConfig cfg;
            cfg.draws_per_unit = 1u;
            cfg.command_capacity = 1u;
            cfg.gpu_bound = true;
            cfg.default_inner_repeats = 16u;
            cfg.unit = "pixels";
            cfg.workload_units = static_cast<double>(kExtent) * kExtent;
            measure_batches(device, stream, options.draw_rounds, options,
                            name, "gpu_raster", cfg, clear, encode, verify, result);
            result.note = "Image<float> bilinear sample, hardware early-Z depth write, 2x MRT + D32";
        }
    }
}

void run_tex_bindless_compute(Device &device, Stream &stream, MemoryBinaryIO &io,
                              const Options &options, CaseResult &result) {
    constexpr uint32_t kExtent = 1024u;
    constexpr uint32_t kTexCount = 16u;
    std::array<CpuTexture, kTexCount> cpu_textures;
    for (auto i = 0u; i < kTexCount; ++i) {
        cpu_textures[i] = make_cpu_texture(i, 256u);
    }
    auto heap = device.create_bindless_array(kTexCount);
    luisa::vector<Image<float>> gpu_textures;
    gpu_textures.reserve(kTexCount);
    for (auto i = 0u; i < kTexCount; ++i) {
        gpu_textures.emplace_back(
            device.create_image<float>(PixelStorage::FLOAT4, 256u, 256u, 1u, false, true));
        stream << gpu_textures.back().copy_from(luisa::span<const float4>{
            cpu_textures[i].pixels.data(), cpu_textures[i].pixels.size()});
        heap.emplace_on_update(i, gpu_textures.back(), Sampler::linear_linear_repeat());
    }
    stream << heap.update();
    auto target = device.create_image<float>(PixelStorage::FLOAT4, kExtent, kExtent, 1u, false, true);
    stream << synchronize();
    Kernel2D kernel = [](ImageFloat dst, BindlessVar heap) noexcept {
        auto xy = dispatch_id().xy();
        auto p = make_float2(xy) + .5f;
        auto tex_id = (5u + (xy.x >> 6u) + (xy.y >> 6u) * 3u) & 15u;
        auto s = heap.tex2d(tex_id).sample(p * (1.f / 1024.f));
        dst.write(xy, s);
    };
    auto stats_path = stats_file_for(options.stats_dir, "tex_bindless_compute_ref");
    result.stats_path = stats_path;
    if (options.compile_rounds > 0u) {
        measure_compile_rounds(
            io, options.compile_rounds, stats_path,
            [&](const ShaderOption &opt) noexcept {
                return static_cast<bool>(device.compile(kernel, opt));
            },
            result.compile_cold, result.compile_hot, false);
        result.has_compile = true;
    }
    auto shader = compile_compute_with_stats(device, kernel, stats_path);
    auto encode = [&](CommandList &list, uint32_t) {
        list << shader(target, heap).dispatch(kExtent, kExtent);
    };
    auto clear = [](CommandList &) {};
    auto verify = [&](uint32_t) {
        luisa::vector<float4> pixels(static_cast<size_t>(kExtent) * kExtent);
        stream << target.copy_to(luisa::span{pixels}) << synchronize();
        for (auto y = 0u; y < kExtent; y += 37u) {
            for (auto x = 0u; x < kExtent; x += 41u) {
                auto slot = tex_slot_for(x, y, 5u);
                auto expected = cpu_sample_texture(cpu_textures[slot],
                                                   (static_cast<float>(x) + .5f) / 1024.f,
                                                   (static_cast<float>(y) + .5f) / 1024.f);
                auto actual = pixels[static_cast<size_t>(y) * kExtent + x];
                LUISA_ASSERT(all(abs(actual - expected) < .03f),
                             "tex_bindless_compute_ref pixel ({}, {}) was {}, expected {}.",
                             x, y, actual, expected);
            }
        }
    };
    BatchConfig cfg;
    cfg.draws_per_unit = 1u;
    cfg.command_capacity = 1u;
    cfg.gpu_bound = true;
    cfg.default_inner_repeats = 16u;
    cfg.unit = "pixels";
    cfg.workload_units = static_cast<double>(kExtent) * kExtent;
    measure_batches(device, stream, options.draw_rounds, options,
                    "tex_bindless_compute_ref", "gpu_compute",
                    cfg, clear, encode, verify, result);
    result.note = "Kernel2D 16-texture bindless sample roofline";
}

// ---------------------------------------------------------------------------
// Workload: gui_imgui_realistic (1920x1080, 2000 quads, 32 batches)
// ---------------------------------------------------------------------------

void run_gui(Device &device, Stream &stream, MemoryBinaryIO &io,
             const Options &options, CaseResult &result) {
    auto vk = options.backend == "vk";
    auto scene = make_gui_scene();
    std::array<CpuTexture, 5u> cpu_textures;
    for (auto i = 1u; i < 5u; ++i) {
        cpu_textures[i] = make_cpu_texture(i - 1u, kGuiTextureSize);
    }
    auto heap = device.create_bindless_array(5u);
    luisa::vector<Image<float>> gpu_textures;
    gpu_textures.reserve(4u);
    for (auto i = 1u; i < 5u; ++i) {
        auto &tex = cpu_textures[i];
        gpu_textures.emplace_back(
            device.create_image<float>(PixelStorage::FLOAT4, kGuiTextureSize, kGuiTextureSize, 1u, false, true));
        stream << gpu_textures.back().copy_from(luisa::span<const float4>{tex.pixels.data(), tex.pixels.size()});
        heap.emplace_on_update(i, gpu_textures.back(), Sampler::linear_linear_repeat());
    }
    stream << heap.update();
    auto vb = device.create_buffer<GUIMeshVertex>(scene.vertices.size());
    stream << vb.copy_from(luisa::span{scene.vertices}) << synchronize();
    MeshFormat mesh;
    const VertexAttribute attrs[]{
        {VertexAttributeType::Position, PixelFormat::RGBA32F},
        {VertexAttributeType::Normal, PixelFormat::RGBA32F},
        {VertexAttributeType::Tangent, PixelFormat::RGBA32F},
        {VertexAttributeType::Color, PixelFormat::RGBA32F},
    };
    mesh.emplace_vertex_stream(attrs);
    RasterStageKernel vs = [](Var<GUIMeshVertex> v, Float2 fb_size, Float y_flip) noexcept {
        Var<GUIVarying> o;
        auto p = v->pixel();
        auto ndc_x = p.x / fb_size.x * 2.f - 1.f;
        auto ndc_y = y_flip * (1.f - p.y / fb_size.y * 2.f);
        o.position = make_float4(ndc_x, ndc_y, 0.f, 1.f);
        o.uv = v->tex_uv();
        o.color = v->rgba();
        o.clip_min = v->clip_min();
        o.clip_max = v->clip_max();
        o.tex_id = v->tex_id();
        o.screen = p;
        return o;
    };
    RasterStageKernel ps = [](Var<GUIVarying> i, BindlessVar texture_array) noexcept {
        $if (any(i.screen < i.clip_min - .5f) | any(i.screen > i.clip_max - .5f)) {
            raster_discard();
        };
        auto c = i.color;
        auto tex_id = i.tex_id.cast<uint>();
        $if (tex_id != 0u) {
            c *= texture_array->tex2d(tex_id).sample(i.uv);
        };
        return make_float4(c.xyz() * c.w, c.w);
    };
    RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
    auto stats_path = stats_file_for(options.stats_dir, "gui_imgui_realistic");
    result.stats_path = stats_path;
    if (options.compile_rounds > 0u) {
        measure_compile_rounds(
            io, options.compile_rounds, stats_path,
            [&](const ShaderOption &opt) noexcept {
                return static_cast<bool>(device.compile(kernel, mesh, opt));
            },
            result.compile_cold, result.compile_hot);
        result.has_compile = true;
    }
    auto shader = compile_raster_with_stats(device, kernel, mesh, stats_path);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, kGuiExtentX, kGuiExtentY, 1u, false, true);

    std::array<uint32_t, kGuiBatches> batch_start{};
    std::array<uint32_t, kGuiBatches> batch_count{};
    {
        auto base = kGuiQuads / kGuiBatches;
        auto rem = kGuiQuads % kGuiBatches;
        auto cursor = 0u;
        for (auto b = 0u; b < kGuiBatches; ++b) {
            auto count = base + (b < rem ? 1u : 0u);
            batch_start[b] = cursor;
            batch_count[b] = count;
            cursor += count;
        }
    }
    std::array views{VertexBufferView{vb}};
    RasterState state{};
    state.cull_mode = CullMode::None;
    state.blend_state.enable_blend = true;
    state.blend_state.op = BlendOp::Add;
    state.blend_state.prim_op = BlendWeight::One;
    state.blend_state.img_op = BlendWeight::OneMinusPrimAlpha;
    Viewport vp{0u, 0u, kGuiExtentX, kGuiExtentY};
    auto fb_size = make_float2(static_cast<float>(kGuiExtentX), static_cast<float>(kGuiExtentY));
    auto flip = vk ? -1.f : 1.f;
    auto clear_color = make_float4(.05f, .06f, .07f, 1.f);
    auto encode = [&](CommandList &list, uint32_t) {
        for (auto b = 0u; b < kGuiBatches; ++b) {
            luisa::vector<RasterMesh> meshes;
            meshes.emplace_back(views, batch_count[b] * 6u, 1u, b,
                                static_cast<int>(batch_start[b] * 6u));
            list << shader(fb_size, flip, heap)
                        .draw(std::move(meshes), mesh, vp, state, nullptr, target);
        }
    };
    auto clear = [&](CommandList &list) {
        auto ext = device.extension<RasterExt>();
        list << ext->clear_render_target(target.view(), clear_color);
    };
    auto verify = [&](uint32_t) {
        luisa::vector<float4> pixels(static_cast<size_t>(kGuiExtentX) * kGuiExtentY);
        stream << target.copy_to(luisa::span{pixels}) << synchronize();
        for (auto i = 0u; i < pixels.size(); ++i) {
            LUISA_ASSERT(std::abs(pixels[i].w - 1.f) < 1e-3f,
                         "gui_imgui_realistic alpha at {} was {}.", i, pixels[i].w);
        }
        for (auto row = 0u; row < 8u; ++row) {
            for (auto col = 0u; col < 8u; ++col) {
                auto x = 13u + col * 239u;
                auto y = 17u + row * 131u;
                if (x >= kGuiExtentX || y >= kGuiExtentY) { continue; }
                auto expected = cpu_gui_expected(x, y, scene, cpu_textures);
                auto actual = pixels[static_cast<size_t>(y) * kGuiExtentX + x];
                LUISA_ASSERT(all(abs(actual - expected) < .035f),
                             "gui_imgui_realistic pixel ({}, {}) was {}, expected {}.",
                             x, y, actual, expected);
            }
        }
    };
    BatchConfig cfg;
    cfg.draws_per_unit = kGuiBatches;
    cfg.command_capacity = kGuiBatches;
    cfg.gpu_bound = true;
    cfg.clear_each_repeat = true;
    cfg.default_inner_repeats = 16u;
    cfg.unit = "quads";
    cfg.workload_units = static_cast<double>(kGuiQuads);
    measure_batches(device, stream, options.draw_rounds, options,
                    "gui_imgui_realistic", "gpu_raster", cfg, clear, encode, verify, result);
    result.note = "2000 quads (4000 triangles) in 32 batches, soft clip discard, bindless UI textures, alpha blend";
}

// 5-layer front-to-back occlusion test (1 front layer at z=0.2 + 4 occluded layers at z=0.3..0.6)
// running 16-light GGX ALU: compares hardware Early-Z culling vs PS raster_set_z_depth (Late-Z).
void run_ps_z_occluded(Device &device, Stream &stream, MemoryBinaryIO &io,
                       const Options &options, bool late_z, CaseResult &result) {
    constexpr uint32_t kExtent = 1024u;
    constexpr uint32_t kLayers = 5u;
    const char *name = late_z ? "ps_z_occluded_late_z" : "ps_z_occluded_early_z";
    auto vk = options.backend == "vk";
    MeshFormat mesh;
    mesh.emplace_vertex_stream(std::array{
        VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F}});
    auto vertices = device.create_buffer<float4>(3u);
    auto points = kTriangle;
    if (vk) {
        for (auto &p : points) { p.y = -p.y; }
    }
    auto lights = device.create_buffer<float4>(16u);
    auto light_data = make_alu_lights();
    stream << vertices.copy_from(luisa::span{points})
           << lights.copy_from(luisa::span{light_data}) << synchronize();
    auto target = device.create_image<float>(PixelStorage::FLOAT4, kExtent, kExtent, 1u, false, true);
    auto depth = device.create_depth_buffer(DepthFormat::D32, make_uint2(kExtent));

    RasterStageKernel vs = [](Var<AppData> v) noexcept {
        auto layer_z = .2f + .1f * cast<float>(raster_object_id());
        return make_float4(v.position.xy(), layer_z, 1.f);
    };
    RasterStageKernel ps_early = [](Float4 p, BufferFloat4 lights) noexcept {
        auto q = (p.xy() - .5f) * (1.f / 2048.f);
        auto n = normalize(make_float3(2.f * q.x - 1.f, 1.f - 2.f * q.y, 1.25f));
        auto rough = clamp(.35f + .25f * q.x + .2f * q.y, .05f, 1.f);
        auto base = make_float3(.15f + .5f * q.x, .2f + .3f * q.y, .25f);
        auto V = make_float3(0.f, 0.f, 1.f);
        auto NdotV = max(dot(n, V), 1e-4f);
        auto alpha = rough * rough;
        auto a2 = alpha * alpha;
        auto sum = def(make_float3(0.f));
        $for (i, 16u) {
            auto light = lights.read(i);
            auto L = normalize(light.xyz());
            auto H = normalize(V + L);
            auto NdotL = max(dot(n, L), 0.f);
            auto NdotH = max(dot(n, H), 0.f);
            auto VdotH = max(dot(V, H), 0.f);
            auto denom = NdotH * NdotH * (a2 - 1.f) + 1.f;
            auto D = a2 / (3.14159265358979323846f * denom * denom);
            auto om = 1.f - VdotH;
            auto om2 = om * om;
            auto om5 = om2 * om2 * om;
            auto F = .04f + (1.f - .04f) * om5;
            auto k = rough + 1.f;
            k = k * k / 8.f;
            auto Gv = NdotV / (NdotV * (1.f - k) + k);
            auto Gl = NdotL / (NdotL * (1.f - k) + k);
            auto G = Gv * Gl;
            auto spec_scale = D * G / (4.f * NdotL * NdotV + 1e-4f);
            auto spec = make_float3(F * spec_scale);
            auto diff = (1.f - F) * base / 3.14159265358979323846f;
            sum += (diff + spec) * (NdotL * light.w);
        };
        auto tag = 1.f + .25f * cast<float>(raster_object_id());
        return make_float4(sum * tag, tag);
    };
    RasterStageKernel ps_late = [](Float4 p, BufferFloat4 lights) noexcept {
        raster_set_z_depth(p.z);
        auto q = (p.xy() - .5f) * (1.f / 2048.f);
        auto n = normalize(make_float3(2.f * q.x - 1.f, 1.f - 2.f * q.y, 1.25f));
        auto rough = clamp(.35f + .25f * q.x + .2f * q.y, .05f, 1.f);
        auto base = make_float3(.15f + .5f * q.x, .2f + .3f * q.y, .25f);
        auto V = make_float3(0.f, 0.f, 1.f);
        auto NdotV = max(dot(n, V), 1e-4f);
        auto alpha = rough * rough;
        auto a2 = alpha * alpha;
        auto sum = def(make_float3(0.f));
        $for (i, 16u) {
            auto light = lights.read(i);
            auto L = normalize(light.xyz());
            auto H = normalize(V + L);
            auto NdotL = max(dot(n, L), 0.f);
            auto NdotH = max(dot(n, H), 0.f);
            auto VdotH = max(dot(V, H), 0.f);
            auto denom = NdotH * NdotH * (a2 - 1.f) + 1.f;
            auto D = a2 / (3.14159265358979323846f * denom * denom);
            auto om = 1.f - VdotH;
            auto om2 = om * om;
            auto om5 = om2 * om2 * om;
            auto F = .04f + (1.f - .04f) * om5;
            auto k = rough + 1.f;
            k = k * k / 8.f;
            auto Gv = NdotV / (NdotV * (1.f - k) + k);
            auto Gl = NdotL / (NdotL * (1.f - k) + k);
            auto G = Gv * Gl;
            auto spec_scale = D * G / (4.f * NdotL * NdotV + 1e-4f);
            auto spec = make_float3(F * spec_scale);
            auto diff = (1.f - F) * base / 3.14159265358979323846f;
            sum += (diff + spec) * (NdotL * light.w);
        };
        auto tag = 1.f + .25f * cast<float>(raster_object_id());
        return make_float4(sum * tag, tag);
    };
    RasterStageKernel ps = late_z ? ps_late : ps_early;
    RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
    auto stats_path = stats_file_for(options.stats_dir, name);
    result.stats_path = stats_path;
    if (options.compile_rounds > 0u) {
        measure_compile_rounds(
            io, options.compile_rounds, stats_path,
            [&](const ShaderOption &opt) noexcept {
                return static_cast<bool>(device.compile(kernel, mesh, opt));
            },
            result.compile_cold, result.compile_hot);
        result.has_compile = true;
    }
    auto shader = compile_raster_with_stats(device, kernel, mesh, stats_path);
    std::array views{VertexBufferView{vertices}};
    RasterState state{};
    state.cull_mode = CullMode::None;
    state.depth_state = {.enable_depth = true, .comparison = Comparison::Less, .write = true};
    Viewport vp{0u, 0u, kExtent, kExtent};
    auto encode = [&](CommandList &list, uint32_t) {
        luisa::vector<RasterMesh> scene;
        scene.reserve(kLayers);
        for (auto layer = 0u; layer < kLayers; ++layer) {
            scene.emplace_back(views, 3u, 1u, layer);
        }
        list << shader(lights).draw(std::move(scene), mesh, vp, state, &depth, target);
    };
    auto clear = [&](CommandList &list) {
        auto ext = device.extension<RasterExt>();
        list << ext->clear_render_target(target.view(), make_float4(0.f))
             << depth.clear(1.f);
    };
    auto verify = [&](uint32_t) {
        luisa::vector<float4> pixels(static_cast<size_t>(kExtent) * kExtent);
        stream << target.copy_to(luisa::span{pixels}) << synchronize();
        for (auto i = 0u; i < 64u; ++i) {
            auto x = (i * 53u + 7u) % kExtent;
            auto y = (i * 79u + 11u) % kExtent;
            auto expected = cpu_alu_shade(x, y, false, light_data);
            auto actual = pixels[static_cast<size_t>(y) * kExtent + x];
            auto tolerance = 2e-3f + 2e-3f * std::max({std::abs(expected.x), std::abs(expected.y), std::abs(expected.z)});
            LUISA_ASSERT(all(abs(actual - expected) <= make_float4(tolerance, tolerance, tolerance, 1e-4f)),
                         "{} pixel ({}, {}) was {}, expected front layer {}.", name, x, y, actual, expected);
        }
    };
    BatchConfig cfg;
    cfg.draws_per_unit = kLayers;
    cfg.command_capacity = 2u;
    cfg.gpu_bound = true;
    cfg.clear_each_repeat = true;
    cfg.default_inner_repeats = 16u;
    cfg.unit = "pixels";
    cfg.workload_units = static_cast<double>(kExtent) * kExtent;
    measure_batches(device, stream, options.draw_rounds, options,
                    name, "gpu_raster", cfg, clear, encode, verify, result);
    result.note = late_z
                      ? "1024x1024 5 front-to-back layers (80% occluded), PS raster_set_z_depth (Late-Z)"
                      : "1024x1024 5 front-to-back layers (80% occluded), hardware Early-Z";
}

// ---------------------------------------------------------------------------
// PSO first draw cold (unique compile-time constant per shader)
// ---------------------------------------------------------------------------

[[nodiscard]] TimingSummary measure_pso_first_draw(
    Device &device, Stream &stream, const MeshFormat &mesh,
    const Buffer<float4> &vertices, Image<float> &target, uint32_t rounds) noexcept {
    RasterState state{};
    state.cull_mode = CullMode::None;
    Viewport vp{0u, 0u, 64u, 64u};
    luisa::vector<double> samples(rounds);
    for (auto i = 0u; i < rounds; ++i) {
        auto unique = 1.25f + .37f * static_cast<float>(i + 1u);
        RasterStageKernel vs = [](Var<AppData> v) noexcept {
            return make_float4(v.position.xy(), 0.f, 1.f);
        };
        RasterStageKernel fs = [unique](Float4 p) noexcept {
            return make_float4(p.xy() * unique, unique * .5f, 1.f);
        };
        RasterKernel<decltype(vs), decltype(fs)> kernel{vs, fs};
        auto shader = device.compile(kernel, mesh, ShaderOption{.enable_cache = false});
        LUISA_ASSERT(shader, "PSO timing shader compilation failed.");
        luisa::Clock clock;
        auto list = CommandList::create(2u);
        luisa::vector<RasterMesh> scene;
        scene.emplace_back(std::array{VertexBufferView{vertices}}, 3u, 1u, i);
        list << shader().draw(std::move(scene), mesh, vp, state, nullptr, target);
        stream << list.commit() << synchronize();
        samples[i] = clock.toc();
    }
    return summarize(std::move(samples));
}

[[nodiscard]] TimingSummary measure_pso_heavy_first_draw(
    Device &device, Stream &stream, const MeshFormat &mesh,
    const Buffer<float4> &vertices, Image<float> &target, uint32_t rounds) noexcept {
    RasterState state{};
    state.cull_mode = CullMode::None;
    Viewport vp{0u, 0u, 64u, 64u};
    auto lights = device.create_buffer<float4>(16u);
    auto light_data = make_alu_lights();
    stream << lights.copy_from(luisa::span{light_data}) << synchronize();
    luisa::vector<double> samples(rounds);
    for (auto i = 0u; i < rounds; ++i) {
        auto unique = .01f * static_cast<float>(i + 1u);
        RasterStageKernel vs = [unique](Var<AppData> v) noexcept {
            return make_float4(v.position.xy(), .25f + unique * .01f, 1.f);
        };
        RasterStageKernel fs = [unique](Float4 p, BufferFloat4 lights) noexcept {
            auto q = (p.xy() - .5f) * (1.f / 2048.f);
            auto raw_n = make_float3(2.f * q.x - 1.f, 1.f - 2.f * q.y, 1.25f + unique);
            auto n = normalize(raw_n + abs(ddx(raw_n)) * .25f + abs(ddy(raw_n)) * .25f);
            auto rough = clamp(.35f + .25f * q.x + .2f * q.y + unique, .05f, 1.f);
            auto V = make_float3(0.f, 0.f, 1.f);
            auto NdotV = max(dot(n, V), 1e-4f);
            auto a2 = rough * rough * rough * rough;
            auto sum = def(make_float3(0.f));
            $for (j, 16u) {
                auto light = lights.read(j);
                auto L = normalize(light.xyz());
                auto H = normalize(V + L);
                auto NdotL = max(dot(n, L), 0.f);
                auto NdotH = max(dot(n, H), 0.f);
                auto VdotH = max(dot(V, H), 0.f);
                auto denom = NdotH * NdotH * (a2 - 1.f) + 1.f;
                auto D = a2 / (3.14159265358979323846f * denom * denom);
                auto F = .04f + .96f * pow(1.f - VdotH, 5.f);
                sum += make_float3(D * F * NdotL * light.w / (4.f * NdotV + 1e-4f));
            };
            return make_float4(sum, 1.f);
        };
        RasterKernel<decltype(vs), decltype(fs)> kernel{vs, fs};
        auto shader = device.compile(kernel, mesh, ShaderOption{.enable_cache = false});
        LUISA_ASSERT(shader, "Heavy PSO timing shader compilation failed.");
        luisa::Clock clock;
        auto list = CommandList::create(2u);
        luisa::vector<RasterMesh> scene;
        scene.emplace_back(std::array{VertexBufferView{vertices}}, 3u, 1u, i);
        list << shader(lights).draw(std::move(scene), mesh, vp, state, nullptr, target);
        stream << list.commit() << synchronize();
        samples[i] = clock.toc();
    }
    return summarize(std::move(samples));
}

// ---------------------------------------------------------------------------
// JSON report writer
// ---------------------------------------------------------------------------

void write_env_field(std::ostream &out, const char *name, bool trailing_comma) noexcept {
    auto value = std::getenv(name);
    out << "    \"" << json_escape(name) << "\": {\"set\": "
        << (value != nullptr ? "true" : "false") << ", \"value\": \""
        << (value != nullptr ? json_escape(value) : std::string{}) << "\"}"
        << (trailing_comma ? "," : "") << "\n";
}

void write_json_summary(std::ostream &out, std::string_view indent,
                        const TimingSummary &t, bool trailing_comma) noexcept {
    out << indent << "{\n"
        << indent << "  \"samples\": " << t.samples << ",\n"
        << indent << "  \"min_ms\": " << t.min << ",\n"
        << indent << "  \"p25_ms\": " << t.p25 << ",\n"
        << indent << "  \"median_ms\": " << t.median << ",\n"
        << indent << "  \"mean_ms\": " << t.mean << ",\n"
        << indent << "  \"p75_ms\": " << t.p75 << ",\n"
        << indent << "  \"max_ms\": " << t.max << "\n"
        << indent << "}" << (trailing_comma ? "," : "") << "\n";
}

void write_results_json(const Options &options, const std::string &device_name,
                        const std::string &driver,
                        const TimingSummary &compile_cold,
                        const TimingSummary &compile_hot,
                        const TimingSummary &pso_first_draw,
                        const TimingSummary &pso_heavy_first_draw,
                        const std::vector<CaseResult> &results) {
    if (options.json_path.empty()) { return; }
    if (options.json_path != "-") {
        auto slash = options.json_path.find_last_of("/\\");
        if (slash != std::string::npos && slash > 0u) {
            auto parent = options.json_path.substr(0u, slash);
            std::error_code ec;
            std::filesystem::create_directories(parent, ec);
            if (ec) {
                std::fprintf(stderr, "warning: failed to create JSON directory '%s': %s\n",
                             parent.c_str(), ec.message().c_str());
            }
        }
    }
    std::ofstream file;
    std::ostream *out_ptr = &std::cout;
    if (options.json_path != "-") {
        file.open(options.json_path, std::ios::out | std::ios::trunc);
        if (!file.is_open()) {
            std::fprintf(stderr, "error: failed to open JSON output '%s'\n", options.json_path.c_str());
            return;
        }
        out_ptr = &file;
    }
    auto &out = *out_ptr;
    out << std::setprecision(9);
    auto git_rev = std::getenv("LUISA_GIT_REV");
    out << "{\n"
        << "  \"schema\": 1,\n"
        << "  \"backend\": \"" << json_escape(options.backend) << "\",\n"
        << "  \"device_name\": \"" << json_escape(device_name) << "\",\n"
        << "  \"driver\": \"" << json_escape(driver) << "\",\n"
        << "  \"git_rev\": \"" << json_escape(git_rev != nullptr ? git_rev : "unknown") << "\",\n"
        << "  \"timestamp\": \"" << timestamp_utc() << "\",\n"
        << "  \"draw_rounds\": " << options.draw_rounds << ",\n"
        << "  \"compile_rounds\": " << options.compile_rounds << ",\n"
        << "  \"inner_repeats_override\": " << options.inner_repeats_override << ",\n"
        << "  \"profile_scope\": " << (options.profile_scope ? "true" : "false") << ",\n"
        << "  \"environment\": {\n";
    constexpr const char *env_names[] = {
        "LUISA_DUMP_SOURCE", "LUISA_DUMP_DXIL", "LUISA_DUMP_SPV",
        "LUISA_ENABLE_VALIDATION", "LUISA_PROFILE_MARKERS", "LUISA_SHADER_MANIFEST",
        "LUISA_XIR_DISABLE_OPTIMIZATION", "LUISA_DXIL_OPT_LEVEL",
        "LUISA_SPIRV_OPT_LEVEL", "LUISA_SPIRV_LOOP_HINTS",
        "LUISA_XIR_ENABLE_SCALARIZER"};
    for (auto i = 0u; i < std::size(env_names); ++i) {
        write_env_field(out, env_names[i], i + 1u < std::size(env_names));
    }
    out << "  },\n"
        << "  \"compile\": {\n"
        << "    \"cold_ms\": ";
    write_json_summary(out, "", compile_cold, false);
    out << ",\n    \"hot_ms\": ";
    write_json_summary(out, "", compile_hot, false);
    out << ",\n    \"pso_first_draw_cold_ms\": ";
    write_json_summary(out, "", pso_first_draw, false);
    out << ",\n    \"pso_heavy_first_draw_cold_ms\": ";
    write_json_summary(out, "", pso_heavy_first_draw, false);
    out << "\n  },\n"
        << "  \"workloads\": [\n";
    for (auto i = 0u; i < results.size(); ++i) {
        auto &&r = results[i];
        out << "    {\n"
            << "      \"name\": \"" << json_escape(r.name) << "\",\n"
            << "      \"category\": \"" << json_escape(r.category) << "\",\n"
            << "      \"unit\": \"" << json_escape(r.unit) << "\",\n"
            << "      \"draws_per_unit\": " << r.draws_per_unit << ",\n"
            << "      \"inner_repeats\": " << r.inner_repeats << ",\n"
            << "      \"samples\": " << r.rounds << ",\n"
            << "      \"workload_units\": " << r.workload_units << ",\n"
            << "      \"throughput\": " << r.throughput << ",\n"
            << "      \"ms_batch_median\": " << r.ms_batch_median << ",\n"
            << "      \"ms_per_unit_median\": " << r.ms_per_unit_median << ",\n"
            << "      \"batch_timing_ms\": ";
        write_json_summary(out, "      ", r.batch_timing, false);
        out << ",\n      \"per_unit_timing_ms\": ";
        write_json_summary(out, "      ", r.unit_timing, false);
        out << ",\n      \"stats_path\": \"" << json_escape(r.stats_path) << "\"";
        if (r.has_compile) {
            out << ",\n      \"compile_cold_ms\": ";
            write_json_summary(out, "      ", r.compile_cold, false);
            out << ",\n      \"compile_hot_ms\": ";
            write_json_summary(out, "      ", r.compile_hot, false);
        }
        if (r.glsl_compile_ms > 0.0 || r.shader_load_ms > 0.0) {
            out << ",\n      \"glsl_compile_median_ms\": " << r.glsl_compile_ms
                << ",\n      \"shader_load_ms\": " << r.shader_load_ms;
        }
        out << ",\n      \"note\": \"" << json_escape(r.note) << "\"\n"
            << "    }" << (i + 1u == results.size() ? "\n" : ",\n");
    }
    out << "  ]\n}\n";
    if (options.json_path != "-") { file.close(); }
}

}// namespace

int main(int argc, char **argv) {
    Options options;
    if (!parse_options(argc, argv, options)) {
        if (options.help) { return 0; }
        std::fprintf(stderr, "Expected <dx|vk> [draw-rounds] [compile-rounds]\n");
        return 1;
    }
    luisa::test::MemoryBinaryIO io;
    DeviceConfig config{.binary_io = &io};
    Context context{argv[0]};
    auto device_names = context.backend_device_names(options.backend.c_str());
    std::string device_name = device_names.empty() ? "unknown" : std::string{device_names[0]};
    auto device = context.create_device(options.backend.c_str(), &config);
    LUISA_ASSERT(device, "Failed to create device.");
    std::string driver{"unknown"};
    if (options.stats_dir.empty() == false) {
        std::error_code ec;
        std::filesystem::create_directories(options.stats_dir, ec);
        if (ec) {
            LUISA_WARNING("Failed to create stats directory '{}': {}",
                          options.stats_dir, ec.message());
        }
    }

    MeshFormat mesh;
    mesh.emplace_vertex_stream(std::array{
        VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F}});
    RasterStageKernel vertex = [](Var<AppData> v, Float scale) noexcept {
        return make_float4(v.position.xy() * scale, 0.f, 1.f);
    };
    RasterStageKernel fragment = [](Float4 position, ArrayFloat<1024u> table) noexcept {
        return make_float4(position.xy(), table[raster_object_id() & 1023u], 1.f);
    };
    RasterKernel<decltype(vertex), decltype(fragment)> kernel{vertex, fragment};

    std::printf("Native XIR raster (%s), milliseconds per operation or batch\n", options.backend.c_str());
    std::printf("%-32s %6s %6s %10s %10s %10s %10s %10s %10s\n",
                "workload", "draws", "rounds", "min", "p25", "median", "mean", "p75", "max");

    auto basic_stats_path = stats_file_for(options.stats_dir, "basic_compile_kernel");
    TimingSummary compile_cold;
    TimingSummary compile_hot;
    measure_compile_rounds(
        io, options.compile_rounds, basic_stats_path,
        [&](const ShaderOption &opt) noexcept {
            return static_cast<bool>(device.compile(kernel, mesh, opt));
        },
        compile_cold, compile_hot);
    print_metric_row("compile cold", 0u, options.compile_rounds, compile_cold);
    print_metric_row("compile hot", 0u, options.compile_rounds, compile_hot);

    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto vertices = device.create_buffer<float4>(3u);
    stream << vertices.copy_from(luisa::span{kTriangle}) << synchronize();

    auto pso_target = device.create_image<float>(PixelStorage::FLOAT4, 64u, 64u, 1u, false, true);
    auto pso_first_draw = measure_pso_first_draw(
        device, stream, mesh, vertices, pso_target, options.compile_rounds);
    print_metric_row("pso first draw cold", 1u, options.compile_rounds, pso_first_draw);
    auto pso_heavy_first_draw = measure_pso_heavy_first_draw(
        device, stream, mesh, vertices, pso_target, options.compile_rounds);
    print_metric_row("pso heavy first draw cold", 1u, options.compile_rounds, pso_heavy_first_draw);
    static_cast<void>(pso_target.release());

    std::vector<CaseResult> results;
    auto push_result = [&](CaseResult &r) {
        if (!r.name.empty()) { results.emplace_back(std::move(r)); }
    };

    // ---- legacy host / RHI workloads ----
    for (auto work : {Workload{"commands", 32u, 512u, false, true},
                      Workload{"changing", 32u, 512u, false, true, true},
                      Workload{"scene", 32u, 512u, true, true},
                      Workload{"fill", 1024u, 32u, true, false}}) {
        if (!case_selected(options, work.name)) { continue; }
        auto stats_path = stats_file_for(options.stats_dir, work.name);
        CaseResult result;
        result.stats_path = stats_path;
        if (options.compile_rounds > 0u) {
            measure_compile_rounds(
                io, options.compile_rounds, stats_path,
                [&](const ShaderOption &opt) noexcept {
                    return static_cast<bool>(device.compile(kernel, mesh, opt));
                },
                result.compile_cold, result.compile_hot);
            result.has_compile = true;
        }
        auto shader = compile_raster_with_stats(device, kernel, mesh, stats_path);
        measure_draws(device, stream, options.draw_rounds, options, mesh, vertices,
                      [&](const Table &data, uint32_t) { return shader(1.f, data); },
                      work, result);
        push_result(result);
    }

    auto values = device.create_buffer<float>(2048u);
    std::array<float, 2048u> data{};
    for (auto i = 0u; i < data.size(); ++i) {
        data[i] = static_cast<float>(i & 7u) + (i >= 1024u ? 11.f : 0.f);
    }
    stream << values.copy_from(luisa::span{data}) << synchronize();
    RasterStageKernel passthrough = [](Var<AppData> v) noexcept {
        return make_float4(v.position, 1.f);
    };
    RasterStageKernel read = [](Float4 p, BufferFloat b) noexcept {
        return make_float4(p.xy(), b.read(raster_object_id() & 1023u), 1.f);
    };
    RasterKernel<decltype(passthrough), decltype(read)> dynamic_kernel{passthrough, read};
    for (auto work : {Workload{"buffer", 32u, 512u, false, true},
                      Workload{"subviews", 32u, 512u, false, true, true}}) {
        if (!case_selected(options, work.name)) { continue; }
        auto stats_path = stats_file_for(options.stats_dir, work.name);
        CaseResult result;
        result.stats_path = stats_path;
        if (options.compile_rounds > 0u) {
            measure_compile_rounds(
                io, options.compile_rounds, stats_path,
                [&](const ShaderOption &opt) noexcept {
                    return static_cast<bool>(device.compile(dynamic_kernel, mesh, opt));
                },
                result.compile_cold, result.compile_hot);
            result.has_compile = true;
        }
        auto shader = compile_raster_with_stats(device, dynamic_kernel, mesh, stats_path);
        measure_draws(device, stream, options.draw_rounds, options, mesh, vertices,
                      [&](const Table &, uint32_t i) {
                          return shader(values.view(work.changing && (i & 1u) ? 1024u : 0u, 1024u));
                      },
                      work, result);
        push_result(result);
    }
    RasterStageKernel capture = [&](Float4 p) noexcept {
        return make_float4(p.xy(), values->read(raster_object_id() & 1023u), 1.f);
    };
    RasterKernel<decltype(passthrough), decltype(capture)> fixed_kernel{passthrough, capture};
    if (case_selected(options, "captured")) {
        auto stats_path = stats_file_for(options.stats_dir, "captured");
        CaseResult result;
        result.stats_path = stats_path;
        if (options.compile_rounds > 0u) {
            measure_compile_rounds(
                io, options.compile_rounds, stats_path,
                [&](const ShaderOption &opt) noexcept {
                    return static_cast<bool>(device.compile(fixed_kernel, mesh, opt));
                },
                result.compile_cold, result.compile_hot);
            result.has_compile = true;
        }
        auto shader = compile_raster_with_stats(device, fixed_kernel, mesh, stats_path);
        measure_draws(device, stream, options.draw_rounds, options, mesh, vertices,
                      [&](const Table &, uint32_t) { return shader(); },
                      Workload{"captured", 32u, 512u, false, true}, result);
        push_result(result);
    }
    if (case_selected(options, "mixed")) {
        CaseResult result;
        measure_mixed(device, stream, options.draw_rounds, options, io, mesh, vertices, result);
        push_result(result);
    }

    // ---- new GPU / codegen workloads ----
    if (case_selected(options, "vs_geometry_heavy")) {
        CaseResult result;
        run_vs_geometry_heavy(device, stream, io, options, result);
        push_result(result);
    }
    if (case_selected(options, "vs_geometry_heavy_native_glsl") && options.backend == "vk") {
        CaseResult result;
        run_vs_geometry_heavy_native(device, stream, options, result);
        push_result(result);
    }
    if (case_selected(options, "ps_alu_no_discard")) {
        CaseResult result;
        run_ps_alu_variant(device, stream, io, options, false, result);
        push_result(result);
    }
    if (case_selected(options, "ps_alu_with_discard")) {
        CaseResult result;
        run_ps_alu_variant(device, stream, io, options, true, result);
        push_result(result);
    }
    if (case_selected(options, "ps_alu_native_glsl") && options.backend == "vk") {
        CaseResult result;
        run_ps_alu_native(device, stream, options, result);
        push_result(result);
    }
    if (case_selected(options, "ps_alu_compute_ref")) {
        CaseResult result;
        run_ps_alu_compute(device, stream, io, options, result);
        push_result(result);
    }
    if (case_selected(options, "ps_alu_tile_discard_no_deriv")) {
        CaseResult result;
        run_ps_alu_tile_discard(device, stream, io, options, false, result);
        push_result(result);
    }
    if (case_selected(options, "ps_alu_tile_discard_pre_deriv")) {
        CaseResult result;
        run_ps_alu_tile_discard(device, stream, io, options, true, result);
        push_result(result);
    }
    if (case_selected(options, "ps_tex_direct_tex")) {
        CaseResult result;
        run_ps_tex_variant(device, stream, io, options, TexVariant::DirectTex, result);
        push_result(result);
    }
    if (case_selected(options, "ps_tex_bindless_divergent")) {
        CaseResult result;
        run_ps_tex_variant(device, stream, io, options, TexVariant::BindlessDivergent, result);
        push_result(result);
    }
    if (case_selected(options, "ps_tex_late_z_write")) {
        CaseResult result;
        run_ps_tex_variant(device, stream, io, options, TexVariant::LateZWrite, result);
        push_result(result);
    }
    if (case_selected(options, "ps_z_occluded_early_z")) {
        CaseResult result;
        run_ps_z_occluded(device, stream, io, options, false, result);
        push_result(result);
    }
    if (case_selected(options, "ps_z_occluded_late_z")) {
        CaseResult result;
        run_ps_z_occluded(device, stream, io, options, true, result);
        push_result(result);
    }
    if (case_selected(options, "tex_bindless_compute_ref")) {
        CaseResult result;
        run_tex_bindless_compute(device, stream, io, options, result);
        push_result(result);
    }
    if (case_selected(options, "gui_imgui_realistic")) {
        CaseResult result;
        run_gui(device, stream, io, options, result);
        push_result(result);
    }

    write_results_json(options, device_name, driver, compile_cold, compile_hot,
                       pso_first_draw, pso_heavy_first_draw, results);
    return 0;
}
