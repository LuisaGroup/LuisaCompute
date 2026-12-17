// Cross-backend runtime test for the opt-in shader cost model contract
// (ShaderOption::stats_file_path) on vk, dx and cuda.
#include "ut/ut.hpp"
#include "test_device.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <yyjson.h>

#include <luisa/core/logging.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

using namespace boost::ut;
using namespace boost::ut::literals;
using namespace luisa;
using namespace luisa::compute;

namespace {

std::filesystem::path unique_path(std::string_view stem,
                                  std::string_view ext) noexcept {
    static std::atomic<uint64_t> counter{0u};
    std::error_code ec;
    auto base = std::filesystem::temp_directory_path(ec);
    if (ec) { base = "."; }
    auto path = base / (std::string{stem} + "-" +
                        std::to_string(counter.fetch_add(
                            1u, std::memory_order_relaxed)) +
                        std::string{ext});
    std::filesystem::remove(path, ec);
    return path;
}

bool read_file_bytes(const std::filesystem::path &path,
                     std::vector<uint8_t> &out) noexcept {
    std::error_code ec;
    auto size = std::filesystem::file_size(path, ec);
    if (ec) { return false; }
    auto *file = std::fopen(path.string().c_str(), "rb");
    if (file == nullptr) { return false; }
    out.resize(size);
    auto n = size == 0u ? size_t{0u} : std::fread(out.data(), 1u, size, file);
    auto closed = std::fclose(file);
    return n == size && closed == 0;
}

yyjson_doc *read_json_file(const std::filesystem::path &path) noexcept {
    std::vector<uint8_t> bytes;
    if (!read_file_bytes(path, bytes) || bytes.empty()) { return nullptr; }
    return yyjson_read(reinterpret_cast<const char *>(bytes.data()),
                       bytes.size(), YYJSON_READ_NOFLAG);
}

yyjson_val *obj_get(yyjson_val *obj, const char *key) noexcept {
    return obj == nullptr ? nullptr : yyjson_obj_get(obj, key);
}

double real_of(yyjson_val *obj, const char *key) noexcept {
    auto *v = obj_get(obj, key);
    return v == nullptr ? 0.0 : yyjson_get_num(v);
}

uint64_t u64_of(yyjson_val *obj, const char *key) noexcept {
    auto *v = obj_get(obj, key);
    return v == nullptr ? 0ull : yyjson_get_uint(v);
}

std::string lower_ascii(std::string_view text) noexcept {
    std::string out;
    out.reserve(text.size());
    for (auto c : text) {
        if (c >= 'A' && c <= 'Z') { c = static_cast<char>(c - 'A' + 'a'); }
        out.push_back(c);
    }
    return out;
}

bool backend_matches(const Device &device, std::string_view reported) noexcept {
    auto name = lower_ascii(device.backend_name());
    if (name.find("vk") != std::string::npos ||
        name.find("vulkan") != std::string::npos) {
        return reported == "spirv";
    }
    if (name.find("dx") != std::string::npos ||
        name.find("directx") != std::string::npos) {
        return reported == "dxil";
    }
    if (name.find("cuda") != std::string::npos) {
        return reported == "cuda_ptx" || reported == "nvrtc_ptx";
    }
    return true;
}

// Validates the mandatory schema fields of an emitted report and returns the
// parsed document (caller owns it) or nullptr on failure.
yyjson_doc *validate_report_file(const std::filesystem::path &path,
                                 const Device &device,
                                 uint3 block_size,
                                 std::string_view context) noexcept {
    std::error_code ec;
    auto exists = std::filesystem::is_regular_file(path, ec) && !ec;
    auto size = exists ? std::filesystem::file_size(path, ec) : 0u;
    expect(exists && !ec) << std::string{context} << ": report file missing: "
                          << path.string();
    expect(size > 0u) << std::string{context} << ": report file empty";
    auto *doc = read_json_file(path);
    expect(doc != nullptr) << std::string{context}
                           << ": report is not valid JSON";
    if (doc == nullptr) { return nullptr; }
    auto *root = yyjson_doc_get_root(doc);
    expect(root != nullptr && yyjson_is_obj(root));
    expect(u64_of(root, "schema_version") == 2u);
    auto *backend = obj_get(root, "backend");
    auto backend_str = backend == nullptr ? std::string{} :
                                            std::string{yyjson_get_str(backend)};
    expect(backend_matches(device, backend_str))
        << std::string{context} << ": unexpected backend "
        << backend_str << " for device " << device.backend_name();
    auto *bs = obj_get(root, "block_size");
    expect(bs != nullptr && yyjson_is_arr(bs) && yyjson_arr_size(bs) == 3u);
    if (bs != nullptr && yyjson_is_arr(bs) && yyjson_arr_size(bs) == 3u) {
        expect(yyjson_get_uint(yyjson_arr_get(bs, 0u)) == block_size.x);
        expect(yyjson_get_uint(yyjson_arr_get(bs, 1u)) == block_size.y);
        expect(yyjson_get_uint(yyjson_arr_get(bs, 2u)) == block_size.z);
    }
    auto *stages = obj_get(root, "stages");
    expect(stages != nullptr && yyjson_is_arr(stages));
    auto stage_count = stages == nullptr ? 0u : yyjson_arr_size(stages);
    expect(stage_count > 0u) << std::string{context} << ": no stages";
    if (stage_count == 0u) { return doc; }
    auto *final_stage = yyjson_arr_get(stages, stage_count - 1u);
    expect(final_stage != nullptr);
    expect(u64_of(final_stage, "total_instructions") > 0u)
        << std::string{context} << ": final stage has no instructions";
    auto *alu = obj_get(final_stage, "alu");
    expect(alu != nullptr);
    auto static_cycles = real_of(alu, "static_alu_cycles");
    auto dynamic_cycles = real_of(alu, "dynamic_alu_cycles");
    expect(static_cycles > 0.0)
        << std::string{context} << ": static ALU cycles must be positive";
    expect(dynamic_cycles + 1.0e-6 >= static_cycles)
        << std::string{context} << ": dynamic cycles (" << dynamic_cycles
        << ") must not be below static cycles (" << static_cycles << ")";
    auto *pressure = obj_get(final_stage, "pressure");
    expect(u64_of(pressure, "peak_live_regs_32b") > 0u)
        << std::string{context} << ": peak live registers must be positive";
    return doc;
}

yyjson_val *last_stage_of(yyjson_doc *doc) noexcept {
    if (doc == nullptr) { return nullptr; }
    auto *root = yyjson_doc_get_root(doc);
    auto *stages = obj_get(root, "stages");
    if (stages == nullptr || !yyjson_is_arr(stages) ||
        yyjson_arr_size(stages) == 0u) {
        return nullptr;
    }
    return yyjson_arr_get(stages, yyjson_arr_size(stages) - 1u);
}

bool any_stage_has_hot_loop(yyjson_doc *doc) noexcept {
    if (doc == nullptr) { return false; }
    auto *stages = obj_get(yyjson_doc_get_root(doc), "stages");
    if (stages == nullptr || !yyjson_is_arr(stages)) { return false; }
    size_t idx = 0u;
    size_t max = 0u;
    yyjson_val *stage = nullptr;
    yyjson_arr_foreach(stages, idx, max, stage) {
        auto *loops = obj_get(stage, "hot_loops");
        if (loops != nullptr && yyjson_is_arr(loops) &&
            yyjson_arr_size(loops) > 0u) {
            return true;
        }
    }
    return false;
}

}// namespace

int main(int argc, char *argv[]) {
    auto dc = luisa::test::create_device_from_ut(argc, argv);
    if (!dc) { return 0; }
    luisa::vector<const char *> test_args{argv[0]};
    for (auto i = 2; i < argc; ++i) { test_args.emplace_back(argv[i]); }
    boost::ut::detail::cfg::parse_arg_with_fallback(
        static_cast<int>(test_args.size()), test_args.data());

    auto &device = dc->device;
    auto stream = device.create_stream();
    auto out_dir = unique_path("luisa-shader-cost-runtime", "");
    std::filesystem::create_directories(out_dir);
    auto report_path = [&](const char *name) {
        return out_dir / name;
    };

    "shader_cost_model_corpus"_test = [&] {
        constexpr uint32_t element_count = 256u;
        constexpr uint3 block_size{64u, 1u, 1u};

        // -------------------------------------------------------------------
        // 1. k_fma_vec4
        // -------------------------------------------------------------------
        {
            Kernel1D kernel = [](BufferFloat4 out, BufferFloat4 a,
                                 BufferFloat4 b, BufferFloat4 c) noexcept {
                set_block_size(64u);
                auto i = dispatch_x();
                Float4 x = a.read(i);
                Float4 y = b.read(i);
                Float4 z = c.read(i);
                Float4 r = fma(x, y, z) + x * y + z;
                out.write(i, r);
            };
            auto a = device.create_buffer<float4>(element_count);
            auto b = device.create_buffer<float4>(element_count);
            auto c = device.create_buffer<float4>(element_count);
            auto out = device.create_buffer<float4>(element_count);
            luisa::vector<float4> h_a(element_count), h_b(element_count),
                h_c(element_count), h_out(element_count);
            for (uint32_t i = 0u; i < element_count; ++i) {
                auto t = static_cast<float>(i);
                h_a[i] = float4{0.01f * t, -0.02f * t, 0.03f * t, 1.0f + 0.001f * t};
                h_b[i] = float4{1.5f - 0.001f * t, 0.7f + 0.002f * t,
                                -0.5f + 0.003f * t, 0.25f * t};
                h_c[i] = float4{-0.2f + 0.002f * t, 0.1f * t, 0.4f, -0.3f * t};
            }
            stream << a.copy_from(luisa::span{h_a.data(), element_count})
                   << b.copy_from(luisa::span{h_b.data(), element_count})
                   << c.copy_from(luisa::span{h_c.data(), element_count});
            auto path = report_path("fma_vec4.json");
            auto shader = device.compile(
                kernel, ShaderOption{.enable_cache = false,
                                     .enable_fast_math = true,
                                     .stats_file_path = path.string().c_str()});
            stream << shader(out, a, b, c).dispatch(element_count)
                   << out.copy_to(luisa::span{h_out.data(), element_count})
                   << synchronize();
            for (uint32_t i = 0u; i < element_count; ++i) {
                auto prod = h_a[i] * h_b[i];
                // fma(a, b, c) + a * b + c == 2 * (a * b + c)
                float4 expected{
                    2.0f * (prod.x + h_c[i].x),
                    2.0f * (prod.y + h_c[i].y),
                    2.0f * (prod.z + h_c[i].z),
                    2.0f * (prod.w + h_c[i].w)};
                expect(std::abs(h_out[i].x - expected.x) <= 1.0e-4f &&
                       std::abs(h_out[i].y - expected.y) <= 1.0e-4f &&
                       std::abs(h_out[i].z - expected.z) <= 1.0e-4f &&
                       std::abs(h_out[i].w - expected.w) <= 1.0e-4f)
                    << "k_fma_vec4 mismatch at " << i;
            }
            auto *doc = validate_report_file(path, device, block_size,
                                             "k_fma_vec4");
            if (doc != nullptr) {
                auto *final_stage = last_stage_of(doc);
                expect(final_stage != nullptr);
                if (final_stage != nullptr) {
                    auto *alu = obj_get(final_stage, "alu");
                    expect(real_of(alu, "critical_path_cycles") > 0.0)
                        << "k_fma_vec4 must report non-zero critical_path_cycles";
                    expect(real_of(alu, "divergent_alu_cycles") > 0.0)
                        << "k_fma_vec4 thread-indexed math must report divergent_alu_cycles > 0";
                    expect(u64_of(final_stage, "binary_bytes") > 0u)
                        << "k_fma_vec4 final stage must report non-zero binary_bytes";
                }
                yyjson_doc_free(doc);
            }
        }

        // -------------------------------------------------------------------
        // 2. k_sfu_fast_vs_strict
        // -------------------------------------------------------------------
        {
            Kernel1D kernel = [](BufferFloat out, BufferFloat in) noexcept {
                set_block_size(64u);
                auto i = dispatch_x();
                Float x = in.read(i);
                Float y = abs(x) + 0.5f;
                Float r = sin(x) + exp2(y) + rsqrt(abs(x) + 0.75f) + x / 3.0f;
                out.write(i, r);
            };
            auto in = device.create_buffer<float>(element_count);
            auto out_fast = device.create_buffer<float>(element_count);
            auto out_strict = device.create_buffer<float>(element_count);
            luisa::vector<float> h_in(element_count), h_fast(element_count),
                h_strict(element_count);
            for (uint32_t i = 0u; i < element_count; ++i) {
                h_in[i] = 0.01f * static_cast<float>(i) - 1.28f;
            }
            stream << in.copy_from(luisa::span{h_in.data(), element_count});
            auto fast_path = report_path("sfu_fast.json");
            auto strict_path = report_path("sfu_strict.json");
            auto fast_shader = device.compile(
                kernel, ShaderOption{.enable_cache = false,
                                     .enable_fast_math = true,
                                     .stats_file_path = fast_path.string().c_str()});
            auto strict_shader = device.compile(
                kernel, ShaderOption{.enable_cache = false,
                                     .enable_fast_math = false,
                                     .stats_file_path = strict_path.string().c_str()});
            stream << fast_shader(out_fast, in).dispatch(element_count)
                   << strict_shader(out_strict, in).dispatch(element_count)
                   << out_fast.copy_to(luisa::span{h_fast.data(), element_count})
                   << out_strict.copy_to(luisa::span{h_strict.data(), element_count})
                   << synchronize();
            for (uint32_t i = 0u; i < element_count; ++i) {
                auto x = h_in[i];
                auto y = std::abs(x) + 0.5f;
                auto ref = std::sin(x) + std::exp2(y) +
                           (1.0f / std::sqrt(std::abs(x) + 0.75f)) + x / 3.0f;
                expect(std::abs(h_fast[i] - ref) <= 1.0e-4f)
                    << "k_sfu fast mismatch at " << i;
                expect(std::abs(h_strict[i] - ref) <= 1.0e-4f)
                    << "k_sfu strict mismatch at " << i;
            }
            auto *fast_doc = validate_report_file(fast_path, device, block_size,
                                                  "k_sfu_fast");
            auto *strict_doc = validate_report_file(strict_path, device,
                                                    block_size, "k_sfu_strict");
            if (fast_doc != nullptr && strict_doc != nullptr) {
                auto *fast_root = yyjson_doc_get_root(fast_doc);
                auto *strict_root = yyjson_doc_get_root(strict_doc);
                expect(yyjson_get_bool(obj_get(fast_root, "enable_fast_math")) == true);
                expect(yyjson_get_bool(obj_get(strict_root, "enable_fast_math")) == false);
                auto *fast_final = last_stage_of(fast_doc);
                auto *strict_final = last_stage_of(strict_doc);
                auto fast_cycles = real_of(obj_get(fast_final, "alu"),
                                           "static_alu_cycles");
                auto strict_cycles = real_of(obj_get(strict_final, "alu"),
                                             "static_alu_cycles");
                expect(strict_cycles + 1.0e-6 >= fast_cycles)
                    << "strict division cost must be >= fast division cost ("
                    << strict_cycles << " vs " << fast_cycles << ")";
            }
            if (fast_doc != nullptr) { yyjson_doc_free(fast_doc); }
            if (strict_doc != nullptr) { yyjson_doc_free(strict_doc); }
        }

        // -------------------------------------------------------------------
        // 3. k_loop_known_vs_unknown
        // -------------------------------------------------------------------
        {
            Kernel1D known = [](BufferFloat out, BufferFloat in) noexcept {
                set_block_size(64u);
                auto i = dispatch_x();
                Float x = in.read(i);
                Float acc = x;
                for (auto k : dynamic_range(16u)) {
                    acc = acc * 0.999f + x * 0.5f +
                          cast<float>(k) * 0.25f;
                }
                out.write(i, acc);
            };
            Kernel1D unknown = [](BufferFloat out, BufferFloat in,
                                  UInt n) noexcept {
                set_block_size(64u);
                auto i = dispatch_x();
                Float x = in.read(i);
                Float acc = x;
                for (auto k : dynamic_range(n)) {
                    acc = acc * 0.999f + x * 0.5f +
                          cast<float>(k) * 0.25f;
                }
                out.write(i, acc);
            };
            auto in = device.create_buffer<float>(element_count);
            auto out_k = device.create_buffer<float>(element_count);
            auto out_u = device.create_buffer<float>(element_count);
            luisa::vector<float> h_in(element_count), h_k(element_count),
                h_u(element_count);
            for (uint32_t i = 0u; i < element_count; ++i) {
                h_in[i] = 0.02f * static_cast<float>(i) - 2.0f;
            }
            stream << in.copy_from(luisa::span{h_in.data(), element_count});
            auto known_path = report_path("loop_known.json");
            auto unknown_path = report_path("loop_unknown.json");
            auto known_shader = device.compile(
                known, ShaderOption{.enable_cache = false,
                                    .enable_fast_math = true,
                                    .stats_file_path = known_path.string().c_str()});
            auto unknown_shader = device.compile(
                unknown, ShaderOption{.enable_cache = false,
                                      .enable_fast_math = true,
                                      .stats_file_path = unknown_path.string().c_str()});
            stream << known_shader(out_k, in).dispatch(element_count)
                   << unknown_shader(out_u, in, 16u).dispatch(element_count)
                   << out_k.copy_to(luisa::span{h_k.data(), element_count})
                   << out_u.copy_to(luisa::span{h_u.data(), element_count})
                   << synchronize();
            for (uint32_t i = 0u; i < element_count; ++i) {
                float acc = h_in[i];
                for (uint32_t k = 0u; k < 16u; ++k) {
                    acc = acc * 0.999f + h_in[i] * 0.5f +
                          static_cast<float>(k) * 0.25f;
                }
                expect(std::abs(h_k[i] - acc) <= 1.0e-4f)
                    << "k_loop_known mismatch at " << i;
                expect(std::abs(h_u[i] - acc) <= 1.0e-4f)
                    << "k_loop_unknown mismatch at " << i;
            }
            auto *known_doc = validate_report_file(known_path, device,
                                                   block_size, "k_loop_known");
            auto *unknown_doc = validate_report_file(unknown_path, device,
                                                     block_size, "k_loop_unknown");
            expect(any_stage_has_hot_loop(unknown_doc))
                << "runtime-bounded loop must populate hot_loops in at least one stage";
            if (unknown_doc != nullptr) {
                auto *final_stage = last_stage_of(unknown_doc);
                auto *alu = obj_get(final_stage, "alu");
                expect(real_of(alu, "dynamic_alu_cycles") >
                       real_of(alu, "static_alu_cycles") + 1.0e-6)
                    << "runtime-bounded loop must have dynamic cycles above static";
            }
            if (known_doc != nullptr) {
                // On backends that retain the XIR stage, the constant loop trip
                // count must be recognized; NVRTC may fully unroll a fixed
                // 16-iteration loop before PTX analysis.
                auto *root = yyjson_doc_get_root(known_doc);
                auto *stages = obj_get(root, "stages");
                bool found_trip16 = false;
                bool has_any_loop = false;
                size_t idx = 0u, max = 0u;
                yyjson_val *stage = nullptr;
                yyjson_arr_foreach(stages, idx, max, stage) {
                    auto *loops = obj_get(stage, "hot_loops");
                    if (loops == nullptr || !yyjson_is_arr(loops)) { continue; }
                    size_t lidx = 0u, lmax = 0u;
                    yyjson_val *loop = nullptr;
                    yyjson_arr_foreach(loops, lidx, lmax, loop) {
                        has_any_loop = true;
                        if (u64_of(loop, "static_trip_count") == 16u) {
                            found_trip16 = true;
                        }
                    }
                }
                auto name = lower_ascii(device.backend_name());
                if (name.find("cuda") == std::string::npos) {
                    expect(has_any_loop && found_trip16)
                        << "known 16-trip loop must be reported in a stage";
                }
            }
            if (known_doc != nullptr) { yyjson_doc_free(known_doc); }
            if (unknown_doc != nullptr) { yyjson_doc_free(unknown_doc); }
        }

        // -------------------------------------------------------------------
        // 4. k_divergent_vs_uniform_branch
        // -------------------------------------------------------------------
        {
            Kernel1D uniform_branch = [](BufferFloat out, BufferFloat in,
                                         UInt flag) noexcept {
                set_block_size(64u);
                auto i = dispatch_x();
                Float x = in.read(i);
                Float r = 0.0f;
                $if (flag != 0u) {
                    r = x * 2.0f + 1.0f;
                } $else {
                    r = x * 0.5f - 1.0f;
                };
                out.write(i, r);
            };
            Kernel1D divergent_branch = [](BufferFloat out,
                                           BufferFloat in) noexcept {
                set_block_size(64u);
                auto i = dispatch_x();
                Float x = in.read(i);
                UInt bit = dispatch_id().x & 1u;
                Float r = 0.0f;
                $if (bit != 0u) {
                    r = x * 3.0f + 2.0f;
                } $else {
                    r = x * 1.5f - 2.0f;
                };
                out.write(i, r);
            };
            auto in = device.create_buffer<float>(element_count);
            auto out_u = device.create_buffer<float>(element_count);
            auto out_d = device.create_buffer<float>(element_count);
            luisa::vector<float> h_in(element_count), h_u(element_count),
                h_d(element_count);
            for (uint32_t i = 0u; i < element_count; ++i) {
                h_in[i] = 0.01f * static_cast<float>(i) - 1.0f;
            }
            stream << in.copy_from(luisa::span{h_in.data(), element_count});
            auto uniform_path = report_path("uniform_branch.json");
            auto divergent_path = report_path("divergent_branch.json");
            auto uniform_shader = device.compile(
                uniform_branch, ShaderOption{.enable_cache = false,
                                             .enable_fast_math = true,
                                             .stats_file_path = uniform_path.string().c_str()});
            auto divergent_shader = device.compile(
                divergent_branch, ShaderOption{.enable_cache = false,
                                               .enable_fast_math = true,
                                               .stats_file_path = divergent_path.string().c_str()});
            stream << uniform_shader(out_u, in, 1u).dispatch(element_count)
                   << divergent_shader(out_d, in).dispatch(element_count)
                   << out_u.copy_to(luisa::span{h_u.data(), element_count})
                   << out_d.copy_to(luisa::span{h_d.data(), element_count})
                   << synchronize();
            for (uint32_t i = 0u; i < element_count; ++i) {
                auto ref_u = h_in[i] * 2.0f + 1.0f;
                auto ref_d = (i & 1u) != 0u ? h_in[i] * 3.0f + 2.0f :
                                              h_in[i] * 1.5f - 2.0f;
                expect(std::abs(h_u[i] - ref_u) <= 1.0e-4f);
                expect(std::abs(h_d[i] - ref_d) <= 1.0e-4f);
            }
            auto *uniform_doc = validate_report_file(uniform_path, device,
                                                     block_size, "k_uniform_branch");
            auto *divergent_doc = validate_report_file(divergent_path, device,
                                                       block_size, "k_divergent_branch");
            if (uniform_doc != nullptr) {
                auto *final_stage = last_stage_of(uniform_doc);
                expect(u64_of(obj_get(final_stage, "mem_ctrl"),
                              "conditional_branches") > 0u)
                    << "uniform branch kernel must record conditional branches";
                yyjson_doc_free(uniform_doc);
            }
            if (divergent_doc != nullptr) {
                auto *final_stage = last_stage_of(divergent_doc);
                expect(u64_of(obj_get(final_stage, "mem_ctrl"),
                              "conditional_branches") > 0u)
                    << "divergent branch kernel must record conditional branches";
                yyjson_doc_free(divergent_doc);
            }
        }

        // -------------------------------------------------------------------
        // 5. k_warp_packed_decode
        // -------------------------------------------------------------------
        {
            Kernel1D kernel = [](BufferFloat out, BufferFloat in,
                                 BufferUInt words) noexcept {
                set_block_size(32u);
                auto i = dispatch_x();
                Float v = in.read(i);
                Float s = warp_active_sum(v) * (1.0f / 32.0f);
                UInt word = words.read(i);
                UInt shift = (i & 3u) * 8u;
                UInt decoded = (word >> shift) & 0xffu;
                Int signed_decoded = cast<Int>(decoded);
                signed_decoded = (signed_decoded << 24) >> 24;
                out.write(i, s + cast<float>(signed_decoded));
            };
            auto in = device.create_buffer<float>(element_count);
            auto words = device.create_buffer<uint>(element_count);
            auto out = device.create_buffer<float>(element_count);
            luisa::vector<float> h_in(element_count), h_out(element_count);
            luisa::vector<uint> h_words(element_count);
            for (uint32_t i = 0u; i < element_count; ++i) {
                h_in[i] = 0.1f * static_cast<float>((i * 7u) % 31u) - 1.0f;
                h_words[i] = 0x80ff7f01u + i * 0x01010101u;
            }
            stream << in.copy_from(luisa::span{h_in.data(), element_count})
                   << words.copy_from(luisa::span{h_words.data(), element_count});
            auto path = report_path("warp_packed_decode.json");
            auto shader = device.compile(
                kernel, ShaderOption{.enable_cache = false,
                                     .enable_fast_math = true,
                                     .stats_file_path = path.string().c_str()});
            stream << shader(out, in, words).dispatch(element_count)
                   << out.copy_to(luisa::span{h_out.data(), element_count})
                   << synchronize();
            for (uint32_t i = 0u; i < element_count; ++i) {
                auto warp_start = (i / 32u) * 32u;
                float sum = 0.0f;
                for (uint32_t j = warp_start; j < warp_start + 32u; ++j) {
                    sum += h_in[j];
                }
                auto shift = (i & 3u) * 8u;
                auto byte = static_cast<int8_t>((h_words[i] >> shift) & 0xffu);
                auto ref = sum / 32.0f + static_cast<float>(byte);
                expect(std::abs(h_out[i] - ref) <= 1.0e-4f)
                    << "k_warp_packed_decode mismatch at " << i;
            }
            auto *doc = validate_report_file(path, device, uint3{32u, 1u, 1u},
                                             "k_warp_packed_decode");
            if (doc != nullptr) {
                auto *final_stage = last_stage_of(doc);
                expect(u64_of(obj_get(final_stage, "mem_ctrl"), "wave_ops") > 0u)
                    << "warp reduction must record wave ops";
                yyjson_doc_free(doc);
            }
        }

        // -------------------------------------------------------------------
        // 6. k_local_array_pressure
        // -------------------------------------------------------------------
        {
            Kernel1D kernel = [](BufferFloat out, BufferFloat in) noexcept {
                set_block_size(64u);
                auto i = dispatch_x();
                Float x = in.read(i);
                Local<float> scratch{16u};
                for (auto k : dynamic_range(16u)) {
                    scratch[k] = x + cast<float>(k);
                }
                // Data-dependent (but deterministic) indexing prevents the
                // compiler from promoting the local array entirely to registers.
                UInt dynamic_index = (i * 7u + 3u) & 15u;
                UInt dynamic_index_next = (dynamic_index + 1u) & 15u;
                out.write(i, scratch[dynamic_index] + scratch[dynamic_index_next]);
            };
            auto in = device.create_buffer<float>(element_count);
            auto out = device.create_buffer<float>(element_count);
            luisa::vector<float> h_in(element_count), h_out(element_count);
            for (uint32_t i = 0u; i < element_count; ++i) {
                h_in[i] = 0.05f * static_cast<float>(i) - 3.0f;
            }
            stream << in.copy_from(luisa::span{h_in.data(), element_count});
            auto path = report_path("local_array_pressure.json");
            auto shader = device.compile(
                kernel, ShaderOption{.enable_cache = false,
                                     .enable_fast_math = true,
                                     .stats_file_path = path.string().c_str()});
            stream << shader(out, in).dispatch(element_count)
                   << out.copy_to(luisa::span{h_out.data(), element_count})
                   << synchronize();
            for (uint32_t i = 0u; i < element_count; ++i) {
                auto idx = (i * 7u + 3u) & 15u;
                auto idx_next = (idx + 1u) & 15u;
                auto ref = (h_in[i] + static_cast<float>(idx)) +
                           (h_in[i] + static_cast<float>(idx_next));
                expect(std::abs(h_out[i] - ref) <= 1.0e-4f)
                    << "k_local_array_pressure mismatch at " << i;
            }
            auto *doc = validate_report_file(path, device, block_size,
                                             "k_local_array_pressure");
            if (doc != nullptr) {
                bool found_pressure = false;
                auto *stages = obj_get(yyjson_doc_get_root(doc), "stages");
                size_t idx = 0u, max = 0u;
                yyjson_val *stage = nullptr;
                yyjson_arr_foreach(stages, idx, max, stage) {
                    auto *pressure = obj_get(stage, "pressure");
                    auto *mem = obj_get(stage, "mem_ctrl");
                    if (u64_of(pressure, "local_alloca_bytes") > 0u ||
                        u64_of(pressure, "dynamic_local_array_accesses") > 0u ||
                        u64_of(mem, "local_alloca_loads") > 0u ||
                        u64_of(mem, "local_alloca_stores") > 0u) {
                        found_pressure = true;
                    }
                }
                expect(found_pressure)
                    << "local array kernel must report local memory pressure";
                yyjson_doc_free(doc);
            }
        }

        // -------------------------------------------------------------------
        // 7. k_metamorphic_pair
        // -------------------------------------------------------------------
        {
            Kernel1D base = [](BufferFloat out, BufferFloat in) noexcept {
                set_block_size(64u);
                auto i = dispatch_x();
                Float x = in.read(i);
                out.write(i, (x * x + 1.0f) * 0.25f);
            };
            Kernel1D perturbed = [](BufferFloat out, BufferFloat in) noexcept {
                set_block_size(64u);
                auto i = dispatch_x();
                Float x = in.read(i);
                Float y = x;
                Float z = y;
                Float acc = z * z + 1.0f;
                $if (0u != 0u) {
                    acc = acc * 3.0f + 7.0f;
                };
                out.write(i, acc / 4.0f);
            };
            auto in = device.create_buffer<float>(element_count);
            auto out_base = device.create_buffer<float>(element_count);
            auto out_pert = device.create_buffer<float>(element_count);
            luisa::vector<float> h_in(element_count), h_base(element_count),
                h_pert(element_count);
            for (uint32_t i = 0u; i < element_count; ++i) {
                h_in[i] = 0.01f * static_cast<float>(i) - 1.5f;
            }
            stream << in.copy_from(luisa::span{h_in.data(), element_count});
            auto base_path = report_path("meta_base.json");
            auto pert_path = report_path("meta_pert.json");
            auto base_shader = device.compile(
                base, ShaderOption{.enable_cache = false,
                                   .enable_fast_math = true,
                                   .stats_file_path = base_path.string().c_str()});
            auto pert_shader = device.compile(
                perturbed, ShaderOption{.enable_cache = false,
                                        .enable_fast_math = true,
                                        .stats_file_path = pert_path.string().c_str()});
            stream << base_shader(out_base, in).dispatch(element_count)
                   << pert_shader(out_pert, in).dispatch(element_count)
                   << out_base.copy_to(luisa::span{h_base.data(), element_count})
                   << out_pert.copy_to(luisa::span{h_pert.data(), element_count})
                   << synchronize();
            for (uint32_t i = 0u; i < element_count; ++i) {
                auto ref = (h_in[i] * h_in[i] + 1.0f) * 0.25f;
                expect(std::abs(h_base[i] - ref) <= 1.0e-4f);
                expect(std::abs(h_pert[i] - ref) <= 1.0e-4f);
            }
            auto *base_doc = validate_report_file(base_path, device, block_size,
                                                  "k_meta_base");
            auto *pert_doc = validate_report_file(pert_path, device, block_size,
                                                  "k_meta_pert");
            if (base_doc != nullptr && pert_doc != nullptr) {
                auto *b = last_stage_of(base_doc);
                auto *p = last_stage_of(pert_doc);
                auto base_cycles = real_of(obj_get(b, "alu"), "static_alu_cycles");
                auto pert_cycles = real_of(obj_get(p, "alu"), "static_alu_cycles");
                auto denom = std::max(1.0e-6, std::max(base_cycles, pert_cycles));
                auto rel = std::abs(base_cycles - pert_cycles) / denom;
                expect(rel <= 0.35)
                    << "metamorphic post-opt cycles diverged: base="
                    << base_cycles << " pert=" << pert_cycles;
                auto name = lower_ascii(device.backend_name());
                if (name.find("cuda") != std::string::npos) {
                    expect(std::abs(base_cycles - pert_cycles) <= 1.0e-9)
                        << "CUDA meta_base/meta_pert must have equal final "
                           "PTX cycles after NVRTC AST canonicalization: base="
                        << base_cycles << " pert=" << pert_cycles;
                    auto *base_defects = obj_get(b, "defects");
                    auto *pert_defects = obj_get(p, "defects");
                    expect(u64_of(base_defects, "fp_div_by_constant") == 0u)
                        << "CUDA meta_base must report zero fp_div_by_constant";
                    expect(u64_of(pert_defects, "fp_div_by_constant") == 0u)
                        << "CUDA meta_pert (/ 4.0f under fast-math) must "
                           "report zero fp_div_by_constant";
                }
            }
            if (base_doc != nullptr) { yyjson_doc_free(base_doc); }
            if (pert_doc != nullptr) { yyjson_doc_free(pert_doc); }
        }

        // -------------------------------------------------------------------
        // 8. k_constant_divisor_identities (NVRTC AST canonicalization)
        // -------------------------------------------------------------------
        {
            Kernel1D kernel = [](BufferFloat3 out_scalar_mul_ones,
                                 BufferFloat3 out_scalar_div_ones,
                                 BufferFloat3 out_vec_div_scalar,
                                 BufferFloat3 out_vec_div_vector,
                                 BufferFloat out_sub_zero,
                                 BufferFloat in_scalar,
                                 BufferFloat3 in_vec) noexcept {
                set_block_size(64u);
                auto i = dispatch_x();
                Float s = in_scalar.read(i);
                Float3 v = in_vec.read(i);
                Float3 mul_ones = s * make_float3(1.0f);
                Float3 div_ones = s / make_float3(1.0f);
                Float3 div_scalar = v / 4.0f;
                Float3 div_vector = v / make_float3(2.0f, 4.0f, 8.0f);
                Float sub_zero = s - 0.0f;
                out_scalar_mul_ones.write(i, mul_ones);
                out_scalar_div_ones.write(i, div_ones);
                out_vec_div_scalar.write(i, div_scalar);
                out_vec_div_vector.write(i, div_vector);
                out_sub_zero.write(i, sub_zero);
            };
            auto in_scalar = device.create_buffer<float>(element_count);
            auto in_vec = device.create_buffer<float3>(element_count);
            auto out_scalar_mul_ones = device.create_buffer<float3>(element_count);
            auto out_scalar_div_ones = device.create_buffer<float3>(element_count);
            auto out_vec_div_scalar = device.create_buffer<float3>(element_count);
            auto out_vec_div_vector = device.create_buffer<float3>(element_count);
            auto out_sub_zero = device.create_buffer<float>(element_count);
            luisa::vector<float> h_in_scalar(element_count);
            luisa::vector<float> h_out_sub_zero(element_count);
            luisa::vector<float3> h_in_vec(element_count);
            luisa::vector<float3> h_out_mul_ones(element_count);
            luisa::vector<float3> h_out_div_ones(element_count);
            luisa::vector<float3> h_out_div_scalar(element_count);
            luisa::vector<float3> h_out_div_vector(element_count);
            for (uint32_t i = 0u; i < element_count; ++i) {
                h_in_scalar[i] =
                    (static_cast<float>(i) - 37.5f) * 0.5f;
                h_in_vec[i] = make_float3(
                    0.25f * static_cast<float>(static_cast<int>(i % 17u) - 8),
                    0.5f * static_cast<float>(static_cast<int>(i % 13u) - 6),
                    static_cast<float>(static_cast<int>(i % 11u) - 5));
            }
            stream << in_scalar.copy_from(luisa::span{h_in_scalar.data(), element_count})
                   << in_vec.copy_from(luisa::span{h_in_vec.data(), element_count});
            for (auto fast_math : {false, true}) {
                auto path = report_path(
                    fast_math ? "const_div_fast.json" : "const_div_strict.json");
                auto shader = device.compile(
                    kernel, ShaderOption{.enable_cache = false,
                                         .enable_fast_math = fast_math,
                                         .stats_file_path = path.string().c_str()});
                expect(bool(shader)) << "constant-divisor identity shader must compile";
                stream << shader(out_scalar_mul_ones, out_scalar_div_ones,
                                 out_vec_div_scalar, out_vec_div_vector,
                                 out_sub_zero, in_scalar, in_vec)
                              .dispatch(element_count)
                       << out_scalar_mul_ones.copy_to(luisa::span{h_out_mul_ones.data(), element_count})
                       << out_scalar_div_ones.copy_to(luisa::span{h_out_div_ones.data(), element_count})
                       << out_vec_div_scalar.copy_to(luisa::span{h_out_div_scalar.data(), element_count})
                       << out_vec_div_vector.copy_to(luisa::span{h_out_div_vector.data(), element_count})
                       << out_sub_zero.copy_to(luisa::span{h_out_sub_zero.data(), element_count})
                       << synchronize();
                uint32_t mismatches = 0u;
                auto same_float3 = [](float3 a, float3 b) noexcept {
                    return a.x == b.x && a.y == b.y && a.z == b.z;
                };
                for (uint32_t i = 0u; i < element_count; ++i) {
                    auto s = h_in_scalar[i];
                    auto v = h_in_vec[i];
                    auto expected_splat = make_float3(s);
                    auto expected_div_scalar = make_float3(
                        v.x / 4.0f, v.y / 4.0f, v.z / 4.0f);
                    auto expected_div_vector = make_float3(
                        v.x / 2.0f, v.y / 4.0f, v.z / 8.0f);
                    if (!same_float3(h_out_mul_ones[i], expected_splat) ||
                        !same_float3(h_out_div_ones[i], expected_splat) ||
                        !same_float3(h_out_div_scalar[i], expected_div_scalar) ||
                        !same_float3(h_out_div_vector[i], expected_div_vector) ||
                        h_out_sub_zero[i] != s) {
                        if (mismatches < 8u) {
                            LUISA_WARNING(
                                "Constant-divisor identity mismatch "
                                "[fast_math={}, i={}]",
                                fast_math ? 1 : 0, i);
                        }
                        ++mismatches;
                    }
                }
                expect(mismatches == 0u)
                    << "constant-divisor / identity fold mismatch (fast_math="
                    << fast_math << ")";
                auto *doc = validate_report_file(
                    path, device, block_size,
                    fast_math ? "k_const_div_fast" : "k_const_div_strict");
                if (doc != nullptr) {
                    auto name = lower_ascii(device.backend_name());
                    if (name.find("cuda") != std::string::npos) {
                        auto *final_stage = last_stage_of(doc);
                        expect(u64_of(obj_get(final_stage, "defects"),
                                      "fp_div_by_constant") == 0u)
                            << "CUDA constant-divisor kernel must report zero "
                               "fp_div_by_constant (fast_math="
                            << fast_math << ")";
                    }
                    yyjson_doc_free(doc);
                }
            }
        }

        // -------------------------------------------------------------------
        // Warm-cache bypass verification
        // -------------------------------------------------------------------
        {
            Kernel1D kernel = [](BufferFloat4 out, BufferFloat4 a,
                                 BufferFloat4 b, BufferFloat4 c) noexcept {
                set_block_size(64u);
                auto i = dispatch_x();
                Float4 x = a.read(i);
                Float4 y = b.read(i);
                Float4 z = c.read(i);
                out.write(i, fma(x, y, z) + x * y + z);
            };
            auto path = report_path("warm_cache.json");
            static_cast<void>(device.compile(
                kernel, ShaderOption{.enable_cache = true,
                                     .enable_fast_math = true}));
            auto shader = device.compile(
                kernel, ShaderOption{.enable_cache = true,
                                     .enable_fast_math = true,
                                     .stats_file_path = path.string().c_str()});
            expect(bool(shader));
            auto *doc = validate_report_file(path, device, block_size,
                                             "warm_cache");
            if (doc != nullptr) { yyjson_doc_free(doc); }
        }

        // -------------------------------------------------------------------
        // Compile-only byte-for-byte binary invariance
        // -------------------------------------------------------------------
        {
            Kernel1D kernel = [](BufferFloat4 out, BufferFloat4 a,
                                 BufferFloat4 b, BufferFloat4 c) noexcept {
                set_block_size(64u);
                auto i = dispatch_x();
                Float4 x = a.read(i);
                Float4 y = b.read(i);
                Float4 z = c.read(i);
                out.write(i, fma(x, y, z) + x * y + z);
            };
            auto path_a = unique_path("luisa-cost-invar-a", ".ptx");
            auto path_b = unique_path("luisa-cost-invar-b", ".ptx");
            auto stats_path = report_path("aot_stats.json");
            auto a = device.compile(
                  kernel, ShaderOption{.enable_cache = false,
                                       .enable_fast_math = true,
                                       .compile_only = true,
                                       .name = path_a.string().c_str()});
              auto b = device.compile(
                  kernel, ShaderOption{.enable_cache = false,
                                       .enable_fast_math = true,
                                       .compile_only = true,
                                       .name = path_b.string().c_str(),
                                       .stats_file_path = stats_path.string().c_str()});
            expect(!a && a.compile_ok());
            expect(!b && b.compile_ok());
            std::vector<uint8_t> bytes_a, bytes_b;
            expect(read_file_bytes(path_a, bytes_a))
                << "AOT artifact A missing: " << path_a.string();
            expect(read_file_bytes(path_b, bytes_b))
                << "AOT artifact B missing: " << path_b.string();
            expect(!bytes_a.empty());
            expect(bytes_a.size() == bytes_b.size());
            expect(bytes_a.size() == bytes_b.size() &&
                   std::memcmp(bytes_a.data(), bytes_b.data(),
                               bytes_a.size()) == 0)
                << "compile-only AOT artifact bytes changed with stats enabled";
            auto *doc = validate_report_file(stats_path, device, block_size,
                                             "compile_only_aot");
            if (doc != nullptr) { yyjson_doc_free(doc); }
            std::error_code ec;
            std::filesystem::remove(path_a, ec);
            std::filesystem::remove(path_b, ec);
        }

        // -------------------------------------------------------------------
        // Non-fatal invalid path check
        // -------------------------------------------------------------------
        {
            Kernel1D kernel = [](BufferFloat out, BufferFloat in) noexcept {
                set_block_size(64u);
                auto i = dispatch_x();
                Float x = in.read(i);
                out.write(i, x * 2.0f + 1.0f);
            };
            auto in = device.create_buffer<float>(element_count);
            auto out = device.create_buffer<float>(element_count);
            luisa::vector<float> h_in(element_count), h_out(element_count);
            for (uint32_t i = 0u; i < element_count; ++i) {
                h_in[i] = 0.01f * static_cast<float>(i);
            }
            stream << in.copy_from(luisa::span{h_in.data(), element_count});
            std::error_code ec;
            auto temp_dir = std::filesystem::temp_directory_path(ec);
            auto invalid_path = temp_dir.string();
            auto shader = device.compile(
                kernel, ShaderOption{.enable_cache = false,
                                     .enable_fast_math = true,
                                     .stats_file_path = invalid_path.c_str()});
            stream << shader(out, in).dispatch(element_count)
                   << out.copy_to(luisa::span{h_out.data(), element_count})
                   << synchronize();
            for (uint32_t i = 0u; i < element_count; ++i) {
                auto ref = h_in[i] * 2.0f + 1.0f;
                expect(std::abs(h_out[i] - ref) <= 1.0e-4f)
                    << "invalid stats path must not affect shader execution";
            }
        }

        // -------------------------------------------------------------------
        // Hardware ISA Tier-1.5 / Tier-2 checks
        // -------------------------------------------------------------------
        {
            auto path = report_path("hw_isa.json");
            Kernel1D kernel = [](BufferFloat4 out, BufferFloat4 a,
                                 BufferFloat4 b, BufferFloat4 c) noexcept {
                set_block_size(64u);
                auto i = dispatch_x();
                Float4 x = a.read(i);
                Float4 y = b.read(i);
                Float4 z = c.read(i);
                out.write(i, fma(x, y, z) + x * y + z);
            };
            auto a = device.create_buffer<float4>(element_count);
            auto b = device.create_buffer<float4>(element_count);
            auto c = device.create_buffer<float4>(element_count);
            auto out = device.create_buffer<float4>(element_count);
            luisa::vector<float4> host(element_count);
            stream << a.copy_from(luisa::span{host.data(), element_count})
                   << b.copy_from(luisa::span{host.data(), element_count})
                   << c.copy_from(luisa::span{host.data(), element_count});
            auto shader = device.compile(
                kernel, ShaderOption{.enable_cache = false,
                                     .enable_fast_math = true,
                                     .stats_file_path = path.string().c_str()});
            stream << shader(out, a, b, c).dispatch(element_count);
            auto *doc = validate_report_file(path, device, block_size,
                                             "hw_isa");
            if (doc != nullptr) {
                auto *hw = obj_get(yyjson_doc_get_root(doc), "hw_isa");
                auto name = lower_ascii(device.backend_name());
                if (name.find("cuda") != std::string::npos) {
                    auto available = yyjson_get_bool(obj_get(hw, "available"));
                    expect(available) << "CUDA hw_isa must be available";
                    expect(u64_of(hw, "physical_vgprs") > 0u);
                    expect(real_of(hw, "theoretical_occupancy") > 0.0);
                    if (auto env = std::getenv("CUDA_PATH"); env != nullptr) {
                        // nvdisasm is shipped with every CUDA 13.5 toolkit.
                        expect(u64_of(hw, "isa_total_insts") > 0u)
                            << "nvdisasm ISA histogram must be populated";
                    }
                } else if (name.find("vk") != std::string::npos ||
                           name.find("vulkan") != std::string::npos) {
                    if (yyjson_get_bool(obj_get(hw, "available"))) {
                        auto *source = obj_get(hw, "source");
                        expect(source != nullptr &&
                               std::string{yyjson_get_str(source)} ==
                                   "vk_exec_props");
                        expect(u64_of(hw, "physical_vgprs") > 0u);
                        expect(u64_of(hw, "stack_frame_bytes") < 0xffffffffull)
                            << "Vulkan driver sentinel 0xFFFFFFFF must not leak into stack_frame_bytes";
                    } else {
                        LUISA_INFO(
                            "Vulkan driver did not expose pipeline executable "
                            "statistics; skipping Tier-2 assertion.");
                    }
                }
                yyjson_doc_free(doc);
            }
        }
    };
}
