// GPU benchmark & static IR telemetry suite for SPIR-V & DXIL Bindless Buffer
// code generation (P0 alignment proofs, base-word addressing, and per-BB
// descriptor/handle/metadata CSE).
//
// Usage:
//   benchmark_bindless_buffer_codegen <dx|vk>
//       [--case ALL|vs_terrain_patch,vs_terrain_divergent,cs_patch,cs_divergent,cs_byte_aligned16,cs_write_uint4]
//       [--vertices 20600004] [--threads 4194304]
//       [--warmup 5] [--iterations 21] [--inner-repeats 4]
//       [--json <out.json>] [--compare <before.json>]
//       [--stats-dir <dir>] [--artifact-dir <dir>] [--profile-scope]
//
// Design notes:
// - Uses an isolated in-memory BinaryIO so disk shader caches never mask
//   codegen changes between baseline and patched runs.
// - Forces native XIR codegen (`LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1` on vk,
//   `LUISA_DX_REQUIRE_NATIVE_XIR_DXIL=1` on dx).
// - Interleaves bindless and paired direct-buffer samples to cancel thermal /
//   clock drift and reports both absolute GPU timing and bindless-vs-direct
//   overhead.
// - Exception-free (`_HAS_EXCEPTIONS=0` compatible) and safe-mode compatible
//   (`luisa::span` on all buffer/image transfers).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <yyjson.h>

#include <luisa/backends/ext/debug_capture_ext.hpp>
#include <luisa/backends/ext/raster_ext.hpp>
#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/dsl/raster/raster_kernel.h>
#include <luisa/dsl/sugar.h>
#include <luisa/luisa-compute.h>
#include <luisa/runtime/bindless_array.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/byte_buffer.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/image.h>
#include <luisa/runtime/stream.h>

#include "memory_binary_io.h"

#if defined(LUISA_BENCHMARK_HAS_SHADER_ABI)
#include <raster_plan.h>
#endif

#if defined(LUISA_BENCHMARK_HAS_SPIRV_CODEGEN)
#include <spirv-tools/libspirv.hpp>
#include <spirv/unified1/spirv.hpp11>
#include "spirv_codegen/entry.h"
#include "spirv_codegen/raster.h"
#endif

#if defined(LUISA_BENCHMARK_HAS_DXIL_CODEGEN)
#include <dxil_builder/dxil_builder.h>
#include "dxil_codegen/entry.h"
#include "dxil_codegen/raster.h"
#include "dxil_codegen/target.h"
#endif

using namespace luisa;
using namespace luisa::compute;
using luisa::test::MemoryBinaryIO;

// Global-scope DSL structs for LUISA_STRUCT specialization.
struct TerrainBenchVertex {
    float4 pos_uv;
    uint4 offsets;// x = page elem base, y = direct flat base, z = bindless slot, w = vert index
};
static_assert(sizeof(TerrainBenchVertex) == 32u);
LUISA_STRUCT(TerrainBenchVertex, pos_uv, offsets) {};

struct TerrainBenchVarying {
    float4 position;
    uint hash;
    LUISA_RASTER_VARYING_INTERPOLATION(FLAT)
};
LUISA_STRUCT(TerrainBenchVarying, position, hash) {};

namespace {

constexpr uint32_t kNumSlots = 256u;
constexpr uint32_t kVsPageElems = 1024u;     // 16 KiB / page * 256 = 4 MiB L2-hot working set
constexpr uint32_t kVsChunkVerts = 98304u;   // 32768 triangles, divisible by 3 and 64
constexpr uint32_t kCsPageElems = 65536u;    // 1 MiB / page * 256 = 256 MiB streaming working set
constexpr uint32_t kCsBlockSize = 256u;

// ===========================================================================
// Environment & filesystem helpers
// ===========================================================================
void set_env_var(const char *name, const char *value) noexcept {
#ifdef _WIN32
    _putenv_s(name, value == nullptr ? "" : value);
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

[[nodiscard]] bool env_is_set(const char *name) noexcept {
    auto v = std::getenv(name);
    return v != nullptr && v[0] != '\0';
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

void ensure_dir(const std::string &path) noexcept {
    if (path.empty()) { return; }
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path{path}, ec);
}

[[nodiscard]] std::string stats_path_for(const std::string &stats_dir,
                                         std::string_view backend,
                                         std::string_view case_name,
                                         std::string_view variant) noexcept {
    if (stats_dir.empty()) { return {}; }
    std::filesystem::path p{stats_dir};
    p /= std::string{backend} + "_" + std::string{case_name} + "_" + std::string{variant} + ".stats.json";
    return p.generic_string();
}

// ===========================================================================
// CLI Options
// ===========================================================================
struct Options {
    std::string backend;
    std::vector<std::string> cases;
    uint32_t vertices{20600004u};
    uint32_t threads{4194304u};
    uint32_t warmup{5u};
    uint32_t iterations{21u};
    uint32_t inner_repeats{4u};
    std::string json_path;
    std::string compare_path;
    std::string stats_dir;
    std::string artifact_dir;
    bool profile_scope{false};
};

constexpr std::array<const char *, 6u> kAllCases = {
    "vs_terrain_patch",
    "vs_terrain_divergent",
    "cs_patch",
    "cs_divergent",
    "cs_byte_aligned16",
    "cs_write_uint4",
};

void print_usage(const char *exe) noexcept {
    std::fprintf(
        stderr,
        "Usage: %s <dx|vk>\n"
        "    [--case ALL|vs_terrain_patch,vs_terrain_divergent,cs_patch,cs_divergent,cs_byte_aligned16,cs_write_uint4]\n"
        "    [--vertices 20600004] [--threads 4194304]\n"
        "    [--warmup 5] [--iterations 21] [--inner-repeats 4]\n"
        "    [--json <out.json>] [--compare <before.json>]\n"
        "    [--stats-dir <dir>] [--artifact-dir <dir>] [--profile-scope]\n",
        exe);
}

[[nodiscard]] bool parse_u32(const char *text, uint32_t &out) noexcept {
    if (text == nullptr || text[0] == '\0') { return false; }
    char *end = nullptr;
    auto val = std::strtoul(text, &end, 10);
    if (end == text || *end != '\0') { return false; }
    out = static_cast<uint32_t>(val);
    return true;
}

[[nodiscard]] bool parse_options(int argc, char **argv, Options &opt) noexcept {
    if (argc < 2 || argv[1] == nullptr) {
        print_usage(argc > 0 && argv[0] != nullptr ? argv[0] : "benchmark_bindless_buffer_codegen");
        return false;
    }
    opt.backend = argv[1];
    if (opt.backend != "dx" && opt.backend != "vk") {
        std::fprintf(stderr, "error: backend must be 'dx' or 'vk', got '%s'\n", opt.backend.c_str());
        print_usage(argv[0]);
        return false;
    }
    auto take = [&](int &i, const char *flag) noexcept -> const char * {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "error: %s requires a value\n", flag);
            return nullptr;
        }
        return argv[++i];
    };
    for (int i = 2; i < argc; ++i) {
        std::string_view arg{argv[i]};
        if (arg == "--case") {
            auto v = take(i, "--case");
            if (v == nullptr) { return false; }
            std::string_view sv{v};
            size_t pos = 0u;
            while (pos <= sv.size()) {
                auto comma = sv.find(',', pos);
                auto end = comma == std::string_view::npos ? sv.size() : comma;
                if (end > pos) {
                    opt.cases.emplace_back(sv.substr(pos, end - pos));
                }
                if (comma == std::string_view::npos) { break; }
                pos = comma + 1u;
            }
        } else if (arg == "--vertices") {
            auto v = take(i, "--vertices");
            if (v == nullptr || !parse_u32(v, opt.vertices) || opt.vertices < 3u) {
                std::fprintf(stderr, "error: invalid --vertices\n");
                return false;
            }
            opt.vertices = (opt.vertices / 3u) * 3u;
        } else if (arg == "--threads") {
            auto v = take(i, "--threads");
            if (v == nullptr || !parse_u32(v, opt.threads) || opt.threads == 0u) {
                std::fprintf(stderr, "error: invalid --threads\n");
                return false;
            }
        } else if (arg == "--warmup") {
            auto v = take(i, "--warmup");
            if (v == nullptr || !parse_u32(v, opt.warmup)) {
                std::fprintf(stderr, "error: invalid --warmup\n");
                return false;
            }
        } else if (arg == "--iterations") {
            auto v = take(i, "--iterations");
            if (v == nullptr || !parse_u32(v, opt.iterations) || opt.iterations == 0u) {
                std::fprintf(stderr, "error: invalid --iterations\n");
                return false;
            }
        } else if (arg == "--inner-repeats") {
            auto v = take(i, "--inner-repeats");
            if (v == nullptr || !parse_u32(v, opt.inner_repeats) || opt.inner_repeats == 0u) {
                std::fprintf(stderr, "error: invalid --inner-repeats\n");
                return false;
            }
        } else if (arg == "--json") {
            auto v = take(i, "--json");
            if (v == nullptr) { return false; }
            opt.json_path = v;
        } else if (arg == "--compare") {
            auto v = take(i, "--compare");
            if (v == nullptr) { return false; }
            opt.compare_path = v;
        } else if (arg == "--stats-dir") {
            auto v = take(i, "--stats-dir");
            if (v == nullptr) { return false; }
            opt.stats_dir = v;
        } else if (arg == "--artifact-dir") {
            auto v = take(i, "--artifact-dir");
            if (v == nullptr) { return false; }
            opt.artifact_dir = v;
        } else if (arg == "--profile-scope") {
            opt.profile_scope = true;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return false;
        } else {
            std::fprintf(stderr, "error: unknown option '%s'\n", argv[i]);
            print_usage(argv[0]);
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool case_selected(const Options &opt, std::string_view name) noexcept {
    if (opt.cases.empty()) { return true; }
    for (auto &&c : opt.cases) {
        if (c == "ALL" || c == "all" || c == name) { return true; }
    }
    return false;
}

// ===========================================================================
// Statistics
// ===========================================================================
struct TimingStats {
    double min_us{0.0};
    double p10_us{0.0};
    double median_us{0.0};
    double mean_us{0.0};
    double p90_us{0.0};
    double max_us{0.0};
    double throughput{0.0};
    uint32_t samples{0u};
};

[[nodiscard]] double percentile_sorted(const std::vector<double> &sorted, double q) noexcept {
    if (sorted.empty()) { return 0.0; }
    if (sorted.size() == 1u) { return sorted.front(); }
    auto pos = q * static_cast<double>(sorted.size() - 1u);
    auto lo = static_cast<size_t>(std::floor(pos));
    auto hi = std::min(lo + 1u, sorted.size() - 1u);
    auto t = pos - static_cast<double>(lo);
    return sorted[lo] * (1.0 - t) + sorted[hi] * t;
}

[[nodiscard]] TimingStats summarize_us(std::vector<double> samples_us,
                                       double throughput_numerator_units) noexcept {
    TimingStats s{};
    if (samples_us.empty()) { return s; }
    std::sort(samples_us.begin(), samples_us.end());
    s.samples = static_cast<uint32_t>(samples_us.size());
    s.min_us = samples_us.front();
    s.p10_us = percentile_sorted(samples_us, 0.10);
    s.median_us = percentile_sorted(samples_us, 0.50);
    s.p90_us = percentile_sorted(samples_us, 0.90);
    s.max_us = samples_us.back();
    s.mean_us = std::accumulate(samples_us.begin(), samples_us.end(), 0.0) /
                static_cast<double>(samples_us.size());
    if (s.median_us > 0.0 && throughput_numerator_units > 0.0) {
        // units / seconds = units / (median_us * 1e-6)
        s.throughput = throughput_numerator_units / (s.median_us * 1e-6);
    }
    return s;
}

// ===========================================================================
// Static IR Telemetry (SPIR-V and DXIL)
// ===========================================================================
struct SpirvStaticStats {
    bool available{false};
    bool valid{false};
    uint64_t total_words{0u};
    uint64_t total_insts{0u};
    uint64_t op_load{0u};
    uint64_t op_load_v4uint{0u};
    uint64_t op_load_v2uint{0u};
    uint64_t aligned_16_loads{0u};
    uint64_t aligned_ge4_loads{0u};
    uint64_t op_store{0u};
    uint64_t op_store_v4uint{0u};
    uint64_t op_store_v2uint{0u};
    uint64_t aligned_16_stores{0u};
    uint64_t aligned_ge4_stores{0u};
    uint64_t op_shift{0u};
    uint64_t op_shift_left{0u};
    uint64_t op_atomic_cmpxchg{0u};
    uint64_t bdmeta_loads{0u};
    uint64_t heap_access_chains{0u};
};

struct DxilStaticStats {
    bool available{false};
    bool valid{false};
    uint64_t total_inst_lines{0u};
    uint64_t raw_buffer_load_total{0u};
    uint64_t raw_buffer_load_align16{0u};
    uint64_t raw_buffer_load_align1{0u};
    uint64_t buffer_load_table{0u};
    uint64_t create_handle{0u};
};

#if defined(LUISA_BENCHMARK_HAS_SPIRV_CODEGEN)
[[nodiscard]] lc::spirv::SpirvTargetFeatures make_spirv_bench_features() noexcept {
    return lc::spirv::SpirvTargetFeatures::from_enabled_mask(
        lc::spirv::target_feature::known_mask,
        lc::spirv::raster_feature::kKnownMask);
}

[[nodiscard]] uint32_t spirv_memory_aligned_literal(const uint32_t *operands,
                                                    uint32_t word_count,
                                                    uint32_t mask_word_index) noexcept {
    if (word_count <= mask_word_index) { return 0u; }
    auto mask = operands[mask_word_index];
    if ((mask & static_cast<uint32_t>(spv::MemoryAccessMask::Aligned)) == 0u) {
        return 0u;
    }
    if (word_count <= mask_word_index + 1u) { return 0u; }
    return operands[mask_word_index + 1u];
}

[[nodiscard]] std::string decode_spirv_literal_string(const uint32_t *words,
                                                      uint32_t max_words) noexcept {
    std::string out;
    for (uint32_t w = 0u; w < max_words; ++w) {
        auto v = words[w];
        for (uint32_t b = 0u; b < 4u; ++b) {
            auto ch = static_cast<char>((v >> (b * 8u)) & 0xffu);
            if (ch == '\0') { return out; }
            out.push_back(ch);
        }
    }
    return out;
}

[[nodiscard]] SpirvStaticStats analyze_spirv_binary(const std::vector<uint32_t> &bin) noexcept {
    SpirvStaticStats s{};
    if (bin.size() < 5u) { return s; }
    s.available = true;
    s.total_words = bin.size();

    spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};
    s.valid = tools.Validate(bin.data(), bin.size());

    std::unordered_set<uint32_t> bdmeta_vars;
    std::unordered_set<uint32_t> bdmeta_ptrs;
    std::unordered_set<uint32_t> heap_vars;
    std::unordered_set<uint32_t> heap_ptrs;
    std::unordered_map<uint32_t, uint32_t> value_types;
    uint32_t u32_type = 0u;
    uint32_t v2u32_type = 0u;
    uint32_t v4u32_type = 0u;

    // Pass 1: discover variable names (`_bdmeta_*` and `bdls*` heap variables)
    // and integer vector types.
    for (size_t i = 5u; i < bin.size();) {
        auto inst = bin[i];
        auto op = static_cast<spv::Op>(inst & 0xffffu);
        auto wc = inst >> 16u;
        if (wc == 0u || i + wc > bin.size()) { break; }
        if (op == spv::Op::OpName && wc >= 3u) {
            auto target_id = bin[i + 1u];
            auto name = decode_spirv_literal_string(&bin[i + 2u], wc - 2u);
            if (name.starts_with("_bdmeta_") || name.find("bdmeta") != std::string::npos) {
                bdmeta_vars.insert(target_id);
            }
            if (name == "bdls" || name.starts_with("bdls_") ||
                name == "buffer_heap" || name.find("buffer_heap") != std::string::npos) {
                heap_vars.insert(target_id);
            }
        } else if (op == spv::Op::OpTypeInt && wc == 4u && bin[i + 2u] == 32u && bin[i + 3u] == 0u) {
            u32_type = bin[i + 1u];
        } else if (op == spv::Op::OpTypeVector && wc == 4u && bin[i + 2u] == u32_type) {
            if (bin[i + 3u] == 2u) {
                v2u32_type = bin[i + 1u];
            } else if (bin[i + 3u] == 4u) {
                v4u32_type = bin[i + 1u];
            }
        }
        i += wc;
    }

    // Track DescriptorSet >= 2 StorageBuffer variables so aliased companion heaps
    // (`bdls`, `bdls_u2`, `bdls_u4`) are always captured even if names are absent.
    std::unordered_set<uint32_t> set_ge2_vars;
    for (size_t i = 5u; i < bin.size();) {
        auto inst = bin[i];
        auto op = static_cast<spv::Op>(inst & 0xffffu);
        auto wc = inst >> 16u;
        if (wc == 0u || i + wc > bin.size()) { break; }
        if (op == spv::Op::OpDecorate && wc >= 4u &&
            static_cast<spv::Decoration>(bin[i + 2u]) == spv::Decoration::DescriptorSet &&
            bin[i + 3u] >= 2u) {
            set_ge2_vars.insert(bin[i + 1u]);
        }
        i += wc;
    }
    for (size_t i = 5u; i < bin.size();) {
        auto inst = bin[i];
        auto op = static_cast<spv::Op>(inst & 0xffffu);
        auto wc = inst >> 16u;
        if (wc == 0u || i + wc > bin.size()) { break; }
        if (op == spv::Op::OpVariable && wc >= 4u &&
            set_ge2_vars.contains(bin[i + 2u]) &&
            static_cast<spv::StorageClass>(bin[i + 3u]) == spv::StorageClass::StorageBuffer) {
            heap_vars.insert(bin[i + 2u]);
        }
        i += wc;
    }

    // Pass 2: count instructions & track access chains from `_bdmeta_*` and heap vars.
    for (size_t i = 5u; i < bin.size();) {
        auto inst = bin[i];
        auto op = static_cast<spv::Op>(inst & 0xffffu);
        auto wc = inst >> 16u;
        if (wc == 0u || i + wc > bin.size()) { break; }
        ++s.total_insts;
        const auto *ops = &bin[i];
        switch (op) {
            case spv::Op::OpAccessChain:
            case spv::Op::OpInBoundsAccessChain:
                if (wc >= 4u) {
                    auto res = ops[2];
                    auto base = ops[3];
                    value_types[res] = ops[1];
                    if (bdmeta_vars.contains(base) || bdmeta_ptrs.contains(base)) {
                        bdmeta_ptrs.insert(res);
                    }
                    if (heap_vars.contains(base)) {
                        ++s.heap_access_chains;
                        heap_ptrs.insert(res);
                    } else if (heap_ptrs.contains(base)) {
                        heap_ptrs.insert(res);
                    }
                }
                break;
            case spv::Op::OpLoad: {
                ++s.op_load;
                if (wc >= 4u) {
                    value_types[ops[2]] = ops[1];
                    if (bdmeta_ptrs.contains(ops[3])) {
                        ++s.bdmeta_loads;
                    }
                    if (heap_ptrs.contains(ops[3])) {
                        if (ops[1] == v4u32_type && v4u32_type != 0u) {
                            ++s.op_load_v4uint;
                        } else if (ops[1] == v2u32_type && v2u32_type != 0u) {
                            ++s.op_load_v2uint;
                        }
                    }
                }
                auto align = spirv_memory_aligned_literal(ops, wc, 4u);
                if (align >= 16u) { ++s.aligned_16_loads; }
                if (align >= 4u) { ++s.aligned_ge4_loads; }
                break;
            }
            case spv::Op::OpStore: {
                ++s.op_store;
                if (wc >= 3u && heap_ptrs.contains(ops[1])) {
                    auto it = value_types.find(ops[2]);
                    auto val_ty = it != value_types.end() ? it->second : 0u;
                    if (val_ty == v4u32_type && v4u32_type != 0u) {
                        ++s.op_store_v4uint;
                    } else if (val_ty == v2u32_type && v2u32_type != 0u) {
                        ++s.op_store_v2uint;
                    }
                }
                auto align = spirv_memory_aligned_literal(ops, wc, 3u);
                if (align >= 16u) { ++s.aligned_16_stores; }
                if (align >= 4u) { ++s.aligned_ge4_stores; }
                break;
            }
            case spv::Op::OpShiftLeftLogical:
                ++s.op_shift;
                ++s.op_shift_left;
                if (wc >= 3u) { value_types[ops[2]] = ops[1]; }
                break;
            case spv::Op::OpShiftRightLogical:
            case spv::Op::OpShiftRightArithmetic:
                ++s.op_shift;
                if (wc >= 3u) { value_types[ops[2]] = ops[1]; }
                break;
            case spv::Op::OpAtomicCompareExchange:
            case spv::Op::OpAtomicCompareExchangeWeak:
                ++s.op_atomic_cmpxchg;
                if (wc >= 3u) { value_types[ops[2]] = ops[1]; }
                break;
            default:
                if (wc >= 3u && op != spv::Op::OpDecorate && op != spv::Op::OpMemberDecorate &&
                    op != spv::Op::OpBranch && op != spv::Op::OpBranchConditional &&
                    op != spv::Op::OpSelectionMerge && op != spv::Op::OpLoopMerge &&
                    op != spv::Op::OpName && op != spv::Op::OpMemberName) {
                    value_types[ops[2]] = ops[1];
                }
                break;
        }
        i += wc;
    }
    return s;
}

[[nodiscard]] SpirvStaticStats inspect_spirv_compute(Function kernel) noexcept {
    ShaderOption opt{};
    opt.enable_cache = false;
    auto res = lc::spirv::SpirvCodegenEntry::compile_spirv(
        kernel, opt, make_spirv_bench_features(), false);
    return analyze_spirv_binary(res.spv_bin);
}

#if defined(LUISA_BENCHMARK_HAS_SHADER_ABI)
[[nodiscard]] SpirvStaticStats inspect_spirv_raster_vs(const MeshFormat &mesh,
                                                       Function vs,
                                                       Function ps) noexcept {
    auto plan = lc::raster::make_plan(mesh, vs, ps, {});
    if (!plan.diagnostic.empty()) { return {}; }
    ShaderOption opt{};
    opt.enable_cache = false;
    auto res = lc::spirv::SpirvCodegenEntry::compile_raster(
        plan, opt, make_spirv_bench_features());
    if (!res.succeeded()) { return {}; }
    return analyze_spirv_binary(res.vertex().spv_bin);
}
#endif
#endif// LUISA_BENCHMARK_HAS_SPIRV_CODEGEN

#if defined(LUISA_BENCHMARK_HAS_DXIL_CODEGEN)
[[nodiscard]] lc::dxil::DxilTarget make_dxil_bench_target() noexcept {
    auto sm = luisa::dxil::ShaderModel::cs(6u, 6u);
    return lc::dxil::DxilTarget{
        .max_shader_model = sm,
        .min_shader_model = sm,
        .enable_bindless = true,
    };
}

[[nodiscard]] DxilStaticStats analyze_dxil_container(luisa::span<const std::byte> bytes) noexcept {
    DxilStaticStats s{};
    if (bytes.empty()) { return s; }
    s.available = true;
    auto val = luisa::dxil::Builder::validate(bytes);
    s.valid = val.valid;
    auto dis = luisa::dxil::Builder::disassemble(bytes);
    if (!dis.succeeded) { return s; }
    std::string_view text{dis.text};
    bool in_function = false;
    size_t pos = 0u;
    while (pos < text.size()) {
        auto nl = text.find('\n', pos);
        auto end = nl == std::string_view::npos ? text.size() : nl;
        auto line = text.substr(pos, end - pos);
        if (!line.empty() && line.back() == '\r') { line.remove_suffix(1u); }
        pos = nl == std::string_view::npos ? text.size() : nl + 1u;

        if (line.starts_with("define ")) {
            in_function = true;
            continue;
        }
        if (in_function && line == "}") {
            in_function = false;
            continue;
        }
        if (!in_function) { continue; }
        // Indented instruction lines inside function bodies start with two spaces
        // and are not comments or labels.
        if (line.size() >= 2u && line[0] == ' ' && line[1] == ' ') {
            auto trimmed = line;
            while (!trimmed.empty() && trimmed.front() == ' ') { trimmed.remove_prefix(1u); }
            if (!trimmed.empty() && trimmed.front() != ';') {
                ++s.total_inst_lines;
            }
        }
        if (line.find("@dx.op.rawBufferLoad") != std::string_view::npos) {
            ++s.raw_buffer_load_total;
            if (line.find(", i32 16)") != std::string_view::npos) {
                ++s.raw_buffer_load_align16;
            } else if (line.find(", i32 1)") != std::string_view::npos) {
                ++s.raw_buffer_load_align1;
            }
        }
        if (line.find("@dx.op.bufferLoad") != std::string_view::npos) {
            ++s.buffer_load_table;
        }
        if (line.find("@dx.op.createHandle") != std::string_view::npos) {
            ++s.create_handle;
        }
    }
    return s;
}

[[nodiscard]] DxilStaticStats inspect_dxil_compute(Function kernel) noexcept {
    ShaderOption opt{};
    opt.enable_cache = false;
    auto res = lc::dxil::compile_dxil(kernel, opt, make_dxil_bench_target());
    if (!res.succeeded()) { return {}; }
    return analyze_dxil_container(luisa::span<const std::byte>{
        res.dxil_container.data(), res.dxil_container.size()});
}

#if defined(LUISA_BENCHMARK_HAS_SHADER_ABI)
[[nodiscard]] DxilStaticStats inspect_dxil_raster_vs(const MeshFormat &mesh,
                                                     Function vs,
                                                     Function ps) noexcept {
    auto plan = lc::raster::make_plan(mesh, vs, ps, {});
    if (!plan.diagnostic.empty()) { return {}; }
    ShaderOption opt{};
    opt.enable_cache = false;
    auto res = lc::dxil::compile_dxil_raster(plan, opt, make_dxil_bench_target());
    if (!res.succeeded()) { return {}; }
    return analyze_dxil_container(luisa::span<const std::byte>{
        res.vertex.dxil_container.data(), res.vertex.dxil_container.size()});
}
#endif
#endif// LUISA_BENCHMARK_HAS_DXIL_CODEGEN

// ===========================================================================
// Per-case Benchmark Result
// ===========================================================================
struct CaseReport {
    std::string name;
    std::string stage;          // "vs" or "cs"
    std::string throughput_unit;// "MVerts/s" or "GB/s"
    bool skipped{false};
    std::string skip_reason;
    bool verified{false};
    uint64_t workload_count{0u};
    uint32_t inner_repeats{1u};
    TimingStats bindless;
    TimingStats direct;
    double overhead_us{0.0};
    double ratio_to_direct{0.0};
    SpirvStaticStats spirv;
    DxilStaticStats dxil;
    std::string stats_path_bindless;
    std::string stats_path_direct;
};

// ===========================================================================
// Deterministic data generator (matches GPU init kernel identically)
// ===========================================================================
[[nodiscard]] inline uint4 cpu_page_elem(uint32_t slot, uint32_t idx) noexcept {
    uint32_t k0 = (slot * 2654435761u) ^ (idx * 2246822519u) ^ 0x13579bdfu;
    uint32_t k1 = k0 ^ (k0 >> 16u);
    uint32_t x = k1 * 0x7feb352du;
    uint32_t y = (k1 + 1u) * 0x846ca68bu;
    uint32_t z = (k1 + 2u) * 0x9e3779b1u;
    uint32_t w = (k1 + 3u) * 0x85ebca6bu;
    return make_uint4(x, y, z, w);
}

[[nodiscard]] inline uint32_t cpu_reduce4(uint4 a, uint4 b, uint4 c, uint4 d) noexcept {
    uint4 sum = make_uint4(
        (a.x ^ (b.x * 3u)) + (c.x ^ (d.x * 5u)),
        (a.y ^ (b.y * 3u)) + (c.y ^ (d.y * 5u)),
        (a.z ^ (b.z * 3u)) + (c.z ^ (d.z * 5u)),
        (a.w ^ (b.w * 3u)) + (c.w ^ (d.w * 5u)));
    return sum.x ^ (sum.y * 17u) ^ (sum.z * 31u) ^ (sum.w * 61u);
}

[[nodiscard]] inline UInt dsl_reduce4(Expr<uint4> a, Expr<uint4> b,
                                      Expr<uint4> c, Expr<uint4> d) noexcept {
    UInt4 sum = (a ^ (b * 3u)) + (c ^ (d * 5u));
    return sum.x ^ (sum.y * 17u) ^ (sum.z * 31u) ^ (sum.w * 61u);
}

// ===========================================================================
// Interleaved paired measurement helper
// ===========================================================================
template<typename RunBindless, typename RunDirect>
void measure_interleaved(Device &device, Stream &stream,
                         const Options &opt, const char *case_name,
                         double throughput_numerator,
                         RunBindless &&run_bindless,
                         RunDirect &&run_direct,
                         CaseReport &report) noexcept {
    // Warmup both paths.
    for (uint32_t w = 0u; w < opt.warmup; ++w) {
        run_bindless(opt.inner_repeats);
        run_direct(opt.inner_repeats);
    }
    stream << synchronize();

    std::vector<double> b_us;
    std::vector<double> d_us;
    b_us.reserve(opt.iterations);
    d_us.reserve(opt.iterations);

    auto sample_one = [&](auto &&fn) noexcept -> double {
        Clock clock;
        clock.tic();
        fn(opt.inner_repeats);
        stream << synchronize();
        double ms = clock.toc();
        return (ms * 1000.0) / static_cast<double>(opt.inner_repeats);
    };

    for (uint32_t it = 0u; it < opt.iterations; ++it) {
        if ((it & 1u) == 0u) {
            b_us.push_back(sample_one(run_bindless));
            d_us.push_back(sample_one(run_direct));
        } else {
            d_us.push_back(sample_one(run_direct));
            b_us.push_back(sample_one(run_bindless));
        }
    }

    if (opt.profile_scope) {
        if (auto *ext = device.extension<DebugCaptureExt>(); ext != nullptr) {
            DebugCaptureOption cap_opt{};
            auto scope = ext->create_scope(case_name, stream, cap_opt);
            ext->start_capture(scope);
            run_bindless(1u);
            stream << synchronize();
            ext->stop_capture();
        }
    }

    report.inner_repeats = opt.inner_repeats;
    report.bindless = summarize_us(std::move(b_us), throughput_numerator);
    report.direct = summarize_us(std::move(d_us), throughput_numerator);
    report.overhead_us = report.bindless.median_us - report.direct.median_us;
    report.ratio_to_direct = report.direct.median_us > 0.0 ?
                                 report.bindless.median_us / report.direct.median_us :
                                 0.0;
}

// ===========================================================================
// Terrain Vertex-Shader Benchmark (vs_terrain_patch / vs_terrain_divergent)
// ===========================================================================
void run_vs_terrain_case(Device &device, Stream &stream,
                         const Options &opt, bool divergent,
                         CaseReport &report) noexcept {
    report.name = divergent ? "vs_terrain_divergent" : "vs_terrain_patch";
    report.stage = "vs";
    report.throughput_unit = "MVerts/s";
    report.workload_count = opt.vertices;

    MeshFormat mesh;
    mesh.emplace_vertex_stream(std::array{
        VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F},
        VertexAttribute{VertexAttributeType::Normal, PixelFormat::RGBA32UInt}});

    // Build page buffers (256 x 1024 uint4 = 4 MiB total) + direct buffer.
    auto direct_buf = device.create_buffer<uint4>(static_cast<size_t>(kNumSlots) * kVsPageElems);
    luisa::vector<Buffer<uint4>> page_bufs;
    page_bufs.reserve(kNumSlots);
    auto bindless = device.create_bindless_array(kNumSlots);

    luisa::vector<uint4> all_pages(static_cast<size_t>(kNumSlots) * kVsPageElems);
    for (uint32_t s = 0u; s < kNumSlots; ++s) {
        for (uint32_t i = 0u; i < kVsPageElems; ++i) {
            all_pages[static_cast<size_t>(s) * kVsPageElems + i] = cpu_page_elem(s, i);
        }
    }
    stream << direct_buf.copy_from(luisa::span{all_pages});
    for (uint32_t s = 0u; s < kNumSlots; ++s) {
        page_bufs.emplace_back(device.create_buffer<uint4>(kVsPageElems));
        auto slice = luisa::span<const uint4>{
            all_pages.data() + static_cast<size_t>(s) * kVsPageElems, kVsPageElems};
        stream << page_bufs.back().copy_from(slice);
        bindless.emplace_on_update(s, page_bufs.back());
    }
    stream << bindless.update() << synchronize();

    // Build chunk vertex buffer (98304 vertices = 3.14 MiB) + sentinel value
    // guaranteed never to match any vertex hash in the chunk.
    const uint32_t chunk_verts = std::min(opt.vertices, kVsChunkVerts);
    luisa::vector<TerrainBenchVertex> bench_verts(chunk_verts);
    std::vector<uint32_t> chunk_hashes;
    chunk_hashes.reserve(chunk_verts);
    for (uint32_t i = 0u; i < chunk_verts; ++i) {
        uint32_t slot = divergent ? (i % kNumSlots) : ((i / 64u) % kNumSlots);
        uint32_t base = (i * 4u) % (kVsPageElems - 4u);
        TerrainBenchVertex v{};
        v.pos_uv = make_float4(-0.5f, -0.5f, 0.f, 1.f);
        v.offsets = make_uint4(base, slot * kVsPageElems + base, slot, i);
        bench_verts[i] = v;
        auto h = cpu_reduce4(
            all_pages[static_cast<size_t>(slot) * kVsPageElems + base],
            all_pages[static_cast<size_t>(slot) * kVsPageElems + base + 1u],
            all_pages[static_cast<size_t>(slot) * kVsPageElems + base + 2u],
            all_pages[static_cast<size_t>(slot) * kVsPageElems + base + 3u]);
        chunk_hashes.push_back(h);
    }
    std::sort(chunk_hashes.begin(), chunk_hashes.end());
    chunk_hashes.erase(std::unique(chunk_hashes.begin(), chunk_hashes.end()), chunk_hashes.end());
    uint32_t sentinel_mask = 0x9e3779b9u;
    while (std::binary_search(chunk_hashes.begin(), chunk_hashes.end(), sentinel_mask)) {
        sentinel_mask += 0x01010101u;
    }

    auto bench_vb = device.create_buffer<TerrainBenchVertex>(chunk_verts);
    stream << bench_vb.copy_from(luisa::span{bench_verts});

    // Build 16x16 verification vertex buffer: 1 quad (2 tris = 6 verts) per pixel,
    // covering all 256 slots (slot == py * 16 + px).
    constexpr uint32_t kRtSize = 16u;
    const bool is_vk = opt.backend == "vk";
    luisa::vector<TerrainBenchVertex> verify_verts;
    verify_verts.reserve(static_cast<size_t>(kNumSlots) * 6u);
    std::array<uint32_t, kNumSlots> expected_hashes{};
    for (uint32_t py = 0u; py < kRtSize; ++py) {
        for (uint32_t px = 0u; px < kRtSize; ++px) {
            uint32_t slot = py * kRtSize + px;
            uint32_t base = (slot * 13u) % (kVsPageElems - 4u);
            expected_hashes[slot] = cpu_reduce4(
                all_pages[static_cast<size_t>(slot) * kVsPageElems + base],
                all_pages[static_cast<size_t>(slot) * kVsPageElems + base + 1u],
                all_pages[static_cast<size_t>(slot) * kVsPageElems + base + 2u],
                all_pages[static_cast<size_t>(slot) * kVsPageElems + base + 3u]);
            float x0 = -1.f + 2.f * static_cast<float>(px) / static_cast<float>(kRtSize);
            float x1 = -1.f + 2.f * static_cast<float>(px + 1u) / static_cast<float>(kRtSize);
            float y0 = is_vk ? (-1.f + 2.f * static_cast<float>(py) / static_cast<float>(kRtSize))
                             : (1.f - 2.f * static_cast<float>(py) / static_cast<float>(kRtSize));
            float y1 = is_vk ? (-1.f + 2.f * static_cast<float>(py + 1u) / static_cast<float>(kRtSize))
                             : (1.f - 2.f * static_cast<float>(py + 1u) / static_cast<float>(kRtSize));
            auto make_v = [&](float x, float y) noexcept {
                TerrainBenchVertex v{};
                v.pos_uv = make_float4(x, y, 0.f, 1.f);
                v.offsets = make_uint4(base, slot * kVsPageElems + base, slot, slot);
                return v;
            };
            verify_verts.push_back(make_v(x0, y0));
            verify_verts.push_back(make_v(x1, y0));
            verify_verts.push_back(make_v(x0, y1));
            verify_verts.push_back(make_v(x1, y0));
            verify_verts.push_back(make_v(x1, y1));
            verify_verts.push_back(make_v(x0, y1));
        }
    }
    auto verify_vb = device.create_buffer<TerrainBenchVertex>(verify_verts.size());
    auto target = device.create_image<float>(PixelStorage::FLOAT4, kRtSize, kRtSize, 1u, false, true);
    stream << verify_vb.copy_from(luisa::span{verify_verts}) << synchronize();

    // Kernels: bindless VS + direct VS + shared PS.
    RasterStageKernel vs_bindless = [](Var<TerrainBenchVertex> v,
                                       BindlessVar pages,
                                       UInt sentinel,
                                       UInt visible_mode) noexcept {
        UInt slot = v.offsets.z;
        UInt base = v.offsets.x;
        auto buf = pages.buffer<uint4>(slot);
        auto a = buf.read(base);
        auto b = buf.read(base + 1u);
        auto c = buf.read(base + 2u);
        auto d = buf.read(base + 3u);
        UInt h = dsl_reduce4(a, b, c, d);
        Bool keep = (visible_mode != 0u) | (h == sentinel);
        Var<TerrainBenchVarying> o;
        o.position = ite(keep, make_float4(v.pos_uv.xy(), 0.5f, 1.f), make_float4(2.f, 2.f, 2.f, 1.f));
        o.hash = h;
        return o;
    };
    RasterStageKernel vs_direct = [](Var<TerrainBenchVertex> v,
                                     BufferUInt4 direct_pages,
                                     UInt sentinel,
                                     UInt visible_mode) noexcept {
        UInt base = v.offsets.y;
        auto a = direct_pages.read(base);
        auto b = direct_pages.read(base + 1u);
        auto c = direct_pages.read(base + 2u);
        auto d = direct_pages.read(base + 3u);
        UInt h = dsl_reduce4(a, b, c, d);
        Bool keep = (visible_mode != 0u) | (h == sentinel);
        Var<TerrainBenchVarying> o;
        o.position = ite(keep, make_float4(v.pos_uv.xy(), 0.5f, 1.f), make_float4(2.f, 2.f, 2.f, 1.f));
        o.hash = h;
        return o;
    };
    RasterStageKernel ps = [](Var<TerrainBenchVarying> v) noexcept {
        UInt h = v.hash;
        return make_float4(
            cast<float>(h & 0xffu) * (1.f / 255.f),
            cast<float>((h >> 8u) & 0xffu) * (1.f / 255.f),
            cast<float>((h >> 16u) & 0xffu) * (1.f / 255.f),
            cast<float>((h >> 24u) & 0xffu) * (1.f / 255.f));
    };

    RasterKernel<decltype(vs_bindless), decltype(ps)> kernel_bindless{vs_bindless, ps};
    RasterKernel<decltype(vs_direct), decltype(ps)> kernel_direct{vs_direct, ps};

    // Static IR inspection of the bindless VS.
#if defined(LUISA_BENCHMARK_HAS_SHADER_ABI)
    if (opt.backend == "vk") {
#if defined(LUISA_BENCHMARK_HAS_SPIRV_CODEGEN)
        report.spirv = inspect_spirv_raster_vs(mesh, kernel_bindless.vert(), kernel_bindless.pixel());
#endif
    } else {
#if defined(LUISA_BENCHMARK_HAS_DXIL_CODEGEN)
        report.dxil = inspect_dxil_raster_vs(mesh, kernel_bindless.vert(), kernel_bindless.pixel());
#endif
    }
#endif

    ShaderOption opt_b{};
    opt_b.enable_cache = false;
    opt_b.name = luisa::string{("bench_" + report.name + "_bindless").c_str()};
    report.stats_path_bindless = stats_path_for(opt.stats_dir, opt.backend, report.name, "bindless");
    if (!report.stats_path_bindless.empty()) {
        opt_b.stats_file_path = luisa::string{report.stats_path_bindless.c_str()};
    }
    ShaderOption opt_d{};
    opt_d.enable_cache = false;
    opt_d.name = luisa::string{("bench_" + report.name + "_direct").c_str()};
    report.stats_path_direct = stats_path_for(opt.stats_dir, opt.backend, report.name, "direct");
    if (!report.stats_path_direct.empty()) {
        opt_d.stats_file_path = luisa::string{report.stats_path_direct.c_str()};
    }

    auto shader_bindless = device.compile(kernel_bindless, mesh, opt_b);
    auto shader_direct = device.compile(kernel_direct, mesh, opt_d);
    LUISA_ASSERT(static_cast<bool>(shader_bindless) && static_cast<bool>(shader_direct),
                 "Failed to compile raster shaders for {}.", report.name);

    RasterState state{};
    state.cull_mode = CullMode::None;
    Viewport vp{0u, 0u, kRtSize, kRtSize};
    auto *raster_ext = device.extension<RasterExt>();
    LUISA_ASSERT(raster_ext != nullptr, "RasterExt is required for VS benchmark.");

    // Visible verification pass for both bindless and direct VS across all 256 slots.
    auto verify_one = [&](const char *label, bool use_bindless) noexcept -> bool {
        luisa::vector<RasterMesh> scene;
        std::array<VertexBufferView, 1u> views{VertexBufferView{verify_vb}};
        scene.emplace_back(views, static_cast<uint32_t>(verify_verts.size()), 1u, 0u);
        auto list = CommandList::create(4u);
        list << raster_ext->clear_render_target(target.view(), make_float4(0.f));
        if (use_bindless) {
            list << shader_bindless(bindless, sentinel_mask, 1u)
                        .draw(std::move(scene), mesh, vp, state, nullptr, target);
        } else {
            list << shader_direct(direct_buf, sentinel_mask, 1u)
                        .draw(std::move(scene), mesh, vp, state, nullptr, target);
        }
        luisa::vector<float4> pixels(kNumSlots);
        stream << list.commit()
               << target.copy_to(luisa::span{pixels})
               << synchronize();
        for (uint32_t s = 0u; s < kNumSlots; ++s) {
            uint32_t h = expected_hashes[s];
            float4 exp = make_float4(
                static_cast<float>(h & 0xffu) / 255.f,
                static_cast<float>((h >> 8u) & 0xffu) / 255.f,
                static_cast<float>((h >> 16u) & 0xffu) / 255.f,
                static_cast<float>((h >> 24u) & 0xffu) / 255.f);
            float4 got = pixels[s];
            if (!all(abs(got - exp) < 1e-3f)) {
                LUISA_WARNING("{} ({}) verification mismatch at slot {}: got ({},{},{},{}), expected ({},{},{},{})",
                              report.name, label, s, got.x, got.y, got.z, got.w,
                              exp.x, exp.y, exp.z, exp.w);
                return false;
            }
        }
        return true;
    };
    report.verified = verify_one("bindless", true) && verify_one("direct", false);
    LUISA_ASSERT(report.verified, "Verification failed for {}.", report.name);

    // Measurement pass: exact `opt.vertices` VS invocations, 100% clipped after VS.
    const uint32_t full_instances = opt.vertices / chunk_verts;
    const uint32_t rem_verts = opt.vertices % chunk_verts;
    std::array<VertexBufferView, 1u> bench_views{VertexBufferView{bench_vb}};

    auto make_scene = [&]() noexcept {
        luisa::vector<RasterMesh> scene;
        scene.reserve(rem_verts > 0u ? 2u : 1u);
        if (full_instances > 0u) {
            scene.emplace_back(bench_views, chunk_verts, full_instances, 0u);
        }
        if (rem_verts > 0u) {
            scene.emplace_back(bench_views, rem_verts, 1u, 1u);
        }
        return scene;
    };

    auto run_bindless = [&](uint32_t repeats) noexcept {
        auto list = CommandList::create(repeats + 2u);
        for (uint32_t r = 0u; r < repeats; ++r) {
            list << shader_bindless(bindless, sentinel_mask, 0u)
                        .draw(make_scene(), mesh, vp, state, nullptr, target);
        }
        stream << list.commit();
    };
    auto run_direct = [&](uint32_t repeats) noexcept {
        auto list = CommandList::create(repeats + 2u);
        for (uint32_t r = 0u; r < repeats; ++r) {
            list << shader_direct(direct_buf, sentinel_mask, 0u)
                        .draw(make_scene(), mesh, vp, state, nullptr, target);
        }
        stream << list.commit();
    };

    double mverts = static_cast<double>(opt.vertices) * 1e-6;
    measure_interleaved(device, stream, opt, report.name.c_str(), mverts,
                        run_bindless, run_direct, report);
}

// ===========================================================================
// Shared GPU page initializer for Compute workloads (256 MiB total)
// ===========================================================================
struct ComputePagePool {
    Buffer<uint4> direct_buf;
    luisa::vector<Buffer<uint4>> page_bufs;
    BindlessArray bindless;

    void init(Device &device, Stream &stream) noexcept {
        const size_t total_elems = static_cast<size_t>(kNumSlots) * kCsPageElems;
        direct_buf = device.create_buffer<uint4>(total_elems);
        page_bufs.reserve(kNumSlots);
        bindless = device.create_bindless_array(kNumSlots);

        Kernel2D fill_kernel = [&](BufferUInt4 dst) noexcept {
            set_block_size(kCsBlockSize, 1u);
            UInt idx = dispatch_id().x;
            UInt slot = dispatch_id().y;
            UInt gid = slot * kCsPageElems + idx;
            UInt k0 = (slot * 2654435761u) ^ (idx * 2246822519u) ^ 0x13579bdfu;
            UInt k1 = k0 ^ (k0 >> 16u);
            UInt4 val = make_uint4(
                k1 * 0x7feb352du,
                (k1 + 1u) * 0x846ca68bu,
                (k1 + 2u) * 0x9e3779b1u,
                (k1 + 3u) * 0x85ebca6bu);
            dst.write(gid, val);
        };
        ShaderOption init_opt{};
        init_opt.enable_cache = false;
        auto fill_shader = device.compile(fill_kernel, init_opt);
        stream << fill_shader(direct_buf).dispatch(kCsPageElems, kNumSlots);
        for (uint32_t s = 0u; s < kNumSlots; ++s) {
            page_bufs.emplace_back(device.create_buffer<uint4>(kCsPageElems));
            stream << page_bufs.back().copy_from(
                direct_buf.view(static_cast<size_t>(s) * kCsPageElems, kCsPageElems));
            bindless.emplace_on_update(s, page_bufs.back());
        }
        stream << bindless.update() << synchronize();
    }
};

[[nodiscard]] inline std::pair<uint32_t, uint32_t>
cs_slot_and_base(uint32_t tid, bool divergent) noexcept {
    if (divergent) {
        uint32_t slot = tid & (kNumSlots - 1u);
        uint32_t base = ((tid >> 8u) * 4u) & (kCsPageElems - 4u);
        return {slot, base};
    }
    uint32_t patch = tid >> 6u;
    uint32_t slot = patch & (kNumSlots - 1u);
    uint32_t page_patch = patch >> 8u;
    uint32_t lane = tid & 63u;
    uint32_t base = (((page_patch << 6u) | lane) * 4u) & (kCsPageElems - 4u);
    return {slot, base};
}

// ===========================================================================
// Compute Read Benchmarks: cs_patch / cs_divergent / cs_byte_aligned16
// ===========================================================================
void run_cs_read_case(Device &device, Stream &stream,
                      ComputePagePool &pool,
                      const Options &opt,
                      bool divergent, bool byte_aligned16,
                      CaseReport &report) noexcept {
    report.name = byte_aligned16 ? "cs_byte_aligned16"
                                 : (divergent ? "cs_divergent" : "cs_patch");
    report.stage = "cs";
    report.throughput_unit = "GB/s";
    report.workload_count = opt.threads;

    const uint32_t threads = opt.threads;
    auto out_bindless = device.create_buffer<uint32_t>(threads);
    auto out_direct = device.create_buffer<uint32_t>(threads);

    auto compute_slot_base = [divergent](Expr<uint> tid) noexcept -> std::pair<UInt, UInt> {
        if (divergent) {
            UInt slot = tid & (kNumSlots - 1u);
            UInt base = ((tid >> 8u) * 4u) & (kCsPageElems - 4u);
            return {slot, base};
        }
        UInt patch = tid >> 6u;
        UInt slot = patch & (kNumSlots - 1u);
        UInt page_patch = patch >> 8u;
        UInt lane = tid & 63u;
        UInt base = (((page_patch << 6u) | lane) * 4u) & (kCsPageElems - 4u);
        return {slot, base};
    };

    // Total payload moved per dispatch: 4 * 16B reads + 4B write = 68B/thread (report 64B read payload GB/s).
    const double gigabytes = static_cast<double>(threads) * 64.0 * 1e-9;

    if (byte_aligned16) {
        const size_t total_bytes = static_cast<size_t>(kNumSlots) * kCsPageElems * sizeof(uint4);
        auto direct_bytes = device.create_byte_buffer(total_bytes);
        stream << direct_bytes.copy_from(pool.direct_buf) << synchronize();

        Kernel1D k_bindless = [&](BindlessVar pages, BufferUInt out) noexcept {
            set_block_size(kCsBlockSize);
            UInt tid = dispatch_id().x;
            auto [slot, base] = compute_slot_base(tid);
            auto bb = pages.byte_buffer(slot);
            auto a = bb.read<uint4>(base * 16u);
            auto b = bb.read<uint4>((base + 1u) * 16u);
            auto c = bb.read<uint4>((base + 2u) * 16u);
            auto d = bb.read<uint4>((base + 3u) * 16u);
            out.write(tid, dsl_reduce4(a, b, c, d));
        };
        Kernel1D k_direct = [&](ByteBufferVar direct_bb, BufferUInt out) noexcept {
            set_block_size(kCsBlockSize);
            UInt tid = dispatch_id().x;
            auto [slot, base] = compute_slot_base(tid);
            UInt flat = slot * kCsPageElems + base;
            auto a = direct_bb.read<uint4>(flat * 16u);
            auto b = direct_bb.read<uint4>((flat + 1u) * 16u);
            auto c = direct_bb.read<uint4>((flat + 2u) * 16u);
            auto d = direct_bb.read<uint4>((flat + 3u) * 16u);
            out.write(tid, dsl_reduce4(a, b, c, d));
        };

        if (opt.backend == "vk") {
#if defined(LUISA_BENCHMARK_HAS_SPIRV_CODEGEN)
            report.spirv = inspect_spirv_compute(k_bindless.function()->function());
#endif
        } else {
#if defined(LUISA_BENCHMARK_HAS_DXIL_CODEGEN)
            report.dxil = inspect_dxil_compute(k_bindless.function()->function());
#endif
        }

        ShaderOption opt_b{};
        opt_b.enable_cache = false;
        opt_b.name = luisa::string{("bench_" + report.name + "_bindless").c_str()};
        report.stats_path_bindless = stats_path_for(opt.stats_dir, opt.backend, report.name, "bindless");
        if (!report.stats_path_bindless.empty()) {
            opt_b.stats_file_path = luisa::string{report.stats_path_bindless.c_str()};
        }
        ShaderOption opt_d{};
        opt_d.enable_cache = false;
        opt_d.name = luisa::string{("bench_" + report.name + "_direct").c_str()};
        report.stats_path_direct = stats_path_for(opt.stats_dir, opt.backend, report.name, "direct");
        if (!report.stats_path_direct.empty()) {
            opt_d.stats_file_path = luisa::string{report.stats_path_direct.c_str()};
        }

        auto sh_b = device.compile(k_bindless, opt_b);
        auto sh_d = device.compile(k_direct, opt_d);

        // Verify exact match against CPU oracle.
        stream << sh_b(pool.bindless, out_bindless).dispatch(threads)
               << sh_d(direct_bytes, out_direct).dispatch(threads)
               << synchronize();
        luisa::vector<uint32_t> hb(threads);
        luisa::vector<uint32_t> hd(threads);
        stream << out_bindless.copy_to(luisa::span{hb})
               << out_direct.copy_to(luisa::span{hd})
               << synchronize();
        bool ok = true;
        uint32_t step = std::max(1u, threads / 4096u);
        for (uint32_t t = 0u; t < threads; t += step) {
            auto [s, base] = cs_slot_and_base(t, divergent);
            uint32_t exp = cpu_reduce4(
                cpu_page_elem(s, base), cpu_page_elem(s, base + 1u),
                cpu_page_elem(s, base + 2u), cpu_page_elem(s, base + 3u));
            if (hb[t] != exp || hd[t] != exp) {
                LUISA_WARNING("{} mismatch at tid={}: bindless=0x{:08x} direct=0x{:08x} exp=0x{:08x}",
                              report.name, t, hb[t], hd[t], exp);
                ok = false;
                break;
            }
        }
        report.verified = ok;
        LUISA_ASSERT(report.verified, "Verification failed for {}.", report.name);

        auto run_b = [&](uint32_t repeats) noexcept {
            auto list = CommandList::create(repeats);
            for (uint32_t r = 0u; r < repeats; ++r) {
                list << sh_b(pool.bindless, out_bindless).dispatch(threads);
            }
            stream << list.commit();
        };
        auto run_d = [&](uint32_t repeats) noexcept {
            auto list = CommandList::create(repeats);
            for (uint32_t r = 0u; r < repeats; ++r) {
                list << sh_d(direct_bytes, out_direct).dispatch(threads);
            }
            stream << list.commit();
        };
        measure_interleaved(device, stream, opt, report.name.c_str(), gigabytes,
                            run_b, run_d, report);
        return;
    }

    // Typed Buffer<uint4> bindless vs direct Buffer<uint4>.
    Kernel1D k_bindless = [&](BindlessVar pages, BufferUInt out) noexcept {
        set_block_size(kCsBlockSize);
        UInt tid = dispatch_id().x;
        auto [slot, base] = compute_slot_base(tid);
        auto buf = pages.buffer<uint4>(slot);
        auto a = buf.read(base);
        auto b = buf.read(base + 1u);
        auto c = buf.read(base + 2u);
        auto d = buf.read(base + 3u);
        out.write(tid, dsl_reduce4(a, b, c, d));
    };
    Kernel1D k_direct = [&](BufferUInt4 direct_buf, BufferUInt out) noexcept {
        set_block_size(kCsBlockSize);
        UInt tid = dispatch_id().x;
        auto [slot, base] = compute_slot_base(tid);
        UInt flat = slot * kCsPageElems + base;
        auto a = direct_buf.read(flat);
        auto b = direct_buf.read(flat + 1u);
        auto c = direct_buf.read(flat + 2u);
        auto d = direct_buf.read(flat + 3u);
        out.write(tid, dsl_reduce4(a, b, c, d));
    };

    if (opt.backend == "vk") {
#if defined(LUISA_BENCHMARK_HAS_SPIRV_CODEGEN)
        report.spirv = inspect_spirv_compute(k_bindless.function()->function());
#endif
    } else {
#if defined(LUISA_BENCHMARK_HAS_DXIL_CODEGEN)
        report.dxil = inspect_dxil_compute(k_bindless.function()->function());
#endif
    }

    ShaderOption opt_b{};
    opt_b.enable_cache = false;
    opt_b.name = luisa::string{("bench_" + report.name + "_bindless").c_str()};
    report.stats_path_bindless = stats_path_for(opt.stats_dir, opt.backend, report.name, "bindless");
    if (!report.stats_path_bindless.empty()) {
        opt_b.stats_file_path = luisa::string{report.stats_path_bindless.c_str()};
    }
    ShaderOption opt_d{};
    opt_d.enable_cache = false;
    opt_d.name = luisa::string{("bench_" + report.name + "_direct").c_str()};
    report.stats_path_direct = stats_path_for(opt.stats_dir, opt.backend, report.name, "direct");
    if (!report.stats_path_direct.empty()) {
        opt_d.stats_file_path = luisa::string{report.stats_path_direct.c_str()};
    }

    auto sh_b = device.compile(k_bindless, opt_b);
    auto sh_d = device.compile(k_direct, opt_d);

    stream << sh_b(pool.bindless, out_bindless).dispatch(threads)
           << sh_d(pool.direct_buf, out_direct).dispatch(threads)
           << synchronize();
    luisa::vector<uint32_t> hb(threads);
    luisa::vector<uint32_t> hd(threads);
    stream << out_bindless.copy_to(luisa::span{hb})
           << out_direct.copy_to(luisa::span{hd})
           << synchronize();
    bool ok = true;
    uint32_t step = std::max(1u, threads / 4096u);
    for (uint32_t t = 0u; t < threads; t += step) {
        auto [s, base] = cs_slot_and_base(t, divergent);
        uint32_t exp = cpu_reduce4(
            cpu_page_elem(s, base), cpu_page_elem(s, base + 1u),
            cpu_page_elem(s, base + 2u), cpu_page_elem(s, base + 3u));
        if (hb[t] != exp || hd[t] != exp) {
            LUISA_WARNING("{} mismatch at tid={}: bindless=0x{:08x} direct=0x{:08x} exp=0x{:08x}",
                          report.name, t, hb[t], hd[t], exp);
            ok = false;
            break;
        }
    }
    report.verified = ok;
    LUISA_ASSERT(report.verified, "Verification failed for {}.", report.name);

    auto run_b = [&](uint32_t repeats) noexcept {
        auto list = CommandList::create(repeats);
        for (uint32_t r = 0u; r < repeats; ++r) {
            list << sh_b(pool.bindless, out_bindless).dispatch(threads);
        }
        stream << list.commit();
    };
    auto run_d = [&](uint32_t repeats) noexcept {
        auto list = CommandList::create(repeats);
        for (uint32_t r = 0u; r < repeats; ++r) {
            list << sh_d(pool.direct_buf, out_direct).dispatch(threads);
        }
        stream << list.commit();
    };
    measure_interleaved(device, stream, opt, report.name.c_str(), gigabytes,
                        run_b, run_d, report);
}

// ===========================================================================
// Compute Write Benchmark: cs_write_uint4 (vk only; skipped on dx)
// ===========================================================================
void run_cs_write_case(Device &device, Stream &stream,
                       ComputePagePool &pool,
                       const Options &opt,
                       CaseReport &report) noexcept {
    report.name = "cs_write_uint4";
    report.stage = "cs";
    report.throughput_unit = "GB/s";

    if (opt.backend == "dx") {
        report.skipped = true;
        report.skip_reason = "dx backend rejects bindless buffer writes";
        return;
    }

    // Clamp to pool capacity so every thread writes 4 disjoint uint4s (race-free).
    const uint32_t max_disjoint_threads = kNumSlots * (kCsPageElems / 4u);
    const uint32_t threads = std::min(opt.threads, max_disjoint_threads);
    report.workload_count = threads;
    const double gigabytes = static_cast<double>(threads) * 64.0 * 1e-9;

    auto compute_slot_base = [](Expr<uint> tid) noexcept -> std::pair<UInt, UInt> {
        UInt patch = tid >> 6u;
        UInt slot = patch & (kNumSlots - 1u);
        UInt page_patch = patch >> 8u;
        UInt lane = tid & 63u;
        UInt base = (((page_patch << 6u) | lane) * 4u) & (kCsPageElems - 4u);
        return {slot, base};
    };

    Kernel1D k_bindless = [&](BindlessVar pages, UInt seed) noexcept {
        set_block_size(kCsBlockSize);
        UInt tid = dispatch_id().x;
        auto [slot, base] = compute_slot_base(tid);
        auto buf = pages.buffer<uint4>(slot);
        UInt v0 = tid ^ seed;
        UInt4 w0 = make_uint4(v0, v0 + 1u, v0 ^ 0x55aa55aau, v0 + 3u);
        UInt4 w1 = w0 + make_uint4(0x11111111u);
        UInt4 w2 = w0 ^ make_uint4(0x22222222u);
        UInt4 w3 = w0 + make_uint4(0x33333333u);
        buf.write(base, w0);
        buf.write(base + 1u, w1);
        buf.write(base + 2u, w2);
        buf.write(base + 3u, w3);
    };
    Kernel1D k_direct = [&](BufferUInt4 direct_buf, UInt seed) noexcept {
        set_block_size(kCsBlockSize);
        UInt tid = dispatch_id().x;
        auto [slot, base] = compute_slot_base(tid);
        UInt flat = slot * kCsPageElems + base;
        UInt v0 = tid ^ seed;
        UInt4 w0 = make_uint4(v0, v0 + 1u, v0 ^ 0x55aa55aau, v0 + 3u);
        UInt4 w1 = w0 + make_uint4(0x11111111u);
        UInt4 w2 = w0 ^ make_uint4(0x22222222u);
        UInt4 w3 = w0 + make_uint4(0x33333333u);
        direct_buf.write(flat, w0);
        direct_buf.write(flat + 1u, w1);
        direct_buf.write(flat + 2u, w2);
        direct_buf.write(flat + 3u, w3);
    };

#if defined(LUISA_BENCHMARK_HAS_SPIRV_CODEGEN)
    report.spirv = inspect_spirv_compute(k_bindless.function()->function());
#endif

    ShaderOption opt_b{};
    opt_b.enable_cache = false;
    opt_b.name = luisa::string{"bench_cs_write_uint4_bindless"};
    report.stats_path_bindless = stats_path_for(opt.stats_dir, opt.backend, report.name, "bindless");
    if (!report.stats_path_bindless.empty()) {
        opt_b.stats_file_path = luisa::string{report.stats_path_bindless.c_str()};
    }
    ShaderOption opt_d{};
    opt_d.enable_cache = false;
    opt_d.name = luisa::string{"bench_cs_write_uint4_direct"};
    report.stats_path_direct = stats_path_for(opt.stats_dir, opt.backend, report.name, "direct");
    if (!report.stats_path_direct.empty()) {
        opt_d.stats_file_path = luisa::string{report.stats_path_direct.c_str()};
    }

    auto sh_b = device.compile(k_bindless, opt_b);
    auto sh_d = device.compile(k_direct, opt_d);

    constexpr uint32_t kSeed = 0xabcdef01u;
    stream << sh_b(pool.bindless, kSeed).dispatch(threads)
           << sh_d(pool.direct_buf, kSeed).dispatch(threads)
           << synchronize();

    // Verify sampled pages match direct buffer bit-for-bit.
    bool ok = true;
    luisa::vector<uint4> page_host(kCsPageElems);
    luisa::vector<uint4> direct_host(kCsPageElems);
    for (uint32_t s = 0u; s < kNumSlots && ok; s += 17u) {
        stream << pool.page_bufs[s].copy_to(luisa::span{page_host})
               << pool.direct_buf.view(static_cast<size_t>(s) * kCsPageElems, kCsPageElems)
                      .copy_to(luisa::span{direct_host})
               << synchronize();
        for (uint32_t i = 0u; i < kCsPageElems; ++i) {
            if (any(page_host[i] != direct_host[i])) {
                LUISA_WARNING("cs_write_uint4 mismatch at slot {} elem {}", s, i);
                ok = false;
                break;
            }
        }
    }
    report.verified = ok;
    LUISA_ASSERT(report.verified, "Verification failed for cs_write_uint4.");

    auto run_b = [&](uint32_t repeats) noexcept {
        auto list = CommandList::create(repeats);
        for (uint32_t r = 0u; r < repeats; ++r) {
            list << sh_b(pool.bindless, kSeed + r).dispatch(threads);
        }
        stream << list.commit();
    };
    auto run_d = [&](uint32_t repeats) noexcept {
        auto list = CommandList::create(repeats);
        for (uint32_t r = 0u; r < repeats; ++r) {
            list << sh_d(pool.direct_buf, kSeed + r).dispatch(threads);
        }
        stream << list.commit();
    };
    measure_interleaved(device, stream, opt, report.name.c_str(), gigabytes,
                        run_b, run_d, report);
}

// ===========================================================================
// JSON Serialization & Comparison (`yyjson`)
// ===========================================================================
using MutDocPtr = std::unique_ptr<yyjson_mut_doc, decltype(&yyjson_mut_doc_free)>;
using DocPtr = std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)>;

void write_timing_json(yyjson_mut_doc *doc, yyjson_mut_val *obj,
                       const char *key, const TimingStats &t) noexcept {
    auto *sub = yyjson_mut_obj_add_obj(doc, obj, key);
    yyjson_mut_obj_add_real(doc, sub, "min_us", t.min_us);
    yyjson_mut_obj_add_real(doc, sub, "p10_us", t.p10_us);
    yyjson_mut_obj_add_real(doc, sub, "median_us", t.median_us);
    yyjson_mut_obj_add_real(doc, sub, "mean_us", t.mean_us);
    yyjson_mut_obj_add_real(doc, sub, "p90_us", t.p90_us);
    yyjson_mut_obj_add_real(doc, sub, "max_us", t.max_us);
    yyjson_mut_obj_add_real(doc, sub, "throughput", t.throughput);
    yyjson_mut_obj_add_uint(doc, sub, "samples", t.samples);
}

[[nodiscard]] bool write_report_json(const std::string &path,
                                     const Options &opt,
                                     const std::vector<CaseReport> &reports) noexcept {
    if (path.empty()) { return true; }
    std::filesystem::path p{path};
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    MutDocPtr doc{yyjson_mut_doc_new(nullptr), &yyjson_mut_doc_free};
    if (!doc) { return false; }
    auto *root = yyjson_mut_obj(doc.get());
    yyjson_mut_doc_set_root(doc.get(), root);

    yyjson_mut_obj_add_uint(doc.get(), root, "schema", 1u);
    yyjson_mut_obj_add_strcpy(doc.get(), root, "backend", opt.backend.c_str());
    auto ts = timestamp_utc();
    yyjson_mut_obj_add_strcpy(doc.get(), root, "timestamp_utc", ts.c_str());
    yyjson_mut_obj_add_uint(doc.get(), root, "vertices", opt.vertices);
    yyjson_mut_obj_add_uint(doc.get(), root, "threads", opt.threads);
    yyjson_mut_obj_add_uint(doc.get(), root, "warmup", opt.warmup);
    yyjson_mut_obj_add_uint(doc.get(), root, "iterations", opt.iterations);
    yyjson_mut_obj_add_uint(doc.get(), root, "inner_repeats", opt.inner_repeats);

    auto *arr = yyjson_mut_obj_add_arr(doc.get(), root, "cases");
    for (auto &&r : reports) {
        auto *item = yyjson_mut_arr_add_obj(doc.get(), arr);
        yyjson_mut_obj_add_strcpy(doc.get(), item, "name", r.name.c_str());
        yyjson_mut_obj_add_strcpy(doc.get(), item, "stage", r.stage.c_str());
        yyjson_mut_obj_add_strcpy(doc.get(), item, "throughput_unit", r.throughput_unit.c_str());
        yyjson_mut_obj_add_bool(doc.get(), item, "skipped", r.skipped);
        if (r.skipped) {
            yyjson_mut_obj_add_strcpy(doc.get(), item, "skip_reason", r.skip_reason.c_str());
            continue;
        }
        yyjson_mut_obj_add_bool(doc.get(), item, "verified", r.verified);
        yyjson_mut_obj_add_uint(doc.get(), item, "workload_count", r.workload_count);
        yyjson_mut_obj_add_uint(doc.get(), item, "inner_repeats", r.inner_repeats);
        write_timing_json(doc.get(), item, "bindless", r.bindless);
        write_timing_json(doc.get(), item, "direct", r.direct);
        yyjson_mut_obj_add_real(doc.get(), item, "overhead_us", r.overhead_us);
        yyjson_mut_obj_add_real(doc.get(), item, "ratio_to_direct", r.ratio_to_direct);
        if (!r.stats_path_bindless.empty()) {
            yyjson_mut_obj_add_strcpy(doc.get(), item, "stats_path_bindless", r.stats_path_bindless.c_str());
        }
        if (!r.stats_path_direct.empty()) {
            yyjson_mut_obj_add_strcpy(doc.get(), item, "stats_path_direct", r.stats_path_direct.c_str());
        }
        if (r.spirv.available) {
            auto *spv = yyjson_mut_obj_add_obj(doc.get(), item, "spirv");
            yyjson_mut_obj_add_bool(doc.get(), spv, "valid", r.spirv.valid);
            yyjson_mut_obj_add_uint(doc.get(), spv, "total_words", r.spirv.total_words);
            yyjson_mut_obj_add_uint(doc.get(), spv, "total_insts", r.spirv.total_insts);
            yyjson_mut_obj_add_uint(doc.get(), spv, "op_load", r.spirv.op_load);
            yyjson_mut_obj_add_uint(doc.get(), spv, "op_load_v4uint", r.spirv.op_load_v4uint);
            yyjson_mut_obj_add_uint(doc.get(), spv, "op_load_v2uint", r.spirv.op_load_v2uint);
            yyjson_mut_obj_add_uint(doc.get(), spv, "aligned_16_loads", r.spirv.aligned_16_loads);
            yyjson_mut_obj_add_uint(doc.get(), spv, "aligned_ge4_loads", r.spirv.aligned_ge4_loads);
            yyjson_mut_obj_add_uint(doc.get(), spv, "op_store", r.spirv.op_store);
            yyjson_mut_obj_add_uint(doc.get(), spv, "op_store_v4uint", r.spirv.op_store_v4uint);
            yyjson_mut_obj_add_uint(doc.get(), spv, "op_store_v2uint", r.spirv.op_store_v2uint);
            yyjson_mut_obj_add_uint(doc.get(), spv, "aligned_16_stores", r.spirv.aligned_16_stores);
            yyjson_mut_obj_add_uint(doc.get(), spv, "aligned_ge4_stores", r.spirv.aligned_ge4_stores);
            yyjson_mut_obj_add_uint(doc.get(), spv, "op_shift", r.spirv.op_shift);
            yyjson_mut_obj_add_uint(doc.get(), spv, "op_shift_left", r.spirv.op_shift_left);
            yyjson_mut_obj_add_uint(doc.get(), spv, "op_atomic_cmpxchg", r.spirv.op_atomic_cmpxchg);
            yyjson_mut_obj_add_uint(doc.get(), spv, "bdmeta_loads", r.spirv.bdmeta_loads);
            yyjson_mut_obj_add_uint(doc.get(), spv, "heap_access_chains", r.spirv.heap_access_chains);
        }
        if (r.dxil.available) {
            auto *dx = yyjson_mut_obj_add_obj(doc.get(), item, "dxil");
            yyjson_mut_obj_add_bool(doc.get(), dx, "valid", r.dxil.valid);
            yyjson_mut_obj_add_uint(doc.get(), dx, "total_inst_lines", r.dxil.total_inst_lines);
            yyjson_mut_obj_add_uint(doc.get(), dx, "raw_buffer_load_total", r.dxil.raw_buffer_load_total);
            yyjson_mut_obj_add_uint(doc.get(), dx, "raw_buffer_load_align16", r.dxil.raw_buffer_load_align16);
            yyjson_mut_obj_add_uint(doc.get(), dx, "raw_buffer_load_align1", r.dxil.raw_buffer_load_align1);
            yyjson_mut_obj_add_uint(doc.get(), dx, "buffer_load_table", r.dxil.buffer_load_table);
            yyjson_mut_obj_add_uint(doc.get(), dx, "create_handle", r.dxil.create_handle);
        }
    }

    yyjson_write_err err{};
    bool ok = yyjson_mut_write_file(
        path.c_str(), doc.get(),
        YYJSON_WRITE_PRETTY_TWO_SPACES | YYJSON_WRITE_NEWLINE_AT_END,
        nullptr, &err);
    if (!ok) {
        std::fprintf(stderr, "error: failed to write JSON '%s': %s\n",
                     path.c_str(), err.msg ? err.msg : "unknown");
    }
    return ok;
}

[[nodiscard]] bool load_baseline_json(const std::string &path,
                                      std::unordered_map<std::string, CaseReport> &out) noexcept {
    yyjson_read_err err{};
    DocPtr doc{yyjson_read_file(path.c_str(), 0u, nullptr, &err), &yyjson_doc_free};
    if (!doc) {
        std::fprintf(stderr, "error: failed to read baseline JSON '%s': %s\n",
                     path.c_str(), err.msg ? err.msg : "unknown");
        return false;
    }
    auto *root = yyjson_doc_get_root(doc.get());
    auto *cases = yyjson_obj_get(root, "cases");
    if (!yyjson_is_arr(cases)) {
        std::fprintf(stderr, "error: baseline JSON '%s' has no 'cases' array\n", path.c_str());
        return false;
    }
    auto read_timing = [](yyjson_val *obj) noexcept -> TimingStats {
        TimingStats t{};
        if (!yyjson_is_obj(obj)) { return t; }
        t.min_us = yyjson_get_num(yyjson_obj_get(obj, "min_us"));
        t.p10_us = yyjson_get_num(yyjson_obj_get(obj, "p10_us"));
        t.median_us = yyjson_get_num(yyjson_obj_get(obj, "median_us"));
        t.mean_us = yyjson_get_num(yyjson_obj_get(obj, "mean_us"));
        t.p90_us = yyjson_get_num(yyjson_obj_get(obj, "p90_us"));
        t.max_us = yyjson_get_num(yyjson_obj_get(obj, "max_us"));
        t.throughput = yyjson_get_num(yyjson_obj_get(obj, "throughput"));
        t.samples = static_cast<uint32_t>(yyjson_get_uint(yyjson_obj_get(obj, "samples")));
        return t;
    };
    size_t idx = 0u, max = 0u;
    yyjson_val *item = nullptr;
    yyjson_arr_foreach(cases, idx, max, item) {
        auto *name_val = yyjson_obj_get(item, "name");
        if (!yyjson_is_str(name_val)) { continue; }
        CaseReport r{};
        r.name = yyjson_get_str(name_val);
        if (auto *v = yyjson_obj_get(item, "stage"); yyjson_is_str(v)) { r.stage = yyjson_get_str(v); }
        if (auto *v = yyjson_obj_get(item, "throughput_unit"); yyjson_is_str(v)) { r.throughput_unit = yyjson_get_str(v); }
        r.skipped = yyjson_get_bool(yyjson_obj_get(item, "skipped"));
        if (!r.skipped) {
            r.verified = yyjson_get_bool(yyjson_obj_get(item, "verified"));
            r.bindless = read_timing(yyjson_obj_get(item, "bindless"));
            r.direct = read_timing(yyjson_obj_get(item, "direct"));
            r.overhead_us = yyjson_get_num(yyjson_obj_get(item, "overhead_us"));
            r.ratio_to_direct = yyjson_get_num(yyjson_obj_get(item, "ratio_to_direct"));
            if (auto *spv = yyjson_obj_get(item, "spirv"); yyjson_is_obj(spv)) {
                r.spirv.available = true;
                r.spirv.valid = yyjson_get_bool(yyjson_obj_get(spv, "valid"));
                r.spirv.total_words = yyjson_get_uint(yyjson_obj_get(spv, "total_words"));
                r.spirv.total_insts = yyjson_get_uint(yyjson_obj_get(spv, "total_insts"));
                r.spirv.op_load = yyjson_get_uint(yyjson_obj_get(spv, "op_load"));
                r.spirv.op_load_v4uint = yyjson_get_uint(yyjson_obj_get(spv, "op_load_v4uint"));
                r.spirv.op_load_v2uint = yyjson_get_uint(yyjson_obj_get(spv, "op_load_v2uint"));
                r.spirv.aligned_16_loads = yyjson_get_uint(yyjson_obj_get(spv, "aligned_16_loads"));
                r.spirv.aligned_ge4_loads = yyjson_get_uint(yyjson_obj_get(spv, "aligned_ge4_loads"));
                r.spirv.op_store = yyjson_get_uint(yyjson_obj_get(spv, "op_store"));
                r.spirv.op_store_v4uint = yyjson_get_uint(yyjson_obj_get(spv, "op_store_v4uint"));
                r.spirv.op_store_v2uint = yyjson_get_uint(yyjson_obj_get(spv, "op_store_v2uint"));
                r.spirv.aligned_16_stores = yyjson_get_uint(yyjson_obj_get(spv, "aligned_16_stores"));
                r.spirv.aligned_ge4_stores = yyjson_get_uint(yyjson_obj_get(spv, "aligned_ge4_stores"));
                r.spirv.op_shift = yyjson_get_uint(yyjson_obj_get(spv, "op_shift"));
                r.spirv.op_shift_left = yyjson_get_uint(yyjson_obj_get(spv, "op_shift_left"));
                r.spirv.op_atomic_cmpxchg = yyjson_get_uint(yyjson_obj_get(spv, "op_atomic_cmpxchg"));
                r.spirv.bdmeta_loads = yyjson_get_uint(yyjson_obj_get(spv, "bdmeta_loads"));
                r.spirv.heap_access_chains = yyjson_get_uint(yyjson_obj_get(spv, "heap_access_chains"));
            }
            if (auto *dx = yyjson_obj_get(item, "dxil"); yyjson_is_obj(dx)) {
                r.dxil.available = true;
                r.dxil.valid = yyjson_get_bool(yyjson_obj_get(dx, "valid"));
                r.dxil.total_inst_lines = yyjson_get_uint(yyjson_obj_get(dx, "total_inst_lines"));
                r.dxil.raw_buffer_load_total = yyjson_get_uint(yyjson_obj_get(dx, "raw_buffer_load_total"));
                r.dxil.raw_buffer_load_align16 = yyjson_get_uint(yyjson_obj_get(dx, "raw_buffer_load_align16"));
                r.dxil.raw_buffer_load_align1 = yyjson_get_uint(yyjson_obj_get(dx, "raw_buffer_load_align1"));
                r.dxil.buffer_load_table = yyjson_get_uint(yyjson_obj_get(dx, "buffer_load_table"));
                r.dxil.create_handle = yyjson_get_uint(yyjson_obj_get(dx, "create_handle"));
            }
        }
        out.emplace(r.name, std::move(r));
    }
    return true;
}

void print_summary_table(const Options &opt, const std::vector<CaseReport> &reports) noexcept {
    std::printf("\n=== Bindless Buffer Codegen Benchmark (%s) ===\n", opt.backend.c_str());
    std::printf("vertices=%u  threads=%u  warmup=%u  iterations=%u  inner_repeats=%u\n\n",
                opt.vertices, opt.threads, opt.warmup, opt.iterations, opt.inner_repeats);
    std::printf("%-22s | %10s %17s %10s | %10s | %10s %7s | %s\n",
                "Case", "Bdls(us)", "[p10..p90](us)", "Thru",
                "Dir(us)", "Delta(us)", "B/D", "Static IR Summary");
    std::printf("-----------------------+----------------------------------------+------------+--------------------+---------------------------------------------\n");
    for (auto &&r : reports) {
        if (r.skipped) {
            std::printf("%-22s | SKIPPED (%s)\n", r.name.c_str(), r.skip_reason.c_str());
            continue;
        }
        char ir_buf[256]{};
        if (r.spirv.available) {
            std::snprintf(ir_buf, sizeof(ir_buf),
                          "words=%llu inst=%llu ld=%llu(v4=%llu,a16=%llu) st=%llu(v4=%llu,a16=%llu) sh=%llu cas=%llu meta=%llu heap=%llu",
                          static_cast<unsigned long long>(r.spirv.total_words),
                          static_cast<unsigned long long>(r.spirv.total_insts),
                          static_cast<unsigned long long>(r.spirv.op_load),
                          static_cast<unsigned long long>(r.spirv.op_load_v4uint),
                          static_cast<unsigned long long>(r.spirv.aligned_16_loads),
                          static_cast<unsigned long long>(r.spirv.op_store),
                          static_cast<unsigned long long>(r.spirv.op_store_v4uint),
                          static_cast<unsigned long long>(r.spirv.aligned_16_stores),
                          static_cast<unsigned long long>(r.spirv.op_shift),
                          static_cast<unsigned long long>(r.spirv.op_atomic_cmpxchg),
                          static_cast<unsigned long long>(r.spirv.bdmeta_loads),
                          static_cast<unsigned long long>(r.spirv.heap_access_chains));
        } else if (r.dxil.available) {
            std::snprintf(ir_buf, sizeof(ir_buf),
                          "insts=%llu rawLd=%llu(a16=%llu,a1=%llu) tblLd=%llu createHdl=%llu",
                          static_cast<unsigned long long>(r.dxil.total_inst_lines),
                          static_cast<unsigned long long>(r.dxil.raw_buffer_load_total),
                          static_cast<unsigned long long>(r.dxil.raw_buffer_load_align16),
                          static_cast<unsigned long long>(r.dxil.raw_buffer_load_align1),
                          static_cast<unsigned long long>(r.dxil.buffer_load_table),
                          static_cast<unsigned long long>(r.dxil.create_handle));
        } else {
            std::snprintf(ir_buf, sizeof(ir_buf), "n/a");
        }
        char range_buf[64]{};
        std::snprintf(range_buf, sizeof(range_buf), "[%.1f..%.1f]", r.bindless.p10_us, r.bindless.p90_us);
        char thru_buf[32]{};
        std::snprintf(thru_buf, sizeof(thru_buf), "%.1f %s", r.bindless.throughput, r.throughput_unit.c_str());
        std::printf("%-22s | %10.1f %17s %10s | %10.1f | %+10.1f %6.2fx | %s\n",
                    r.name.c_str(),
                    r.bindless.median_us, range_buf, thru_buf,
                    r.direct.median_us, r.overhead_us, r.ratio_to_direct,
                    ir_buf);
    }
    std::fflush(stdout);
}

void print_comparison_table(const Options &opt,
                            const std::vector<CaseReport> &after_reports,
                            const std::unordered_map<std::string, CaseReport> &before_map) noexcept {
    std::printf("\n=== Before -> After Comparison (%s vs %s) ===\n",
                opt.backend.c_str(), opt.compare_path.c_str());
    std::printf("%-22s | %11s -> %11s | %8s | %16s -> %16s | %s\n",
                "Case", "Before(us)", "After(us)", "Speedup",
                "Before B/D(Δus)", "After B/D(Δus)", "Static IR Before -> After");
    std::printf("-----------------------+----------------------------+----------+------------------------------------+-------------------------------------------\n");
    for (auto &&a : after_reports) {
        if (a.skipped) {
            std::printf("%-22s | SKIPPED (%s)\n", a.name.c_str(), a.skip_reason.c_str());
            continue;
        }
        auto it = before_map.find(a.name);
        if (it == before_map.end() || it->second.skipped) {
            std::printf("%-22s | (no baseline entry)\n", a.name.c_str());
            continue;
        }
        const auto &b = it->second;
        double speedup = (a.bindless.median_us > 0.0) ? (b.bindless.median_us / a.bindless.median_us) : 0.0;
        char b_ov[32]{}, a_ov[32]{};
        std::snprintf(b_ov, sizeof(b_ov), "%.2fx (%+.0f)", b.ratio_to_direct, b.overhead_us);
        std::snprintf(a_ov, sizeof(a_ov), "%.2fx (%+.0f)", a.ratio_to_direct, a.overhead_us);
        char ir_diff[256]{};
        if (a.spirv.available && b.spirv.available) {
            std::snprintf(ir_diff, sizeof(ir_diff),
                          "w:%llu->%llu inst:%llu->%llu ld:%llu->%llu st:%llu->%llu v4ld:%llu->%llu v4st:%llu->%llu heap:%llu->%llu",
                          static_cast<unsigned long long>(b.spirv.total_words),
                          static_cast<unsigned long long>(a.spirv.total_words),
                          static_cast<unsigned long long>(b.spirv.total_insts),
                          static_cast<unsigned long long>(a.spirv.total_insts),
                          static_cast<unsigned long long>(b.spirv.op_load),
                          static_cast<unsigned long long>(a.spirv.op_load),
                          static_cast<unsigned long long>(b.spirv.op_store),
                          static_cast<unsigned long long>(a.spirv.op_store),
                          static_cast<unsigned long long>(b.spirv.op_load_v4uint),
                          static_cast<unsigned long long>(a.spirv.op_load_v4uint),
                          static_cast<unsigned long long>(b.spirv.op_store_v4uint),
                          static_cast<unsigned long long>(a.spirv.op_store_v4uint),
                          static_cast<unsigned long long>(b.spirv.heap_access_chains),
                          static_cast<unsigned long long>(a.spirv.heap_access_chains));
        } else if (a.dxil.available && b.dxil.available) {
            std::snprintf(ir_diff, sizeof(ir_diff),
                          "inst:%llu->%llu a16:%llu->%llu a1:%llu->%llu tbl:%llu->%llu hdl:%llu->%llu",
                          static_cast<unsigned long long>(b.dxil.total_inst_lines),
                          static_cast<unsigned long long>(a.dxil.total_inst_lines),
                          static_cast<unsigned long long>(b.dxil.raw_buffer_load_align16),
                          static_cast<unsigned long long>(a.dxil.raw_buffer_load_align16),
                          static_cast<unsigned long long>(b.dxil.raw_buffer_load_align1),
                          static_cast<unsigned long long>(a.dxil.raw_buffer_load_align1),
                          static_cast<unsigned long long>(b.dxil.buffer_load_table),
                          static_cast<unsigned long long>(a.dxil.buffer_load_table),
                          static_cast<unsigned long long>(b.dxil.create_handle),
                          static_cast<unsigned long long>(a.dxil.create_handle));
        } else {
            std::snprintf(ir_diff, sizeof(ir_diff), "n/a");
        }
        std::printf("%-22s | %11.1f -> %11.1f | %7.2fx | %16s -> %16s | %s\n",
                    a.name.c_str(),
                    b.bindless.median_us, a.bindless.median_us,
                    speedup, b_ov, a_ov, ir_diff);
    }
    std::fflush(stdout);
}

}// namespace

int main(int argc, char **argv) {
    Options opt{};
    if (!parse_options(argc, argv, opt)) {
        return 1;
    }

    // Force native XIR codegen routes and honor optional manifest/marker knobs.
    if (opt.backend == "vk") {
        set_env_var("LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV", "1");
    } else if (opt.backend == "dx") {
        set_env_var("LUISA_DX_REQUIRE_NATIVE_XIR_DXIL", "1");
    }
    if (!opt.stats_dir.empty()) {
        ensure_dir(opt.stats_dir);
    }
    if (!opt.artifact_dir.empty()) {
        ensure_dir(opt.artifact_dir);
        set_env_var("LUISA_SHADER_MANIFEST", opt.artifact_dir.c_str());
    }
    if (opt.profile_scope && !env_is_set("LUISA_PROFILE_MARKERS")) {
        set_env_var("LUISA_PROFILE_MARKERS", "1");
    }

    Context context{argv[0]};
    MemoryBinaryIO io;
    DeviceConfig config{};
    config.binary_io = &io;
    Device device = context.create_device(opt.backend, &config);
    Stream stream = device.create_stream(StreamTag::GRAPHICS);

    std::vector<CaseReport> reports;

    if (case_selected(opt, "vs_terrain_patch")) {
        CaseReport r{};
        run_vs_terrain_case(device, stream, opt, false, r);
        reports.push_back(std::move(r));
    }
    if (case_selected(opt, "vs_terrain_divergent")) {
        CaseReport r{};
        run_vs_terrain_case(device, stream, opt, true, r);
        reports.push_back(std::move(r));
    }

    const bool need_cs = case_selected(opt, "cs_patch") ||
                         case_selected(opt, "cs_divergent") ||
                         case_selected(opt, "cs_byte_aligned16") ||
                         case_selected(opt, "cs_write_uint4");
    if (need_cs) {
        ComputePagePool pool;
        pool.init(device, stream);
        if (case_selected(opt, "cs_patch")) {
            CaseReport r{};
            run_cs_read_case(device, stream, pool, opt, false, false, r);
            reports.push_back(std::move(r));
        }
        if (case_selected(opt, "cs_divergent")) {
            CaseReport r{};
            run_cs_read_case(device, stream, pool, opt, true, false, r);
            reports.push_back(std::move(r));
        }
        if (case_selected(opt, "cs_byte_aligned16")) {
            CaseReport r{};
            run_cs_read_case(device, stream, pool, opt, false, true, r);
            reports.push_back(std::move(r));
        }
        if (case_selected(opt, "cs_write_uint4")) {
            CaseReport r{};
            run_cs_write_case(device, stream, pool, opt, r);
            reports.push_back(std::move(r));
        }
    }

    print_summary_table(opt, reports);

    if (!opt.json_path.empty()) {
        if (!write_report_json(opt.json_path, opt, reports)) {
            return 1;
        }
        std::printf("\nWrote benchmark report to %s\n", opt.json_path.c_str());
    }

    if (!opt.compare_path.empty()) {
        std::unordered_map<std::string, CaseReport> baseline;
        if (!load_baseline_json(opt.compare_path, baseline)) {
            return 1;
        }
        print_comparison_table(opt, reports, baseline);
    }

    return 0;
}
