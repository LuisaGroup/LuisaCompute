// GPU kernel profiling/benchmark harness (profiling plan A6).
//
// Runs one named, repeatable kernel from the shared archetype corpus with a
// deterministic ShaderOption::name (so ncu -k / nsys / PIX / RGP can select it),
// emits machine-readable JSON, and optionally brackets one steady-state dispatch
// with DebugCaptureExt (--profile-scope) or a VK_EXT_frame_boundary
// (--frame-boundary).
//
// Usage:
//   benchmark_kernel_profile <backend> [--list]
//       [--kernel NAME[,NAME...]] [--shape NAME] [--block N]
//       [--iterations N] [--warmup N] [--batch N] [--debug-info]
//       [--json PATH] [--stats-dir DIR] [--artifact-dir DIR]
//       [--name-prefix P] [--profile-scope] [--frame-boundary] [--verify-only]
//       [--device-index N]
//
// Exit codes: 0 success, 1 correctness/setup failure, 2 bad arguments.

#include "ut/ut.hpp"
#include "test_device.h"
#include "kernel_profile_corpus.h"
#include "cost_bench_helper.h"

#include <luisa/core/logging.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::test::kernel_profile;

namespace {

struct VariantEntry {
    const char *kernel;
    const char *shape;
    uint32_t block_size;
    void (*run)(BenchContext &);
};

constexpr VariantEntry kVariants[] = {
    {"elementwise", "256", 256u, case_elementwise<256>},
    {"block_reduction", "256", 256u, case_block_reduction<256>},
    {"gemm_tile", "16x16", 256u, case_gemm_tile<16, 16>},
    {"warp_reduce", "256", 256u, case_warp_reduce<256>},
    {"divergent", "256", 256u, case_divergent<256>},
    {"register_heavy", "256", 256u, case_register_heavy<256>},
    {"histogram_global", "256", 256u, case_histogram<256, false>},
    {"histogram_shared", "256", 256u, case_histogram<256, true>},
    {"image_2d", "16x16", 256u, case_image_2d<16, 16>},
};

struct Options {
    std::string backend;
    bool list{false};
    std::vector<std::string> kernels;
    std::string shape;
    int block{0};
    int iterations{15};
    int warmup{3};
    int batch{0};
    bool debug_info{false};
    std::string json_path;
    std::string stats_dir;
    std::string artifact_dir;
    std::string name_prefix{"luisa_prof_"};
    bool profile_scope{false};
    bool frame_boundary{false};
    bool verify_only{false};
    int device_index{-1};
};

struct KernelResult {
    std::string kernel;
    std::string shape;
    std::string shader_name;
    std::string symbol;
    uint32_t block_size{0u};
    uint3 dispatch_size{0u, 0u, 0u};
    double ms{0.0};
    double throughput{0.0};
    std::string unit;
    BenchContext::TimingSummary timing{};
    bool verified{false};
    std::string correctness;
    std::string stats_path;
    std::string artifact_path;
};

[[nodiscard]] bool parse_int(const char *text, int &out) noexcept {
    if (text == nullptr || *text == '\0') { return false; }
    char *end = nullptr;
    auto value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0') { return false; }
    out = static_cast<int>(value);
    return true;
}

[[nodiscard]] bool parse_options(int argc, char *argv[], Options &options) {
    if (argc <= 1 || argv[1] == nullptr || argv[1][0] == '\0') {
        return false;
    }
    options.backend = argv[1];
    auto need_value = [&](int &i, const char *flag) -> const char * {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "error: %s requires a value\n", flag);
            return nullptr;
        }
        return argv[++i];
    };
    for (int i = 2; i < argc; ++i) {
        std::string_view arg{argv[i]};
        if (arg == "--list") {
            options.list = true;
        } else if (arg == "--kernel") {
            auto value = need_value(i, "--kernel");
            if (value == nullptr) { return false; }
            std::stringstream ss{value};
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (!item.empty()) { options.kernels.emplace_back(item); }
            }
        } else if (arg == "--shape") {
            auto value = need_value(i, "--shape");
            if (value == nullptr) { return false; }
            options.shape = value;
        } else if (arg == "--block") {
            auto value = need_value(i, "--block");
            if (value == nullptr || !parse_int(value, options.block)) { return false; }
        } else if (arg == "--iterations") {
            auto value = need_value(i, "--iterations");
            if (value == nullptr || !parse_int(value, options.iterations)) { return false; }
        } else if (arg == "--warmup") {
            auto value = need_value(i, "--warmup");
            if (value == nullptr || !parse_int(value, options.warmup)) { return false; }
        } else if (arg == "--batch") {
            auto value = need_value(i, "--batch");
            if (value == nullptr || !parse_int(value, options.batch)) { return false; }
        } else if (arg == "--debug-info") {
            options.debug_info = true;
        } else if (arg == "--json") {
            auto value = need_value(i, "--json");
            if (value == nullptr) { return false; }
            options.json_path = value;
        } else if (arg == "--stats-dir") {
            auto value = need_value(i, "--stats-dir");
            if (value == nullptr) { return false; }
            options.stats_dir = value;
        } else if (arg == "--artifact-dir") {
            auto value = need_value(i, "--artifact-dir");
            if (value == nullptr) { return false; }
            options.artifact_dir = value;
        } else if (arg == "--name-prefix") {
            auto value = need_value(i, "--name-prefix");
            if (value == nullptr) { return false; }
            options.name_prefix = value;
        } else if (arg == "--profile-scope") {
            options.profile_scope = true;
        } else if (arg == "--frame-boundary") {
            options.frame_boundary = true;
        } else if (arg == "--verify-only") {
            options.verify_only = true;
        } else if (arg == "--device-index") {
            auto value = need_value(i, "--device-index");
            if (value == nullptr || !parse_int(value, options.device_index)) { return false; }
        } else {
            std::fprintf(stderr, "error: unknown option '%s'\n", argv[i]);
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool matches_kernel(const VariantEntry &entry,
                                  const std::vector<std::string> &kernels) noexcept {
    if (kernels.empty()) { return true; }
    for (auto &&wanted : kernels) {
        if (wanted == entry.kernel) { return true; }
        // "histogram" is a family selector for histogram_global/shared.
        if (wanted == "histogram" &&
            std::string_view{entry.kernel}.starts_with("histogram_")) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool matches_filters(const VariantEntry &entry,
                                   const Options &options) noexcept {
    if (!matches_kernel(entry, options.kernels)) { return false; }
    if (!options.shape.empty() && options.shape != entry.shape) { return false; }
    if (options.block > 0 &&
        static_cast<uint32_t>(options.block) != entry.block_size) {
        return false;
    }
    return true;
}

[[nodiscard]] std::string git_rev() {
    if (auto *env = std::getenv("LUISA_GIT_REV"); env != nullptr && env[0] != '\0') {
        return env;
    }
    return "unknown";
}

[[nodiscard]] std::string timestamp_utc() {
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

[[nodiscard]] std::string find_json_string(std::string_view line,
                                           std::string_view key) {
    std::string needle;
    needle.append("\"").append(key).append("\":\"");
    auto pos = line.find(needle);
    if (pos == std::string_view::npos) { return {}; }
    pos += needle.size();
    std::string result;
    for (auto i = pos; i < line.size(); ++i) {
        auto c = line[i];
        if (c == '"') { break; }
        if (c == '\\' && i + 1u < line.size()) {
            auto next = line[++i];
            switch (next) {
                case 'n': result.push_back('\n'); break;
                case 'r': result.push_back('\r'); break;
                case 't': result.push_back('\t'); break;
                default: result.push_back(next); break;
            }
        } else {
            result.push_back(c);
        }
    }
    return result;
}

[[nodiscard]] std::pair<std::string, std::string> lookup_manifest_entry(
    const std::string &artifact_dir, const std::string &shader_name) {
    if (artifact_dir.empty() || shader_name.empty()) { return {}; }
    std::ifstream file{std::filesystem::path{artifact_dir} / "shaders.jsonl"};
    if (!file) { return {}; }
    std::string line;
    std::string symbol;
    std::string artifact_path;
    while (std::getline(file, line)) {
        if (find_json_string(line, "shader_name") == shader_name) {
            symbol = find_json_string(line, "symbol");
            artifact_path = find_json_string(line, "artifact_path");
        }
    }
    return {symbol, artifact_path};
}

void write_json(const Options &options, const std::string &backend,
                const std::string &device_name, const std::string &driver,
                const std::vector<KernelResult> &results, std::ostream &out) {
    using cost_bench::json_escape;
    out << "{\n"
        << "  \"schema\": 1,\n"
        << "  \"backend\": \"" << json_escape(backend) << "\",\n"
        << "  \"device_name\": \"" << json_escape(device_name) << "\",\n"
        << "  \"driver\": \"" << json_escape(driver) << "\",\n"
        << "  \"git_rev\": \"" << json_escape(git_rev()) << "\",\n"
        << "  \"timestamp\": \"" << timestamp_utc() << "\",\n"
        << "  \"name_prefix\": \"" << json_escape(options.name_prefix) << "\",\n"
        << "  \"profile_scope\": " << (options.profile_scope ? "true" : "false") << ",\n"
        << "  \"frame_boundary\": " << (options.frame_boundary ? "true" : "false") << ",\n"
        << "  \"kernels\": [\n";
    for (auto i = 0u; i < results.size(); ++i) {
        auto &&r = results[i];
        out << "    {\n"
            << "      \"kernel\": \"" << json_escape(r.kernel) << "\",\n"
            << "      \"shape\": \"" << json_escape(r.shape) << "\",\n"
            << "      \"shader_name\": \"" << json_escape(r.shader_name) << "\",\n"
            << "      \"symbol\": \"" << json_escape(r.symbol) << "\",\n"
            << "      \"block_size\": " << r.block_size << ",\n"
            << "      \"dispatch_size\": [" << r.dispatch_size.x << ", "
            << r.dispatch_size.y << ", " << r.dispatch_size.z << "],\n"
            << "      \"verification\": \"" << json_escape(r.correctness) << "\",\n"
            << "      \"ms_per_dispatch\": " << r.ms << ",\n"
            << "      \"throughput\": " << r.throughput << ",\n"
            << "      \"unit\": \"" << json_escape(r.unit) << "\",\n"
            << "      \"timings\": {\n"
            << "        \"min_ms\": " << r.timing.min_ms << ",\n"
            << "        \"median_ms\": " << r.timing.median_ms << ",\n"
            << "        \"p10_ms\": " << r.timing.p10_ms << ",\n"
            << "        \"p90_ms\": " << r.timing.p90_ms << ",\n"
            << "        \"mean_ms\": " << r.timing.mean_ms << ",\n"
            << "        \"batch\": " << r.timing.batch << ",\n"
            << "        \"samples\": " << r.timing.samples << ",\n"
            << "        \"iterations\": " << r.timing.iterations << ",\n"
            << "        \"valid\": " << (r.timing.valid ? "true" : "false") << "\n"
            << "      },\n"
            << "      \"stats_path\": \"" << json_escape(r.stats_path) << "\",\n"
            << "      \"artifact_path\": \"" << json_escape(r.artifact_path) << "\"\n"
            << "    }" << (i + 1u == results.size() ? "\n" : ",\n");
    }
    out << "  ]\n}\n";
}

}// namespace

int main(int argc, char *argv[]) {
    Options options;
    if (!parse_options(argc, argv, options)) {
        luisa::test::print_device_usage(
            (argc > 0 && argv && argv[0]) ? argv[0] : "benchmark_kernel_profile");
        return 2;
    }
    if (options.list) {
        for (auto &&entry : kVariants) {
            std::cout << entry.kernel << " " << entry.shape << " "
                      << entry.block_size << "\n";
        }
        return 0;
    }
    std::vector<const VariantEntry *> selected;
    for (auto &&entry : kVariants) {
        if (matches_filters(entry, options)) { selected.push_back(&entry); }
    }
    if (selected.empty()) {
        std::fprintf(stderr, "error: no kernel variant matches the filters\n");
        return 2;
    }
    std::error_code ec;
    if (!options.stats_dir.empty()) {
        std::filesystem::create_directories(options.stats_dir, ec);
    }
    if (!options.artifact_dir.empty()) {
        std::filesystem::create_directories(options.artifact_dir, ec);
#if defined(_WIN32)
        _putenv_s("LUISA_SHADER_MANIFEST", options.artifact_dir.c_str());
#else
        setenv("LUISA_SHADER_MANIFEST", options.artifact_dir.c_str(), 1);
#endif
    }
    if (options.frame_boundary && options.backend == "vk") {
        // Direct CLI use must negotiate VK_EXT_frame_boundary too; scripts set
        // the same override through benchmark_env().
#if defined(_WIN32)
        _putenv_s("LUISA_VK_FRAME_BOUNDARY", "1");
#else
        setenv("LUISA_VK_FRAME_BOUNDARY", "1", 1);
#endif
    }

    // Profiling/capture flags need durable names and labels for the whole
    // process (shader creation happens before a per-kernel capture scope).
    // A plain benchmark run without these flags leaves LUISA_PROFILE_MARKERS
    // unset so the measured runtime path stays zero-overhead.
    if ((options.profile_scope || options.frame_boundary) &&
        std::getenv("LUISA_PROFILE_MARKERS") == nullptr) {
#if defined(_WIN32)
        _putenv_s("LUISA_PROFILE_MARKERS", "1");
#else
        setenv("LUISA_PROFILE_MARKERS", "1", 1);
#endif
    }

    const char *exe = (argc > 0 && argv && argv[0]) ? argv[0] : luisa::test::safe_argv0();
    Context context{exe};
    auto names = context.backend_device_names(options.backend);
    uint32_t device_index = 0u;
    if (options.device_index >= 0) {
        device_index = static_cast<uint32_t>(options.device_index);
    } else {
        for (size_t i = 0; i < names.size(); ++i) {
            std::string lower{names[i]};
            std::transform(lower.begin(), lower.end(), lower.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (is_discrete_gpu_name(lower)) {
                device_index = static_cast<uint32_t>(i);
                break;
            }
        }
    }
    if (device_index >= names.size() && !names.empty()) {
        LUISA_WARNING("Device index {} out of range; falling back to 0.", device_index);
        device_index = 0u;
    }
    DeviceConfig config{};
    config.device_index = device_index;
    auto device = context.create_device(options.backend, &config);
    if (!device) {
        LUISA_ERROR("Failed to create device '{}' index {}.", options.backend, device_index);
        return 1;
    }
    std::string device_name = names.empty() ? "unknown" : std::string{names[device_index]};
    auto driver = std::string{device.query("driver_version")};
    if (driver.empty()) { driver = "unknown"; }
    auto stream = device.create_stream();
    BenchContext bc{device, stream, options.backend, device_name};
    bc.name_prefix = options.name_prefix;
    bc.stats_dir = options.stats_dir;
    bc.enable_debug_info = options.debug_info;
    bc.detailed_timing = !options.verify_only;
    bc.profile_scope = options.profile_scope;
    bc.frame_boundary = options.frame_boundary;
    bc.warmup_dispatches = options.warmup;
    bc.measure_samples = static_cast<uint32_t>(std::max(1, options.iterations));
    bc.fixed_batch = std::max(0, options.batch);

    std::vector<KernelResult> results;
    bool any_fail = false;
    for (auto *entry : selected) {
        LUISA_INFO("=== profiling {} ({}) block={} ===",
                   entry->kernel, entry->shape, entry->block_size);
        auto row_count_before = bc.rows.size();
        bc.last_timing = {};
        bc.dispatch_size = uint3{0u, 0u, 0u};
        entry->run(bc);
        if (bc.rows.size() <= row_count_before) {
            LUISA_ERROR("Kernel '{}' produced no result row.", entry->kernel);
            any_fail = true;
            continue;
        }
        auto &&row = bc.rows.back();
        KernelResult result{};
        result.kernel = entry->kernel;
        result.shape = entry->shape;
        result.block_size = row.block_size;
        result.dispatch_size = bc.dispatch_size;
        result.shader_name = options.name_prefix + entry->kernel + "_" + entry->shape;
        result.ms = row.ms_per_dispatch;
        result.throughput = row.throughput;
        result.unit = row.unit;
        result.timing = bc.last_timing;
        result.verified = row.correctness == "PASS";
        result.correctness = row.correctness;
        if (result.correctness != "PASS") { any_fail = true; }
        if (!options.stats_dir.empty()) {
            result.stats_path = options.stats_dir + "/" + entry->kernel + ".json";
        }
        auto manifest = lookup_manifest_entry(options.artifact_dir, result.shader_name);
        result.symbol = std::move(manifest.first);
        result.artifact_path = std::move(manifest.second);
        std::cout << "kernel=" << result.kernel
                  << " shape=" << result.shape
                  << " block=" << result.block_size
                  << " ms=" << result.ms
                  << " verified=" << (result.verified ? "PASS" : result.correctness)
                  << " stats=" << result.stats_path
                  << " artifact=" << result.artifact_path << "\n";
        results.emplace_back(std::move(result));
    }

    if (!options.json_path.empty()) {
        if (options.json_path == "-") {
            write_json(options, options.backend, device_name, driver, results, std::cout);
        } else {
            std::ofstream out{options.json_path, std::ios::trunc};
            if (!out) {
                LUISA_ERROR("Failed to open JSON output '{}'.", options.json_path);
                any_fail = true;
            } else {
                write_json(options, options.backend, device_name, driver, results, out);
                out.close();
            }
        }
    }
    if (any_fail) {
        LUISA_ERROR("Some kernel checks FAILED.");
        return 1;
    }
    LUISA_INFO("All kernel checks passed.");
    return 0;
}
