// Subgroup Tier 1 / Tier 2 and EXPECT paired A/B benchmark suite.
//
// Implements one paired A/B case for every CallOp appended after line 733 of
// `include/luisa/ast/op.h` (the 33 subgroup/warp CallOps + EXPECT) on top of
// `src/tests/common/ab_bench.h`. Results and mechanisms are documented in
// `.agents/skills/lc_optimize/subgroup_expect_ab_reference.md`.
//
// Usage:
// benchmark_subgroup_expect <backend> [--list]
// [--case NAME[,NAME...]|all] [--warmup N] [--iterations N] [--batch N]
// [--threshold PCT] [--json PATH] [--csv PATH] [--stats-dir DIR]
// [--artifact-dir DIR] [--verify-only] [--profile-scope] [--debug-info]
// [--device-index N] [--quick] [--vk-expect-assume=0|1]
//
// `--vk-expect-assume=0|1` overrides
// VulkanDeviceConfigExt::enable_shader_expect_assume() for Vulkan devices and
// must run in a separate process per value (Volk allows at most one Vulkan
// Device per process).
//
// Exit codes: 0 all selected cases passed correctness/self-check, 1 correctness
// or harness failure, 2 CLI usage error.

#include "ut/ut.hpp"
#include "test_device.h"
#include "ab_bench.h"
#include "subgroup_expect_cases.h"

#include <luisa/backends/ext/debug_capture_ext.hpp>
#if defined(LUISA_BENCHMARK_HAS_VK_CONFIG_EXT)
#include <luisa/backends/ext/vk_config_ext.h>
#define LC_SUBGROUP_EXPECT_HAS_VK_CONFIG 1
#else
#define LC_SUBGROUP_EXPECT_HAS_VK_CONFIG 0
#endif
#include <luisa/core/logging.h>
#include <luisa/dsl/builtin.h>
#include <luisa/dsl/func.h>
#include <luisa/dsl/shared.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/rhi/subgroup_capabilities.h>
#include <luisa/runtime/stream.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::test::ab;

namespace luisa::test::subgroup_expect::app {

[[nodiscard]] bool is_discrete_gpu_name(const std::string &name_lower) noexcept {
    return name_lower.find("nvidia") != std::string::npos ||
           name_lower.find("geforce") != std::string::npos ||
           name_lower.find("rtx") != std::string::npos ||
           name_lower.find("radeon") != std::string::npos ||
           name_lower.find("arc") != std::string::npos;
}

void set_env_var(const char *name, const std::string &value) noexcept {
#if defined(_WIN32)
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

void print_case_list(std::ostream &out) {
    for (auto &&c : registered_cases()) {
        out << c.name << " [" << expectation_name(c.expectation) << "] "
            << c.description << "\n";
    }
}

void print_case_report(const CaseReport &r) {
    auto format_arm = [](const ArmResult &arm) {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(6)
           << "median=" << arm.summary.median_ms << " ms"
           << " p10=" << arm.summary.p10_ms
           << " p90=" << arm.summary.p90_ms
           << " disp=" << std::setprecision(1) << arm.summary.dispersion_pct << "%"
           << " batch=" << arm.batch
           << " samples=" << arm.samples_ms.size();
        if (arm.throughput_gbps > 0.0) {
            ss << " " << std::setprecision(1) << arm.throughput_gbps << " GB/s";
        }
        if (arm.throughput_gflops > 0.0) {
            ss << " " << std::setprecision(1) << arm.throughput_gflops << " GFLOPS";
        }
        return ss.str();
    };
    std::cout << "  baseline : " << format_arm(r.baseline)
              << " verified=" << (r.baseline.verified ? "PASS" : "FAIL") << "\n";
    std::cout << "  optimized: " << format_arm(r.optimized)
              << " verified=" << (r.optimized.verified ? "PASS" : "FAIL") << "\n";
    if (r.compare.n_pairs > 0u) {
        std::cout << std::fixed
                  << "  paired : speedup=" << std::setprecision(4) << r.compare.speedup << "x"
                  << " improvement=" << std::setprecision(2) << r.compare.improvement_pct << "%"
                  << " CI95=[" << r.compare.improvement_ci_low_pct << "%, "
                  << r.compare.improvement_ci_high_pct << "%]"
                  << " win=" << std::setprecision(3) << r.compare.win_fraction
                  << " worst_pair=" << std::setprecision(2) << r.compare.worst_pair_improvement_pct << "%"
                  << " pairs=" << r.compare.n_pairs
                  << " (bootstrap=" << r.compare.bootstrap_samples << ")\n";
    } else {
        std::cout << "  paired : (no timed samples)\n";
    }
    std::cout << "  verdict  : " << verdict_name(r.compare.verdict)
              << " (threshold=" << std::setprecision(2) << r.compare.threshold_pct << "%)"
              << "  meta=" << (!r.meta_evaluated ? "SKIPPED" : (r.meta_ok ? "PASS" : "FAIL"))
              << " (" << r.meta_detail << ")\n";
    if (!r.baseline.correctness_detail.empty()) {
        std::cout << "  baseline check : " << r.baseline.correctness_detail << "\n";
    }
    if (!r.optimized.correctness_detail.empty()) {
        std::cout << "  optimized check: " << r.optimized.correctness_detail << "\n";
    }
    std::cout.flush();
}

struct ExpectAssumeConfig final : public VulkanDeviceConfigExt {
    bool _enabled;
    explicit ExpectAssumeConfig(bool enabled) noexcept : _enabled{enabled} {}
    [[nodiscard]] bool enable_shader_expect_assume() const noexcept override {
        return _enabled;
    }
};

} // namespace luisa::test::subgroup_expect::app

int main(int argc, char *argv[]) {
    luisa::test::subgroup_expect::register_tier1_cases();
    luisa::test::subgroup_expect::register_tier2_cases();
    luisa::test::subgroup_expect::register_expect_cases();

    // Extract the suite-specific `--vk-expect-assume=0|1` flag (also accept
    // `--vk-expect-assume 0|1`) before ab::parse_options sees it.
    int vk_expect_assume = -1;
    std::vector<char *> filtered;
    filtered.reserve(static_cast<size_t>(argc) + 1u);
    for (int i = 0; i < argc; ++i) {
        std::string_view arg{argv[i]};
        constexpr std::string_view key = "--vk-expect-assume";
        if (arg.size() >= key.size() && arg.substr(0u, key.size()) == key) {
            std::string_view value;
            if (arg.size() > key.size() && arg[key.size()] == '=') {
                value = arg.substr(key.size() + 1u);
            } else if (arg.size() == key.size() && i + 1 < argc) {
                value = std::string_view{argv[++i]};
            }
            if (value == "0") {
                vk_expect_assume = 0;
            } else if (value == "1") {
                vk_expect_assume = 1;
            } else {
                std::fprintf(stderr, "error: --vk-expect-assume expects 0 or 1\n");
                return 2;
            }
            continue;
        }
        filtered.push_back(argv[i]);
    }
    filtered.push_back(nullptr);

    Options options;
    if (!parse_options(static_cast<int>(filtered.size() - 1u), filtered.data(), options)) {
        return 2;
    }
    if (options.list) {
        luisa::test::subgroup_expect::app::print_case_list(std::cout);
        return 0;
    }

    std::vector<const BenchCase *> selected;
    for (auto &&c : registered_cases()) {
        if (options.all_cases || options.cases.empty() ||
            std::find(options.cases.begin(), options.cases.end(), c.name) != options.cases.end()) {
            selected.push_back(&c);
        }
    }
    if (selected.empty()) {
        std::fprintf(stderr, "error: no registered case matches the --case filter\n");
        return 2;
    }

    // Environment must be configured before device creation.
    std::error_code ec;
    if (!options.stats_dir.empty()) {
        std::filesystem::create_directories(options.stats_dir, ec);
        if (ec) {
            LUISA_WARNING("Failed to create --stats-dir '{}': {}", options.stats_dir, ec.message());
            ec.clear();
        }
    }
    if (!options.artifact_dir.empty()) {
        std::filesystem::create_directories(options.artifact_dir, ec);
        if (ec) {
            LUISA_WARNING("Failed to create --artifact-dir '{}': {}", options.artifact_dir, ec.message());
            ec.clear();
        }
        luisa::test::subgroup_expect::app::set_env_var("LUISA_SHADER_MANIFEST", options.artifact_dir);
    }
    if (options.profile_scope && std::getenv("LUISA_PROFILE_MARKERS") == nullptr) {
        luisa::test::subgroup_expect::app::set_env_var("LUISA_PROFILE_MARKERS", "1");
    }

    const char *exe = (argc > 0 && argv != nullptr && argv[0] != nullptr) ?
                          argv[0] :
                          luisa::test::safe_argv0();
    Context context{exe};
    auto names = context.backend_device_names(options.backend);
    uint32_t device_index = 0u;
    if (options.device_index >= 0) {
        device_index = static_cast<uint32_t>(options.device_index);
    } else {
        for (size_t i = 0u; i < names.size(); ++i) {
            std::string lower{names[i]};
            std::transform(lower.begin(), lower.end(), lower.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (luisa::test::subgroup_expect::app::is_discrete_gpu_name(lower)) {
                device_index = static_cast<uint32_t>(i);
                break;
            }
        }
    }
    if (!names.empty() && device_index >= names.size()) {
        LUISA_WARNING("Device index {} out of range ({} device(s)); falling back to 0.",
                      device_index, names.size());
        device_index = 0u;
    }
    DeviceConfig config{};
    config.device_index = device_index;
    if (options.backend == "vk" && vk_expect_assume >= 0) {
#if LC_SUBGROUP_EXPECT_HAS_VK_CONFIG
        config.extension = luisa::make_unique<
            luisa::test::subgroup_expect::app::ExpectAssumeConfig>(vk_expect_assume == 1);
#else
        LUISA_ERROR("--vk-expect-assume requires the VulkanDeviceConfigExt header / Volk dependency.");
        return 1;
#endif
    }
    auto device = context.create_device(options.backend, &config);
    if (!device) {
        LUISA_ERROR("Failed to create device '{}' (index {}).", options.backend, device_index);
        return 1;
    }
    std::string device_name = names.empty() ? std::string{"unknown"} :
                                              std::string{names[device_index]};
    std::string driver = luisa::test::subgroup_expect::util::query_device_string(device, "driver_version");
    if (driver.empty()) { driver = "unknown"; }
    auto caps = device.query_subgroup_capabilities();
    auto feature_names = luisa::test::subgroup_expect::util::decode_feature_flags(caps.features);
    auto expect_meta = luisa::test::subgroup_expect::util::emit_expect_meta_flag(device, options.backend);
    auto stream = device.create_stream();
    LUISA_INFO("Subgroup/EXPECT A/B suite: backend={} device='{}' driver='{}' warmup={} iterations={} batch={} threshold={}%",
               options.backend, device_name, driver, options.warmup, options.iterations,
               options.batch, options.threshold_pct);
    LUISA_INFO("SubgroupCapabilities: supported={} default={} min={} max={} features=0x{} [{}]",
               caps.supported, caps.default_size, caps.min_size, caps.max_size,
               static_cast<uint32_t>(caps.features), feature_names);
    if (options.backend == "vk" && vk_expect_assume >= 0) {
        LUISA_INFO("vk_expect_assume_flag={} shader_expect_assume='{}'",
                   vk_expect_assume, expect_meta);
    }

    const auto timestamp = timestamp_utc();
    std::vector<CaseReport> reports;
    reports.reserve(selected.size());
    int failures = 0;

    for (auto *bench_case : selected) {
        LUISA_INFO("=== subgroup/expect case '{}' ===", bench_case->name);
        CaseContext ctx{device, stream, options, bench_case->name, "baseline"};
        ArmResult base_result{};
        ArmResult opt_result{};
        base_result.shader_name = ctx.shader_name("baseline");
        base_result.stats_path = ctx.stats_path("baseline");
        opt_result.shader_name = ctx.shader_name("optimized");
        opt_result.stats_path = ctx.stats_path("optimized");
        bench_case->run(ctx, base_result, opt_result);
        if (base_result.shader_name.empty()) { base_result.shader_name = ctx.shader_name("baseline"); }
        if (opt_result.shader_name.empty()) { opt_result.shader_name = ctx.shader_name("optimized"); }
        if (base_result.stats_path.empty()) { base_result.stats_path = ctx.stats_path("baseline"); }
        if (opt_result.stats_path.empty()) { opt_result.stats_path = ctx.stats_path("optimized"); }
        if (!options.artifact_dir.empty()) {
            auto [base_symbol, base_artifact] =
                lookup_manifest_entry(options.artifact_dir, base_result.shader_name);
            base_result.symbol = std::move(base_symbol);
            base_result.artifact_path = std::move(base_artifact);
            auto [opt_symbol, opt_artifact] =
                lookup_manifest_entry(options.artifact_dir, opt_result.shader_name);
            opt_result.symbol = std::move(opt_symbol);
            opt_result.artifact_path = std::move(opt_artifact);
        }

        CaseReport report{};
        report.name = bench_case->name;
        report.description = bench_case->description;
        report.source_ref = bench_case->source_ref;
        report.expectation = bench_case->expectation;
        report.baseline = std::move(base_result);
        report.optimized = std::move(opt_result);
        report.compare = compare_paired(report.baseline.samples_ms, report.optimized.samples_ms,
                                        options.threshold_pct,
                                        report.baseline.verified, report.optimized.verified);
        auto meta = evaluate_expectation(bench_case->expectation, options.verify_only, report);
        report.meta_ok = meta.ok;
        report.meta_evaluated = meta.evaluated;
        report.meta_detail = std::move(meta.detail);

        luisa::test::subgroup_expect::app::print_case_report(report);
        if (!report.meta_ok) { ++failures; }
        reports.emplace_back(std::move(report));
    }

    if (!options.json_path.empty()) {
        std::string json_text;
        {
            std::ostringstream ss;
            write_report_json(ss, options, options.backend, device_name, driver, reports);
            json_text = ss.str();
        }
        if (options.json_path == "-") {
            std::cout << json_text;
            std::cout.flush();
        } else {
            std::error_code json_ec;
            auto json_path = std::filesystem::path{options.json_path};
            if (json_path.has_parent_path()) {
                std::filesystem::create_directories(json_path.parent_path(), json_ec);
                json_ec.clear();
            }
            std::ofstream out{options.json_path, std::ios::trunc};
            if (!out) {
                LUISA_ERROR("Failed to open JSON output '{}'.", options.json_path);
                failures++;
            } else {
                out << json_text;
                out.close();
                if (!out) {
                    LUISA_ERROR("Failed to write JSON output '{}'.", options.json_path);
                    failures++;
                }
            }
            if (options.backend == "vk" && vk_expect_assume >= 0) {
                std::ofstream meta_out{options.json_path + ".meta", std::ios::trunc};
                if (meta_out) {
                    meta_out << "backend=" << options.backend << "\n"
                             << "vk_expect_assume=" << vk_expect_assume << "\n"
                             << "shader_expect_assume=" << expect_meta << "\n"
                             << "caps.supported=" << (caps.supported ? "true" : "false") << "\n"
                             << "caps.default_size=" << caps.default_size << "\n"
                             << "caps.min_size=" << caps.min_size << "\n"
                             << "caps.max_size=" << caps.max_size << "\n"
                             << "caps.features=0x" << std::hex
                             << static_cast<uint32_t>(caps.features) << std::dec << "\n";
                }
            }
        }
    }
    if (!options.csv_path.empty()) {
        for (auto &&report : reports) {
            if (!append_csv_summary(options.csv_path, timestamp, options.backend,
                                    device_name, report)) {
                LUISA_ERROR("Failed to append CSV summary '{}'.", options.csv_path);
                failures++;
                break;
            }
        }
    }

    if (failures > 0) {
        LUISA_ERROR("Subgroup/EXPECT A/B suite: {} of {} case(s) FAILED self-check/correctness.",
                    failures, reports.size());
        return 1;
    }
    LUISA_INFO("Subgroup/EXPECT A/B suite: all {} case(s) passed self-check/correctness.", reports.size());
    return 0;
}
