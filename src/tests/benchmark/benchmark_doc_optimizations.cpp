// Document-sourced GPU kernel optimization verification suite.
//
// Implements 11 concrete optimization cases distilled from the documentation
// corpus (`optimize_content/OPTIMIZATION_CANDIDATES.md`; detailed reference in
// `.agents/skills/lc_optimize/doc_optimization_ab_reference.md`) as paired A/B
// experiments on top of `src/tests/common/ab_bench.h`:
//
//   1. reg_tile_gemm                (Candidates #5  - register tiling 4x4)
//   2. smem_bank_padding            (Candidates #7  - [+1] shared padding)
//   3. soa_vs_float3_aos            (Candidates #3  - SoA vs float3 AoS)
//   4. runtime_div_mod_elimination  (Candidates #17 - Kernel3D vs runtime div/mod)
//   5. ilp_multi_accumulator_dot    (Candidates #15 - 4 accumulators + unroll 4)
//   6. branchless_select            (Candidates #16 - divergence/abs hoisting)
//   7. warp_aggregated_atomics      (Candidates #25 - warp_active_sum + 1 atomic)
//   8. fused_elementwise_chain      (Candidates #31 - single-pass fusion)
//   9. packed_dp4a_int8_dot         (Candidates #12 - dot4x8 vs manual unpack)
//  10. constant_lut_vs_global       (Candidates #18 - Constant<T> vs Buffer<T>)
//  11. l2_prefetch_stream           (Candidates #20 - prefetch_l2, CUDA-only)
//
// Warp-level Tensor Core MMA (Candidate #11) is not a SIMT DSL builtin and is
// intentionally left to Tile DSL / NativeShaderExt rather than half-verified here.
//
// Every case verifies both arms against an independent host oracle BEFORE and
// AFTER timing (including ragged/tail shapes) and wraps the primary output in a
// Canary<T> NaN/sentinel guard. Results are reported honestly: IMPROVED,
// NEUTRAL, REGRESSED, INCONCLUSIVE or INVALID.
//
// Usage:
//   benchmark_doc_optimizations <backend> [--list]
//     [--case NAME[,NAME...]|all] [--warmup N] [--iterations N] [--batch N]
//     [--threshold PCT] [--json PATH] [--csv PATH] [--stats-dir DIR]
//     [--artifact-dir DIR] [--verify-only] [--profile-scope] [--debug-info]
//     [--device-index N] [--quick]
//
// Exit codes: 0 all selected cases passed correctness/self-check, 1 correctness
// or harness failure, 2 CLI usage error.

#include "ut/ut.hpp"
#include "test_device.h"
#include "ab_bench.h"
#include "doc_opt_cases.h"

#include <luisa/core/logging.h>
#include <luisa/dsl/builtin.h>
#include <luisa/dsl/func.h>
#include <luisa/dsl/shared.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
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

namespace luisa::test::doc_opt::app {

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
        out << c.name << " [" << expectation_name(c.expectation) << "] " << c.description << "\n";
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
                  << "  paired   : speedup=" << std::setprecision(4) << r.compare.speedup << "x"
                  << " improvement=" << std::setprecision(2) << r.compare.improvement_pct << "%"
                  << " CI95=[" << r.compare.improvement_ci_low_pct << "%, "
                  << r.compare.improvement_ci_high_pct << "%]"
                  << " win=" << std::setprecision(3) << r.compare.win_fraction
                  << " worst_pair=" << std::setprecision(2) << r.compare.worst_pair_improvement_pct << "%"
                  << " pairs=" << r.compare.n_pairs
                  << " (bootstrap=" << r.compare.bootstrap_samples << ")\n";
    } else {
        std::cout << "  paired   : (no timed samples)\n";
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

}// namespace luisa::test::doc_opt::app

int main(int argc, char *argv[]) {
    luisa::test::doc_opt::register_memory_cases();
    luisa::test::doc_opt::register_compute_cases();
    luisa::test::doc_opt::register_control_cases();

    Options options;
    if (!parse_options(argc, argv, options)) {
        return 2;
    }
    if (options.list) {
        luisa::test::doc_opt::app::print_case_list(std::cout);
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
        luisa::test::doc_opt::app::set_env_var("LUISA_SHADER_MANIFEST", options.artifact_dir);
    }
    if (options.profile_scope && std::getenv("LUISA_PROFILE_MARKERS") == nullptr) {
        luisa::test::doc_opt::app::set_env_var("LUISA_PROFILE_MARKERS", "1");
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
            if (luisa::test::doc_opt::app::is_discrete_gpu_name(lower)) {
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
    auto device = context.create_device(options.backend, &config);
    if (!device) {
        LUISA_ERROR("Failed to create device '{}' (index {}).", options.backend, device_index);
        return 1;
    }
    std::string device_name = names.empty() ? std::string{"unknown"} :
                                              std::string{names[device_index]};
    std::string driver = std::string{device.query("driver_version")};
    if (driver.empty()) { driver = "unknown"; }
    auto stream = device.create_stream();
    LUISA_INFO("Doc-opt A/B suite: backend={} device='{}' driver='{}' warmup={} iterations={} batch={} threshold={}% warp_size={}",
               options.backend, device_name, driver, options.warmup, options.iterations,
               options.batch, options.threshold_pct, device.compute_warp_size());

    const auto timestamp = timestamp_utc();
    std::vector<CaseReport> reports;
    reports.reserve(selected.size());
    int failures = 0;

    for (auto *bench_case : selected) {
        LUISA_INFO("=== doc-opt case '{}' ===", bench_case->name);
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

        luisa::test::doc_opt::app::print_case_report(report);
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
        LUISA_ERROR("Doc-opt A/B suite: {} of {} case(s) FAILED self-check/correctness.",
                    failures, reports.size());
        return 1;
    }
    LUISA_INFO("Doc-opt A/B suite: all {} case(s) passed self-check/correctness.", reports.size());
    return 0;
}
