#pragma once

// Header-only paired A/B optimization benchmark harness for LuisaCompute.
//
// Provides:
//   - CLI option parsing (backend + paired A/B benchmark flags; `--list` works
//     without a backend and without creating a device).
//   - Summary statistics with linear-interpolated percentiles (p10/p25/median/
//     p75/p90, mean, sample stddev, dispersion).
//   - Paired A/B comparison with a deterministic paired-bootstrap 95% CI over
//     the per-pair log-ratio and a verdict in
//     {IMPROVED, REGRESSED, NEUTRAL, INCONCLUSIVE, INVALID}.
//   - Interleaved paired timing (`run_paired_timing` / `run_ab`): warmup pairs,
//     one shared auto-calibrated batch size for BOTH arms, alternating A/B and
//     B/A order per sample to cancel clock/thermal drift, throughput helpers.
//   - Correctness helpers: deterministic hash-based fills, near-equality
//     buffer verification, and a NaN-guarded `Canary<T>` buffer that catches
//     out-of-bounds writes. Cases are expected to verify before AND after
//     timing.
//   - Case registration (`BenchCase` + `register_case`) and JSON/CSV report
//     writers plus the shader-manifest lookup used by `--artifact-dir`.
//
// The build disables C++ exceptions (_HAS_EXCEPTIONS=0): every std::filesystem
// call uses the std::error_code overloads and no code path raises.
//
// Minimal usage (see src/tests/benchmark/benchmark_ab_harness.cpp for full
// self-test cases and main()):
//
//   void my_case(CaseContext &ctx, ArmResult &base, ArmResult &opt) {
//       auto &stream = ctx.stream;
//       auto x = ctx.device.create_buffer<float>(n);
//       // ... upload inputs, compute host reference ...
//       auto baseline_shader = ctx.compile("baseline", Kernel1D(baseline_fn));
//       auto optimized_shader = ctx.compile("optimized", Kernel1D(optimized_fn));
//       auto enqueue_base = [&] { stream << baseline_shader(x, y).dispatch(n); };
//       auto enqueue_opt = [&] { stream << optimized_shader(x, y).dispatch(n); };
//       // ... pre-timing verification, set base.verified / opt.verified ...
//       base.bytes_moved = opt.bytes_moved = n * 8.0;
//       run_ab(ctx, enqueue_base, enqueue_opt, base, opt); // skip in --verify-only or if unverified
//       // ... post-timing verification (fresh uploads / canaries) ...
//   }
//   register_case(BenchCase{"my_case", "description", "source_ref",
//                           Expectation::Any, my_case});

#include <luisa/backends/ext/debug_capture_ext.hpp>
#include <luisa/core/logging.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/dsl/builtin.h>
#include <luisa/dsl/func.h>
#include <luisa/dsl/shared.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/rhi/resource.h>
#include <luisa/runtime/stream.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <numeric>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

namespace luisa::test::ab {

using namespace luisa;
using namespace luisa::compute;

// ---------------------------------------------------------------------------
// Constants and small utilities
// ---------------------------------------------------------------------------

inline constexpr const char *kHarnessName = "benchmark_ab_harness";
inline constexpr const char *kShaderPrefix = "lc_ab_";
inline constexpr int kMinIterations = 5;
inline constexpr int kMaxAutoBatch = 512;
inline constexpr double kAutoBatchTargetMs = 30.0;
inline constexpr uint32_t kBootstrapSamples = 2000u;
inline constexpr double kWinFractionThreshold = 0.65;

/// Sanitize an arbitrary string into [A-Za-z0-9_]+ (empty -> "unnamed").
[[nodiscard]] inline std::string sanitize_identifier(std::string_view text) noexcept {
    std::string out;
    out.reserve(text.size());
    for (char c : text) {
        auto uc = static_cast<unsigned char>(c);
        bool ok = (uc >= 'a' && uc <= 'z') ||
                  (uc >= 'A' && uc <= 'Z') ||
                  (uc >= '0' && uc <= '9') ||
                  uc == '_';
        out.push_back(ok ? c : '_');
    }
    if (out.empty()) { out = "unnamed"; }
    return out;
}

/// JSON string escaping (no surrounding quotes).
[[nodiscard]] inline std::string json_escape(std::string_view s) noexcept {
    std::string out;
    out.reserve(s.size() + 8u);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x",
                                  static_cast<unsigned>(static_cast<unsigned char>(c)));
                    out += buf;
                } else {
                    out.push_back(c);
                }
                break;
        }
    }
    return out;
}

/// CSV field quoting (always quotes; doubles internal quotes).
[[nodiscard]] inline std::string csv_quote(std::string_view s) noexcept {
    std::string out;
    out.reserve(s.size() + 2u);
    out.push_back('"');
    for (char c : s) {
        if (c == '"') { out.push_back('"'); }
        out.push_back(c);
    }
    out.push_back('"');
    return out;
}

/// UTC timestamp in ISO-8601 form (e.g. 2026-01-02T03:04:05Z).
[[nodiscard]] inline std::string timestamp_utc() noexcept {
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
    return std::string{buffer};
}

/// Git revision override (LUISA_GIT_REV) or "unknown".
[[nodiscard]] inline std::string git_rev() noexcept {
    if (auto *env = std::getenv("LUISA_GIT_REV"); env != nullptr && env[0] != '\0') {
        return std::string{env};
    }
    return "unknown";
}

/// Linear-interpolated percentile over a sorted vector (q in [0, 1]).
[[nodiscard]] inline double percentile_sorted(const std::vector<double> &sorted, double q) noexcept {
    if (sorted.empty()) { return 0.0; }
    if (sorted.size() == 1u) { return sorted.front(); }
    auto pos = q * static_cast<double>(sorted.size() - 1u);
    auto lo = static_cast<size_t>(std::floor(std::max(0.0, pos)));
    auto hi = static_cast<size_t>(std::ceil(std::min(static_cast<double>(sorted.size() - 1u), pos)));
    if (lo == hi) { return sorted[lo]; }
    auto t = pos - static_cast<double>(lo);
    return sorted[lo] * (1.0 - t) + sorted[hi] * t;
}

/// splitmix32 hash; deterministic across platforms and runs.
[[nodiscard]] inline uint32_t splitmix32(uint32_t x) noexcept {
    x += 0x9e3779b9u;
    x = (x ^ (x >> 16u)) * 0x85ebca6bu;
    x = (x ^ (x >> 13u)) * 0xc2b2ae35u;
    return x ^ (x >> 16u);
}

/// Deterministic PRNG step used by the paired bootstrap and hash fills.
[[nodiscard]] inline uint32_t next_random(uint32_t &state) noexcept {
    state = splitmix32(state);
    return state;
}

// ---------------------------------------------------------------------------
// Options and CLI parsing
// ---------------------------------------------------------------------------

struct Options {
    std::string backend;              // argv[1]; empty only allowed with --list
    bool list{false};                 // --list: print registered cases, no device
    bool all_cases{true};             // --case omitted or "all"
    std::vector<std::string> cases;   // --case a,b,c
    int warmup{5};                    // --warmup N (interleaved warmup pairs)
    int iterations{21};               // --iterations N (paired samples, >= 5)
    int batch{0};                     // --batch N (0 = auto-calibrate, clamped [1,512])
    double threshold_pct{5.0};        // --threshold PCT (promotion threshold)
    std::string json_path;            // --json PATH (or "-" for stdout)
    std::string csv_path;             // --csv PATH (append; header when new/empty)
    std::string stats_dir;            // --stats-dir DIR (per-arm ShaderOption stats JSON)
    std::string artifact_dir;         // --artifact-dir DIR (LUISA_SHADER_MANIFEST)
    bool verify_only{false};          // --verify-only (skip timing)
    bool profile_scope{false};        // --profile-scope (DebugCaptureExt around steady state)
    bool debug_info{false};           // --debug-info (ShaderOption::enable_debug_info)
    int device_index{-1};             // --device-index N (-1 = pick discrete GPU)
};

inline void print_usage(const char *exe) noexcept {
    auto name = (exe != nullptr && exe[0] != '\0') ? exe : kHarnessName;
    std::fprintf(
        stderr,
        "Usage: %s <backend> [options]\n"
        "       %s --list\n"
        "\n"
        "Paired A/B optimization benchmark harness: interleaved baseline/optimized\n"
        "timing with shared batch size, paired bootstrap statistics, and correctness\n"
        "gates before and after timing.\n"
        "\n"
        "<backend>             cuda, dx, vk, fallback, ... (required unless --list)\n"
        "Options:\n"
        "  --list              list registered cases and exit (no device created)\n"
        "  --case NAME[,NAME]  run only the named case(s); 'all' selects everything\n"
        "  --warmup N          interleaved warmup pairs (default 5)\n"
        "  --iterations N      paired samples, must be >= %d (default 21)\n"
        "  --batch N           dispatches per timed sample; 0 = auto-calibrate\n"
        "                      (~%.0f ms/sample, clamped to [1, %d]) (default 0)\n"
        "  --threshold PCT     promotion threshold in percent (default 5.0)\n"
        "  --json PATH         write the full JSON report ('-' = stdout)\n"
        "  --csv PATH          append summary CSV rows (header written when new)\n"
        "  --stats-dir DIR     write per-arm ShaderOption stats JSONs to\n"
        "                      DIR/<case>_<arm>.json\n"
        "  --artifact-dir DIR  set LUISA_SHADER_MANIFEST=DIR before device creation\n"
        "  --verify-only       run correctness checks only, skip timing\n"
        "  --profile-scope     bracket one steady-state dispatch per arm with\n"
        "                      DebugCaptureExt; sets LUISA_PROFILE_MARKERS=1 if unset\n"
        "  --debug-info        compile shaders with ShaderOption::enable_debug_info\n"
        "  --device-index N    select a specific device (default: first discrete GPU)\n"
        "  --quick             shortcut for --warmup 2 --iterations 7\n",
        name, name, kMinIterations, kAutoBatchTargetMs, kMaxAutoBatch);
}

/// Parse CLI arguments into `opt`. Returns false on any usage error; prints the
/// usage text when the backend argument is missing.
inline bool parse_options(int argc, char *argv[], Options &opt) {
    opt = Options{};
    const char *exe = (argc > 0 && argv != nullptr && argv[0] != nullptr) ? argv[0] : kHarnessName;
    if (argc <= 1 || argv == nullptr || argv[1] == nullptr || argv[1][0] == '\0') {
        std::fprintf(stderr, "error: missing <backend> argument\n");
        print_usage(exe);
        return false;
    }
    int first_option = 1;
    if (argv[1][0] != '-') {
        opt.backend = argv[1];
        first_option = 2;
    }
    auto need_value = [&](int &idx, const char *flag) -> const char * {
        if (idx + 1 >= argc) {
            std::fprintf(stderr, "error: %s requires a value\n", flag);
            return nullptr;
        }
        return argv[++idx];
    };
    auto parse_int_value = [](const char *text, int &out) noexcept -> bool {
        if (text == nullptr || *text == '\0') { return false; }
        char *end = nullptr;
        auto value = std::strtol(text, &end, 10);
        if (end == text || end == nullptr || *end != '\0') { return false; }
        if (value < -2147483647L - 1L || value > 2147483647L) { return false; }
        out = static_cast<int>(value);
        return true;
    };
    auto parse_double_value = [](const char *text, double &out) noexcept -> bool {
        if (text == nullptr || *text == '\0') { return false; }
        char *end = nullptr;
        auto value = std::strtod(text, &end);
        if (end == text || end == nullptr || *end != '\0' || !std::isfinite(value)) { return false; }
        out = value;
        return true;
    };
    for (int argi = first_option; argi < argc; ++argi) {
        std::string_view arg{argv[argi]};
        if (arg == "--list") {
            opt.list = true;
        } else if (arg == "--case") {
            auto value = need_value(argi, "--case");
            if (value == nullptr) { return false; }
            std::vector<std::string> tokens;
            std::stringstream ss{value};
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (!item.empty()) { tokens.push_back(item); }
            }
            bool select_all = false;
            for (auto &&token : tokens) {
                if (token == "all") { select_all = true; }
            }
            if (select_all) {
                opt.all_cases = true;
                opt.cases.clear();
            } else {
                if (opt.all_cases) {
                    opt.all_cases = false;
                    opt.cases.clear();
                }
                for (auto &&token : tokens) { opt.cases.push_back(token); }
            }
        } else if (arg == "--warmup") {
            auto value = need_value(argi, "--warmup");
            if (value == nullptr || !parse_int_value(value, opt.warmup)) {
                std::fprintf(stderr, "error: invalid --warmup value\n");
                return false;
            }
        } else if (arg == "--iterations") {
            auto value = need_value(argi, "--iterations");
            if (value == nullptr || !parse_int_value(value, opt.iterations)) {
                std::fprintf(stderr, "error: invalid --iterations value\n");
                return false;
            }
        } else if (arg == "--batch") {
            auto value = need_value(argi, "--batch");
            if (value == nullptr || !parse_int_value(value, opt.batch)) {
                std::fprintf(stderr, "error: invalid --batch value\n");
                return false;
            }
        } else if (arg == "--threshold") {
            auto value = need_value(argi, "--threshold");
            if (value == nullptr || !parse_double_value(value, opt.threshold_pct)) {
                std::fprintf(stderr, "error: invalid --threshold value\n");
                return false;
            }
        } else if (arg == "--json") {
            auto value = need_value(argi, "--json");
            if (value == nullptr) { return false; }
            opt.json_path = value;
        } else if (arg == "--csv") {
            auto value = need_value(argi, "--csv");
            if (value == nullptr) { return false; }
            opt.csv_path = value;
        } else if (arg == "--stats-dir") {
            auto value = need_value(argi, "--stats-dir");
            if (value == nullptr) { return false; }
            opt.stats_dir = value;
        } else if (arg == "--artifact-dir") {
            auto value = need_value(argi, "--artifact-dir");
            if (value == nullptr) { return false; }
            opt.artifact_dir = value;
        } else if (arg == "--verify-only") {
            opt.verify_only = true;
        } else if (arg == "--profile-scope") {
            opt.profile_scope = true;
        } else if (arg == "--debug-info") {
            opt.debug_info = true;
        } else if (arg == "--device-index") {
            auto value = need_value(argi, "--device-index");
            if (value == nullptr || !parse_int_value(value, opt.device_index)) {
                std::fprintf(stderr, "error: invalid --device-index value\n");
                return false;
            }
        } else if (arg == "--quick") {
            opt.warmup = 2;
            opt.iterations = 7;
        } else {
            std::fprintf(stderr, "error: unknown option '%s'\n", argv[argi]);
            return false;
        }
    }
    if (opt.iterations < kMinIterations) {
        std::fprintf(stderr, "error: --iterations must be >= %d (got %d)\n",
                     kMinIterations, opt.iterations);
        return false;
    }
    if (opt.warmup < 0) {
        std::fprintf(stderr, "error: --warmup must be >= 0\n");
        return false;
    }
    if (opt.batch < 0) {
        std::fprintf(stderr, "error: --batch must be >= 0 (0 = auto-calibrate)\n");
        return false;
    }
    if (opt.threshold_pct < 0.0) {
        std::fprintf(stderr, "error: --threshold must be >= 0\n");
        return false;
    }
    if (!opt.list && opt.backend.empty()) {
        std::fprintf(stderr, "error: missing <backend> argument\n");
        print_usage(exe);
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Summary statistics
// ---------------------------------------------------------------------------

struct Stats {
    double min_ms{0.0};
    double p10_ms{0.0};
    double p25_ms{0.0};
    double median_ms{0.0};
    double p75_ms{0.0};
    double p90_ms{0.0};
    double max_ms{0.0};
    double mean_ms{0.0};
    double stddev_ms{0.0};      // sample standard deviation (n - 1)
    double dispersion_pct{0.0}; // (p90 - p10) / median * 100
    size_t count{0u};
};

/// Summarize per-dispatch millisecond samples (linear-interpolated percentiles).
[[nodiscard]] inline Stats summarize(std::vector<double> ms) noexcept {
    Stats s{};
    s.count = ms.size();
    if (ms.empty()) { return s; }
    std::sort(ms.begin(), ms.end());
    s.min_ms = ms.front();
    s.max_ms = ms.back();
    s.p10_ms = percentile_sorted(ms, 0.10);
    s.p25_ms = percentile_sorted(ms, 0.25);
    s.median_ms = percentile_sorted(ms, 0.50);
    s.p75_ms = percentile_sorted(ms, 0.75);
    s.p90_ms = percentile_sorted(ms, 0.90);
    double sum = 0.0;
    for (auto v : ms) { sum += v; }
    s.mean_ms = sum / static_cast<double>(ms.size());
    if (ms.size() > 1u) {
        double acc = 0.0;
        for (auto v : ms) {
            auto d = v - s.mean_ms;
            acc += d * d;
        }
        s.stddev_ms = std::sqrt(acc / static_cast<double>(ms.size() - 1u));
    }
    s.dispersion_pct = s.median_ms > 0.0 ?
                           (s.p90_ms - s.p10_ms) / s.median_ms * 100.0 :
                           0.0;
    return s;
}

// ---------------------------------------------------------------------------
// Paired A/B comparison and verdict
// ---------------------------------------------------------------------------

enum class Verdict {
    IMPROVED,     // optimized is faster with a significant 95% CI
    REGRESSED,    // optimized is slower with a significant 95% CI
    NEUTRAL,      // 95% CI lies entirely within [-threshold, +threshold]
    INCONCLUSIVE, // noise too large to tell
    INVALID,      // at least one arm failed correctness (before or after timing)
};

[[nodiscard]] inline const char *verdict_name(Verdict v) noexcept {
    switch (v) {
        case Verdict::IMPROVED: return "IMPROVED";
        case Verdict::REGRESSED: return "REGRESSED";
        case Verdict::NEUTRAL: return "NEUTRAL";
        case Verdict::INCONCLUSIVE: return "INCONCLUSIVE";
        case Verdict::INVALID: return "INVALID";
    }
    return "INCONCLUSIVE";
}

struct CompareResult {
    Verdict verdict{Verdict::INCONCLUSIVE};
    size_t n_pairs{0u};
    double base_median_ms{0.0};
    double opt_median_ms{0.0};
    double speedup{0.0};                    // median(base) / median(opt)
    double improvement_pct{0.0};            // (1 - median(opt)/median(base)) * 100
    double improvement_ci_low_pct{0.0};     // 95% CI low of the mean log-ratio, mapped to %
    double improvement_ci_high_pct{0.0};    // 95% CI high of the mean log-ratio, mapped to %
    double speedup_ci_low{0.0};             // exp(CI low of mean log-ratio)
    double speedup_ci_high{0.0};            // exp(CI high of mean log-ratio)
    double mean_log_ratio{0.0};             // mean of log(base_ms[i] / opt_ms[i])
    double win_fraction{0.0};               // fraction of pairs with opt_ms < base_ms
    double worst_pair_improvement_pct{0.0}; // min over pairs of (1 - opt/base) * 100
    double best_pair_improvement_pct{0.0};  // max over pairs of (1 - opt/base) * 100
    double threshold_pct{5.0};
    uint32_t bootstrap_samples{0u};
    bool base_verified{true};
    bool opt_verified{true};
};

/// Compare interleaved paired samples (base_ms[i], opt_ms[i]) collected in the
/// same sample index order. The 95% CI is a deterministic paired bootstrap over
/// the per-pair log-ratio (speedup) of the mean.
///
/// Verdict rules:
///   INVALID      if either arm failed correctness (before or after timing).
///   IMPROVED     improvement_pct >= threshold AND CI low > 0 AND win_fraction >= 0.65.
///   REGRESSED    improvement_pct <= -threshold AND CI high < 0.
///   NEUTRAL      CI entirely within [-threshold_pct, +threshold_pct].
///   INCONCLUSIVE otherwise.
[[nodiscard]] inline CompareResult compare_paired(const std::vector<double> &base_ms,
                                                  const std::vector<double> &opt_ms,
                                                  double threshold_pct = 5.0,
                                                  bool base_verified = true,
                                                  bool opt_verified = true) noexcept {
    CompareResult r{};
    r.threshold_pct = threshold_pct;
    r.base_verified = base_verified;
    r.opt_verified = opt_verified;
    auto n = std::min(base_ms.size(), opt_ms.size());
    if (n == 0u) {
        r.verdict = (!base_verified || !opt_verified) ? Verdict::INVALID : Verdict::INCONCLUSIVE;
        return r;
    }
    std::vector<double> base_sorted(base_ms.begin(), base_ms.begin() + static_cast<std::ptrdiff_t>(n));
    std::vector<double> opt_sorted(opt_ms.begin(), opt_ms.begin() + static_cast<std::ptrdiff_t>(n));
    std::sort(base_sorted.begin(), base_sorted.end());
    std::sort(opt_sorted.begin(), opt_sorted.end());
    r.base_median_ms = percentile_sorted(base_sorted, 0.5);
    r.opt_median_ms = percentile_sorted(opt_sorted, 0.5);
    if (r.base_median_ms > 0.0 && r.opt_median_ms > 0.0) {
        r.speedup = r.base_median_ms / r.opt_median_ms;
        r.improvement_pct = (1.0 - r.opt_median_ms / r.base_median_ms) * 100.0;
    }
    std::vector<double> log_ratios;
    log_ratios.reserve(n);
    uint64_t wins = 0u;
    double worst = 1e300;
    double best = -1e300;
    for (size_t i = 0u; i < n; ++i) {
        double b = base_ms[i];
        double o = opt_ms[i];
        if (!(b > 0.0) || !(o > 0.0) || !std::isfinite(b) || !std::isfinite(o)) { continue; }
        log_ratios.push_back(std::log(b / o));
        if (o < b) { ++wins; }
        double imp = (1.0 - o / b) * 100.0;
        worst = std::min(worst, imp);
        best = std::max(best, imp);
    }
    r.n_pairs = log_ratios.size();
    if (r.n_pairs == 0u) {
        r.verdict = (!base_verified || !opt_verified) ? Verdict::INVALID : Verdict::INCONCLUSIVE;
        return r;
    }
    r.win_fraction = static_cast<double>(wins) / static_cast<double>(r.n_pairs);
    r.worst_pair_improvement_pct = worst;
    r.best_pair_improvement_pct = best;
    double sum_lr = 0.0;
    for (auto v : log_ratios) { sum_lr += v; }
    r.mean_log_ratio = sum_lr / static_cast<double>(r.n_pairs);

    // Deterministic paired bootstrap over the per-pair log-ratio mean.
    r.bootstrap_samples = kBootstrapSamples;
    std::vector<double> boot;
    boot.reserve(kBootstrapSamples);
    uint32_t rng = 0x9e3779b9u;
    auto pair_count = static_cast<uint32_t>(r.n_pairs);
    for (uint32_t bi = 0u; bi < kBootstrapSamples; ++bi) {
        double acc = 0.0;
        for (uint32_t i = 0u; i < pair_count; ++i) {
            auto idx = next_random(rng) % pair_count;
            acc += log_ratios[idx];
        }
        boot.push_back(acc / static_cast<double>(pair_count));
    }
    std::sort(boot.begin(), boot.end());
    auto lr_lo = percentile_sorted(boot, 0.025);
    auto lr_hi = percentile_sorted(boot, 0.975);
    r.speedup_ci_low = std::exp(lr_lo);
    r.speedup_ci_high = std::exp(lr_hi);
    // improvement(S) = (1 - 1/S) * 100 = (1 - exp(-log S)) * 100 (monotone in log S)
    r.improvement_ci_low_pct = (1.0 - std::exp(-lr_lo)) * 100.0;
    r.improvement_ci_high_pct = (1.0 - std::exp(-lr_hi)) * 100.0;

    if (!base_verified || !opt_verified) {
        r.verdict = Verdict::INVALID;
    } else if (r.improvement_pct >= threshold_pct &&
               r.improvement_ci_low_pct > 0.0 &&
               r.win_fraction >= kWinFractionThreshold) {
        r.verdict = Verdict::IMPROVED;
    } else if (r.improvement_pct <= -threshold_pct &&
               r.improvement_ci_high_pct < 0.0) {
        r.verdict = Verdict::REGRESSED;
    } else if (r.improvement_ci_low_pct >= -threshold_pct &&
               r.improvement_ci_high_pct <= threshold_pct) {
        r.verdict = Verdict::NEUTRAL;
    } else {
        r.verdict = Verdict::INCONCLUSIVE;
    }
    return r;
}

// ---------------------------------------------------------------------------
// Correctness helpers
// ---------------------------------------------------------------------------

struct VerifyReport {
    uint64_t mismatches{0u};
    double max_abs_error{0.0};
    double max_rel_error{0.0}; // abs(actual - expected) / max(1, abs(expected))
    size_t first_mismatch{static_cast<size_t>(-1)};
    size_t checked{0u};
    [[nodiscard]] bool ok() const noexcept { return mismatches == 0u; }
};

[[nodiscard]] inline std::string format_verify_report(const VerifyReport &r,
                                                      std::string_view label = {}) {
    std::ostringstream ss;
    if (!label.empty()) { ss << label << ": "; }
    if (r.ok()) {
        ss << "PASS (checked=" << r.checked
           << ", max_abs=" << r.max_abs_error
           << ", max_rel=" << r.max_rel_error << ")";
    } else {
        ss << "FAIL (mismatches=" << r.mismatches;
        if (r.first_mismatch != static_cast<size_t>(-1)) {
            ss << ", first@" << r.first_mismatch;
        }
        ss << ", max_abs=" << r.max_abs_error
           << ", max_rel=" << r.max_rel_error << ")";
    }
    return ss.str();
}

/// Element-wise comparison: an element fails when it is non-finite or
/// |actual - expected| > eps * max(1, |expected|). An empty `label` keeps the
/// check silent. Reports mismatch count, max abs/scaled-rel error, and first
/// mismatch index.
[[nodiscard]] inline VerifyReport verify_buffers_near(luisa::span<const float> actual,
                                                      luisa::span<const float> expected,
                                                      double eps,
                                                      std::string_view label = {}) noexcept {
    VerifyReport rep{};
    auto n = std::min(actual.size(), expected.size());
    rep.checked = n;
    if (actual.size() != expected.size()) {
        auto extra = actual.size() > expected.size() ?
                         actual.size() - expected.size() :
                         expected.size() - actual.size();
        rep.mismatches += static_cast<uint64_t>(extra);
        rep.first_mismatch = n;
    }
    for (size_t i = 0u; i < n; ++i) {
        double a = static_cast<double>(actual[i]);
        double e = static_cast<double>(expected[i]);
        double abs_err = std::abs(a - e);
        double scale = std::max(1.0, std::abs(e));
        double rel_err = abs_err / scale;
        rep.max_abs_error = std::max(rep.max_abs_error, std::isfinite(abs_err) ? abs_err : 1e300);
        rep.max_rel_error = std::max(rep.max_rel_error, std::isfinite(rel_err) ? rel_err : 1e300);
        bool bad = !std::isfinite(a) || !std::isfinite(e) || !(abs_err <= eps * scale);
        if (bad) {
            ++rep.mismatches;
            if (rep.first_mismatch == static_cast<size_t>(-1)) { rep.first_mismatch = i; }
        }
    }
    (void)label;
    return rep;
}

/// Bit-exact float comparison (with NaN treated as mismatch).
[[nodiscard]] inline VerifyReport verify_buffers_exact(luisa::span<const float> actual,
                                                       luisa::span<const float> expected,
                                                       std::string_view label = {}) noexcept {
    return verify_buffers_near(actual, expected, 0.0, label);
}

/// Fill a host float span with deterministic hash-derived values in [-1, 1)
/// (no rand()/RNG state; same seed -> identical data on every platform).
inline void fill_deterministic(luisa::span<float> data, uint32_t seed = 0u) noexcept {
    for (size_t i = 0u; i < data.size(); ++i) {
        auto lo = static_cast<uint32_t>(i & 0xffffffffu);
        auto hi = static_cast<uint32_t>(i >> 32u);
        auto h = splitmix32(seed ^ splitmix32(lo * 0x9e3779b9u + hi));
        // Take the top 24 bits for an exactly representable uniform in [0, 1).
        auto u = static_cast<float>(h >> 8u) * (1.0f / 16777216.0f);
        data[i] = u * 2.0f - 1.0f;
    }
}

template<typename T>
[[nodiscard]] inline std::vector<T> make_guard_pattern(size_t guard) noexcept {
    std::vector<T> pattern(guard);
    constexpr uint32_t kSentinelBits = 0x7fc00000u; // quiet NaN
    if constexpr (sizeof(T) == sizeof(uint32_t) && std::is_floating_point_v<T>) {
        T value = std::bit_cast<T>(kSentinelBits);
        std::fill(pattern.begin(), pattern.end(), value);
    } else {
        auto *bytes = reinterpret_cast<unsigned char *>(pattern.data());
        for (size_t i = 0u; i < guard * sizeof(T); ++i) {
            bytes[i] = static_cast<unsigned char>((kSentinelBits >> (8u * (i & 3u))) & 0xffu);
        }
    }
    return pattern;
}

/// Guarded buffer: allocates `n + 2 * guard` elements, surrounds the interior
/// with a NaN/sentinel pattern (0x7fc00000 for float), exposes the interior
/// view for kernel binding, and verifies the guard regions are untouched after
/// dispatch (catches out-of-bounds writes).
template<typename T>
class Canary {
    static_assert(std::is_trivially_copyable_v<T>,
                  "Canary<T> requires a trivially copyable element type");

public:
    static constexpr size_t kDefaultGuard = 64u;

private:
    Buffer<T> _buffer;
    size_t _n{0u};
    size_t _guard{0u};
    std::vector<T> _guard_pattern;
    std::vector<T> _staging;
    std::vector<T> _head_seen;
    std::vector<T> _tail_seen;

public:
    Canary(Device &device, size_t n, size_t guard = kDefaultGuard)
        : _buffer{device.create_buffer<T>(n + 2u * guard)},
          _n{n},
          _guard{guard},
          _guard_pattern{make_guard_pattern<T>(guard)},
          _staging(guard + n + guard),
          _head_seen(guard),
          _tail_seen(guard) {}

    [[nodiscard]] size_t size() const noexcept { return _n; }
    [[nodiscard]] size_t guard_size() const noexcept { return _guard; }
    /// Interior view (offset = guard, count = n) to pass to kernels.
    [[nodiscard]] auto view() const noexcept { return _buffer.view(_guard, _n); }
    [[nodiscard]] auto full_view() const noexcept { return _buffer.view(); }

    /// Upload `data` into the interior while (re)storing the guard sentinel.
    /// Returns false if `data.size() != size()`.
    bool upload(Stream &stream, luisa::span<const T> data) noexcept {
        if (data.size() != _n) { return false; }
        if (_guard > 0u) {
            std::memcpy(_staging.data(), _guard_pattern.data(), _guard * sizeof(T));
            std::memcpy(_staging.data() + _guard + _n, _guard_pattern.data(), _guard * sizeof(T));
        }
        if (_n > 0u) {
            std::memcpy(_staging.data() + _guard, data.data(), _n * sizeof(T));
        }
        stream << _buffer.copy_from(luisa::span{_staging});
        return true;
    }

    /// Download the interior into `out` (synchronizes the stream). Returns
    /// false if `out.size() != size()`.
    bool download(Stream &stream, luisa::span<T> out) noexcept {
        if (out.size() != _n) { return false; }
        stream << _buffer.view(_guard, _n).copy_to(out) << synchronize();
        return true;
    }

    /// Download and bit-check the guard regions against the sentinel pattern.
    [[nodiscard]] VerifyReport verify_guards(Stream &stream, std::string_view label = {}) noexcept {
        VerifyReport rep{};
        if (_guard == 0u) { return rep; }
        stream << _buffer.view(0u, _guard).copy_to(luisa::span{_head_seen})
               << _buffer.view(_guard + _n, _guard).copy_to(luisa::span{_tail_seen})
               << synchronize();
        auto check = [&](const std::vector<T> &seen, size_t base_index) {
            for (size_t i = 0u; i < _guard; ++i) {
                if (std::memcmp(&seen[i], &_guard_pattern[i], sizeof(T)) != 0) {
                    if (rep.first_mismatch == static_cast<size_t>(-1)) {
                        rep.first_mismatch = base_index + i;
                    }
                    ++rep.mismatches;
                }
                ++rep.checked;
            }
        };
        check(_head_seen, 0u);
        check(_tail_seen, _guard + _n);
        if (!label.empty() && !rep.ok()) {
            LUISA_WARNING("canary guard violation ({}): {} guard element(s) modified, first@{}",
                          label, rep.mismatches, rep.first_mismatch);
        }
        return rep;
    }
};

// ---------------------------------------------------------------------------
// Dispatch grid helpers (avoid exceeding the 65535 blocks/dimension limit)
//
// NOTE: Luisa's codegen returns early for threads with dispatch_id >=
// dispatch_size. Kernels that use sync_block() / Shared memory (or rely on all
// lanes of a block participating) must therefore be dispatched with whole
// blocks: round the thread count up to a multiple of the block size and guard
// the real data bound inside the kernel (`if (i < count)`).
// ---------------------------------------------------------------------------

struct GridSplit {
    uint32_t d1{0u};     // threads along x (multiple of block_size)
    uint32_t d2{0u};     // threads along y
    uint32_t blocks{0u}; // total blocks
};

/// 2D dispatch split so that no grid dimension exceeds 65535 blocks (DX/VK
/// limit) and d1 is a multiple of block_size.
[[nodiscard]] inline GridSplit make_grid_split(uint64_t n, uint32_t block_size) noexcept {
    auto bs = std::max<uint32_t>(block_size, 1u);
    const uint64_t max_threads_x = 65535ull * static_cast<uint64_t>(bs);
    uint32_t d2 = static_cast<uint32_t>((n + max_threads_x - 1u) / max_threads_x);
    if (d2 == 0u) { d2 = 1u; }
    uint32_t d1 = 0u;
    for (;;) {
        d1 = static_cast<uint32_t>((n + d2 - 1u) / d2);
        d1 = (d1 + bs - 1u) / bs * bs;
        if (d1 / bs <= 65535u) { break; }
        ++d2;
    }
    return GridSplit{d1, d2, (d1 / bs) * d2};
}

/// Flat 1D index for kernels launched with the 2D split above.
[[nodiscard]] inline auto linear_dispatch_id() noexcept {
    return dispatch_id().y * dispatch_size().x + dispatch_id().x;
}

// ---------------------------------------------------------------------------
// Case context, per-arm result, case registration
// ---------------------------------------------------------------------------

/// Deterministic, profiling-friendly shader name: "lc_ab_<case>_<arm>".
[[nodiscard]] inline std::string shader_name_for(std::string_view case_name,
                                                 std::string_view arm_name) noexcept {
    return std::string{kShaderPrefix} + sanitize_identifier(case_name) + "_" +
           sanitize_identifier(arm_name);
}

/// Per-arm shader stats JSON path: "<stats_dir>/<case>_<arm>.json".
/// Creates the directory (std::error_code overload) when non-empty.
[[nodiscard]] inline std::string stats_path_for(std::string_view stats_dir,
                                                std::string_view case_name,
                                                std::string_view arm_name) noexcept {
    if (stats_dir.empty()) { return {}; }
    std::error_code ec;
    std::filesystem::path dir{std::string{stats_dir}};
    std::filesystem::create_directories(dir, ec);
    auto file_name = sanitize_identifier(case_name) + "_" + sanitize_identifier(arm_name) + ".json";
    return (dir / file_name).generic_string();
}

/// Context handed to each benchmark case.
struct CaseContext {
    Device &device;
    Stream &stream;
    Options const &opt;
    std::string case_name;
    std::string arm_name{"baseline"};

    CaseContext(Device &device_, Stream &stream_, Options const &opt_,
                std::string case_name_, std::string arm_name_ = "baseline")
        : device{device_}, stream{stream_}, opt{opt_},
          case_name{std::move(case_name_)}, arm_name{std::move(arm_name_)} {}

    [[nodiscard]] std::string shader_name(std::string_view arm) const noexcept {
        return shader_name_for(case_name, arm);
    }
    [[nodiscard]] std::string stats_path(std::string_view arm) const noexcept {
        return stats_path_for(opt.stats_dir, case_name, arm);
    }
    /// ShaderOption with deterministic unique name and optional per-arm stats
    /// and debug-info settings.
    [[nodiscard]] ShaderOption make_shader_option(std::string_view arm) const noexcept {
        ShaderOption option{};
        option.name = luisa::string{shader_name(arm)};
        if (!opt.stats_dir.empty()) {
            option.stats_file_path = luisa::string{stats_path(arm)};
        }
        option.enable_debug_info = opt.debug_info;
        return option;
    }
    /// Compile a kernel for the named arm using make_shader_option(arm).
    template<typename Kernel>
    [[nodiscard]] auto compile(std::string_view arm, Kernel &&kernel) const {
        return device.compile(std::forward<Kernel>(kernel), make_shader_option(arm));
    }
};

/// Per-arm measurement/verification record. `bytes_moved` and `flops` are per
/// single dispatch; throughput is derived from the median sample.
struct ArmResult {
    bool verified{false};
    std::string correctness_detail;
    uint64_t dispatches{0u};
    double bytes_moved{0.0};
    double flops{0.0};
    uint32_t batch{0u};
    std::vector<double> samples_ms;
    Stats summary{};
    std::string shader_name;
    std::string stats_path;
    std::string symbol;
    std::string artifact_path;
    double throughput_gbps{0.0};
    double throughput_gflops{0.0};
};

/// Meta-expectation of a registered case (self-tests use the non-Any values).
enum class Expectation {
    Any,                   // genuine benchmark: correctness must pass, any verdict accepted
    Improved,              // positive control: verdict must be IMPROVED
    NeutralOrInconclusive, // null control: verdict must be NEUTRAL or INCONCLUSIVE
    Invalid,               // negative control: correctness failure must yield INVALID
};

[[nodiscard]] inline const char *expectation_name(Expectation e) noexcept {
    switch (e) {
        case Expectation::Any: return "any";
        case Expectation::Improved: return "improved";
        case Expectation::NeutralOrInconclusive: return "neutral_or_inconclusive";
        case Expectation::Invalid: return "invalid";
    }
    return "any";
}

struct BenchCase {
    std::string name;
    std::string description;
    std::string source_ref;
    Expectation expectation{Expectation::Any};
    std::function<void(CaseContext &, ArmResult &, ArmResult &)> run;
};

[[nodiscard]] inline std::vector<BenchCase> &case_registry() noexcept {
    static std::vector<BenchCase> cases;
    return cases;
}

inline void register_case(BenchCase bench_case) {
    case_registry().emplace_back(std::move(bench_case));
}

[[nodiscard]] inline const std::vector<BenchCase> &registered_cases() noexcept {
    return case_registry();
}

// ---------------------------------------------------------------------------
// Paired A/B timing runner
// ---------------------------------------------------------------------------

[[nodiscard]] inline double elapsed_ms(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
}

/// Time `batch` back-to-back dispatches and return ms/dispatch. Synchronizes
/// immediately before starting and after the last enqueue so the sample covers
/// host submission overlap plus GPU execution of the whole batch.
template<typename Enqueue>
[[nodiscard]] inline double time_dispatch_batch(Stream &stream, uint32_t batch,
                                                Enqueue &&enqueue) noexcept {
    auto count = std::max(batch, 1u);
    stream.synchronize();
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0u; i < count; ++i) { enqueue(); }
    stream.synchronize();
    return elapsed_ms(t0) / static_cast<double>(count);
}

/// Bracket one steady-state dispatch with DebugCaptureExt (warns and runs the
/// dispatch untraced if the backend does not expose the extension).
template<typename Enqueue>
inline void profile_scope_dispatch(Device &device, Stream &stream,
                                   std::string_view label, Enqueue &&enqueue) noexcept {
    auto *ext = device.extension<DebugCaptureExt>();
    if (ext == nullptr) {
        LUISA_WARNING("--profile-scope requested, but DebugCaptureExt is unavailable on this backend.");
        enqueue();
        stream.synchronize();
        return;
    }
    DebugCaptureOption option{};
    auto scope = ext->create_scope(label, stream, option);
    ext->start_capture(scope);
    enqueue();
    stream.synchronize();
    ext->stop_capture();
}

namespace detail {

template<typename F_base, typename F_opt>
inline void run_paired_timing_impl(Device *device, Stream &stream,
                                   F_base &&enqueue_base, F_opt &&enqueue_opt,
                                   Options const &options,
                                   ArmResult &base, ArmResult &optimized) {
    stream.synchronize();

    // Warmup: interleaved pairs, alternating order to cancel drift.
    auto warmup = std::max(0, options.warmup);
    for (int w = 0; w < warmup; ++w) {
        if ((w & 1) == 0) {
            enqueue_base();
            enqueue_opt();
        } else {
            enqueue_opt();
            enqueue_base();
        }
    }
    stream.synchronize();

    // Shared batch size: BOTH arms always use the exact same dispatch count.
    uint32_t batch = 1u;
    if (options.batch > 0) {
        batch = static_cast<uint32_t>(options.batch);
    } else {
        auto base_single = time_dispatch_batch(stream, 1u, enqueue_base);
        auto opt_single = time_dispatch_batch(stream, 1u, enqueue_opt);
        auto slowest = std::max(base_single, opt_single);
        if (!(slowest > 0.0) || !std::isfinite(slowest)) { slowest = 1.0; }
        auto target = std::round(kAutoBatchTargetMs / slowest);
        if (!std::isfinite(target) || target < 1.0) { target = 1.0; }
        if (target > static_cast<double>(kMaxAutoBatch)) { target = static_cast<double>(kMaxAutoBatch); }
        batch = static_cast<uint32_t>(target);
    }

    auto iterations = std::max(1, options.iterations);
    base.samples_ms.clear();
    optimized.samples_ms.clear();
    base.samples_ms.reserve(static_cast<size_t>(iterations));
    optimized.samples_ms.reserve(static_cast<size_t>(iterations));

    for (int s = 0; s < iterations; ++s) {
        double base_ms = 0.0;
        double opt_ms = 0.0;
        if ((s & 1) == 0) {
            base_ms = time_dispatch_batch(stream, batch, enqueue_base);
            opt_ms = time_dispatch_batch(stream, batch, enqueue_opt);
        } else {
            opt_ms = time_dispatch_batch(stream, batch, enqueue_opt);
            base_ms = time_dispatch_batch(stream, batch, enqueue_base);
        }
        base.samples_ms.push_back(base_ms);
        optimized.samples_ms.push_back(opt_ms);
    }

    base.batch = batch;
    optimized.batch = batch;
    auto dispatches = static_cast<uint64_t>(batch) * static_cast<uint64_t>(iterations);
    base.dispatches = dispatches;
    optimized.dispatches = dispatches;
    base.summary = summarize(base.samples_ms);
    optimized.summary = summarize(optimized.samples_ms);
    auto fill_throughput = [](ArmResult &arm) {
        arm.throughput_gbps = 0.0;
        arm.throughput_gflops = 0.0;
        if (arm.summary.median_ms > 0.0) {
            auto seconds = arm.summary.median_ms * 1e-3;
            if (arm.bytes_moved > 0.0) { arm.throughput_gbps = arm.bytes_moved / seconds / 1e9; }
            if (arm.flops > 0.0) { arm.throughput_gflops = arm.flops / seconds / 1e9; }
        }
    };
    fill_throughput(base);
    fill_throughput(optimized);

    if (options.profile_scope && device != nullptr) {
        auto scope_label = [](const ArmResult &arm, const char *fallback) {
            return arm.shader_name.empty() ? std::string{fallback} :
                                             arm.shader_name + "_scope";
        };
        profile_scope_dispatch(*device, stream, scope_label(base, "lc_ab_baseline"),
                               enqueue_base);
        profile_scope_dispatch(*device, stream, scope_label(optimized, "lc_ab_optimized"),
                               enqueue_opt);
    }
}

}// namespace detail

/// Reusable paired A/B timing runner (stream-only form; does not run
/// --profile-scope because DebugCaptureExt needs the Device).
///
/// - Drains the stream before warmup.
/// - Runs `opt.warmup` interleaved warmup pairs with alternating order.
/// - If `opt.batch == 0`, auto-calibrates ONE shared batch size from single
///   dispatch probes of both arms (target ~30 ms/sample, clamped [1, 512]).
/// - Runs `opt.iterations` paired samples, alternating A/B order every sample
///   (even s: base then opt; odd s: opt then base) to cancel drift.
/// - Fills samples_ms, summary, dispatches, batch, throughput on both arms.
///   Does NOT touch `verified` / `correctness_detail` / `shader_name`.
template<typename F_base, typename F_opt>
inline void run_paired_timing(Stream &stream,
                              F_base &&enqueue_base, F_opt &&enqueue_opt,
                              Options const &options,
                              ArmResult &base, ArmResult &optimized) {
    detail::run_paired_timing_impl(nullptr, stream,
                                   std::forward<F_base>(enqueue_base),
                                   std::forward<F_opt>(enqueue_opt),
                                   options, base, optimized);
}

/// Device-aware form of run_paired_timing; also brackets one steady-state
/// dispatch per arm with DebugCaptureExt when `--profile-scope` is set.
template<typename F_base, typename F_opt>
inline void run_paired_timing(Device &device, Stream &stream,
                              F_base &&enqueue_base, F_opt &&enqueue_opt,
                              Options const &options,
                              ArmResult &base, ArmResult &optimized) {
    detail::run_paired_timing_impl(&device, stream,
                                   std::forward<F_base>(enqueue_base),
                                   std::forward<F_opt>(enqueue_opt),
                                   options, base, optimized);
}

/// Case-facing helper: skips timing under `--verify-only` and when either arm
/// has already failed pre-timing verification (so known-broken kernels are not
/// dispatched in a timed loop). Cases must set base.verified / opt.verified
/// before calling run_ab.
template<typename F_base, typename F_opt>
inline void run_ab(CaseContext &ctx,
                   F_base &&enqueue_base, F_opt &&enqueue_opt,
                   ArmResult &base, ArmResult &optimized) {
    if (ctx.opt.verify_only) { return; }
    if (!base.verified || !optimized.verified) { return; }
    run_paired_timing(ctx.device, ctx.stream,
                      std::forward<F_base>(enqueue_base),
                      std::forward<F_opt>(enqueue_opt),
                      ctx.opt, base, optimized);
}

// ---------------------------------------------------------------------------
// Reports, JSON/CSV writers, shader manifest lookup
// ---------------------------------------------------------------------------

struct CaseReport {
    std::string name;
    std::string description;
    std::string source_ref;
    Expectation expectation{Expectation::Any};
    ArmResult baseline;
    ArmResult optimized;
    CompareResult compare;
    bool meta_ok{false};
    bool meta_evaluated{true};
    std::string meta_detail;
};

struct MetaCheckResult {
    bool ok{false};
    bool evaluated{true};
    std::string detail;
};

/// Check a case's meta-expectation against its correctness flags and verdict.
/// In --verify-only mode, verdict-based expectations are marked not evaluated
/// and pass as long as correctness checks behave as expected.
[[nodiscard]] inline MetaCheckResult evaluate_expectation(Expectation exp,
                                                          bool verify_only,
                                                          const CaseReport &rep) {
    MetaCheckResult r{};
    bool both_verified = rep.baseline.verified && rep.optimized.verified;
    switch (exp) {
        case Expectation::Any:
            if (!both_verified) {
                r.ok = false;
                r.detail = "correctness check failed";
            } else {
                r.ok = true;
                r.detail = verify_only ? "correctness verified (timing skipped)" :
                                         "correctness verified";
            }
            break;
        case Expectation::Improved:
            if (!both_verified) {
                r.ok = false;
                r.detail = "correctness check failed";
            } else if (verify_only) {
                r.ok = true;
                r.evaluated = false;
                r.detail = "verify-only: improvement expectation not evaluated";
            } else if (rep.compare.verdict == Verdict::IMPROVED) {
                r.ok = true;
                r.detail = "verdict IMPROVED as expected";
            } else {
                r.ok = false;
                r.detail = std::string{"expected IMPROVED, got "} +
                           verdict_name(rep.compare.verdict);
            }
            break;
        case Expectation::NeutralOrInconclusive:
            if (!both_verified) {
                r.ok = false;
                r.detail = "correctness check failed";
            } else if (verify_only) {
                r.ok = true;
                r.evaluated = false;
                r.detail = "verify-only: neutral expectation not evaluated";
            } else if (rep.compare.verdict == Verdict::NEUTRAL ||
                       rep.compare.verdict == Verdict::INCONCLUSIVE) {
                r.ok = true;
                r.detail = std::string{"verdict "} + verdict_name(rep.compare.verdict) +
                           " as expected (no false IMPROVED)";
            } else {
                r.ok = false;
                r.detail = std::string{"expected NEUTRAL or INCONCLUSIVE, got "} +
                           verdict_name(rep.compare.verdict);
            }
            break;
        case Expectation::Invalid:
            if (both_verified) {
                r.ok = false;
                r.detail = "expected a correctness failure, but both arms verified";
            } else {
                r.ok = true;
                r.detail = "correctness failure correctly rejected as INVALID";
            }
            break;
    }
    return r;
}

/// Find a shader's manifest entry in `<artifact_dir>/shaders.jsonl`.
[[nodiscard]] inline std::string find_json_string(std::string_view line,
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

[[nodiscard]] inline std::pair<std::string, std::string> lookup_manifest_entry(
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

inline void write_json_string(std::ostream &out, std::string_view s) {
    out << '"' << json_escape(s) << '"';
}

inline void write_stats_json(std::ostream &out, const Stats &s) {
    out << "{"
        << "\"count\": " << s.count
        << ", \"min_ms\": " << s.min_ms
        << ", \"p10_ms\": " << s.p10_ms
        << ", \"p25_ms\": " << s.p25_ms
        << ", \"median_ms\": " << s.median_ms
        << ", \"p75_ms\": " << s.p75_ms
        << ", \"p90_ms\": " << s.p90_ms
        << ", \"max_ms\": " << s.max_ms
        << ", \"mean_ms\": " << s.mean_ms
        << ", \"stddev_ms\": " << s.stddev_ms
        << ", \"dispersion_pct\": " << s.dispersion_pct
        << "}";
}

inline void write_arm_json(std::ostream &out, const ArmResult &arm, const char *indent) {
    out << indent << "{\n";
    out << indent << "  \"shader_name\": \"" << json_escape(arm.shader_name) << "\",\n";
    out << indent << "  \"verified\": " << (arm.verified ? "true" : "false") << ",\n";
    out << indent << "  \"correctness_detail\": \"" << json_escape(arm.correctness_detail) << "\",\n";
    out << indent << "  \"dispatches\": " << arm.dispatches << ",\n";
    out << indent << "  \"batch\": " << arm.batch << ",\n";
    out << indent << "  \"bytes_moved\": " << arm.bytes_moved << ",\n";
    out << indent << "  \"flops\": " << arm.flops << ",\n";
    out << indent << "  \"throughput_gbps\": " << arm.throughput_gbps << ",\n";
    out << indent << "  \"throughput_gflops\": " << arm.throughput_gflops << ",\n";
    out << indent << "  \"stats_path\": \"" << json_escape(arm.stats_path) << "\",\n";
    out << indent << "  \"symbol\": \"" << json_escape(arm.symbol) << "\",\n";
    out << indent << "  \"artifact_path\": \"" << json_escape(arm.artifact_path) << "\",\n";
    out << indent << "  \"stats\": ";
    write_stats_json(out, arm.summary);
    out << ",\n";
    out << indent << "  \"samples_ms\": [";
    for (size_t i = 0u; i < arm.samples_ms.size(); ++i) {
        if (i > 0u) { out << ", "; }
        out << arm.samples_ms[i];
    }
    out << "]\n";
    out << indent << "}";
}

/// Write the full JSON report (schema 1).
inline void write_report_json(std::ostream &out, const Options &opt,
                              std::string_view backend, std::string_view device_name,
                              std::string_view driver,
                              const std::vector<CaseReport> &reports) {
    out << std::setprecision(10);
    out << "{\n";
    out << "  \"schema\": 1,\n";
    out << "  \"tool\": \"" << kHarnessName << "\",\n";
    out << "  \"backend\": \"" << json_escape(backend) << "\",\n";
    out << "  \"device_name\": \"" << json_escape(device_name) << "\",\n";
    out << "  \"driver\": \"" << json_escape(driver) << "\",\n";
    out << "  \"git_rev\": \"" << json_escape(git_rev()) << "\",\n";
    out << "  \"timestamp\": \"" << timestamp_utc() << "\",\n";
    out << "  \"options\": {\n";
    out << "    \"warmup\": " << opt.warmup << ",\n";
    out << "    \"iterations\": " << opt.iterations << ",\n";
    out << "    \"batch\": " << opt.batch << ",\n";
    out << "    \"threshold_pct\": " << opt.threshold_pct << ",\n";
    out << "    \"verify_only\": " << (opt.verify_only ? "true" : "false") << ",\n";
    out << "    \"profile_scope\": " << (opt.profile_scope ? "true" : "false") << ",\n";
    out << "    \"debug_info\": " << (opt.debug_info ? "true" : "false") << ",\n";
    out << "    \"stats_dir\": \"" << json_escape(opt.stats_dir) << "\",\n";
    out << "    \"artifact_dir\": \"" << json_escape(opt.artifact_dir) << "\",\n";
    out << "    \"cases\": [";
    if (opt.all_cases || opt.cases.empty()) {
        out << "\"all\"";
    } else {
        for (size_t i = 0u; i < opt.cases.size(); ++i) {
            if (i > 0u) { out << ", "; }
            write_json_string(out, opt.cases[i]);
        }
    }
    out << "]\n";
    out << "  },\n";
    out << "  \"cases\": [\n";
    for (size_t ci = 0u; ci < reports.size(); ++ci) {
        auto &&r = reports[ci];
        out << "    {\n";
        out << "      \"name\": \"" << json_escape(r.name) << "\",\n";
        out << "      \"description\": \"" << json_escape(r.description) << "\",\n";
        out << "      \"source_ref\": \"" << json_escape(r.source_ref) << "\",\n";
        out << "      \"expectation\": \"" << expectation_name(r.expectation) << "\",\n";
        out << "      \"verdict\": \"" << verdict_name(r.compare.verdict) << "\",\n";
        out << "      \"meta_check\": \""
            << (!r.meta_evaluated ? "SKIPPED" : (r.meta_ok ? "PASS" : "FAIL")) << "\",\n";
        out << "      \"meta_detail\": \"" << json_escape(r.meta_detail) << "\",\n";
        out << "      \"timed\": " << (r.compare.n_pairs > 0u ? "true" : "false") << ",\n";
        out << "      \"paired\": {\n";
        out << "        \"n_pairs\": " << r.compare.n_pairs << ",\n";
        out << "        \"base_median_ms\": " << r.compare.base_median_ms << ",\n";
        out << "        \"opt_median_ms\": " << r.compare.opt_median_ms << ",\n";
        out << "        \"speedup\": " << r.compare.speedup << ",\n";
        out << "        \"improvement_pct\": " << r.compare.improvement_pct << ",\n";
        out << "        \"improvement_ci_low_pct\": " << r.compare.improvement_ci_low_pct << ",\n";
        out << "        \"improvement_ci_high_pct\": " << r.compare.improvement_ci_high_pct << ",\n";
        out << "        \"speedup_ci_low\": " << r.compare.speedup_ci_low << ",\n";
        out << "        \"speedup_ci_high\": " << r.compare.speedup_ci_high << ",\n";
        out << "        \"mean_log_ratio\": " << r.compare.mean_log_ratio << ",\n";
        out << "        \"win_fraction\": " << r.compare.win_fraction << ",\n";
        out << "        \"worst_pair_improvement_pct\": " << r.compare.worst_pair_improvement_pct << ",\n";
        out << "        \"best_pair_improvement_pct\": " << r.compare.best_pair_improvement_pct << ",\n";
        out << "        \"threshold_pct\": " << r.compare.threshold_pct << ",\n";
        out << "        \"bootstrap_samples\": " << r.compare.bootstrap_samples << ",\n";
        out << "        \"base_verified\": " << (r.compare.base_verified ? "true" : "false") << ",\n";
        out << "        \"opt_verified\": " << (r.compare.opt_verified ? "true" : "false") << "\n";
        out << "      },\n";
        out << "      \"arms\": {\n";
        out << "        \"baseline\": ";
        write_arm_json(out, r.baseline, "        ");
        out << ",\n";
        out << "        \"optimized\": ";
        write_arm_json(out, r.optimized, "        ");
        out << "\n      }\n";
        out << "    }" << (ci + 1u == reports.size() ? "\n" : ",\n");
    }
    out << "  ],\n";
    size_t passed = 0u;
    for (auto &&r : reports) {
        if (r.meta_ok) { ++passed; }
    }
    out << "  \"summary\": {\n";
    out << "    \"cases\": " << reports.size() << ",\n";
    out << "    \"passed\": " << passed << ",\n";
    out << "    \"failed\": " << (reports.size() - passed) << "\n";
    out << "  }\n";
    out << "}\n";
}

/// Append one summary row to the CSV file (creates parent directories and
/// writes the header when the file does not exist or is empty).
inline bool append_csv_summary(const std::string &path, std::string_view timestamp,
                               std::string_view backend, std::string_view device,
                               const CaseReport &report) noexcept {
    if (path.empty()) { return true; }
    std::error_code ec;
    std::filesystem::path file_path{path};
    if (file_path.has_parent_path()) {
        std::filesystem::create_directories(file_path.parent_path(), ec);
        ec.clear();
    }
    bool need_header = false;
    if (!std::filesystem::exists(file_path, ec) || ec) {
        need_header = true;
    } else {
        auto size = std::filesystem::file_size(file_path, ec);
        need_header = ec || size == 0u;
    }
    std::ofstream out{path, std::ios::app};
    if (!out) { return false; }
    if (need_header) {
        out << "timestamp,backend,device,case,expectation,verdict,meta_check,"
               "base_median_ms,opt_median_ms,speedup,improvement_pct,"
               "improvement_ci_low_pct,improvement_ci_high_pct,win_fraction,"
               "worst_pair_improvement_pct,base_verified,opt_verified,"
               "threshold_pct,samples,batch\n";
    }
    out << std::setprecision(10)
        << csv_quote(timestamp) << ","
        << csv_quote(backend) << ","
        << csv_quote(device) << ","
        << csv_quote(report.name) << ","
        << expectation_name(report.expectation) << ","
        << verdict_name(report.compare.verdict) << ","
        << (report.meta_evaluated ? (report.meta_ok ? "PASS" : "FAIL") : "SKIPPED") << ","
        << report.baseline.summary.median_ms << ","
        << report.optimized.summary.median_ms << ","
        << report.compare.speedup << ","
        << report.compare.improvement_pct << ","
        << report.compare.improvement_ci_low_pct << ","
        << report.compare.improvement_ci_high_pct << ","
        << report.compare.win_fraction << ","
        << report.compare.worst_pair_improvement_pct << ","
        << (report.baseline.verified ? "true" : "false") << ","
        << (report.optimized.verified ? "true" : "false") << ","
        << report.compare.threshold_pct << ","
        << report.baseline.samples_ms.size() << ","
        << report.baseline.batch << "\n";
    return static_cast<bool>(out);
}

}// namespace luisa::test::ab
