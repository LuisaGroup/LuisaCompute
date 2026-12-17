// Agent-facing codegen cost harness.
//
// Drives a standard DSL kernel corpus through the public
// `ShaderOption::stats_file_path` / `compile_only` contract across the
// requested backends, reads back the emitted JSON reports with yyjson, and
// runs the five automated defect-discovery oracles from report.md section 6:
//
//   1. Tri-backend XIR parity
//   2. Reference-compiler parity (--ref-dxil / --ref-spirv / --ref-ptx)
//   3. Metamorphic equivalence
//   4. Stage waterfall & pass ablation
//   5. Offline pressure & spill oracle (Tier 1.5)
//
// Usage:
//   codegen_cost_harness [--backends dx,vk,cuda] [--out-dir <dir>]
//                        [--json <summary.json>] [--case ALL|<name>]
//                        [--offline-only]
//                        [--ref-dxil <file>] [--ref-spirv <file>]
//                        [--ref-ptx <file>]
//
// `--offline-only` skips device creation entirely and analyzes report JSON
// files already present in `--out-dir` (plus any `--ref-*` binaries).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <yyjson.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/rhi/resource.h>
#include <luisa/runtime/shader.h>
#include "opcode_cost_table.h"
#include "oracle_scoring.h"
#include "ptx_cost_analyzer.h"
#include "shader_cost_types.h"
#ifdef LUISA_COST_HARNESS_HAS_DXIL
#include <dxil_builder/dxil_builder.h>
#endif
#ifdef LUISA_COST_HARNESS_HAS_SPIRV
#include "spirv_codegen/cost_model.h"
#endif
using namespace luisa;
using namespace luisa::compute;
namespace {
namespace fs = std::filesystem;
constexpr std::array<const char *, 12> kCaseNames{
    "fma_vec4",
    "sfu_fast",
    "sfu_strict",
    "loop_known",
    "loop_unknown",
    "uniform_branch",
    "divergent_branch",
    "warp_packed_decode",
    "local_array_pressure",
    "meta_base",
    "meta_pert",
    // Minimal one-buffer kernel used only to calibrate each backend's ABI
    // prologue baseline; it is excluded from the parity oracle's findings.
    "abi_empty"};
struct Options {
    std::vector<std::string> backends;
    bool backends_explicit{false};
    std::string out_dir{".kimix_cache/cost_harness_out"};
    std::string json_path;
    std::string case_filter{"ALL"};
    bool offline_only{false};
    std::string ref_dxil;
    std::string ref_spirv;
    std::string ref_ptx;
};
void print_usage(const char *exe) noexcept {
    std::fprintf(
        stderr,
        "usage: %s [--backends dx,vk,cuda] [--out-dir <dir>] [--json <summary.json>]\n"
        "          [--case ALL|<name>] [--offline-only]\n"
        "          [--ref-dxil <file>] [--ref-spirv <file>] [--ref-ptx <file>]\n"
        "\n"
        "  --backends LIST   comma separated backend list (default: dx,vk,cuda)\n"
        "  --out-dir DIR     directory for per-case reports and compile-only artifacts\n"
        "  --json PATH       write a machine-readable oracle summary\n"
        "  --case NAME       compile/analyze one corpus case (default: ALL)\n"
        "  --offline-only    do not create devices; read existing reports in --out-dir\n"
        "  --ref-dxil FILE   standalone DXIL analyzer reference binary\n"
        "  --ref-spirv FILE  standalone SPIR-V analyzer reference binary\n"
        "  --ref-ptx FILE    standalone PTX analyzer reference text\n"
        "\n"
        "corpus cases: ",
        exe);
    for (size_t i = 0u; i < kCaseNames.size(); ++i) {
        std::fprintf(stderr, "%s%s", i == 0u ? "" : ", ", kCaseNames[i]);
    }
    std::fprintf(stderr, "\n");
}
bool parse_options(int argc, char *argv[], Options &options) noexcept {
    for (auto i = 1; i < argc; ++i) {
        std::string_view arg{argv[i] == nullptr ? "" : argv[i]};
        auto take_value = [&]() noexcept -> const char * {
            if (i + 1 < argc) { return argv[++i]; }
            return nullptr;
        };
        if (arg == "--backends") {
            auto *value = take_value();
            if (value == nullptr) { return false; }
            options.backends.clear();
            options.backends_explicit = true;
            std::string_view text{value};
            size_t start = 0u;
            while (start <= text.size()) {
                auto comma = text.find(',', start);
                auto end = comma == std::string_view::npos ? text.size() : comma;
                if (end > start) {
                    options.backends.emplace_back(std::string{text.substr(start, end - start)});
                }
                if (comma == std::string_view::npos) { break; }
                start = comma + 1u;
            }
        } else if (arg == "--out-dir") {
            auto *value = take_value();
            if (value == nullptr) { return false; }
            options.out_dir = value;
        } else if (arg == "--json") {
            auto *value = take_value();
            if (value == nullptr) { return false; }
            options.json_path = value;
        } else if (arg == "--case") {
            auto *value = take_value();
            if (value == nullptr) { return false; }
            options.case_filter = value;
        } else if (arg == "--offline-only") {
            options.offline_only = true;
        } else if (arg == "--ref-dxil") {
            auto *value = take_value();
            if (value == nullptr) { return false; }
            options.ref_dxil = value;
        } else if (arg == "--ref-spirv") {
            auto *value = take_value();
            if (value == nullptr) { return false; }
            options.ref_spirv = value;
        } else if (arg == "--ref-ptx") {
            auto *value = take_value();
            if (value == nullptr) { return false; }
            options.ref_ptx = value;
        } else if (arg == "-h" || arg == "--help") {
            return false;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return false;
        }
    }
    if (options.backends.empty()) {
        auto has_refs = !options.ref_dxil.empty() || !options.ref_spirv.empty() ||
                        !options.ref_ptx.empty();
        if (!(options.offline_only && has_refs)) {
            options.backends = {"dx", "vk", "cuda"};
        }
    }
    if (options.case_filter != "ALL") {
        bool known = false;
        for (auto *name : kCaseNames) {
            if (options.case_filter == name) { known = true; break; }
        }
        if (!known) {
            std::fprintf(stderr, "unknown corpus case: %s\n", options.case_filter.c_str());
            return false;
        }
    }
    if (options.backends.empty() && options.ref_dxil.empty() &&
        options.ref_spirv.empty() && options.ref_ptx.empty()) {
        std::fprintf(stderr, "no backends and no reference binaries requested\n");
        return false;
    }
    return true;
}
bool want_case(const Options &options, std::string_view name) noexcept {
    return options.case_filter == "ALL" || options.case_filter == name;
}
bool read_binary_file(const fs::path &path, std::vector<uint8_t> &out) noexcept {
    std::ifstream stream{path, std::ios::binary};
    if (!stream.is_open()) { return false; }
    stream.seekg(0, std::ios::end);
    auto end = stream.tellg();
    if (end < 0) { return false; }
    stream.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(end));
    if (!out.empty()) {
        stream.read(reinterpret_cast<char *>(out.data()),
                    static_cast<std::streamsize>(out.size()));
        if (!stream) { return false; }
    }
    return true;
}
bool read_text_file(const fs::path &path, std::string &out) noexcept {
    std::vector<uint8_t> bytes;
    if (!read_binary_file(path, bytes)) { return false; }
    out.assign(reinterpret_cast<const char *>(bytes.data()), bytes.size());
    return true;
}
yyjson_val *obj_get(yyjson_val *obj, const char *key) noexcept {
    return obj == nullptr ? nullptr : yyjson_obj_get(obj, key);
}
double real_of(yyjson_val *obj, const char *key) noexcept {
    auto *v = obj_get(obj, key);
    return v == nullptr || !yyjson_is_num(v) ? 0.0 : yyjson_get_num(v);
}
uint64_t u64_of(yyjson_val *obj, const char *key) noexcept {
    auto *v = obj_get(obj, key);
    return v == nullptr || !yyjson_is_uint(v) ? 0ull : yyjson_get_uint(v);
}
int64_t i64_of(yyjson_val *obj, const char *key) noexcept {
    auto *v = obj_get(obj, key);
    return v == nullptr || !yyjson_is_int(v) ? 0ll : yyjson_get_sint(v);
}
bool bool_of(yyjson_val *obj, const char *key, bool fallback = false) noexcept {
    auto *v = obj_get(obj, key);
    return v == nullptr || !yyjson_is_bool(v) ? fallback : yyjson_get_bool(v);
}
std::string string_of(yyjson_val *obj, const char *key) noexcept {
    auto *v = obj_get(obj, key);
    if (v == nullptr || !yyjson_is_str(v)) { return {}; }
    auto *s = yyjson_get_str(v);
    return s == nullptr ? std::string{} : std::string{s};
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
std::string classify_backend(std::string_view reported) noexcept {
    auto b = lower_ascii(reported);
    if (b == "dxil") { return "dx"; }
    if (b == "spirv" || b == "spirv_opt") { return "vk"; }
    if (b == "cuda_ptx" || b == "nvrtc_ptx" || b == "ptx") { return "cuda"; }
    return "other";
}
struct StageSummary {
    std::string name;
    uint64_t total_instructions{0u};
    uint64_t total_basic_blocks{0u};
    double static_cycles{0.0};
    double dynamic_cycles{0.0};
    double critical_path_cycles{0.0};
    double dynamic_mem_cycles{0.0};
    double dynamic_sync_cycles{0.0};
    double abi_prologue_cycles{0.0};
    uint32_t peak_live_regs{0u};
    uint32_t peak_loop_live_regs{0u};
    uint64_t local_alloca_bytes{0u};
    uint64_t local_alloca_loads{0u};
    uint64_t local_alloca_stores{0u};
    uint64_t dynamic_local_array_accesses{0u};
    uint64_t uniform_loads{0u};
    uint64_t metadata_load_count{0u};
    uint64_t abi_prologue_instructions{0u};
    uint64_t conditional_branches{0u};
    uint64_t wave_ops{0u};
    double dynamic_uniform_loads{0.0};
    // All 11 DefectSignals counters.
    uint32_t uncontracted_fma_candidates{0u};
    uint32_t redundant_cast_roundtrips{0u};
    uint32_t unfolded_bitfield_decodes{0u};
    uint32_t constant_foldable_ops{0u};
    uint32_t dead_pure_instructions{0u};
    uint32_t same_block_cse_duplicates{0u};
    uint32_t fp_div_by_constant{0u};
    uint32_t int_div_mod_by_constant{0u};
    uint32_t loop_invariant_pure_ops{0u};
    uint32_t unpromoted_scalar_allocas{0u};
    uint32_t unintended_libdevice_calls{0u};
    uint32_t hot_loop_count{0u};
};
struct HwIsaSummary {
    bool available{false};
    std::string source;
    uint64_t physical_vgprs{0u};
    uint64_t physical_sgprs{0u};
    uint64_t spill_load_bytes{0u};
    uint64_t spill_store_bytes{0u};
    uint64_t isa_total_insts{0u};
    double theoretical_occupancy{0.0};
};
struct ReportSummary {
    std::string requested_backend;
    std::string case_name;
    std::string stats_path;
    std::string report_backend;
    std::string route;
    std::string profile;
    std::string target_desc;
    bool enable_fast_math{false};
    bool exists{false};
    bool parsed{false};
    std::string error;
    std::vector<StageSummary> stages;
    HwIsaSummary hw_isa;
    const StageSummary *final_stage() const noexcept {
        return stages.empty() ? nullptr : &stages.back();
    }
    const StageSummary *find_stage(std::string_view name) const noexcept {
        for (const auto &stage : stages) {
            if (stage.name == name) { return &stage; }
        }
        return nullptr;
    }
};
bool parse_report_file(const fs::path &path, ReportSummary &summary) noexcept {
    summary.exists = fs::is_regular_file(path);
    if (!summary.exists) {
        summary.error = "report file missing";
        return false;
    }
    std::vector<uint8_t> bytes;
    if (!read_binary_file(path, bytes) || bytes.empty()) {
        summary.error = "report file unreadable";
        return false;
    }
    auto *doc = yyjson_read(reinterpret_cast<const char *>(bytes.data()), bytes.size(),
                            YYJSON_READ_NOFLAG);
    if (doc == nullptr) {
        summary.error = "report is not valid JSON";
        return false;
    }
    auto *root = yyjson_doc_get_root(doc);
    if (root == nullptr || !yyjson_is_obj(root)) {
        summary.error = "report root is not an object";
        yyjson_doc_free(doc);
        return false;
    }
    summary.report_backend = string_of(root, "backend");
    summary.route = string_of(root, "route");
    summary.profile = string_of(root, "profile");
    summary.target_desc = string_of(root, "target_desc");
    summary.enable_fast_math = bool_of(root, "enable_fast_math", false);
    auto *stages = obj_get(root, "stages");
    if (stages == nullptr || !yyjson_is_arr(stages) || yyjson_arr_size(stages) == 0u) {
        summary.error = "report has no stages";
        yyjson_doc_free(doc);
        return false;
    }
    size_t idx = 0u, max = 0u;
    yyjson_val *stage_val = nullptr;
    yyjson_arr_foreach(stages, idx, max, stage_val) {
        StageSummary stage;
        stage.name = string_of(stage_val, "stage");
        stage.total_instructions = u64_of(stage_val, "total_instructions");
        stage.total_basic_blocks = u64_of(stage_val, "total_basic_blocks");
        auto *alu = obj_get(stage_val, "alu");
        stage.static_cycles = real_of(alu, "static_alu_cycles");
        stage.dynamic_cycles = real_of(alu, "dynamic_alu_cycles");
        stage.critical_path_cycles = real_of(alu, "critical_path_cycles");
        stage.dynamic_mem_cycles = real_of(alu, "dynamic_mem_cycles");
        stage.dynamic_sync_cycles = real_of(alu, "dynamic_sync_cycles");
        stage.abi_prologue_cycles = real_of(stage_val, "abi_prologue_cycles");
        stage.abi_prologue_instructions = u64_of(stage_val, "abi_prologue_instructions");
        stage.metadata_load_count = u64_of(stage_val, "metadata_load_count");
        auto *pressure = obj_get(stage_val, "pressure");
        stage.peak_live_regs = static_cast<uint32_t>(u64_of(pressure, "peak_live_regs_32b"));
        stage.peak_loop_live_regs = static_cast<uint32_t>(u64_of(pressure, "peak_loop_live_regs_32b"));
        stage.local_alloca_bytes = u64_of(pressure, "local_alloca_bytes");
        stage.dynamic_local_array_accesses = u64_of(pressure, "dynamic_local_array_accesses");
        auto *mem = obj_get(stage_val, "mem_ctrl");
        stage.local_alloca_loads = u64_of(mem, "local_alloca_loads");
        stage.local_alloca_stores = u64_of(mem, "local_alloca_stores");
        stage.uniform_loads = u64_of(mem, "uniform_loads");
        stage.dynamic_uniform_loads = real_of(mem, "dynamic_uniform_loads");
        stage.conditional_branches = u64_of(mem, "conditional_branches");
        stage.wave_ops = u64_of(mem, "wave_ops");
        auto *defects = obj_get(stage_val, "defects");
        stage.uncontracted_fma_candidates = static_cast<uint32_t>(u64_of(defects, "uncontracted_fma_candidates"));
        stage.redundant_cast_roundtrips = static_cast<uint32_t>(u64_of(defects, "redundant_cast_roundtrips"));
        stage.unfolded_bitfield_decodes = static_cast<uint32_t>(u64_of(defects, "unfolded_bitfield_decodes"));
        stage.constant_foldable_ops = static_cast<uint32_t>(u64_of(defects, "constant_foldable_ops"));
        stage.dead_pure_instructions = static_cast<uint32_t>(u64_of(defects, "dead_pure_instructions"));
        stage.same_block_cse_duplicates = static_cast<uint32_t>(u64_of(defects, "same_block_cse_duplicates"));
        stage.fp_div_by_constant = static_cast<uint32_t>(u64_of(defects, "fp_div_by_constant"));
        stage.int_div_mod_by_constant = static_cast<uint32_t>(u64_of(defects, "int_div_mod_by_constant"));
        stage.loop_invariant_pure_ops = static_cast<uint32_t>(u64_of(defects, "loop_invariant_pure_ops"));
        stage.unpromoted_scalar_allocas = static_cast<uint32_t>(u64_of(defects, "unpromoted_scalar_allocas"));
        stage.unintended_libdevice_calls = static_cast<uint32_t>(u64_of(defects, "unintended_libdevice_calls"));
        auto *loops = obj_get(stage_val, "hot_loops");
        if (loops != nullptr && yyjson_is_arr(loops)) {
            stage.hot_loop_count = static_cast<uint32_t>(yyjson_arr_size(loops));
        }
        summary.stages.push_back(std::move(stage));
    }
    auto *hw = obj_get(root, "hw_isa");
    summary.hw_isa.available = bool_of(hw, "available", false);
    summary.hw_isa.source = string_of(hw, "source");
    summary.hw_isa.physical_vgprs = u64_of(hw, "physical_vgprs");
    summary.hw_isa.physical_sgprs = u64_of(hw, "physical_sgprs");
    summary.hw_isa.spill_load_bytes = u64_of(hw, "spill_load_bytes");
    summary.hw_isa.spill_store_bytes = u64_of(hw, "spill_store_bytes");
    summary.hw_isa.isa_total_insts = u64_of(hw, "isa_total_insts");
    summary.hw_isa.theoretical_occupancy = real_of(hw, "theoretical_occupancy");
    yyjson_doc_free(doc);
    summary.parsed = true;
    return true;
}
struct ReferenceAnalysis {
    std::string kind;
    std::string path;
    bool ok{false};
    std::string error;
    double static_cycles{0.0};
    double dynamic_cycles{0.0};
    uint64_t total_instructions{0u};
    uint32_t peak_live_regs{0u};
};
struct RefComparison {
    std::string ref_kind;
    std::string backend;
    std::string case_name;
    double ref_static{0.0};
    double ref_dynamic{0.0};
    double native_static{0.0};
    double native_dynamic{0.0};
    double ratio{0.0};
    bool flagged{false};
};
struct Finding {
    int oracle{0};
    std::string severity;
    double score{0.0};
    std::string backend;
    std::string case_name;
    std::string message;
    std::string category;
    std::string hint;
    std::string accepted_policy;
    double abs_delta{0.0};
    double ratio{0.0};
};
struct ParityRecord {
    std::string backend;
    std::string case_name;
    double raw_final{0.0};
    double abi_overhead{0.0};
    double body_cycles{0.0};
    double min_body_cycles{0.0};
    double ratio{0.0};
    double abs_delta{0.0};
    bool flagged{false};
    bool policy_strict_math{false};
};
struct MetamorphicRecord {
    std::string backend;
    double base_static{0.0};
    double pert_static{0.0};
    double base_dynamic{0.0};
    double pert_dynamic{0.0};
    double static_abs_delta{0.0};
    double static_relative{0.0};
    double dynamic_abs_delta{0.0};
    double dynamic_relative{0.0};
    bool flagged{false};
};
struct PreOptRecoveryRecord {
    std::string pre_stage;
    std::string post_stage;
    double pre_static{0.0};
    double post_static{0.0};
    double recovered{0.0};
    bool recovered_ok{true};
};
struct LoweringRecord {
    std::string backend;
    std::string case_name;
    std::string route;
    std::string xir_stage;
    std::string final_stage;
    double xir_static{0.0};
    double final_static{0.0};
    double abi_prefix_estimate{0.0};
    double body_static{0.0};
    double lowering_delta{0.0};
    double ratio{0.0};
    bool flagged{false};
    std::vector<PreOptRecoveryRecord> pre_opt_recovery;
};
struct AbiBaselineRecord {
    std::string backend;
    double cycles{0.0};
    bool available{false};
};
struct OracleRunResult {
    std::vector<ParityRecord> parity;
    std::vector<MetamorphicRecord> metamorphic;
    std::vector<LoweringRecord> lowering;
    std::vector<AbiBaselineRecord> abi_baselines;
};
void append_json_string(std::string &out, std::string_view text) {
    out.push_back('"');
    for (unsigned char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}
void append_json_double(std::string &out, double value) {
    if (!std::isfinite(value)) {
        out += "null";
        return;
    }
    if (value == 0.0) { value = 0.0; }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", value);
    out += buf;
}
void append_json_bool(std::string &out, bool value) {
    out += value ? "true" : "false";
}
template<typename Kernel>
bool compile_case(Device &device, const Options &options, std::string_view backend,
                  std::string_view case_name, Kernel &kernel, bool fast_math,
                  const fs::path &out_dir, ReportSummary &summary) noexcept {
    auto stem = out_dir / (std::string{backend} + "_" + std::string{case_name});
    auto artifact_path = stem;
    artifact_path += ".ptx";
    auto stats_path = stem;
    stats_path += ".json";
    std::error_code ec;
    fs::remove(artifact_path, ec);
    ec.clear();
    fs::remove(stats_path, ec);
    ShaderOption shader_option;
    shader_option.enable_cache = false;
    shader_option.enable_fast_math = fast_math;
    shader_option.compile_only = true;
    shader_option.name = luisa::string{artifact_path.string().c_str()};
    shader_option.stats_file_path = luisa::string{stats_path.string().c_str()};
    auto shader = device.compile(kernel, shader_option);
    summary.requested_backend = std::string{backend};
    summary.case_name = std::string{case_name};
    summary.stats_path = stats_path.string();
    if (!shader.compile_ok()) {
        summary.error = "device compile failed";
        return false;
    }
    return parse_report_file(stats_path, summary);
}
template<typename Kernel>
void run_case(Device &device, const Options &options, std::string_view backend,
              std::string_view case_name, Kernel &kernel, bool fast_math,
              const fs::path &out_dir, std::vector<ReportSummary> &reports,
              int &errors) noexcept {
    ReportSummary summary;
    auto ok = compile_case(device, options, backend, case_name, kernel, fast_math,
                           out_dir, summary);
    if (ok && summary.parsed) {
        auto *final_stage = summary.final_stage();
        std::printf("[%s] %-22s %-9s static=%-8.4g dynamic=%-8.4g peak_live=%u\n",
                    std::string{backend}.c_str(), std::string{case_name}.c_str(),
                    summary.report_backend.empty() ? "?" : summary.report_backend.c_str(),
                    final_stage != nullptr ? final_stage->static_cycles : 0.0,
                    final_stage != nullptr ? final_stage->dynamic_cycles : 0.0,
                    final_stage != nullptr ? final_stage->peak_live_regs : 0u);
    } else {
        ++errors;
        std::fprintf(stderr, "[%s] %-22s FAILED: %s\n",
                     std::string{backend}.c_str(), std::string{case_name}.c_str(),
                     summary.error.c_str());
    }
    reports.push_back(std::move(summary));
}
void compile_corpus_for_backend(Device &device, const Options &options,
                                std::string_view backend, const fs::path &out_dir,
                                std::vector<ReportSummary> &reports, int &errors) noexcept {
    if (want_case(options, "fma_vec4")) {
        Kernel1D kernel = [](BufferFloat4 out, BufferFloat4 a, BufferFloat4 b,
                             BufferFloat4 c) noexcept {
            set_block_size(64u);
            auto i = dispatch_x();
            Float4 x = a.read(i);
            Float4 y = b.read(i);
            Float4 z = c.read(i);
            Float4 r = fma(x, y, z) + x * y + z;
            out.write(i, r);
        };
        run_case(device, options, backend, "fma_vec4", kernel, true, out_dir, reports, errors);
    }
    if (want_case(options, "sfu_fast") || want_case(options, "sfu_strict")) {
        Kernel1D kernel = [](BufferFloat out, BufferFloat in) noexcept {
            set_block_size(64u);
            auto i = dispatch_x();
            Float x = in.read(i);
            Float y = abs(x) + 0.5f;
            Float r = sin(x) + exp2(y) + rsqrt(abs(x) + 0.75f) + x / 3.0f;
            out.write(i, r);
        };
        if (want_case(options, "sfu_fast")) {
            run_case(device, options, backend, "sfu_fast", kernel, true, out_dir, reports, errors);
        }
        if (want_case(options, "sfu_strict")) {
            run_case(device, options, backend, "sfu_strict", kernel, false, out_dir, reports, errors);
        }
    }
    if (want_case(options, "loop_known")) {
        Kernel1D kernel = [](BufferFloat out, BufferFloat in) noexcept {
            set_block_size(64u);
            auto i = dispatch_x();
            Float x = in.read(i);
            Float acc = x;
            for (auto k : dynamic_range(16u)) {
                acc = acc * 0.999f + x * 0.5f + cast<float>(k) * 0.25f;
            }
            out.write(i, acc);
        };
        run_case(device, options, backend, "loop_known", kernel, true, out_dir, reports, errors);
    }
    if (want_case(options, "loop_unknown")) {
        Kernel1D kernel = [](BufferFloat out, BufferFloat in, UInt n) noexcept {
            set_block_size(64u);
            auto i = dispatch_x();
            Float x = in.read(i);
            Float acc = x;
            for (auto k : dynamic_range(n)) {
                acc = acc * 0.999f + x * 0.5f + cast<float>(k) * 0.25f;
            }
            out.write(i, acc);
        };
        run_case(device, options, backend, "loop_unknown", kernel, true, out_dir, reports, errors);
    }
    if (want_case(options, "uniform_branch")) {
        Kernel1D kernel = [](BufferFloat out, BufferFloat in, UInt flag) noexcept {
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
        run_case(device, options, backend, "uniform_branch", kernel, true, out_dir, reports, errors);
    }
    if (want_case(options, "divergent_branch")) {
        Kernel1D kernel = [](BufferFloat out, BufferFloat in) noexcept {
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
        run_case(device, options, backend, "divergent_branch", kernel, true, out_dir, reports, errors);
    }
    if (want_case(options, "warp_packed_decode")) {
        Kernel1D kernel = [](BufferFloat out, BufferFloat in, BufferUInt words) noexcept {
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
        run_case(device, options, backend, "warp_packed_decode", kernel, true, out_dir, reports, errors);
    }
    if (want_case(options, "local_array_pressure")) {
        Kernel1D kernel = [](BufferFloat out, BufferFloat in) noexcept {
            set_block_size(64u);
            auto i = dispatch_x();
            Float x = in.read(i);
            Local<float> scratch{16u};
            for (auto k : dynamic_range(16u)) {
                scratch[k] = x + cast<float>(k);
            }
            UInt dynamic_index = (i * 7u + 3u) & 15u;
            UInt dynamic_index_next = (dynamic_index + 1u) & 15u;
            out.write(i, scratch[dynamic_index] + scratch[dynamic_index_next]);
        };
        run_case(device, options, backend, "local_array_pressure", kernel, true, out_dir, reports, errors);
    }
    if (want_case(options, "meta_base")) {
        Kernel1D kernel = [](BufferFloat out, BufferFloat in) noexcept {
            set_block_size(64u);
            auto i = dispatch_x();
            Float x = in.read(i);
            out.write(i, (x * x + 1.0f) * 0.25f);
        };
        run_case(device, options, backend, "meta_base", kernel, true, out_dir, reports, errors);
    }
    if (want_case(options, "meta_pert")) {
        Kernel1D kernel = [](BufferFloat out, BufferFloat in) noexcept {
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
        run_case(device, options, backend, "meta_pert", kernel, true, out_dir, reports, errors);
    }
    if (want_case(options, "abi_empty")) {
        // Minimal one-buffer kernel used to calibrate each backend's mandatory
        // ABI prologue baseline (dispatch id, bounds check, metadata/index
        // setup, one constant store). Excluded from parity findings.
        Kernel1D kernel = [](BufferFloat out) noexcept {
            set_block_size(64u);
            auto i = dispatch_x();
            out.write(i, 0.0f);
        };
        run_case(device, options, backend, "abi_empty", kernel, true, out_dir, reports, errors);
    }
}
void load_offline_reports(const Options &options, const fs::path &out_dir,
                          std::vector<ReportSummary> &reports, int &errors) noexcept {
    for (const auto &backend : options.backends) {
        for (auto *case_name : kCaseNames) {
            if (!want_case(options, case_name)) { continue; }
            auto stats_path = out_dir / (backend + "_" + std::string{case_name} + ".json");
            ReportSummary summary;
            summary.requested_backend = backend;
            summary.case_name = case_name;
            summary.stats_path = stats_path.string();
            auto ok = parse_report_file(stats_path, summary);
            if (ok && summary.parsed) {
                auto *final_stage = summary.final_stage();
                std::printf("[%s] %-22s %-9s static=%-8.4g dynamic=%-8.4g peak_live=%u\n",
                            backend.c_str(), case_name,
                            summary.report_backend.c_str(),
                            final_stage != nullptr ? final_stage->static_cycles : 0.0,
                            final_stage != nullptr ? final_stage->dynamic_cycles : 0.0,
                            final_stage != nullptr ? final_stage->peak_live_regs : 0u);
            } else {
                ++errors;
                std::fprintf(stderr, "[%s] %-22s FAILED: %s\n", backend.c_str(),
                             case_name, summary.error.c_str());
            }
            reports.push_back(std::move(summary));
        }
    }
}
ReferenceAnalysis analyze_ref_dxil(const std::string &path) noexcept {
    ReferenceAnalysis analysis;
    analysis.kind = "dxil";
    analysis.path = path;
#ifdef LUISA_COST_HARNESS_HAS_DXIL
    std::vector<uint8_t> bytes;
    if (!read_binary_file(path, bytes) || bytes.empty()) {
        analysis.error = "failed to read DXIL reference file";
        return analysis;
    }
    auto result = luisa::dxil::Builder::analyze_cost(
        luisa::span<const std::byte>{
            reinterpret_cast<const std::byte *>(bytes.data()), bytes.size()});
    if (!result.succeeded || !result.metrics.valid) {
        analysis.error = result.succeeded ? "DXIL analyzer returned invalid metrics"
                                          : "DXIL analyzer failed on reference binary";
        return analysis;
    }
    const auto &m = result.metrics;
    lc::cost::StageCostReport stage;
    auto weights = lc::cost::cost_table_for_profile(lc::cost::TargetArchProfile::GenericGPU);
    for (uint32_t i = 0u; i < lc::cost::kAluOpClassCount && i < luisa::dxil::kDxilOpClassCount; ++i) {
        const auto &c = m.alu_ops[i];
        lc::cost::record_alu_op_counts(stage.alu, weights,
                                       static_cast<lc::cost::AluOpClass>(i),
                                       c.static_ops, c.dynamic_ops,
                                       c.uniform_ops, c.divergent_ops);
    }
    stage.alu.critical_path_cycles = m.critical_path_static_ops * weights.fp32_simple;
    analysis.static_cycles = stage.alu.static_alu_cycles;
    analysis.dynamic_cycles = stage.alu.dynamic_alu_cycles;
    analysis.total_instructions = m.total_instructions;
    analysis.peak_live_regs = m.peak_live_regs_32b;
    analysis.ok = true;
#else
    analysis.error = "harness built without DXIL analyzer support";
#endif
    return analysis;
}
ReferenceAnalysis analyze_ref_spirv(const std::string &path) noexcept {
    ReferenceAnalysis analysis;
    analysis.kind = "spirv";
    analysis.path = path;
#ifdef LUISA_COST_HARNESS_HAS_SPIRV
    std::vector<uint8_t> bytes;
    if (!read_binary_file(path, bytes) || bytes.empty() || bytes.size() % 4u != 0u) {
        analysis.error = "failed to read SPIR-V reference file";
        return analysis;
    }
    std::vector<uint32_t> words(bytes.size() / 4u);
    std::memcpy(words.data(), bytes.data(), bytes.size());
    lc::spirv::SpirvCostAnalyzeOptions options;
    options.profile = lc::cost::TargetArchProfile::GenericGPU;
    options.enable_fast_math = true;
    options.stage_name = "spirv_ref";
    auto stage = lc::spirv::analyze_spirv_cost(
        luisa::span<const uint32_t>{words.data(), words.size()}, options);
    analysis.static_cycles = stage.alu.static_alu_cycles;
    analysis.dynamic_cycles = stage.alu.dynamic_alu_cycles;
    analysis.total_instructions = stage.total_instructions;
    analysis.peak_live_regs = stage.pressure.peak_live_regs_32b;
    analysis.ok = stage.total_instructions > 0u;
    if (!analysis.ok) { analysis.error = "SPIR-V analyzer produced no instructions"; }
#else
    analysis.error = "harness built without SPIR-V analyzer support";
#endif
    return analysis;
}
ReferenceAnalysis analyze_ref_ptx(const std::string &path) noexcept {
    ReferenceAnalysis analysis;
    analysis.kind = "ptx";
    analysis.path = path;
    std::string text;
    if (!read_text_file(path, text) || text.empty()) {
        analysis.error = "failed to read PTX reference file";
        return analysis;
    }
    lc::cost::PtxCostAnalyzeOptions options;
    options.profile = lc::cost::TargetArchProfile::GenericGPU;
    options.enable_fast_math = true;
    options.stage_name = "ptx_ref";
    auto stage = lc::cost::analyze_ptx_cost(
        luisa::string_view{text.data(), text.size()}, options);
    analysis.static_cycles = stage.alu.static_alu_cycles;
    analysis.dynamic_cycles = stage.alu.dynamic_alu_cycles;
    analysis.total_instructions = stage.total_instructions;
    analysis.peak_live_regs = stage.pressure.peak_live_regs_32b;
    analysis.ok = stage.total_instructions > 0u;
    if (!analysis.ok) { analysis.error = "PTX analyzer produced no instructions"; }
    return analysis;
}
void add_finding(std::vector<Finding> &findings, int oracle, std::string severity,
                 double score, std::string backend, std::string case_name,
                 std::string message,
                 std::string category = "codegen",
                 std::string hint = {},
                 std::string accepted_policy = {},
                 double abs_delta = 0.0,
                 double ratio = 0.0) {
    findings.push_back(Finding{oracle, std::move(severity), score,
                               std::move(backend), std::move(case_name),
                               std::move(message), std::move(category),
                               std::move(hint), std::move(accepted_policy),
                               abs_delta, ratio});
}
double report_final_cycles(const ReportSummary &report) noexcept {
    auto *final_stage = report.final_stage();
    if (final_stage == nullptr) { return 0.0; }
    return final_stage->dynamic_cycles > 0.0 ? final_stage->dynamic_cycles
                                             : final_stage->static_cycles;
}
double ratio_of(double a, double b) noexcept {
    auto hi = std::max(a, b);
    auto lo = std::min(a, b);
    if (hi <= 1.0e-9) { return 0.0; }
    if (lo <= 1.0e-9) { return std::numeric_limits<double>::infinity(); }
    return hi / lo;
}
void run_oracles(const Options &options, const std::vector<ReportSummary> &reports,
                 const std::vector<ReferenceAnalysis> &refs,
                 std::vector<Finding> &findings,
                 std::vector<RefComparison> &comparisons,
                 OracleRunResult &oracle_result) {
    // Per-backend ABI prologue baseline from the `abi_empty` probe kernel.
    std::unordered_map<std::string, double> abi_baselines;
    for (const auto &report : reports) {
        if (!report.parsed || report.case_name != "abi_empty") { continue; }
        auto cycles = report_final_cycles(report);
        if (cycles > 0.0) { abi_baselines[report.requested_backend] = cycles; }
    }
    for (const auto &backend : options.backends) {
        auto it = abi_baselines.find(backend);
        AbiBaselineRecord rec;
        rec.backend = backend;
        rec.available = it != abi_baselines.end();
        rec.cycles = rec.available ? it->second : 0.0;
        oracle_result.abi_baselines.push_back(std::move(rec));
    }
    auto abi_overhead_for = [&](const ReportSummary &report) noexcept -> double {
        auto it = abi_baselines.find(report.requested_backend);
        if (it != abi_baselines.end()) { return it->second; }
        // Fallback when the probe was filtered out: use the backend-reported
        // static ABI prologue estimate on the final stage.
        auto *final_stage = report.final_stage();
        return final_stage != nullptr ? final_stage->abi_prologue_cycles : 0.0;
    };
    // Oracle 1: tri-backend parity per case, on body cycles after ABI
    // prologue subtraction with both a relative ratio and an absolute floor.
    for (auto *case_name : kCaseNames) {
        if (!want_case(options, case_name)) { continue; }
        if (std::string_view{case_name} == "abi_empty") { continue; }
        struct Entry {
            std::string backend;
            std::string report_backend;
            double raw_final{0.0};
            double abi_overhead{0.0};
            double body_cycles{0.0};
            bool enable_fast_math{true};
        };
        std::vector<Entry> entries;
        for (const auto &report : reports) {
            if (!report.parsed || report.case_name != case_name) { continue; }
            auto *final_stage = report.final_stage();
            if (final_stage == nullptr) { continue; }
            auto raw = report_final_cycles(report);
            if (raw <= 0.0) { continue; }
            auto abi = abi_overhead_for(report);
            entries.push_back(Entry{classify_backend(report.report_backend),
                                    report.report_backend, raw, abi,
                                    std::max(0.0, raw - abi),
                                    report.enable_fast_math});
        }
        if (entries.size() < 2u) { continue; }
        auto min_body = entries.front().body_cycles;
        for (const auto &entry : entries) { min_body = std::min(min_body, entry.body_cycles); }
        for (const auto &entry : entries) {
            auto verdict = lc::cost::evaluate_parity(
                entry.raw_final, entry.abi_overhead, min_body,
                !entry.enable_fast_math);
            ParityRecord record;
            record.backend = entry.backend;
            record.case_name = case_name;
            record.raw_final = verdict.raw_final;
            record.abi_overhead = verdict.abi_overhead;
            record.body_cycles = verdict.body_cycles;
            record.min_body_cycles = min_body;
            record.ratio = verdict.ratio;
            record.abs_delta = verdict.abs_delta;
            record.flagged = verdict.flagged;
            record.policy_strict_math = verdict.policy_strict_math;
            oracle_result.parity.push_back(std::move(record));
            if (verdict.flagged) {
                char buf[512];
                std::snprintf(buf, sizeof(buf),
                              "dynamic ALU parity (body after ABI): %s raw=%.4g abi=%.4g body=%.4g is %.2fx min_body=%.4g (abs_delta=%.4g)",
                              entry.report_backend.c_str(), entry.raw_final,
                              entry.abi_overhead, verdict.body_cycles,
                              verdict.ratio, min_body, verdict.abs_delta);
                std::string category = "codegen";
                std::string hint = "dynamic_alu_parity";
                std::string accepted_policy;
                std::string severity = verdict.ratio >= 2.0 ? "high" : "medium";
                if (verdict.policy_strict_math) {
                    category = "policy";
                    hint = "strict_math_libdevice_expansion";
                    accepted_policy = "sfu_strict";
                    severity = "info";
                }
                add_finding(findings, 1, std::move(severity), verdict.ratio,
                            entry.backend, case_name, buf,
                            std::move(category), std::move(hint),
                            std::move(accepted_policy), verdict.abs_delta,
                            verdict.ratio);
            }
        }
    }
    // Oracle 2: reference compiler parity.
    for (const auto &ref : refs) {
        if (!ref.ok) { continue; }
        auto want_native = ref.kind == "dxil" ? "dx" :
                           ref.kind == "spirv" ? "vk" : "cuda";
        for (const auto &report : reports) {
            if (!report.parsed || report.case_name.empty()) { continue; }
            if (classify_backend(report.report_backend) != want_native) { continue; }
            auto *final_stage = report.final_stage();
            if (final_stage == nullptr) { continue; }
            auto ref_cycles = ref.dynamic_cycles > 0.0 ? ref.dynamic_cycles : ref.static_cycles;
            auto native_cycles = final_stage->dynamic_cycles > 0.0
                                     ? final_stage->dynamic_cycles
                                     : final_stage->static_cycles;
            RefComparison cmp;
            cmp.ref_kind = ref.kind;
            cmp.backend = want_native;
            cmp.case_name = report.case_name;
            cmp.ref_static = ref.static_cycles;
            cmp.ref_dynamic = ref.dynamic_cycles;
            cmp.native_static = final_stage->static_cycles;
            cmp.native_dynamic = final_stage->dynamic_cycles;
            cmp.ratio = ratio_of(ref_cycles, native_cycles);
            cmp.flagged = cmp.ratio > 1.5;
            comparisons.push_back(cmp);
            if (cmp.flagged) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "reference %s parity: ref=%.4g native=%.4g ratio=%.2fx",
                              ref.kind.c_str(), ref_cycles, native_cycles, cmp.ratio);
                add_finding(findings, 2, cmp.ratio >= 2.0 ? "high" : "medium",
                            cmp.ratio, want_native, report.case_name, buf);
            }
        }
    }
    // Oracle 3: metamorphic equivalence. Requires both a relative threshold
    // and an absolute cycle floor so a few-cycle ABI/canonicalization gap on
    // a tiny kernel is reported via the breakdown JSON, not as a defect.
    for (const auto &base : reports) {
        if (!base.parsed || base.case_name != "meta_base") { continue; }
        for (const auto &pert : reports) {
            if (!pert.parsed || pert.requested_backend != base.requested_backend ||
                pert.case_name != "meta_pert") {
                continue;
            }
            auto *b = base.final_stage();
            auto *p = pert.final_stage();
            if (b == nullptr || p == nullptr) { continue; }
            auto verdict = lc::cost::evaluate_metamorphic(
                b->static_cycles, p->static_cycles,
                b->dynamic_cycles, p->dynamic_cycles);
            MetamorphicRecord record;
            record.backend = base.requested_backend;
            record.base_static = b->static_cycles;
            record.pert_static = p->static_cycles;
            record.base_dynamic = b->dynamic_cycles;
            record.pert_dynamic = p->dynamic_cycles;
            record.static_abs_delta = verdict.static_abs_delta;
            record.static_relative = verdict.static_relative;
            record.dynamic_abs_delta = verdict.dynamic_abs_delta;
            record.dynamic_relative = verdict.dynamic_relative;
            record.flagged = verdict.flagged;
            oracle_result.metamorphic.push_back(std::move(record));
            if (verdict.flagged) {
                auto worst = std::max(verdict.static_relative, verdict.dynamic_relative);
                auto abs_delta = std::max(verdict.static_abs_delta, verdict.dynamic_abs_delta);
                char buf[512];
                std::snprintf(buf, sizeof(buf),
                              "metamorphic divergence %.1f%% (static base=%.4g pert=%.4g delta=%.4g; dynamic base=%.4g pert=%.4g delta=%.4g)",
                              worst * 100.0, b->static_cycles, p->static_cycles,
                              verdict.static_abs_delta, b->dynamic_cycles,
                              p->dynamic_cycles, verdict.dynamic_abs_delta);
                add_finding(findings, 3, worst >= 0.25 ? "high" : "medium", worst,
                            base.requested_backend, "meta_pert", buf,
                            "codegen", "metamorphic_divergence", {}, abs_delta, worst);
            }
        }
    }
    // Oracle 4: lowering blowup on the final stage against the XIR baseline
    // (xir_post_opt, or xir_initial when the route ran no XIR passes) after
    // subtracting the backend ABI prologue estimate, plus all 11 defect
    // counters on the final stage. Pre-opt -> post-opt optimizer recovery is
    // recorded as informational JSON, never as a finding.
    for (const auto &report : reports) {
        if (!report.parsed) { continue; }
        auto *final_stage = report.final_stage();
        if (final_stage == nullptr) { continue; }
        const StageSummary *xir_base = report.find_stage("xir_post_opt");
        if (xir_base == nullptr) { xir_base = report.find_stage("xir_initial"); }
        double abi_prefix = abi_baselines.count(report.requested_backend) != 0u ?
                                abi_baselines[report.requested_backend] :
                                final_stage->abi_prologue_cycles;
        LoweringRecord lowering;
        lowering.backend = report.requested_backend;
        lowering.case_name = report.case_name;
        lowering.route = report.route;
        lowering.final_stage = final_stage->name;
        lowering.final_static = final_stage->static_cycles;
        lowering.abi_prefix_estimate = abi_prefix;
        if (xir_base != nullptr && xir_base->static_cycles > 0.0) {
            lowering.xir_stage = xir_base->name;
            lowering.xir_static = xir_base->static_cycles;
            auto verdict = lc::cost::evaluate_lowering(
                xir_base->static_cycles, final_stage->static_cycles, abi_prefix);
            lowering.body_static = verdict.body_static;
            lowering.lowering_delta = verdict.lowering_delta;
            lowering.ratio = verdict.ratio;
            lowering.flagged = verdict.flagged;
            if (verdict.flagged) {
                char buf[512];
                std::snprintf(buf, sizeof(buf),
                              "lowering blowup: final %s static=%.4g abi=%.4g body=%.4g vs %s=%.4g delta=%.4g (%.2fx, route=%s)",
                              final_stage->name.c_str(), final_stage->static_cycles,
                              abi_prefix, verdict.body_static, xir_base->name.c_str(),
                              xir_base->static_cycles, verdict.lowering_delta,
                              verdict.ratio, report.route.c_str());
                std::string category = "codegen";
                std::string hint = report.route == "cuda_nvrtc_ast" ?
                                       "lowering_blowup_cuda_nvrtc_ast" :
                                       "lowering_blowup";
                std::string accepted_policy;
                std::string severity = verdict.ratio >= 4.0 ? "high" : "medium";
                if (!report.enable_fast_math) {
                    category = "policy";
                    hint = "strict_math_libdevice_expansion";
                    accepted_policy = "sfu_strict";
                    severity = "info";
                }
                add_finding(findings, 4, std::move(severity),
                            verdict.ratio, report.requested_backend, report.case_name,
                            buf, std::move(category), std::move(hint),
                            std::move(accepted_policy),
                            verdict.lowering_delta, verdict.ratio);
            }
        } else {
            lowering.body_static = std::max(0.0, final_stage->static_cycles - abi_prefix);
        }
        // Informational pre-opt -> post-opt optimizer recovery pairs.
        for (const auto &stage : report.stages) {
            auto pre_pos = stage.name.find("_pre_opt");
            if (pre_pos == std::string::npos) { continue; }
            auto post_name = stage.name;
            post_name.replace(pre_pos, 8u, "_post_opt");
            auto *post = report.find_stage(post_name);
            if (post == nullptr) { continue; }
            PreOptRecoveryRecord recovery;
            recovery.pre_stage = stage.name;
            recovery.post_stage = post_name;
            recovery.pre_static = stage.static_cycles;
            recovery.post_static = post->static_cycles;
            recovery.recovered = stage.static_cycles - post->static_cycles;
            recovery.recovered_ok = recovery.recovered >= -1.0e-9;
            lowering.pre_opt_recovery.push_back(std::move(recovery));
        }
        oracle_result.lowering.push_back(std::move(lowering));
        struct DefectCheck {
            const char *name;
            uint32_t value;
            const char *severity;
            const char *hint;
        };
        const std::array<DefectCheck, 11> checks{{
            {"constant_foldable_ops", final_stage->constant_foldable_ops, "medium", "xir_optimizer_missed"},
            {"dead_pure_instructions", final_stage->dead_pure_instructions, "medium", "xir_optimizer_missed"},
            {"uncontracted_fma_candidates", final_stage->uncontracted_fma_candidates, "medium", "codegen_optimization_hint"},
            {"unintended_libdevice_calls", final_stage->unintended_libdevice_calls, "medium", "codegen_optimization_hint"},
            {"redundant_cast_roundtrips", final_stage->redundant_cast_roundtrips, "low", "latent_codegen_counter"},
            {"unfolded_bitfield_decodes", final_stage->unfolded_bitfield_decodes, "low", "latent_codegen_counter"},
            {"same_block_cse_duplicates", final_stage->same_block_cse_duplicates, "low", "latent_codegen_counter"},
            {"fp_div_by_constant", final_stage->fp_div_by_constant, "low", "fast_math_strength_reduction"},
            {"int_div_mod_by_constant", final_stage->int_div_mod_by_constant, "low", "strength_reduction_hint"},
            {"loop_invariant_pure_ops", final_stage->loop_invariant_pure_ops, "low", "latent_codegen_counter"},
            {"unpromoted_scalar_allocas", final_stage->unpromoted_scalar_allocas, "low", "latent_codegen_counter"},
        }};
        for (const auto &check : checks) {
            if (check.value > 0u) {
                char buf[320];
                std::snprintf(buf, sizeof(buf),
                              "post-opt defect %s=%u (stage=%s hint=%s)",
                              check.name, check.value, final_stage->name.c_str(),
                              check.hint);
                add_finding(findings, 4, check.severity,
                            static_cast<double>(check.value),
                            report.requested_backend, report.case_name, buf,
                            "codegen", check.hint, {},
                            static_cast<double>(check.value), 0.0);
            }
        }
    }
    // Oracle 5: offline pressure & spill oracle (Tier 1.5).
    for (const auto &report : reports) {
        if (!report.parsed) { continue; }
        auto *final_stage = report.final_stage();
        if (final_stage == nullptr) { continue; }
        auto spill = report.hw_isa.spill_load_bytes + report.hw_isa.spill_store_bytes;
        if (report.hw_isa.available && spill > 0u) {
            char buf[256];
            std::snprintf(buf, sizeof(buf), "Tier-1.5 spill detected: load=%llu store=%llu",
                          static_cast<unsigned long long>(report.hw_isa.spill_load_bytes),
                          static_cast<unsigned long long>(report.hw_isa.spill_store_bytes));
            add_finding(findings, 5, "high", 100.0 + static_cast<double>(spill),
                        report.requested_backend, report.case_name, buf);
        }
        if (report.hw_isa.available &&
            report.hw_isa.physical_vgprs > 96u &&
            report.hw_isa.physical_vgprs != 0xffffffffu) {
            char buf[256];
            std::snprintf(buf, sizeof(buf), "Tier-1.5 physical registers %llu > 96",
                          static_cast<unsigned long long>(report.hw_isa.physical_vgprs));
            add_finding(findings, 5, "medium",
                        static_cast<double>(report.hw_isa.physical_vgprs),
                        report.requested_backend, report.case_name, buf);
        }
        if (final_stage->peak_loop_live_regs > 64u) {
            char buf[256];
            std::snprintf(buf, sizeof(buf), "peak_loop_live_regs_32b=%u > 64",
                          final_stage->peak_loop_live_regs);
            add_finding(findings, 5, "medium",
                        static_cast<double>(final_stage->peak_loop_live_regs),
                        report.requested_backend, report.case_name, buf);
        }
    }
    std::stable_sort(findings.begin(), findings.end(),
                     [](const Finding &a, const Finding &b) noexcept {
                         if (a.score != b.score) { return a.score > b.score; }
                         if (a.oracle != b.oracle) { return a.oracle < b.oracle; }
                         if (a.backend != b.backend) { return a.backend < b.backend; }
                         return a.case_name < b.case_name;
                     });
}
bool write_summary_json(const std::string &path, const Options &options,
                        const std::vector<ReportSummary> &reports,
                        const std::vector<ReferenceAnalysis> &refs,
                        const std::vector<RefComparison> &comparisons,
                        const std::vector<Finding> &findings,
                        const OracleRunResult &oracle_result) noexcept {
    std::unordered_map<std::string, double> abi_baselines;
    for (const auto &baseline : oracle_result.abi_baselines) {
        if (baseline.available) { abi_baselines[baseline.backend] = baseline.cycles; }
    }
    std::string out;
    out.reserve(16384);
    out += "{\n";
    out += "  \"schema_version\": 2,\n";
    out += "  \"tool\": \"codegen_cost_harness\",\n";
    out += "  \"offline_only\": ";
    append_json_bool(out, options.offline_only);
    out += ",\n  \"case_filter\": ";
    append_json_string(out, options.case_filter);
    out += ",\n  \"backends\": [";
    for (size_t i = 0u; i < options.backends.size(); ++i) {
        if (i != 0u) { out += ", "; }
        append_json_string(out, options.backends[i]);
    }
    out += "],\n";
    out += "  \"reports\": [\n";
    for (size_t ri = 0u; ri < reports.size(); ++ri) {
        const auto &r = reports[ri];
        out += "    {\"requested_backend\": ";
        append_json_string(out, r.requested_backend);
        out += ", \"case\": ";
        append_json_string(out, r.case_name);
        out += ", \"stats_path\": ";
        append_json_string(out, r.stats_path);
        out += ", \"report_backend\": ";
        append_json_string(out, r.report_backend);
        out += ", \"route\": ";
        append_json_string(out, r.route);
        out += ", \"profile\": ";
        append_json_string(out, r.profile);
        out += ", \"target_desc\": ";
        append_json_string(out, r.target_desc);
        out += ", \"enable_fast_math\": ";
        append_json_bool(out, r.enable_fast_math);
        out += ", \"parsed\": ";
        append_json_bool(out, r.parsed);
        out += ", \"error\": ";
        append_json_string(out, r.error);
        auto *final_stage = r.final_stage();
        out += ", \"final_stage\": ";
        append_json_string(out, final_stage != nullptr ? final_stage->name : "");
        out += ", \"static_alu_cycles\": ";
        append_json_double(out, final_stage != nullptr ? final_stage->static_cycles : 0.0);
        out += ", \"dynamic_alu_cycles\": ";
        append_json_double(out, final_stage != nullptr ? final_stage->dynamic_cycles : 0.0);
        double raw_final = final_stage != nullptr ?
                               (final_stage->dynamic_cycles > 0.0 ? final_stage->dynamic_cycles : final_stage->static_cycles) :
                               0.0;
        double abi_overhead = 0.0;
        auto abi_it = abi_baselines.find(r.requested_backend);
        if (abi_it != abi_baselines.end()) {
            abi_overhead = abi_it->second;
        } else if (final_stage != nullptr) {
            abi_overhead = final_stage->abi_prologue_cycles;
        }
        out += ", \"raw_final_cycles\": ";
        append_json_double(out, raw_final);
        out += ", \"abi_overhead\": ";
        append_json_double(out, abi_overhead);
        out += ", \"body_cycles\": ";
        append_json_double(out, std::max(0.0, raw_final - abi_overhead));
        out += ", \"abi_prologue_instructions\": ";
        out += std::to_string(final_stage != nullptr ? final_stage->abi_prologue_instructions : 0u);
        out += ", \"abi_prologue_cycles\": ";
        append_json_double(out, final_stage != nullptr ? final_stage->abi_prologue_cycles : 0.0);
        out += ", \"metadata_load_count\": ";
        out += std::to_string(final_stage != nullptr ? final_stage->metadata_load_count : 0u);
        out += ", \"uniform_loads\": ";
        out += std::to_string(final_stage != nullptr ? final_stage->uniform_loads : 0u);
        out += ", \"dynamic_uniform_loads\": ";
        append_json_double(out, final_stage != nullptr ? final_stage->dynamic_uniform_loads : 0.0);
        out += ", \"dynamic_mem_cycles\": ";
        append_json_double(out, final_stage != nullptr ? final_stage->dynamic_mem_cycles : 0.0);
        out += ", \"dynamic_sync_cycles\": ";
        append_json_double(out, final_stage != nullptr ? final_stage->dynamic_sync_cycles : 0.0);
        out += ", \"wave_ops\": ";
        out += std::to_string(final_stage != nullptr ? final_stage->wave_ops : 0u);
        out += ", \"final_defects\": {";
        auto defect_field = [&](const char *name, uint32_t value, bool first) {
            if (!first) { out += ", "; }
            out += "\"";
            out += name;
            out += "\": ";
            out += std::to_string(value);
        };
        defect_field("uncontracted_fma_candidates", final_stage != nullptr ? final_stage->uncontracted_fma_candidates : 0u, true);
        defect_field("redundant_cast_roundtrips", final_stage != nullptr ? final_stage->redundant_cast_roundtrips : 0u, false);
        defect_field("unfolded_bitfield_decodes", final_stage != nullptr ? final_stage->unfolded_bitfield_decodes : 0u, false);
        defect_field("constant_foldable_ops", final_stage != nullptr ? final_stage->constant_foldable_ops : 0u, false);
        defect_field("dead_pure_instructions", final_stage != nullptr ? final_stage->dead_pure_instructions : 0u, false);
        defect_field("same_block_cse_duplicates", final_stage != nullptr ? final_stage->same_block_cse_duplicates : 0u, false);
        defect_field("fp_div_by_constant", final_stage != nullptr ? final_stage->fp_div_by_constant : 0u, false);
        defect_field("int_div_mod_by_constant", final_stage != nullptr ? final_stage->int_div_mod_by_constant : 0u, false);
        defect_field("loop_invariant_pure_ops", final_stage != nullptr ? final_stage->loop_invariant_pure_ops : 0u, false);
        defect_field("unpromoted_scalar_allocas", final_stage != nullptr ? final_stage->unpromoted_scalar_allocas : 0u, false);
        defect_field("unintended_libdevice_calls", final_stage != nullptr ? final_stage->unintended_libdevice_calls : 0u, false);
        out += "}";
        out += ", \"peak_live_regs_32b\": ";
        out += std::to_string(final_stage != nullptr ? final_stage->peak_live_regs : 0u);
        out += ", \"peak_loop_live_regs_32b\": ";
        out += std::to_string(final_stage != nullptr ? final_stage->peak_loop_live_regs : 0u);
        out += ", \"total_instructions\": ";
        out += std::to_string(final_stage != nullptr ? final_stage->total_instructions : 0u);
        out += ", \"hw_isa\": {\"available\": ";
        append_json_bool(out, r.hw_isa.available);
        out += ", \"source\": ";
        append_json_string(out, r.hw_isa.source);
        out += ", \"physical_vgprs\": ";
        out += std::to_string(r.hw_isa.physical_vgprs);
        out += ", \"spill_load_bytes\": ";
        out += std::to_string(r.hw_isa.spill_load_bytes);
        out += ", \"spill_store_bytes\": ";
        out += std::to_string(r.hw_isa.spill_store_bytes);
        out += ", \"isa_total_insts\": ";
        out += std::to_string(r.hw_isa.isa_total_insts);
        out += ", \"theoretical_occupancy\": ";
        append_json_double(out, r.hw_isa.theoretical_occupancy);
        out += "}, \"stages\": [";
        for (size_t si = 0u; si < r.stages.size(); ++si) {
            const auto &stage = r.stages[si];
            if (si != 0u) { out += ", "; }
            out += "{\"stage\": ";
            append_json_string(out, stage.name);
            out += ", \"total_instructions\": ";
            out += std::to_string(stage.total_instructions);
            out += ", \"static_alu_cycles\": ";
            append_json_double(out, stage.static_cycles);
            out += ", \"dynamic_alu_cycles\": ";
            append_json_double(out, stage.dynamic_cycles);
            out += ", \"abi_prologue_cycles\": ";
            append_json_double(out, stage.abi_prologue_cycles);
            out += ", \"metadata_load_count\": ";
            out += std::to_string(stage.metadata_load_count);
            out += ", \"peak_live_regs_32b\": ";
            out += std::to_string(stage.peak_live_regs);
            out += "}";
        }
        out += "]}";
        if (ri + 1u != reports.size()) { out += ","; }
        out += "\n";
    }
    out += "  ],\n  \"references\": [\n";
    for (size_t ri = 0u; ri < refs.size(); ++ri) {
        const auto &ref = refs[ri];
        out += "    {\"kind\": ";
        append_json_string(out, ref.kind);
        out += ", \"path\": ";
        append_json_string(out, ref.path);
        out += ", \"ok\": ";
        append_json_bool(out, ref.ok);
        out += ", \"error\": ";
        append_json_string(out, ref.error);
        out += ", \"static_alu_cycles\": ";
        append_json_double(out, ref.static_cycles);
        out += ", \"dynamic_alu_cycles\": ";
        append_json_double(out, ref.dynamic_cycles);
        out += ", \"total_instructions\": ";
        out += std::to_string(ref.total_instructions);
        out += ", \"peak_live_regs_32b\": ";
        out += std::to_string(ref.peak_live_regs);
        out += "}";
        if (ri + 1u != refs.size()) { out += ","; }
        out += "\n";
    }
    out += "  ],\n  \"reference_comparisons\": [\n";
    for (size_t ci = 0u; ci < comparisons.size(); ++ci) {
        const auto &cmp = comparisons[ci];
        out += "    {\"ref_kind\": ";
        append_json_string(out, cmp.ref_kind);
        out += ", \"backend\": ";
        append_json_string(out, cmp.backend);
        out += ", \"case\": ";
        append_json_string(out, cmp.case_name);
        out += ", \"ref_static_alu_cycles\": ";
        append_json_double(out, cmp.ref_static);
        out += ", \"ref_dynamic_alu_cycles\": ";
        append_json_double(out, cmp.ref_dynamic);
        out += ", \"native_static_alu_cycles\": ";
        append_json_double(out, cmp.native_static);
        out += ", \"native_dynamic_alu_cycles\": ";
        append_json_double(out, cmp.native_dynamic);
        out += ", \"ratio\": ";
        append_json_double(out, cmp.ratio);
        out += ", \"flagged\": ";
        append_json_bool(out, cmp.flagged);
        out += "}";
        if (ci + 1u != comparisons.size()) { out += ","; }
        out += "\n";
    }
    out += "  ],\n  \"abi_baselines\": [\n";
    for (size_t bi = 0u; bi < oracle_result.abi_baselines.size(); ++bi) {
        const auto &baseline = oracle_result.abi_baselines[bi];
        out += "    {\"backend\": ";
        append_json_string(out, baseline.backend);
        out += ", \"available\": ";
        append_json_bool(out, baseline.available);
        out += ", \"cycles\": ";
        append_json_double(out, baseline.cycles);
        out += "}";
        if (bi + 1u != oracle_result.abi_baselines.size()) { out += ","; }
        out += "\n";
    }
    out += "  ],\n  \"parity\": [\n";
    for (size_t pi = 0u; pi < oracle_result.parity.size(); ++pi) {
        const auto &p = oracle_result.parity[pi];
        out += "    {\"backend\": ";
        append_json_string(out, p.backend);
        out += ", \"case\": ";
        append_json_string(out, p.case_name);
        out += ", \"raw_final\": ";
        append_json_double(out, p.raw_final);
        out += ", \"abi_overhead\": ";
        append_json_double(out, p.abi_overhead);
        out += ", \"body_cycles\": ";
        append_json_double(out, p.body_cycles);
        out += ", \"min_body_cycles\": ";
        append_json_double(out, p.min_body_cycles);
        out += ", \"ratio\": ";
        append_json_double(out, p.ratio);
        out += ", \"abs_delta\": ";
        append_json_double(out, p.abs_delta);
        out += ", \"flagged\": ";
        append_json_bool(out, p.flagged);
        out += ", \"policy_strict_math\": ";
        append_json_bool(out, p.policy_strict_math);
        out += "}";
        if (pi + 1u != oracle_result.parity.size()) { out += ","; }
        out += "\n";
    }
    out += "  ],\n  \"metamorphic\": [\n";
    for (size_t mi = 0u; mi < oracle_result.metamorphic.size(); ++mi) {
        const auto &m = oracle_result.metamorphic[mi];
        out += "    {\"backend\": ";
        append_json_string(out, m.backend);
        out += ", \"base_static\": ";
        append_json_double(out, m.base_static);
        out += ", \"pert_static\": ";
        append_json_double(out, m.pert_static);
        out += ", \"static_abs_delta\": ";
        append_json_double(out, m.static_abs_delta);
        out += ", \"static_relative\": ";
        append_json_double(out, m.static_relative);
        out += ", \"base_dynamic\": ";
        append_json_double(out, m.base_dynamic);
        out += ", \"pert_dynamic\": ";
        append_json_double(out, m.pert_dynamic);
        out += ", \"dynamic_abs_delta\": ";
        append_json_double(out, m.dynamic_abs_delta);
        out += ", \"dynamic_relative\": ";
        append_json_double(out, m.dynamic_relative);
        out += ", \"flagged\": ";
        append_json_bool(out, m.flagged);
        out += "}";
        if (mi + 1u != oracle_result.metamorphic.size()) { out += ","; }
        out += "\n";
    }
    out += "  ],\n  \"lowering\": [\n";
    for (size_t li = 0u; li < oracle_result.lowering.size(); ++li) {
        const auto &l = oracle_result.lowering[li];
        out += "    {\"backend\": ";
        append_json_string(out, l.backend);
        out += ", \"case\": ";
        append_json_string(out, l.case_name);
        out += ", \"route\": ";
        append_json_string(out, l.route);
        out += ", \"xir_stage\": ";
        append_json_string(out, l.xir_stage);
        out += ", \"final_stage\": ";
        append_json_string(out, l.final_stage);
        out += ", \"xir_static\": ";
        append_json_double(out, l.xir_static);
        out += ", \"final_static\": ";
        append_json_double(out, l.final_static);
        out += ", \"abi_prefix_estimate\": ";
        append_json_double(out, l.abi_prefix_estimate);
        out += ", \"body_static\": ";
        append_json_double(out, l.body_static);
        out += ", \"lowering_delta\": ";
        append_json_double(out, l.lowering_delta);
        out += ", \"ratio\": ";
        append_json_double(out, l.ratio);
        out += ", \"flagged\": ";
        append_json_bool(out, l.flagged);
        out += ", \"pre_opt_recovery\": [";
        for (size_t ri2 = 0u; ri2 < l.pre_opt_recovery.size(); ++ri2) {
            const auto &rec = l.pre_opt_recovery[ri2];
            if (ri2 != 0u) { out += ", "; }
            out += "{\"pre_stage\": ";
            append_json_string(out, rec.pre_stage);
            out += ", \"post_stage\": ";
            append_json_string(out, rec.post_stage);
            out += ", \"pre_static\": ";
            append_json_double(out, rec.pre_static);
            out += ", \"post_static\": ";
            append_json_double(out, rec.post_static);
            out += ", \"recovered\": ";
            append_json_double(out, rec.recovered);
            out += ", \"recovered_ok\": ";
            append_json_bool(out, rec.recovered_ok);
            out += "}";
        }
        out += "]}";
        if (li + 1u != oracle_result.lowering.size()) { out += ","; }
        out += "\n";
    }
    out += "  ],\n  \"defects\": [\n";
    for (size_t fi = 0u; fi < findings.size(); ++fi) {
        const auto &f = findings[fi];
        out += "    {\"oracle\": ";
        out += std::to_string(f.oracle);
        out += ", \"severity\": ";
        append_json_string(out, f.severity);
        out += ", \"score\": ";
        append_json_double(out, f.score);
        out += ", \"backend\": ";
        append_json_string(out, f.backend);
        out += ", \"case\": ";
        append_json_string(out, f.case_name);
        out += ", \"message\": ";
        append_json_string(out, f.message);
        out += ", \"category\": ";
        append_json_string(out, f.category);
        out += ", \"hint\": ";
        append_json_string(out, f.hint);
        out += ", \"accepted_policy\": ";
        append_json_string(out, f.accepted_policy);
        out += ", \"abs_delta\": ";
        append_json_double(out, f.abs_delta);
        out += ", \"ratio\": ";
        append_json_double(out, f.ratio);
        out += "}";
        if (fi + 1u != findings.size()) { out += ","; }
        out += "\n";
    }
    out += "  ]\n}\n";
    fs::path out_path{path};
    std::error_code ec;
    if (out_path.has_parent_path()) {
        fs::create_directories(out_path.parent_path(), ec);
        ec.clear();
    }
    std::ofstream stream{out_path, std::ios::binary | std::ios::trunc};
    if (!stream.is_open()) { return false; }
    stream.write(out.data(), static_cast<std::streamsize>(out.size()));
    return bool(stream);
}
const char *safe_exe_path(int argc, char *argv[]) noexcept {
#ifdef _WIN32
    static char module_path[MAX_PATH]{};
    if (module_path[0] == '\0') {
        if (GetModuleFileNameA(nullptr, module_path, MAX_PATH) != 0u) {
            return module_path;
        }
    }
    if (argc > 0 && argv != nullptr && argv[0] != nullptr && argv[0][0] != '\0') {
        return argv[0];
    }
    return module_path[0] != '\0' ? module_path : ".";
#else
    return (argc > 0 && argv != nullptr && argv[0] != nullptr && argv[0][0] != '\0')
               ? argv[0]
               : ".";
#endif
}
void print_findings(const std::vector<Finding> &findings) {
    std::printf("\n=== Ranked Defects / Oracle Findings (%zu) ===\n", findings.size());
    if (findings.empty()) {
        std::printf("  (none)\n");
        return;
    }
    std::printf("%-4s %-6s %-10s %-6s %-8s %-9s %-22s %s\n",
                "Rank", "Oracle", "Category", "Severity", "Score", "Backend", "Case", "Message");
    for (size_t i = 0u; i < findings.size(); ++i) {
        const auto &f = findings[i];
        std::printf("%-4zu %-6d %-10s %-6s %-8.4g %-9s %-22s %s\n",
                    i + 1u, f.oracle, f.category.c_str(), f.severity.c_str(), f.score,
                    f.backend.c_str(), f.case_name.c_str(), f.message.c_str());
    }
}
}// namespace
int main(int argc, char *argv[]) {
    Options options;
    if (!parse_options(argc, argv, options)) {
        print_usage(safe_exe_path(argc, argv));
        return 2;
    }
    fs::path out_dir{options.out_dir};
    std::error_code ec;
    if (auto absolute_out = fs::absolute(out_dir, ec); !ec) {
        out_dir = absolute_out;
    }
    ec.clear();
    if (!options.offline_only) {
        fs::create_directories(out_dir, ec);
        if (ec) {
            std::fprintf(stderr, "failed to create output directory %s: %s\n",
                         options.out_dir.c_str(), ec.message().c_str());
            return 1;
        }
    }
    std::vector<ReportSummary> reports;
    int errors = 0;
    if (options.offline_only) {
        load_offline_reports(options, out_dir, reports, errors);
    } else {
        const char *exe = safe_exe_path(argc, argv);
        for (const auto &backend : options.backends) {
            Context context{exe};
            Device device = context.create_device(luisa::string_view{backend.data(), backend.size()});
            compile_corpus_for_backend(device, options, backend, out_dir, reports, errors);
        }
    }
    std::vector<ReferenceAnalysis> refs;
    if (!options.ref_dxil.empty()) {
        refs.push_back(analyze_ref_dxil(options.ref_dxil));
    }
    if (!options.ref_spirv.empty()) {
        refs.push_back(analyze_ref_spirv(options.ref_spirv));
    }
    if (!options.ref_ptx.empty()) {
        refs.push_back(analyze_ref_ptx(options.ref_ptx));
    }
    for (const auto &ref : refs) {
        if (ref.ok) {
            std::printf("[ref:%s] %s static=%.4g dynamic=%.4g insts=%llu peak_live=%u\n",
                        ref.kind.c_str(), ref.path.c_str(), ref.static_cycles,
                        ref.dynamic_cycles,
                        static_cast<unsigned long long>(ref.total_instructions),
                        ref.peak_live_regs);
        } else {
            ++errors;
            std::fprintf(stderr, "[ref:%s] %s FAILED: %s\n", ref.kind.c_str(),
                         ref.path.c_str(), ref.error.c_str());
        }
    }
    std::vector<Finding> findings;
    std::vector<RefComparison> comparisons;
    OracleRunResult oracle_result;
    run_oracles(options, reports, refs, findings, comparisons, oracle_result);
    print_findings(findings);
    if (!options.json_path.empty()) {
        if (!write_summary_json(options.json_path, options, reports, refs, comparisons, findings, oracle_result)) {
            std::fprintf(stderr, "failed to write JSON summary: %s\n",
                         options.json_path.c_str());
            return 1;
        }
        std::printf("\nWrote JSON summary: %s\n", options.json_path.c_str());
    }
    if (errors != 0) {
        std::fprintf(stderr, "codegen_cost_harness: %d error(s) encountered\n", errors);
        return 1;
    }
    return 0;
}
