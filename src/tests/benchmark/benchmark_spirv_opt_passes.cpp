// GPU benchmark & soundness-oracle suite for the SPIR-V optimization passes.
//
// Implements the twelve benchmark cases of `opt_passes/BENCHMARK_PLAN.md` §2 plus
// the measurement protocol of §3 (cold in-memory shader cache, warmup + batched
// samples, median/p10/p90/dispersion) and the static SPIR-V opcode census of
// §3.3.
//
// Usage
// -----
//   benchmark_spirv_opt_passes <backend> [--case ALL|BM-1|BM-2a|BM-2b|BM-3a|BM-3b|
//                                          BM-4a|BM-4b|BM-5a|BM-5b|BM-6|BM-7a|BM-7b]
//                                [--samples N] [--batch N] [--warmup N]
//                                [--json <path>] [--skip-static] [--verify-only]
//
//   <backend> is vk, dx or cuda.
//
// Design notes
// ------------
// * Every device is created with its own isolated in-memory `BinaryIO`
//   (`ColdBinaryIO` below, the same pattern as benchmark_vk_shader_compile.cpp),
//   so a persisted shader cache can never mask a compiler change.
// * On `vk` the suite forces `LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1` so the
//   native XIR -> SPIR-V route (the only route the passes under test live in) is
//   always taken; it never falls back to HLSL/DXC.
// * `LUISA_SPIRV_OPT_*` / `LUISA_XIR_*` are never touched, except inside BM-7a,
//   which explicitly A/Bs `LUISA_SPIRV_OPT_LEVEL` 2 vs 3 and restores the prior
//   value afterwards.
// * No exceptions: `_HAS_EXCEPTIONS=0` is the default configuration. Every
//   correctness or oracle failure is accumulated and reported through a non-zero
//   exit code instead of a throw.
// * Every `Buffer::copy_from` / `copy_to` argument is wrapped in `luisa::span{}`
//   so the file compiles in safe mode too.
//
// Static inspection
// -----------------
// When built with `LUISA_BENCHMARK_HAS_SPIRV_CODEGEN=1` (registered by
// src/tests/xmake.lua / CMakeLists.txt next to `lc-spirv`), each kernel's AST
// `Function` is compiled with `lc::spirv::SpirvCodegenEntry::compile_spirv()` and
// the resulting module is (a) validated against `SPV_ENV_VULKAN_1_2` and (b)
// walked word-by-word to count the opcodes the passes target. No external
// `spirv-dis` process is involved.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <yyjson.h>
#include <luisa/core/binary_io.h>
#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/dsl/shared.h>
#include <luisa/dsl/sugar.h>
#include <luisa/luisa-compute.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/rhi/device_interface.h>
#include <luisa/runtime/shader.h>
#include <luisa/runtime/stream.h>

#include "ut/ut.hpp"
#include "test_device.h"

#if defined(LUISA_BENCHMARK_HAS_SPIRV_CODEGEN)
#include <spirv-tools/libspirv.hpp>
#include <spirv/unified1/spirv.hpp11>

#include "spirv_codegen/cost_model.h"
#include "spirv_codegen/entry.h"
#endif

using namespace luisa;
using namespace luisa::compute;

// ---------------------------------------------------------------------------
// BM-3b's 16-byte aligned structured-buffer element (32 B stride, two float4).
// Declared at global scope so LUISA_STRUCT can specialise the DSL traits.
// ---------------------------------------------------------------------------
struct BmParticle {
    float4 pos;
    float4 vel;
};
LUISA_STRUCT(BmParticle, pos, vel) {};

namespace {

// ===========================================================================
// CLI
// ===========================================================================
struct Options {
    luisa::string backend;
    luisa::string case_filter{"ALL"};
    uint32_t samples{30u};
    uint32_t batch{20u};
    uint32_t warmup{10u};
    luisa::string json_path;
    luisa::string stats_dir;
    bool skip_static{false};
    bool verify_only{false};
};

void print_usage(const char *exe) noexcept {
    std::fprintf(
        stderr,
        "usage: %s <backend> [--case ALL|BM-1|BM-2a|BM-2b|BM-3a|BM-3b|BM-4a|BM-4b|"
        "BM-5a|BM-5b|BM-6|BM-7a|BM-7b]\n"
        "       [--samples N] [--batch N] [--warmup N] [--json <path>] "
        "[--stats-dir <dir>] [--skip-static] [--verify-only]\n"
        "\n"
        "  <backend>      vk, dx or cuda\n"
        "  --case NAME    run a single benchmark case (default: ALL)\n"
        "  --samples N    timed samples per case (default: 30)\n"
        "  --batch N      dispatches per sample before one synchronize "
        "(default: 20)\n"
        "  --warmup N     warmup dispatches per case (default: 10)\n"
        "  --json PATH    write a JSON report of every case\n"
        "  --stats-dir DIR emit ShaderOption::stats_file_path reports per case\n"
        "  --skip-static  skip the static SPIR-V opcode census / validation\n"
        "  --verify-only  only run the correctness oracles, no timing\n",
        exe);
}

[[nodiscard]] bool parse_options(int argc, char *argv[], Options &options) noexcept {
    if (argc < 2 || argv[1] == nullptr || argv[1][0] == '\0' || argv[1][0] == '-') {
        print_usage(argc > 0 && argv != nullptr ? argv[0] : "benchmark_spirv_opt_passes");
        return false;
    }
    options.backend = luisa::string{argv[1]};
    auto parse_u32 = [](const char *text, uint32_t fallback) noexcept {
        if (text == nullptr) { return fallback; }
        auto value = std::strtoul(text, nullptr, 10);
        return static_cast<uint32_t>(value);
    };
    for (auto i = 2; i < argc; i++) {
        std::string_view argument{argv[i]};
        auto take_value = [&]() noexcept -> const char * {
            return (i + 1 < argc) ? argv[++i] : nullptr;
        };
        if (argument == "--case") {
            auto value = take_value();
            if (value == nullptr) {
                std::fprintf(stderr, "--case requires a value\n");
                return false;
            }
            options.case_filter = luisa::string{value};
        } else if (argument == "--samples") {
            options.samples = std::max(1u, parse_u32(take_value(), options.samples));
        } else if (argument == "--batch") {
            options.batch = std::max(1u, parse_u32(take_value(), options.batch));
        } else if (argument == "--warmup") {
            options.warmup = parse_u32(take_value(), options.warmup);
        } else if (argument == "--json") {
            auto value = take_value();
            if (value == nullptr) {
                std::fprintf(stderr, "--json requires a path\n");
                return false;
            }
            options.json_path = luisa::string{value};
        } else if (argument == "--stats-dir") {
            auto value = take_value();
            if (value == nullptr) {
                std::fprintf(stderr, "--stats-dir requires a directory\n");
                return false;
            }
            options.stats_dir = luisa::string{value};
        } else if (argument == "--skip-static") {
            options.skip_static = true;
        } else if (argument == "--verify-only") {
            options.verify_only = true;
        } else {
            std::fprintf(stderr, "unknown argument '%s'\n", argv[i]);
            print_usage(argv[0]);
            return false;
        }
    }
    return true;
}

// The full case list, in the order the plan lists them.
constexpr const char *kCaseNames[] = {
    "BM-1", "BM-2a", "BM-2b", "BM-3a", "BM-3b", "BM-4a",
    "BM-4b", "BM-5a", "BM-5b", "BM-6", "BM-7a", "BM-7b"};

[[nodiscard]] bool case_selected(const Options &options, const char *name) noexcept {
    return options.case_filter == "ALL" || options.case_filter == name;
}

[[nodiscard]] bool case_filter_is_known(const Options &options) noexcept {
    if (options.case_filter == "ALL") { return true; }
    for (auto name : kCaseNames) {
        if (options.case_filter == name) { return true; }
    }
    return false;
}

// ===========================================================================
// Environment helpers
// ===========================================================================
void set_environment_variable(const char *name, const char *value) noexcept {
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

// Returns std::nullopt when the variable is unset (as opposed to empty).
[[nodiscard]] bool environment_variable_is_set(const char *name) noexcept {
    auto value = luisa::get_environment_variable(name);
    return value.has_value() && !value->empty();
}

// ===========================================================================
// Isolated in-memory BinaryIO (pattern of benchmark_vk_shader_compile.cpp)
// ===========================================================================
class ColdBinaryStream final : public BinaryStream {
private:
    luisa::vector<std::byte> _data;
    size_t _position{};

public:
    explicit ColdBinaryStream(luisa::span<const std::byte> data) noexcept
        : _data{data.begin(), data.end()} {}
    [[nodiscard]] size_t length() const noexcept override { return _data.size(); }
    [[nodiscard]] size_t pos() const noexcept override { return _position; }
    void read(luisa::span<std::byte> destination) noexcept override {
        if (_position > _data.size() ||
            destination.size() > _data.size() - _position) {
            std::memset(destination.data(), 0, destination.size());
            _position = _data.size();
            return;
        }
        std::memcpy(destination.data(), _data.data() + _position,
                    destination.size());
        _position += destination.size();
    }
    ~ColdBinaryStream() noexcept override = default;
};

class ColdBinaryIO final : public BinaryIO {
private:
    mutable std::unordered_map<std::string, std::vector<std::byte>> _cache;

public:
    mutable size_t cache_reads{};
    mutable size_t cache_writes{};
    void clear_shader_cache() const noexcept override { _cache.clear(); }
    [[nodiscard]] luisa::unique_ptr<BinaryStream>
    read_shader_bytecode(luisa::string_view name) const noexcept override {
        auto iterator = _cache.find(std::string{name});
        if (iterator == _cache.end()) { return nullptr; }
        return luisa::make_unique<ColdBinaryStream>(
            luisa::span<const std::byte>{iterator->second.data(),
                                         iterator->second.size()});
    }
    [[nodiscard]] luisa::unique_ptr<BinaryStream>
    read_shader_cache(luisa::string_view name) const noexcept override {
        ++cache_reads;
        return read_shader_bytecode(name);
    }
    [[nodiscard]] luisa::unique_ptr<BinaryStream>
    read_internal_shader(luisa::string_view) const noexcept override {
        return nullptr;
    }
    luisa::filesystem::path write_shader_bytecode(
        luisa::string_view name,
        luisa::span<const std::byte> data) const noexcept override {
        ++cache_writes;
        _cache[std::string{name}] = {data.begin(), data.end()};
        return {};
    }
    luisa::filesystem::path write_shader_cache(
        luisa::string_view name,
        luisa::span<const std::byte> data) const noexcept override {
        return write_shader_bytecode(name, data);
    }
    luisa::filesystem::path write_internal_shader(
        luisa::string_view,
        luisa::span<const std::byte>) const noexcept override {
        return {};
    }
    [[nodiscard]] size_t entry_count() const noexcept { return _cache.size(); }
};

// ===========================================================================
// Statistics
// ===========================================================================
struct SampleStats {
    double median{0.0};
    double p10{0.0};
    double p90{0.0};
    double dispersion{0.0};
};

[[nodiscard]] SampleStats summarize_samples(std::vector<double> values) noexcept {
    SampleStats stats;
    if (values.empty()) { return stats; }
    std::sort(values.begin(), values.end());
    auto percentile = [&values](double fraction) noexcept {
        if (values.size() == 1u) { return values.front(); }
        auto position = fraction * static_cast<double>(values.size() - 1u);
        auto index = static_cast<size_t>(position + 0.5);
        index = std::min(index, values.size() - 1u);
        return values[index];
    };
    stats.median = percentile(0.5);
    stats.p10 = percentile(0.1);
    stats.p90 = percentile(0.9);
    stats.dispersion = stats.median > 0.0 ? (stats.p90 - stats.p10) / stats.median : 0.0;
    return stats;
}

// ===========================================================================
// Static SPIR-V census
// ===========================================================================
struct SpvCounts {
    uint64_t words{0u};
    uint64_t modules{0u};
    uint64_t load{0u};
    uint64_t store{0u};
    uint64_t phi{0u};
    uint64_t branch_conditional{0u};
    uint64_t loop_merge{0u};
    uint64_t convert{0u};
    uint64_t shift{0u};
    uint64_t bitwise{0u};
    uint64_t function{0u};
    uint64_t select{0u};
    uint64_t aligned_16{0u};
    uint64_t nonwritable{0u};
    uint64_t aliased{0u};
    uint64_t no_contraction{0u};
    uint64_t cost_total_instructions{0u};
    double cost_static_alu_cycles{0.0};
    double cost_dynamic_alu_cycles{0.0};
    uint32_t cost_peak_live_regs_32b{0u};
    uint32_t cost_peak_loop_live_regs_32b{0u};
    uint32_t cost_constant_foldable_ops{0u};
    uint32_t cost_dead_pure_instructions{0u};
    uint32_t cost_uncontracted_fma_candidates{0u};
    uint32_t cost_unintended_libdevice_calls{0u};

    void accumulate(const SpvCounts &other) noexcept {
        words += other.words;
        modules += other.modules;
        load += other.load;
        store += other.store;
        phi += other.phi;
        branch_conditional += other.branch_conditional;
        loop_merge += other.loop_merge;
        convert += other.convert;
        shift += other.shift;
        bitwise += other.bitwise;
        function += other.function;
        select += other.select;
        aligned_16 += other.aligned_16;
        nonwritable += other.nonwritable;
        aliased += other.aliased;
        no_contraction += other.no_contraction;
        cost_total_instructions += other.cost_total_instructions;
        cost_static_alu_cycles += other.cost_static_alu_cycles;
        cost_dynamic_alu_cycles += other.cost_dynamic_alu_cycles;
        cost_peak_live_regs_32b += other.cost_peak_live_regs_32b;
        cost_peak_loop_live_regs_32b += other.cost_peak_loop_live_regs_32b;
        cost_constant_foldable_ops += other.cost_constant_foldable_ops;
        cost_dead_pure_instructions += other.cost_dead_pure_instructions;
        cost_uncontracted_fma_candidates += other.cost_uncontracted_fma_candidates;
        cost_unintended_libdevice_calls += other.cost_unintended_libdevice_calls;
    }
};

#if defined(LUISA_BENCHMARK_HAS_SPIRV_CODEGEN)

// The census re-compiles a kernel AST through the code generator outside the
// backend, so it has to declare the same device capabilities the backend's own
// codegen declares. Subgroup bits are the only ones any benchmark case relies on
// (BM-7a's warp collective); every other feature keeps its conservative default
// so the emitted module stays comparable to the backend's.
[[nodiscard]] lc::spirv::SpirvTargetFeatures census_target_features() noexcept {
    lc::spirv::SpirvTargetFeatures features{};
    features.subgroup_basic = true;
    features.subgroup_vote = true;
    features.subgroup_ballot = true;
    features.subgroup_shuffle = true;
    features.subgroup_arithmetic = true;
    features.subgroup_extended_types = true;
    return features;
}

// A memory-access instruction carries an optional memory-access mask followed by
// the literal alignment when `Aligned` is set.
[[nodiscard]] bool aligned_16_at_least(const uint32_t *instruction,
                                       uint32_t word_count,
                                       uint32_t mask_index) noexcept {
    if (word_count <= mask_index) { return false; }
    auto mask = instruction[mask_index];
    if ((mask & static_cast<uint32_t>(spv::MemoryAccessMask::Aligned)) == 0u) {
        return false;
    }
    if (word_count <= mask_index + 1u) { return false; }
    return instruction[mask_index + 1u] >= 16u;
}

// Walks the module body (5-word header) and counts the opcodes the SPIR-V passes
// target. `opcode = word & 0xffff`, `word_count = word >> 16`.
void count_spirv_opcodes(const std::vector<uint32_t> &binary,
                         SpvCounts &counts) noexcept {
    counts.words += binary.size();
    counts.modules += 1u;
    constexpr size_t header_words = 5u;
    auto index = header_words;
    while (index < binary.size()) {
        auto instruction = binary[index];
        auto opcode = instruction & 0xffffu;
        auto word_count = instruction >> 16u;
        if (word_count == 0u) { break; }
        if (index + word_count > binary.size()) { break; }
        auto operands = binary.data() + index;
        switch (static_cast<spv::Op>(opcode)) {
            case spv::Op::OpLoad:
                ++counts.load;
                if (aligned_16_at_least(operands, word_count, 4u)) { ++counts.aligned_16; }
                break;
            case spv::Op::OpStore:
                ++counts.store;
                if (aligned_16_at_least(operands, word_count, 3u)) { ++counts.aligned_16; }
                break;
            case spv::Op::OpPhi: ++counts.phi; break;
            case spv::Op::OpBranchConditional: ++counts.branch_conditional; break;
            case spv::Op::OpLoopMerge: ++counts.loop_merge; break;
            case spv::Op::OpFunction: ++counts.function; break;
            case spv::Op::OpSelect: ++counts.select; break;
            case spv::Op::OpConvertFToU:
            case spv::Op::OpConvertFToS:
            case spv::Op::OpConvertSToF:
            case spv::Op::OpConvertUToF:
            case spv::Op::OpUConvert:
            case spv::Op::OpSConvert:
            case spv::Op::OpFConvert: ++counts.convert; break;
            case spv::Op::OpShiftLeftLogical:
            case spv::Op::OpShiftRightLogical:
            case spv::Op::OpShiftRightArithmetic: ++counts.shift; break;
            case spv::Op::OpBitwiseOr:
            case spv::Op::OpBitwiseXor:
            case spv::Op::OpBitwiseAnd: ++counts.bitwise; break;
            case spv::Op::OpDecorate:
                if (word_count >= 3u) {
                    switch (static_cast<spv::Decoration>(operands[2])) {
                        case spv::Decoration::NonWritable: ++counts.nonwritable; break;
                        case spv::Decoration::Aliased: ++counts.aliased; break;
                        case spv::Decoration::NoContraction: ++counts.no_contraction; break;
                        default: break;
                    }
                }
                break;
            default: break;
        }
        index += word_count;
    }
}

// Compiles one kernel AST to SPIR-V through the same entry point the Vulkan
// backend uses, validates it for Vulkan 1.2, and accumulates the census.
[[nodiscard]] bool compile_and_count_spirv(Function function,
                                           const ShaderOption &option,
                                           SpvCounts &counts,
                                           std::string &error) noexcept {
    auto result = lc::spirv::SpirvCodegenEntry::compile_spirv(
        function, option, census_target_features());
    if (result.spv_bin.empty()) {
        error = "SPIR-V code generation produced an empty module";
        return false;
    }
    spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};
    std::string diagnostics;
    tools.SetMessageConsumer(
        [&diagnostics](spv_message_level_t, const char *,
                       const spv_position_t &, const char *message) {
            if (!diagnostics.empty()) { diagnostics.push_back('\n'); }
            diagnostics.append(message);
        });
    if (!tools.Validate(result.spv_bin.data(), result.spv_bin.size())) {
        error = "SPIR-V validation failed for a benchmark kernel";
        if (!diagnostics.empty()) {
            error += ": ";
            error += diagnostics;
        }
        return false;
    }
    count_spirv_opcodes(result.spv_bin, counts);
    lc::spirv::SpirvCostAnalyzeOptions cost_options;
    cost_options.profile = lc::cost::TargetArchProfile::GenericGPU;
    cost_options.enable_fast_math = option.enable_fast_math;
    cost_options.stage_name = "spirv_static";
    auto cost = lc::spirv::analyze_spirv_cost(
        luisa::span<const uint32_t>{result.spv_bin.data(), result.spv_bin.size()},
        cost_options);
    counts.cost_total_instructions += cost.total_instructions;
    counts.cost_static_alu_cycles += cost.alu.static_alu_cycles;
    counts.cost_dynamic_alu_cycles += cost.alu.dynamic_alu_cycles;
    counts.cost_peak_live_regs_32b += cost.pressure.peak_live_regs_32b;
    counts.cost_peak_loop_live_regs_32b += cost.pressure.peak_loop_live_regs_32b;
    counts.cost_constant_foldable_ops += cost.defects.constant_foldable_ops;
    counts.cost_dead_pure_instructions += cost.defects.dead_pure_instructions;
    counts.cost_uncontracted_fma_candidates += cost.defects.uncontracted_fma_candidates;
    counts.cost_unintended_libdevice_calls += cost.defects.unintended_libdevice_calls;
    return true;
}

#endif// LUISA_BENCHMARK_HAS_SPIRV_CODEGEN

// ===========================================================================
// Per-case result
// ===========================================================================
struct CaseResult {
    std::string name;
    std::string status{"OK"};
    std::string note;
    bool ok{true};
    bool timed{false};
    SampleStats timing;
    double throughput{0.0};
    std::string unit{"-"};
    bool static_done{false};
    SpvCounts spv;
    bool cost_stats_loaded{false};
    double static_alu_cycles{0.0};
    double dynamic_alu_cycles{0.0};
    uint32_t peak_live_regs_32b{0u};
    uint32_t physical_vgprs{0u};
    uint64_t spill_bytes{0u};

    void fail(std::string reason) noexcept {
        ok = false;
        status = "FAIL";
        if (note.empty()) {
            note = std::move(reason);
        } else {
            note += "; ";
            note += reason;
        }
    }
    void append_note(std::string text) noexcept {
        if (note.empty()) {
            note = std::move(text);
        } else {
            note += "; ";
            note += text;
        }
    }
};

// ===========================================================================
// Timing
// ===========================================================================
template<typename Enqueue>
[[nodiscard]] SampleStats time_batched(Stream &stream,
                                       uint32_t warmup,
                                       uint32_t samples,
                                       uint32_t batch,
                                       Enqueue &&enqueue) noexcept {
    for (auto i = 0u; i < warmup; i++) { enqueue(); }
    stream << synchronize();
    std::vector<double> values;
    values.reserve(samples);
    for (auto sample = 0u; sample < samples; sample++) {
        Clock clock;
        clock.tic();
        for (auto inner = 0u; inner < batch; inner++) { enqueue(); }
        stream << synchronize();
        values.emplace_back(clock.toc() / static_cast<double>(batch));
    }
    return summarize_samples(std::move(values));
}

// ===========================================================================
// Verification helpers
// ===========================================================================
struct Checker {
    std::string first_error;
    size_t mismatches{0u};
    size_t checked{0u};

    void exact_float(const char *label, size_t index,
                     float got, float expected) noexcept {
        ++checked;
        if (!(got == expected)) {
            ++mismatches;
            if (first_error.empty()) {
                char buffer[256];
                std::snprintf(buffer, sizeof(buffer),
                              "%s[%zu] got %.9g (0x%08x), expected %.9g (0x%08x)",
                              label, index, static_cast<double>(got),
                              bit_pattern(got), static_cast<double>(expected),
                              bit_pattern(expected));
                first_error = buffer;
            }
        }
    }

    void exact_u32(const char *label, size_t index,
                   uint32_t got, uint32_t expected) noexcept {
        ++checked;
        if (got != expected) {
            ++mismatches;
            if (first_error.empty()) {
                char buffer[256];
                std::snprintf(buffer, sizeof(buffer),
                              "%s[%zu] got %u (0x%08x), expected %u (0x%08x)",
                              label, index, got, got, expected, expected);
                first_error = buffer;
            }
        }
    }

    void near_float(const char *label, size_t index, float got,
                    double expected, double relative_tolerance) noexcept {
        ++checked;
        auto tolerance =
            relative_tolerance * std::max(1.0, std::abs(expected));
        if (!(std::abs(static_cast<double>(got) - expected) <= tolerance)) {
            ++mismatches;
            if (first_error.empty()) {
                char buffer[256];
                std::snprintf(buffer, sizeof(buffer),
                              "%s[%zu] got %.9g, expected %.9g (tolerance %.3g)",
                              label, index, static_cast<double>(got), expected,
                              tolerance);
                first_error = buffer;
            }
        }
    }

    [[nodiscard]] static uint32_t bit_pattern(float value) noexcept {
        uint32_t bits = 0u;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    }
};

// A deterministic sample set for the large buffers: the head, plus a strided
// walk across the whole range.
[[nodiscard]] std::vector<size_t> sampled_indices(size_t count, size_t head,
                                                  size_t stride_count) noexcept {
    std::vector<size_t> indices;
    auto head_count = std::min(head, count);
    indices.reserve(head_count + stride_count);
    for (size_t i = 0u; i < head_count; i++) { indices.emplace_back(i); }
    if (stride_count > 0u && count > 0u) {
        auto step = std::max<size_t>(1u, count / (stride_count + 1u));
        for (size_t i = 1u; i <= stride_count; i++) {
            auto index = std::min(count - 1u, i * step);
            indices.emplace_back(index);
        }
    }
    std::sort(indices.begin(), indices.end());
    indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
    return indices;
}

// ===========================================================================
// Benchmark context
// ===========================================================================
struct BenchContext {
    Device &device;
    Stream &stream;
    ColdBinaryIO &io;
    const Options &options;
    bool has_static_inspection{false};
};

[[nodiscard]] bool wants_static(const BenchContext &context) noexcept {
    return context.has_static_inspection && !context.options.skip_static;
}

[[nodiscard]] luisa::string cost_stats_path(const Options &options,
                                            std::string_view case_name) noexcept {
    if (options.stats_dir.empty()) { return {}; }
    std::string path{options.stats_dir.c_str()};
    path += "/";
    path += options.backend.c_str();
    path += "_";
    path += std::string{case_name};
    path += ".json";
    return luisa::string{path.c_str()};
}

[[nodiscard]] ShaderOption shader_option_with_cost_stats(
    const Options &options, std::string_view case_name,
    ShaderOption option = {}) noexcept {
    option.stats_file_path = cost_stats_path(options, case_name);
    return option;
}

// Appends the reason the static census did not run. Idempotent: cases that
// evaluate more than one configuration (BM-7a compiles two optimization levels)
// must not repeat the same explanation.
void report_static_unavailable(BenchContext &context, CaseResult &result) noexcept {
    std::string text;
    if (context.options.skip_static) {
        text = "static SPIR-V census skipped (--skip-static)";
    } else if (!context.has_static_inspection) {
        text = "static SPIR-V census unavailable "
               "(built without LUISA_BENCHMARK_HAS_SPIRV_CODEGEN)";
    } else {
        return;
    }
    if (result.note.find(text) == std::string::npos) {
        result.append_note(text);
    }
}

// ===========================================================================
// BM-1: Quantized Q4 packed-weight decode & dequant-matvec
// ===========================================================================
constexpr uint32_t bm1_n = 4u * 1024u * 1024u;// 4,194,304 outputs
constexpr uint32_t bm1_x_count = 8192u;       // 1024 sharing groups * 8 lanes
constexpr uint32_t bm1_scale_count = bm1_n / 8u;

[[nodiscard]] float bm1_unpack_q4_host(uint32_t packed, uint32_t lane) noexcept {
    auto raw = (packed >> (lane * 4u)) & 0xFu;
    // Deliberate packing scaffolding: a sign+scale tag in the upper bits.
    auto tagged = (raw & 0xFu) | ((packed & 0xFFFF0000u) << 8u);
    auto bits = tagged & 0xFu;
    return static_cast<float>(static_cast<int>(bits) - 8);
}

[[nodiscard]] float bm1_reference(uint32_t tid, const std::vector<uint32_t> &weights,
                                  const std::vector<float> &x,
                                  const std::vector<float> &scales) noexcept {
    auto w = weights[tid];
    auto scale = scales[tid >> 3u];
    auto acc = 0.0f;
    for (auto k = 0u; k < 8u; k++) {
        auto q = bm1_unpack_q4_host(w, k);
        auto xv = x[(tid & 1023u) * 8u + k];
        auto clamped = q < -7.0f ? -7.0f : (q > 7.0f ? 7.0f : q);
        acc += clamped * scale * xv;
    }
    return acc;
}

void run_bm1(BenchContext &context, CaseResult &result) {
    auto &device = context.device;
    auto &stream = context.stream;
    auto weights = device.create_buffer<uint32_t>(bm1_n);
    auto x = device.create_buffer<float>(bm1_x_count);
    auto scales = device.create_buffer<float>(bm1_scale_count);
    auto out = device.create_buffer<float>(bm1_n);

    std::vector<uint32_t> host_weights(bm1_n);
    std::vector<float> host_x(bm1_x_count);
    std::vector<float> host_scales(bm1_scale_count);
    auto state = 0x12345678u;
    auto next = [&state]() noexcept {
        state ^= state << 13u;
        state ^= state >> 17u;
        state ^= state << 5u;
        return state;
    };
    for (auto i = 0u; i < bm1_n; i++) { host_weights[i] = next(); }
    for (auto i = 0u; i < bm1_x_count; i++) {
        host_x[i] = static_cast<float>(next() & 0xFFFFu) / 65536.0f * 2.0f - 1.0f;
    }
    for (auto i = 0u; i < bm1_scale_count; i++) {
        host_scales[i] = 0.01f + static_cast<float>(next() & 0xFFu) / 255.0f * 0.01f;
    }

    Callable unpack_q4_lane = [](UInt packed, UInt lane) noexcept -> Float {
        auto shift = lane * 4u;
        auto raw = (packed >> shift) & 0xFu;
        auto tagged = (raw & 0xFu) | ((packed & 0xFFFF0000u) << 8u);
        return cast<float>(cast<int>(tagged & 0xFu) - 8);
    };
    Kernel1D kernel = [&unpack_q4_lane](BufferUInt weights,
                                        BufferFloat x,
                                        BufferFloat scales,
                                        BufferFloat out) noexcept {
        auto tid = dispatch_x();
        auto w = weights.read(tid);
        auto scale = scales.read(tid >> 3u);
        Float acc = def(0.0f);
        // The fixed 8-trip `!=` loop of the plan: loop-unroll + indvar target.
        UInt k = def(0u);
        $while (k != 8u) {
            auto q = unpack_q4_lane(w, k);
            auto xv = x.read((tid & 1023u) * 8u + k);
            // Nested select clamp -> select-to-min/max folding target.
            auto clamped = ite(q < -7.0f, -7.0f, ite(q > 7.0f, 7.0f, q));
            acc += clamped * scale * xv;
            k += 1u;
        };
        out.write(tid, acc);
    };

    stream << weights.copy_from(luisa::span{host_weights})
           << x.copy_from(luisa::span{host_x})
           << scales.copy_from(luisa::span{host_scales})
           << synchronize();

    auto shader = device.compile(
        kernel, shader_option_with_cost_stats(context.options, "BM-1"));

    // --- verification -----------------------------------------------------
    std::vector<float> host_out(bm1_n);
    stream << shader(weights, x, scales, out).dispatch(bm1_n)
           << out.copy_to(luisa::span{host_out})
           << synchronize();
    Checker checker;
    auto indices = sampled_indices(bm1_n, 4096u, 256u);
    for (auto index : indices) {
        auto expected = bm1_reference(static_cast<uint32_t>(index),
                                      host_weights, host_x, host_scales);
        checker.near_float("out", index, host_out[index], expected, 1e-5);
    }
    if (!checker.first_error.empty()) {
        result.fail("BM-1 correctness: " + checker.first_error);
    }
    result.append_note("checked " + std::to_string(checker.checked) + " outputs");

    // --- static census ----------------------------------------------------
    if (wants_static(context)) {
#if defined(LUISA_BENCHMARK_HAS_SPIRV_CODEGEN)
        std::string error;
        SpvCounts counts;
        if (!compile_and_count_spirv(kernel.function()->function(),
                                     ShaderOption{.enable_cache = false},
                                     counts, error)) {
            result.fail(error);
        } else {
            result.spv = counts;
            result.static_done = true;
        }
#else
        report_static_unavailable(context, result);
#endif
    } else {
        report_static_unavailable(context, result);
    }

    // --- timing -----------------------------------------------------------
    if (!context.options.verify_only) {
        result.timing = time_batched(
            stream, context.options.warmup, context.options.samples,
            context.options.batch,
            [&] { stream << shader(weights, x, scales, out).dispatch(bm1_n); });
        result.timed = true;
        result.unit = "Glane/s";
        result.throughput = result.timing.median > 0.0
                                ? static_cast<double>(bm1_n) * 8.0 /
                                      (result.timing.median * 1e6)
                                : 0.0;
    }
}

// ===========================================================================
// BM-2a: Divergent branch diamond
// ===========================================================================
constexpr uint32_t bm2a_w = 2048u;
constexpr uint32_t bm2a_h = 2048u;
constexpr uint32_t bm2a_n = bm2a_w * bm2a_h;// 4,194,304 threads

[[nodiscard]] float bm2a_reference(float base, float weight, uint32_t flag) noexcept {
    auto common = (base * 1.25f + 0.5f) * (base * 1.25f + 0.5f);
    return (flag & 1u) != 0u ? (common + weight * 2.0f) : (common - weight * 3.0f);
}

void run_bm2a(BenchContext &context, CaseResult &result) {
    auto &device = context.device;
    auto &stream = context.stream;
    auto a = device.create_buffer<float>(bm2a_n);
    auto b = device.create_buffer<float>(bm2a_n);
    auto flags = device.create_buffer<uint32_t>(bm2a_n);
    auto out = device.create_buffer<float>(bm2a_n);

    std::vector<float> host_a(bm2a_n);
    std::vector<float> host_b(bm2a_n);
    std::vector<uint32_t> host_flags(bm2a_n);
    for (auto i = 0u; i < bm2a_n; i++) {
        host_a[i] = static_cast<float>(i % 977u) * 0.001f;
        host_b[i] = 1.0f + static_cast<float>(i % 131u) * 0.01f;
        // Alternating 50/50 inside every warp: real divergence, not a uniform
        // branch the driver can speculate away.
        host_flags[i] = static_cast<uint32_t>(i ^ (i >> 1u)) & 1u;
    }

    Kernel2D kernel = [](BufferFloat a, BufferFloat b, BufferUInt flags,
                         BufferFloat out, UInt w, UInt h) noexcept {
        auto p = dispatch_id().xy();
        $if (p.x < w & p.y < h) {
            auto flag = flags.read(p.y * w + p.x);
            // Redundant inner guard: a control-flow-predication (A04) target.
            $if (p.x < w) {
                $if ((flag & 1u) != 0u) {
                    auto idx = p.y * w + p.x;
                    auto base = a.read(idx);
                    auto weight = b.read(idx);
                    auto common = (base * 1.25f + 0.5f) * (base * 1.25f + 0.5f);
                    out.write(idx, common + weight * 2.0f);
                } $else {
                    auto idx = p.y * w + p.x;
                    auto base = a.read(idx);
                    auto weight = b.read(idx);
                    auto common = (base * 1.25f + 0.5f) * (base * 1.25f + 0.5f);
                    out.write(idx, common - weight * 3.0f);
                };
            };
        };
    };

    stream << a.copy_from(luisa::span{host_a})
           << b.copy_from(luisa::span{host_b})
           << flags.copy_from(luisa::span{host_flags})
           << synchronize();

    auto shader = device.compile(
        kernel, shader_option_with_cost_stats(context.options, "BM-2a"));

    std::vector<float> host_out(bm2a_n);
    stream << shader(a, b, flags, out, bm2a_w, bm2a_h).dispatch(bm2a_w, bm2a_h)
           << out.copy_to(luisa::span{host_out})
           << synchronize();
    Checker checker;
    for (auto index : sampled_indices(bm2a_n, 4096u, 256u)) {
        auto expected = bm2a_reference(host_a[index], host_b[index],
                                       host_flags[index]);
        checker.near_float("out", index, host_out[index], expected, 1e-6);
    }
    if (!checker.first_error.empty()) {
        result.fail("BM-2a correctness: " + checker.first_error);
    }
    result.append_note("checked " + std::to_string(checker.checked) + " outputs");

    if (wants_static(context)) {
#if defined(LUISA_BENCHMARK_HAS_SPIRV_CODEGEN)
        std::string error;
        SpvCounts counts;
        if (!compile_and_count_spirv(kernel.function()->function(),
                                     ShaderOption{.enable_cache = false},
                                     counts, error)) {
            result.fail(error);
        } else {
            result.spv = counts;
            result.static_done = true;
        }
#else
        report_static_unavailable(context, result);
#endif
    } else {
        report_static_unavailable(context, result);
    }

    if (!context.options.verify_only) {
        result.timing = time_batched(
            stream, context.options.warmup, context.options.samples,
            context.options.batch,
            [&] {
                stream << shader(a, b, flags, out, bm2a_w, bm2a_h)
                              .dispatch(bm2a_w, bm2a_h);
            });
        result.timed = true;
        result.unit = "Gthread/s";
        result.throughput = result.timing.median > 0.0
                                ? static_cast<double>(bm2a_n) /
                                      (result.timing.median * 1e6)
                                : 0.0;
    }
}

// ===========================================================================
// BM-2b: Mandatory aliasing soundness trap
// ===========================================================================
constexpr uint32_t bm2b_n = 1024u * 1024u;

void run_bm2b(BenchContext &context, CaseResult &result) {
    auto &device = context.device;
    auto &stream = context.stream;
    // ONE device buffer bound to both `buf_a` and `buf_b`.
    auto aliased = device.create_buffer<float>(bm2b_n);
    auto other_idx = device.create_buffer<uint32_t>(bm2b_n);
    auto flags = device.create_buffer<uint32_t>(bm2b_n);
    auto out = device.create_buffer<float>(bm2b_n);

    std::vector<float> host_initial(bm2b_n, 7.0f);
    std::vector<uint32_t> host_other_idx(bm2b_n);
    std::vector<uint32_t> host_flags(bm2b_n);
    for (auto i = 0u; i < bm2b_n; i++) {
        // j == tid keeps the trap race-free (one writer per location) while still
        // making the store and the following load hit the same address.
        host_other_idx[i] = i;
        host_flags[i] = static_cast<uint32_t>(i ^ (i >> 2u)) & 1u;
    }

    Kernel1D kernel = [](BufferFloat buf_a, BufferFloat buf_b,
                         BufferUInt other_idx, BufferUInt flags) noexcept {
        auto tid = dispatch_x();
        auto j = other_idx.read(tid);
        $if ((flags.read(tid) & 1u) != 0u) {
            buf_b.write(j, 42.0f);// MAY alias buf_a[tid]!
            auto v = buf_a.read(tid);// must NOT be hoisted above the store
            buf_a.write(tid, v + 1.0f);
        } $else {
            buf_b.write(j, 99.0f);
            auto v = buf_a.read(tid);
            buf_a.write(tid, v + 2.0f);
        };
    };

    stream << aliased.copy_from(luisa::span{host_initial})
           << other_idx.copy_from(luisa::span{host_other_idx})
           << flags.copy_from(luisa::span{host_flags})
           << synchronize();

    auto shader = device.compile(
        kernel, shader_option_with_cost_stats(context.options, "BM-2b"));

    // The two kernel parameters are bound to the very same buffer.
    auto enqueue = [&] {
        stream << shader(aliased, aliased, other_idx, flags)
                      .dispatch(bm2b_n);
    };
    enqueue();
    std::vector<float> host_out(bm2b_n);
    stream << aliased.copy_to(luisa::span{host_out}) << synchronize();

    Checker checker;
    for (auto index : sampled_indices(bm2b_n, 4096u, 256u)) {
        auto expected = (host_flags[index] & 1u) != 0u ? 43.0f : 101.0f;
        checker.exact_float("aliased", index, host_out[index], expected);
    }
    if (!checker.first_error.empty()) {
        result.fail("BM-2b ALIASING MISCOMPILE: " + checker.first_error);
    } else {
        result.append_note("bit-exact aliasing soundness (checked " +
                           std::to_string(checker.checked) + " outputs)");
    }

    if (wants_static(context)) {
#if defined(LUISA_BENCHMARK_HAS_SPIRV_CODEGEN)
        std::string error;
        SpvCounts counts;
        if (!compile_and_count_spirv(kernel.function()->function(),
                                     ShaderOption{.enable_cache = false},
                                     counts, error)) {
            result.fail(error);
        } else {
            result.spv = counts;
            result.static_done = true;
        }
#else
        report_static_unavailable(context, result);
#endif
    } else {
        report_static_unavailable(context, result);
    }

    if (!context.options.verify_only) {
        result.timing = time_batched(stream, context.options.warmup,
                                     context.options.samples,
                                     context.options.batch, enqueue);
        result.timed = true;
        result.unit = "Gthread/s";
        result.throughput = result.timing.median > 0.0
                                ? static_cast<double>(bm2b_n) /
                                      (result.timing.median * 1e6)
                                : 0.0;
    }
}

// ===========================================================================
// BM-3a: Multi-row GEMM register-pressure canary
// ===========================================================================
// fp32 inputs with fp32 accumulation: `half` SSBOs need storage-16bit features
// on both vk and dx, and the plan allows fp32 tiles. The canary property under
// test (a 4x4 register micro-tile living across a 16-step K loop, read-only
// matrices re-indexed every step) is unchanged.
constexpr uint32_t bm3a_m = 1024u;
constexpr uint32_t bm3a_n = 1024u;
constexpr uint32_t bm3a_k = 1024u;
constexpr uint32_t bm3a_block = 16u;   // 16 x 16 threads
constexpr uint32_t bm3a_tile = 64u;    // 64 x 64 output tile per block
constexpr uint32_t bm3a_micro = 4u;    // 4 x 4 micro-tile per thread
constexpr uint32_t bm3a_k_step = 16u;  // shared-memory K depth

[[nodiscard]] double bm3a_reference(const std::vector<float> &a,
                                    const std::vector<float> &b,
                                    uint32_t m, uint32_t n) noexcept {
    auto sum = 0.0;
    for (auto k = 0u; k < bm3a_k; k++) {
        sum += static_cast<double>(a[m * bm3a_k + k]) *
               static_cast<double>(b[k * bm3a_n + n]);
    }
    return sum;
}

void run_bm3a(BenchContext &context, CaseResult &result) {
    auto &device = context.device;
    auto &stream = context.stream;
    auto a = device.create_buffer<float>(static_cast<size_t>(bm3a_m) * bm3a_k);
    auto b = device.create_buffer<float>(static_cast<size_t>(bm3a_k) * bm3a_n);
    auto c = device.create_buffer<float>(static_cast<size_t>(bm3a_m) * bm3a_n);

    std::vector<float> host_a(static_cast<size_t>(bm3a_m) * bm3a_k);
    std::vector<float> host_b(static_cast<size_t>(bm3a_k) * bm3a_n);
    auto state = 0x9e3779b9u;
    auto next = [&state]() noexcept {
        state ^= state << 13u;
        state ^= state >> 17u;
        state ^= state << 5u;
        return state;
    };
    for (auto &value : host_a) {
        value = static_cast<float>(next() & 0xFFFFu) / 32768.0f - 1.0f;
    }
    for (auto &value : host_b) {
        value = static_cast<float>(next() & 0xFFFFu) / 32768.0f - 1.0f;
    }

    Kernel2D kernel = [](BufferFloat a, BufferFloat b, BufferFloat c) noexcept {
        set_block_size(bm3a_block, bm3a_block, 1u);
        Shared<float> tile_a{bm3a_tile * bm3a_k_step};
        Shared<float> tile_b{bm3a_k_step * bm3a_tile};
        auto tx = thread_id().x;
        auto ty = thread_id().y;
        auto row0 = block_id().y * bm3a_tile;
        auto col0 = block_id().x * bm3a_tile;
        ArrayFloat<bm3a_micro * bm3a_micro> acc;
        for (auto i = 0u; i < bm3a_micro * bm3a_micro; i++) { acc[i] = 0.0f; }

        auto linear = ty * bm3a_block + tx;// 0 .. 255
        // 64x16 elements of A and 16x64 of B: four per thread each.
        $for (step, 0u, bm3a_k / bm3a_k_step) {
            for (auto i = 0u; i < 4u; i++) {
                auto index = i * (bm3a_block * bm3a_block) + linear;
                auto row = index / bm3a_k_step;
                auto col = index % bm3a_k_step;
                tile_a[index] = a.read((row0 + row) * bm3a_k +
                                       (step * bm3a_k_step + col));
                auto row_b = index / bm3a_tile;
                auto col_b = index % bm3a_tile;
                tile_b[index] = b.read((step * bm3a_k_step + row_b) * bm3a_n +
                                       (col0 + col_b));
            }
            sync_block();
            ArrayFloat<bm3a_micro> micro_a;
            ArrayFloat<bm3a_micro> micro_b;
            $for (kk, 0u, bm3a_k_step) {
                for (auto i = 0u; i < bm3a_micro; i++) {
                    micro_a[i] = tile_a[(ty * bm3a_micro + i) * bm3a_k_step + kk];
                    micro_b[i] = tile_b[kk * bm3a_tile + tx * bm3a_micro + i];
                }
                for (auto i = 0u; i < bm3a_micro; i++) {
                    for (auto j = 0u; j < bm3a_micro; j++) {
                        acc[i * bm3a_micro + j] += micro_a[i] * micro_b[j];
                    }
                }
            };
            sync_block();
        };
        auto base_row = row0 + ty * bm3a_micro;
        auto base_col = col0 + tx * bm3a_micro;
        for (auto i = 0u; i < bm3a_micro; i++) {
            for (auto j = 0u; j < bm3a_micro; j++) {
                c.write((base_row + i) * bm3a_n + (base_col + j),
                        acc[i * bm3a_micro + j]);
            }
        }
    };

    stream << a.copy_from(luisa::span{host_a})
           << b.copy_from(luisa::span{host_b})
           << synchronize();

    auto shader = device.compile(
        kernel, shader_option_with_cost_stats(context.options, "BM-3a"));
    // `dispatch` takes the total thread count: one thread per 4x4 micro-tile.
    auto threads = bm3a_m / bm3a_micro;
    auto enqueue = [&] { stream << shader(a, b, c).dispatch(threads, threads); };
    enqueue();

    std::vector<float> host_c(static_cast<size_t>(bm3a_m) * bm3a_n);
    stream << c.copy_to(luisa::span{host_c}) << synchronize();

    Checker checker;
    std::vector<size_t> indices;
    auto push = [&indices](uint32_t m, uint32_t n) noexcept {
        indices.emplace_back(static_cast<size_t>(m) * bm3a_n + n);
    };
    for (auto m : {0u, 1u, 15u, 16u, 63u, 64u, 511u, 1023u}) {
        for (auto n : {0u, 1u, 15u, 16u, 63u, 64u, 511u, 1023u}) { push(m, n); }
    }
    for (auto i = 0u; i < 96u; i++) {
        push((i * 37u + 11u) % bm3a_m, (i * 61u + 7u) % bm3a_n);
    }
    std::sort(indices.begin(), indices.end());
    indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
    for (auto index : indices) {
        auto m = static_cast<uint32_t>(index / bm3a_n);
        auto n = static_cast<uint32_t>(index % bm3a_n);
        auto expected = bm3a_reference(host_a, host_b, m, n);
        checker.near_float("c", index, host_c[index], expected, 1e-3);
    }
    if (!checker.first_error.empty()) {
        result.fail("BM-3a correctness: " + checker.first_error);
    }
    result.append_note("checked " + std::to_string(checker.checked) +
                       " GEMM outputs");

    if (wants_static(context)) {
#if defined(LUISA_BENCHMARK_HAS_SPIRV_CODEGEN)
        std::string error;
        SpvCounts counts;
        if (!compile_and_count_spirv(kernel.function()->function(),
                                     ShaderOption{.enable_cache = false},
                                     counts, error)) {
            result.fail(error);
        } else {
            result.spv = counts;
            result.static_done = true;
        }
#else
        report_static_unavailable(context, result);
#endif
    } else {
        report_static_unavailable(context, result);
    }

    if (!context.options.verify_only) {
        result.timing = time_batched(stream, context.options.warmup,
                                     context.options.samples,
                                     context.options.batch, enqueue);
        result.timed = true;
        result.unit = "TFLOP/s";
        auto flops = 2.0 * static_cast<double>(bm3a_m) *
                     static_cast<double>(bm3a_n) *
                     static_cast<double>(bm3a_k);
        result.throughput = result.timing.median > 0.0
                                ? flops / (result.timing.median * 1e9)
                                : 0.0;
    }
}

// ===========================================================================
// BM-3b: 16-byte aligned structured-buffer 9-tap stencil
// ===========================================================================
constexpr uint32_t bm3b_w = 1024u;
constexpr uint32_t bm3b_h = 1024u;
constexpr uint32_t bm3b_cells = bm3b_w * bm3b_h;

[[nodiscard]] BmParticle bm3b_reference(const std::vector<BmParticle> &particles,
                                        uint32_t x, uint32_t y) noexcept {
    auto acc = make_float4(0.0f);
    constexpr auto weight = 0.111111111f;
    for (auto dy = -1; dy <= 1; dy++) {
        for (auto dx = -1; dx <= 1; dx++) {
            auto xx = std::min<int>(std::max<int>(static_cast<int>(x) + dx, 0),
                                    static_cast<int>(bm3b_w) - 1);
            auto yy = std::min<int>(std::max<int>(static_cast<int>(y) + dy, 0),
                                    static_cast<int>(bm3b_h) - 1);
            auto &neighbor = particles[static_cast<size_t>(yy) * bm3b_w + xx];
            acc += neighbor.pos * weight;
        }
    }
    auto &center = particles[static_cast<size_t>(y) * bm3b_w + x];
    acc += center.pos * 0.5f;
    BmParticle result{};
    result.pos = acc;
    result.vel = center.vel + center.pos * 0.25f;
    return result;
}

void run_bm3b(BenchContext &context, CaseResult &result) {
    auto &device = context.device;
    auto &stream = context.stream;
    auto particles = device.create_buffer<BmParticle>(bm3b_cells);
    auto out = device.create_buffer<BmParticle>(bm3b_cells);

    std::vector<BmParticle> host_particles(bm3b_cells);
    for (auto i = 0u; i < bm3b_cells; i++) {
        auto f = static_cast<float>(i % 251u) * 0.01f;
        host_particles[i].pos = make_float4(f, f * 0.5f, f * 0.25f, 1.0f);
        host_particles[i].vel = make_float4(-f, f, -f * 2.0f, 0.0f);
    }

    Kernel2D kernel = [](BufferVar<BmParticle> particles,
                         BufferVar<BmParticle> out, UInt w, UInt h) noexcept {
        auto p = dispatch_id().xy();
        auto center = p.y * w + p.x;
        auto xi = cast<int>(p.x);
        auto yi = cast<int>(p.y);
        auto x_max = cast<int>(w) - 1;
        auto y_max = cast<int>(h) - 1;
        Float4 acc = def(make_float4(0.0f));
        for (auto dy = -1; dy <= 1; dy++) {
            for (auto dx = -1; dx <= 1; dx++) {
                // Associative index expression: ((y + dy) * W + (x + dx)).
                auto xx = min(max(xi + dx, 0), x_max);
                auto yy = min(max(yi + dy, 0), y_max);
                auto index = cast<uint>(yy) * w + cast<uint>(xx);
                acc += particles.read(index).pos * 0.111111111f;
            }
        }
        // Repeated reads of the center particle: load-CSE targets.
        auto center_pos = particles.read(center).pos;
        acc += center_pos * 0.5f;
        auto center_vel = particles.read(center).vel;
        Var<BmParticle> value;
        value.pos = acc;
        value.vel = center_vel + center_pos * 0.25f;
        out.write(center, value);
    };

    stream << particles.copy_from(luisa::span{host_particles}) << synchronize();

    auto shader = device.compile(
        kernel, shader_option_with_cost_stats(context.options, "BM-3b"));
    auto enqueue = [&] {
        stream << shader(particles, out, bm3b_w, bm3b_h).dispatch(bm3b_w, bm3b_h);
    };
    enqueue();

    std::vector<BmParticle> host_out(bm3b_cells);
    stream << out.copy_to(luisa::span{host_out}) << synchronize();

    Checker checker;
    for (auto index : sampled_indices(bm3b_cells, 2048u, 256u)) {
        auto x = static_cast<uint32_t>(index % bm3b_w);
        auto y = static_cast<uint32_t>(index / bm3b_w);
        auto expected = bm3b_reference(host_particles, x, y);
        auto got = host_out[index];
        for (auto component = 0u; component < 4u; component++) {
            checker.near_float("pos", index * 4u + component,
                               got.pos[component],
                               static_cast<double>(expected.pos[component]),
                               1e-5);
            checker.near_float("vel", index * 4u + component,
                               got.vel[component],
                               static_cast<double>(expected.vel[component]),
                               1e-5);
        }
    }
    if (!checker.first_error.empty()) {
        result.fail("BM-3b correctness: " + checker.first_error);
    }
    result.append_note("checked " + std::to_string(checker.checked) +
                       " stencil components");

    if (wants_static(context)) {
#if defined(LUISA_BENCHMARK_HAS_SPIRV_CODEGEN)
        std::string error;
        SpvCounts counts;
        if (!compile_and_count_spirv(kernel.function()->function(),
                                     ShaderOption{.enable_cache = false},
                                     counts, error)) {
            result.fail(error);
        } else {
            result.spv = counts;
            result.static_done = true;
            if (counts.aligned_16 == 0u) {
                result.append_note("no 16-byte Aligned memory access emitted");
            }
        }
#else
        report_static_unavailable(context, result);
#endif
    } else {
        report_static_unavailable(context, result);
    }

    if (!context.options.verify_only) {
        result.timing = time_batched(stream, context.options.warmup,
                                     context.options.samples,
                                     context.options.batch, enqueue);
        result.timed = true;
        result.unit = "GB/s";
        // 9 x 32 B neighbour reads + 32 B store per cell of nominal traffic.
        auto bytes = static_cast<double>(bm3b_cells) * (9.0 * 32.0 + 32.0);
        result.throughput = result.timing.median > 0.0
                                ? bytes / (result.timing.median * 1e6)
                                : 0.0;
    }
}

// ===========================================================================
// BM-4a: 16-tap constant-table separable convolution
// ===========================================================================
constexpr uint32_t bm4a_n = 4u * 1024u * 1024u;
constexpr uint32_t bm4a_taps = 16u;

// The exact tap table the kernel writes element by element.
[[nodiscard]] std::array<float, bm4a_taps> bm4a_tap_table() noexcept {
    std::array<float, bm4a_taps> taps{};
    taps[0] = 0.0625f;
    taps[1] = -0.125f;
    taps[2] = 0.1875f;
    taps[3] = 0.25f;
    taps[4] = -0.3125f;
    taps[5] = 0.375f;
    taps[6] = -0.4375f;
    taps[7] = 0.5f;
    taps[8] = 0.4375f;
    taps[9] = -0.375f;
    taps[10] = 0.3125f;
    taps[11] = -0.25f;
    taps[12] = 0.1875f;
    taps[13] = -0.125f;
    taps[14] = 0.0625f;
    taps[15] = 0.03125f;
    return taps;
}

// Reproduces the kernel's own scale expression exactly:
// (w.x + w.y + w.z + w.w) * (1 / (w.x + w.y + w.z + w.w)) * 0.5f. `volatile`
// keeps the host compiler from folding it with wider intermediate precision, so
// the reference is the same sequence of IEEE-754 operations the kernel performs.
[[nodiscard]] float bm4a_scale_host() noexcept {
    volatile float x = 0.25f;
    volatile float y = 0.5f;
    volatile float z = 0.75f;
    volatile float w = 1.0f;
    volatile float total = x + y + z + w;
    volatile float norm = 1.0f / total;
    volatile float scale = total * norm * 0.5f;
    return scale;
}

[[nodiscard]] float bm4a_reference(const std::vector<float> &in,
                                   size_t index) noexcept {
    auto taps = bm4a_tap_table();
    auto scale = bm4a_scale_host();
    auto acc = 0.0f;
    for (auto t = 0u; t < bm4a_taps; t++) {
        auto shift = static_cast<int>(t) - 8;
        auto src = static_cast<int>(index) + shift;
        src = std::min<int>(std::max<int>(src, 0), static_cast<int>(bm4a_n) - 1);
        acc += taps[t] * in[static_cast<size_t>(src)] * scale;
    }
    return acc;
}

void run_bm4a(BenchContext &context, CaseResult &result) {
    auto &device = context.device;
    auto &stream = context.stream;
    auto in = device.create_buffer<float>(bm4a_n);
    auto out = device.create_buffer<float>(bm4a_n);

    std::vector<float> host_in(bm4a_n);
    for (auto i = 0u; i < bm4a_n; i++) {
        host_in[i] = static_cast<float>(i % 1024u) * 0.001f - 0.5f;
    }
    auto taps = bm4a_tap_table();

    // Two helper callables repeating the same float4 composite literal: the
    // constant-unification (B10) and constant-array-hoisting (A19.4) target.
    Callable weight_norm = []() noexcept -> Float {
        auto weight = make_float4(0.25f, 0.5f, 0.75f, 1.0f);
        return 1.0f / (weight.x + weight.y + weight.z + weight.w);
    };
    Callable conv_tap = [&weight_norm](BufferFloat in, ArrayFloat<bm4a_taps> taps,
                                       UInt index, UInt tap) noexcept -> Float {
        auto weight = make_float4(0.25f, 0.5f, 0.75f, 1.0f);
        auto scale = (weight.x + weight.y + weight.z + weight.w) *
                     weight_norm() * 0.5f;
        auto shift = cast<int>(tap) - 8;
        auto src = min(max(cast<int>(index) + shift, 0),
                       static_cast<int>(bm4a_n) - 1);
        return taps[tap] * in.read(cast<uint>(src)) * scale;
    };
    Kernel1D kernel = [&conv_tap](BufferFloat in, BufferFloat out) noexcept {
        ArrayFloat<bm4a_taps> taps;
        taps[0] = 0.0625f;
        taps[1] = -0.125f;
        taps[2] = 0.1875f;
        taps[3] = 0.25f;
        taps[4] = -0.3125f;
        taps[5] = 0.375f;
        taps[6] = -0.4375f;
        taps[7] = 0.5f;
        taps[8] = 0.4375f;
        taps[9] = -0.375f;
        taps[10] = 0.3125f;
        taps[11] = -0.25f;
        taps[12] = 0.1875f;
        taps[13] = -0.125f;
        taps[14] = 0.0625f;
        taps[15] = 0.03125f;
        auto index = dispatch_x();
        Float acc = def(0.0f);
        // Dynamically indexed tap table: forces real per-thread local state
        // unless A19.4 hoists the table.
        $for (tap, 0u, bm4a_taps) {
            acc += conv_tap(in, taps, index, tap);
        };
        out.write(index, acc);
    };

    stream << in.copy_from(luisa::span{host_in}) << synchronize();

    auto shader = device.compile(
        kernel, shader_option_with_cost_stats(context.options, "BM-4a"));
    auto enqueue = [&] { stream << shader(in, out).dispatch(bm4a_n); };
    enqueue();

    std::vector<float> host_out(bm4a_n);
    stream << out.copy_to(luisa::span{host_out}) << synchronize();

    Checker checker;
    for (auto index : sampled_indices(bm4a_n, 4096u, 256u)) {
        auto expected = bm4a_reference(host_in, index);
        checker.near_float("out", index, host_out[index], expected, 1e-5);
    }
    if (!checker.first_error.empty()) {
        result.fail("BM-4a correctness: " + checker.first_error);
    }
    result.append_note("checked " + std::to_string(checker.checked) + " outputs");

    if (wants_static(context)) {
#if defined(LUISA_BENCHMARK_HAS_SPIRV_CODEGEN)
        std::string error;
        SpvCounts counts;
        if (!compile_and_count_spirv(kernel.function()->function(),
                                     ShaderOption{.enable_cache = false},
                                     counts, error)) {
            result.fail(error);
        } else {
            result.spv = counts;
            result.static_done = true;
        }
#else
        report_static_unavailable(context, result);
#endif
    } else {
        report_static_unavailable(context, result);
    }

    if (!context.options.verify_only) {
        result.timing = time_batched(stream, context.options.warmup,
                                     context.options.samples,
                                     context.options.batch, enqueue);
        result.timed = true;
        result.unit = "GB/s";
        auto bytes = static_cast<double>(bm4a_n) *
                     (static_cast<double>(bm4a_taps) * 4.0 + 4.0);
        result.throughput = result.timing.median > 0.0
                                ? bytes / (result.timing.median * 1e6)
                                : 0.0;
    }
}

// ===========================================================================
// BM-4b: 64-shader cold-compile & binary-size batch
// ===========================================================================
constexpr uint32_t bm4b_shaders = 64u;
constexpr uint32_t bm4b_rounds = 3u;
constexpr uint32_t bm4b_dispatch = 4096u;

using Bm4bKernel = Kernel1D<Buffer<float>>;

struct Bm4bEntry {
    Bm4bKernel kernel;
    Function function;
    uint32_t id;
};

[[nodiscard]] float bm4b_expected(uint32_t k, uint32_t index) noexcept {
    auto x = static_cast<float>(index);
    // The helper call and the guarded block are dead: the kernel boils down to
    // y * 0.9375 + k.
    auto y = x * static_cast<float>(k) + 1.0f;
    return y * 0.9375f + static_cast<float>(k);
}

// `round` is baked into the constants so that every round compiles 64 *distinct*
// shaders: no round can be served by the driver's in-process pipeline cache, so
// every round is a genuine cold compile.
[[nodiscard]] std::vector<Bm4bEntry> make_bm4b_kernels(uint32_t round) {
    std::vector<Bm4bEntry> entries;
    entries.reserve(bm4b_shaders);
    for (auto i = 0u; i < bm4b_shaders; i++) {
        auto k = i + 1u + round * bm4b_shaders;
        Callable folded_helper = [](Float value, Bool use_scaled) noexcept -> Float {
            return ite(use_scaled, value * 2.0f, value);
        };
        Bm4bKernel kernel = [&folded_helper, k](BufferFloat out) noexcept {
            auto index = dispatch_x();
            auto x = cast<float>(index);
            auto y = x * static_cast<float>(k) + 1.0f;
            // Constant-foldable predicate: `adce`/`ccp` delete the true arm and
            // then the whole helper call.
            auto dead = cast<uint>(3u) > cast<uint>(7u);
            y = folded_helper(y, dead);
            // Duplicate composite constant, unified by B10.
            auto weight = make_float4(0.5f, 0.25f, 0.125f, 0.0625f);
            auto scale = weight.x + weight.y + weight.z + weight.w;
            out.write(index, y * scale + static_cast<float>(k));
        };
        entries.emplace_back(Bm4bEntry{
            .kernel = kernel,
            .function = kernel.function()->function(),
            .id = k});
    }
    return entries;
}

void run_bm4b(BenchContext &context, CaseResult &result) {
    auto &device = context.device;
    auto &stream = context.stream;
    auto out = device.create_buffer<float>(bm4b_dispatch);

    std::vector<double> round_ms;
    round_ms.reserve(bm4b_rounds);
    auto cold_entries = make_bm4b_kernels(0u);
    auto verified = false;
    for (auto round = 0u; round < bm4b_rounds; round++) {
        // Distinct shaders per round, and an empty in-memory cache at the start
        // of every round: no artifact of a previous round can be read back.
        auto entries = (round == 0u) ? cold_entries : make_bm4b_kernels(round);
        context.io.clear_shader_cache();
        luisa::vector<Shader1D<Buffer<float>>> shaders;
        shaders.reserve(entries.size());
        Clock clock;
        clock.tic();
        for (auto &entry : entries) {
            shaders.emplace_back(device.compile(
                  entry.kernel,
                  shader_option_with_cost_stats(context.options, "BM-4b")));
        }
        auto elapsed = clock.toc();
        round_ms.emplace_back(elapsed);
        result.append_note("round " + std::to_string(round) + ": " +
                           std::to_string(elapsed) + " ms, " +
                           std::to_string(context.io.entry_count()) +
                           " cache entries");

        if (!verified) {
            verified = true;
            std::vector<float> host_out(bm4b_dispatch);
            stream << shaders.front()(out).dispatch(bm4b_dispatch)
                   << out.copy_to(luisa::span{host_out})
                   << synchronize();
            Checker checker;
            for (auto index : sampled_indices(bm4b_dispatch, 64u, 32u)) {
                checker.near_float("out", index, host_out[index],
                                   static_cast<double>(bm4b_expected(
                                       entries.front().id,
                                       static_cast<uint32_t>(index))),
                                   1e-5);
            }
            if (!checker.first_error.empty()) {
                result.fail("BM-4b shader-0 correctness: " + checker.first_error);
            }
            // Keep the compiled shaders alive for the whole measured window.
            static_cast<void>(shaders.size());
        }
    }
    auto stats = summarize_samples(round_ms);
    result.timing = stats;
    result.timed = true;
    result.unit = "ms/64shaders";
    result.throughput = 0.0;

    if (wants_static(context)) {
#if defined(LUISA_BENCHMARK_HAS_SPIRV_CODEGEN)
        SpvCounts counts;
        for (auto &entry : cold_entries) {
            std::string error;
            if (!compile_and_count_spirv(entry.function,
                                         ShaderOption{.enable_cache = false},
                                         counts, error)) {
                result.fail(error);
                break;
            }
        }
        result.spv = counts;
        result.static_done = true;
#else
        report_static_unavailable(context, result);
#endif
    } else {
        report_static_unavailable(context, result);
    }
}

// ===========================================================================
// BM-5a: Float-indexed affine grid
// ===========================================================================
constexpr uint32_t bm5a_dim = 2048u;
constexpr uint32_t bm5a_n = bm5a_dim * bm5a_dim;

[[nodiscard]] uint32_t bm5a_index(uint32_t px, uint32_t py) noexcept {
    auto fx = static_cast<float>(px & (bm5a_dim - 1u));
    auto fy = static_cast<float>(py & (bm5a_dim - 1u));
    return static_cast<uint32_t>(fy * 2048.0f + fx * 3.0f + 1.0f) &
           (bm5a_dim * bm5a_dim - 1u);
}

void run_bm5a(BenchContext &context, CaseResult &result) {
    auto &device = context.device;
    auto &stream = context.stream;
    auto in = device.create_buffer<float>(bm5a_n);
    auto out = device.create_buffer<float>(bm5a_n);

    std::vector<float> host_in(bm5a_n);
    for (auto i = 0u; i < bm5a_n; i++) {
        // Distinct, exactly representable values make every wrong index visible
        // to the bit-exact oracle. The former period-4096 input hid precisely
        // the address errors this case is meant to detect.
        host_in[i] = static_cast<float>(i);
    }

    Kernel2D kernel = [](BufferFloat in, BufferFloat out, UInt w) noexcept {
        auto p = dispatch_id().xy();
        // Written in the float domain, exact because every value stays below
        // 2^24: the uint -> float -> uint round trip is a pure re-index.
        auto fx = cast<float>(p.x & 2047u);
        auto fy = cast<float>(p.y & 2047u);
        auto idx = cast<uint>(fy * 2048.0f + fx * 3.0f + 1.0f) &
                   (2048u * 2048u - 1u);
        out.write(p.y * w + p.x, in.read(idx));
    };

    stream << in.copy_from(luisa::span{host_in}) << synchronize();
    auto shader = device.compile(
        kernel, shader_option_with_cost_stats(context.options, "BM-5a"));
    auto enqueue = [&] {
        stream << shader(in, out, bm5a_dim).dispatch(bm5a_dim, bm5a_dim);
    };
    enqueue();

    std::vector<float> host_out(bm5a_n);
    stream << out.copy_to(luisa::span{host_out}) << synchronize();

    Checker checker;
    auto collapsed_mask_is_observable = false;
    for (auto index : sampled_indices(bm5a_n, 4096u, 256u)) {
        auto px = static_cast<uint32_t>(index % bm5a_dim);
        auto py = static_cast<uint32_t>(index / bm5a_dim);
        auto source_index = bm5a_index(px, py);
        auto expected = host_in[source_index];
        collapsed_mask_is_observable |=
            expected != host_in[source_index & 4095u];
        checker.exact_float("out", index, host_out[index], expected);
    }
    if (!collapsed_mask_is_observable) {
        result.fail("BM-5a fixture is degenerate: replacing the final mask "
                    "with 4095 leaves every sampled oracle value unchanged");
    }
    if (!checker.first_error.empty()) {
        result.fail("BM-5a correctness: " + checker.first_error);
    }
    result.append_note("checked " + std::to_string(checker.checked) + " outputs");

    if (wants_static(context)) {
#if defined(LUISA_BENCHMARK_HAS_SPIRV_CODEGEN)
        std::string error;
        SpvCounts counts;
        if (!compile_and_count_spirv(kernel.function()->function(),
                                     ShaderOption{.enable_cache = false},
                                     counts, error)) {
            result.fail(error);
        } else {
            result.spv = counts;
            result.static_done = true;
        }
#else
        report_static_unavailable(context, result);
#endif
    } else {
        report_static_unavailable(context, result);
    }

    if (!context.options.verify_only) {
        result.timing = time_batched(stream, context.options.warmup,
                                     context.options.samples,
                                     context.options.batch, enqueue);
        result.timed = true;
        result.unit = "GB/s";
        auto bytes = 2.0 * static_cast<double>(bm5a_n) * 4.0;
        result.throughput = result.timing.median > 0.0
                                ? bytes / (result.timing.median * 1e6)
                                : 0.0;
    }
}

// ===========================================================================
// BM-5b: Strict-math & out-of-range precision oracle
// ===========================================================================
constexpr uint32_t bm5b_n = 256u * 1024u;
// 0x3f800001 == 1.00000011920928955078125f
constexpr uint32_t bm5b_a_bits = 0x3f800001u;
// 0x3f800002 == 1.0000002384185791015625f; -that == c
constexpr uint32_t bm5b_c_bits = 0xbf800002u;
constexpr uint32_t bm5b_out_of_range = (1u << 24u) + 1u;// 16777217

[[nodiscard]] float float_from_bits(uint32_t bits) noexcept {
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

[[nodiscard]] uint32_t bits_from_float(float value) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

// Non-contracted IEEE-754 reference: `volatile` forces the fmul to be rounded
// before the fadd, which is exactly the semantics A18 must preserve.
[[nodiscard]] float bm5b_mul_add_reference() noexcept {
    volatile float a = float_from_bits(bm5b_a_bits);
    volatile float b = float_from_bits(bm5b_a_bits);
    volatile float c = float_from_bits(bm5b_c_bits);
    volatile float product = a * b;
    volatile float sum = product + c;
    return sum;
}

// The contracted alternative, to prove the oracle actually discriminates.
[[nodiscard]] float bm5b_fma_reference() noexcept {
    auto a = float_from_bits(bm5b_a_bits);
    auto b = float_from_bits(bm5b_a_bits);
    auto c = float_from_bits(bm5b_c_bits);
    volatile float fused = std::fma(a, b, c);
    return fused;
}

void run_bm5b(BenchContext &context, CaseResult &result) {
    auto &device = context.device;
    auto &stream = context.stream;
    auto in_float = device.create_buffer<float>(4u);
    auto in_uint = device.create_buffer<uint32_t>(bm5b_n);
    auto out_float = device.create_buffer<float>(bm5b_n * 2u);
    auto out_uint = device.create_buffer<uint32_t>(bm5b_n);

    auto a = float_from_bits(bm5b_a_bits);
    auto b = float_from_bits(bm5b_a_bits);
    auto c = float_from_bits(bm5b_c_bits);
    std::vector<float> host_in_float{a, b, c, 0.0f};
    std::vector<uint32_t> host_in_uint(bm5b_n, bm5b_out_of_range);

    // --- host oracle sanity: the two IEEE-754 answers must actually differ ---
    auto mul_add_reference = bm5b_mul_add_reference();
    auto fma_reference = bm5b_fma_reference();
    if (bits_from_float(mul_add_reference) == bits_from_float(fma_reference)) {
        result.fail("BM-5b fixture is degenerate: fma == mul+add on this host");
    }

    // Kahan summation fixture: 1e8 + 4 rounds away the addend, and the
    // following -8 makes naive accumulation produce 99999992 rather than 1e8.
    std::array<float, 4> kahan_terms{
        1.0e8f, 4.0f, -8.0f, 0.0f};
    auto kahan_reference = [&kahan_terms]() noexcept {
        auto sum = 0.0f;
        auto compensation = 0.0f;
        for (auto term : kahan_terms) {
            auto y = term - compensation;
            auto t = sum + y;
            compensation = (t - sum) - y;
            sum = t;
        }
        return sum;
    }();
    auto naive_reference = [&kahan_terms]() noexcept {
        volatile float sum = 0.0f;
        for (auto term : kahan_terms) { sum = sum + term; }
        return sum;
    }();
    if (bits_from_float(kahan_reference) == bits_from_float(naive_reference)) {
        result.fail("BM-5b fixture is degenerate: Kahan and naive summation "
                    "produce the same bits on this host");
    }
    // The reference values are baked into the kernel as literals below, so they
    // must be reproducible from the same constants on the device.
    Kernel1D kernel = [](BufferFloat in_float, BufferUInt in_uint,
                         BufferFloat out_float, BufferUInt out_uint) noexcept {
        auto tid = dispatch_x();
        // (1) catastrophic cancellation: mul-then-add must stay un-contracted.
        auto a = in_float.read(0u);
        auto b = in_float.read(1u);
        auto c = in_float.read(2u);
        Float product = a * b;
        Float sum = product + c;
        // Kahan summation over the four fixture terms.
        Float compensated = def(0.0f);
        Float correction = def(0.0f);
        ArrayFloat<4> terms;
        terms[0] = 1.0e8f;
        terms[1] = 4.0f;
        terms[2] = -8.0f;
        terms[3] = 0.0f;
        $for (i, 0u, 4u) {
            auto y = terms[i] - correction;
            auto t = compensated + y;
            correction = (t - compensated) - y;
            compensated = t;
        };
        out_float.write(tid * 2u, sum);
        out_float.write(tid * 2u + 1u, compensated);
        // (2) out-of-range integer round trip: 2^24 + 1 must round to 2^24.
        auto raw = in_uint.read(tid);
        out_uint.write(tid, cast<uint>(cast<float>(raw)));
    };

    stream << in_float.copy_from(luisa::span{host_in_float})
           << in_uint.copy_from(luisa::span{host_in_uint})
           << synchronize();

    // Strict-math oracle: fast math must be off.
    auto shader = device.compile(
        kernel, shader_option_with_cost_stats(
            context.options, "BM-5b",
            ShaderOption{.enable_fast_math = false}));
    auto enqueue = [&] {
        stream << shader(in_float, in_uint, out_float, out_uint)
                      .dispatch(bm5b_n);
    };
    enqueue();

    std::vector<float> host_out_float(bm5b_n * 2u);
    std::vector<uint32_t> host_out_uint(bm5b_n);
    stream << out_float.copy_to(luisa::span{host_out_float})
           << out_uint.copy_to(luisa::span{host_out_uint})
           << synchronize();

    Checker checker;
    // Every thread computes the same two values; check a spread of them.
    for (auto index : sampled_indices(bm5b_n, 64u, 64u)) {
        checker.exact_u32("mul_add_bits", index,
                          bits_from_float(host_out_float[index * 2u]),
                          bits_from_float(mul_add_reference));
        checker.exact_u32("kahan_bits", index,
                          bits_from_float(host_out_float[index * 2u + 1u]),
                          bits_from_float(kahan_reference));
    }
    for (auto index : sampled_indices(bm5b_n, 4096u, 256u)) {
        checker.exact_u32("uint_round_trip", index, host_out_uint[index],
                          16777216u);
    }
    if (!checker.first_error.empty()) {
        result.fail("BM-5b STRICT-MATH ORACLE: " + checker.first_error);
    }
    {
        char note[320];
        std::snprintf(note, sizeof(note),
                      "mul+add reference 0x%08x, fused reference 0x%08x "
                      "(distinct=%s); checked %zu oracle values",
                      bits_from_float(mul_add_reference),
                      bits_from_float(fma_reference),
                      bits_from_float(mul_add_reference) ==
                              bits_from_float(fma_reference)
                          ? "no"
                          : "yes",
                      checker.checked);
        result.append_note(note);
    }

    if (wants_static(context)) {
#if defined(LUISA_BENCHMARK_HAS_SPIRV_CODEGEN)
        std::string error;
        SpvCounts counts;
        if (!compile_and_count_spirv(
                kernel.function()->function(),
                ShaderOption{.enable_cache = false, .enable_fast_math = false},
                counts, error)) {
            result.fail(error);
        } else {
            result.spv = counts;
            result.static_done = true;
        }
#else
        report_static_unavailable(context, result);
#endif
    } else {
        report_static_unavailable(context, result);
    }

    if (!context.options.verify_only) {
        result.timing = time_batched(stream, context.options.warmup,
                                     context.options.samples,
                                     context.options.batch, enqueue);
        result.timed = true;
        result.unit = "Gthread/s";
        result.throughput = result.timing.median > 0.0
                                ? static_cast<double>(bm5b_n) /
                                      (result.timing.median * 1e6)
                                : 0.0;
    }
}

// ===========================================================================
// BM-6: Spill / aggregate / dead-store & dead-loop cleanup
// ===========================================================================
constexpr uint32_t bm6_n = 1024u * 1024u;

struct Bm6Reference {
    float4 total;
};

[[nodiscard]] Bm6Reference bm6_reference(const std::vector<float4> &in,
                                         const std::vector<float> &extra,
                                         uint32_t tid) noexcept {
    std::array<float4, 8> acc{};
    for (auto &value : acc) { value = make_float4(0.0f); }
    for (auto k = 0u; k < 6u; k++) {
        auto slot = (tid + k) & 7u;
        auto index = (tid + k * 977u) & (bm6_n - 1u);
        acc[slot] = acc[slot] + in[index];
    }
    // The first store to `t` is dead; the surviving value is (in * 2) * 3.
    auto t = in[tid] * 2.0f;
    t = t * 3.0f;
    auto total = acc[0];
    for (auto i = 1u; i < 8u; i++) { total = total + acc[i]; }
    Bm6Reference result{};
    result.total = total + t + make_float4(extra[tid]);
    return result;
}

void run_bm6(BenchContext &context, CaseResult &result) {
    auto &device = context.device;
    auto &stream = context.stream;
    auto in = device.create_buffer<float4>(bm6_n);
    auto extra = device.create_buffer<float>(bm6_n);
    auto out = device.create_buffer<float4>(bm6_n);

    std::vector<float4> host_in(bm6_n);
    std::vector<float> host_extra(bm6_n);
    for (auto i = 0u; i < bm6_n; i++) {
        auto f = static_cast<float>(i % 509u) * 0.002f;
        host_in[i] = make_float4(f, -f, f * 0.5f, f + 1.0f);
        host_extra[i] = static_cast<float>(i % 97u) * 0.01f;
    }

    Kernel1D kernel = [](BufferFloat4 in, BufferFloat4 out,
                         BufferFloat extra) noexcept {
        auto tid = dispatch_x();
        // Local aggregate with a dynamic write index: SROA cannot fully
        // eliminate the alloca.
        ArrayFloat4<8> acc;
        for (auto i = 0u; i < 8u; i++) { acc[i] = make_float4(0.0f); }
        for (auto k = 0u; k < 6u; k++) {
            auto slot = (tid + k) & 7u;
            auto value = in.read((tid + k * 977u) & (bm6_n - 1u));
            Float4 current = acc[slot];
            acc[slot] = current + value;
        }
        // Overwritten temporary within the same block: dead-store elimination.
        Float4 t = in.read(tid);
        t = in.read(tid) * 2.0f;
        t = t * 3.0f;
        // Dead 0-trip loop (loop deletion target).
        $for (z, 0u, 0u) {
            t += make_float4(1.0f);
        };
        // Dead constant-false loop (loop deletion target).
        auto never = cast<uint>(3u) > cast<uint>(7u);
        $while (never) {
            t += make_float4(2.0f);
        };
        auto total = acc[0] + acc[1] + acc[2] + acc[3] +
                     acc[4] + acc[5] + acc[6] + acc[7];
        out.write(tid, total + t + make_float4(extra.read(tid)));
    };

    stream << in.copy_from(luisa::span{host_in})
           << extra.copy_from(luisa::span{host_extra})
           << synchronize();

    auto shader = device.compile(
        kernel, shader_option_with_cost_stats(context.options, "BM-6"));
    auto enqueue = [&] { stream << shader(in, out, extra).dispatch(bm6_n); };
    enqueue();

    std::vector<float4> host_out(bm6_n);
    stream << out.copy_to(luisa::span{host_out}) << synchronize();

    Checker checker;
    for (auto index : sampled_indices(bm6_n, 4096u, 256u)) {
        auto expected = bm6_reference(host_in, host_extra,
                                      static_cast<uint32_t>(index));
        auto got = host_out[index];
        for (auto component = 0u; component < 4u; component++) {
            checker.near_float("out", index * 4u + component,
                               got[component],
                               static_cast<double>(expected.total[component]),
                               1e-5);
        }
    }
    if (!checker.first_error.empty()) {
        result.fail("BM-6 correctness: " + checker.first_error);
    }
    result.append_note("checked " + std::to_string(checker.checked) +
                       " components");

    if (wants_static(context)) {
#if defined(LUISA_BENCHMARK_HAS_SPIRV_CODEGEN)
        std::string error;
        SpvCounts counts;
        if (!compile_and_count_spirv(kernel.function()->function(),
                                     ShaderOption{.enable_cache = false},
                                     counts, error)) {
            result.fail(error);
        } else {
            result.spv = counts;
            result.static_done = true;
        }
#else
        report_static_unavailable(context, result);
#endif
    } else {
        report_static_unavailable(context, result);
    }

    if (!context.options.verify_only) {
        result.timing = time_batched(stream, context.options.warmup,
                                     context.options.samples,
                                     context.options.batch, enqueue);
        result.timed = true;
        result.unit = "GB/s";
        auto bytes = static_cast<double>(bm6_n) * (6.0 * 16.0 + 16.0 * 2.0 + 4.0);
        result.throughput = result.timing.median > 0.0
                                ? bytes / (result.timing.median * 1e6)
                                : 0.0;
    }
}

// ===========================================================================
// BM-7a: Convergence safety oracle (opt level 2 vs 3)
// ===========================================================================
constexpr uint32_t bm7a_n = 64u * 1024u;
constexpr uint32_t bm7a_block = 64u;
constexpr uint32_t bm7a_table = 128u;
constexpr uint32_t bm7a_rounds = 4u;

[[nodiscard]] uint32_t bm7a_probe(const std::vector<uint32_t> &table,
                                 uint32_t key) noexcept {
    for (auto step = 0u; step < 16u; step++) {
        auto slot = (key + step) & (bm7a_table - 1u);
        auto value = table[slot];
        if (value == key) { return slot; }
        if (value == 0xffffffffu) { return 0xfffffffeu; }
    }
    return 0xffffffffu;
}

void run_bm7a(BenchContext &context, CaseResult &result) {
    auto &device = context.device;
    auto &stream = context.stream;

    std::vector<uint32_t> host_table(bm7a_table, 0xffffffffu);
    for (auto k = 0u; k < 48u; k++) {
        host_table[(k * 3u) % bm7a_table] = k * 2u;
    }
    std::vector<uint32_t> host_keys(bm7a_n);
    for (auto i = 0u; i < bm7a_n; i++) { host_keys[i] = i % 110u; }

    Callable probe = [](BufferUInt table, UInt key) noexcept -> UInt {
        $for (step, 0u, 16u) {
            auto slot = (key + step) & (bm7a_table - 1u);
            auto value = table.read(slot);
            $if (value == key) {
                $return(slot);
            };
            $if (value == 0xffffffffu) {
                $return(0xfffffffeu);
            };
        };
        return def(0xffffffffu);
    };

    Kernel1D kernel = [&probe](BufferUInt table, BufferUInt keys,
                               BufferUInt out) noexcept {
        set_block_size(bm7a_block, 1u, 1u);
        Shared<uint32_t> shared_values{bm7a_block};
        auto gid = dispatch_x();
        auto lid = thread_x();
        auto key = keys.read(gid);
        // Outlined callable with an early `$return` immediately before the warp
        // collective and the block barrier.
        auto hit = probe(table, key);
        auto found = ite(hit != 0xffffffffu, 1u, 0u);
        UInt acc = def(0u);
        $for (round, 0u, bm7a_rounds) {
            // Uniform control flow: every lane of the warp is active here.
            auto warp_total = warp_active_sum(found + round);
            acc += warp_total;
        };
        shared_values[lid] = acc + hit;
        sync_block();
        UInt block_total = def(0u);
        $for (j, 0u, bm7a_block) {
            block_total += shared_values[j];
        };
        out.write(gid, block_total);
    };

    auto table = device.create_buffer<uint32_t>(bm7a_table);
    auto keys = device.create_buffer<uint32_t>(bm7a_n);
    auto out = device.create_buffer<uint32_t>(bm7a_n);
    stream << table.copy_from(luisa::span{host_table})
           << keys.copy_from(luisa::span{host_keys})
           << synchronize();

    // --- CPU reference ----------------------------------------------------
    auto warp_size = std::max(1u, static_cast<uint32_t>(device.compute_warp_size()));
    std::vector<uint32_t> expected(bm7a_n, 0u);
    for (auto base = 0u; base < bm7a_n; base += bm7a_block) {
        std::vector<uint32_t> hits(bm7a_block, 0u);
        std::vector<uint32_t> found(bm7a_block, 0u);
        std::vector<uint32_t> lanes(bm7a_block, 0u);
        for (auto lid = 0u; lid < bm7a_block; lid++) {
            auto hit = bm7a_probe(host_table, host_keys[base + lid]);
            hits[lid] = hit;
            found[lid] = hit != 0xffffffffu ? 1u : 0u;
        }
        for (auto lid = 0u; lid < bm7a_block; lid++) {
            auto warp = lid / warp_size;
            auto warp_begin = warp * warp_size;
            auto warp_end = std::min(warp_begin + warp_size, bm7a_block);
            uint32_t acc = 0u;
            for (auto round = 0u; round < bm7a_rounds; round++) {
                uint32_t warp_total = 0u;
                for (auto lane = warp_begin; lane < warp_end; lane++) {
                    warp_total += found[lane] + round;
                }
                acc += warp_total;
            }
            lanes[lid] = acc + hits[lid];
        }
        uint32_t block_total = 0u;
        for (auto lid = 0u; lid < bm7a_block; lid++) { block_total += lanes[lid]; }
        for (auto lid = 0u; lid < bm7a_block; lid++) {
            expected[base + lid] = block_total;
        }
    }

    // --- run under two explicit optimization levels -----------------------
    auto previous_level = luisa::get_environment_variable("LUISA_SPIRV_OPT_LEVEL");
    auto previous_text = previous_level.has_value() ? *previous_level : luisa::string{};
    auto had_previous = previous_level.has_value();

    struct LevelRun {
        const char *level;
        const char *label;
    };
    // Level 2 (compute) then level 3 (full); BM-7a must be bit-exact on both.
    std::array<LevelRun, 2> levels{LevelRun{"2", "level2"}, LevelRun{"3", "level3"}};
    std::vector<double> timings;

    for (auto &run : levels) {
        set_environment_variable("LUISA_SPIRV_OPT_LEVEL", run.level);
        // A cold cache per configuration: the optimized binary is what the cache
        // stores, so a warm entry would hide the level change.
        context.io.clear_shader_cache();
        auto shader = device.compile(
            kernel, shader_option_with_cost_stats(
                context.options, "BM-7a",
                ShaderOption{.enable_cache = false}));
        stream << shader(table, keys, out).dispatch(bm7a_n) << synchronize();
        std::vector<uint32_t> host_out(bm7a_n);
        stream << out.copy_to(luisa::span{host_out}) << synchronize();

        Checker checker;
        for (auto index : sampled_indices(bm7a_n, 512u, 256u)) {
            checker.exact_u32("out", index, host_out[index], expected[index]);
        }
        if (!checker.first_error.empty()) {
            char buffer[512];
            std::snprintf(buffer, sizeof(buffer),
                          "BM-7a CONVERGENCE FAILURE at %s: %s",
                          run.label, checker.first_error.c_str());
            result.fail(buffer);
        } else {
            result.append_note(std::string{run.label} + ": " +
                               std::to_string(checker.checked) +
                               " block totals exact");
        }

        if (wants_static(context)) {
#if defined(LUISA_BENCHMARK_HAS_SPIRV_CODEGEN)
            std::string error;
            SpvCounts counts;
            if (!compile_and_count_spirv(kernel.function()->function(),
                                         ShaderOption{.enable_cache = false},
                                         counts, error)) {
                result.fail(std::string{run.label} + ": " + error);
            } else {
                result.spv.accumulate(counts);
                result.static_done = true;
                char buffer_text[160];
                std::snprintf(buffer_text, sizeof(buffer_text),
                              "%s spv_words=%llu loop_merge=%llu branches=%llu",
                              run.label,
                              static_cast<unsigned long long>(counts.words),
                              static_cast<unsigned long long>(counts.loop_merge),
                              static_cast<unsigned long long>(
                                  counts.branch_conditional));
                result.append_note(buffer_text);
            }
#else
            report_static_unavailable(context, result);
#endif
        } else {
            report_static_unavailable(context, result);
        }

        if (!context.options.verify_only) {
            auto stats = time_batched(stream, context.options.warmup,
                                      context.options.samples,
                                      context.options.batch,
                                      [&] {
                                          stream << shader(table, keys, out)
                                                        .dispatch(bm7a_n);
                                      });
            timings.emplace_back(stats.median);
            if (timings.size() == 1u) {
                result.timing = stats;
            } else if (stats.median < result.timing.median) {
                result.timing = stats;
            }
        }
    }

    // Restore the caller's environment exactly as it was.
    if (had_previous) {
        set_environment_variable("LUISA_SPIRV_OPT_LEVEL", previous_text.c_str());
    } else {
        set_environment_variable("LUISA_SPIRV_OPT_LEVEL", nullptr);
    }

    if (!context.options.verify_only) {
        result.timed = true;
        result.unit = "Gthread/s";
        result.throughput = result.timing.median > 0.0
                                ? static_cast<double>(bm7a_n) /
                                      (result.timing.median * 1e6)
                                : 0.0;
        if (timings.size() == 2u) {
            result.append_note("level2 " + std::to_string(timings[0]) +
                               " ms, level3 " + std::to_string(timings[1]) + " ms");
        }
    }
}

// ===========================================================================
// BM-7b: Read-only callable + dead arg + aliasing oracle
// ===========================================================================
constexpr uint32_t bm7b_n = 1024u;

void run_bm7b(BenchContext &context, CaseResult &result) {
    auto &device = context.device;
    auto &stream = context.stream;

    Callable ro_reader = [](BufferFloat ro_buf, UInt live_arg,
                            UInt dead_arg, UInt const_arg) noexcept -> Float {
        // `dead_arg` is intentionally unused: argument-role elimination target.
        static_cast<void>(dead_arg);
        auto base = ro_buf.read(live_arg & (bm7b_n - 1u));
        // `const_arg` is a compile-time constant at the call site.
        return base * 2.0f + cast<float>(const_arg);
    };

    // Case 1: no writable alias of `ro_buf` anywhere in the kernel.
    Kernel1D read_only_kernel = [&ro_reader](BufferFloat ro_buf,
                                            BufferFloat out) noexcept {
        auto tid = dispatch_x();
        out.write(tid, ro_reader(ro_buf, tid, 0u, 3u));
    };
    // Case 2: the kernel also writes `rw_buf`, which at runtime is the SAME
    // buffer as `ro_buf`. A wrong NonWritable on `ro_buf` would let the read be
    // hoisted above the store.
    Kernel1D aliased_kernel = [&ro_reader](BufferFloat ro_buf, BufferFloat rw_buf,
                                          BufferFloat out) noexcept {
        auto tid = dispatch_x();
        rw_buf.write(tid & (bm7b_n - 1u), cast<float>(tid) + 100.0f);
        out.write(tid, ro_reader(ro_buf, tid, 0u, 3u));
    };

    std::vector<float> host_initial(bm7b_n);
    for (auto i = 0u; i < bm7b_n; i++) {
        host_initial[i] = static_cast<float>(i) * 0.5f + 1.0f;
    }
    auto buffer = device.create_buffer<float>(bm7b_n);
    auto out = device.create_buffer<float>(bm7b_n);
    stream << buffer.copy_from(luisa::span{host_initial}) << synchronize();

    // --- Case 1 -----------------------------------------------------------
    auto read_only_shader = device.compile(
        read_only_kernel,
        shader_option_with_cost_stats(context.options, "BM-7b"));
    auto enqueue_case1 = [&] {
        stream << read_only_shader(buffer, out).dispatch(bm7b_n);
    };
    enqueue_case1();
    std::vector<float> host_out(bm7b_n);
    stream << out.copy_to(luisa::span{host_out}) << synchronize();
    Checker checker1;
    for (auto index : sampled_indices(bm7b_n, bm7b_n, 0u)) {
        auto expected = host_initial[index] * 2.0f + 3.0f;
        checker1.exact_float("ro_out", index, host_out[index], expected);
    }
    if (!checker1.first_error.empty()) {
        result.fail("BM-7b case 1: " + checker1.first_error);
    } else {
        result.append_note("case 1 " + std::to_string(checker1.checked) +
                           " values exact");
    }

    SpvCounts case1_counts;
    if (wants_static(context)) {
#if defined(LUISA_BENCHMARK_HAS_SPIRV_CODEGEN)
        std::string error;
        if (!compile_and_count_spirv(read_only_kernel.function()->function(),
                                     ShaderOption{.enable_cache = false},
                                     case1_counts, error)) {
            result.fail(std::string{"BM-7b case 1 static: "} + error);
        } else {
            result.static_done = true;
        }
#else
        report_static_unavailable(context, result);
#endif
    }

    // --- Case 2: ro_buf aliases the written rw_buf ------------------------
    // Reset the buffer first so the check is a genuine "store then reload".
    stream << buffer.copy_from(luisa::span{host_initial}) << synchronize();
    auto aliased_shader = device.compile(
        aliased_kernel,
        shader_option_with_cost_stats(context.options, "BM-7b"));
    auto enqueue_case2 = [&] {
        // The same device buffer is bound to both parameters.
        stream << aliased_shader(buffer, buffer, out).dispatch(bm7b_n);
    };
    enqueue_case2();
    std::vector<float> host_out2(bm7b_n);
    stream << out.copy_to(luisa::span{host_out2}) << synchronize();
    Checker checker2;
    for (auto index : sampled_indices(bm7b_n, bm7b_n, 0u)) {
        auto expected = (static_cast<float>(index) + 100.0f) * 2.0f + 3.0f;
        checker2.exact_float("alias_out", index, host_out2[index], expected);
    }
    if (!checker2.first_error.empty()) {
        result.fail("BM-7b case 2 ALIASING MISCOMPILE: " + checker2.first_error);
    } else {
        result.append_note("case 2 " + std::to_string(checker2.checked) +
                           " aliased values exact");
    }

    if (wants_static(context)) {
#if defined(LUISA_BENCHMARK_HAS_SPIRV_CODEGEN)
        SpvCounts case2_counts;
        std::string error;
        if (!compile_and_count_spirv(aliased_kernel.function()->function(),
                                     ShaderOption{.enable_cache = false},
                                     case2_counts, error)) {
            result.fail(std::string{"BM-7b case 2 static: "} + error);
        } else {
            result.spv.accumulate(case1_counts);
            result.spv.accumulate(case2_counts);
            result.static_done = true;
            char buffer_text[256];
            std::snprintf(buffer_text, sizeof(buffer_text),
                          "case1 nonwritable=%llu aliased=%llu functions=%llu; "
                          "case2 nonwritable=%llu aliased=%llu functions=%llu",
                          static_cast<unsigned long long>(case1_counts.nonwritable),
                          static_cast<unsigned long long>(case1_counts.aliased),
                          static_cast<unsigned long long>(case1_counts.function),
                          static_cast<unsigned long long>(case2_counts.nonwritable),
                          static_cast<unsigned long long>(case2_counts.aliased),
                          static_cast<unsigned long long>(case2_counts.function));
            result.append_note(buffer_text);
            // The read-only argument may not gain a NonWritable decoration just
            // because another argument of the same kernel is written: with a
            // runtime alias it must be the *least* decorated of the two.
            if (case2_counts.nonwritable > case1_counts.nonwritable) {
                result.fail("BM-7b case 2 gained a NonWritable decoration that "
                            "case 1 does not have");
            }
        }
#else
        report_static_unavailable(context, result);
#endif
    }

    if (!context.options.verify_only) {
        // Timed on the aliased case: it does strictly more work.
        result.timing = time_batched(stream, context.options.warmup,
                                     context.options.samples,
                                     context.options.batch,
                                     enqueue_case2);
        result.timed = true;
        result.unit = "Gthread/s";
        result.throughput = result.timing.median > 0.0
                                ? static_cast<double>(bm7b_n) /
                                      (result.timing.median * 1e6)
                                : 0.0;
    }
}

// ===========================================================================
// Reporting
// ===========================================================================
void print_table(const std::vector<CaseResult> &results) noexcept {
    std::printf("\n");
    std::printf("%-7s %-4s %10s %9s %9s %7s %11s %-12s %9s"
                " %6s %6s %6s %6s %6s %6s %6s %6s %6s %6s %6s %6s\n",
                "case", "ok", "median_ms", "p10_ms", "p90_ms", "disp%",
                "throughput", "unit", "spv_words",
                "load", "store", "phi", "br", "loop", "conv", "shift", "bitw",
                "al16", "nwrit", "alias", "nocontr");
    std::printf("%s\n", std::string(168u, '-').c_str());
    for (auto &result : results) {
        auto &spv = result.spv;
        auto median = result.timed ? result.timing.median : -1.0;
        auto p10 = result.timed ? result.timing.p10 : -1.0;
        auto p90 = result.timed ? result.timing.p90 : -1.0;
        auto dispersion = result.timed ? result.timing.dispersion * 100.0 : -1.0;
        char median_text[32];
        char p10_text[32];
        char p90_text[32];
        char dispersion_text[32];
        char throughput_text[32];
        auto format_optional = [](char *buffer, size_t size, double value) {
            if (value < 0.0) {
                std::snprintf(buffer, size, "-");
            } else {
                std::snprintf(buffer, size, "%.4f", value);
            }
        };
        format_optional(median_text, sizeof(median_text), median);
        format_optional(p10_text, sizeof(p10_text), p10);
        format_optional(p90_text, sizeof(p90_text), p90);
        format_optional(dispersion_text, sizeof(dispersion_text), dispersion);
        if (result.throughput > 0.0) {
            std::snprintf(throughput_text, sizeof(throughput_text), "%.4f",
                          result.throughput);
        } else {
            std::snprintf(throughput_text, sizeof(throughput_text), "-");
        }
        std::printf("%-7s %-4s %10s %9s %9s %7s %11s %-12s %9llu"
                    " %6llu %6llu %6llu %6llu %6llu %6llu %6llu %6llu"
                    " %6llu %6llu %6llu %6llu\n",
                    result.name.c_str(), result.ok ? "ok" : "FAIL",
                    median_text, p10_text, p90_text, dispersion_text,
                    throughput_text, result.unit.c_str(),
                    static_cast<unsigned long long>(spv.words),
                    static_cast<unsigned long long>(spv.load),
                    static_cast<unsigned long long>(spv.store),
                    static_cast<unsigned long long>(spv.phi),
                    static_cast<unsigned long long>(spv.branch_conditional),
                    static_cast<unsigned long long>(spv.loop_merge),
                    static_cast<unsigned long long>(spv.convert),
                    static_cast<unsigned long long>(spv.shift),
                    static_cast<unsigned long long>(spv.bitwise),
                    static_cast<unsigned long long>(spv.aligned_16),
                    static_cast<unsigned long long>(spv.nonwritable),
                    static_cast<unsigned long long>(spv.aliased),
                    static_cast<unsigned long long>(spv.no_contraction));

    }
    std::printf("\n");
    for (auto &result : results) {
        if (!result.note.empty()) {
            std::printf("  %-7s %s\n", result.name.c_str(), result.note.c_str());
        }
    }
    std::printf("\n");
    // Flush explicitly: the report must not depend on the process reaching a
    // clean CRT exit (device teardown on some backends can end the process).
    std::fflush(stdout);
}

[[nodiscard]] std::string json_escape(std::string_view text) noexcept {
    std::string escaped;
    escaped.reserve(text.size() + 8u);
    for (auto character : text) {
        switch (character) {
            case '"': escaped += "\\\""; break;
            case '\\': escaped += "\\\\"; break;
            case '\n': escaped += "\\n"; break;
            case '\r': escaped += "\\r"; break;
            case '\t': escaped += "\\t"; break;
            default:
                if (static_cast<unsigned char>(character) < 0x20u) {
                    char buffer[8];
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x",
                                  static_cast<unsigned>(character));
                    escaped += buffer;
                } else {
                    escaped += character;
                }
                break;
        }
    }
    return escaped;
}

void load_cost_stats_summary(const Options &options, CaseResult &result) noexcept {
    if (options.stats_dir.empty()) { return; }
    auto path = cost_stats_path(options, result.name);
    std::ifstream input{std::filesystem::path{path.c_str()}, std::ios::binary};
    if (!input.is_open()) { return; }
    input.seekg(0, std::ios::end);
    auto end = input.tellg();
    if (end <= 0) { return; }
    input.seekg(0, std::ios::beg);
    std::string bytes(static_cast<size_t>(end), '\0');
    input.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!input) { return; }
    auto *doc = yyjson_read(bytes.data(), bytes.size(), YYJSON_READ_NOFLAG);
    if (doc == nullptr) { return; }
    auto *root = yyjson_doc_get_root(doc);
    auto *stages = root == nullptr ? nullptr : yyjson_obj_get(root, "stages");
    if (stages != nullptr && yyjson_is_arr(stages) && yyjson_arr_size(stages) > 0u) {
        auto *stage = yyjson_arr_get(stages, yyjson_arr_size(stages) - 1u);
        auto *alu = yyjson_obj_get(stage, "alu");
        auto *pressure = yyjson_obj_get(stage, "pressure");
        if (alu != nullptr) {
            auto *sv = yyjson_obj_get(alu, "static_alu_cycles");
            auto *dv = yyjson_obj_get(alu, "dynamic_alu_cycles");
            if (sv != nullptr && yyjson_is_num(sv)) { result.static_alu_cycles = yyjson_get_num(sv); }
            if (dv != nullptr && yyjson_is_num(dv)) { result.dynamic_alu_cycles = yyjson_get_num(dv); }
        }
        if (pressure != nullptr) {
            auto *pv = yyjson_obj_get(pressure, "peak_live_regs_32b");
            if (pv != nullptr && yyjson_is_uint(pv)) {
                result.peak_live_regs_32b = static_cast<uint32_t>(yyjson_get_uint(pv));
            }
        }
    }
    auto *hw = yyjson_obj_get(root, "hw_isa");
    if (hw != nullptr) {
        auto *vgpr = yyjson_obj_get(hw, "physical_vgprs");
        auto *sl = yyjson_obj_get(hw, "spill_load_bytes");
        auto *ss = yyjson_obj_get(hw, "spill_store_bytes");
        if (vgpr != nullptr && yyjson_is_uint(vgpr)) {
            result.physical_vgprs = static_cast<uint32_t>(yyjson_get_uint(vgpr));
        }
        if (sl != nullptr && yyjson_is_uint(sl)) {
            result.spill_bytes += yyjson_get_uint(sl);
        }
        if (ss != nullptr && yyjson_is_uint(ss)) {
            result.spill_bytes += yyjson_get_uint(ss);
        }
    }
    result.cost_stats_loaded = true;
    yyjson_doc_free(doc);
}

[[nodiscard]] bool write_json_report(const Options &options,
                                     const std::vector<CaseResult> &results,
                                     bool all_ok) noexcept {
    if (options.json_path.empty()) { return true; }
    FILE *file = std::fopen(options.json_path.c_str(), "wb");
    if (file == nullptr) {
        std::fprintf(stderr, "could not open '%s' for writing\n",
                     options.json_path.c_str());
        return false;
    }
    std::fprintf(file, "{\n");
    std::fprintf(file, "  \"backend\": \"%s\",\n",
                 json_escape(luisa::string_view{options.backend}).c_str());
    std::fprintf(file, "  \"case\": \"%s\",\n",
                 json_escape(luisa::string_view{options.case_filter}).c_str());
    std::fprintf(file, "  \"samples\": %u,\n", options.samples);
    std::fprintf(file, "  \"batch\": %u,\n", options.batch);
    std::fprintf(file, "  \"warmup\": %u,\n", options.warmup);
    std::fprintf(file, "  \"verify_only\": %s,\n",
                 options.verify_only ? "true" : "false");
    std::fprintf(file, "  \"static_inspection\": %s,\n",
                 options.skip_static ? "false" : "true");
    std::fprintf(file, "  \"all_ok\": %s,\n", all_ok ? "true" : "false");
    std::fprintf(file, "  \"cases\": [\n");
    for (size_t i = 0; i < results.size(); i++) {
        auto &result = results[i];
        auto &spv = result.spv;
        std::fprintf(file, "    {\n");
        std::fprintf(file, "      \"name\": \"%s\",\n",
                     json_escape(result.name).c_str());
        std::fprintf(file, "      \"ok\": %s,\n", result.ok ? "true" : "false");
        std::fprintf(file, "      \"status\": \"%s\",\n",
                     json_escape(result.status).c_str());
        std::fprintf(file, "      \"timed\": %s,\n",
                     result.timed ? "true" : "false");
        if (result.timed) {
            std::fprintf(file, "      \"median_ms\": %.6f,\n", result.timing.median);
            std::fprintf(file, "      \"p10_ms\": %.6f,\n", result.timing.p10);
            std::fprintf(file, "      \"p90_ms\": %.6f,\n", result.timing.p90);
            std::fprintf(file, "      \"dispersion\": %.6f,\n",
                         result.timing.dispersion);
        } else {
            std::fprintf(file, "      \"median_ms\": null,\n");
            std::fprintf(file, "      \"p10_ms\": null,\n");
            std::fprintf(file, "      \"p90_ms\": null,\n");
            std::fprintf(file, "      \"dispersion\": null,\n");
        }
        std::fprintf(file, "      \"throughput\": %.6f,\n", result.throughput);
        std::fprintf(file, "      \"throughput_unit\": \"%s\",\n",
                     json_escape(result.unit).c_str());
        std::fprintf(file, "      \"cost_stats_loaded\": %s,\n",
                     result.cost_stats_loaded ? "true" : "false");
        std::fprintf(file, "      \"static_alu_cycles\": %.6f,\n",
                     result.static_alu_cycles);
        std::fprintf(file, "      \"dynamic_alu_cycles\": %.6f,\n",
                     result.dynamic_alu_cycles);
        std::fprintf(file, "      \"peak_live_regs_32b\": %u,\n",
                     result.peak_live_regs_32b);
        std::fprintf(file, "      \"physical_vgprs\": %u,\n",
                     result.physical_vgprs);
        std::fprintf(file, "      \"spill_bytes\": %llu,\n",
                     static_cast<unsigned long long>(result.spill_bytes));
        std::fprintf(file, "      \"note\": \"%s\",\n",
                     json_escape(result.note).c_str());
        std::fprintf(file, "      \"static\": {\n");
        std::fprintf(file, "        \"available\": %s,\n",
                     result.static_done ? "true" : "false");
        std::fprintf(file, "        \"modules\": %llu,\n",
                     static_cast<unsigned long long>(spv.modules));
        std::fprintf(file, "        \"spv_words\": %llu,\n",
                     static_cast<unsigned long long>(spv.words));
        std::fprintf(file, "        \"op_load\": %llu,\n",
                     static_cast<unsigned long long>(spv.load));
        std::fprintf(file, "        \"op_store\": %llu,\n",
                     static_cast<unsigned long long>(spv.store));
        std::fprintf(file, "        \"op_phi\": %llu,\n",
                     static_cast<unsigned long long>(spv.phi));
        std::fprintf(file, "        \"op_branch_conditional\": %llu,\n",
                     static_cast<unsigned long long>(spv.branch_conditional));
        std::fprintf(file, "        \"op_loop_merge\": %llu,\n",
                     static_cast<unsigned long long>(spv.loop_merge));
        std::fprintf(file, "        \"op_convert\": %llu,\n",
                     static_cast<unsigned long long>(spv.convert));
        std::fprintf(file, "        \"op_shift\": %llu,\n",
                     static_cast<unsigned long long>(spv.shift));
        std::fprintf(file, "        \"op_bitwise\": %llu,\n",
                     static_cast<unsigned long long>(spv.bitwise));
        std::fprintf(file, "        \"op_function\": %llu,\n",
                     static_cast<unsigned long long>(spv.function));
        std::fprintf(file, "        \"op_select\": %llu,\n",
                     static_cast<unsigned long long>(spv.select));
        std::fprintf(file, "        \"op_select\": %llu,\n",
                     static_cast<unsigned long long>(spv.select));
        std::fprintf(file, "        \"op_aligned_16\": %llu,\n",
                     static_cast<unsigned long long>(spv.aligned_16));
        std::fprintf(file, "        \"op_nonwritable\": %llu,\n",
                     static_cast<unsigned long long>(spv.nonwritable));
        std::fprintf(file, "        \"op_aliased\": %llu,\n",
                     static_cast<unsigned long long>(spv.aliased));
        std::fprintf(file, "        \"op_no_contraction\": %llu,\n",
                     static_cast<unsigned long long>(spv.no_contraction));
        std::fprintf(file, "        \"cost_total_instructions\": %llu,\n",
                     static_cast<unsigned long long>(spv.cost_total_instructions));
        std::fprintf(file, "        \"cost_static_alu_cycles\": %.6f,\n",
                     spv.cost_static_alu_cycles);
        std::fprintf(file, "        \"cost_dynamic_alu_cycles\": %.6f,\n",
                     spv.cost_dynamic_alu_cycles);
        std::fprintf(file, "        \"cost_peak_live_regs_32b\": %u,\n",
                     spv.cost_peak_live_regs_32b);
        std::fprintf(file, "        \"cost_peak_loop_live_regs_32b\": %u,\n",
                     spv.cost_peak_loop_live_regs_32b);
        std::fprintf(file, "        \"cost_constant_foldable_ops\": %u,\n",
                     spv.cost_constant_foldable_ops);
        std::fprintf(file, "        \"cost_dead_pure_instructions\": %u,\n",
                     spv.cost_dead_pure_instructions);
        std::fprintf(file, "        \"cost_uncontracted_fma_candidates\": %u,\n",
                     spv.cost_uncontracted_fma_candidates);
        std::fprintf(file, "        \"cost_unintended_libdevice_calls\": %u\n",
                     spv.cost_unintended_libdevice_calls);
        std::fprintf(file, "      }\n");
        std::fprintf(file, "    }%s\n", i + 1u == results.size() ? "" : ",");
    }
    std::fprintf(file, "  ]\n}\n");
    std::fclose(file);
    return true;
}

}// namespace

int main(int argc, char *argv[]) {
    Options options;
    if (!parse_options(argc, argv, options)) { return 2; }
    if (!options.stats_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(
            std::filesystem::path{options.stats_dir.c_str()}, ec);
        if (ec) {
            std::fprintf(stderr, "could not create --stats-dir '%s': %s\n",
                         options.stats_dir.c_str(), ec.message().c_str());
            return 2;
        }
    }
    if (!case_filter_is_known(options)) {
        std::fprintf(stderr, "unknown --case '%s'\n", options.case_filter.c_str());
        print_usage(argv[0]);
        return 2;
    }

    // The SPIR-V optimizer logs one info line per compiled module; with 64-shader
    // batches and per-level recompiles that buries the report. Keep warnings and
    // errors, drop the per-module chatter. The suite reports through stdio.
    luisa::log_level_warning();

    // The Vulkan route under test is the native XIR -> SPIR-V code generator; a
    // silent fallback to HLSL/DXC would benchmark a different compiler.
    if (options.backend == "vk") {
        if (environment_variable_is_set("LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV")) {
            auto value = luisa::get_environment_variable(
                "LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV");
            if (value.has_value() && *value != "1") {
                std::fprintf(stderr,
                             "warning: overriding "
                             "LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV='%s' with "
                             "'1'\n",
                             value->c_str());
            }
        }
        set_environment_variable("LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV", "1");
    }

    // A fresh, isolated in-memory BinaryIO: the shader cache is always cold.
    ColdBinaryIO binary_io;
    DeviceConfig config;
    config.binary_io = &binary_io;

    auto device_context = luisa::test::create_device_from_ut(argc, argv, &config);
    if (!device_context) { return 2; }
    auto &device = device_context->device;
    auto &context = device_context->context;
    static_cast<void>(context);
    auto stream = device.create_stream(StreamTag::COMPUTE);

    std::fprintf(stderr,
                 "benchmark_spirv_opt_passes: backend=%s device='%s' "
                 "warp_size=%u case=%s samples=%u batch=%u warmup=%u\n",
                 options.backend.c_str(),
                 std::string{device.backend_name()}.c_str(),
                 device.compute_warp_size(), options.case_filter.c_str(),
                 options.samples, options.batch, options.warmup);

    BenchContext bench{device, stream, binary_io, options, false};
#if defined(LUISA_BENCHMARK_HAS_SPIRV_CODEGEN)
    bench.has_static_inspection = true;
    if (!options.skip_static) {
        std::fprintf(stderr,
                     "benchmark_spirv_opt_passes: static SPIR-V inspection "
                     "enabled (lc-spirv)\n");
    }
#else
    std::fprintf(stderr,
                 "benchmark_spirv_opt_passes: built without "
                 "LUISA_BENCHMARK_HAS_SPIRV_CODEGEN; static SPIR-V inspection "
                 "is unavailable\n");
#endif

    struct CaseEntry {
        const char *name;
        void (*run)(BenchContext &, CaseResult &);
    };
    constexpr CaseEntry cases[] = {
        {"BM-1", run_bm1},
        {"BM-2a", run_bm2a},
        {"BM-2b", run_bm2b},
        {"BM-3a", run_bm3a},
        {"BM-3b", run_bm3b},
        {"BM-4a", run_bm4a},
        {"BM-4b", run_bm4b},
        {"BM-5a", run_bm5a},
        {"BM-5b", run_bm5b},
        {"BM-6", run_bm6},
        {"BM-7a", run_bm7a},
        {"BM-7b", run_bm7b},
    };

    std::vector<CaseResult> results;
    results.reserve(std::size(cases));
    for (auto &entry : cases) {
        if (!case_selected(options, entry.name)) { continue; }
        CaseResult result;
        result.name = entry.name;
        std::fprintf(stderr, "  running %-7s ...\n", entry.name);
        entry.run(bench, result);
        load_cost_stats_summary(options, result);
        std::fprintf(stderr, "  %-7s %s%s%s\n", entry.name,
                     result.ok ? "ok" : "FAILED",
                     result.note.empty() ? "" : " - ",
                     result.note.c_str());
        results.emplace_back(std::move(result));
    }

    print_table(results);

    auto all_ok = std::all_of(results.begin(), results.end(),
                              [](const CaseResult &result) {
                                  return result.ok;
                              });
    if (!write_json_report(options, results, all_ok)) { return 1; }

    auto failures = static_cast<size_t>(
        std::count_if(results.begin(), results.end(),
                      [](const CaseResult &result) { return !result.ok; }));
    if (!all_ok) {
        std::fprintf(stderr, "%zu of %zu benchmark cases FAILED\n", failures,
                     results.size());
        return 1;
    }
    std::fprintf(stderr, "all %zu benchmark cases passed\n", results.size());
    return 0;
}
