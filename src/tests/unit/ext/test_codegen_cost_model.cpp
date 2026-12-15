// Host-only unit tests for the multi-tier shader cost model:
// JSON schema/serializer, lane normalization & profile weights, XIR analyzer +
// pass observer, standalone PTX analyzer, SPIR-V and DXIL analyzers with
// byte-for-byte binary invariance, and ShaderOption hash invariance.
#include "ut/ut.hpp"

#include <algorithm>
#include <array>
#include <atomic>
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
#include <vector>

#include <yyjson.h>

#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/hash.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/rhi/resource.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/cost_model.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/translators/ast2xir.h>

#include "cost_report_serializer.h"
#include "opcode_cost_table.h"
#include "ptx_cost_analyzer.h"
#include "shader_cost_types.h"
#include "xir_cost_bridge.h"

#ifdef LUISA_COST_TEST_HAS_DXIL
#include "dxil_codegen/entry.h"
#include "dxil_codegen/target.h"
#include "dxil_test_utils.h"
#include <dxil_builder/dxil_builder.h>
#endif

#ifdef LUISA_COST_TEST_HAS_SPIRV
#include "spirv_codegen/cost_model.h"
#include "spirv_codegen/entry.h"
#endif

using namespace boost::ut;
using namespace boost::ut::literals;
using namespace luisa;
using namespace luisa::compute;

namespace {

std::filesystem::path unique_temp_path(std::string_view stem,
                                       std::string_view extension) noexcept {
    static std::atomic<uint64_t> counter{0u};
    std::error_code ec;
    auto base = std::filesystem::temp_directory_path(ec);
    if (ec) { base = "."; }
    auto name = std::string{stem} + "-" +
                std::to_string(counter.fetch_add(1u, std::memory_order_relaxed)) +
                std::string{extension};
    auto path = base / name;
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
    auto read = size == 0u ? size_t{0u} :
                             std::fread(out.data(), 1u, size, file);
    auto closed = std::fclose(file);
    return read == size && closed == 0;
}

yyjson_doc *read_json_file(const std::filesystem::path &path) noexcept {
    std::vector<uint8_t> bytes;
    if (!read_file_bytes(path, bytes) || bytes.empty()) { return nullptr; }
    return yyjson_read(reinterpret_cast<const char *>(bytes.data()),
                       bytes.size(), YYJSON_READ_NOFLAG);
}

yyjson_val *json_obj(yyjson_val *obj, const char *key) noexcept {
    return obj == nullptr ? nullptr : yyjson_obj_get(obj, key);
}

double json_real(yyjson_val *obj, const char *key) noexcept {
    auto *v = json_obj(obj, key);
    return v == nullptr ? 0.0 : yyjson_get_num(v);
}

uint64_t json_u64(yyjson_val *obj, const char *key) noexcept {
    auto *v = json_obj(obj, key);
    return v == nullptr ? 0ull : yyjson_get_uint(v);
}

bool contains_stage(yyjson_val *stages, const char *name) noexcept {
    if (stages == nullptr || !yyjson_is_arr(stages)) { return false; }
    size_t idx = 0u;
    size_t max = 0u;
    yyjson_val *item = nullptr;
    yyjson_arr_foreach(stages, idx, max, item) {
        auto *stage = json_obj(item, "stage");
        if (stage != nullptr && std::strcmp(yyjson_get_str(stage), name) == 0) {
            return true;
        }
    }
    return false;
}

yyjson_val *find_stage(yyjson_val *stages, const char *name) noexcept {
    if (stages == nullptr || !yyjson_is_arr(stages)) { return nullptr; }
    size_t idx = 0u;
    size_t max = 0u;
    yyjson_val *item = nullptr;
    yyjson_arr_foreach(stages, idx, max, item) {
        auto *stage = json_obj(item, "stage");
        if (stage != nullptr && std::strcmp(yyjson_get_str(stage), name) == 0) {
            return item;
        }
    }
    return nullptr;
}

bool approx_equal(double a, double b, double eps = 1.0e-9) noexcept {
    return std::abs(a - b) <= eps * std::max(1.0, std::abs(a) + std::abs(b));
}

// Representative DSL kernel used by the XIR, SPIR-V and DXIL checks.
auto make_representative_kernel() noexcept {
    Kernel1D kernel = [](BufferFloat4 out, BufferFloat4 in) noexcept {
        set_block_size(64u, 1u, 1u);
        auto i = dispatch_x();
        Float4 x = in.read(i);
        Float4 acc = x * 1.25f + 0.5f;
        for (auto k : dynamic_range(16u)) {
            acc = acc * 1.5f + x;
        }
        Float4 redundant = x + 0.0f;
        Float4 dead = redundant * 3.0f;
        static_cast<void>(dead);
        out.write(i, acc);
    };
    return kernel;
}

// Inserts one unused constant arithmetic instruction before the kernel return.
// The AST-to-XIR translator stores every DSL local in an alloca, so a DSL
// expression that is computed and never read still has a user (the store);
// this adds a genuinely dead pure instruction so the defect signal and its
// removal by the optimization pipeline are exercised.
void inject_dead_pure_instruction(xir::Module *module) noexcept {
    for (auto *function : module->function_list()) {
        auto *definition = function->definition();
        if (definition == nullptr) { continue; }
        for (auto *block : definition->basic_blocks()) {
            auto *terminator = block->terminator();
            if (terminator == nullptr ||
                !terminator->isa<xir::ReturnInst>()) {
                continue;
            }
            xir::XIRBuilder builder;
            builder.set_insertion_point(terminator);
            auto *constant = module->create_constant_zero(Type::of<float>());
            builder.call(Type::of<float>(),
                         xir::ArithmeticOp::BINARY_ADD,
                         std::initializer_list<xir::Value *>{
                             constant, constant});
            return;
        }
    }
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    "json_serializer_valid_and_edge_cases"_test = [] {
        lc::cost::KernelStatsReport report;
        report.kernel_name = luisa::string{"quote\" back\\slash\n\t"};
        report.kernel_name.push_back('\x01');
        report.kernel_hash = 0x0123456789abcdefull;
        report.block_size = luisa::uint3{64u, 2u, 1u};
        report.backend = "test_backend";
        report.target_desc = "test_target";
        report.enable_fast_math = true;
        report.enable_debug_info = true;
        report.profile = lc::cost::TargetArchProfile::AmdRdna3;

        lc::cost::StageCostReport stage;
        stage.stage = "stage_a";
        stage.total_instructions = 42u;
        stage.total_basic_blocks = 7u;
        stage.binary_bytes = 1024u;
        stage.alu.fp32_simple_ops = 3.5;
        stage.alu.fp32_fma_ops = 4.0;
        stage.alu.fp32_div_ops = std::numeric_limits<double>::quiet_NaN();
        stage.alu.fp16_ops = 2.0;
        stage.alu.fp64_ops = 1.0;
        stage.alu.int32_simple_ops = 8.0;
        stage.alu.int32_mul_ops = 1.0;
        stage.alu.int32_div_rem_ops = 0.0;
        stage.alu.int64_ops = 0.0;
        stage.alu.sfu_ops = 2.0;
        stage.alu.compound_math_ops = 0.0;
        stage.alu.packed_dot_ops = 1.0;
        stage.alu.conv_ops = 3.0;
        stage.alu.shuffle_extract_ops = 4.0;
        stage.alu.static_alu_cycles = 12.5;
        stage.alu.dynamic_alu_cycles = std::numeric_limits<double>::infinity();
        stage.alu.uniform_alu_cycles = -std::numeric_limits<double>::infinity();
        stage.alu.divergent_alu_cycles = 2.0;
        stage.alu.critical_path_cycles = -0.0;
        stage.mem_ctrl.global_loads = 2u;
        stage.mem_ctrl.global_stores = 1u;
        stage.mem_ctrl.shared_loads = 3u;
        stage.mem_ctrl.local_alloca_loads = 4u;
        stage.mem_ctrl.aligned_16_mem_ops = 1u;
        stage.pressure.peak_live_regs_32b = 12u;
        stage.pressure.peak_loop_live_regs_32b = 8u;
        stage.pressure.max_loop_carried_phis_32b = 4u;
        stage.pressure.local_alloca_bytes = 16u;
        stage.pressure.dynamic_local_array_accesses = 1u;
        stage.defects.uncontracted_fma_candidates = 3u;
        stage.defects.dead_pure_instructions = 2u;
        stage.hot_loops.emplace_back(lc::cost::LoopCostSummary{
            .loop_id = 1u,
            .depth = 1u,
            .static_trip_count = 16u,
            .assumed_weight = 16.0,
            .body_alu_cycles = 4.5,
            .peak_live_regs_32b = 6u,
            .invariant_op_count = 1u});
        report.stages.emplace_back(stage);
        lc::cost::StageCostReport empty_stage;
        empty_stage.stage = "stage_empty";
        report.stages.emplace_back(empty_stage);

        report.pass_trace.emplace_back(lc::cost::PassDeltaEntry{
            .pass_name = "dce",
            .elapsed_ms = 0.25,
            .delta_static_alu_cycles = -4.0,
            .delta_dynamic_alu_cycles = -8.0,
            .delta_peak_live_regs_32b = -2,
            .delta_local_alloca_ops = -3});
        report.hw_isa.available = true;
        report.hw_isa.source = "nvdisasm_sm89";
        report.hw_isa.physical_vgprs = 32u;
        report.hw_isa.physical_sgprs = 8u;
        report.hw_isa.stack_frame_bytes = 4u;
        report.hw_isa.spill_store_bytes = 4u;
        report.hw_isa.spill_load_bytes = 8u;
        report.hw_isa.static_shared_bytes = 256u;
        report.hw_isa.theoretical_occupancy = 0.5;
        report.hw_isa.isa_total_insts = 100u;
        report.hw_isa.isa_fp32_fma_insts = 40u;
        report.hw_isa.isa_fp16_insts = 4u;
        report.hw_isa.isa_fp64_insts = 0u;
        report.hw_isa.isa_int_insts = 20u;
        report.hw_isa.isa_sfu_insts = 4u;
        report.hw_isa.isa_uniform_insts = 6u;
        report.hw_isa.isa_mem_global_insts = 8u;
        report.hw_isa.isa_mem_local_insts = 2u;

        auto sb = lc::cost::serialize_kernel_stats_report(report);
        auto *doc = yyjson_read(sb.data(), sb.size(), YYJSON_READ_NOFLAG);
        expect(doc != nullptr) << "serialized report must be valid JSON";
        if (doc == nullptr) { return; }
        auto *root = yyjson_doc_get_root(doc);
        expect(root != nullptr && yyjson_is_obj(root));
        expect(json_u64(root, "schema_version") == 1u);
        expect(std::string{yyjson_get_str(json_obj(root, "kernel_name"))} ==
               std::string{report.kernel_name.data(), report.kernel_name.size()});
        expect(json_u64(root, "kernel_hash") == report.kernel_hash);
        expect(std::string{yyjson_get_str(json_obj(root, "kernel_hash_hex"))} ==
               "0x0123456789abcdef");
        auto *block = json_obj(root, "block_size");
        expect(yyjson_arr_size(block) == 3u);
        expect(yyjson_get_uint(yyjson_arr_get(block, 0u)) == 64u);
        expect(yyjson_get_uint(yyjson_arr_get(block, 1u)) == 2u);
        expect(yyjson_get_uint(yyjson_arr_get(block, 2u)) == 1u);
        expect(std::string{yyjson_get_str(json_obj(root, "backend"))} ==
               "test_backend");
        expect(std::string{yyjson_get_str(json_obj(root, "profile"))} ==
               "amd_rdna3");

        auto *stages = json_obj(root, "stages");
        expect(yyjson_arr_size(stages) == 2u);
        auto *stage0 = find_stage(stages, "stage_a");
        expect(stage0 != nullptr);
        auto *alu = json_obj(stage0, "alu");
        expect(approx_equal(json_real(alu, "fp32_simple_ops"), 3.5));
        expect(approx_equal(json_real(alu, "fp32_fma_ops"), 4.0));
        expect(yyjson_is_null(json_obj(alu, "fp32_div_ops")))
            << "NaN must be emitted as JSON null";
        expect(yyjson_is_null(json_obj(alu, "dynamic_alu_cycles")))
            << "+Inf must be emitted as JSON null";
        expect(yyjson_is_null(json_obj(alu, "uniform_alu_cycles")))
            << "-Inf must be emitted as JSON null";
        auto *crit = json_obj(alu, "critical_path_cycles");
        expect(!yyjson_is_null(crit));
        auto crit_value = yyjson_get_real(crit);
        expect(crit_value == 0.0 && !std::signbit(crit_value))
            << "-0.0 must normalize to 0";
        auto *mem = json_obj(stage0, "mem_ctrl");
        expect(json_u64(mem, "global_loads") == 2u);
        expect(json_u64(mem, "aligned_16_mem_ops") == 1u);
        auto *pressure = json_obj(stage0, "pressure");
        expect(json_u64(pressure, "peak_live_regs_32b") == 12u);
        expect(json_u64(pressure, "local_alloca_bytes") == 16u);
        auto *defects = json_obj(stage0, "defects");
        expect(json_u64(defects, "uncontracted_fma_candidates") == 3u);
        auto *loops = json_obj(stage0, "hot_loops");
        expect(yyjson_arr_size(loops) == 1u);
        expect(json_u64(yyjson_arr_get(loops, 0u), "static_trip_count") == 16u);
        auto *stage1 = find_stage(stages, "stage_empty");
        expect(stage1 != nullptr);
        expect(yyjson_arr_size(json_obj(stage1, "hot_loops")) == 0u);

        auto *trace = json_obj(root, "pass_trace");
        expect(yyjson_arr_size(trace) == 1u);
        expect(std::string{yyjson_get_str(json_obj(yyjson_arr_get(trace, 0u),
                                                  "pass_name"))} == "dce");
        auto *hw = json_obj(root, "hw_isa");
        expect(yyjson_get_bool(json_obj(hw, "available")) == true);
        expect(std::string{yyjson_get_str(json_obj(hw, "source"))} ==
               "nvdisasm_sm89");
        expect(json_u64(hw, "physical_vgprs") == 32u);
        expect(approx_equal(json_real(hw, "theoretical_occupancy"), 0.5));
        expect(json_u64(hw, "isa_total_insts") == 100u);
        yyjson_doc_free(doc);

        // File writer: creates nested parent directories and writes exact bytes.
        auto nested = unique_temp_path("luisa-cost-write", ".json");
        auto directory = nested.parent_path() / nested.filename();
        std::filesystem::path deep = directory / "a" / "b" / "report.json";
        std::error_code ec;
        std::filesystem::remove_all(directory, ec);
        expect(lc::cost::write_kernel_stats_report_to_file(
            report, deep.string().c_str()));
        std::vector<uint8_t> written;
        expect(read_file_bytes(deep, written));
        expect(written.size() == sb.size());
        expect(written.size() == sb.size() &&
               std::memcmp(written.data(), sb.data(), sb.size()) == 0);

        // Writing to an existing directory must fail gracefully (no throw/abort).
        expect(!lc::cost::write_kernel_stats_report_to_file(
            report, directory.string().c_str()));
        // An invalid Windows file name must fail gracefully as well.
#ifdef _WIN32
        auto invalid = directory / "?invalid:<>";
        expect(!lc::cost::write_kernel_stats_report_to_file(
            report, invalid.string().c_str()));
#endif
        std::filesystem::remove_all(directory, ec);
    };

    "lane_normalization_and_profile_weights"_test = [] {
        auto generic = lc::cost::cost_table_for_profile(
            lc::cost::TargetArchProfile::GenericGPU);
        lc::cost::AluCostBreakdown scalar_ops;
        for (auto i = 0; i < 4; ++i) {
            lc::cost::record_alu_op(scalar_ops, generic,
                                    lc::cost::AluOpClass::Fp32Simple,
                                    1.0, 1.0, false);
        }
        lc::cost::AluCostBreakdown vector_ops;
        lc::cost::record_alu_op(vector_ops, generic,
                                lc::cost::AluOpClass::Fp32Simple,
                                4.0, 1.0, false);
        expect(approx_equal(scalar_ops.fp32_simple_ops,
                    vector_ops.fp32_simple_ops));
        expect(approx_equal(scalar_ops.static_alu_cycles,
                    vector_ops.static_alu_cycles));

        lc::cost::AluCostBreakdown fma;
        lc::cost::record_alu_op(fma, generic,
                                lc::cost::AluOpClass::Fp32Fma,
                                1.0, 1.0, false);
        lc::cost::AluCostBreakdown unfused;
        lc::cost::record_alu_op(unfused, generic,
                                lc::cost::AluOpClass::Fp32Simple,
                                1.0, 1.0, false);
        lc::cost::record_alu_op(unfused, generic,
                                lc::cost::AluOpClass::Fp32Simple,
                                1.0, 1.0, false);
        expect(approx_equal(fma.static_alu_cycles, 1.0));
        expect(approx_equal(unfused.static_alu_cycles, 2.0));

        lc::cost::AluCostBreakdown fp16_fma;
        lc::cost::record_alu_op(fp16_fma, generic,
                                lc::cost::AluOpClass::Fp16Fma,
                                1.0, 1.0, false);
        expect(approx_equal(fp16_fma.static_alu_cycles, 0.5));
        lc::cost::AluCostBreakdown packed_dot;
        lc::cost::record_alu_op(packed_dot, generic,
                                lc::cost::AluOpClass::PackedDot,
                                1.0, 1.0, false);
        expect(approx_equal(packed_dot.static_alu_cycles, 1.0));

        lc::cost::AluCostBreakdown div_fast;
        lc::cost::record_alu_op(div_fast, generic,
                                lc::cost::AluOpClass::Fp32DivFast,
                                1.0, 1.0, false);
        lc::cost::AluCostBreakdown div_strict;
        lc::cost::record_alu_op(div_strict, generic,
                                lc::cost::AluOpClass::Fp32DivStrict,
                                1.0, 1.0, false);
        expect(approx_equal(div_fast.static_alu_cycles, 4.0));
        expect(approx_equal(div_strict.static_alu_cycles, 10.0));

        auto amd = lc::cost::cost_table_for_profile(
            lc::cost::TargetArchProfile::AmdRdna3);
        lc::cost::AluCostBreakdown uniform_generic;
        lc::cost::record_alu_op(uniform_generic, generic,
                                lc::cost::AluOpClass::Fp32Simple,
                                1.0, 1.0, true);
        lc::cost::AluCostBreakdown uniform_amd;
        lc::cost::record_alu_op(uniform_amd, amd,
                                lc::cost::AluOpClass::Fp32Simple,
                                1.0, 1.0, true);
        expect(approx_equal(uniform_generic.uniform_alu_cycles, 1.0));
        expect(approx_equal(uniform_amd.uniform_alu_cycles, 0.5));
    };

    "xir_cost_analyzer_and_pass_observer"_test = [] {
        auto kernel = make_representative_kernel();
        auto module = xir::ast_to_xir_translate(
            kernel.function()->function(), {});
        inject_dead_pure_instruction(module.get());
        auto metrics = xir::analyze_xir_module_cost(module.get(), {});
        auto stage = lc::cost::make_xir_stage_report(
            "xir_initial", module.get(),
            lc::cost::TargetArchProfile::GenericGPU, true);
        expect(stage.total_instructions > 0u);
        expect(stage.alu.static_alu_cycles > 0.0);
        expect(stage.alu.dynamic_alu_cycles > stage.alu.static_alu_cycles)
            << "known-trip loop must weight dynamic cycles above static";
        expect(stage.pressure.peak_live_regs_32b > 0u);
        auto found_loop16 = false;
        for (const auto &loop : metrics.hot_loops) {
            if (loop.static_trip_count == 16u) { found_loop16 = true; }
        }
        expect(found_loop16) << "known 16-trip loop must be reported";
        expect(metrics.dead_pure_instructions > 0u)
            << "dead pure arithmetic must be flagged before optimization";
        expect(metrics.constant_foldable_ops > 0u)
            << "constant-only arithmetic must be flagged before optimization";

        // Observer pass trace on a fresh copy, and identical optimization result
        // compared to running without an observer.
        auto with_observer = xir::ast_to_xir_translate(
            kernel.function()->function(), {});
        auto without_observer = xir::ast_to_xir_translate(
            kernel.function()->function(), {});
        inject_dead_pure_instruction(with_observer.get());
        inject_dead_pure_instruction(without_observer.get());
        luisa::vector<lc::cost::PassDeltaEntry> pass_trace;
        auto observer = lc::cost::make_xir_pass_observer(
            pass_trace, lc::cost::TargetArchProfile::GenericGPU, true);
        auto pipeline = xir::create_basic_optimization_pipeline();
        pipeline.run(with_observer.get(), &observer);
        pipeline.run(without_observer.get(), nullptr);
        expect(!pass_trace.empty());
        auto saw_reduction = false;
        for (const auto &entry : pass_trace) {
            if (entry.delta_static_alu_cycles < 0.0) {
                saw_reduction = true;
            }
        }
        expect(saw_reduction)
            << "simplifying passes must report negative static cycle deltas";
        auto metrics_a = xir::analyze_xir_module_cost(with_observer.get(), {});
        auto metrics_b = xir::analyze_xir_module_cost(without_observer.get(), {});
        expect(metrics_a.total_instructions == metrics_b.total_instructions);
        expect(approx_equal(metrics_a.critical_path_static_ops,
                    metrics_b.critical_path_static_ops));
        expect(metrics_a.dead_pure_instructions ==
               metrics_b.dead_pure_instructions);
        expect(metrics_a.local_alloca_loads == metrics_b.local_alloca_loads);
        expect(metrics_a.peak_live_regs_32b == metrics_b.peak_live_regs_32b);
        expect(metrics_a.dead_pure_instructions < metrics.dead_pure_instructions);
    };

    "ptx_standalone_analyzer"_test = [] {
        static constexpr std::string_view ptx = R"(
.version 8.0
.target sm_89
.address_size 64

.visible .entry test_kernel(.param .u64 p0)
{
    .reg .f32 %f<8>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<2>;
    .reg .pred %p<2>;
    .local .align 4 .b8 __local_depot[16];

    ld.param.u64 %rd1, [p0];
    mov.u32 %r9, %tid.x;
    add.u32 %r10, %r9, 1;
    fma.rn.f32 %f1, %f2, %f3, %f4;
    fma.rn.f16x2 %r1, %r2, %r3, %r4;
    dp4a.s32.s32 %r5, %r1, %r2, %r3;
    bfe.s32 %r6, %r5, 0, 8;
    prmt.b32 %r7, %r5, %r6, 0x1234;
    lop3.b32 %r8, %r5, %r6, %r7, 0x96;
    div.approx.ftz.f32 %f5, %f2, %f3;
    div.rn.f32 %f6, %f2, %f3;
    div.s32 %r11, %r10, 7;
    rcp.approx.ftz.f32 %f7, %f2;
    ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd1];
    ld.local.f32 %f5, [__local_depot];
    st.local.f32 [__local_depot], %f5;
    call.uni (%f7), __nv_sinf, (%f2);

$L__BB0_1:
    add.f32 %f1, %f1, %f2;
    @%p1 bra $L__BB0_1;
    ret;
}
)";
        auto report = lc::cost::analyze_ptx_cost(
            ptx, {.profile = lc::cost::TargetArchProfile::GenericGPU,
                  .enable_fast_math = true,
                  .stage_name = "ptx"});
        expect(report.stage == "ptx");
        expect(report.binary_bytes == ptx.size());
        expect(approx_equal(report.alu.fp32_fma_ops, 1.0));
        expect(approx_equal(report.alu.fp16_ops, 2.0))
            << "fma.rn.f16x2 must count as two FP16 lanes";
        expect(approx_equal(report.alu.packed_dot_ops, 1.0));
        expect(approx_equal(report.alu.int32_simple_ops, 4.0));
        expect(approx_equal(report.alu.int32_div_rem_ops, 1.0));
        expect(approx_equal(report.alu.fp32_div_ops, 2.0));
        expect(approx_equal(report.alu.sfu_ops, 1.0));
        expect(approx_equal(report.alu.fp32_simple_ops, 1.0));
        expect(report.alu.divergent_alu_cycles > 0.0)
            << "%tid.x-dependent PTX ops must be marked divergent";
        expect(report.alu.uniform_alu_cycles > 0.0)
            << "non-thread-dependent PTX ops must remain uniform";
        expect(report.mem_ctrl.global_loads == 1u);
        expect(report.mem_ctrl.aligned_16_mem_ops == 1u);
        expect(report.mem_ctrl.local_alloca_loads == 1u);
        expect(report.mem_ctrl.local_alloca_stores == 1u);
        expect(report.pressure.local_alloca_bytes == 16u);
        expect(report.defects.unintended_libdevice_calls == 1u);
        expect(report.defects.int_div_mod_by_constant == 1u);
        expect(approx_equal(report.alu.static_alu_cycles, 40.0));
        expect(report.alu.dynamic_alu_cycles >
               report.alu.static_alu_cycles);
        expect(report.pressure.peak_live_regs_32b > 0u);
        expect(!report.hot_loops.empty());
    };

#ifdef LUISA_COST_TEST_HAS_DXIL
    "dxil_analyzer_and_binary_invariance"_test = [] {
        auto kernel = make_representative_kernel();
        auto target = lc::dxil::test::make_default_test_target(5u);
        auto r1 = lc::dxil::compile_dxil(
            kernel.function()->function(),
            ShaderOption{.enable_cache = false,
                         .enable_fast_math = true},
            target);
        expect(r1.succeeded()) << r1.format_diagnostics().c_str();
        auto stats_path = unique_temp_path("luisa-dxil-cost", ".json");
        auto r2 = lc::dxil::compile_dxil(
            kernel.function()->function(),
            ShaderOption{.enable_cache = false,
                         .enable_fast_math = true,
                         .stats_file_path = stats_path.string().c_str()},
            target);
        expect(r2.succeeded()) << r2.format_diagnostics().c_str();
        expect(r1.dxil_container.size() == r2.dxil_container.size());
        bool dxil_equal = r1.dxil_container == r2.dxil_container;
        expect(dxil_equal)
            << "stats_file_path must not alter emitted DXIL";
        bool hash_equal = r1.shader_hash == r2.shader_hash;
        expect(hash_equal);
        expect(r2.cost_report.has_value());
        auto *doc = read_json_file(stats_path);
        expect(doc != nullptr);
        if (doc == nullptr) { return; }
        auto *root = yyjson_doc_get_root(doc);
        auto *stages = json_obj(root, "stages");
        expect(contains_stage(stages, "xir_initial"));
        expect(contains_stage(stages, "xir_post_opt"));
        expect(contains_stage(stages, "dxil_pre_opt"));
        expect(contains_stage(stages, "dxil_post_opt"));
        auto *post = find_stage(stages, "dxil_post_opt");
        expect(post != nullptr);
        expect(json_u64(post, "binary_bytes") == r2.dxil_container.size());
        auto standalone = luisa::dxil::Builder::analyze_cost(
            luisa::span<const std::byte>{r2.dxil_container.data(),
                                         r2.dxil_container.size()});
        expect(standalone.succeeded);
        expect(standalone.metrics.valid);
        expect(standalone.metrics.total_instructions ==
               json_u64(post, "total_instructions"));
        expect(standalone.metrics.total_basic_blocks ==
               json_u64(post, "total_basic_blocks"));
        expect(standalone.metrics.peak_live_regs_32b ==
               json_u64(json_obj(post, "pressure"), "peak_live_regs_32b"));
        yyjson_doc_free(doc);
        std::error_code ec;
        std::filesystem::remove(stats_path, ec);
    };
#endif

#ifdef LUISA_COST_TEST_HAS_SPIRV
    "spirv_analyzer_and_binary_invariance"_test = [] {
        auto kernel = make_representative_kernel();
        auto r1 = lc::spirv::SpirvCodegenEntry::compile_spirv(
            kernel.function()->function(),
            ShaderOption{.enable_cache = false,
                         .enable_fast_math = true},
            {});
        auto stats_path = unique_temp_path("luisa-spirv-cost", ".json");
        auto r2 = lc::spirv::SpirvCodegenEntry::compile_spirv(
            kernel.function()->function(),
            ShaderOption{.enable_cache = false,
                         .enable_fast_math = true,
                         .stats_file_path = stats_path.string().c_str()},
            {});
        expect(!r1.spv_bin.empty());
        bool spv_equal = r1.spv_bin == r2.spv_bin;
        expect(spv_equal)
            << "stats_file_path must not alter emitted SPIR-V";
        expect(r2.cost_report.has_value());
        auto *doc = read_json_file(stats_path);
        expect(doc != nullptr);
        if (doc == nullptr) { return; }
        auto *root = yyjson_doc_get_root(doc);
        expect(std::string{yyjson_get_str(json_obj(root, "backend"))} ==
               "spirv");
        auto *stages = json_obj(root, "stages");
        expect(contains_stage(stages, "xir_initial"));
        expect(contains_stage(stages, "xir_post_opt"));
        expect(contains_stage(stages, "spirv_pre_opt"));
        expect(contains_stage(stages, "spirv_post_opt"));
        auto *post = find_stage(stages, "spirv_post_opt");
        expect(post != nullptr);
        expect(json_u64(json_obj(post, "pressure"),
                        "peak_live_regs_32b") > 0u);
        expect(json_real(json_obj(post, "alu"),
                         "critical_path_cycles") > 0.0)
            << "SPIR-V analyzer must report non-zero critical_path_cycles";
        auto standalone = lc::spirv::analyze_spirv_cost(
            luisa::span<const uint32_t>{r1.spv_bin.data(), r1.spv_bin.size()},
            {.profile = lc::cost::TargetArchProfile::GenericGPU,
             .enable_fast_math = true,
             .stage_name = "spirv_post_opt"});
        expect(standalone.total_instructions ==
               json_u64(post, "total_instructions"));
        expect(approx_equal(standalone.alu.static_alu_cycles,
                    json_real(json_obj(post, "alu"), "static_alu_cycles")));
        yyjson_doc_free(doc);
        std::error_code ec;
        std::filesystem::remove(stats_path, ec);
    };
#endif

    "shader_option_hash_invariance"_test = [] {
        ShaderOption a{.enable_fast_math = true};
        ShaderOption b{.enable_fast_math = true,
                       .stats_file_path = "a/b/c.json"};
        expect(luisa::hash<ShaderOption>{}(a) ==
               luisa::hash<ShaderOption>{}(b));
    };
}
