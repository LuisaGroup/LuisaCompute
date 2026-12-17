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
#include "oracle_scoring.h"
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
#include <SPIRV/SpvBuilder.h>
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

lc::cost::StageCostReport analyze_ptx_fixture(std::string_view text,
                                              bool enable_fast_math = true) noexcept {
    lc::cost::PtxCostAnalyzeOptions options;
    options.profile = lc::cost::TargetArchProfile::GenericGPU;
    options.enable_fast_math = enable_fast_math;
    options.stage_name = "ptx";
    return lc::cost::analyze_ptx_cost(text, options);
}

const lc::cost::LoopCostSummary *find_loop_by_body(
    const lc::cost::StageCostReport &report, double body_cycles,
    double eps = 1.0e-6) noexcept {
    for (const auto &loop : report.hot_loops) {
        if (std::abs(loop.body_alu_cycles - body_cycles) <= eps) { return &loop; }
    }
    return nullptr;
}

#ifdef LUISA_COST_TEST_HAS_SPIRV
std::vector<uint32_t> make_spirv_storage_class_fixture() {
    spv::Builder builder{spv::Spv_1_5, 0u, nullptr};
    builder.setMemoryModel(spv::AddressingModel::Logical,
                           spv::MemoryModel::GLSL450);
    builder.addCapability(spv::Capability::Shader);
    auto float_t = builder.makeFloatType(32u);
    auto uint_t = builder.makeUintType(32u);
    auto uint4_t = builder.makeVectorType(uint_t, 4u);
    auto void_t = builder.makeVoidType();

    // PushConstant block (one uint4 member).
    auto pc_t = builder.makeStructType({uint4_t}, {}, "PC", false);
    builder.addDecoration(pc_t, spv::Decoration::Block);
    builder.addMemberDecoration(pc_t, 0u, spv::Decoration::Offset, static_cast<int>(0u));
    auto pc_var = builder.createVariable(
        spv::NoPrecision, spv::StorageClass::PushConstant, pc_t, "dsp_c");

    // Input builtin load.
    auto input_var = builder.createVariable(
        spv::NoPrecision, spv::StorageClass::Input, uint_t, "input_id");
    builder.addDecoration(input_var, spv::Decoration::BuiltIn,
                          static_cast<int>(spv::BuiltIn::GlobalInvocationId));

    // Uniform UBO block.
    auto ubo_t = builder.makeStructType({float_t}, {}, "UBO", false);
    builder.addDecoration(ubo_t, spv::Decoration::Block);
    builder.addMemberDecoration(ubo_t, 0u, spv::Decoration::Offset, static_cast<int>(0u));
    auto ubo_var = builder.createVariable(
        spv::NoPrecision, spv::StorageClass::Uniform, ubo_t, "ubo");

    // UniformConstant sampler.
    auto sampler_t = builder.makeSamplerType("samp_t");
    auto sampler_var = builder.createVariable(
        spv::NoPrecision, spv::StorageClass::UniformConstant, sampler_t, "samp");

    // User storage buffer: struct { float[] }.
    auto arr_t = builder.makeRuntimeArray(float_t);
    builder.addDecoration(arr_t, spv::Decoration::ArrayStride, 4);
    auto sb_t = builder.makeStructType({arr_t}, {}, "SB", false);
    builder.addDecoration(sb_t, spv::Decoration::Block);
    builder.addMemberDecoration(sb_t, 0u, spv::Decoration::Offset, static_cast<int>(0u));
    auto sb_var = builder.createVariable(
        spv::NoPrecision, spv::StorageClass::StorageBuffer, sb_t, "user_buf");
    builder.addDecoration(sb_var, spv::Decoration::Aliased);

    // Backend metadata storage buffer named "_Global".
    auto meta_arr_t = builder.makeRuntimeArray(uint_t);
    builder.addDecoration(meta_arr_t, spv::Decoration::ArrayStride, 4);
    auto meta_t = builder.makeStructType({meta_arr_t}, {}, "_Buffer", false);
    builder.addDecoration(meta_t, spv::Decoration::Block);
    builder.addMemberDecoration(meta_t, 0u, spv::Decoration::Offset, static_cast<int>(0u));
    auto meta_var = builder.createVariable(
        spv::NoPrecision, spv::StorageClass::StorageBuffer, meta_t, "_Global");

    // Workgroup variable.
    auto wg_var = builder.createVariable(
        spv::NoPrecision, spv::StorageClass::Workgroup, float_t, "wg");

    spv::Block *entry = nullptr;
    auto fn = builder.makeFunctionEntry(
        spv::NoPrecision, void_t, "main", spv::LinkageType::Max,
        {}, {}, &entry);
    builder.addEntryPoint(spv::ExecutionModel::GLCompute, fn, "main");
    builder.addExecutionMode(fn, spv::ExecutionMode::LocalSize, 1u, 1u, 1u);
    builder.enterFunction(fn);
    builder.setBuildPoint(entry);

    auto local_var = builder.createVariable(
        spv::NoPrecision, spv::StorageClass::Function, float_t, "loc");
    auto zero_u = builder.makeUintConstant(0u);
    auto one_u = builder.makeUintConstant(1u);

    // SpvBuilder's createAccessChain consumes the builder's current access
    // chain description; set it up per call just like the real codegen does.
    auto make_chain = [&](spv::StorageClass storage, spv::Id base,
                          std::vector<spv::Id> indices) {
        auto old = builder.getAccessChain();
        auto chain = old;
        chain.base = base;
        chain.indexChain = indices;
        chain.swizzle.clear();
        chain.component = spv::NoResult;
        chain.descHeapInfo.descHeapBaseTy = spv::NoResult;
        chain.descHeapInfo.descHeapBaseOffset = spv::NoResult;
        chain.descHeapInfo.descHeapIndexChain.clear();
        chain.descHeapInfo.descTy = spv::NoResult;
        chain.descHeapInfo.descStorageClass = spv::StorageClass::Max;
        chain.descHeapInfo.descReadonly = false;
        chain.descHeapInfo.descWriteonly = false;
        chain.descHeapInfo.descHeapInstId.clear();
        builder.setAccessChain(chain);
        auto id = builder.createAccessChain(storage, base, indices);
        builder.setAccessChain(old);
        return id;
    };
    auto pc_ptr = make_chain(spv::StorageClass::PushConstant, pc_var, {zero_u});
    auto pc_val = builder.createLoad(pc_ptr, spv::NoPrecision);
    auto input_val = builder.createLoad(input_var, spv::NoPrecision);
    auto ubo_ptr = make_chain(spv::StorageClass::Uniform, ubo_var, {zero_u});
    auto ubo_val = builder.createLoad(ubo_ptr, spv::NoPrecision);
    auto sampler_val = builder.createLoad(sampler_var, spv::NoPrecision);
    auto user_ptr = make_chain(spv::StorageClass::StorageBuffer, sb_var, {zero_u, zero_u});
    auto user_val = builder.createLoad(user_ptr, spv::NoPrecision);
    auto meta_ptr = make_chain(spv::StorageClass::StorageBuffer, meta_var, {zero_u, zero_u});
    auto meta_val = builder.createLoad(meta_ptr, spv::NoPrecision);
    auto wg_val = builder.createLoad(wg_var, spv::NoPrecision);
    auto local_val = builder.createLoad(local_var, spv::NoPrecision);
    auto store_ptr = make_chain(spv::StorageClass::StorageBuffer, sb_var, {zero_u, one_u});
    builder.createStore(user_val, store_ptr);

    // Lossy roundtrip (f32 -> s32 -> f32) must NOT be reported; the exact
    // widening roundtrip (f32 -> f64 -> f32) must be reported once.
    auto s32_t = builder.makeIntType(32);
    auto f64_t = builder.makeFloatType(64);
    auto roundtrip_lossy_s = builder.createUnaryOp(spv::Op::OpConvertFToS, s32_t, ubo_val);
    auto roundtrip_lossy_f = builder.createUnaryOp(spv::Op::OpConvertSToF, float_t, roundtrip_lossy_s);
    auto roundtrip_exact_w = builder.createUnaryOp(spv::Op::OpFConvert, f64_t, ubo_val);
    auto roundtrip_exact_f = builder.createUnaryOp(spv::Op::OpFConvert, float_t, roundtrip_exact_w);

    // Keep the loaded values referenced in a side-effect-free ALU chain so the
    // analyzer also sees them as used.
    auto fz = builder.makeFloatConstant(0.0f);
    auto sum0 = builder.createBinOp(spv::Op::OpFAdd, float_t, ubo_val, fz);
    auto sum1 = builder.createBinOp(spv::Op::OpFAdd, float_t, sum0, wg_val);
    auto sum2 = builder.createBinOp(spv::Op::OpFAdd, float_t, sum1, local_val);
    static_cast<void>(pc_val);
    static_cast<void>(input_val);
    static_cast<void>(sampler_val);
    static_cast<void>(meta_val);
    static_cast<void>(sum2);
    static_cast<void>(roundtrip_lossy_f);
    static_cast<void>(roundtrip_exact_f);
    builder.makeReturn(false);
    builder.leaveFunction();
    std::vector<uint32_t> words;
    builder.dump(words);
    return words;
}
#endif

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
        report.route = "vk_spirv_xir";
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
        stage.mem_ctrl.uniform_loads = 5u;
        stage.mem_ctrl.dynamic_uniform_loads = 2.5;
        stage.mem_ctrl.aligned_16_mem_ops = 1u;
        stage.abi_prologue_instructions = 17u;
        stage.abi_prologue_cycles = 6.25;
        stage.metadata_load_count = 4u;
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
        expect(json_u64(root, "schema_version") == 2u);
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
        expect(std::string{yyjson_get_str(json_obj(root, "route"))} ==
               "vk_spirv_xir");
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
        expect(json_u64(mem, "uniform_loads") == 5u);
        expect(approx_equal(json_real(mem, "dynamic_uniform_loads"), 2.5));
        expect(json_u64(mem, "aligned_16_mem_ops") == 1u);
        expect(json_u64(stage0, "abi_prologue_instructions") == 17u);
        expect(approx_equal(json_real(stage0, "abi_prologue_cycles"), 6.25));
        expect(json_u64(stage0, "metadata_load_count") == 4u);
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

    "cost_table_profile_fields"_test = [] {
        using P = lc::cost::TargetArchProfile;
        auto check = [](P profile, double fp16_simple, double fp16_fma,
                        double fp64_simple, double fp64_fma, double int32_mul,
                        double sfu_fp32, double packed_dot, double uniform_discount) {
            auto w = lc::cost::cost_table_for_profile(profile);
            expect(approx_equal(w.fp32_simple, 1.0)) << lc::cost::to_string(profile);
            expect(approx_equal(w.fp32_fma, 1.0)) << lc::cost::to_string(profile);
            expect(approx_equal(w.fp32_div_fast, 4.0)) << lc::cost::to_string(profile);
            expect(approx_equal(w.fp32_div_strict, 10.0)) << lc::cost::to_string(profile);
            expect(approx_equal(w.fp16_simple, fp16_simple)) << lc::cost::to_string(profile);
            expect(approx_equal(w.fp16_fma, fp16_fma)) << lc::cost::to_string(profile);
            expect(approx_equal(w.fp16_div, 2.0)) << lc::cost::to_string(profile);
            expect(approx_equal(w.fp16_sfu, 2.0)) << lc::cost::to_string(profile);
            expect(approx_equal(w.fp64_simple, fp64_simple)) << lc::cost::to_string(profile);
            expect(approx_equal(w.fp64_fma, fp64_fma)) << lc::cost::to_string(profile);
            expect(approx_equal(w.fp64_div, 32.0)) << lc::cost::to_string(profile);
            expect(approx_equal(w.fp64_sfu, 32.0)) << lc::cost::to_string(profile);
            expect(approx_equal(w.int16_simple, 0.5)) << lc::cost::to_string(profile);
            expect(approx_equal(w.int16_mul, 1.0)) << lc::cost::to_string(profile);
            expect(approx_equal(w.int16_div_rem, 8.0)) << lc::cost::to_string(profile);
            expect(approx_equal(w.int32_simple, 1.0)) << lc::cost::to_string(profile);
            expect(approx_equal(w.int32_mul, int32_mul)) << lc::cost::to_string(profile);
            expect(approx_equal(w.int32_div_rem, 14.0)) << lc::cost::to_string(profile);
            expect(approx_equal(w.int64_simple, 2.0)) << lc::cost::to_string(profile);
            expect(approx_equal(w.int64_mul, 4.0)) << lc::cost::to_string(profile);
            expect(approx_equal(w.int64_div_rem, 32.0)) << lc::cost::to_string(profile);
            expect(approx_equal(w.sfu_fp32, sfu_fp32)) << lc::cost::to_string(profile);
            expect(approx_equal(w.compound_math_fp16, 6.0)) << lc::cost::to_string(profile);
            expect(approx_equal(w.compound_math_fp32, 12.0)) << lc::cost::to_string(profile);
            expect(approx_equal(w.compound_math_fp64, 64.0)) << lc::cost::to_string(profile);
            expect(approx_equal(w.packed_dot, packed_dot)) << lc::cost::to_string(profile);
            expect(approx_equal(w.conv_fp16, 0.5)) << lc::cost::to_string(profile);
            expect(approx_equal(w.conv_fp32, 1.0)) << lc::cost::to_string(profile);
            expect(approx_equal(w.conv_fp64, 4.0)) << lc::cost::to_string(profile);
            expect(approx_equal(w.conv_int32, 0.5)) << lc::cost::to_string(profile);
            expect(approx_equal(w.conv_int64, 1.0)) << lc::cost::to_string(profile);
            expect(approx_equal(w.shuffle_extract_const, 0.125)) << lc::cost::to_string(profile);
            expect(approx_equal(w.uniform_discount, uniform_discount)) << lc::cost::to_string(profile);
            expect(approx_equal(w.mem_global_load, 80.34)) << lc::cost::to_string(profile);
            expect(approx_equal(w.mem_global_store, 80.34)) << lc::cost::to_string(profile);
            expect(approx_equal(w.mem_shared_load, 0.74)) << lc::cost::to_string(profile);
            expect(approx_equal(w.mem_shared_store, 1.19)) << lc::cost::to_string(profile);
            expect(approx_equal(w.mem_local_load, 1.27)) << lc::cost::to_string(profile);
            expect(approx_equal(w.mem_local_store, 1.11)) << lc::cost::to_string(profile);
            expect(approx_equal(w.mem_texture, 13.32)) << lc::cost::to_string(profile);
            expect(approx_equal(w.mem_atomic, 321.37)) << lc::cost::to_string(profile);
            expect(approx_equal(w.mem_ray_query, 11.59)) << lc::cost::to_string(profile);
            expect(approx_equal(w.mem_barrier, 11.59)) << lc::cost::to_string(profile);
            expect(approx_equal(w.mem_wave, 0.98)) << lc::cost::to_string(profile);
            expect(approx_equal(w.mem_branch, 0.41)) << lc::cost::to_string(profile);
            expect(approx_equal(w.mem_byte, 1.41)) << lc::cost::to_string(profile);
            expect(approx_equal(w.mem_uniform_load, 0.0)) << lc::cost::to_string(profile);
        };
        // fp16_simple, fp16_fma, fp64_simple, fp64_fma, int32_mul,
        // sfu_fp32, packed_dot, uniform_discount
        check(P::GenericGPU, 0.5, 0.5, 16.0, 16.0, 1.5, 4.0, 1.0, 1.0);
        check(P::NvidiaAda, 0.5, 0.5, 32.0, 32.0, 1.0, 4.0, 1.0, 0.75);
        check(P::NvidiaBlackwell, 0.5, 0.25, 16.0, 16.0, 1.0, 4.0, 0.5, 0.75);
        check(P::AmdRdna3, 0.5, 0.5, 16.0, 16.0, 4.0, 4.0, 1.0, 0.5);
        check(P::IntelXe, 0.5, 0.5, 16.0, 16.0, 2.0, 4.0, 1.0, 0.85);
        expect(lc::cost::vector_extract_op_class() ==
               lc::cost::AluOpClass::ShuffleExtractConst);
    };

    "ptx_natural_loops_self_and_sequential"_test = [] {
        static constexpr std::string_view self_loop = R"(
.version 8.0
.target sm_89
.address_size 64
.visible .entry self_loop()
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .f32 %f<4>;
    mov.u32 %r1, 0;
$L__loop:
    add.f32 %f1, %f1, 0f3F800000;
    add.s32 %r1, %r1, 1;
    setp.lt.s32 %p1, %r1, 16;
    @%p1 bra $L__loop;
    ret;
}
)";
        auto report = analyze_ptx_fixture(self_loop);
        expect(report.hot_loops.size() == 1u);
        if (!report.hot_loops.empty()) {
            const auto &loop = report.hot_loops.front();
            expect(loop.depth == 1u) << "self-loop must not include preheader blocks";
            expect(loop.static_trip_count == 16u);
            expect(approx_equal(loop.assumed_weight, 16.0));
            expect(approx_equal(loop.body_alu_cycles, 3.0));
        }
        expect(approx_equal(report.alu.static_alu_cycles, 3.0));
        expect(approx_equal(report.alu.dynamic_alu_cycles, 48.0));

        static constexpr std::string_view sequential = R"(
.version 8.0
.target sm_89
.address_size 64
.visible .entry seq_loops()
{
    .reg .pred %p<3>;
    .reg .b32 %r<5>;
    .reg .f32 %f<4>;
    mov.u32 %r1, 0;
    mov.u32 %r2, 0;
$L__a:
    add.f32 %f1, %f1, 0f3F800000;
    add.s32 %r1, %r1, 1;
    setp.lt.s32 %p1, %r1, 8;
    @%p1 bra $L__a;
$L__b:
    add.f32 %f2, %f2, 0f3F800000;
    add.s32 %r2, %r2, 1;
    setp.lt.s32 %p2, %r2, 8;
    @%p2 bra $L__b;
    ret;
}
)";
        auto seq = analyze_ptx_fixture(sequential);
        expect(seq.hot_loops.size() == 2u);
        double weight_sum = 0.0;
        for (const auto &loop : seq.hot_loops) {
            expect(loop.depth == 1u);
            expect(loop.static_trip_count == 8u);
            expect(approx_equal(loop.assumed_weight, 8.0));
            expect(approx_equal(loop.body_alu_cycles, 3.0));
            weight_sum += loop.assumed_weight;
        }
        expect(approx_equal(weight_sum, 16.0))
            << "sequential loops must not multiply/overlap their weights";
        expect(approx_equal(seq.alu.static_alu_cycles, 6.0));
        expect(approx_equal(seq.alu.dynamic_alu_cycles, 48.0));
    };

    "ptx_natural_loops_nested_and_diamond"_test = [] {
        static constexpr std::string_view nested = R"(
.version 8.0
.target sm_89
.address_size 64
.visible .entry nested_loop()
{
    .reg .pred %p<3>;
    .reg .b32 %r<5>;
    .reg .f32 %f<4>;
    mov.u32 %r1, 0;
$L__outer:
    mov.u32 %r2, 0;
$L__inner:
    add.f32 %f1, %f1, 0f3F800000;
    add.s32 %r2, %r2, 1;
    setp.lt.s32 %p1, %r2, 4;
    @%p1 bra $L__inner;
    add.s32 %r1, %r1, 1;
    setp.lt.s32 %p2, %r1, 4;
    @%p2 bra $L__outer;
    ret;
}
)";
        auto report = analyze_ptx_fixture(nested);
        expect(report.hot_loops.size() == 2u);
        const auto *outer = find_loop_by_body(report, 5.0);
        const auto *inner = find_loop_by_body(report, 3.0);
        expect(outer != nullptr && inner != nullptr);
        if (outer != nullptr && inner != nullptr) {
            expect(outer->depth == 1u);
            expect(outer->static_trip_count == 4u);
            expect(approx_equal(outer->assumed_weight, 4.0));
            expect(inner->depth == 2u);
            expect(inner->static_trip_count == 4u);
            expect(approx_equal(inner->assumed_weight, 4.0));
        }
        expect(approx_equal(report.alu.static_alu_cycles, 5.0));
        expect(approx_equal(report.alu.dynamic_alu_cycles, 56.0))
            << "nested loop weight product must only multiply inner blocks";

        static constexpr std::string_view diamond = R"(
.version 8.0
.target sm_89
.address_size 64
.visible .entry diamond_loop()
{
    .reg .pred %p<4>;
    .reg .b32 %r<6>;
    .reg .f32 %f<6>;
    mov.u32 %r1, 0;
$L__header:
    add.f32 %f1, %f1, 0f3F800000;
    setp.lt.s32 %p1, %r1, 2;
    @%p1 bra $L__then;
    bra $L__join;
$L__then:
    add.f32 %f2, %f2, 0f3F800000;
    bra $L__join;
$L__join:
    add.s32 %r1, %r1, 1;
    setp.lt.s32 %p2, %r1, 8;
    @%p2 bra $L__header;
    ret;
}
)";
        auto diamond_report = analyze_ptx_fixture(diamond);
        expect(diamond_report.hot_loops.size() == 1u);
        if (!diamond_report.hot_loops.empty()) {
            const auto &loop = diamond_report.hot_loops.front();
            expect(loop.depth == 1u);
            expect(loop.static_trip_count == 8u);
            expect(approx_equal(loop.assumed_weight, 8.0));
            expect(approx_equal(loop.body_alu_cycles, 5.0));
        }
        expect(approx_equal(diamond_report.alu.static_alu_cycles, 5.0));
        expect(approx_equal(diamond_report.alu.dynamic_alu_cycles, 40.0));
    };

    "ptx_trip_count_and_unroll_normalization"_test = [] {
        static constexpr std::string_view unroll_pair = R"(
.version 8.0
.target sm_89
.address_size 64
.visible .entry unroll_pair(.param .u64 p0)
{
    .reg .pred %p<5>;
    .reg .b32 %r<10>;
    .reg .f32 %f<6>;
    ld.param.u32 %r1, [p0];
    and.b32 %r2, %r1, 3;
    setp.lt.u32 %p1, %r1, 4;
    @%p1 bra $L__tail_check;
    sub.s32 %r3, %r1, %r2;
$L__main:
    add.f32 %f1, %f1, 0f3F800000;
    add.f32 %f2, %f2, 0f3F800000;
    add.f32 %f3, %f3, 0f3F800000;
    add.f32 %f4, %f4, 0f3F800000;
    add.s32 %r3, %r3, -4;
    setp.ne.s32 %p2, %r3, 0;
    @%p2 bra $L__main;
$L__tail_check:
    setp.eq.s32 %p3, %r2, 0;
    @%p3 bra $L__end;
$L__tail:
    add.f32 %f5, %f5, 0f3F800000;
    add.s32 %r2, %r2, -1;
    setp.ne.s32 %p4, %r2, 0;
    @%p4 bra $L__tail;
$L__end:
    ret;
}
)";
        auto report = analyze_ptx_fixture(unroll_pair);
        expect(report.hot_loops.size() == 2u);
        expect(approx_equal(report.alu.static_alu_cycles, 13.0));
        expect(approx_equal(report.alu.dynamic_alu_cycles, 20.25));
        const auto *main_loop = find_loop_by_body(report, 6.0);
        const auto *tail_loop = find_loop_by_body(report, 3.0);
        expect(main_loop != nullptr && tail_loop != nullptr);
        if (main_loop != nullptr && tail_loop != nullptr) {
            expect(main_loop->static_trip_count == 0u);
            expect(approx_equal(main_loop->assumed_weight, 2.0))
                << "4x unrolled unknown loop weight must be 8/4";
            expect(approx_equal(tail_loop->assumed_weight, 1.5))
                << "remainder loop expected weight must be (4-1)/2";
            expect(main_loop->depth == 1u);
            expect(tail_loop->depth == 1u);
        }

        static constexpr std::string_view warp_loop = R"(
.version 8.0
.target sm_89
.address_size 64
.visible .entry warp_loop()
{
    .reg .pred %p<6>;
    .reg .b32 %r<8>;
    .reg .f32 %f<4>;
    mov.u32 %r3, WARP_SZ;
    and.b32 %r4, %r3, 3;
    setp.eq.s32 %p1, %r3, 0;
    @%p1 bra $L__end;
    mov.u32 %r5, 0;
    sub.s32 %r2, %r3, %r4;
    setp.lt.u32 %p2, %r2, 4;
    @%p2 bra $L__tail_check;
$L__main:
    add.f32 %f1, %f1, 0f3F800000;
    add.s32 %r2, %r2, -4;
    setp.ne.s32 %p3, %r2, 0;
    @%p3 bra $L__main;
$L__tail_check:
    setp.eq.s32 %p4, %r4, 0;
    @%p4 bra $L__end;
$L__tail:
    add.f32 %f2, %f2, 0f3F800000;
    add.s32 %r4, %r4, -1;
    setp.ne.s32 %p5, %r4, 0;
    @%p5 bra $L__tail;
$L__end:
    ret;
}
)";
        auto warp_report = analyze_ptx_fixture(warp_loop);
        expect(warp_report.hot_loops.size() == 2u);
        expect(approx_equal(warp_report.alu.static_alu_cycles, 11.0));
        expect(approx_equal(warp_report.alu.dynamic_alu_cycles, 31.5));
        int main_loops = 0;
        int zero_trip_loops = 0;
        for (const auto &loop : warp_report.hot_loops) {
            if (loop.static_trip_count == 8u && approx_equal(loop.assumed_weight, 8.0)) {
                ++main_loops;
            }
            if (loop.static_trip_count == 0u && approx_equal(loop.assumed_weight, 1.0)) {
                ++zero_trip_loops;
            }
        }
        expect(main_loops == 1)
            << "WARP_SZ bound must resolve to 8 PTX iterations (32/4)";
        expect(zero_trip_loops == 1)
            << "WARP_SZ & 3 remainder has a known zero trip count";
    };

    "ptx_fp_div_by_constant_fast_math_gating"_test = [] {
        static constexpr std::string_view ptx = R"(
.version 8.0
.target sm_89
.address_size 64
.visible .entry div_const()
{
    .reg .b32 %r<3>;
    .reg .f32 %f<4>;
    div.rn.f32 %f1, %f2, 0f40400000;
    div.approx.ftz.f32 %f3, %f2, 0f3F800000;
    div.s32 %r1, %r2, 7;
    ret;
}
)";
        auto fast = analyze_ptx_fixture(ptx, true);
        auto strict = analyze_ptx_fixture(ptx, false);
        expect(fast.defects.fp_div_by_constant == 2u);
        expect(strict.defects.fp_div_by_constant == 0u)
            << "strict-math constant division must not be flagged";
        expect(fast.defects.int_div_mod_by_constant == 1u);
        expect(strict.defects.int_div_mod_by_constant == 1u);
    };

    "ptx_redundant_cast_roundtrip_lossless_only"_test = [] {
        static constexpr std::string_view ptx = R"(
.version 8.0
.target sm_89
.address_size 64
.visible .entry cast_probe()
{
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    .reg .f32 %f<4>;
    .reg .f64 %fd<4>;
    cvt.rn.f32.s32 %f1, %r1;
    cvt.rni.s32.f32 %r2, %f1;
    cvt.f64.f32 %fd1, %f2;
    cvt.rn.f32.f64 %f3, %fd1;
    ret;
}
)";
        auto report = analyze_ptx_fixture(ptx);
        // f32 -> s32 -> f32 rounds and is NOT a redundant roundtrip.
        // f32 -> f64 -> f32 is an exact widening roundtrip.
        expect(report.defects.redundant_cast_roundtrips == 1u);
    };

    "oracle_scoring_rules"_test = [] {
        using namespace lc::cost;
        // Parity: tiny ratio differences under the absolute floor are noise.
        auto abi_only = evaluate_parity(10.0, 8.0, 1.0, false);
        expect(!abi_only.flagged);
        expect(approx_equal(abi_only.body_cycles, 2.0));
        expect(abi_only.ratio > 1.5 && abi_only.abs_delta < 6.0);
        // Equal bodies after ABI subtraction never flag.
        expect(!evaluate_parity(30.0, 16.0, 14.0, false).flagged);
        // Real body gap: both ratio and absolute delta exceed thresholds.
        auto real_gap = evaluate_parity(30.0, 16.0, 5.0, false);
        expect(real_gap.flagged);
        expect(approx_equal(real_gap.body_cycles, 14.0));
        expect(approx_equal(real_gap.abs_delta, 9.0));
        // Strict-math policy case keeps the flag but marks the policy bit.
        auto strict = evaluate_parity(164.5, 9.0, 26.0, true);
        expect(strict.flagged && strict.policy_strict_math);
        // Zero minimum body: needs the absolute floor to flag.
        expect(!evaluate_parity(20.0, 15.0, 0.0, false).flagged);
        expect(evaluate_parity(22.0, 15.0, 0.0, false).flagged);

        // Metamorphic: a 3-cycle gap on a 16-cycle kernel is under the floor.
        auto meta_noise = evaluate_metamorphic(16.0, 19.0, 16.0, 19.0);
        expect(!meta_noise.flagged);
        expect(approx_equal(meta_noise.static_abs_delta, 3.0));
        expect(meta_noise.static_relative > 0.15);
        // A >= 4-cycle semantic divergence flags.
        auto meta_real = evaluate_metamorphic(16.0, 21.0, 16.0, 21.0);
        expect(meta_real.flagged);
        // Below the relative threshold does not flag even with a large delta.
        expect(!evaluate_metamorphic(100.0, 109.0, 100.0, 109.0).flagged);
        // Per-metric combination: dynamic real divergence flags.
        expect(evaluate_metamorphic(20.0, 21.0, 20.0, 25.0).flagged);

        // Lowering: ABI subtraction + 8-cycle absolute floor + 2x ratio.
        expect(!evaluate_lowering(2.125, 5.0, 4.0).flagged);
        auto tiny = evaluate_lowering(2.125, 18.875, 12.0);
        expect(!tiny.flagged)
            << "2.125 -> 6.875 body delta is below the 8-cycle floor";
        expect(approx_equal(tiny.body_static, 6.875));
        expect(approx_equal(tiny.lowering_delta, 4.75));
        auto real_lowering = evaluate_lowering(2.125, 30.0, 12.0);
        expect(real_lowering.flagged);
        expect(approx_equal(real_lowering.body_static, 18.0));
        expect(approx_equal(real_lowering.lowering_delta, 15.875));
        expect(!evaluate_lowering(10.0, 19.0, 0.0).flagged)
            << "ratio below 2x must not flag even above the absolute floor";
        expect(evaluate_lowering(10.0, 26.0, 0.0).flagged);
    };

#ifdef LUISA_COST_TEST_HAS_SPIRV
    "spirv_memory_load_storage_class_classification"_test = [] {
        auto words = make_spirv_storage_class_fixture();
        lc::spirv::SpirvCostAnalyzeOptions options{};
        options.profile = lc::cost::TargetArchProfile::GenericGPU;
        options.enable_fast_math = true;
        options.stage_name = "spirv_test";
        auto stage = lc::spirv::analyze_spirv_cost(
            luisa::span<const uint32_t>{words.data(), words.size()}, options);
        expect(stage.total_instructions > 0u)
        << "fixture SPIR-V must parse into instructions";
        expect(stage.mem_ctrl.global_loads == 1u);
        expect(stage.mem_ctrl.global_stores == 1u);
        expect(stage.mem_ctrl.shared_loads == 1u);
        expect(stage.mem_ctrl.local_alloca_loads == 1u);
        // PushConstant + Input + Uniform + UniformConstant + _Global metadata.
        expect(stage.mem_ctrl.uniform_loads == 5u);
        expect(approx_equal(stage.mem_ctrl.dynamic_uniform_loads, 5.0));
        // PushConstant + Input + _Global metadata buffer.
        expect(stage.metadata_load_count == 3u);
        expect(stage.defects.redundant_cast_roundtrips == 1u)
            << "only exact widening cast roundtrips are redundant";
        // User global load + store (2 * 80.34 + 8 bytes * 1.41 = 171.96),
        // shared load (0.74 + 4 * 1.41), local load (1.27 + 4 * 1.41):
        // 185.25 total. The 5 uniform/metadata loads add zero memory cycles.
        expect(approx_equal(stage.alu.dynamic_mem_cycles, 185.25))
            << "uniform metadata loads must not be priced as 80-cycle globals";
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
