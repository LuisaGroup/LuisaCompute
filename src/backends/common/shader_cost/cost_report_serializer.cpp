#include "cost_report_serializer.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>

#include <luisa/core/logging.h>

namespace lc::cost {

namespace {

constexpr char kHexDigits[] = "0123456789abcdef";

void append_hex_u64(CostReportJsonWriter &w, uint64_t v) noexcept {
    char buf[19];
    buf[0] = '0';
    buf[1] = 'x';
    for (auto i = 0u; i < 16u; ++i) {
        buf[2u + i] = kHexDigits[(v >> ((15u - i) * 4u)) & 0xfu];
    }
    w.value(luisa::string_view{buf, 18u});
}

void write_alu(CostReportJsonWriter &w, const AluCostBreakdown &a) noexcept {
    w.begin_object();
    w.key("fp32_simple_ops"); w.value(a.fp32_simple_ops);
    w.key("fp32_fma_ops"); w.value(a.fp32_fma_ops);
    w.key("fp32_div_ops"); w.value(a.fp32_div_ops);
    w.key("fp16_ops"); w.value(a.fp16_ops);
    w.key("fp64_ops"); w.value(a.fp64_ops);
    w.key("int32_simple_ops"); w.value(a.int32_simple_ops);
    w.key("int32_mul_ops"); w.value(a.int32_mul_ops);
    w.key("int32_div_rem_ops"); w.value(a.int32_div_rem_ops);
    w.key("int64_ops"); w.value(a.int64_ops);
    w.key("sfu_ops"); w.value(a.sfu_ops);
    w.key("compound_math_ops"); w.value(a.compound_math_ops);
    w.key("packed_dot_ops"); w.value(a.packed_dot_ops);
    w.key("conv_ops"); w.value(a.conv_ops);
    w.key("shuffle_extract_ops"); w.value(a.shuffle_extract_ops);
    w.key("static_alu_cycles"); w.value(a.static_alu_cycles);
    w.key("dynamic_alu_cycles"); w.value(a.dynamic_alu_cycles);
    w.key("uniform_alu_cycles"); w.value(a.uniform_alu_cycles);
    w.key("divergent_alu_cycles"); w.value(a.divergent_alu_cycles);
    w.key("critical_path_cycles"); w.value(a.critical_path_cycles);
    w.key("dynamic_mem_cycles"); w.value(a.dynamic_mem_cycles);
    w.key("dynamic_sync_cycles"); w.value(a.dynamic_sync_cycles);
    w.key("estimated_total_cycles"); w.value(a.estimated_total_cycles);
    w.end_object();
}

void write_mem_ctrl(CostReportJsonWriter &w, const MemoryAndControlBreakdown &m) noexcept {
    w.begin_object();
    w.key("global_loads"); w.value(m.global_loads);
    w.key("global_stores"); w.value(m.global_stores);
    w.key("shared_loads"); w.value(m.shared_loads);
    w.key("shared_stores"); w.value(m.shared_stores);
    w.key("local_alloca_loads"); w.value(m.local_alloca_loads);
    w.key("local_alloca_stores"); w.value(m.local_alloca_stores);
    w.key("uniform_loads"); w.value(m.uniform_loads);
    w.key("texture_ops"); w.value(m.texture_ops);
    w.key("atomic_ops"); w.value(m.atomic_ops);
    w.key("ray_query_ops"); w.value(m.ray_query_ops);
    w.key("barriers"); w.value(m.barriers);
    w.key("wave_ops"); w.value(m.wave_ops);
    w.key("conditional_branches"); w.value(m.conditional_branches);
    w.key("non_inlined_calls"); w.value(m.non_inlined_calls);
    w.key("aligned_16_mem_ops"); w.value(m.aligned_16_mem_ops);
    w.key("dynamic_global_loads"); w.value(m.dynamic_global_loads);
    w.key("dynamic_global_stores"); w.value(m.dynamic_global_stores);
    w.key("dynamic_shared_loads"); w.value(m.dynamic_shared_loads);
    w.key("dynamic_shared_stores"); w.value(m.dynamic_shared_stores);
    w.key("dynamic_local_alloca_loads"); w.value(m.dynamic_local_alloca_loads);
    w.key("dynamic_local_alloca_stores"); w.value(m.dynamic_local_alloca_stores);
    w.key("dynamic_uniform_loads"); w.value(m.dynamic_uniform_loads);
    w.key("dynamic_texture_ops"); w.value(m.dynamic_texture_ops);
    w.key("dynamic_atomic_ops"); w.value(m.dynamic_atomic_ops);
    w.key("dynamic_ray_query_ops"); w.value(m.dynamic_ray_query_ops);
    w.key("dynamic_barriers"); w.value(m.dynamic_barriers);
    w.key("dynamic_wave_ops"); w.value(m.dynamic_wave_ops);
    w.key("dynamic_conditional_branches"); w.value(m.dynamic_conditional_branches);
    w.key("global_load_bytes"); w.value(m.global_load_bytes);
    w.key("global_store_bytes"); w.value(m.global_store_bytes);
    w.key("shared_load_bytes"); w.value(m.shared_load_bytes);
    w.key("shared_store_bytes"); w.value(m.shared_store_bytes);
    w.key("local_alloca_load_bytes"); w.value(m.local_alloca_load_bytes);
    w.key("local_alloca_store_bytes"); w.value(m.local_alloca_store_bytes);
    w.key("dynamic_global_load_bytes"); w.value(m.dynamic_global_load_bytes);
    w.key("dynamic_global_store_bytes"); w.value(m.dynamic_global_store_bytes);
    w.key("dynamic_shared_load_bytes"); w.value(m.dynamic_shared_load_bytes);
    w.key("dynamic_shared_store_bytes"); w.value(m.dynamic_shared_store_bytes);
    w.key("dynamic_local_alloca_load_bytes"); w.value(m.dynamic_local_alloca_load_bytes);
    w.key("dynamic_local_alloca_store_bytes"); w.value(m.dynamic_local_alloca_store_bytes);
    w.end_object();
}

void write_pressure(CostReportJsonWriter &w, const RegisterPressureStats &p) noexcept {
    w.begin_object();
    w.key("peak_live_regs_32b"); w.value(p.peak_live_regs_32b);
    w.key("peak_loop_live_regs_32b"); w.value(p.peak_loop_live_regs_32b);
    w.key("max_loop_carried_phis_32b"); w.value(p.max_loop_carried_phis_32b);
    w.key("local_alloca_bytes"); w.value(p.local_alloca_bytes);
    w.key("dynamic_local_array_accesses"); w.value(p.dynamic_local_array_accesses);
    w.end_object();
}

void write_defects(CostReportJsonWriter &w, const DefectSignals &d) noexcept {
    w.begin_object();
    w.key("uncontracted_fma_candidates"); w.value(d.uncontracted_fma_candidates);
    w.key("redundant_cast_roundtrips"); w.value(d.redundant_cast_roundtrips);
    w.key("unfolded_bitfield_decodes"); w.value(d.unfolded_bitfield_decodes);
    w.key("constant_foldable_ops"); w.value(d.constant_foldable_ops);
    w.key("dead_pure_instructions"); w.value(d.dead_pure_instructions);
    w.key("same_block_cse_duplicates"); w.value(d.same_block_cse_duplicates);
    w.key("fp_div_by_constant"); w.value(d.fp_div_by_constant);
    w.key("int_div_mod_by_constant"); w.value(d.int_div_mod_by_constant);
    w.key("loop_invariant_pure_ops"); w.value(d.loop_invariant_pure_ops);
    w.key("unpromoted_scalar_allocas"); w.value(d.unpromoted_scalar_allocas);
    w.key("unintended_libdevice_calls"); w.value(d.unintended_libdevice_calls);
    w.end_object();
}

void write_stage(CostReportJsonWriter &w, const StageCostReport &s) noexcept {
    w.begin_object();
    w.key("stage"); w.value(s.stage);
    w.key("total_instructions"); w.value(s.total_instructions);
    w.key("total_basic_blocks"); w.value(s.total_basic_blocks);
    w.key("binary_bytes"); w.value(s.binary_bytes);
    w.key("alu"); write_alu(w, s.alu);
    w.key("mem_ctrl"); write_mem_ctrl(w, s.mem_ctrl);
    w.key("pressure"); write_pressure(w, s.pressure);
    w.key("defects"); write_defects(w, s.defects);
    w.key("bound_regime"); w.value(s.bound_regime);
    w.key("abi_prologue_instructions"); w.value(s.abi_prologue_instructions);
    w.key("abi_prologue_cycles"); w.value(s.abi_prologue_cycles);
    w.key("metadata_load_count"); w.value(s.metadata_load_count);
    w.key("hot_loops");
    w.begin_array();
    for (const auto &l : s.hot_loops) {
        w.begin_object();
        w.key("loop_id"); w.value(l.loop_id);
        w.key("depth"); w.value(l.depth);
        w.key("static_trip_count"); w.value(l.static_trip_count);
        w.key("assumed_weight"); w.value(l.assumed_weight);
        w.key("body_alu_cycles"); w.value(l.body_alu_cycles);
        w.key("peak_live_regs_32b"); w.value(l.peak_live_regs_32b);
        w.key("invariant_op_count"); w.value(l.invariant_op_count);
        w.end_object();
    }
    w.end_array();
    w.end_object();
}

void write_pass_trace(CostReportJsonWriter &w, const PassDeltaEntry &p) noexcept {
    w.begin_object();
    w.key("pass_name"); w.value(p.pass_name);
    w.key("elapsed_ms"); w.value(p.elapsed_ms);
    w.key("delta_static_alu_cycles"); w.value(p.delta_static_alu_cycles);
    w.key("delta_dynamic_alu_cycles"); w.value(p.delta_dynamic_alu_cycles);
    w.key("delta_peak_live_regs_32b"); w.value(p.delta_peak_live_regs_32b);
    w.key("delta_local_alloca_ops"); w.value(p.delta_local_alloca_ops);
    w.end_object();
}

void write_hw_isa(CostReportJsonWriter &w, const HardwareIsaStats &h) noexcept {
    w.begin_object();
    w.key("available"); w.value(h.available);
    w.key("source"); w.value(h.source);
    w.key("physical_vgprs"); w.value(h.physical_vgprs);
    w.key("physical_sgprs"); w.value(h.physical_sgprs);
    w.key("stack_frame_bytes"); w.value(h.stack_frame_bytes);
    w.key("spill_store_bytes"); w.value(h.spill_store_bytes);
    w.key("spill_load_bytes"); w.value(h.spill_load_bytes);
    w.key("static_shared_bytes"); w.value(h.static_shared_bytes);
    w.key("theoretical_occupancy"); w.value(h.theoretical_occupancy);
    w.key("isa_total_insts"); w.value(h.isa_total_insts);
    w.key("isa_fp32_fma_insts"); w.value(h.isa_fp32_fma_insts);
    w.key("isa_fp16_insts"); w.value(h.isa_fp16_insts);
    w.key("isa_fp64_insts"); w.value(h.isa_fp64_insts);
    w.key("isa_int_insts"); w.value(h.isa_int_insts);
    w.key("isa_sfu_insts"); w.value(h.isa_sfu_insts);
    w.key("isa_uniform_insts"); w.value(h.isa_uniform_insts);
    w.key("isa_mem_global_insts"); w.value(h.isa_mem_global_insts);
    w.key("isa_mem_local_insts"); w.value(h.isa_mem_local_insts);
    w.end_object();
}

}// namespace

void CostReportJsonWriter::_raw(luisa::string_view text) noexcept {
    _sb.append(text);
}

void CostReportJsonWriter::_raw_char(char c) noexcept {
    _sb.append(c);
}

void CostReportJsonWriter::_indent() noexcept {
    _raw_char('\n');
    for (auto i = 0u; i < _depth; ++i) {
        _raw("  ");
    }
}

void CostReportJsonWriter::_before_value() noexcept {
    if (_expect_value) {
        _expect_value = false;
        return;
    }
    if (_depth == 0u) { return; }
    if (_need_comma[_depth]) { _raw_char(','); }
    _need_comma[_depth] = true;
    _indent();
}

void CostReportJsonWriter::write_escaped(luisa::string_view s) noexcept {
    _raw_char('"');
    for (char c : s) {
        auto uc = static_cast<unsigned char>(c);
        switch (c) {
            case '"': _raw("\\\""); break;
            case '\\': _raw("\\\\"); break;
            case '\b': _raw("\\b"); break;
            case '\f': _raw("\\f"); break;
            case '\n': _raw("\\n"); break;
            case '\r': _raw("\\r"); break;
            case '\t': _raw("\\t"); break;
            default:
                if (uc < 0x20u) {
                    char buf[6] = {'\\', 'u', '0', '0', kHexDigits[(uc >> 4u) & 0xfu], kHexDigits[uc & 0xfu]};
                    _raw(luisa::string_view{buf, 6u});
                } else {
                    _raw_char(c);
                }
                break;
        }
    }
    _raw_char('"');
}

void CostReportJsonWriter::key(luisa::string_view k) noexcept {
    _before_value();
    write_escaped(k);
    _raw(": ");
    _expect_value = true;
}

void CostReportJsonWriter::value(luisa::string_view s) noexcept {
    _before_value();
    write_escaped(s);
}

void CostReportJsonWriter::value(bool b) noexcept {
    _before_value();
    _raw(b ? "true" : "false");
}

void CostReportJsonWriter::value(int64_t v) noexcept {
    _before_value();
    vstd::IntegerToString(v, _sb);
}

void CostReportJsonWriter::value(uint64_t v) noexcept {
    _before_value();
    vstd::IntegerToString(v, _sb);
}

void CostReportJsonWriter::value(double v) noexcept {
    _before_value();
    if (!std::isfinite(v)) {
        _raw("null");
        return;
    }
    if (v == 0.0) {
        _raw("0");
        return;
    }
    char buf[64];
    auto n = std::snprintf(buf, sizeof(buf), "%.17g", v);
    if (n <= 0) {
        _raw("0");
        return;
    }
    if (static_cast<size_t>(n) >= sizeof(buf)) { n = static_cast<int>(sizeof(buf) - 1u); }
    _raw(luisa::string_view{buf, static_cast<size_t>(n)});
}

void CostReportJsonWriter::value_null() noexcept {
    _before_value();
    _raw("null");
}

void CostReportJsonWriter::begin_object() noexcept {
    _before_value();
    _raw_char('{');
    if (_depth + 1u < 32u) {
        ++_depth;
        _need_comma[_depth] = false;
        _in_object[_depth] = true;
    }
}

void CostReportJsonWriter::end_object() noexcept {
    if (_depth == 0u) { return; }
    if (_need_comma[_depth]) {
        --_depth;
        _indent();
    } else {
        --_depth;
    }
    _raw_char('}');
    _expect_value = false;
}

void CostReportJsonWriter::begin_array() noexcept {
    _before_value();
    _raw_char('[');
    if (_depth + 1u < 32u) {
        ++_depth;
        _need_comma[_depth] = false;
        _in_object[_depth] = false;
    }
}

void CostReportJsonWriter::end_array() noexcept {
    if (_depth == 0u) { return; }
    if (_need_comma[_depth]) {
        --_depth;
        _indent();
    } else {
        --_depth;
    }
    _raw_char(']');
    _expect_value = false;
}

vstd::StringBuilder serialize_kernel_stats_report(const KernelStatsReport &report) noexcept {
    CostReportJsonWriter w;
    w.begin_object();
    w.key("schema_version"); w.value(report.schema_version);
    w.key("kernel_name"); w.value(report.kernel_name);
    w.key("kernel_hash"); w.value(report.kernel_hash);
    w.key("kernel_hash_hex"); append_hex_u64(w, report.kernel_hash);
    w.key("block_size");
    w.begin_array();
    w.value(report.block_size.x);
    w.value(report.block_size.y);
    w.value(report.block_size.z);
    w.end_array();
    w.key("backend"); w.value(report.backend);
    w.key("route"); w.value(report.route);
    w.key("target_desc"); w.value(report.target_desc);
    w.key("enable_fast_math"); w.value(report.enable_fast_math);
    w.key("enable_debug_info"); w.value(report.enable_debug_info);
    w.key("profile"); w.value(to_string(report.profile));
    w.key("stages");
    w.begin_array();
    for (const auto &s : report.stages) {
        write_stage(w, s);
    }
    w.end_array();
    w.key("pass_trace");
    w.begin_array();
    for (const auto &p : report.pass_trace) {
        write_pass_trace(w, p);
    }
    w.end_array();
    w.key("hw_isa");
    write_hw_isa(w, report.hw_isa);
    w.end_object();
    return std::move(w).take();
}

static bool write_report(const vstd::StringBuilder &sb, luisa::string_view stats_file_path) noexcept {
    if (stats_file_path.empty()) { return false; }
    std::string path_text{stats_file_path.data(), stats_file_path.size()};
    std::filesystem::path p{path_text};
    if (p.has_parent_path() && !p.parent_path().empty()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
        if (ec) {
            LUISA_WARNING("Failed to create parent directories for shader cost report '{}': {}",
                          stats_file_path, ec.message());
            return false;
        }
    }
    std::FILE *fp = nullptr;
#ifdef _WIN32
    fp = _wfopen(p.c_str(), L"wb");
#else
    auto native = p.string();
    fp = std::fopen(native.c_str(), "wb");
#endif
    if (fp == nullptr) {
        LUISA_WARNING("Failed to open shader cost report '{}' for writing.", stats_file_path);
        return false;
    }
    auto written = std::fwrite(sb.data(), 1u, sb.size(), fp);
    auto close_ok = std::fclose(fp) == 0;
    if (written != sb.size() || !close_ok) {
        LUISA_WARNING("Failed to write shader cost report '{}' ({} of {} bytes written).",
                      stats_file_path, written, sb.size());
        return false;
    }
    return true;
}

bool write_kernel_stats_report_to_file(const KernelStatsReport &report, luisa::string_view path) noexcept {
    if (path.empty()) { return false; }
    return write_report(serialize_kernel_stats_report(report), path);
}

bool write_raster_stats_report_to_file(const KernelStatsReport &vertex, const KernelStatsReport &fragment, luisa::string_view path) noexcept {
    if (path.empty()) { return false; }
    vstd::StringBuilder sb;
    sb.append(R"({"vertex":)");
    sb.append(serialize_kernel_stats_report(vertex).view());
    sb.append(R"(,"fragment":)");
    sb.append(serialize_kernel_stats_report(fragment).view());
    sb.append('}');
    return write_report(sb, path);
}
}// namespace lc::cost
