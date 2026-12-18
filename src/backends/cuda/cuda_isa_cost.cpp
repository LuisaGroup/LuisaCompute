#include "cuda_isa_cost.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <system_error>

#include <luisa/core/logging.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include "../common/subprocess.h"

#if defined(LUISA_CUDA_RELOCATABLE_PTX) && LUISA_CUDA_RELOCATABLE_PTX
#include <nvPTXCompiler.h>
#endif

namespace luisa::compute::cuda {
namespace {

using luisa::string;
using luisa::string_view;

#ifdef _WIN32
constexpr auto kToolSuffix = ".exe";
#else
constexpr auto kToolSuffix = "";
#endif

bool parse_uint_after(string_view text, string_view marker,
                      uint64_t &out) noexcept {
    auto pos = text.find(marker);
    if (pos == string_view::npos) { return false; }
    pos += marker.size();
    while (pos < text.size() &&
           (text[pos] == ' ' || text[pos] == '\t' || text[pos] == ':' ||
            text[pos] == '=')) {
        ++pos;
    }
    auto begin = pos;
    while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') {
        ++pos;
    }
    if (pos == begin) { return false; }
    uint64_t value = 0u;
    for (auto i = begin; i < pos; ++i) {
        value = value * 10u + static_cast<uint64_t>(text[i] - '0');
    }
    out = value;
    return true;
}

bool parse_uint_before(string_view line, string_view marker,
                       uint64_t &out) noexcept {
    auto pos = line.find(marker);
    if (pos == string_view::npos) { return false; }
    while (pos > 0u &&
           (line[pos - 1u] == ' ' || line[pos - 1u] == '\t')) {
        --pos;
    }
    auto end = pos;
    while (pos > 0u && line[pos - 1u] >= '0' && line[pos - 1u] <= '9') {
        --pos;
    }
    if (pos == end) { return false; }
    uint64_t value = 0u;
    for (auto i = pos; i < end; ++i) {
        value = value * 10u + static_cast<uint64_t>(line[i] - '0');
    }
    out = value;
    return true;
}

void parse_tool_report(string_view text,
                       lc::cost::HardwareIsaStats &out) noexcept {
    size_t pos = 0u;
    while (pos < text.size()) {
        auto line_end = text.find('\n', pos);
        if (line_end == string_view::npos) { line_end = text.size(); }
        auto line = text.substr(pos, line_end - pos);
        pos = line_end + (line_end < text.size() ? 1u : 0u);

        uint64_t value = 0u;
        if (line.find(" registers") != string_view::npos &&
            parse_uint_after(line, "Used ", value)) {
            out.physical_vgprs = static_cast<uint32_t>(value);
        }
        if (parse_uint_before(line, "bytes stack frame", value)) {
            out.stack_frame_bytes = static_cast<uint32_t>(value);
        }
        if (parse_uint_before(line, "bytes spill stores", value)) {
            out.spill_store_bytes = static_cast<uint32_t>(value);
        }
        if (parse_uint_before(line, "bytes spill loads", value)) {
            out.spill_load_bytes = static_cast<uint32_t>(value);
        }
        if (parse_uint_before(line, "bytes smem", value)) {
            out.static_shared_bytes = static_cast<uint32_t>(value);
        }
    }
}

struct SmLimits {
    uint32_t registers_per_sm;
    uint32_t max_warps_per_sm;
    uint32_t max_blocks_per_sm;
    uint32_t max_shared_per_sm;
};

SmLimits sm_limits(uint32_t arch) noexcept {
    // Explicit per-architecture SM resource table. CUDA 13.5 adds sm_107
    // (Rubin) and sm_121 (Blackwell); both use the Blackwell-class SM
    // resources (64 warps, 32 blocks, 228 KiB shared memory, 64K registers).
    switch (arch) {
        case 107u:// Rubin (sm_107)
        case 121u:// Blackwell (sm_121)
        case 120u:// Blackwell (sm_120)
        case 110u:
        case 103u:
        case 100u:
        case 90u:// Hopper
            return {65536u, 64u, 32u, 228u * 1024u};
        case 89u:// Ada (sm_89)
        case 87u:// Orin (sm_87)
        case 86u:// Ampere GA10x (sm_86)
            // Ada / Ampere GA10x: 48 resident warps and 100 KiB shared memory.
            return {65536u, 48u, 24u, 100u * 1024u};
        case 80u:// Ampere GA100 (sm_80)
            return {65536u, 64u, 32u, 163u * 1024u};
        default: break;
    }
    // Unknown / future SM numbers: keep the nearest family bucket.
    if (arch >= 90u) { return {65536u, 64u, 32u, 228u * 1024u}; }
    if (arch >= 86u) { return {65536u, 48u, 24u, 100u * 1024u}; }
    if (arch >= 80u) { return {65536u, 64u, 32u, 163u * 1024u}; }
    return {65536u, 64u, 32u, 64u * 1024u};
}

double compute_occupancy(uint32_t arch, uint32_t registers_per_thread,
                         uint32_t shared_bytes, uint32_t threads) noexcept {
    if (threads == 0u) { threads = 256u; }
    auto limits = sm_limits(arch);
    auto warps_per_block = (threads + 31u) / 32u;
    if (warps_per_block == 0u) { warps_per_block = 1u; }
    uint32_t regs_per_warp = static_cast<uint32_t>(
        ((static_cast<uint64_t>(registers_per_thread) * 32u + 255u) / 256u) *
        256u);
    uint32_t max_warps_by_regs = limits.max_warps_per_sm;
    if (regs_per_warp != 0u) {
        max_warps_by_regs = std::min(
            max_warps_by_regs, limits.registers_per_sm / regs_per_warp);
    }
    uint32_t max_blocks_by_regs = max_warps_by_regs / warps_per_block;
    uint32_t max_blocks_by_shared = limits.max_blocks_per_sm;
    if (shared_bytes != 0u) {
        max_blocks_by_shared = std::min(
            max_blocks_by_shared, limits.max_shared_per_sm / shared_bytes);
    }
    uint32_t max_blocks_by_threads =
        (limits.max_warps_per_sm * 32u) / threads;
    auto active_blocks = std::min(
        {limits.max_blocks_per_sm, max_blocks_by_regs,
         max_blocks_by_shared, max_blocks_by_threads});
    if (active_blocks == 0u) { return 0.0; }
    auto occupancy = static_cast<double>(active_blocks * warps_per_block) /
                     static_cast<double>(limits.max_warps_per_sm);
    return std::min(1.0, occupancy);
}

struct ToolOutput {
    bool ok{false};
    int exit_code{-1};
    string text;
};

void append_temp_output(std::FILE *file, string &out) noexcept {
    if (file == nullptr) { return; }
    if (std::fflush(file) != 0) { return; }
    if (std::fseek(file, 0, SEEK_END) != 0) { return; }
    auto length = std::ftell(file);
    if (length <= 0) { return; }
    if (std::fseek(file, 0, SEEK_SET) != 0) { return; }
    auto offset = out.size();
    out.resize(offset + static_cast<size_t>(length));
    auto read = std::fread(out.data() + offset, 1u,
                           static_cast<size_t>(length), file);
    out.resize(offset + read);
}

ToolOutput run_capture(const luisa::vector<string> &args) noexcept {
    ToolOutput result;
    auto *out_file = std::tmpfile();
    auto *err_file = std::tmpfile();
    if (out_file == nullptr || err_file == nullptr) {
        if (out_file != nullptr) { std::fclose(out_file); }
        if (err_file != nullptr) { std::fclose(err_file); }
        return result;
    }
    luisa::vector<const char *> argv;
    argv.reserve(args.size() + 1u);
    for (auto const &arg : args) { argv.emplace_back(arg.c_str()); }
    argv.emplace_back(nullptr);
    reproc::options options;
    options.redirect.in.type = reproc::redirect::discard;
    options.redirect.out.type = reproc::redirect::file_;
    options.redirect.out.file = out_file;
    options.redirect.err.type = reproc::redirect::file_;
    options.redirect.err.file = err_file;
    reproc::process process;
    if (auto error = process.start(reproc::arguments{argv.data()}, options)) {
        std::fclose(out_file);
        std::fclose(err_file);
        return result;
    }
    auto [exit_code, wait_error] = process.wait(std::chrono::seconds{30});
    if (!wait_error) {
        result.exit_code = exit_code;
        result.ok = exit_code == 0;
    }
    append_temp_output(out_file, result.text);
    append_temp_output(err_file, result.text);
    std::fclose(out_file);
    std::fclose(err_file);
    return result;
}

bool regular_file_exists(const string &text) noexcept {
    luisa::filesystem::path path;
    if (!luisa::path_from_narrow(text, path)) { return false; }
    std::error_code ec;
    auto status = luisa::filesystem::status(path, ec);
    return !ec && luisa::filesystem::is_regular_file(status);
}

string find_tool_in_dir(const string &dir, const char *tool_name) noexcept {
    if (dir.empty()) { return {}; }
    luisa::filesystem::path base;
    if (!luisa::path_from_narrow(dir, base)) { return {}; }
    auto filename = luisa::format("{}{}", tool_name, kToolSuffix);
    auto candidate = base / "bin" / filename.c_str();
    auto text = luisa::to_string(candidate);
    if (regular_file_exists(text)) { return text; }
    candidate = base / filename.c_str();
    text = luisa::to_string(candidate);
    if (regular_file_exists(text)) { return text; }
    return {};
}

string find_tool(const char *tool_name) noexcept {
    for (auto env_name : {"CUDA_PATH", "CUDA_HOME"}) {
        if (auto value = std::getenv(env_name); value != nullptr && *value != '\0') {
            auto found = find_tool_in_dir(string{value}, tool_name);
            if (!found.empty()) { return found; }
        }
    }
    return luisa::format("{}{}", tool_name, kToolSuffix);
}

string find_tool_next_to(const string &sibling_path, const char *tool_name) noexcept {
    if (!sibling_path.empty()) {
        luisa::filesystem::path path;
        if (luisa::path_from_narrow(sibling_path, path)) {
            auto candidate = path.parent_path() /
                             luisa::format("{}{}", tool_name, kToolSuffix).c_str();
            auto text = luisa::to_string(candidate);
            if (regular_file_exists(text)) { return text; }
        }
    }
    return find_tool(tool_name);
}

bool write_text_file(const luisa::filesystem::path &path,
                     string_view data) noexcept {
    auto narrow = luisa::to_string(path);
    auto *file = std::fopen(narrow.c_str(), "wb");
    if (file == nullptr) { return false; }
    auto written = data.empty() ? size_t{0u} :
                                  std::fwrite(data.data(), 1u, data.size(), file);
    auto closed = std::fclose(file);
    return written == data.size() && closed == 0;
}

struct TempFileCleanup {
    luisa::filesystem::path path;
    ~TempFileCleanup() noexcept {
        if (!path.empty()) {
            std::error_code ec;
            luisa::filesystem::remove(path, ec);
        }
    }
};

void classify_sass_line(string_view line,
                        lc::cost::HardwareIsaStats &out,
                        bool &saw_instruction) noexcept {
    auto begin_comment = line.find("/*");
    if (begin_comment == string_view::npos) { return; }
    auto end_comment = line.find("*/", begin_comment + 2u);
    if (end_comment == string_view::npos) { return; }
    auto rest = line.substr(end_comment + 2u);
    for (auto c : rest) {
        if (c == ' ' || c == '\t' || c == '\r') { continue; }
        if (c == ';' || c == '\n') { return; }
        break;
    }
    // Skip leading whitespace.
    size_t pos = 0u;
    while (pos < rest.size() && (rest[pos] == ' ' || rest[pos] == '\t')) { ++pos; }
    if (pos >= rest.size()) { return; }
    rest = rest.substr(pos);
    if (rest.empty() || rest[0] == '.' || rest[0] == ';' || rest[0] == '/') {
        return;
    }
    // Skip predicate prefix (`@P0`, `@!P0`) if present.
    if (rest[0] == '@') {
        auto space = rest.find_first_of(" \t");
        if (space == string_view::npos) { return; }
        rest = rest.substr(space + 1u);
        while (!rest.empty() && (rest[0] == ' ' || rest[0] == '\t')) {
            rest.remove_prefix(1u);
        }
        if (rest.empty()) { return; }
    }
    size_t op_end = 0u;
    while (op_end < rest.size() && rest[op_end] != ' ' &&
           rest[op_end] != '\t' && rest[op_end] != ',' &&
           rest[op_end] != ';') {
        ++op_end;
    }
    if (op_end == 0u) { return; }
    auto mnemonic = rest.substr(0u, op_end);
    auto base_end = mnemonic.find('.');
    auto base = mnemonic.substr(0u, base_end == string_view::npos ?
                                         mnemonic.size() :
                                         base_end);
    if (base.empty()) { return; }
    saw_instruction = true;
    ++out.isa_total_insts;
    if (base == "FFMA" || base == "FADD" || base == "FMUL" ||
        base == "FMNMX" || base == "FSETP") {
        ++out.isa_fp32_fma_insts;
    } else if (base == "HFMA2" || base == "HADD2" || base == "HMUL2" ||
               base == "HSET2" || base == "HFMA2.MMA") {
        ++out.isa_fp16_insts;
    } else if (base == "DFMA" || base == "DADD" || base == "DMUL") {
        ++out.isa_fp64_insts;
    } else if (base == "MUFU") {
        ++out.isa_sfu_insts;
    } else if (base == "IADD3" || base == "IMAD" || base == "ISCADD" ||
               base == "LOP3" || base == "SHF" || base == "LEA" ||
               base == "PRMT" || base == "ISETP" || base == "SEL" ||
               base == "BFE" || base == "BFI" || base == "POPC" ||
               base == "FLO" || base == "IDP") {
        ++out.isa_int_insts;
    } else if (base[0] == 'U') {
        // Uniform datapath instructions (UIADD3, UIMAD, ULOP3, ULDC, UMOV,
        // USEL, USHF, ULEA, UISETP, UPOPC, UFLO, ...).
        ++out.isa_uniform_insts;
    }
    if (base == "LDG" || base == "STG" || base == "LDGSTS") {
        ++out.isa_mem_global_insts;
    }
    if (base == "LDL" || base == "STL") {
        ++out.isa_mem_local_insts;
    }
}

void parse_nvdisasm_output(string_view text,
                           lc::cost::HardwareIsaStats &out) noexcept {
    size_t pos = 0u;
    bool saw_instruction = false;
    while (pos < text.size()) {
        auto line_end = text.find('\n', pos);
        if (line_end == string_view::npos) { line_end = text.size(); }
        classify_sass_line(text.substr(pos, line_end - pos), out, saw_instruction);
        pos = line_end + (line_end < text.size() ? 1u : 0u);
    }
}

void try_nvdisasm(const string &cubin_path, const string &ptxas_path,
                  uint32_t cuda_arch,
                  lc::cost::HardwareIsaStats &out) noexcept {
    auto nvdisasm = find_tool_next_to(ptxas_path, "nvdisasm");
    auto result = run_capture({nvdisasm, "-c", cubin_path});
    if (!result.ok || result.text.empty()) { return; }
    auto previous_total = out.isa_total_insts;
    auto previous_fp32 = out.isa_fp32_fma_insts;
    auto previous_fp16 = out.isa_fp16_insts;
    auto previous_fp64 = out.isa_fp64_insts;
    auto previous_int = out.isa_int_insts;
    auto previous_sfu = out.isa_sfu_insts;
    auto previous_uniform = out.isa_uniform_insts;
    auto previous_global = out.isa_mem_global_insts;
    auto previous_local = out.isa_mem_local_insts;
    out.isa_total_insts = 0u;
    out.isa_fp32_fma_insts = 0u;
    out.isa_fp16_insts = 0u;
    out.isa_fp64_insts = 0u;
    out.isa_int_insts = 0u;
    out.isa_sfu_insts = 0u;
    out.isa_uniform_insts = 0u;
    out.isa_mem_global_insts = 0u;
    out.isa_mem_local_insts = 0u;
    parse_nvdisasm_output(result.text, out);
    if (out.isa_total_insts == 0u) {
        out.isa_total_insts = previous_total;
        out.isa_fp32_fma_insts = previous_fp32;
        out.isa_fp16_insts = previous_fp16;
        out.isa_fp64_insts = previous_fp64;
        out.isa_int_insts = previous_int;
        out.isa_sfu_insts = previous_sfu;
        out.isa_uniform_insts = previous_uniform;
        out.isa_mem_global_insts = previous_global;
        out.isa_mem_local_insts = previous_local;
        return;
    }
    out.source = luisa::format("nvdisasm_sm{}", cuda_arch);
}

} // namespace

void analyze_ptx_hardware_isa_offline(
    luisa::string_view ptx, uint32_t cuda_arch, uint32_t max_registers,
    lc::cost::HardwareIsaStats &out) noexcept {
    if (ptx.empty()) { return; }
#if defined(LUISA_CUDA_RELOCATABLE_PTX) && LUISA_CUDA_RELOCATABLE_PTX
    {
        nvPTXCompilerHandle compiler{};
        if (nvPTXCompilerCreate(&compiler, ptx.size(), ptx.data()) !=
            NVPTXCOMPILE_SUCCESS) {
            return;
        }
        auto target = luisa::format("--gpu-name=sm_{}", cuda_arch);
        auto maxrreg = luisa::format(
            "--maxrregcount={}",
            std::clamp(max_registers, 0u, 255u));
        luisa::vector<const char *> options{
            target.c_str(), "--compile-only", "--opt-level=3", "--verbose"};
        if (max_registers != 0u) { options.emplace_back(maxrreg.c_str()); }
        auto status = nvPTXCompilerCompile(
            compiler, static_cast<unsigned>(options.size()), options.data());
        if (status != NVPTXCOMPILE_SUCCESS) {
            nvPTXCompilerDestroy(&compiler);
            return;
        }
        size_t log_size = 0u;
        string log;
        if (nvPTXCompilerGetInfoLogSize(compiler, &log_size) ==
                NVPTXCOMPILE_SUCCESS &&
            log_size != 0u) {
            log.resize(log_size);
            if (nvPTXCompilerGetInfoLog(compiler, log.data()) ==
                NVPTXCOMPILE_SUCCESS) {
                parse_tool_report(string_view{log.data(), log.size()}, out);
            }
        }
        auto available = true;
        string source = luisa::format("nvptxcompiler_sm{}", cuda_arch);
        out.theoretical_occupancy = compute_occupancy(
            cuda_arch, out.physical_vgprs, out.static_shared_bytes, 256u);
        size_t cubin_size = 0u;
        if (nvPTXCompilerGetCompiledProgramSize(compiler, &cubin_size) ==
                NVPTXCOMPILE_SUCCESS &&
            cubin_size != 0u) {
            luisa::vector<std::byte> cubin(cubin_size);
            if (nvPTXCompilerGetCompiledProgram(compiler, cubin.data()) ==
                NVPTXCOMPILE_SUCCESS) {
                std::error_code ec;
                auto directory =
                    luisa::filesystem::temp_directory_path(ec);
                if (!ec) {
                    static std::atomic<uint64_t> sequence{0u};
                    auto stamp = std::chrono::steady_clock::now()
                                     .time_since_epoch()
                                     .count();
                    auto name = luisa::format(
                        "luisa-cuda-cost-{:x}-{:x}.cubin", stamp,
                        sequence.fetch_add(1u, std::memory_order_relaxed));
                    TempFileCleanup cleanup{directory / name.c_str()};
                    auto cubin_path = luisa::to_string(cleanup.path);
                    if (write_text_file(
                            cleanup.path,
                            string_view{
                                reinterpret_cast<const char *>(cubin.data()),
                                cubin.size()})) {
                        try_nvdisasm(cubin_path, string{}, cuda_arch, out);
                    }
                }
            }
        }
        nvPTXCompilerDestroy(&compiler);
        if (available) {
            out.available = true;
            if (out.source.empty()) { out.source = std::move(source); }
        }
        return;
    }
#else
    std::error_code ec;
    auto temp_directory = luisa::filesystem::temp_directory_path(ec);
    if (ec) { return; }
    static std::atomic<uint64_t> sequence{0u};
    auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    auto token = luisa::format(
        "luisa-cuda-cost-{:x}-{:x}", stamp,
        sequence.fetch_add(1u, std::memory_order_relaxed));
    auto ptx_path_obj = temp_directory / (token + ".ptx").c_str();
    auto cubin_path_obj = temp_directory / (token + ".cubin").c_str();
    TempFileCleanup cleanup_ptx{ptx_path_obj};
    TempFileCleanup cleanup_cubin{cubin_path_obj};
    auto ptx_path = luisa::to_string(ptx_path_obj);
    auto cubin_path = luisa::to_string(cubin_path_obj);
    if (!write_text_file(ptx_path_obj, ptx)) { return; }
    auto ptxas_path = find_tool("ptxas");
    luisa::vector<string> args;
    args.emplace_back(ptxas_path);
    args.emplace_back("-v");
    args.emplace_back(luisa::format("--gpu-name=sm_{}", cuda_arch));
    args.emplace_back("--opt-level=3");
    if (max_registers != 0u) {
        args.emplace_back(luisa::format(
            "-maxrregcount={}", std::clamp(max_registers, 0u, 255u)));
    }
    args.emplace_back("-o");
    args.emplace_back(cubin_path);
    args.emplace_back(ptx_path);
    auto result = run_capture(args);
    if (!result.ok) {
        LUISA_VERBOSE(
            "CUDA cost model: ptxas unavailable or failed for sm_{} (exit={}): {}",
            cuda_arch, result.exit_code, result.text);
        return;
    }
    parse_tool_report(result.text, out);
    out.theoretical_occupancy = compute_occupancy(
        cuda_arch, out.physical_vgprs, out.static_shared_bytes, 256u);
    out.available = true;
    out.source = luisa::format("ptxas_sm{}", cuda_arch);
    try_nvdisasm(cubin_path, ptxas_path, cuda_arch, out);
#endif
}

void record_cuda_live_function_stats(
    CUfunction func, uint3 block_size, uint32_t cuda_arch,
    lc::cost::HardwareIsaStats &out) noexcept {
    if (func == nullptr) { return; }
    auto had_offline = out.available;
    bool queried = false;
    int regs = 0;
    if (cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, func) ==
        CUDA_SUCCESS) {
        if (!had_offline || out.physical_vgprs == 0u) {
            out.physical_vgprs = static_cast<uint32_t>(regs);
        }
        queried = true;
    }
    int local_bytes = 0;
    if (cuFuncGetAttribute(&local_bytes, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
                           func) == CUDA_SUCCESS) {
        if (!had_offline || out.stack_frame_bytes == 0u) {
            out.stack_frame_bytes = static_cast<uint32_t>(local_bytes);
        }
        queried = true;
    }
    int shared_bytes = 0;
    if (cuFuncGetAttribute(&shared_bytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                           func) == CUDA_SUCCESS) {
        if (!had_offline || out.static_shared_bytes == 0u) {
            out.static_shared_bytes = static_cast<uint32_t>(shared_bytes);
        }
        queried = true;
    }
    auto threads = static_cast<uint32_t>(
        std::max<uint64_t>(
            1u, static_cast<uint64_t>(block_size.x) *
                    static_cast<uint64_t>(block_size.y) *
                    static_cast<uint64_t>(block_size.z)));
    int active_blocks = 0;
    if (cuOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_blocks, func, static_cast<int>(threads), 0u) ==
            CUDA_SUCCESS &&
        active_blocks > 0) {
        auto limits = sm_limits(cuda_arch);
        auto max_threads = limits.max_warps_per_sm * 32u;
        auto occupancy = static_cast<double>(active_blocks) *
                         static_cast<double>(threads) /
                         static_cast<double>(max_threads);
        if (!had_offline || out.theoretical_occupancy <= 0.0) {
            out.theoretical_occupancy = std::min(1.0, occupancy);
        }
        queried = true;
    }
    if (!queried) { return; }
    if (!had_offline) {
        out.source = luisa::format("cuda_driver_sm{}", cuda_arch);
        if (out.theoretical_occupancy <= 0.0) {
            out.theoretical_occupancy = compute_occupancy(
                cuda_arch, out.physical_vgprs, out.static_shared_bytes,
                threads);
        }
    }
    out.available = true;
}

}// namespace luisa::compute::cuda
