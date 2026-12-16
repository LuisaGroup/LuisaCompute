#pragma once

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <system_error>

#include <luisa/core/basic_types.h>
#include <luisa/core/platform.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>

#include "dump_artifact.h"

// Shader artifact manifest (profiling plan A5).
//
// Environment:
//   LUISA_SHADER_MANIFEST=<dir>  emit <dir>/shaders.jsonl and per-shader artifacts
//   LUISA_DUMP_SOURCE=<dir>      also implies the manifest directory
//
// One JSONL record per compiled shader links the profiler-visible symbol
// (CUDA entry point / Vulkan pipeline label / DX PSO label) back to the DSL
// kernel, its generated artifact and ShaderOption::stats_file_path report.
// Header-only, noexcept, std::error_code filesystem calls only (the project is
// built without C++ exceptions). Disabled unless one of the env vars is set: the
// hot path is one cached path emptiness check.
namespace luisa::compute::detail {

struct ShaderArtifactRecord {
    luisa::string backend;
    luisa::string ast_kernel_name;
    luisa::string kernel_hash;
    luisa::string shader_name;
    luisa::string symbol;
    uint3 block_size{};
    luisa::string codegen_route;
    luisa::string artifact_path;
    luisa::string artifact_format;
    luisa::string disassembly_path;
    luisa::string source_path;
    luisa::string stats_path;
    double compile_ms{0.0};
};

namespace shader_manifest_detail {

[[nodiscard]] inline luisa::filesystem::path resolve_directory() noexcept {
    using namespace dump_detail;
    if (auto value = flag_value("LUISA_SHADER_MANIFEST")) {
        if (!flag_is_false(*value)) {
            if (auto dir = flag_directory("LUISA_SHADER_MANIFEST"); !dir.empty()) {
                return dir;
            }
            std::error_code error;
            auto cwd = luisa::filesystem::current_path(error);
            if (!error && !cwd.empty()) { return cwd; }
        }
    }
    if (auto dir = flag_directory("LUISA_DUMP_SOURCE"); !dir.empty()) {
        return dir;
    }
    return {};
}

[[nodiscard]] inline const luisa::filesystem::path &directory() noexcept {
    static const auto path = resolve_directory();
    return path;
}

[[nodiscard]] inline std::mutex &append_mutex() noexcept {
    static std::mutex mutex;
    return mutex;
}

inline void append_escaped(luisa::string &out, luisa::string_view text) noexcept {
    out.push_back('"');
    for (auto c : text) {
        switch (c) {
            case '"': out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (static_cast<unsigned char>(c) < 0x20u) {
                    char buf[8]{};
                    std::snprintf(buf, sizeof(buf), "\\u%04x",
                                  static_cast<unsigned>(static_cast<unsigned char>(c)));
                    out.append(buf);
                } else {
                    out.push_back(c);
                }
                break;
        }
    }
    out.push_back('"');
}

}// namespace shader_manifest_detail

[[nodiscard]] inline bool shader_manifest_enabled() noexcept {
    return !shader_manifest_detail::directory().empty();
}

[[nodiscard]] inline luisa::filesystem::path shader_manifest_directory() noexcept {
    return shader_manifest_detail::directory();
}

// Writes one artifact into the manifest directory and returns its described
// (absolute) path, or empty when the manifest is disabled or the write failed.
[[nodiscard]] inline luisa::string shader_manifest_write_bytes(
    luisa::string_view file_name, luisa::span<const std::byte> bytes) noexcept {
    if (!shader_manifest_enabled()) { return {}; }
    auto name = sanitize_dump_file_name(file_name);
    if (name.empty()) { return {}; }
    auto directory = shader_manifest_detail::directory();
    if (!dump_detail::ensure_directory(directory)) { return {}; }
    auto narrow = luisa::platform::path_from_narrow(name);
    if (narrow.empty()) { return {}; }
    auto path = directory / narrow;
    std::ofstream file{path, std::ios::binary | std::ios::trunc};
    if (!file.is_open()) {
        LUISA_WARNING("Failed to open shader manifest artifact '{}'.",
                      dump_detail::describe_path(path));
        return {};
    }
    if (!bytes.empty()) {
        file.write(reinterpret_cast<const char *>(bytes.data()),
                   static_cast<std::streamsize>(bytes.size()));
    }
    file.close();
    if (!file) {
        LUISA_WARNING("Failed to write shader manifest artifact '{}'.",
                      dump_detail::describe_path(path));
        return {};
    }
    return dump_detail::describe_path(path);
}

[[nodiscard]] inline luisa::string shader_manifest_write_text(
    luisa::string_view file_name, luisa::string_view text) noexcept {
    return shader_manifest_write_bytes(
        file_name,
        luisa::span<const std::byte>{
            reinterpret_cast<const std::byte *>(text.data()), text.size()});
}

// Appends one JSONL record to <dir>/shaders.jsonl. Thread-safe across the
// process, never throws.
inline void shader_manifest_append(const ShaderArtifactRecord &record) noexcept {
    if (!shader_manifest_enabled()) { return; }
    auto directory = shader_manifest_detail::directory();
    if (!dump_detail::ensure_directory(directory)) { return; }
    auto path = directory / luisa::platform::path_from_narrow("shaders.jsonl");
    if (path.empty()) { return; }

    using shader_manifest_detail::append_escaped;
    luisa::string line;
    line.reserve(256u);
    line.append("{\"schema\":1,\"backend\":");
    append_escaped(line, record.backend);
    line.append(",\"ast_kernel_name\":");
    append_escaped(line, record.ast_kernel_name);
    line.append(",\"kernel_hash\":");
    append_escaped(line, record.kernel_hash);
    line.append(",\"shader_name\":");
    append_escaped(line, record.shader_name);
    line.append(",\"symbol\":");
    append_escaped(line, record.symbol);
    char buffer[128]{};
    std::snprintf(buffer, sizeof(buffer),
                  ",\"block_size\":[%u,%u,%u],\"codegen_route\":",
                  record.block_size.x, record.block_size.y, record.block_size.z);
    line.append(buffer);
    append_escaped(line, record.codegen_route);
    line.append(",\"artifact_path\":");
    append_escaped(line, record.artifact_path);
    line.append(",\"artifact_format\":");
    append_escaped(line, record.artifact_format);
    if (!record.disassembly_path.empty()) {
        line.append(",\"disassembly_path\":");
        append_escaped(line, record.disassembly_path);
    }
    if (!record.source_path.empty()) {
        line.append(",\"source_path\":");
        append_escaped(line, record.source_path);
    }
    line.append(",\"stats_path\":");
    append_escaped(line, record.stats_path);
    std::snprintf(buffer, sizeof(buffer), ",\"compile_ms\":%.3f}\n",
                  record.compile_ms);
    line.append(buffer);

    std::scoped_lock lock{shader_manifest_detail::append_mutex()};
    std::ofstream file{path, std::ios::binary | std::ios::app};
    if (!file.is_open()) {
        LUISA_WARNING("Failed to open shader manifest '{}'.",
                      dump_detail::describe_path(path));
        return;
    }
    file.write(line.data(), static_cast<std::streamsize>(line.size()));
    file.close();
    if (!file) {
        LUISA_WARNING("Failed to append to shader manifest '{}'.",
                      dump_detail::describe_path(path));
    }
}

}// namespace luisa::compute::detail