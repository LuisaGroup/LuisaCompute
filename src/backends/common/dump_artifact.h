#pragma once

#include <cstddef>
#include <fstream>
#include <system_error>

#include <luisa/core/logging.h>
#include <luisa/core/platform.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/string.h>

// On-error artifact dumps shared by the two native shader code generators
// (SPIR-V and DXIL).
//
// `LUISA_DUMP_SOURCE` (see backend_print_code.h) selects the per-backend
// source/bytecode dumps of a *successful* compile. A code-generation or
// optimization failure is precisely the case where nothing has been written yet,
// so both native paths also write the failing artifact through this header:
//
//   * `LUISA_DUMP_SOURCE` is the single enable switch. Unset, empty, or one of
//     the falsey spellings `0`, `false`, `FALSE`, `off` and `OFF` disables every
//     dump in this header. Any other value enables them; a value that is not a
//     boolean spelling also names the output directory.
//   * `LUISA_DUMP_ON_ERROR` is only a secondary suppression switch and has no
//     effect when `LUISA_DUMP_SOURCE` is disabled: unset/truthy keeps the
//     failure dumps, a falsey spelling (`0`, `false`, `FALSE`, `off`, `OFF`)
//     suppresses only the failure artifacts.
//
// Directory resolution (`dump_root`):
//   1. the `LUISA_DUMP_SOURCE` directory when the value names one,
//   2. the current working directory when `LUISA_DUMP_SOURCE` is a truthy
//      boolean spelling (`1`, `true`, `TRUE`, `on`, `ON`),
//   3. no directory (and therefore no dump) when `LUISA_DUMP_SOURCE` is unset or
//      falsey.
//
// Everything here is header-only (so luisa-compute-spirv and
// luisa-compute-dxil-codegen share one implementation without a new CMake
// target) and `noexcept`: the project is built without C++ exceptions, so a dump
// failure must degrade to a `LUISA_WARNING` instead of terminating the process.
// Filesystem access therefore uses the `std::error_code` overloads only, and
// environment paths go through `luisa::platform::path_from_narrow`, which never
// throws either.
namespace luisa::compute::detail {

namespace dump_detail {

[[nodiscard]] inline bool flag_is_true(luisa::string_view text) noexcept {
    return text == "1" || text == "true" || text == "TRUE" ||
           text == "on" || text == "ON";
}

[[nodiscard]] inline bool flag_is_false(luisa::string_view text) noexcept {
    return text == "0" || text == "false" || text == "FALSE" ||
           text == "off" || text == "OFF";
}

// The variable's value, or nullopt when it is unset / empty. An empty value is
// treated exactly like an unset one so that "no directory configured" and
// "directory configured as the empty string" cannot disagree.
[[nodiscard]] inline luisa::optional<luisa::string>
flag_value(const char *name) noexcept {
    auto value = luisa::get_environment_variable(name);
    if (!value.has_value() || value->empty()) { return luisa::nullopt; }
    return value;
}

// The directory a non-boolean value names. A boolean spelling selects the
// default location instead, so this returns an empty path for it.
[[nodiscard]] inline luisa::filesystem::path
flag_directory(const char *name) noexcept {
    auto value = flag_value(name);
    if (!value.has_value()) { return {}; }
    auto text = luisa::string_view{*value};
    if (flag_is_true(text) || flag_is_false(text)) { return {}; }
    return luisa::platform::path_from_narrow(text);
}

[[nodiscard]] inline bool ensure_directory(
    const luisa::filesystem::path &directory) noexcept {
    if (directory.empty()) { return false; }
    std::error_code error;
    luisa::filesystem::create_directories(directory, error);
    if (error) {
        LUISA_WARNING("Failed to create the dump directory '{}': {}.",
                      luisa::platform::path_to_narrow(directory),
                      error.message());
        return false;
    }
    if (!luisa::filesystem::is_directory(directory, error) || error) {
        LUISA_WARNING("The dump directory '{}' is not a directory.",
                      luisa::platform::path_to_narrow(directory));
        return false;
    }
    return true;
}

// The absolute spelling of a written path, reported back to the caller so a
// diagnostic can name exactly where the artifact went. Falls back to the given
// path when it cannot be made absolute (the file was still written).
[[nodiscard]] inline luisa::string
describe_path(const luisa::filesystem::path &path) noexcept {
    std::error_code error;
    auto absolute = luisa::filesystem::absolute(path, error);
    if (error || absolute.empty()) {
        return luisa::platform::path_to_narrow(path);
    }
    return luisa::platform::path_to_narrow(absolute);
}

[[nodiscard]] inline bool open_dump_file(
    std::ofstream &file, const luisa::filesystem::path &path,
    const luisa::filesystem::path &directory) noexcept {
    if (!ensure_directory(directory)) { return false; }
    file.open(path, std::ios::binary | std::ios::trunc);
    if (!file.is_open()) {
        LUISA_WARNING("Failed to open the dump file '{}'.",
                      describe_path(path));
        return false;
    }
    return true;
}

}// namespace dump_detail

// True when `LUISA_DUMP_SOURCE` is present and not one of the documented
// falsey spellings. This is the only switch that enables a dump in this header;
// a directory-valued setting counts as enabled (and names the output directory).
[[nodiscard]] inline bool dump_source_set() noexcept {
    auto value = dump_detail::flag_value("LUISA_DUMP_SOURCE");
    return value.has_value() && !dump_detail::flag_is_false(*value);
}

// Failure dumps additionally honour `LUISA_DUMP_ON_ERROR=0` as a suppression
// switch, but they never enable dumping on their own: `LUISA_DUMP_SOURCE` must
// be set first.
[[nodiscard]] inline bool error_dump_enabled() noexcept {
    if (!dump_source_set()) { return false; }
    auto value = dump_detail::flag_value("LUISA_DUMP_ON_ERROR");
    if (!value.has_value()) { return true; }
    return !dump_detail::flag_is_false(*value);
}

// True when an artifact dump may be written. `LUISA_DUMP_SOURCE` is the gate;
// `LUISA_DUMP_ON_ERROR` can only suppress failure artifacts. Callers use this to
// skip building the dump payload (disassembly, IR printing) entirely when
// nothing can be written.
[[nodiscard]] inline bool dump_enabled() noexcept {
    return error_dump_enabled();
}

// Output directory for both dump kinds; see the resolution order above. Never
// throws: an unusable current directory keeps this on a relative `luisa_dump`
// name, and an unset/falsey `LUISA_DUMP_SOURCE` returns an empty path (the
// callers have already checked `dump_enabled`).
[[nodiscard]] inline luisa::filesystem::path dump_root() noexcept {
    if (!dump_source_set()) { return {}; }
    if (auto directory = dump_detail::flag_directory("LUISA_DUMP_SOURCE");
        !directory.empty()) {
        return directory;
    }
    // The historical dump-source convention writes beside the process, i.e.
    // into the current working directory.
    std::error_code error;
    auto current = luisa::filesystem::current_path(error);
    if (!error && !current.empty()) { return current; }
    return luisa::filesystem::path{"luisa_dump"};
}

// Reduces a file-name component to `[A-Za-z0-9._-]`, replacing every other byte
// with `_` and truncating to `max_length` characters. Keeping the alphabet this
// narrow makes a dump path independent of the shader name's character set (and
// of the platform's narrow/wide path encoding).
[[nodiscard]] inline luisa::string sanitize_dump_name(
    luisa::string_view text, size_t max_length = 96u) noexcept {
    if (max_length == 0u) { return {}; }
    luisa::string name;
    name.reserve(text.size() < max_length ? text.size() : max_length);
    for (auto c : text) {
        if (name.size() >= max_length) { break; }
        auto keep = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                    (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
        name.push_back(keep ? c : '_');
    }
    return name;
}

// Sanitizes a complete file name while preserving its extension when the
// result has to be truncated: callers build `...<stage>.spvasm`/`.pre-opt.ll`,
// and a long shader name must not chop the suffix that identifies the artifact.
[[nodiscard]] inline luisa::string sanitize_dump_file_name(
    luisa::string_view text, size_t max_length = 96u) noexcept {
    if (max_length == 0u) { return {}; }
    auto dot = text.rfind('.');
    if (dot != luisa::string_view::npos) {
        auto extension = text.substr(dot);
        if (extension.size() < max_length) {
            auto base = sanitize_dump_name(
                text.substr(0u, dot), max_length - extension.size());
            auto suffix = sanitize_dump_name(extension, extension.size());
            return base.empty() ? suffix : base + suffix;
        }
    }
    return sanitize_dump_name(text, max_length);
}

// Writes `text` to `<dump_root>/<sanitized stem>` and returns its absolute path,
// or an empty string when dumping is disabled or the write failed.
[[nodiscard]] inline luisa::string write_dump_text(
    luisa::string_view stem, luisa::string_view text) noexcept {
    if (!dump_enabled()) { return {}; }
    auto name = sanitize_dump_file_name(stem);
    if (name.empty()) { return {}; }
    auto directory = dump_root();
    if (directory.empty()) { return {}; }
    auto narrow = luisa::platform::path_from_narrow(name);
    if (narrow.empty()) { return {}; }
    auto path = directory / narrow;
    std::ofstream file;
    if (!dump_detail::open_dump_file(file, path, directory)) { return {}; }
    if (!text.empty()) {
        file.write(text.data(), static_cast<std::streamsize>(text.size()));
    }
    file.close();
    if (!file) {
        LUISA_WARNING("Failed to write the dump file '{}'.",
                      dump_detail::describe_path(path));
        return {};
    }
    return dump_detail::describe_path(path);
}

// Binary form of `write_dump_text`, used for the raw SPIR-V words and for the
// DXIL bytes when they cannot be disassembled.
[[nodiscard]] inline luisa::string write_dump_binary(
    luisa::string_view stem, luisa::span<const std::byte> bytes) noexcept {
    if (!dump_enabled()) { return {}; }
    auto name = sanitize_dump_file_name(stem);
    if (name.empty()) { return {}; }
    auto directory = dump_root();
    if (directory.empty()) { return {}; }
    auto narrow = luisa::platform::path_from_narrow(name);
    if (narrow.empty()) { return {}; }
    auto path = directory / narrow;
    std::ofstream file;
    if (!dump_detail::open_dump_file(file, path, directory)) { return {}; }
    if (!bytes.empty()) {
        file.write(reinterpret_cast<const char *>(bytes.data()),
                   static_cast<std::streamsize>(bytes.size()));
    }
    file.close();
    if (!file) {
        LUISA_WARNING("Failed to write the dump file '{}'.",
                      dump_detail::describe_path(path));
        return {};
    }
    return dump_detail::describe_path(path);
}

}// namespace luisa::compute::detail
