#include "dump_dxil.h"

#include <utility>

#include <luisa/core/stl/format.h>

#include "../../dump_artifact.h"

namespace lc::dxil {

namespace {

// Keeps `dxil_error_<label>.<hash16>.<stage><suffix>` inside the sanitizer's
// length budget without truncating the extension.
constexpr auto label_length_limit = 48u;
constexpr auto stage_length_limit = 16u;

[[nodiscard]] DxilDiagnosticSeverity to_dxil_severity(
    luisa::dxil::DiagnosticSeverity severity) noexcept {
    switch (severity) {
        case luisa::dxil::DiagnosticSeverity::Info: return DxilDiagnosticSeverity::Info;
        case luisa::dxil::DiagnosticSeverity::Warning: return DxilDiagnosticSeverity::Warning;
        case luisa::dxil::DiagnosticSeverity::Error: return DxilDiagnosticSeverity::Error;
    }
    return DxilDiagnosticSeverity::Error;
}

[[nodiscard]] luisa::string dump_stem(
    luisa::string_view label, uint64_t hash,
    luisa::string_view stage) noexcept {
    using luisa::compute::detail::sanitize_dump_name;
    return luisa::format(
        "dxil_error_{}.{:016x}.{}",
        sanitize_dump_name(label.empty() ? "unnamed" : label,
                           label_length_limit),
        hash,
        sanitize_dump_name(stage.empty() ? "error" : stage,
                           stage_length_limit));
}

}// namespace

void append_dxil_diagnostic(DxilResult &result,
                            DxilDiagnosticSeverity severity,
                            luisa::string_view stage,
                            luisa::string message) noexcept {
    result.diagnostics.emplace_back(DxilDiagnostic{
        .severity = severity,
        .stage = luisa::string{stage},
        .message = std::move(message)});
}

void append_dxil_builder_diagnostics(
    DxilResult &result, luisa::string_view stage,
    const luisa::dxil::Diagnostics &diagnostics) noexcept {
    for (auto &&message : diagnostics.messages) {
        append_dxil_diagnostic(result, to_dxil_severity(message.severity),
                               stage, message.message);
    }
}

luisa::string dump_dxil_assembly(
    luisa::span<const std::byte> container_or_bitcode,
    luisa::string_view label, uint64_t hash,
    luisa::string_view stage, DxilResult &result) noexcept {
    if (container_or_bitcode.empty() ||
        !luisa::compute::detail::dump_enabled()) {
        return {};
    }
    auto stem = dump_stem(label, hash, stage);
    auto disassembly =
        luisa::dxil::Builder::disassemble(container_or_bitcode);
    if (disassembly.succeeded) {
        auto path = luisa::compute::detail::write_dump_text(
            luisa::format("{}.ll", stem), disassembly.text);
        // The failure path is also the only place a rejected shader's assembly
        // can be inspected in-process, so keep it in the result as well.
        if (result.disassembly.empty()) {
            result.disassembly = std::move(disassembly.text);
        }
        if (!path.empty()) {
            append_dxil_diagnostic(
                result, DxilDiagnosticSeverity::Info, stage,
                luisa::format("failing DXIL disassembly dumped to '{}'", path));
        }
        return path;
    }
    append_dxil_builder_diagnostics(result, "disassemble", disassembly.diagnostics);
    if (disassembly.diagnostics.messages.empty()) {
        append_dxil_diagnostic(
            result, DxilDiagnosticSeverity::Warning, "disassemble",
            "the DXIL disassembler produced no text for the failing artifact");
    }
    // Disassembly can fail on a partially optimized module, but the bytes are
    // then the only remaining evidence; write them verbatim.
    auto path = luisa::compute::detail::write_dump_binary(
        luisa::format("{}.dxil", stem), container_or_bitcode);
    if (!path.empty()) {
        append_dxil_diagnostic(
            result, DxilDiagnosticSeverity::Info, stage,
            luisa::format("failing DXIL bytes dumped to '{}'", path));
    }
    return path;
}

luisa::string dump_dxil_ir_text(
    luisa::string_view text, luisa::string_view label,
    uint64_t hash, luisa::string_view stage) noexcept {
    if (text.empty() || !luisa::compute::detail::dump_enabled()) {
        return {};
    }
    return luisa::compute::detail::write_dump_text(
        luisa::format("{}.pre-opt.ll", dump_stem(label, hash, stage)), text);
}

}// namespace lc::dxil
