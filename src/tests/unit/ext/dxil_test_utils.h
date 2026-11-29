#pragma once

// Reusable host-test helpers for the native XIR -> DXIL compiler.
//
// Everything here goes through the public facade only:
// `luisa::dxil::Builder::validate` / `::disassemble` are the internal builder
// implementations, so no external `dxil.dll`, DXC SDK or GPU device is ever
// needed (plans 05 §2.5, 06 §2.2, 08 §8). These helpers must never be used to
// probe an external validator: the strict profile forbids it.

#include <cstddef>
#include <utility>

#include <luisa/core/basic_types.h>
#include <luisa/core/stl/string.h>

#include "dxil_codegen/entry.h"
#include "dxil_codegen/target.h"

namespace lc::dxil::test {

// True when the bytes start with the DXBC fourCC that every DXIL container
// (and only a DXBC container) uses. Container *contents* are validated by
// `validate_dxil_container`, never by this framing check.
[[nodiscard]] inline bool is_dxbc_container(luisa::span<const std::byte> bytes) noexcept {
    if (bytes.size() < 4u) { return false; }
    return bytes[0] == static_cast<std::byte>('D') &&
           bytes[1] == static_cast<std::byte>('X') &&
           bytes[2] == static_cast<std::byte>('B') &&
           bytes[3] == static_cast<std::byte>('C');
}

// Validates a final container with the builder's internal validator (the
// vendored low-level implementation behind the public facade). Returns true only
// when the container is valid; on failure `out_error`, when given, receives the
// builder diagnostics.
[[nodiscard]] inline bool validate_dxil_container(luisa::span<const std::byte> bytes,
                                                  luisa::string *out_error = nullptr) noexcept {
    auto validation = luisa::dxil::Builder::validate(bytes);
    if (!validation.valid) {
        if (out_error != nullptr) { *out_error = validation.diagnostics.format_all(); }
        return false;
    }
    if (out_error != nullptr) { out_error->clear(); }
    return true;
}

// Disassembles a final container (or raw bitcode) with the builder's internal
// disassembler. Returns the annotated text, or an empty string on failure with
// `out_error` describing why. Never throws and never loads an external module.
[[nodiscard]] inline luisa::string disassemble_dxil_container(luisa::span<const std::byte> bytes,
                                                              luisa::string *out_error = nullptr) noexcept {
    auto disassembly = luisa::dxil::Builder::disassemble(bytes);
    if (!disassembly.succeeded) {
        if (out_error != nullptr) { *out_error = disassembly.diagnostics.format_all(); }
        return {};
    }
    if (out_error != nullptr) { out_error->clear(); }
    return std::move(disassembly.text);
}

// A valid explicit target for host tests: the same compute shader model as both
// the minimum and maximum, with the device-policy defaults of `DxilTarget`.
[[nodiscard]] inline DxilTarget make_default_test_target(uint32_t sm_minor = 5u) noexcept {
    auto model = luisa::dxil::ShaderModel::cs(6u, sm_minor);
    return DxilTarget{.max_shader_model = model,
                      .min_shader_model = model};
}

// True when any diagnostic message contains `needle`. Tests assert on the
// wording of the *message*, so stages can be re-partitioned without rewriting
// every expectation; use the full diagnostic vector when the stage matters.
[[nodiscard]] inline bool has_diagnostic_containing(const DxilResult &result,
                                                    luisa::string_view needle) noexcept {
    if (needle.empty()) { return true; }
    for (auto &&diagnostic : result.diagnostics) {
        if (luisa::string_view{diagnostic.message}.find(needle) != luisa::string_view::npos) {
            return true;
        }
    }
    return false;
}

}// namespace lc::dxil::test