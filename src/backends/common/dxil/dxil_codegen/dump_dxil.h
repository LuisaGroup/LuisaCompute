#pragma once

#include <cstddef>
#include <cstdint>

#include <dxil_builder/dxil_builder.h>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>

#include "entry.h"

namespace lc::dxil {

// Appends one structured diagnostic to `result`, converting the builder severity
// to the codegen one. Shared with entry.cpp so the dump path reports through
// exactly the same diagnostic contract as the compile pipeline (and so a dump
// never fabricates an Error that would make `DxilResult::has_errors()` report a
// failure the compiler did not produce).
void append_dxil_diagnostic(DxilResult &result,
                            DxilDiagnosticSeverity severity,
                            luisa::string_view stage,
                            luisa::string message) noexcept;

void append_dxil_builder_diagnostics(
    DxilResult &result, luisa::string_view stage,
    const luisa::dxil::Diagnostics &diagnostics) noexcept;

// On-error DXIL dump.
//
// A container or raw bitcode blob that failed to build, validate or satisfy the
// printer contract is written to the directory resolved by
// `luisa::compute::detail::dump_root()` (see `../../dump_artifact.h`):
//
//   dxil_error_<label>.<hash16>.<stage>.ll     annotated disassembly
//   dxil_error_<label>.<hash16>.<stage>.dxil   the exact bytes, when disassembly
//                                              fails (the raw container/bitcode is
//                                              what a bug report needs then)
//
// `label` is the kernel name, `hash` its 64-bit hash and `stage` the failing
// stage ("build", "validate", "codegen"). On a successful disassembly the text is
// also stored in `result.disassembly` (when that field is still empty), so a
// failed compile keeps the assembled shader readable in-process. A successful
// write is reported through an Info diagnostic naming the path; nothing is added
// when no file was written.
//
// Returns the written path, or an empty string when dumping is disabled or every
// write failed. The function is `noexcept` and never rethrows: the disassembler is
// the vendored one behind `luisa::dxil::Builder::disassemble`, i.e. no external
// DXC/dxil.dll is involved.
[[nodiscard]] luisa::string dump_dxil_assembly(
    luisa::span<const std::byte> container_or_bitcode,
    luisa::string_view label,
    uint64_t hash,
    luisa::string_view stage,
    DxilResult &result) noexcept;

// Writes the raw pre-optimization IR text produced by
// `luisa::dxil::Builder::dump_pre_opt_ir()`:
//
//   dxil_error_<label>.<hash16>.<stage>.pre-opt.ll
//
// This is the only artifact that exists when the builder's own optimize/legalize
// stage rejects the module, so it is dumped for the build-failure case even
// though no container was produced. Returns the written path or an empty string.
[[nodiscard]] luisa::string dump_dxil_ir_text(
    luisa::string_view text,
    luisa::string_view label,
    uint64_t hash,
    luisa::string_view stage) noexcept;

}// namespace lc::dxil
