#pragma once

#include <cstddef>
#include <cstdint>

#include <luisa/core/stl/hash.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include <dxil_builder/dxil_config.h>

namespace luisa::dxil {

// Optimization level used by build(); mirrors the DXC -O0..-O3 range.
enum class OptLevel : uint32_t {
    O0 = 0u,
    O1 = 1u,
    O2 = 2u,
    O3 = 3u,
};

// Options controlling build(); every field maps onto a pass-pipeline choice
// documented in the implementation (dxil_pipeline.cpp).
struct BuildOptions {
    OptLevel opt_level{OptLevel::O3};
    bool skip_validation{false};
    bool skip_optimization{false};
    bool emit_bitcode{false};
    bool emit_reflection{false};
    bool strip_reflection{false};
    bool strip_root_signature{false};
    bool run_mem2reg_before_canon{true};
    // Fixed-point budget of the O3 aggressive optimizer. 5 is the upstream DXC
    // default (`DxilAggressiveOptimizeOpts::MaxIterations`), so a megakernel is
    // not asked to iterate a budget twice as large as the reference compiler.
    uint32_t aggressive_opt_max_iterations{5u};
    // When false, the three generic LLVM loop-unroll passes of the pipeline
    // (Phase A O3 `LoopUnroll`, Phase B-Opt Stage 4 `SimpleLoopUnroll` and
    // Stage 9 `LoopUnroll`) are skipped. `DxilLoopUnroll` stays unconditional:
    // it honors explicit `[unroll]` hints and performs DXIL-aware unrolling, so
    // disabling generic unrolling never drops a hint the shader asked for.
    bool enable_generic_loop_unroll{true};
    bool disable_gvn_load_pre{false};
    bool no_sink{false};
    bool structurize_loop_exits{true};
    bool enable_aggressive_reassociation{true};
    luisa::string debug_name{};
    luisa::vector<std::byte> private_data{};
};

// Severity of a recorded diagnostic message.
enum class DiagnosticSeverity : uint8_t {
    Info = 0u,
    Warning = 1u,
    Error = 2u,
};

struct DiagnosticMessage {
    DiagnosticSeverity severity{DiagnosticSeverity::Error};
    luisa::string message;
};

// Diagnostics collected while building, validating or disassembling a shader.
struct LUISA_DXIL_BUILDER_API Diagnostics {
    luisa::vector<DiagnosticMessage> messages;

    [[nodiscard]] bool has_errors() const noexcept;
    [[nodiscard]] luisa::string format_all() const noexcept;
};

// Result of Builder::build().
struct LUISA_DXIL_BUILDER_API BuildResult {
    luisa::vector<std::byte> container_bytes; // DXBC container (with retail hash unless skip_validation)
    luisa::vector<std::byte> bitcode_bytes;   // raw LLVM 3.7 bitcode (if requested or standalone)
    luisa::vector<std::byte> reflection_bytes;// optional STAT reflection blob
    luisa::Hash128 shader_hash{};             // 16-byte HASH part digest (supports .data(), .to_string())
    Diagnostics diagnostics;
    double elapsed_ms{0.0};// measured with luisa::Clock
    bool succeeded{false};

    [[nodiscard]] bool ok() const noexcept { return succeeded && !container_bytes.empty(); }
    [[nodiscard]] explicit operator bool() const noexcept { return ok(); }
};

// Result of Builder::validate().
struct LUISA_DXIL_BUILDER_API ValidationResult {
    Diagnostics diagnostics;
    luisa::vector<std::byte> updated_container_bytes;// populated when update_hash_in_place is requested
    bool valid{false};

    [[nodiscard]] bool ok() const noexcept { return valid; }
    [[nodiscard]] explicit operator bool() const noexcept { return ok(); }
};

// Result of Builder::disassemble().
struct LUISA_DXIL_BUILDER_API DisassembleResult {
    luisa::string text;
    Diagnostics diagnostics;
    bool succeeded{false};

    [[nodiscard]] bool ok() const noexcept { return succeeded; }
    [[nodiscard]] explicit operator bool() const noexcept { return ok(); }
};

}// namespace luisa::dxil
