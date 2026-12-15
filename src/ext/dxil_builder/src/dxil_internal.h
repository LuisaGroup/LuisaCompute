#pragma once

#include <cstddef>
#include <cstdint>
#include <luisa/core/stl/memory.h>// luisa::span / luisa::unique_ptr
#include <luisa/core/stl/string.h>// luisa::string / luisa::string_view
#include <luisa/core/stl/vector.h>

#include <dxil_builder/dxil_options.h>

namespace llvm {
class Module;
}

namespace hlsl {
class DxilModule;
}

namespace luisa::dxil::detail {

// One-time initialization of DxcThreadMalloc and LLVM 3.7 PassRegistry.
void ensure_dxil_runtime_initialized() noexcept;

// Scoped non-yielding RAII guard installing the thread-local IMalloc used by
// AbstractMemoryStream / DXC internal helpers (without overriding global new/delete).
class ScopedThreadMalloc {
public:
    ScopedThreadMalloc() noexcept;
    ~ScopedThreadMalloc() noexcept;
    ScopedThreadMalloc(const ScopedThreadMalloc &) = delete;
    ScopedThreadMalloc &operator=(const ScopedThreadMalloc &) = delete;

private:
    void *_prev_malloc{nullptr};
};

// Diagnostics helpers
void append_diag(Diagnostics &diags, DiagnosticSeverity severity, luisa::string_view msg) noexcept;

// Runs Stages 1-4 (post-DxilGenerationPass canonicalization, O0..O3 optimization,
// resource/handle legalization, finalization, ViewID, and metadata emission).
[[nodiscard]] bool run_dxil_low_level_pipeline(llvm::Module &module,
                                               const BuildOptions &options,
                                               Diagnostics &diags) noexcept;

// Runs Stages 5-7: bitcode serialization, DXIL container assembly, and optional
// validation + retail container-header hashing.
[[nodiscard]] bool serialize_and_validate_container(llvm::Module &module,
                                                    hlsl::DxilModule &dxil_module,
                                                    const BuildOptions &options,
                                                    BuildResult &out_result) noexcept;

// Standalone container validation (and optional in-place retail hash update).
[[nodiscard]] ValidationResult validate_dxil_container_bytes(luisa::span<const std::byte> container_bytes,
                                                             bool update_hash_in_place) noexcept;

// Standalone container-header retail hash signing (or preview bypass hash for prerelease SM).
[[nodiscard]] luisa::vector<std::byte> sign_dxil_container_retail_hash(
    luisa::span<const std::byte> container_bytes) noexcept;

// Standalone annotated textual disassembly (container, DxilProgramHeader, or raw bitcode).
[[nodiscard]] DisassembleResult disassemble_dxil_bytes(
    luisa::span<const std::byte> container_or_bitcode_bytes) noexcept;

// Read-only DXIL cost analysis over an LLVM 3.7 module / standalone bytes.
[[nodiscard]] DxilCostMetrics analyze_dxil_llvm_module_cost(
    llvm::Module &module, const DxilCostOptions &options) noexcept;
[[nodiscard]] DxilCostResult analyze_dxil_bytes_cost(
    luisa::span<const std::byte> container_or_bitcode_bytes,
    const DxilCostOptions &options) noexcept;

}// namespace luisa::dxil::detail
