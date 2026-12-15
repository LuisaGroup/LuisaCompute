#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

#include <dxil_builder/dxil_builder.h>

#include <luisa/ast/function.h>
#include <luisa/ast/usage.h>
#include <luisa/core/basic_types.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/rhi/resource.h>
#include <luisa/vstl/common.h>
#include <luisa/vstl/md5.h>
#include <luisa/vstl/vector.h>

// Target-neutral shader binding metadata (`lc::shader_abi::Property`). The
// HLSL-owned copy of this header must never be included here: it is the exact
// dependency the neutral module replaces (plans 05 §2.1 and 08 §3.1).
#include "../../shader_abi/shader_property.h"
#include "../../shader_cost/shader_cost_types.h"

#include "target.h"

namespace luisa::compute {
namespace xir {
class Module;
}// namespace xir
}// namespace luisa::compute

// Public entry contract of the native XIR -> DXIL compiler.
//
// The two entry points never throw (the whole project is built without
// exceptions) and never report a partially built container as successful: a
// failure keeps every structured diagnostic and leaves `dxil_container` empty
// (plan 01 §2.2).
namespace lc::dxil {

enum class DxilDiagnosticSeverity : uint8_t {
    Info = 0u,
    Warning = 1u,
    Error = 2u,
};

// One structured diagnostic. `stage` names the compile phase that produced it
// ("input", "target", "abi", "dialect", "plan", "codegen", "build",
// "validate", ...) so a rejected shader can be attributed without parsing the
// message text.
struct DxilDiagnostic {
    DxilDiagnosticSeverity severity{DxilDiagnosticSeverity::Error};
    luisa::string stage;
    luisa::string message;
};

// Native phase timings. Only filled when `option.time_trace`/profiling is
// requested (`is_compilation_profiling_enabled`); the fields are separate whole
// phases so a slow compile can be attributed without a profiler.
struct DxilCompileTimings {
    double ast_to_xir_ms{0.0};
    double normalize_ms{0.0};
    double analyze_ms{0.0};
    double emit_ms{0.0};
    double builder_build_ms{0.0};
    double validate_ms{0.0};
};

// Immutable result of one native compile: the validated container plus exactly
// the runtime metadata the DX backend consumes (plan 01 §2.2).
struct DxilResult {
    // Final DXBC container. Empty on any failure.
    luisa::vector<std::byte> dxil_container;
    // The builder-reported 16-byte HASH digest, copied into a fixed-size array
    // so the result stays a plain value.
    std::array<uint8_t, 16u> shader_hash{};
    // Properties in the exact DX runtime order (root-signature/binding input).
    vstd::vector<lc::shader_abi::Property> properties;
    // Parallel to the AST kernel arguments; the read/write barrier source for
    // runtime synchronization.
    vstd::vector<std::pair<luisa::compute::Variable, luisa::compute::Usage>> argument_usages;
    // Deterministic print-registration order.
    vstd::vector<std::pair<vstd::string, luisa::compute::Type const *>> printers;
    // Canonical argument type identity; independent of any source text.
    vstd::MD5 type_md5{};
    uint32_t validation_count{0u};
    luisa::uint3 block_size{0u, 0u, 0u};
    // Shader model the container was emitted for. The default value is an
    // invalid model, which is what an unemitted result must report.
    luisa::dxil::ShaderModel shader_model{};
    luisa::optional<luisa::dxil::WaveSize> wave_size{};
    bool use_buffer_bindless{false};
    bool use_tex2d_bindless{false};
    bool use_tex3d_bindless{false};
    // Persisted codegen-dialect/ABI version of the container.
    uint32_t codegen_abi_version{kDxilCodegenAbiVersion};
    // Target requirements the emitted module really depends on.
    DxilTargetFeatureMask required_target_features{DxilTargetFeatureMask::None};
    luisa::vector<DxilDiagnostic> diagnostics;
    DxilCompileTimings timings{};
    // Optional annotated disassembly, filled only when dumping/disassembly is
    // requested for this compile.
    luisa::string disassembly;
    // Optional cost-model report, filled only when stats_file_path is set.
    luisa::optional<lc::cost::KernelStatsReport> cost_report;

    [[nodiscard]] bool has_errors() const noexcept;
    // A result is successful only when it has no error diagnostic *and* carries
    // a nonempty container.
    [[nodiscard]] bool succeeded() const noexcept {
        return !has_errors() && !dxil_container.empty();
    }
    [[nodiscard]] explicit operator bool() const noexcept { return succeeded(); }

    // Human-readable "stage: severity: message" lines, one per diagnostic.
    [[nodiscard]] luisa::string format_diagnostics() const noexcept;
};

// Translate, legalize and emit an AST kernel: AST -> XIR -> normalized XIR ->
// DXIL. Owns the whole native pipeline, including optional XIR optimization.
[[nodiscard]] DxilResult compile_dxil(luisa::compute::Function kernel,
                                      const luisa::compute::ShaderOption &option,
                                      const DxilTarget &target) noexcept;

// Validate and emit an already DXIL-normalized XIR module. Performs no hidden
// normalization: the input must already be raw CFG with ray-query/autodiff
// construct lowered and pointer/resource calls representable, which is what
// makes exact-XIR tests sensitive to the real handoff contract (plan 01 §2).
[[nodiscard]] DxilResult compile_dxil_xir(luisa::compute::Function kernel,
                                          const luisa::compute::xir::Module *module,
                                          const luisa::compute::ShaderOption &option,
                                          const DxilTarget &target) noexcept;

}// namespace lc::dxil