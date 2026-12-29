#pragma once

#include <cstddef>
#include <cstdint>
#include <dxil_builder/dxil_builder.h>

#include <luisa/core/basic_types.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/string.h>
#include <luisa/runtime/rhi/resource.h>
#include "../../shader_cost/shader_cost_types.h"

// Native XIR -> DXIL target contract.
//
// `DxilTarget` is a pure value snapshot: it never holds a D3D12 device, a DXGI
// adapter or any other native object, so host tests can construct an explicit
// target and run the whole compile pipeline without a device (plan 01 §2.1).
// The type belongs to the compiler namespace `lc::dxil`; the low-level builder
// facade is always spelled as `luisa::dxil::*`.
namespace lc::dxil {

// Version of the native codegen dialect/ABI this module implements. It is
// persisted in every produced artifact and participates in the native cache
// identity, so a plan/target built for another codegen contract is rejected
// instead of being reinterpreted (plans 05 §6.1 and 05 §7).
constexpr uint32_t kDxilCodegenAbiVersion = 4u;

// Target capabilities a kernel may require from the selected device. This is a
// *requirement* mask: codegen only sets a bit that the emitted DXIL really
// depends on, and the runtime reconciles the mask against its own feature check
// before creating a root signature/PSO. It is deliberately independent of
// D3D12 feature-enum spelling so planner tests need no device.
enum class DxilTargetFeatureMask : uint64_t {
    None = 0ull,
    Native16Bit = 1ull << 0ull,
    Int64Atomics = 1ull << 1ull,
    WaveOps = 1ull << 2ull,
    WaveSizeControl = 1ull << 3ull,
    Bindless = 1ull << 4ull,
    InlineRayQuery = 1ull << 5ull,
    ShaderExecutionReorder = 1ull << 6ull,
    Native8Bit = 1ull << 7ull,
    Float64 = 1ull << 8ull,
    CooperativeVector = 1ull << 9ull,
    Dot2AddHalf = 1ull << 10ull,
    Dot4AddPacked = 1ull << 11ull,
    // SM 6.5+ wave collectives (`dx.op.waveMatch` / `dx.op.waveMultiPrefix*`).
    WaveMatch = 1ull << 12ull,
    WaveMultiPrefix = 1ull << 13ull,
    // SM 6.7+ quad-wide vote (`dx.op.quadVote`).
    QuadVote = 1ull << 14ull,
    // SM 6.10+ group-relative wave index (`dx.op.getGroupWaveIndex`).
    GroupWaveId = 1ull << 15ull,
    // SM 6.8+ ranged `WaveSize(min, max, preferred)` metadata (tag 23).
    WaveSizeRangeSM68 = 1ull << 16ull,
};

[[nodiscard]] constexpr DxilTargetFeatureMask operator|(DxilTargetFeatureMask lhs,
                                                        DxilTargetFeatureMask rhs) noexcept {
    return static_cast<DxilTargetFeatureMask>(
        static_cast<uint64_t>(lhs) | static_cast<uint64_t>(rhs));
}

[[nodiscard]] constexpr DxilTargetFeatureMask operator&(DxilTargetFeatureMask lhs,
                                                        DxilTargetFeatureMask rhs) noexcept {
    return static_cast<DxilTargetFeatureMask>(
        static_cast<uint64_t>(lhs) & static_cast<uint64_t>(rhs));
}

constexpr DxilTargetFeatureMask &operator|=(DxilTargetFeatureMask &lhs,
                                            DxilTargetFeatureMask rhs) noexcept {
    return lhs = lhs | rhs;
}

// True when every bit of `flag` is set in `value`. `has_feature(value, None)` is
// false by construction (no bit requested), which keeps "no requirement" from
// ever being reported as a satisfied requirement.
[[nodiscard]] constexpr bool has_feature(DxilTargetFeatureMask value,
                                        DxilTargetFeatureMask flag) noexcept {
    auto bits = static_cast<uint64_t>(flag);
    return bits != 0ull && (static_cast<uint64_t>(value) & bits) == bits;
}

// The immutable target facts of one native compile. Every field is a plain
// value that can be copied into a cache key or an AOT manifest; nothing here
// points at a device, so a snapshot can outlive the device that produced it.
struct DxilTarget {
    // Selected (highest available) and lowest accepted compute shader model.
    // Codegen may select any model in [min_shader_model, max_shader_model].
    luisa::dxil::ShaderModel max_shader_model{luisa::dxil::ShaderModel::cs(6u, 5u)};
    luisa::dxil::ShaderModel min_shader_model{luisa::dxil::ShaderModel::cs(6u, 5u)};
    // Bindless descriptor heaps/arrays are available on the device.
    bool enable_bindless{true};
    // Hardware inline ray query (DXR 1.1 `RayQuery`) is available.
    bool enable_ray_query{false};
    // Subgroup/wave operations are available and enabled.
    bool enable_wave_ops{true};
    // Wave lane-count bounds reported by the device. A required wave size must
    // stay inside this interval; both bounds are valid wave sizes.
    uint32_t wave_lane_count_min{32u};
    uint32_t wave_lane_count_max{32u};
    // Kernel-preferred wave size, when the device exposes wave-size control.
    luisa::optional<luisa::dxil::WaveSize> default_wave_size{};
    // Pre-SM-6.9 8-bit storage needs emulation (no native 8-bit types).
    bool emulate_8bit{true};
    // Software fallback traversal. Its ABI differs from hardware ray query, so
    // kernels that need ray tracing are rejected early instead of silently
    // selecting a different layout (plan 01 §2.1, plan 08 §5).
    bool use_fallback_rtx{false};
    // 64-bit integer atomics are available on the device.
    bool enable_int64_atomics{false};
    // 64-bit integer atomics on thread-group (TGSM) memory are available. Implies
    // `enable_int64_atomics`; a device that only supports 64-bit atomics on UAVs
    // must reject a group-shared form instead of emitting it.
    bool enable_int64_group_shared_atomics{false};
    // Shader execution reordering is available (SM 6.9+).
    bool enable_ser{false};
    // DXIL validator version used for the final validation of every container.
    uint32_t validator_major{1u};
    uint32_t validator_minor{7u};
    // Version of the codegen policy this snapshot was built for.
    uint32_t policy_version{kDxilCodegenAbiVersion};
    // Cost-model architecture profile derived from the adapter (not hashed
    // into the emitted DXIL cache identity; reporting metadata only).
    lc::cost::TargetArchProfile profile{lc::cost::TargetArchProfile::GenericGPU};

    // True when the snapshot is internally consistent: a valid compute shader
    // model >= cs_6_0, an ordered model interval, valid wave lane bounds, a
    // valid optional wave size, and no feature that the selected shader model
    // cannot provide. Fails closed for anything the emitted DXIL could not rely
    // on, so `validate() == false` is always an input-policy rejection.
    [[nodiscard]] bool validate() const noexcept { return validate_reason().empty(); }

    // The first violated rule, or an empty view when `validate()` holds. Kept
    // separate so the compiler can attach the exact reason to its diagnostic
    // instead of a generic "invalid target" message.
    [[nodiscard]] luisa::string_view validate_reason() const noexcept;

    // Canonical native cache-policy hash of this snapshot plus the compile
    // options that change the emitted module (plan 05 §7).
    //
    // `opt_level` must be the already resolved builder optimization level
    // (`resolve_dxil_opt_level`), because the environment-selected level is part
    // of the native identity: hashing the *resolved* policy keeps JIT and AOT in
    // agreement while never hashing HLSL text, DXC versions or include files.
    [[nodiscard]] uint64_t compute_cache_policy_hash(
        const luisa::compute::ShaderOption &option,
        luisa::dxil::OptLevel opt_level) const noexcept;
};

// ---------------------------------------------------------------------------
// Native-only environment policy (plan 05 §7)
//
// These readers only ever select native behavior. There is no variable that
// re-enables HLSL/DXC or skips final DXIL validation.
// ---------------------------------------------------------------------------

// Builder optimization level: `LUISA_DXIL_OPT_LEVEL=0..3`. Disabled
// optimization forces O0; an unset/out-of-range value selects O3.
[[nodiscard]] luisa::dxil::OptLevel resolve_dxil_opt_level(bool enable_optimization) noexcept;

// `LUISA_XIR_DISABLE_OPTIMIZATION=1` disables optional XIR optimization only;
// generic verification, legalization, dialect checks and final DXIL validation
// still run.
[[nodiscard]] bool is_xir_optimization_disabled() noexcept;

// `LUISA_DUMP_SOURCE=1` dumps normalized XIR and annotated DXIL/disassembly and
// forces fresh native codegen. It never generates HLSL.
[[nodiscard]] bool is_source_dump_enabled() noexcept;

// `LUISA_DUMP_DXIL=1` writes the final native DXIL container beside its
// disassembly.
[[nodiscard]] bool is_dxil_dump_enabled() noexcept;

// `LUISA_DX_REQUIRE_NATIVE_XIR_DXIL=1` is an additional test assertion that
// every produced artifact came from the native path. Behavior is native even
// when the variable is unset.
[[nodiscard]] bool is_native_xir_dxil_required() noexcept;

// `LUISA_DX_PROFILE_COMPILATION=1` fills `DxilResult::timings` with native
// phase, validation, cache and PSO timings.
[[nodiscard]] bool is_compilation_profiling_enabled() noexcept;

// Instruction-count threshold above which a shader is a megakernel: from
// `OptLevel::O2` on, such a shader disables generic loop unrolling and caps the
// aggressive fixed-point budget, so a large dispatch does not turn a bounded
// compile into an unbounded one.
//
// `LUISA_DX_DISABLE_FAST_OPT=1` removes the fast path (the threshold becomes
// unreachable, i.e. every shader is compiled with the full pipeline);
// `LUISA_DX_FAST_OPT_THRESHOLD=<n>` overrides the instruction count. Both are
// part of the native cache identity (see `compute_cache_policy_hash`), so
// changing either one invalidates previously cached containers cleanly.
[[nodiscard]] size_t resolve_dxil_large_shader_threshold() noexcept;

// `LUISA_DXIL_RES_MAY_ALIAS=1` forces the conservative aliasing model on every
// kernel. Without it the plan only reports aliasing when the kernel itself
// demands it (a volatile access or a printer UAV), matching DXC's
// `-default-linkage`/`ResMayAlias=false` default so the O2+ hoisting passes stay
// enabled.
[[nodiscard]] bool is_dxil_res_may_alias_forced() noexcept;

}// namespace lc::dxil