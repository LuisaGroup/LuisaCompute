#include "target.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

#include <luisa/core/logging.h>
#include <luisa/core/platform.h>

#include "resource_plan.h"// `is_debug_oob_check_enabled`

namespace lc::dxil {
namespace {

// Boolean environment convention shared by the backends: enabled only for a
// truthy value, disabled when unset or set to anything else.
[[nodiscard]] bool env_flag(char const *name) noexcept {
    auto value = luisa::get_environment_variable(name);
    if (!value.has_value()) { return false; }
    auto flag = luisa::string_view{*value};
    return flag == "1" || flag == "true" || flag == "TRUE" ||
           flag == "on" || flag == "ON";
}

// Strict decimal environment integer: anything that is not a plain (checked)
// unsigned value is reported as "unset" so the documented default applies
// instead of a partially parsed number.
[[nodiscard]] luisa::optional<uint32_t> env_u32(char const *name) noexcept {
    auto value = luisa::get_environment_variable(name);
    if (!value.has_value()) { return luisa::nullopt; }
    auto text = luisa::string_view{*value};
    if (text.empty()) { return luisa::nullopt; }
    uint32_t result = 0u;
    for (auto c : text) {
        if (c < '0' || c > '9') { return luisa::nullopt; }
        auto digit = static_cast<uint32_t>(c - '0');
        if (result > (0xffffffffu - digit) / 10u) { return luisa::nullopt; }
        result = result * 10u + digit;
    }
    return result;
}

// FNV-1a over explicit little-endian byte encodings. The native cache identity
// hashes canonical fields (never struct padding), so JIT and AOT agree across
// compilers, platforms and container layouts (plan 05 §6.3/§7).
constexpr uint64_t kHashOffsetBasis = 1469598103934665603ull;
constexpr uint64_t kHashPrime = 1099511628211ull;

void hash_bytes(uint64_t &state, void const *data, size_t size) noexcept {
    auto bytes = static_cast<uint8_t const *>(data);
    for (size_t i = 0u; i < size; ++i) {
        state ^= static_cast<uint64_t>(bytes[i]);
        state *= kHashPrime;
    }
}

void hash_u8(uint64_t &state, uint8_t value) noexcept {
    hash_bytes(state, &value, sizeof(value));
}

void hash_u32(uint64_t &state, uint32_t value) noexcept {
    std::array<uint8_t, 4u> bytes{};
    for (auto i = 0u; i < bytes.size(); ++i) {
        bytes[i] = static_cast<uint8_t>((value >> (8u * i)) & 0xffu);
    }
    hash_bytes(state, bytes.data(), bytes.size());
}

void hash_u64(uint64_t &state, uint64_t value) noexcept {
    std::array<uint8_t, 8u> bytes{};
    for (auto i = 0u; i < bytes.size(); ++i) {
        bytes[i] = static_cast<uint8_t>((value >> (8u * i)) & 0xffu);
    }
    hash_bytes(state, bytes.data(), bytes.size());
}

void hash_bool(uint64_t &state, bool value) noexcept {
    hash_u8(state, value ? 1u : 0u);
}

void hash_shader_model(uint64_t &state, luisa::dxil::ShaderModel model) noexcept {
    hash_u32(state, static_cast<uint32_t>(model.kind));
    hash_u32(state, model.major);
    hash_u32(state, model.minor);
}

// Available-target facts (not kernel requirements): the bits this snapshot can
// actually provide. Recorded in the native cache identity so a device policy
// change cannot silently reuse an artifact compiled for another feature set.
[[nodiscard]] DxilTargetFeatureMask target_feature_bits(const DxilTarget &target) noexcept {
    auto bits = DxilTargetFeatureMask::None;
    if (target.max_shader_model.at_least(6u, 2u)) {
        bits |= DxilTargetFeatureMask::Native16Bit;
    }
    if (target.enable_int64_atomics || target.enable_int64_group_shared_atomics) {
        bits |= DxilTargetFeatureMask::Int64Atomics;
    }
    if (target.enable_wave_ops) {
        bits |= DxilTargetFeatureMask::WaveOps;
        if (target.max_shader_model.at_least(6u, 5u)) {
            bits |= DxilTargetFeatureMask::WaveMatch |
                    DxilTargetFeatureMask::WaveMultiPrefix;
        }
        if (target.max_shader_model.at_least(6u, 7u)) {
            bits |= DxilTargetFeatureMask::QuadVote;
        }
        if (target.max_shader_model.at_least(6u, 8u)) {
            bits |= DxilTargetFeatureMask::WaveSizeRangeSM68;
        }
        if (target.max_shader_model.at_least(6u, 10u)) {
            bits |= DxilTargetFeatureMask::GroupWaveId;
        }
    }
    if (target.default_wave_size.has_value() && target.max_shader_model.at_least(6u, 6u)) {
        bits |= DxilTargetFeatureMask::WaveSizeControl;
    }
    if (target.enable_bindless) {
        bits |= DxilTargetFeatureMask::Bindless;
    }
    if (target.enable_ray_query) {
        bits |= DxilTargetFeatureMask::InlineRayQuery;
    }
    if (target.enable_ser) {
        bits |= DxilTargetFeatureMask::ShaderExecutionReorder;
    }
    if (!target.emulate_8bit) {
        bits |= DxilTargetFeatureMask::Native8Bit;
    }
    return bits;
}

[[nodiscard]] bool is_valid_compute_shader_model(luisa::dxil::ShaderModel model) noexcept {
    return model.is_valid() && model.is_compute() && model.at_least(6u, 0u);
}

}// namespace

luisa::string_view DxilTarget::validate_reason() const noexcept {
    if (!is_valid_compute_shader_model(max_shader_model)) {
        return "max_shader_model must be a valid compute shader model >= cs_6_0";
    }
    if (!is_valid_compute_shader_model(min_shader_model)) {
        return "min_shader_model must be a valid compute shader model >= cs_6_0";
    }
    if (min_shader_model > max_shader_model) {
        return "min_shader_model must not exceed max_shader_model";
    }
    if (policy_version != kDxilCodegenAbiVersion) {
        return "policy_version does not identify the supported native DXIL codegen ABI";
    }
    // Only validator 1.x exists, and the builder re-verifies the pair when it
    // emits the module metadata; the minor version is propagated as given.
    if (validator_major != 1u) {
        return "validator_major must be 1 (the only DXIL validator major version)";
    }
    if (enable_wave_ops || wave_lane_count_min != 0u || wave_lane_count_max != 0u) {
        if (!luisa::dxil::WaveSize::is_valid_lane_count(wave_lane_count_min)) {
            return "wave_lane_count_min must be a power of two in [4, 128]";
        }
        if (!luisa::dxil::WaveSize::is_valid_lane_count(wave_lane_count_max)) {
            return "wave_lane_count_max must be a power of two in [4, 128]";
        }
        if (wave_lane_count_min > wave_lane_count_max) {
            return "wave_lane_count_min must not exceed wave_lane_count_max";
        }
    }
    if (default_wave_size.has_value()) {
        auto wave_size = *default_wave_size;
        if (!wave_size.is_valid()) {
            return "default_wave_size is not a valid DXIL wave size";
        }
        if (!enable_wave_ops) {
            return "default_wave_size requires wave operations to be enabled";
        }
        if (wave_size.lane_count != 0u) {
            if (wave_size.lane_count < wave_lane_count_min ||
                wave_size.lane_count > wave_lane_count_max) {
                return "default_wave_size must be inside [wave_lane_count_min, wave_lane_count_max]";
            }
        } else {
            auto max_lanes = wave_size.max_lanes == 0u ? wave_size.min_lanes : wave_size.max_lanes;
            if (wave_size.min_lanes < wave_lane_count_min ||
                max_lanes > wave_lane_count_max) {
                return "the default_wave_size range must be inside [wave_lane_count_min, wave_lane_count_max]";
            }
            if (wave_size.max_lanes > wave_size.min_lanes &&
                !max_shader_model.at_least(6u, 8u)) {
                return "a ranged default_wave_size requires a shader model >= 6.8";
            }
        }
        if (!max_shader_model.at_least(6u, 6u)) {
            return "default_wave_size requires a shader model >= 6.6";
        }
    }
    // Mandatory feature/model pairs. A feature the selected shader model cannot
    // provide is an input-policy rejection, never a silently different layout.
    if (enable_ray_query && !max_shader_model.at_least(6u, 5u)) {
        return "enable_ray_query requires a shader model >= 6.5";
    }
    if (enable_int64_atomics && !max_shader_model.at_least(6u, 6u)) {
        return "enable_int64_atomics requires a shader model >= 6.6";
    }
    if (enable_int64_group_shared_atomics) {
        if (!max_shader_model.at_least(6u, 6u)) {
            return "enable_int64_group_shared_atomics requires a shader model >= 6.6";
        }
        if (!enable_int64_atomics) {
            return "enable_int64_group_shared_atomics requires enable_int64_atomics";
        }
    }
    if (enable_ser && !max_shader_model.at_least(6u, 9u)) {
        return "enable_ser requires a shader model >= 6.9";
    }
    if (!emulate_8bit && !max_shader_model.at_least(6u, 9u)) {
        return "native 8-bit types require a shader model >= 6.9 (emulate_8bit must stay set)";
    }
    if (!emulate_8bit) {
        // M4d-1: the SM 6.9 native `i8` register form is implemented (type plan, casts,
        // arithmetic, byte access, `Native8Bit` recording), but the *bundled* DXIL
        // container pipeline aborts on an `i8` value before it produces any diagnostic
        // (`DxilModule`/legalization of the vendored DXC), so selecting it would turn a
        // compile into a process abort. It therefore fails closed here, with the exact
        // reason, instead of crashing: keep `emulate_8bit` set (the canonical 32-bit
        // register form) until the bundled back end supports DXIL 1.9 `i8` values.
        return "native 8-bit DXIL 1.9 `i8` values abort the bundled DXC container "
               "pipeline; keep emulate_8bit set (the canonical 32-bit register form)";
    }
    // Bindless is deliberately *not* a shader-model gate here: whether the
    // physical plan uses SM 6.6+ descriptor heaps or legacy handle arrays is a
    // register-form decision, and both forms are valid on their model.
    return {};
}

uint64_t DxilTarget::compute_cache_policy_hash(
    const luisa::compute::ShaderOption &option,
    luisa::dxil::OptLevel opt_level) const noexcept {
    uint64_t state = kHashOffsetBasis;
    hash_u32(state, kDxilCodegenAbiVersion);
    hash_u32(state, policy_version);
    // Invalidate pre-RPO bytecode without changing the shader binding ABI.
    constexpr uint32_t block_layout_revision = 1u;
    hash_u32(state, block_layout_revision);
    hash_shader_model(state, max_shader_model);
    hash_shader_model(state, min_shader_model);
    hash_u32(state, validator_major);
    hash_u32(state, validator_minor);
    hash_u64(state, static_cast<uint64_t>(target_feature_bits(*this)));
    hash_u32(state, wave_lane_count_min);
    hash_u32(state, wave_lane_count_max);
    hash_bool(state, default_wave_size.has_value());
    if (default_wave_size.has_value()) {
        auto wave_size = *default_wave_size;
        hash_u32(state, wave_size.lane_count);
        hash_u32(state, wave_size.min_lanes);
        hash_u32(state, wave_size.max_lanes);
        hash_u32(state, wave_size.preferred_lanes);
    }
    hash_bool(state, emulate_8bit);
    hash_bool(state, use_fallback_rtx);
    // Resolved native policy, not the environment text itself: the identity must
    // describe the module that is really emitted.
    hash_u32(state, static_cast<uint32_t>(opt_level));
    hash_bool(state, is_xir_optimization_disabled());
    // Compile options that change the emitted module.
    hash_bool(state, option.enable_fast_math);
    hash_bool(state, option.enable_debug_info);
    hash_bool(state, option.enable_scalarizer);
    hash_bool(state, option.enable_ray_query_pipeline);
    hash_bool(state, option.force_ray_query_pipeline);
    hash_bool(state, option.assume_no_packed_textures);
    hash_bool(state, option.enable_driver_optimization);
    hash_u32(state, option.max_registers);
    // M4a: whether the debug out-of-range guards are emitted is a *build* fact
    // (`NDEBUG`) as well as an option fact, so it must be part of the cache identity:
    // a Debug and a Release build of the same host may otherwise share a cached
    // `.dxil` artifact that contains - or lacks - the guards.
    hash_bool(state, is_debug_oob_check_enabled(option));
    // Native optimization policy selected from the environment. Hashing the
    // *resolved* values (not the variable text) keeps a cached container from
    // outliving the policy it was produced under: flipping either switch changes
    // the identity, so the next compile misses the cache instead of reusing an
    // artifact that was built with a different pipeline.
    hash_u64(state, static_cast<uint64_t>(resolve_dxil_large_shader_threshold()));
    hash_bool(state, is_dxil_res_may_alias_forced());
    return state;
}

luisa::dxil::OptLevel resolve_dxil_opt_level(bool enable_optimization) noexcept {
    if (!enable_optimization) { return luisa::dxil::OptLevel::O0; }
    auto level = env_u32("LUISA_DXIL_OPT_LEVEL");
    if (!level.has_value()) { return luisa::dxil::OptLevel::O3; }
    switch (*level) {
        case 0u: return luisa::dxil::OptLevel::O0;
        case 1u: return luisa::dxil::OptLevel::O1;
        case 2u: return luisa::dxil::OptLevel::O2;
        case 3u: return luisa::dxil::OptLevel::O3;
        default: break;
    }
    LUISA_WARNING_WITH_LOCATION(
        "LUISA_DXIL_OPT_LEVEL={} is outside [0, 3]; using the default O3.",
        *level);
    return luisa::dxil::OptLevel::O3;
}

bool is_xir_optimization_disabled() noexcept {
    return env_flag("LUISA_XIR_DISABLE_OPTIMIZATION");
}

bool is_source_dump_enabled() noexcept {
    return env_flag("LUISA_DUMP_SOURCE");
}

bool is_dxil_dump_enabled() noexcept {
    return env_flag("LUISA_DUMP_DXIL");
}

bool is_native_xir_dxil_required() noexcept {
    return env_flag("LUISA_DX_REQUIRE_NATIVE_XIR_DXIL");
}

bool is_compilation_profiling_enabled() noexcept {
    return env_flag("LUISA_DX_PROFILE_COMPILATION");
}

size_t resolve_dxil_large_shader_threshold() noexcept {
    // An explicit opt-out removes the megakernel fast path entirely: the
    // threshold becomes unreachable, so every shader keeps the full pipeline.
    if (env_flag("LUISA_DX_DISABLE_FAST_OPT")) { return std::numeric_limits<size_t>::max(); }
    if (auto threshold = env_u32("LUISA_DX_FAST_OPT_THRESHOLD")) {
        return static_cast<size_t>(*threshold);
    }
    // Default XIR instruction count of a megakernel (whole module). Below it the
    // builder's generic unrollers and the 5-iteration fixed point are affordable;
    // above it they are the dominant cost of the compile.
    return size_t{4096u};
}

bool is_dxil_res_may_alias_forced() noexcept {
    return env_flag("LUISA_DXIL_RES_MAY_ALIAS");
}

}// namespace lc::dxil