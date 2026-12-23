// Native XIR -> DXIL shader creation for the DirectX backend (M1c).
//
// This translation unit replaces the legacy HLSL/DXC `LCDevice::create_shader`
// when `LUISA_ENABLE_XIR` is defined. It is the only place that turns a kernel
// into a DirectX shader, and the whole route is:
//
//   AST kernel -> lc::dxil::compile_dxil -> DXIL container
//              -> v8 native artifact (root signature + DXIL + requirements)
//              -> ID3D12RootSignature / ID3D12ComputePipelineState
//
// Nothing here includes an `src/backends/common/hlsl/*` header, refers to
// `lc::hlsl::*`, or touches `IDxc*` / `Device::compiler()`, so a process that
// loads only this backend never loads `dxcompiler.dll` or `dxil.dll`.
#include <DXApi/LCDevice.h>
#include <DXRuntime/Device.h>
#include <Resource/FeatureCheck.h>
#include <Shader/ComputeShader.h>
#include <luisa/core/logging.h>
#include <luisa/core/host_profiler.h>
#include <luisa/core/stl/hash.h>
#include <luisa/core/clock.h>
#include <luisa/vstl/md5.h>
#include "../../common/env_flag.h"
#include "../../common/shader_abi/binding_to_arg.h"
#include <dxil_codegen/entry.h>
#include <dxil_codegen/target.h>
#include "../../common/shader_cost/opcode_cost_table.h"

namespace lc::dx {
namespace {

/// Rounds a device-reported wave lane count down to a valid DXIL wave size
/// (a power of two in `[4, 128]`), falling back to `fallback` when the device
/// reports nothing.
///
/// `DxilTarget::validate()` rejects anything else, so a driver that reports an
/// unusual value (e.g. 0 on a runtime that does not fill the field, or an
/// out-of-range value) must be normalized here instead of aborting later.
[[nodiscard]] uint32_t normalize_wave_lane_count(uint32_t raw, uint32_t fallback) noexcept {
    if (raw == 0u) { return fallback; }
    if (raw < 4u) { return 4u; }
    if (raw > 128u) { return 128u; }
    auto lanes = 4u;
    while ((lanes << 1u) <= raw && lanes < 128u) { lanes <<= 1u; }
    return lanes;
}

/// Snapshot of the device's native compile target.
///
/// The snapshot is a pure value (`DxilTarget` holds no device), which is what lets
/// it be hashed into the artifact key and, later, persisted in an AOT manifest.
[[nodiscard]] lc::dxil::DxilTarget build_dxil_target(Device const &native_device,
                                                     bool use_fallback_rtx) noexcept {
    auto &feature_check = const_cast<Device &>(native_device).feature_check;
    lc::dxil::DxilTarget target{};
    target.min_shader_model = luisa::dxil::ShaderModel::cs(6u, 5u);
    if (feature_check.shader_model_6_9_supported()) {
        target.max_shader_model = luisa::dxil::ShaderModel::cs(6u, 9u);
    } else if (feature_check.shader_model_6_6_supported()) {
        target.max_shader_model = luisa::dxil::ShaderModel::cs(6u, 6u);
    } else {
        target.max_shader_model = luisa::dxil::ShaderModel::cs(6u, 5u);
    }
    // Subgroup/wave operations (M3b): every DirectX 12 device that reports a
    // non-zero maximum wave lane count implements the DXIL wave intrinsics.
    target.enable_wave_ops = feature_check.wave_operation_supported();
    target.wave_lane_count_min = normalize_wave_lane_count(feature_check.wave_lane_count_min(), 32u);
    target.wave_lane_count_max = normalize_wave_lane_count(feature_check.wave_lane_count_max(), 32u);
    if (target.wave_lane_count_min > target.wave_lane_count_max) {
        // A driver that reports reversed bounds is normalized to a fixed wave so
        // the target stays self-consistent instead of being rejected later.
        target.wave_lane_count_max = target.wave_lane_count_min;
    }
    // Wave-size metadata is only meaningful from Shader Model 6.6 on.
    if (native_device.prefers_default_wave32() &&
        target.max_shader_model.at_least(6u, 6u) &&
        target.wave_lane_count_min <= 32u && 32u <= target.wave_lane_count_max) {
        target.default_wave_size = luisa::dxil::WaveSize{.lane_count = 32u};
    }
    // M4d-1: the canonical 32-bit emulation is the only 8-bit register mode whose DXIL
    // container can be produced by the bundled back end. The native SM 6.9 `i8` form is
    // implemented in the codegen (type plan, casts, arithmetic, byte access and the
    // `Native8Bit` feature bit) but the vendored DXC pipeline aborts on an `i8` value
    // before emitting any diagnostic, so `DxilTarget::validate_reason()` rejects
    // `emulate_8bit == false` and this snapshot keeps emulation unconditionally.
    // Measured on the reference device (RTX 4080 SUPER, inbox D3D12 runtime 10.0.26100):
    // `D3D12_FEATURE_SHADER_MODEL` reports `HighestShaderModel == 0x68` (SM 6.8), i.e.
    // SM 6.9 is not even available without an app-local Agility SDK >= 1.619.
    target.emulate_8bit = true;
    // Capabilities that are not wired up yet stay off, so codegen can never emit a
    // module the runtime cannot bind.
    // Bindless descriptor tables (M3a): every global bindless heap is bound
    // from the device's 1M-entry SRV/UAV descriptor heap, so the feature is
    // enabled exactly when the device reports bindless binding support.
    target.enable_bindless = feature_check.bindless_binding_supported();
    // Hardware DXR 1.1 inline ray query (M4c): the emitted DXIL uses
    // `dx.op.allocateRayQuery`/`dx.op.rayQuery_*`, which needs a real DXR 1.1
    // device. The software fallback traversal owns a different instance-buffer
    // ABI and keeps `enable_ray_query` false, so codegen rejects every
    // traversal instead of binding the wrong layout.
    target.enable_ray_query =
      !use_fallback_rtx && feature_check.raytracing_supported();
    // 64-bit atomics (M3b): the SM 6.6 UAV forms are gated on the hardware
    // `Int64ShaderOps` capability, and the thread-group (TGSM) forms additionally
    // on `AtomicInt64OnGroupSharedSupported`.
    target.enable_int64_atomics = feature_check.int64_atomics_supported();
    target.enable_int64_group_shared_atomics =
        feature_check.int64_group_shared_atomics_supported();
    target.enable_ser = false;            // M4
    target.use_fallback_rtx = use_fallback_rtx;
    {
        DXGI_ADAPTER_DESC1 desc{};
        luisa::string adapter_name;
        if (native_device.adapter != nullptr &&
            SUCCEEDED(native_device.adapter->GetDesc1(&desc))) {
            for (auto c : desc.Description) {
                if (c == 0) { break; }
                adapter_name.push_back(c < 128 ? static_cast<char>(c) : '?');
            }
            target.profile = lc::cost::profile_from_pci_vendor_device(
                static_cast<uint32_t>(desc.VendorId),
                static_cast<uint32_t>(desc.DeviceId),
                adapter_name);
        }
    }
    return target;
}

/// Native cache identity of one compile.
///
/// Only inputs that change the emitted module participate: the kernel's own hash,
/// its launch/allowed-warp configuration, the target policy snapshot and the
/// resolved option policy. There is deliberately no HLSL text hash, no DXC version
/// and no include-file hash, so the key is stable across machines and across a
/// host/AOT split.
[[nodiscard]] vstd::MD5 compute_dx_xir_cache_md5(Function kernel,
                                                 const ShaderOption &option,
                                                 lc::dxil::DxilTarget const &target) noexcept {
    using namespace std::string_view_literals;
    auto opt_level = lc::dxil::resolve_dxil_opt_level(option.enable_driver_optimization);
    auto block_size = kernel.block_size();
    uint64_t data[] = {
        luisa::hash_value("luisa-dx-xir-dxil-cache-v1"sv),
        luisa::hash_value(static_cast<uint64_t>(lc::dxil::kDxilCodegenAbiVersion)),
        kernel.hash(),
        static_cast<uint64_t>(block_size.x) |
            (static_cast<uint64_t>(block_size.y) << 21u) |
            (static_cast<uint64_t>(block_size.z) << 42u),
        static_cast<uint64_t>(kernel.allowed_warp_size().value_or(0u)),
        target.compute_cache_policy_hash(option, opt_level),
        static_cast<uint64_t>(option.enable_fast_math),
        static_cast<uint64_t>(option.enable_debug_info),
        static_cast<uint64_t>(option.enable_driver_optimization),
        static_cast<uint64_t>(opt_level),
        static_cast<uint64_t>(lc::dxil::is_xir_optimization_disabled()),
    };
    return vstd::MD5{vstd::span<const uint8_t>{
        reinterpret_cast<const uint8_t *>(data), sizeof(data)}};
}

}// namespace

// Exposed to the native internal-builtin producer (`Shader/BuiltinKernel.cpp`) so
// a builtin is compiled for exactly the same target snapshot as user compute.
namespace detail {
lc::dxil::DxilTarget native_dxil_target(Device *device) noexcept {
    // The runtime `Device` only carries the configured extension; the fallback
    // decision itself lives on `LCDevice`, and an internal builtin never touches
    // ray tracing, so the configured intent is the exact input it needs.
    auto use_fallback_rtx = device->device_settings != nullptr &&
                            device->device_settings->use_fallback_rtx();
    return build_dxil_target(*device, use_fallback_rtx);
}
}// namespace detail

ShaderCreationInfo LCDevice::create_shader(const ShaderOption &option, Function kernel) noexcept {
    auto _hp = luisa::host_profiler::zone("luisa.dx.create_shader");
    // CUDA-only launch attributes (cluster dimensions, portable cluster size
    // mode, shared-memory mode, dynamic shared memory) have no DirectX lowering;
    // fail closed with the attribute name instead of silently dropping them.
    if (auto attribute = cuda_only_shader_option_attribute(option)) {
        LUISA_ERROR_WITH_LOCATION(
            "ShaderOption::{} is CUDA-only and is not supported on the DirectX backend.",
            attribute);
    }
    // `native_include` is HLSL source injection: it has no meaning on a route that
    // never emits source text, and silently ignoring it would change the shader's
    // semantics. Reject it explicitly.
    if (!option.native_include.empty()) {
        LUISA_ERROR("ShaderOption::native_include is not supported in the native "
                    "XIR-to-DXIL profile.");
    }
    // M4b: an autodiff kernel is lowered natively in XIR by the DXIL compiler
    // (`normalize_ast_to_dxil_xir`); it never re-enters the AST/HLSL path and
    // therefore needs no special case here.
    auto target = build_dxil_target(native_device, use_fallback_rtx());
    // A kernel-declared warp size wins over the device default, but only when the
    // device can actually run it: an out-of-range value would make the target
    // snapshot invalid, so it is dropped (codegen then falls back to the default).
    if (auto allowed = kernel.allowed_warp_size()) {
        if (*allowed >= target.wave_lane_count_min && *allowed <= target.wave_lane_count_max &&
            (*allowed >= 4u && *allowed <= 128u) && ((*allowed & (*allowed - 1u)) == 0u)) {
            target.default_wave_size = luisa::dxil::WaveSize{.lane_count = *allowed};
        }
    }
    if (!target.validate()) {
        LUISA_ERROR("DirectX native XIR-to-DXIL target snapshot is invalid: {}",
                    target.validate_reason());
    }
    const auto shader_label = !option.name.empty() ? luisa::string{option.name} :
                                                     (!kernel.name().empty() ? luisa::string{kernel.name()} :
                                                                               luisa::format("kernel_{:016x}", kernel.hash()));
    auto cache_md5 = compute_dx_xir_cache_md5(kernel, option, target);
    ShaderCreationInfo info;
    if (option.compile_only) {
        LUISA_ASSERT(!option.name.empty(),
                     "AOT compilation (ShaderOption::compile_only) requires a non-empty "
                     "ShaderOption::name, which is the artifact file name.");
        // AOT: compile, then persist the v8 native artifact. No device object is
        // created, so this works in a headless process with no GPU and no DXC.
        auto compile_clock = Clock{};
        auto result = [&] {
            auto _hp_dxil = luisa::host_profiler::zone("luisa.dx.dxil_compile");
            return lc::dxil::compile_dxil(kernel, option, target);
        }();
        if (result.succeeded()) {
            ComputeShader::record_native_dxil_manifest(
                kernel, result, shader_label, option.name, kernel.block_size(),
                option.stats_file_path, compile_clock.toc());
        }
        bool ok = ComputeShader::save_native_dxil(
            native_device.file_io,
            native_device.profiler,
            kernel,
            result,
            cache_md5,
            option.name);
        info.invalidate();
        info.block_size = kernel.block_size();
        info.compile_ok = ok;
        if (!ok) {
            LUISA_WARNING("Native XIR-to-DXIL AOT compile failed for shader '{}'; "
                          "no artifact was written.",
                          option.name);
        }
        return info;
    }
    // JIT / cached / named bytecode.
    vstd::string_view file_name;
    vstd::string str_cache;
    CacheType cache_type = CacheType::Cache;
    if (option.enable_cache) {
        if (option.name.empty()) {
            // Content-addressed cache entry: the key is the native cache identity,
            // so two identical kernels (even in different processes) share a file.
            str_cache << cache_md5.to_string(false) << ".dxil"sv;
            file_name = str_cache;
            cache_type = CacheType::Cache;
        } else {
            // A named shader is user-visible bytecode, which is exactly what the
            // AOT path writes and what `device.load_shader` reads back.
            file_name = option.name;
            cache_type = CacheType::ByteCode;
        }
    }
    auto res = [&] {
        auto _hp_native = luisa::host_profiler::zone("luisa.dx.shader_native_dxil");
        return ComputeShader::compile_native_dxil(
            native_device.file_io,
            native_device.profiler,
            &native_device,
            kernel,
            [&]() {
                auto _hp_dxil = luisa::host_profiler::zone("luisa.dx.dxil_compile");
                return lc::dxil::compile_dxil(kernel, option, target);
            },
            cache_md5,
            lc::shader_abi::binding_to_arg(kernel.bound_arguments()),
            kernel.block_size(),
            file_name,
            cache_type,
            !option.stats_file_path.empty(),
            option.stats_file_path,
            shader_label);
    }();
    info.block_size = kernel.block_size();
    info.handle = reinterpret_cast<uint64>(res);
    info.native_handle = res->pso();
    return info;
}

ShaderCreationInfo LCDevice::load_shader(
    vstd::string_view file_name,
    vstd::span<Type const *const> types) noexcept {
        auto _hp = luisa::host_profiler::zone("luisa.dx.load_shader");
    // Reads back a v8 native artifact written by the AOT path. The artifact is
    // validated against this device's shader model and feature mask, so a file
    // built for a different target is reported as invalid instead of being handed
    // to the driver.
    auto res = ComputeShader::load_preset_compute(
        native_device.file_io,
        native_device.profiler,
        &native_device,
        types,
        file_name);
    ShaderCreationInfo info;
    if (res != nullptr) {
        info.handle = reinterpret_cast<uint64>(res);
        info.native_handle = res->pso();
        info.block_size = res->block_size();
    } else {
        info.invalidate();
        info.block_size = uint3(0);
    }
    return info;
}

}// namespace lc::dx
