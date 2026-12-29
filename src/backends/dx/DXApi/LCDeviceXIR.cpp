// Native XIR -> DXIL shader creation for the DirectX backend (M1c).
//
// This translation unit replaces the legacy HLSL/DXC `LCDevice::create_shader`
// when `LUISA_ENABLE_XIR` is defined. It is the only place that turns a kernel
// into a DirectX shader, and the whole route is:
//
//   AST kernel -> lc::dxil::compile_dxil -> DXIL container
//              -> v9 native artifact (root signature + DXIL + requirements,
//                 including the emitted wave-size contract)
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

  /// Snapshot of the device's native compile target.
///
/// The snapshot is a pure value (`DxilTarget` holds no device), which is what lets
/// it be hashed into the artifact key and, later, persisted in an AOT manifest.
[[nodiscard]] lc::dxil::DxilTarget build_dxil_target(Device const &native_device,
                                                     bool use_fallback_rtx) noexcept {
    auto &feature_check = const_cast<Device &>(native_device).feature_check;
    lc::dxil::DxilTarget target{};
    target.min_shader_model = luisa::dxil::ShaderModel::cs(6u, 5u);
    // Preserve the exact probed model instead of rounding 6.7/6.8 down to 6.6
    // (or overstating 6.0..6.4 as 6.5): a sub-6.5 device is rejected by target
    // validation, while SM 6.7/6.8 targets keep every capability they report.
    auto highest_sm = static_cast<uint32_t>(feature_check.highest_shader_model());
    if (highest_sm < 0x60u || (highest_sm >> 4u) > 6u) {
        highest_sm = 0x60u;
    }
    target.max_shader_model =
        luisa::dxil::ShaderModel::cs(6u, highest_sm & 0x0fu);
      // Subgroup/wave operations (M3b): the D3D12 capability bit and a non-zero
      // maximum lane count are both required.
      auto wave_bounds = dx_subgroup_detail::query_wave_bounds(feature_check);
      target.enable_wave_ops = wave_bounds.supported;
      if (target.enable_wave_ops) {
          target.wave_lane_count_min = wave_bounds.min_lanes;
          target.wave_lane_count_max = wave_bounds.max_lanes;
      } else {
          // No wave intrinsics: represent the lane interval as empty (0, 0)
          // rather than silently fabricating a fixed 32-lane wave.
          target.wave_lane_count_min = 0u;
          target.wave_lane_count_max = 0u;
      }
    // Wave-size metadata is only meaningful from Shader Model 6.6 on.
    if (target.enable_wave_ops &&
        native_device.prefers_default_wave32() &&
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
      // Resolve the kernel's subgroup contract against the device snapshot. A
      // required single size becomes a `WaveSize(N)` record (SM 6.6+), a
      // required range becomes a ranged `WaveSize(min, max, preferred)` record
      // (SM 6.8+), and a hint falls back to the device default with a warning
      // when the device cannot honor it.
      {
          auto config = kernel.subgroup_config();
          auto block_size = kernel.block_size();
          auto block_threads = static_cast<uint64_t>(block_size.x) *
                               static_cast<uint64_t>(block_size.y) *
                               static_cast<uint64_t>(block_size.z);
          auto requested_single_lanes = [&config]() noexcept -> uint32_t {
              if (auto single = config.single_lane_count(); single != 0u) {
                  return single;
              }
              if (config.min_lanes != 0u) { return config.min_lanes; }
              if (config.max_lanes != 0u) { return config.max_lanes; }
              return config.preferred_lanes;
          };
          auto wave_ops = target.enable_wave_ops;
          auto bounds_min = target.wave_lane_count_min;
          auto bounds_max = target.wave_lane_count_max;
          auto sm66 = target.max_shader_model.at_least(6u, 6u);
          auto sm68 = target.max_shader_model.at_least(6u, 8u);
          auto sm_text = static_cast<uint32_t>(target.max_shader_model.minor);
          if (config.mode == SubgroupSizeMode::Required) {
              if (config.is_range()) {
                  auto min_lanes = static_cast<uint32_t>(config.min_lanes);
                  auto max_lanes = static_cast<uint32_t>(config.max_lanes);
                  if (!wave_ops || !sm68 ||
                      !dx_subgroup_detail::is_valid_dxil_wave_lane_count(min_lanes) ||
                      !dx_subgroup_detail::is_valid_dxil_wave_lane_count(max_lanes) ||
                      min_lanes < bounds_min || max_lanes > bounds_max) [[unlikely]] {
                      LUISA_ERROR_WITH_LOCATION(
                          "DirectX kernel requires subgroup size range [{}, {}], but "
                          "this device supports wave operations={} in [{}, {}] at "
                          "shader model cs_6_{} (a required range needs SM 6.8+).",
                          min_lanes, max_lanes, wave_ops, bounds_min, bounds_max,
                          sm_text);
                  }
                  target.default_wave_size = luisa::dxil::WaveSize{
                      .lane_count = 0u,
                      .min_lanes = min_lanes,
                      .max_lanes = max_lanes,
                      .preferred_lanes = config.preferred_lanes};
              } else {
                  auto requested = requested_single_lanes();
                  if (requested != 0u) {
                      if (!wave_ops || !sm66 ||
                          !dx_subgroup_detail::is_valid_dxil_wave_lane_count(requested) ||
                          requested < bounds_min || requested > bounds_max) [[unlikely]] {
                          LUISA_ERROR_WITH_LOCATION(
                              "DirectX kernel requires subgroup size {}, but this "
                              "device supports wave operations={} in [{}, {}] at "
                              "shader model cs_6_{} (a required size needs SM 6.6+).",
                              requested, wave_ops, bounds_min, bounds_max, sm_text);
                      }
                      target.default_wave_size = luisa::dxil::WaveSize{.lane_count = requested};
                  }
              }
          } else if (config.mode == SubgroupSizeMode::Hint) {
              if (config.is_range()) {
                  auto min_lanes = static_cast<uint32_t>(config.min_lanes);
                  auto max_lanes = static_cast<uint32_t>(config.max_lanes);
                  auto supported =
                      wave_ops && sm68 &&
                      dx_subgroup_detail::is_valid_dxil_wave_lane_count(min_lanes) &&
                      dx_subgroup_detail::is_valid_dxil_wave_lane_count(max_lanes) &&
                      min_lanes >= bounds_min && max_lanes <= bounds_max;
                  if (supported) {
                      target.default_wave_size = luisa::dxil::WaveSize{
                          .lane_count = 0u,
                          .min_lanes = min_lanes,
                          .max_lanes = max_lanes,
                          .preferred_lanes = config.preferred_lanes};
                  } else {
                      LUISA_WARNING_WITH_LOCATION(
                          "DirectX kernel prefers subgroup size range [{}, {}], which "
                          "this device (wave ops={}, [{}, {}], shader model cs_6_{}) "
                          "cannot honor; running at the device default wave size.",
                          min_lanes, max_lanes, wave_ops, bounds_min, bounds_max,
                          sm_text);
                  }
              } else if (auto requested = requested_single_lanes(); requested != 0u) {
                  auto supported =
                      wave_ops && sm66 &&
                      dx_subgroup_detail::is_valid_dxil_wave_lane_count(requested) &&
                      requested >= bounds_min && requested <= bounds_max;
                  if (supported) {
                      target.default_wave_size = luisa::dxil::WaveSize{.lane_count = requested};
                  } else {
                      LUISA_WARNING_WITH_LOCATION(
                          "DirectX kernel prefers subgroup size {}, which this device "
                          "(wave ops={}, [{}, {}], shader model cs_6_{}) cannot honor; "
                          "running at the device default wave size.",
                          requested, wave_ops, bounds_min, bounds_max, sm_text);
                  }
              }
          }
          if (config.require_full_subgroups) {
              uint32_t effective_single = 0u;
              uint32_t range_min = 0u;
              uint32_t range_max = 0u;
              if (target.default_wave_size.has_value()) {
                  auto const &wave_size = *target.default_wave_size;
                  if (wave_size.lane_count != 0u) {
                      effective_single = wave_size.lane_count;
                  } else {
                      range_min = wave_size.min_lanes;
                      range_max = wave_size.max_lanes;
                  }
              } else if (wave_ops && bounds_min == bounds_max) {
                  effective_single = bounds_min;
              }
              if (effective_single != 0u) {
                  if ((block_threads % effective_single) != 0u) [[unlikely]] {
                      LUISA_ERROR_WITH_LOCATION(
                          "DirectX kernel requires full subgroups, but its block size "
                          "({}, {}, {}) is not a multiple of the effective wave size {}.",
                          block_size.x, block_size.y, block_size.z, effective_single);
                  }
              } else if (range_min != 0u && range_max != 0u) {
                  if ((block_threads % range_min) != 0u) [[unlikely]] {
                      LUISA_ERROR_WITH_LOCATION(
                          "DirectX kernel requires full subgroups, but its block size "
                          "({}, {}, {}) is not a multiple of the minimum wave size {}.",
                          block_size.x, block_size.y, block_size.z, range_min);
                  }
                  if ((block_threads % range_max) != 0u) [[unlikely]] {
                      LUISA_WARNING_WITH_LOCATION(
                          "DirectX kernel requires full subgroups, but its block size "
                          "({}, {}, {}) is not a multiple of the maximum wave size {}; "
                          "a selected wave size may leave partial subgroups.",
                          block_size.x, block_size.y, block_size.z, range_max);
                  }
              } else if (wave_ops) {
                  if ((block_threads % bounds_min) != 0u) [[unlikely]] {
                      LUISA_ERROR_WITH_LOCATION(
                          "DirectX kernel requires full subgroups, but its block size "
                          "({}, {}, {}) is not a multiple of the minimum wave size {}.",
                          block_size.x, block_size.y, block_size.z, bounds_min);
                  }
                  if (bounds_min != bounds_max && (block_threads % bounds_max) != 0u) [[unlikely]] {
                      LUISA_WARNING_WITH_LOCATION(
                          "DirectX kernel requires full subgroups, but its block size "
                          "({}, {}, {}) is not a multiple of the maximum supported wave "
                          "size {}.",
                          block_size.x, block_size.y, block_size.z, bounds_max);
                  }
              }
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
        // AOT: compile, then persist the v9 native artifact. No device object is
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
    // Reads back a v9 native artifact written by the AOT path. The artifact is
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
