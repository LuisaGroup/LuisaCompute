#include <luisa/runtime/rhi/device_execution_info.h>
#include <luisa/runtime/rhi/cuda_capabilities.h>
#include <DXApi/LCDevice.h>
#include <DXRuntime/Device.h>
#include <Resource/DefaultBuffer.h>
#include <Resource/RenderTexture.h>
#include <Resource/DepthBuffer.h>
#include <Resource/BindlessArray.h>
#include <Shader/ComputeShader.h>
#ifndef LUISA_ENABLE_XIR
#include <Shader/RasterShader.h>
#endif
#include <DXApi/LCCmdBuffer.h>
#include "../../common/texture_transfer.h"
#include <DXApi/LCEvent.h>
#include <luisa/vstl/md5.h>
#include <Shader/ShaderSerializer.h>
#include <Resource/BottomAccel.h>
#include <Resource/ClusterAccel.h>
#include <Resource/TopAccel.h>
#include <DXApi/LCSwapChain.h>
#include <DXApi/dx_hdr_ext.hpp>
// `AccelArchiveExt` is part of both profiles (its checksum kernel is native on the
// strict XIR profile), so its declaration is always needed here - a unity build
// must not be what makes the name visible.
#include <DXApi/dx_accel_archive_ext.h>
#include <DXApi/dx_debug_capture.h>
#include <DXApi/dx_accel_builder.h>
#ifndef LUISA_ENABLE_XIR
#include <DXApi/native_shader_ext.h>
#endif
#include "ext.h"
#ifndef LUISA_ENABLE_XIR
#include "../../common/hlsl/hlsl_codegen.h"
#endif
#include <luisa/ast/function_builder.h>
#include <Resource/DepthBuffer.h>
#include <luisa/core/clock.h>
#include <luisa/core/host_profiler.h>
#include "../../common/backend_print_code.h"
#include "../../common/device_memory_info_win32.h"
#include "../../common/env_flag.h"
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/hash.h>
#include <Resource/ExternalBuffer.h>
#include <luisa/runtime/dispatch_buffer.h>
#include <luisa/runtime/rtx/aabb.h>
#ifndef LUISA_ENABLE_XIR
#include "../../common/hlsl/binding_to_arg.h"
#endif
#include <luisa/runtime/context.h>
#include <DXRuntime/DStorageCommandQueue.h>
#include <DXApi/TypeCheck.h>
#include <Resource/SparseTexture.h>
#include <Resource/SparseBuffer.h>
#include <Resource/SparseHeap.h>
#ifdef LUISA_ENABLE_XIR
#include "../../common/xir_autodiff.h"
#endif

#include <DXApi/dml_ext.h>
#ifdef LUISA_BACKEND_ENABLE_OIDN
#include <DXApi/dx_oidn_denoiser_ext.h>
#endif

namespace lc::dx {
using namespace lc::dx;
#ifndef LUISA_ENABLE_XIR
static constexpr uint kShaderModel = 65u;
static constexpr uint kHighShaderModel = 66u;
static constexpr uint kTensorShaderModel = 69u;
// DXIL has no BF16 type: dxc rejects `bfloat16_t` outside `-spirv` ("bfloat16_t
// is only supported with -spirv"), so every DirectX shader emulates BF16 in
// software through the builtin header
// src/backends/common/hlsl/builtin/bfloat16_fallback.bytes.  The generated
// source therefore always carries that header
// (`CodegenUtility::Codegen(..., bf16_fallback)`), and the device answers
// `query("shader_bfloat16")` with true: BF16 kernels run here, in software.
static constexpr bool kEmulateBfloat16 = true;
#endif
LCDevice::LCDevice(Context &&ctx, DeviceConfig const *settings)
    : DeviceInterface(std::move(ctx)),
      native_device(Context{_ctx_impl}, settings) {
    // Decide once whether ray tracing is answered by the software fallback: the
    // user may force it through the DeviceConfigExt, and a device that reports no
    // DXR support (or has no ID3D12Device5, which every acceleration-structure
    // call goes through) has no hardware path at all.
    _use_fallback_rtx = [this] {
        // The extension was moved into the native device by its constructor.
        if (native_device.device_settings != nullptr) {
            if (native_device.device_settings->use_fallback_rtx()) {
                return true;
            }
        }
        // `LUISA_DX_FALLBACK_RTX=1` forces the fallback for testing (some
        // examples create their device without a DeviceConfigExt); the supported
        // surface stays `DirectXDeviceConfigExt::use_fallback_rtx()`.
        if (auto env = std::getenv("LUISA_DX_FALLBACK_RTX")) {
            return luisa::string_view{env} == "1";
        }
        return !hardware_raytracing_available();
    }();
    if (_use_fallback_rtx) {
        LUISA_INFO("DirectX ray tracing uses the software fallback "
                   "(DXR tier {}, ID3D12Device5 {}).",
                   static_cast<uint>(native_device.feature_check.raytracing_tier()),
                   native_device.device != nullptr ? "present" : "absent");
    }

    // no ext when headless
    bool headless = settings && settings->headless;
    if (!headless) {
#ifdef LUISA_BACKEND_ENABLE_OIDN
        exts.try_emplace(
            DenoiserExt::name,
            [](LCDevice *device) -> DeviceExtension * {
                return new DXOidnDenoiserExt(device);
            },
            [](DeviceExtension *ext) {
                delete static_cast<DXOidnDenoiserExt *>(ext);
            });
#endif
        // Texture compression is available in *both* profiles, but the two
        // constructors take different owners: the legacy HLSL path drives
        // `LCCmdBuffer::CompressBC` through the native device, while the native
        // XIR -> DXIL path owns its own encoder kernels over the interface.
#ifdef LUISA_ENABLE_XIR
        exts.try_emplace(
#ifdef LUISA_USE_SYSTEM_STL
            luisa::string{TexCompressExt::name},
#else
            TexCompressExt::name,
#endif
            [](LCDevice *device) -> DeviceExtension * {
                return new DxTexCompressExt(device);
            },
            [](DeviceExtension *ext) {
                delete static_cast<DxTexCompressExt *>(ext);
            });
#else
        exts.try_emplace(
#ifdef LUISA_USE_SYSTEM_STL
            luisa::string{TexCompressExt::name},
#else
            TexCompressExt::name,
#endif
            [](LCDevice *device) -> DeviceExtension * {
                return new DxTexCompressExt(&device->native_device);
            },
            [](DeviceExtension *ext) {
                delete static_cast<DxTexCompressExt *>(ext);
            });
#endif
        exts.try_emplace(
#ifdef LUISA_USE_SYSTEM_STL
            luisa::string{NativeResourceExt::name},
#else
            NativeResourceExt::name,
#endif
            [](LCDevice *device) -> DeviceExtension * {
                return new DxNativeResourceExt(device, &device->native_device);
            },
            [](DeviceExtension *ext) {
                delete static_cast<DxNativeResourceExt *>(ext);
            });
        exts.try_emplace(
#ifdef LUISA_USE_SYSTEM_STL
            luisa::string{DirectMLExt::name},
#else
            DirectMLExt::name,
#endif
            [](LCDevice *device) -> DeviceExtension * {
                return new DxDirectMLExt(device);
            },
            [](DeviceExtension *ext) {
                delete static_cast<DxDirectMLExt *>(ext);
            });
        exts.try_emplace(
#ifdef LUISA_USE_SYSTEM_STL
            luisa::string{DXHDRExt::name},
#else
            DXHDRExt::name,
#endif
            [](LCDevice *device) -> DeviceExtension * {
                return new DXHDRExtImpl(device);
            },
            [](DeviceExtension *ext) {
                delete static_cast<DXHDRExtImpl *>(ext);
            });
#ifdef LCDX_ENABLE_CUDA
        exts.try_emplace(
#ifdef LUISA_USE_SYSTEM_STL
            luisa::string{DxCudaInterop::name},
#else
            DxCudaInterop::name,
#endif
            [](LCDevice *device) -> DeviceExtension * {
                return new DxCudaInteropImpl(*device);
            },
            [](DeviceExtension *ext) {
                delete static_cast<DxCudaInteropImpl *>(ext);
            });
#endif
        exts.try_emplace(
#ifdef LUISA_USE_SYSTEM_STL
            luisa::string{PinnedMemoryExt::name},
#else
            PinnedMemoryExt::name,
#endif
            [](LCDevice *device) -> DeviceExtension * {
                return new DxPinnedMemoryExt(device);
            },
            [](DeviceExtension *ext) {
                delete static_cast<DxPinnedMemoryExt *>(ext);
            });
    }

#ifndef LUISA_ENABLE_XIR
    exts.try_emplace(
#ifdef LUISA_USE_SYSTEM_STL
        luisa::string{NativeShaderExt::name},
#else
        NativeShaderExt::name,
#endif
        [](LCDevice *device) -> DeviceExtension * {
            return new DxNativeShaderExt(device);
        },
        [](DeviceExtension *ext) {
            delete static_cast<DxNativeShaderExt *>(ext);
        });
#endif// !LUISA_ENABLE_XIR

    exts.try_emplace(
#ifdef LUISA_USE_SYSTEM_STL
        luisa::string{RasterExt::name},
#else
        RasterExt::name,
#endif
        [](LCDevice *device) -> DeviceExtension * {
            return new DxRasterExt(device->native_device, device->use_fallback_rtx());
        },
        [](DeviceExtension *ext) {
            delete static_cast<DxRasterExt *>(ext);
        });

    // `AccelArchiveExt` is available in both profiles. Its only shader is the
    // archive-content checksum kernel, which the strict native profile produces
    // with the XIR -> DXIL builtin `build_native_builtin_accel_archive_checksum`
    // (`dx_accel_archive_ext.cpp`), so nothing about it depends on HLSL or DXC.
    exts.try_emplace(
#ifdef LUISA_USE_SYSTEM_STL
        luisa::string{AccelArchiveExt::name},
#else
        AccelArchiveExt::name,
#endif
        [](LCDevice *device) -> DeviceExtension * {
            return new DxAccelArchiveExt(device);
        },
        [](DeviceExtension *ext) {
            delete static_cast<DxAccelArchiveExt *>(ext);
        });
    exts.try_emplace(
#ifdef LUISA_USE_SYSTEM_STL
        luisa::string{AccelBuildInterface::name},
#else
        AccelBuildInterface::name,
#endif
        [](LCDevice *device) -> DeviceExtension * {
            return new DxAccelBuilder(device);
        },
        [](DeviceExtension *ext) {
            delete static_cast<DxAccelBuilder *>(ext);
        });
    exts.try_emplace(
#ifdef LUISA_USE_SYSTEM_STL
        luisa::string{DebugCaptureExt::name},
#else
        DebugCaptureExt::name,
#endif
        [](LCDevice *device) -> DeviceExtension * {
            return new DxDebugCaptureExt(device);
        },
        [](DeviceExtension *ext) {
            delete static_cast<DxDebugCaptureExt *>(ext);
        });
}
LCDevice::~LCDevice() = default;
//Hash128 LCDevice::device_hash() const noexcept {
//    vstd::MD5::MD5Data const &md5 = native_device.adapter_id.to_binary();
//    Hash128 r;
//    static_assert(sizeof(Hash128) == sizeof(vstd::MD5::MD5Data));
//    memcpy(&r, &md5, sizeof(Hash128));
//    return r;
//}
void *LCDevice::native_handle() const noexcept {
    return native_device.device.Get();
}
BufferCreationInfo LCDevice::create_buffer(const Type *element,
                                           size_t elem_count,
                                           void *external_memory) noexcept {
    BufferCreationInfo info{};
    Buffer *res{};
    if (element == Type::of<void>()) {
        info.total_size_bytes = elem_count;
        info.element_stride = 1u;
        res = external_memory ?
                  new DefaultBuffer(
                      &native_device,
                      info.total_size_bytes,
                      reinterpret_cast<ID3D12Resource *>(external_memory)) :
                  new DefaultBuffer(
                      &native_device,
                      info.total_size_bytes,
                      native_device.default_allocator.get());
    } else if (element->is_custom()) {
        if (element == Type::of<IndirectKernelDispatch>()) {
            LUISA_ASSERT(external_memory == nullptr,
                         "IndirectKernelDispatch buffer cannot "
                         "be created from external memory.");
            info.element_stride = ComputeShader::kDispatchIndirectStride;
            info.total_size_bytes = 4 + info.element_stride * elem_count;
            res = static_cast<Buffer *>(new DefaultBuffer(&native_device, info.total_size_bytes, native_device.default_allocator.get()));
        } else {
            LUISA_ERROR("Un-known custom type in dx-backend.");
        }
    } else {
        info.total_size_bytes = element->size() * elem_count;
        res = external_memory ?
                  static_cast<Buffer *>(
                      new DefaultBuffer(
                          &native_device,
                          info.total_size_bytes,
                          reinterpret_cast<ID3D12Resource *>(external_memory))) :
                  static_cast<Buffer *>(
                      new DefaultBuffer(
                          &native_device,
                          info.total_size_bytes,
                          native_device.default_allocator.get()));
        info.element_stride = element->size();
    }
    info.handle = resource_to_handle(res);
    info.native_handle = res->GetResource();
    return info;
}
void LCDevice::destroy_buffer(uint64 handle) noexcept {
    delete reinterpret_cast<Buffer *>(handle);
}
ResourceCreationInfo LCDevice::create_texture(
    PixelFormat format,
    uint dimension,
    uint width,
    uint height,
    uint depth,
    uint mipmap_levels,
    void *external_native_handle,
    bool simultaneous_access,
    bool allow_raster_target) noexcept {
    LUISA_ASSERT(external_native_handle == nullptr, "Importing external textures is not supported on DirectX.");
    if (allow_raster_target) {
        if (simultaneous_access) {
            LUISA_INFO("DX do not allow simultaneous access texture as render target, set simultaneous_access = false");
        }
        simultaneous_access = false;
    }
    bool allow_uav = !is_block_compressed(format);
    ResourceCreationInfo info{};
    auto res = new RenderTexture(
        &native_device,
        width,
        height,
        TextureBase::ToGFXFormat(format),
        (TextureDimension)dimension,
        depth,
        mipmap_levels,
        allow_uav,
        simultaneous_access,
        allow_raster_target,
        native_device.default_allocator.get());
    info.handle = resource_to_handle(res);
    info.native_handle = res->GetResource();
    return info;
}
//string LCDevice::cache_name(string_view file_name) const noexcept {
//    return Shader::PSOName(&native_device, file_name);
//}
void LCDevice::destroy_texture(uint64 handle) noexcept {
    delete reinterpret_cast<TextureBase *>(handle);
}
ResourceCreationInfo LCDevice::create_bindless_array(size_t size, BindlessSlotType type) noexcept {
    ResourceCreationInfo info{};
    auto res = new BindlessArray(&native_device, size, type);
    info.handle = resource_to_handle(res);
    info.native_handle = res->GetResource();
    return info;
}
void LCDevice::destroy_bindless_array(uint64 handle) noexcept {
    delete reinterpret_cast<BindlessArray *>(handle);
}
ResourceCreationInfo LCDevice::create_stream(StreamTag stream_tag) noexcept {
    ResourceCreationInfo info{};
    auto res = new LCCmdBuffer(
        &native_device,
        native_device.default_allocator.get(),
        [&] {
            switch (stream_tag) {
                case compute::StreamTag::COMPUTE:
                    return D3D12_COMMAND_LIST_TYPE_COMPUTE;
                case compute::StreamTag::GRAPHICS:
                    return D3D12_COMMAND_LIST_TYPE_DIRECT;
                case compute::StreamTag::COPY:
                    return D3D12_COMMAND_LIST_TYPE_COPY;
                default:
                    break;
            }
            LUISA_ERROR_WITH_LOCATION("Unreachable.");
        }());
    // The queue routes every acceleration-structure command of a fallback
    // handle back into this device (see LCCmdBuffer::execute).
    res->lc_device = this;
    info.handle = resource_to_handle(res);
    info.native_handle = res->queue.queue();
    return info;
}

void LCDevice::destroy_stream(uint64 handle) noexcept {
    auto queue = reinterpret_cast<CmdQueueBase *>(handle);
    switch (queue->tag()) {
        case CmdQueueTag::MainCmd:
            delete static_cast<LCCmdBuffer *>(queue);
            break;
            break;
    }
}
void LCDevice::synchronize_stream(uint64 stream_handle) noexcept {
    auto queue = reinterpret_cast<CmdQueueBase *>(stream_handle);
    switch (queue->tag()) {
        case CmdQueueTag::MainCmd:
            static_cast<LCCmdBuffer *>(queue)->Sync();
            break;
            break;
    }
}
void LCDevice::dispatch(uint64 stream_handle, CommandList &&list) noexcept {
    auto _hp = luisa::host_profiler::zone("luisa.dx.device.dispatch");
    auto queue = reinterpret_cast<CmdQueueBase *>(stream_handle);
    switch (queue->tag()) {
        case CmdQueueTag::MainCmd: {
            auto commands = list.steal_commands();
            auto signals = luisa::compute::transfer::take_signals(commands);
            auto stream = reinterpret_cast<LCCmdBuffer *>(stream_handle);
            stream->Execute(luisa::span{commands}, list.steal_callbacks(), list.presents(),
                            native_device.max_allocator_count);
            for (auto [handle, value] : signals) {
                reinterpret_cast<LCEvent *>(handle)->signal(&stream->queue, value);
            }
            break;
        }
    }
}
void LCDevice::set_stream_log_callback(uint64_t stream_handle,
                                       const StreamLogCallback &callback) noexcept {
    auto queue = reinterpret_cast<CmdQueueBase *>(stream_handle);
    queue->log_callback = callback;
}

#ifndef LUISA_ENABLE_XIR
namespace {

[[nodiscard]] vstd::MD5 compute_dx_ast_cache_md5(
    Function kernel,
    ShaderOption const &option,
    uint mask,
    bool use_fallback_rtx,
    bool emulate_bfloat16,
    luisa::optional<uint8_t> default_warp_size,
    FeatureCheck const &feature_check,
    bool no_compiler) noexcept {
    using namespace std::string_view_literals;
    auto block_size = kernel.block_size();
    uint64_t flags =
        (static_cast<uint64_t>(use_fallback_rtx) << 0u) |
        (static_cast<uint64_t>(emulate_bfloat16) << 1u) |
        (static_cast<uint64_t>(feature_check.shader_model_6_6_supported()) << 2u) |
        (static_cast<uint64_t>(feature_check.shader_model_6_9_supported()) << 3u) |
        (static_cast<uint64_t>(kernel.use_cooperative_operations()) << 4u) |
        (static_cast<uint64_t>(kernel.requires_printing()) << 5u) |
        (static_cast<uint64_t>(luisa::compute::detail::env_flag("LUISA_HLSL_DISABLE_LOCAL_OPT")) << 6u) |
        (static_cast<uint64_t>(luisa::compute::detail::env_flag("LUISA_DX_DISABLE_FAST_OPT")) << 7u) |
        (static_cast<uint64_t>(no_compiler) << 8u);
    static const uint64_t hlsl_header_hash = []() noexcept {
        auto h1 = hlsl::CodegenUtility::ReadInternalHLSLFile("hlsl_header.bytes");
        auto h2 = hlsl::CodegenUtility::ReadInternalHLSLFile("hlsl_header_fallback.bytes");
        return luisa::hash_combine({
            luisa::hash_value(std::string_view{h1.data(), h1.size()}),
            luisa::hash_value(std::string_view{h2.data(), h2.size()}),
        });
    }();
    uint64_t data[] = {
        luisa::hash_value("luisa-dx-ast-cache-v4"sv),
        hlsl_header_hash,
        kernel.hash(),
        kernel.body()->hash(),
        luisa::hash_value(kernel.name()),
        luisa::hash_value(block_size),
        static_cast<uint64_t>(block_size.x) |
            (static_cast<uint64_t>(block_size.y) << 21u) |
            (static_cast<uint64_t>(block_size.z) << 42u),
        static_cast<uint64_t>(kernel.allowed_warp_size().value_or(0u)),
        static_cast<uint64_t>(default_warp_size.value_or(0u)),
        static_cast<uint64_t>(mask),
        luisa::hash_value(option.native_include),
        static_cast<uint64_t>(option.native_include.size()),
        static_cast<uint64_t>(feature_check.highest_shader_model()),
        flags,
    };
    return vstd::MD5{vstd::span<const uint8_t>{
        reinterpret_cast<const uint8_t *>(data), sizeof(data)}};
}

}// namespace
#endif

#ifndef LUISA_ENABLE_XIR
ShaderCreationInfo LCDevice::create_shader(const ShaderOption &option, Function kernel) noexcept {
    if (auto attribute = cuda_only_shader_option_attribute(option)) {
        LUISA_ERROR_WITH_LOCATION(
            "ShaderOption::{} is CUDA-only and is not supported on the DirectX backend.",
            attribute);
    }
    LUISA_ASSERT(Device::compiler(), "Shader compiler not loaded.");
    if (kernel.requires_autodiff()) {
#ifdef LUISA_ENABLE_XIR
        auto lowered = luisa::compute::backend_detail::lower_autodiff_to_ast(kernel);
        return create_shader(option, lowered->function());
#else
        LUISA_ERROR_WITH_LOCATION("DirectX AutoDiff requires XIR support.");
#endif
    }

    ShaderCreationInfo info;
    uint mask = 0;
    if (option.enable_fast_math) {
        mask |= (1 << 0);
    }
    if (option.enable_debug_info) {
        mask |= (1 << 1);
    }
    // use default control flow
    constexpr uint compiler_version = 202403u;// dxc version at march 2024
    const bool emulate_8bit =
        !option.compile_only &&
        !native_device.feature_check.shader_model_6_9_supported();
    mask |= (1 << 2);
    mask |= compiler_version << 3u;
    if (emulate_8bit) {
        mask |= (1u << 24u);
    }
      // Resolve the kernel's subgroup contract against this device. The legacy
      // HLSL route emits a single `[WaveSize(N)]` attribute (SM 6.6+), so a
      // ranged request selects one supported width inside the interval.
      const auto wave_bounds = dx_subgroup_detail::query_wave_bounds(native_device.feature_check);
      const auto shader_model = static_cast<uint>(native_device.feature_check.highest_shader_model());
      const bool sm66 = shader_model >= 0x66u;
      const bool sm68 = shader_model >= 0x68u;
      const auto subgroup_config = kernel.subgroup_config();
      const auto block_size = kernel.block_size();
      const auto block_threads = static_cast<uint64_t>(block_size.x) *
                                 static_cast<uint64_t>(block_size.y) *
                                 static_cast<uint64_t>(block_size.z);
      luisa::optional<uint8_t> default_warp_size{};
      if (!option.compile_only && native_device.prefers_default_wave32()) {
          default_warp_size = static_cast<uint8_t>(32u);
      }
      auto lane_fits_device = [&](uint32_t lanes) noexcept {
          return wave_bounds.supported &&
                 lanes >= wave_bounds.min_lanes &&
                 lanes <= wave_bounds.max_lanes;
      };
      auto single_requested_lanes = [&]() noexcept -> uint32_t {
          if (auto single = subgroup_config.single_lane_count(); single != 0u) {
              return single;
          }
          if (subgroup_config.min_lanes != 0u) { return subgroup_config.min_lanes; }
          if (subgroup_config.max_lanes != 0u) { return subgroup_config.max_lanes; }
          return subgroup_config.preferred_lanes;
      };
      auto choose_in_range = [&](uint32_t min_lanes, uint32_t max_lanes) noexcept -> uint32_t {
          if (subgroup_config.preferred_lanes != 0u &&
              subgroup_config.preferred_lanes >= min_lanes &&
              subgroup_config.preferred_lanes <= max_lanes &&
              lane_fits_device(subgroup_config.preferred_lanes)) {
              return subgroup_config.preferred_lanes;
          }
          auto native = static_cast<uint32_t>(native_device.wave_size());
          if (native >= min_lanes && native <= max_lanes && lane_fits_device(native)) {
              return native;
          }
          if (lane_fits_device(min_lanes)) { return min_lanes; }
          if (lane_fits_device(max_lanes)) { return max_lanes; }
          return 0u;
      };
      if (subgroup_config.mode == SubgroupSizeMode::Required) {
          if (subgroup_config.is_range()) {
              auto min_lanes = static_cast<uint32_t>(subgroup_config.min_lanes);
              auto max_lanes = static_cast<uint32_t>(subgroup_config.max_lanes);
              if (!wave_bounds.supported || !sm68 ||
                  !dx_subgroup_detail::is_valid_dxil_wave_lane_count(min_lanes) ||
                  !dx_subgroup_detail::is_valid_dxil_wave_lane_count(max_lanes) ||
                  min_lanes < wave_bounds.min_lanes ||
                  max_lanes > wave_bounds.max_lanes) [[unlikely]] {
                  LUISA_ERROR_WITH_LOCATION(
                      "DirectX kernel requires subgroup size range [{}, {}], but this "
                      "device supports wave operations={} in [{}, {}] with shader model "
                      "0x{:x} (a required range needs SM 6.8+).",
                      min_lanes, max_lanes, wave_bounds.supported,
                      wave_bounds.min_lanes, wave_bounds.max_lanes, shader_model);
              }
              auto chosen = choose_in_range(min_lanes, max_lanes);
              if (chosen == 0u) [[unlikely]] {
                  LUISA_ERROR_WITH_LOCATION(
                      "DirectX kernel requires subgroup size range [{}, {}], but no "
                      "wave size inside that range is supported by this device.",
                      min_lanes, max_lanes);
              }
              default_warp_size = static_cast<uint8_t>(chosen);
          } else {
              auto requested = single_requested_lanes();
              if (requested != 0u) {
                  if (!wave_bounds.supported || !sm66 ||
                      !dx_subgroup_detail::is_valid_dxil_wave_lane_count(requested) ||
                      requested < wave_bounds.min_lanes ||
                      requested > wave_bounds.max_lanes) [[unlikely]] {
                      LUISA_ERROR_WITH_LOCATION(
                          "DirectX kernel requires subgroup size {}, but this device "
                          "supports wave operations={} in [{}, {}] with shader model "
                          "0x{:x} (a required size needs SM 6.6+).",
                          requested, wave_bounds.supported, wave_bounds.min_lanes,
                          wave_bounds.max_lanes, shader_model);
                  }
                  default_warp_size = static_cast<uint8_t>(requested);
              }
          }
      } else if (subgroup_config.mode == SubgroupSizeMode::Hint) {
          if (subgroup_config.is_range()) {
              auto min_lanes = static_cast<uint32_t>(subgroup_config.min_lanes);
              auto max_lanes = static_cast<uint32_t>(subgroup_config.max_lanes);
              auto supported = wave_bounds.supported && sm68 &&
                               dx_subgroup_detail::is_valid_dxil_wave_lane_count(min_lanes) &&
                               dx_subgroup_detail::is_valid_dxil_wave_lane_count(max_lanes) &&
                               min_lanes >= wave_bounds.min_lanes &&
                               max_lanes <= wave_bounds.max_lanes;
              if (supported) {
                  if (auto chosen = choose_in_range(min_lanes, max_lanes); chosen != 0u) {
                      default_warp_size = static_cast<uint8_t>(chosen);
                  }
              } else {
                  LUISA_WARNING_WITH_LOCATION(
                      "DirectX kernel prefers subgroup size range [{}, {}], which this "
                      "device (wave ops={}, [{}, {}], shader model 0x{:x}) cannot honor; "
                      "running at the device default wave size.",
                      min_lanes, max_lanes, wave_bounds.supported,
                      wave_bounds.min_lanes, wave_bounds.max_lanes, shader_model);
              }
          } else if (auto requested = single_requested_lanes(); requested != 0u) {
              auto supported = wave_bounds.supported && sm66 &&
                               dx_subgroup_detail::is_valid_dxil_wave_lane_count(requested) &&
                               requested >= wave_bounds.min_lanes &&
                               requested <= wave_bounds.max_lanes;
              if (supported) {
                  default_warp_size = static_cast<uint8_t>(requested);
              } else {
                  LUISA_WARNING_WITH_LOCATION(
                      "DirectX kernel prefers subgroup size {}, which this device "
                      "(wave ops={}, [{}, {}], shader model 0x{:x}) cannot honor; "
                      "running at the device default wave size.",
                      requested, wave_bounds.supported, wave_bounds.min_lanes,
                      wave_bounds.max_lanes, shader_model);
              }
          }
      }
      if (subgroup_config.require_full_subgroups) {
          if (default_warp_size.has_value()) {
              auto effective_size = static_cast<uint32_t>(*default_warp_size);
              if ((block_threads % effective_size) != 0u) [[unlikely]] {
                  LUISA_ERROR_WITH_LOCATION(
                      "DirectX kernel requires full subgroups, but its block size "
                      "({}, {}, {}) is not a multiple of the effective wave size {}.",
                      block_size.x, block_size.y, block_size.z, effective_size);
              }
          } else if (wave_bounds.supported) {
              if ((block_threads % wave_bounds.min_lanes) != 0u) [[unlikely]] {
                  LUISA_ERROR_WITH_LOCATION(
                      "DirectX kernel requires full subgroups, but its block size "
                      "({}, {}, {}) is not a multiple of the minimum wave size {}.",
                      block_size.x, block_size.y, block_size.z, wave_bounds.min_lanes);
              }
              if (wave_bounds.min_lanes != wave_bounds.max_lanes &&
                  (block_threads % wave_bounds.max_lanes) != 0u) [[unlikely]] {
                  LUISA_WARNING_WITH_LOCATION(
                      "DirectX kernel requires full subgroups, but its block size "
                      "({}, {}, {}) is not a multiple of the maximum supported wave "
                      "size {}; the driver may select a wave size that leaves partial "
                      "subgroups.",
                      block_size.x, block_size.y, block_size.z,
                      wave_bounds.max_lanes);
              }
          }
      }
      const bool profile_compile =
          luisa::compute::detail::env_flag("LUISA_DX_PROFILE_COMPILATION");
    const bool no_compiler = Device::compiler() == nullptr;
    auto run_codegen = [&]() -> hlsl::CodegenResult {
        Clock codegen_clock;
          auto code = hlsl::CodegenUtility{}.Codegen(
              kernel, option.native_include, mask, false, no_compiler,
              option.enable_debug_info, option.enable_fast_math,
              _use_fallback_rtx, kEmulateBfloat16, {}, emulate_8bit,
                default_warp_size,
                native_device.feature_check.shader_model_6_6_supported(),
                /*prefer_default_warp_size=*/true);
        if (profile_compile) {
            LUISA_INFO("DX HLSL codegen '{}' (sm={}, wave32={}): {:.3f} ms, {} bytes",
                       kernel.name().empty() ? luisa::format("{:x}", kernel.hash()) : luisa::string{kernel.name()},
                       (native_device.feature_check.shader_model_6_6_supported() ? kHighShaderModel : kShaderModel),
                       default_warp_size.value_or(kernel.allowed_warp_size().value_or(0u)),
                       codegen_clock.toc(),
                       code.result.size());
        }
        return code;
    };
    auto choose_shader_model = [&](hlsl::CodegenResult const &code) -> uint {
        if (kernel.use_cooperative_operations() || (code.use_8bit && !emulate_8bit)) {
            // Cooperative-vector kernels are always compiled to SM 6.9 because
            // the long-vector types they use require it.  When the runtime does
            // not actually support the feature, the device-level feature check
            // lets callers skip device execution instead of failing here.
            return kTensorShaderModel;
        }
        const auto supports_sm66 =
            native_device.feature_check.shader_model_6_6_supported();
        if (code.use_atomic64 && !supports_sm66) {
            // DXIL gained 64-bit integer atomics in SM 6.6, and LC lowers every
            // float64 atomic through a 64-bit integer view of the element because
            // DXC defines no float64 Interlocked* overload. Neither form can be
            // compiled below 6.6, and the device cannot run a 6.6 shader.
            LUISA_ERROR_WITH_LOCATION(
                "The kernel needs 64-bit atomics (int64/uint64, or float64, which "
                "is lowered through a 64-bit integer view), but this DirectX "
                "runtime and driver expose at most Shader Model 0x{:x}. DXIL has "
                "no 64-bit atomic before Shader Model 6.6.",
                static_cast<uint>(native_device.feature_check.highest_shader_model()));
        }
        if (supports_sm66) {
            // SM 6.6 is the default whenever the runtime and driver expose it: it
            // adds the 64-bit atomics above plus wave-size and helper-lane
            // intrinsics, and the generated source never relies on 6.5-only rules.
            return kHighShaderModel;
        }
        return kShaderModel;
    };
    const bool use_ast_cache =
        !option.compile_only &&
        option.enable_cache &&
        option.name.empty() &&
        !luisa::compute::backend_print_code_enabled() &&
        !luisa::compute::detail::env_flag("LUISA_DX_DISABLE_AST_CACHE_KEY");
    if (use_ast_cache) {
        const auto ast_md5 = compute_dx_ast_cache_md5(
            kernel, option, mask, _use_fallback_rtx, kEmulateBfloat16,
            default_warp_size, native_device.feature_check, no_compiler);
        vstd::string str_cache;
        str_cache << ast_md5.to_string(false) << ".dxil"sv;
        auto res = ComputeShader::compile_compute(
            native_device.file_io,
            native_device.profiler,
            &native_device,
            kernel,
            run_codegen,
            choose_shader_model,
            ast_md5,
            hlsl::binding_to_arg(kernel.bound_arguments()),
            kernel.block_size(),
            str_cache,
            CacheType::Cache,
            option.enable_fast_math,
            option.enable_debug_info);
        info.block_size = kernel.block_size();
        info.handle = reinterpret_cast<uint64>(res);
        info.native_handle = res->pso();
        return info;
    }
    auto code = run_codegen();
    if (option.compile_only) {
        LUISA_ASSUME(!option.name.empty());
        bool ok = ComputeShader::save_compute(
            native_device.file_io,
            native_device.profiler,
            kernel,
            code,
            kernel.block_size(),
            choose_shader_model(code),
            option.name,
            option.enable_fast_math,
            option.enable_debug_info);
        info.invalidate();
        info.block_size = kernel.block_size();
        info.compile_ok = ok;
        if (!ok) {
            LUISA_WARNING("AOT compile failed for shader '{}'; bytecode file not written.",
                          option.name);
        }

    } else {
        vstd::string_view file_name;
        vstd::string str_cache;
        vstd::MD5 check_md5({reinterpret_cast<uint8_t const *>(code.result.data() + code.immutableHeaderSize), code.result.size() - code.immutableHeaderSize});
        CacheType cache_type{};
        if (option.enable_cache) {
            if (option.name.empty()) {
                str_cache << check_md5.to_string(false) << ".dxil"sv;
                file_name = str_cache;
                cache_type = CacheType::Cache;
            } else {
                file_name = option.name;
                cache_type = CacheType::ByteCode;
            }
        }
        auto res = ComputeShader::compile_compute(
            native_device.file_io,
            native_device.profiler,
            &native_device,
            kernel,
            [&]() { return std::move(code); },
            check_md5,
            hlsl::binding_to_arg(kernel.bound_arguments()),
            kernel.block_size(),
            choose_shader_model(code),
            file_name,
            cache_type,
            option.enable_fast_math,
            option.enable_debug_info,
            code.validation_count);
        info.block_size = kernel.block_size();
        info.handle = reinterpret_cast<uint64>(res);
        info.native_handle = res->pso();
        return info;
    }
    return info;
}
ShaderCreationInfo LCDevice::load_shader(
    vstd::string_view file_name,
    vstd::span<Type const *const> types) noexcept {
    auto res = ComputeShader::load_preset_compute(
        native_device.file_io,
        native_device.profiler,
        &native_device,
        types,
        file_name);
    ShaderCreationInfo info;
    if (res) {
        info.handle = reinterpret_cast<uint64>(res);
        info.native_handle = res->pso();
        info.block_size = res->block_size();
    } else {
        info.invalidate();
        info.block_size = uint3(0);
    }
    return info;
}
#endif
Usage LCDevice::shader_argument_usage(uint64_t handle, size_t index) noexcept {
    auto shader = reinterpret_cast<Shader *>(handle);
    return shader->args()[index].var_usage;
}
void LCDevice::destroy_shader(uint64 handle) noexcept {
    auto shader = reinterpret_cast<Shader *>(handle);
    delete shader;
    native_device.note_shader_destroyed();
}
ResourceCreationInfo LCDevice::create_event() noexcept {
    ResourceCreationInfo info{};
    auto res = new LCEvent(&native_device);
    info.handle = resource_to_handle(res);
    info.native_handle = res->fence();
    return info;
}
void LCDevice::destroy_event(uint64 handle) noexcept {
    // The queue callbacks that publish into this event take their own reference, so
    // the handle gives up *its* reference here instead of deleting the event: an event
    // may retire with signals/waits that are still queued (see `LCEvent::_ref_count`).
    reinterpret_cast<LCEvent *>(handle)->release();
}
void LCDevice::signal_event(uint64 handle, uint64 stream_handle, uint64_t fence) noexcept {
    auto queue = reinterpret_cast<CmdQueueBase *>(stream_handle);
    switch (queue->tag()) {
        case CmdQueueTag::MainCmd:
            reinterpret_cast<LCEvent *>(handle)->signal(
                &reinterpret_cast<LCCmdBuffer *>(stream_handle)->queue, fence);
            break;
        case CmdQueueTag::DStorage:
            reinterpret_cast<LCEvent *>(handle)->signal(
                reinterpret_cast<DStorageCommandQueue *>(stream_handle), fence);
            break;
    }
}
bool LCDevice::is_event_completed(uint64_t handle, uint64_t fence) const noexcept {
    return reinterpret_cast<LCEvent *>(handle)->is_complete(fence);
}
void LCDevice::wait_event(uint64 handle, uint64 stream_handle, uint64_t fence) noexcept {
    auto queue = reinterpret_cast<CmdQueueBase *>(stream_handle);
    switch (queue->tag()) {
        case CmdQueueTag::MainCmd:
            reinterpret_cast<LCEvent *>(handle)->wait(
                &reinterpret_cast<LCCmdBuffer *>(stream_handle)->queue, fence);
            break;
        case CmdQueueTag::DStorage:
            reinterpret_cast<LCEvent *>(handle)->wait(
                reinterpret_cast<DStorageCommandQueue *>(stream_handle), fence);
            break;
    }
}
void LCDevice::synchronize_event(uint64 handle, uint64_t fence) noexcept {
    reinterpret_cast<LCEvent *>(handle)->sync(fence);
}
lc::fallback_rtx::FallbackRtxDevice *LCDevice::fallback_rtx() noexcept {
    if (!_use_fallback_rtx) { return nullptr; }
    std::scoped_lock lock{_fallback_rtx_mutex};
    if (_fallback_rtx == nullptr) {
        _fallback_rtx = luisa::make_unique<lc::fallback_rtx::FallbackRtxDevice>(this);
    }
    return _fallback_rtx.get();
}
ResourceCreationInfo LCDevice::create_procedural_primitive(const AccelOption &option) noexcept {
    if (_use_fallback_rtx) {
        LUISA_ERROR("The software ray-tracing fallback "
                    "(DirectXDeviceConfigExt::use_fallback_rtx()) has no "
                    "procedural primitives.");
    }
    return create_mesh(option);
}
void LCDevice::destroy_procedural_primitive(uint64 handle) noexcept {
    destroy_mesh(handle);
}
ResourceCreationInfo LCDevice::create_mesh(const AccelOption &option) noexcept {
    ResourceCreationInfo info{};
    if (_use_fallback_rtx) {
        // The fallback hands out the handle of its own bottom-level structure, so
        // the handle of a fallback `Mesh` *is* the handle of a fallback BLAS and
        // `owns_fallback_blas()` later tells the two apart.
        info.handle = fallback_rtx()->create_blas(option);
        info.native_handle = nullptr;
        return info;
    }
    auto res = new BottomAccel(&native_device, option);
    info.handle = resource_to_handle(res);
    info.native_handle = nullptr;
    return info;
}
void LCDevice::destroy_mesh(uint64 handle) noexcept {
    if (_use_fallback_rtx) {
        fallback_rtx()->destroy_blas(handle);
        return;
    }
    delete reinterpret_cast<BottomAccel *>(handle);
}
ResourceCreationInfo LCDevice::create_mega_geometry(const AccelOption &option) noexcept {
    if (_use_fallback_rtx ||
        !native_device.feature_check.cluster_acceleration_structure_supported() ||
        !native_device.raytracing2) [[unlikely]] {
        LUISA_ERROR(
            "Cluster (mega-geometry) acceleration structures are unavailable "
            "on this DirectX device. DXR ClustersAndPTLASSupported and "
            "ID3D12DeviceRaytracing2 are required; the software fallback has "
            "no cluster path.");
    }
    auto res = new ClusterAccel(&native_device, option);
    return ResourceCreationInfo{
        .handle = resource_to_handle(res),
        .native_handle = nullptr};
}
void LCDevice::destroy_mega_geometry(uint64_t handle) noexcept {
    delete reinterpret_cast<ClusterAccel *>(handle);
}
uint64_t LCDevice::mega_geometry_device_address(uint64_t handle) noexcept {
    if (handle == 0u) return 0u;
    return reinterpret_cast<ClusterAccel *>(handle)->cluster_blas_address();
}
uint64_t LCDevice::buffer_device_address(uint64_t buffer_handle) noexcept {
    if (buffer_handle == 0u) return 0u;
    return reinterpret_cast<Buffer const *>(buffer_handle)->GetAddress();
}
ResourceCreationInfo LCDevice::create_accel(const AccelOption &option) noexcept {
    ResourceCreationInfo info{};
    if (_use_fallback_rtx) {
        info.handle = fallback_rtx()->create_accel(option);
        info.native_handle = nullptr;
        return info;
    }
    auto res = new TopAccel(
        &native_device,
        option);

    info.handle = resource_to_handle(res);
    info.native_handle = nullptr;
    return info;
}
void LCDevice::destroy_accel(uint64 handle) noexcept {
    if (_use_fallback_rtx) {
        fallback_rtx()->destroy_accel(handle);
        return;
    }
    delete reinterpret_cast<TopAccel *>(handle);
}
SwapchainCreationInfo LCDevice::create_swapchain(const SwapchainOption &option, uint64_t stream_handle) noexcept {
    auto queue = reinterpret_cast<CmdQueueBase *>(stream_handle);
    if (queue->tag() != CmdQueueTag::MainCmd) [[unlikely]] {
        LUISA_ERROR("swapchain not allowed in Direct-Storage.");
    }
    SwapchainCreationInfo info{};
    auto res = new LCSwapChain(
        &native_device,
        &reinterpret_cast<LCCmdBuffer *>(stream_handle)->queue,
        native_device.default_allocator.get(),
        reinterpret_cast<HWND>(option.window),
        option.size.x,
        option.size.y,
        option.wants_hdr ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM,
        option.wants_vsync,
        option.back_buffer_count, option.wants_transparent);
    info.handle = resource_to_handle(res);
    info.native_handle = res->swap_chain.Get();
    info.storage = option.wants_hdr ? PixelStorage::HALF4 : PixelStorage::BYTE4;
    return info;
}
void LCDevice::destroy_swapchain(uint64 handle) noexcept {
    delete reinterpret_cast<LCSwapChain *>(handle);
}
void LCDevice::present_display_in_stream(uint64 stream_handle, uint64 swapchain_handle, uint64 image_handle) noexcept {
    auto queue = reinterpret_cast<CmdQueueBase *>(stream_handle);
    if (queue->tag() != CmdQueueTag::MainCmd) [[unlikely]] {
        LUISA_ERROR("present not allowed in Direct-Storage.");
    }
    reinterpret_cast<LCCmdBuffer *>(stream_handle)
        ->Present(
            reinterpret_cast<LCSwapChain *>(swapchain_handle),
            reinterpret_cast<TextureBase *>(image_handle), 0, native_device.max_allocator_count);
}
#ifndef LUISA_ENABLE_XIR
ResourceCreationInfo DxRasterExt::create_raster_shader(
    [[maybe_unused]] const MeshFormat &mesh_format,
    Function vert,
    Function pixel,
    const ShaderOption &option) noexcept {
    if (vert.subgroup_config().mode == SubgroupSizeMode::Required ||
        pixel.subgroup_config().mode == SubgroupSizeMode::Required) {
        LUISA_ERROR(
            "DirectX raster shader '{}' specifies a required subgroup/wave size, "
            "which cannot be enforced on raster stages (WaveSize is compute/node-only).",
            option.name);
        return ResourceCreationInfo::make_invalid();
    }
    uint mask = 0;
    if (option.enable_fast_math) {
        mask |= 1;
    }
    if (option.enable_debug_info) {
        mask |= 2;
    }
    auto code = hlsl::CodegenUtility{}.RasterCodegen(vert, pixel, option.native_include, mask, false, Device::compiler() == nullptr, option.enable_debug_info, option.enable_fast_math, _fallback_rtx, kEmulateBfloat16);
    vstd::MD5 check_md5({reinterpret_cast<uint8_t const *>(code.result.data() + code.immutableHeaderSize), code.result.size() - code.immutableHeaderSize});
    if (option.compile_only) {
        LUISA_ASSUME(!option.name.empty());
        RasterShader::save_raster(
            _native_device.file_io,
            &_native_device,
            code,
            check_md5,
            option.name,
            vert,
            pixel,
            kShaderModel,
            option.enable_fast_math,
            option.enable_debug_info);
        return ResourceCreationInfo::make_invalid();
    } else {
        vstd::string_view file_name;
        vstd::string str_cache;
        CacheType cache_type{};
        if (option.enable_cache) {
            if (option.name.empty()) {
                str_cache << check_md5.to_string(false) << ".dxil"sv;
                file_name = str_cache;
                cache_type = CacheType::Cache;
            } else {
                file_name = option.name;
                cache_type = CacheType::ByteCode;
            }
        }
        auto res = RasterShader::compile_raster(
            _native_device.file_io,
            &_native_device,
            vert,
            pixel,
            [&]() { return std::move(code); },
            check_md5,
            kShaderModel,
            file_name,
            cache_type,
            option.enable_fast_math,
            option.enable_debug_info);
        ResourceCreationInfo info{};
        if (res) {
            info.handle = reinterpret_cast<uint64>(res);
            info.native_handle = nullptr;
        } else {
            info.invalidate();
        }
        return info;
    }
}

ResourceCreationInfo DxRasterExt::load_raster_shader(
    span<Type const *const> types,
    string_view ser_path) noexcept {
    ResourceCreationInfo info{};
    auto res = RasterShader::load_raster(
        _native_device.file_io,
        &_native_device,
        types,
        ser_path);

    if (res) {
        info.handle = reinterpret_cast<uint64>(res);
        info.native_handle = nullptr;
        return info;
    } else {
        return ResourceCreationInfo::make_invalid();
    }
}
void DxRasterExt::destroy_raster_shader(uint64_t handle) noexcept {
    delete reinterpret_cast<RasterShader *>(handle);
}
#endif
ResourceCreationInfo DxRasterExt::create_depth_buffer(DepthFormat format, uint width, uint height) noexcept {
    ResourceCreationInfo info{};
    auto res = new DepthBuffer(
        &_native_device,
        width, height,
        format, _native_device.default_allocator.get());
    info.handle = resource_to_handle(res);
    info.native_handle = res->GetResource();
    return info;
}
void DxRasterExt::destroy_depth_buffer(uint64_t handle) noexcept {
    delete reinterpret_cast<TextureBase *>(handle);
}
DeviceExtension *LCDevice::extension(vstd::string_view name) noexcept {
    if (name == CommandReorderExt::name) {
        return &_command_reorder_ext;
    }
    auto ite = exts.find(name);
    if (ite == exts.end()) return nullptr;
    auto &v = ite->second;
    {
        std::lock_guard lck{ext_mtx};
        if (v.ext == nullptr) {
            v.ext = v.ctor(this);
        }
    }
    return v.ext;
}
void LCDevice::set_capture_scope_label(luisa::string_view label) noexcept {
    std::scoped_lock lock{_capture_label_mutex};
    if (label.empty()) {
        _capture_label.clear();
        _capture_label_active.store(false, std::memory_order_release);
    } else {
        _capture_label.assign(label.data(), label.size());
        _capture_label_active.store(true, std::memory_order_release);
    }
}

bool LCDevice::capture_scope_label_active() const noexcept {
    return _capture_label_active.load(std::memory_order_acquire);
}

luisa::string LCDevice::capture_scope_label() const noexcept {
    if (!_capture_label_active.load(std::memory_order_acquire)) {
        return {};
    }
    std::scoped_lock lock{_capture_label_mutex};
    return _capture_label;
}

void LCDevice::set_name(luisa::compute::Resource::Tag resource_tag, uint64_t resource_handle, luisa::string_view name) noexcept {
    vstd::vector<wchar_t> vec;
    luisa::enlarge_by(vec, name.size() + 1);
    vec[name.size()] = 0;
    for (auto i : vstd::range(static_cast<int64>(name.size()))) {
        vec[i] = name[i];
    }
    using Tag = luisa::compute::Resource::Tag;
    switch (resource_tag) {
        case Tag::ACCEL: {
            auto accel_buffer = reinterpret_cast<TopAccel *>(resource_handle)->GetAccelBuffer();
            if (accel_buffer) {
                accel_buffer->GetResource()->SetName(vec.data());
            }
            auto inst_buffer = reinterpret_cast<TopAccel *>(resource_handle)->GetInstBuffer();
            constexpr auto inst = L"_Instance"sv;
            luisa::vector_resize(vec, name.size() + inst.size() + 1);
            vec[vec.size() - 1] = 0;
            for (auto i : vstd::range(inst.size())) {
                vec[name.size() + i] = inst[i];
            }
            inst_buffer->GetResource()->SetName(vec.data());
        } break;
        case Tag::BINDLESS_ARRAY: {
            reinterpret_cast<BindlessArray *>(resource_handle)->BindlessBuffer()->GetResource()->SetName(vec.data());
        } break;
        case Tag::DEPTH_BUFFER:
        case Tag::TEXTURE: {
            reinterpret_cast<TextureBase *>(resource_handle)->GetResource()->SetName(vec.data());
        } break;
        case Tag::PROCEDURAL_PRIMITIVE:
        case Tag::MESH: {
            auto accel_buffer = reinterpret_cast<BottomAccel *>(resource_handle)->GetAccelBuffer();
            if (accel_buffer) {
                accel_buffer->GetResource()->SetName(vec.data());
            }
        } break;
        case Tag::STREAM: {
            reinterpret_cast<LCCmdBuffer *>(resource_handle)->queue.queue()->SetName(vec.data());
        } break;
        case Tag::EVENT: {
            auto evt = reinterpret_cast<LCEvent *>(resource_handle);
            evt->fence()->SetName(vec.data());
            // The internal completion mirror is the second timeline of the event
            // (host publications and GPU values); naming it keeps both timelines
            // distinguishable in a GPU capture.
            if (auto *host_fence = evt->mirror_fence()) {
                static constexpr wchar_t suffix[] = L" (completion mirror)";
                vstd::vector<wchar_t> host_vec = vec;
                host_vec.back() = L' ';
                for (auto c : suffix) {
                    host_vec.emplace_back(c);
                    if (c == L'\0') { break; }
                }
                host_fence->SetName(host_vec.data());
            }
        } break;
        case Tag::SHADER: {
            reinterpret_cast<ComputeShader *>(resource_handle)->pso()->SetName(vec.data());
        } break;
        case Tag::RASTER_SHADER: {
            // reinterpret_cast<RasterShader *>(resource_handle)->pso()->SetName(vec.data());
        } break;
        case Tag::SWAP_CHAIN: {
            size_t back_buffer = 0;
            for (auto &&i : reinterpret_cast<LCSwapChain *>(resource_handle)->render_targets) {
                luisa::vector_resize(vec, name.size());
                vec.push_back(L'_');
                auto num = vstd::to_string(back_buffer);
                for (auto &&i : num) {
                    vec.push_back(i);
                }
                vec.push_back(0);
                i.GetResource()->SetName(vec.data());
                back_buffer += 1;
            }
        } break;
        default: {
            LUISA_WARNING("Unknown resource tag.");
        } break;
    }
}

[[nodiscard]] SparseTextureCreationInfo LCDevice::create_sparse_texture(
    PixelFormat format, uint dimension,
    uint width, uint height, uint depth,
    uint mipmap_levels, bool simultaneous_access) noexcept {
    bool allow_uav = !is_block_compressed(format);
    SparseTextureCreationInfo info;
    auto res = new SparseTexture(
        &native_device,
        width,
        height,
        TextureBase::ToGFXFormat(format),
        (TextureDimension)dimension,
        depth,
        mipmap_levels,
        allow_uav,
        simultaneous_access);
    info.handle = resource_to_handle(res);
    info.native_handle = res->GetResource();
    // `D3D12_SUBRESOURCE_TILING::WidthInTiles` is a *grid count*, never a texel
    // shape: report the native texel/block shape of one 64 KiB tile (read back
    // from `GetResourceTiling` and validated by `SparseTexture`), so the public
    // tile-region planner addresses the same grid the driver does.
    info.tile_size = res->TileShape();
    info.tile_size_bytes = D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES;
    return info;
}
void LCDevice::destroy_sparse_texture(uint64_t handle) noexcept {
    delete reinterpret_cast<SparseTexture *>(handle);
}

SparseBufferCreationInfo LCDevice::create_sparse_buffer(const Type *element, size_t elem_count) noexcept {
    SparseBufferCreationInfo info{};
    SparseBuffer *res;
    if (element->is_custom()) {
        if (element == Type::of<IndirectKernelDispatch>()) {
            info.element_stride = ComputeShader::kDispatchIndirectStride;
            info.total_size_bytes = 4 + info.element_stride * elem_count;
            res = new SparseBuffer(&native_device, info.total_size_bytes);
        } else {
            LUISA_ERROR("Un-known custom type in dx-backend.");
        }
    } else {
        info.total_size_bytes = element->size() * elem_count;
        res = new SparseBuffer(
            &native_device,
            info.total_size_bytes);
        info.element_stride = element->size();
    }
    info.handle = resource_to_handle(res);
    info.native_handle = res->GetResource();
    info.tile_size_bytes = D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES;
    return info;
}
void LCDevice::destroy_sparse_buffer(uint64_t handle) noexcept {
    delete reinterpret_cast<SparseBuffer *>(handle);
}
void LCDevice::update_sparse_resources(
    uint64_t stream_handle,
    luisa::vector<SparseUpdateTile> &&update_cmds) noexcept {
    auto queue = reinterpret_cast<CmdQueueBase *>(stream_handle);

    if (queue->tag() != CmdQueueTag::MainCmd) [[unlikely]] {
        LUISA_ERROR("sparse-texture update not allowed in Direct-Storage.");
    }
    auto &queue_ptr = static_cast<LCCmdBuffer *>(queue)->queue;
    UpdateTileTracker tile_tracker;
    // Every sparse texture this update touches records the (fence, value) the
    // queue signals after executing the recorded UpdateTileMappings batch, so a
    // download COPY queue can wait the exact mapping transaction instead of
    // trusting the record-time residency bitmap.
    luisa::vector<SparseTexture *> touched_textures;
    auto note_texture = [&touched_textures](SparseTexture *tex) {
        for (auto *entry : touched_textures) {
            if (entry == tex) { return; }
        }
        touched_textures.emplace_back(tex);
    };
    // Collect the touched textures and arm their "mapping in progress" state
    // *before* any residency bit flips: from then until the token of the
    // submission below is recorded, a concurrent sparse download of the resource
    // must not treat the bitmap as readable (`_mapping_in_progress` is what closes
    // that window; without it a download could see "mapped" without the token of
    // the transaction that mapped it).
    for (auto &&i : update_cmds) {
        luisa::visit(
            [&]<typename T>(T const &t) {
                if constexpr (std::is_same_v<T, SparseTextureMapOperation> ||
                              std::is_same_v<T, SparseTextureUnMapOperation>) {
                    note_texture(reinterpret_cast<SparseTexture *>(i.handle));
                } else {
                    (void)t;
                }
            },
            i.operations);
    }
    for (auto *tex : touched_textures) {
        if (tex != nullptr) { tex->begin_mapping_submission(); }
    }
    for (auto &&i : update_cmds) {
        luisa::visit(
            [&]<typename T>(T const &t) {
                if constexpr (std::is_same_v<T, SparseTextureMapOperation>) {
                    auto tex = reinterpret_cast<SparseTexture *>(i.handle);
                    tex->AllocateTile(t.start_tile, t.tile_count, t.mip_level, t.allocated_heap, &tile_tracker);
                } else if constexpr (std::is_same_v<T, SparseBufferMapOperation>) {
                    auto buffer = reinterpret_cast<SparseBuffer *>(i.handle);
                    buffer->AllocateTile(t.start_tile, t.tile_count, t.allocated_heap, &tile_tracker);
                } else if constexpr (std::is_same_v<T, SparseTextureUnMapOperation>) {
                    auto tex = reinterpret_cast<SparseTexture *>(i.handle);
                    tex->DeAllocateTile(t.start_tile, t.tile_count, t.mip_level, &tile_tracker);
                } else {
                    auto buffer = reinterpret_cast<SparseBuffer *>(i.handle);
                    buffer->DeAllocateTile(t.start_tile, t.tile_count, &tile_tracker);
                }
            },
            i.operations);
    }
    tile_tracker.update(queue_ptr.queue(), D3D12_TILE_MAPPING_FLAG_NONE);
    auto mapping_value = queue_ptr.signal();
    for (auto *tex : touched_textures) {
        tex->record_mapping_submission(queue_ptr.cmd_fence(), mapping_value);
    }
}

ResourceCreationInfo LCDevice::allocate_sparse_buffer_heap(size_t byte_size) noexcept {
    auto heap = reinterpret_cast<SparseHeap *>(vengine_malloc(sizeof(SparseHeap)));
    heap->allocation = native_device.default_allocator->AllocateBufferHeap(&native_device, "sparse buffer heap", byte_size, D3D12_HEAP_TYPE_DEFAULT, &heap->heap, &heap->offset, D3D12_HEAP_FLAG_NONE, true);
    heap->size_bytes = byte_size;
    ResourceCreationInfo r{};
    r.handle = reinterpret_cast<uint64>(heap);
    r.native_handle = heap->heap;
    return r;
}
void LCDevice::deallocate_sparse_buffer_heap(uint64_t handle) noexcept {
    auto heap = reinterpret_cast<SparseHeap *>(handle);
    native_device.default_allocator->Release(heap->allocation);
    vengine_free(heap);
}
ResourceCreationInfo LCDevice::allocate_sparse_texture_heap(size_t byte_size) noexcept {
    auto heap = reinterpret_cast<SparseHeap *>(vengine_malloc(sizeof(SparseHeap)));
    heap->allocation = native_device.default_allocator->AllocateTextureHeap(&native_device, "sparse texture heap", byte_size, &heap->heap, &heap->offset, false, D3D12_HEAP_FLAG_NONE, true);
    heap->size_bytes = byte_size;
    ResourceCreationInfo r{};
    r.handle = reinterpret_cast<uint64>(heap);
    r.native_handle = heap->heap;
    return r;
}

void LCDevice::deallocate_sparse_texture_heap(uint64_t handle) noexcept {
    deallocate_sparse_buffer_heap(handle);
}

  uint LCDevice::compute_warp_size() const noexcept {
      return native_device.wave_size();
  }

  SubgroupCapabilities LCDevice::query_subgroup_capabilities() const noexcept {
      SubgroupCapabilities caps{};
      auto const &feature_check = native_device.feature_check;
      auto bounds = dx_subgroup_detail::query_wave_bounds(feature_check);
      if (!bounds.supported) { return caps; }
      caps.supported = true;
      caps.min_size = bounds.min_lanes;
      caps.max_size = bounds.max_lanes;
      auto default_size = native_device.prefers_default_wave32() ?
                              32u :
                              bounds.max_lanes;
      if (default_size < caps.min_size) { default_size = caps.min_size; }
      if (default_size > caps.max_size) { default_size = caps.max_size; }
      caps.default_size = default_size;
        auto features = SubgroupFeatureFlags::Basic |
                        SubgroupFeatureFlags::Vote |
                        SubgroupFeatureFlags::Arithmetic |
                        SubgroupFeatureFlags::Ballot |
                        SubgroupFeatureFlags::Shuffle |
                        SubgroupFeatureFlags::ShuffleRelative |
                        SubgroupFeatureFlags::Quad;
        if (feature_check.wave_operation_supported()) {
            // SM 6.0+ wave intrinsics are stage-legal in vs/ps/cs as well; the
            // legacy HLSL raster route and the native DXIL raster stages can both
            // use subgroup/subgroup-quad operations (quad ops are pixel-shader only).
            features |= SubgroupFeatureFlags::RasterStages;
        }
      auto shader_model = static_cast<uint32_t>(feature_check.highest_shader_model());
      if (shader_model >= 0x66u) { features |= SubgroupFeatureFlags::SizeControl; }
      if (shader_model >= 0x65u) {
          features |= SubgroupFeatureFlags::MultiPrefix |
                      SubgroupFeatureFlags::Partitioned;
      }
      if (shader_model >= 0x67u) { features |= SubgroupFeatureFlags::QuadVote; }
      if (feature_check.native_16bit_supported()) {
          features |= SubgroupFeatureFlags::ExtendedTypesInt16 |
                      SubgroupFeatureFlags::ExtendedTypesFloat16;
      }
      if (feature_check.native_8bit_supported()) {
          features |= SubgroupFeatureFlags::ExtendedTypesInt8;
      }
      features |= SubgroupFeatureFlags::ExtendedTypesInt64 |
                  SubgroupFeatureFlags::ExtendedTypesFloat64;
      caps.features = features;
      return caps;
  }

uint64_t LCDevice::memory_granularity() const noexcept {
    // should be 64kb
    static_assert(D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES == D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);
    return D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
}

LUISA_EXPORT_API DeviceInterface *create(Context &&c, DeviceConfig const *settings) {
    return new LCDevice(std::move(c), settings);
}

LUISA_EXPORT_API void destroy(DeviceInterface *device) {
    delete static_cast<LCDevice *>(device);
}

luisa::string LCDevice::query(luisa::string_view property) noexcept {
    if (property == "dsl_raster_jit") {
#ifdef LUISA_ENABLE_XIR
        return "true";
#else
        return "false";
#endif
    }
    using Execution = luisa::compute::DeviceExecutionInfo;
    // The CUDA capability schema is answered only by the CUDA backend. A non-CUDA
    // device returns an empty reply (decode -> nullopt = conservative), without
    // warning about an unknown property.
    if (property == cuda_capabilities_query_name) { return {}; }
    if (property == Execution::query_name) {
        return Execution{.model = Execution::Model::GPU,
                         .independent_procedural_bounds = hardware_raytracing_available() && !use_fallback_rtx(),
                         .batch_copy_cmd = true,
                         .stream_signal_event_cmd = true}.encode();
    }
    if (property == "device_name") {
        return "dx";
    }
    if (property == luisa::compute::DeviceMemoryInfo::query_name) {
        luisa::compute::DeviceMemoryInfo info;
        info.blas_allocation_alignment_bytes = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
        auto device = native_device.device.Get();
        // A linked adapter has separate node budgets. Do not attribute the
        // first node's usage to the entire rendering device.
        if (device && device->GetNodeCount() == 1u) {
            auto luid = std::bit_cast<uint64_t>(device->GetAdapterLuid());
            DXGI_ADAPTER_DESC1 desc{};
            if (luisa::compute::detail::query_dxgi_memory(info, luid, native_device.adapter.Get(), desc)) {
                if (desc.DedicatedVideoMemory) { info.total_bytes = desc.DedicatedVideoMemory; }
                D3D12_FEATURE_DATA_ARCHITECTURE arch{};
                if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE, &arch, sizeof(arch)))) {
                    info.discrete_host_mapping = !arch.UMA && desc.DedicatedVideoMemory && desc.SharedSystemMemory;
                }
            }
        }
        return info.encode();
    }
    if (property == "dx_cluster_acceleration_structure") {
        return native_device.feature_check.cluster_acceleration_structure_supported() &&
                       native_device.raytracing2 ?
                   "1" :
                   "0";
    }
    if (property == "buffer_device_address") {
        return "true";
    }
    if (property == "raster_barycentrics") {
        return native_device.feature_check.barycentrics_supported() ? "true" : "false";
    }
    if (property == "shader_float16") { return native_device.feature_check.native_16bit_supported() ? "true" : "false"; }
    if (property == "ray_query") { return !_use_fallback_rtx && hardware_raytracing_available() ? "true" : "false"; }
    if (property == "max_color_attachments") { return luisa::format("{}", D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT); }
    if (property == "conservative_raster") { return native_device.feature_check.conservative_raster_supported() ? "true" : "false"; }
    if (property == "depth_clamp" || property == "fill_mode_non_solid" || property == "sample_rate_shading" ||
        property == "geometry_shader" || property == "vertex_pipeline_stores_and_atomics" ||
        property == "fragment_stores_and_atomics") { return "true"; }
    if (property == "shader_bfloat16") {
        // M4d-2: the native XIR-to-DXIL compiler serves BF16 in software on top of
        // the 16-bit register the payload already uses (`i16`, widened to binary32 for
        // every arithmetic/math operation and narrowed back once), so it needs nothing
        // but the SM 6.2+ 16-bit capability every target here has.
    #ifdef LC_NO_HLSL_BUILTIN
        return native_device.feature_check.native_16bit_supported() ? "true"
                                                                   : "false";
    #else
        return "true";
    #endif
    }
    LUISA_WARNING_WITH_LOCATION("Unknown device property '{}'.", property);
    return {};
}

}// namespace lc::dx

#include "../common/export_version.inl.h"
