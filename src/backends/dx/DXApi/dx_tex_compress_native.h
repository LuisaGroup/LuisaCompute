#pragma once

#ifdef LUISA_ENABLE_XIR

#include <mutex>
#include <luisa/backends/ext/tex_compress_ext.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/image.h>
#include <luisa/runtime/shader.h>
#include <luisa/runtime/stream.h>

namespace lc::dx {

class LCDevice;

// Native XIR -> DXIL BC6H/BC7 block compressor.
//
// Both compressing kernels are ordinary LuisaCompute DSL kernels compiled through
// the *native* pipeline (`Device::compile`), so the texture-compression feature
// keeps the strict XIR profile: no HLSL source, no `.hlsl`/`.bytes` artifact and no
// external DXC compiler, validator or driver blob takes part.
//
// The compressor holds a non-owning `luisa::compute::Device` *alias* of the
// backend interface, exactly like `lc::fallback_rtx::FallbackRtxDevice`: the alias
// owns nothing (the deleter is a no-op) and it only ever forwards runtime calls to
// the interface that owns it. `LCDevice::exts` is declared *after*
// `LCDevice::native_device`, so the extension - and with it both shaders - is
// destroyed before the native device, which is what keeps the alias valid for the
// whole lifetime of this object.
//
// The two shaders are compiled lazily, under a mutex, on the first request:
// `check_builtin_shader()` compiles both and reports whether they are usable, and
// a compress call compiles only the one it needs. A compile failure is reported as
// `Result::Failed`; nothing here aborts.
class DxNativeTexCompressor {

public:
    using Result = luisa::compute::TexCompressExt::Result;

    explicit DxNativeTexCompressor(LCDevice *device) noexcept;
    ~DxNativeTexCompressor() noexcept = default;

    DxNativeTexCompressor(DxNativeTexCompressor const &) = delete;
    DxNativeTexCompressor &operator=(DxNativeTexCompressor const &) = delete;
    DxNativeTexCompressor(DxNativeTexCompressor &&) = delete;
    DxNativeTexCompressor &operator=(DxNativeTexCompressor &&) = delete;

    // Compiles (once) the BC6H and BC7 kernels and answers whether both handles
    // are valid, i.e. whether the native pipeline produced a usable shader for
    // each format.
    [[nodiscard]] Result check_builtin_shader() noexcept;

    [[nodiscard]] Result compress_bc6h(luisa::compute::Stream &stream,
                                       luisa::compute::ImageView<float> const &src,
                                       luisa::compute::BufferView<uint> const &result) noexcept;

    [[nodiscard]] Result compress_bc7(luisa::compute::Stream &stream,
                                      luisa::compute::ImageView<float> const &src,
                                      luisa::compute::BufferView<uint> const &result,
                                      float alpha_importance) noexcept;

private:
    [[nodiscard]] bool ensure_bc6h() noexcept;
    [[nodiscard]] bool ensure_bc7() noexcept;

private:
    luisa::compute::Device _device;
    std::mutex _mutex;
    luisa::compute::Shader2D<luisa::compute::Image<float>, luisa::compute::Buffer<uint>,
                             uint, uint>
        _bc6h_shader;
    luisa::compute::Shader2D<luisa::compute::Image<float>, luisa::compute::Buffer<uint>,
                             uint, uint, float>
        _bc7_shader;
};

}// namespace lc::dx

#endif// LUISA_ENABLE_XIR