// Texture Compression Test
// Demonstrates BC6H and BC7 texture compression using compute shaders.
// Block compression reduces memory bandwidth and storage requirements.
//
// Features demonstrated:
// - BC6H (HDR) texture compression
// - BC7 (LDR with alpha) texture compression
// - Compressed texture sampling via bindless arrays
// - Reconstructed quality, measured as PSNR against the source image
//
// Every backend that is expected to implement `TexCompressExt` must provide it:
// the extension is a required feature of `dx`, `cuda`, `metal` and `fallback`, and
// only a backend that does not implement it at all (`vk`, `remote`) skips the
// test.

#include "ut/ut.hpp"
#include "test_device.h"

#include <cmath>
#include <cstddef>

#include <luisa/runtime/stream.h>
#include <luisa/runtime/image.h>
#include <luisa/runtime/shader.h>
#include <luisa/dsl/syntax.h>
#include <stb/stb_image.h>
#include <stb/stb_image_write.h>
#include <luisa/backends/ext/tex_compress_ext.h>
#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/runtime/context.h>
#include <luisa/core/stl/filesystem.h>

#include <filesystem>

using namespace luisa;
using namespace luisa::compute;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

/// Peak signal-to-noise ratio of `channels` components starting at `first_channel`
/// of two 8-bit RGBA images. Both spans hold `width * height * 4` bytes.
[[nodiscard]] double image_psnr(luisa::span<const std::byte> reference,
                                luisa::span<const std::byte> reconstructed,
                                uint channels, uint first_channel = 0u) noexcept {
    if (reference.empty() || reference.size() != reconstructed.size()) { return 0.0; }
    auto squared_error = 0.0;
    auto sample_count = size_t{0u};
    for (auto i = size_t{0u}; i + 3u < reference.size(); i += 4u) {
        for (auto c = 0u; c < channels; ++c) {
            auto a = static_cast<double>(std::to_integer<uint8_t>(reference[i + first_channel + c]));
            auto b = static_cast<double>(std::to_integer<uint8_t>(reconstructed[i + first_channel + c]));
            squared_error += (a - b) * (a - b);
            ++sample_count;
        }
    }
    if (sample_count == 0u) { return 0.0; }
    auto mse = squared_error / static_cast<double>(sample_count);
    if (mse <= 0.0) { return 99.0; }// identical images
    return 10.0 * std::log10(255.0 * 255.0 / mse);
}

[[nodiscard]] bool output_has_variation(luisa::span<const std::byte> pixels) noexcept {
    if (pixels.size() < 8u) { return false; }
    auto r = pixels[0u];
    auto g = pixels[1u];
    auto b = pixels[2u];
    for (auto i = 4u; i + 2u < pixels.size(); i += 4u) {
        if (pixels[i + 0u] != r || pixels[i + 1u] != g || pixels[i + 2u] != b) {
            return true;
        }
    }
    return false;
}

}// namespace

void test_texture_compress(Device &device) {
    auto tex_ext = device.extension<TexCompressExt>();
    if (tex_ext == nullptr) {
        // `dx`, `cuda`, `metal` and `fallback` are required to implement the
        // extension; only a backend without a texture-compression implementation
        // may skip the test.
        auto backend = luisa::string_view{device.backend_name()};
        auto required = backend == "dx" || backend == "cuda" ||
                        backend == "metal" || backend == "fallback";
        boost::ut::expect(!required)
            << "backend '" << luisa::string{backend}
            << "' must provide TexCompressExt";
        LUISA_INFO("Skipping texture-compression test: backend '{}' does not provide "
                   "TexCompressExt.",
                   backend);
        return;
    }
    auto builtin_status = tex_ext->check_builtin_shader();
    boost::ut::expect(builtin_status == TexCompressExt::Result::Success) << "Texture-compression builtins are unavailable.";
    if (builtin_status != TexCompressExt::Result::Success) {
        return;
    }

    Stream stream = device.create_stream();

    // Load source image
    auto image_width = 0;
    auto image_height = 0;
    auto image_channels = 0;
    auto image_path = luisa::filesystem::path{__FILE__}.parent_path().parent_path().parent_path() / "logo.png";
    auto image_pixels = stbi_load(image_path.string().c_str(), &image_width, &image_height, &image_channels, 4);
    boost::ut::expect(image_pixels != nullptr) << "Failed to load texture-compression source image " << image_path.string() << ".";
    if (image_pixels == nullptr) {
        return;
    }
    boost::ut::expect(static_cast<bool>(image_width > 0 && image_height > 0)) << "Texture-compression source image has invalid dimensions.";
    auto resolution = make_uint2(image_width, image_height);
    auto source_bytes = luisa::span<const std::byte>{
        reinterpret_cast<const std::byte *>(image_pixels),
        static_cast<size_t>(image_width) * static_cast<size_t>(image_height) * 4u};

    // Create images for different compression formats
    Image<float> byte4_image{device.create_image<float>(PixelStorage::BYTE4, resolution)};
    Image<float> bc6h_image{device.create_image<float>(PixelStorage::BC6, resolution)};
    Image<float> bc7_image{device.create_image<float>(PixelStorage::BC7, resolution)};
    Buffer<uint> bc6h_buffer{device.create_buffer<uint>(bc6h_image.view().size_bytes() / sizeof(uint))};
    Buffer<uint> bc7_buffer{device.create_buffer<uint>(bc7_image.view().size_bytes() / sizeof(uint))};
    stream << byte4_image.copy_from(source_bytes) << synchronize();

    // Compress to BC6H format (HDR, no alpha)
    Clock clk;
    auto bc6h_status = tex_ext->compress_bc6h(stream, byte4_image, bc6h_buffer);
    boost::ut::expect(bc6h_status == TexCompressExt::Result::Success) << "BC6H compression failed.";
    if (bc6h_status != TexCompressExt::Result::Success) {
        stbi_image_free(image_pixels);
        return;
    }
    stream << synchronize();
    auto compress_time = clk.toc();
    LUISA_INFO("Compress BC6 {}x{} image spend {} ms", resolution.x, resolution.y, compress_time);

    // Compress to BC7 format (LDR with alpha)
    clk.tic();
    auto bc7_status = tex_ext->compress_bc7(stream, byte4_image, bc7_buffer, 0 /*No need alpha channel*/);
    boost::ut::expect(bc7_status == TexCompressExt::Result::Success) << "BC7 compression failed.";
    if (bc7_status != TexCompressExt::Result::Success) {
        stbi_image_free(image_pixels);
        return;
    }
    stream << synchronize();
    compress_time = clk.toc();
    LUISA_INFO("Compress BC7 {}x{} image spend {} ms", resolution.x, resolution.y, compress_time);

    // Setup bindless array for compressed texture sampling
    BindlessArray array = device.create_bindless_array(2u);
    constexpr auto bc6h_image_index = 0u;
    constexpr auto bc7_image_index = 1u;
    array.emplace_on_update(bc6h_image_index, bc6h_image, Sampler::linear_linear_mirror());
    array.emplace_on_update(bc7_image_index, bc7_image, Sampler::linear_linear_mirror());
    stream << array.update() << synchronize();

    // Kernel to display compressed texture
    Kernel2D present_kernel = [&](UInt i) noexcept {
        Var coord = dispatch_id().xy();
        byte4_image->write(coord, make_float4(array->tex2d(i)->read(coord).xyz(), 1.0f));
    };
    auto present_shader = device.compile(present_kernel);

    // Decompress and save results. The source pixels stay alive until the quality
    // of every reconstruction has been measured.
    luisa::vector<std::byte> host_image(byte4_image.view().size_bytes());
    stream
        << bc7_image.copy_from(bc7_buffer.view())
        << present_shader(bc7_image_index).dispatch(resolution)
        << byte4_image.copy_to(luisa::span{host_image})
        << synchronize();
    boost::ut::expect(output_has_variation(luisa::span<const std::byte>{host_image})) << "BC7 decompression produced a constant image.";
    auto bc7_psnr = image_psnr(source_bytes, luisa::span<const std::byte>{host_image}, 3u);
    LUISA_INFO("BC7 (alphaImportance = 0) reconstruction PSNR: {:.2f} dB", bc7_psnr);
    boost::ut::expect(bc7_psnr >= 32.0)
        << "BC7 reconstruction quality is too low: " << bc7_psnr << " dB < 32 dB";
    stbi_write_png("test_bc7_compress.png", resolution.x, resolution.y, 4, host_image.data(), 0);

    stream
        << bc6h_image.copy_from(bc6h_buffer.view())
        << present_shader(bc6h_image_index).dispatch(resolution)
        << byte4_image.copy_to(luisa::span{host_image})
        << synchronize();
    boost::ut::expect(output_has_variation(luisa::span<const std::byte>{host_image})) << "BC6H decompression produced a constant image.";
    auto bc6h_psnr = image_psnr(source_bytes, luisa::span<const std::byte>{host_image}, 3u);
    LUISA_INFO("BC6H reconstruction PSNR: {:.2f} dB", bc6h_psnr);
    boost::ut::expect(bc6h_psnr >= 28.0)
        << "BC6H reconstruction quality is too low: " << bc6h_psnr << " dB < 28 dB";
    stbi_write_png("test_bc6h_compress.png", resolution.x, resolution.y, 4, host_image.data(), 0);

    stbi_image_free(image_pixels);

    // ---- BC7 with an alpha-importance of 1 -------------------------------
    // A synthetic RGBA image whose alpha varies independently of the colour
    // channels: the encoder has to keep both the colour and the alpha accurate,
    // which is what modes 5 and 7 (and the alpha term of the error metric) are
    // for.
    constexpr auto alpha_resolution = 64u;
    auto alpha_source = luisa::vector<std::byte>(alpha_resolution * alpha_resolution * 4u);
    for (auto y = 0u; y < alpha_resolution; ++y) {
        for (auto x = 0u; x < alpha_resolution; ++x) {
            auto index = (y * alpha_resolution + x) * 4u;
            auto r = static_cast<uint8_t>((x * 255u) / (alpha_resolution - 1u));
            auto g = static_cast<uint8_t>((y * 255u) / (alpha_resolution - 1u));
            auto b = static_cast<uint8_t>(((x ^ y) * 255u) / (alpha_resolution - 1u));
            // A gradient alpha with a hard step, so the block either needs a
            // second subset or an independent alpha index stream.
            auto a = static_cast<uint8_t>(x < alpha_resolution / 2u ?
                                              (64u + (y * 128u) / (alpha_resolution - 1u)) :
                                              255u);
            alpha_source[index + 0u] = static_cast<std::byte>(r);
            alpha_source[index + 1u] = static_cast<std::byte>(g);
            alpha_source[index + 2u] = static_cast<std::byte>(b);
            alpha_source[index + 3u] = static_cast<std::byte>(a);
        }
    }
    auto alpha_extent = make_uint2(alpha_resolution, alpha_resolution);
    Image<float> alpha_source_image{device.create_image<float>(PixelStorage::BYTE4, alpha_extent)};
    Image<float> alpha_bc7_image{device.create_image<float>(PixelStorage::BC7, alpha_extent)};
    Image<float> alpha_result_image{device.create_image<float>(PixelStorage::BYTE4, alpha_extent)};
    Buffer<uint> alpha_bc7_buffer{device.create_buffer<uint>(alpha_bc7_image.view().size_bytes() / sizeof(uint))};
    stream << alpha_source_image.copy_from(luisa::span<const std::byte>{alpha_source}) << synchronize();
    auto alpha_status = tex_ext->compress_bc7(stream, alpha_source_image, alpha_bc7_buffer, 1.0f);
    boost::ut::expect(alpha_status == TexCompressExt::Result::Success)
        << "BC7 compression with alpha failed.";
    if (alpha_status == TexCompressExt::Result::Success) {
        stream << synchronize();
        // A dedicated present kernel that keeps the decoded alpha instead of
        // forcing it to 1.
        BindlessArray alpha_array = device.create_bindless_array(1u);
        alpha_array.emplace_on_update(0u, alpha_bc7_image, Sampler::linear_linear_mirror());
        stream << alpha_array.update() << synchronize();
        auto present_rgba = device.compile(
            Kernel2D{[&](UInt i) noexcept {
                Var coord = dispatch_id().xy();
                alpha_result_image->write(coord, alpha_array->tex2d(i)->read(coord));
            }});
        luisa::vector<std::byte> alpha_host(alpha_result_image.view().size_bytes());
        stream
            << alpha_bc7_image.copy_from(alpha_bc7_buffer.view())
            << present_rgba(0u).dispatch(alpha_extent)
            << alpha_result_image.copy_to(luisa::span{alpha_host})
            << synchronize();
        auto alpha_psnr = image_psnr(luisa::span<const std::byte>{alpha_source},
                                    luisa::span<const std::byte>{alpha_host}, 4u);
        auto alpha_only_psnr = image_psnr(luisa::span<const std::byte>{alpha_source},
                                         luisa::span<const std::byte>{alpha_host}, 1u, 3u);
        LUISA_INFO("BC7 (alphaImportance = 1) reconstruction PSNR: {:.2f} dB RGBA "
                   "({:.2f} dB alpha)",
                   alpha_psnr, alpha_only_psnr);
        boost::ut::expect(alpha_psnr >= 30.0)
            << "BC7 RGBA reconstruction quality is too low: " << alpha_psnr
            << " dB < 30 dB";
        boost::ut::expect(alpha_only_psnr >= 30.0)
            << "BC7 alpha channel reconstruction quality is too low: " << alpha_only_psnr
            << " dB < 30 dB";
    }
}

int main(int argc, char *argv[]) {
    auto dc = luisa::test::create_device_from_ut(argc, argv);
    if (!dc) {
        return 0;
    }
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));

    auto &device = dc->device;
    test_texture_compress(device);
}