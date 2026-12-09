// Direct-storage decompression integration test.
// This test covers extension discovery, GDeflate-to-image decompression, and readback.
//
// Two input modes:
//   * `--input <file.gdeflate>` decompresses an externally produced file (the
//     original contract of this test; combine with `--compare` for a reference
//     image check).
//   * Without `--input`, a backend that advertises `DStorageCompression::GDeflate`
//     synthesizes its own input through `DStorageExt::compress()` and verifies
//     the decompressed image against the source, so the decompression path stays
//     covered by a plain `xmake run test_dstorage_decompression <backend>`.

#include "ut/ut.hpp"
#include "test_device.h"

#include <algorithm>
#include <cstring>
#include <fstream>

#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/image.h>
#include <luisa/core/logging.h>
#include <luisa/runtime/event.h>
#include <luisa/backends/ext/dstorage_ext.hpp>
#include "reference_image.h"
#include <luisa/core/clock.h>
#include <luisa/core/stl/filesystem.h>

#include <filesystem>

using namespace luisa;
using namespace luisa::compute;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

constexpr uint32_t kWidth = 4096u;
constexpr uint32_t kHeight = 4096u;

[[nodiscard]] uint8_t pattern_byte(size_t i) noexcept {
    auto v = static_cast<uint32_t>(i) * 2654435761u + 0x9e3779b9u;
    return static_cast<uint8_t>((v >> 13u) ^ v);
}

/// The pitch-aligned source layout the direct-storage contract requires for a
/// texture destination (`dstorage_ext.hpp`), plus the tightly packed pixel data
/// the destination image is expected to hold.
[[nodiscard]] luisa::vector<uint8_t> make_padded_source(
    PixelStorage storage, uint32_t width, uint32_t height,
    luisa::vector<uint8_t> &tight) noexcept {
    auto pitch = dstorage_texture_row_pitch(storage, width);
    auto tight_row = pixel_storage_size(storage, make_uint3(width, 1u, 1u));
    tight.resize(tight_row * height);
    luisa::vector<uint8_t> padded(pitch * height, 0u);
    for (uint32_t y = 0; y < height; ++y) {
        for (size_t i = 0; i < tight_row; ++i) {
            auto v = pattern_byte(static_cast<size_t>(y) * tight_row + i);
            tight[static_cast<size_t>(y) * tight_row + i] = v;
            padded[static_cast<size_t>(y) * pitch + i] = v;
        }
    }
    return padded;
}

/// One payload of the cross-backend interoperability check: the source bytes
/// (pitch-aligned for a texture) and the bytes the destination must hold.
struct InteropPayload {
    luisa::string label;
    PixelStorage storage{PixelStorage::BYTE1};// BYTE1 means "buffer destination"
    uint32_t width{0u};
    uint32_t height{0u};
    luisa::vector<uint8_t> source;
    luisa::vector<uint8_t> expected;
};

/// A 200 KiB buffer: a highly compressible first half followed by an
/// incompressible one, so the stream spans several 64 KiB GDeflate tiles and
/// contains both entropy-coded and non-compressed blocks.
[[nodiscard]] InteropPayload make_interop_buffer_payload() noexcept {
    constexpr size_t kTotal = 200u * 1024u;
    constexpr size_t kHalf = kTotal / 2u;
    InteropPayload payload;
    payload.label = "buffer_200KiB";
    payload.source.resize(kTotal);
    payload.expected.resize(kTotal);
    for (size_t i = 0; i < kHalf; ++i) {
        payload.source[i] = static_cast<uint8_t>((i / 7u) & 0x0fu);
    }
    for (size_t i = kHalf; i < kTotal; ++i) {
        payload.source[i] = pattern_byte(i);
    }
    payload.expected = payload.source;
    return payload;
}

/// A texture payload in the 256-byte-aligned source layout the compressed
/// direct-storage path requires.
[[nodiscard]] InteropPayload make_interop_texture_payload(PixelStorage storage,
                                                          uint32_t width,
                                                          uint32_t height) noexcept {
    InteropPayload payload;
    payload.label = luisa::format("texture_{}x{}", width, height);
    payload.storage = storage;
    payload.width = width;
    payload.height = height;
    auto pitch = dstorage_texture_row_pitch(storage, width);
    auto tight_row = pixel_storage_size(storage, make_uint3(width, 1u, 1u));
    auto rows = dstorage_texture_row_count(storage, height);
    payload.source.assign(pitch * rows, 0u);
    payload.expected.resize(tight_row * rows);
    for (size_t y = 0; y < rows; ++y) {
        for (size_t i = 0; i < tight_row; ++i) {
            auto v = pattern_byte(y * tight_row + i);
            payload.expected[y * tight_row + i] = v;
            payload.source[y * pitch + i] = v;
        }
    }
    return payload;
}

/// Compress `payload` with `compressor` (the *other* backend's codec) and decode
/// it with `reader` on `reader_device`; the decompressed bytes must match.
[[nodiscard]] bool cross_backend_direction(Device &reader_device,
                                           DStorageExt &reader,
                                           DStorageExt &compressor,
                                           InteropPayload const &payload,
                                           luisa::string_view what) noexcept {
    luisa::vector<std::byte> compressed;
    compressor.compress(payload.source.data(), payload.source.size(),
                        DStorageCompression::GDeflate,
                        DStorageCompressionQuality::Default, compressed);
    if (compressed.empty()) {
        boost::ut::expect(false)
            << luisa::format("cross-backend {}: compress() produced no stream", what);
        return false;
    }
    auto path = std::filesystem::temp_directory_path() /
                luisa::format("test_dstorage_interop_{}.gdeflate", payload.label);
    {
        std::ofstream out{path, std::ios::binary | std::ios::trunc};
        out.write(reinterpret_cast<const char *>(compressed.data()),
                  static_cast<std::streamsize>(compressed.size()));
    }
    auto stream = reader.create_stream();
    auto file = reader.open_file(path.string());
    if (!static_cast<bool>(file)) {
        boost::ut::expect(false)
            << luisa::format("cross-backend {}: could not open the compressed file", what);
        return false;
    }
    auto compute_stream = reader_device.create_stream();
    luisa::vector<uint8_t> got;
    if (payload.storage == PixelStorage::BYTE1) {
        auto buffer = reader_device.create_buffer<uint8_t>(payload.expected.size());
        stream << file.copy_to(buffer, DStorageCompression::GDeflate) << synchronize();
        got.resize(payload.expected.size());
        compute_stream << buffer.copy_to(luisa::span{got}) << synchronize();
    } else {
        auto image = reader_device.create_image<float>(
            payload.storage, make_uint2(payload.width, payload.height));
        stream << file.copy_to(image, DStorageCompression::GDeflate) << synchronize();
        got.resize(image.view().size_bytes());
        compute_stream << image.copy_to(luisa::span{got}) << synchronize();
    }
    auto ok = got.size() == payload.expected.size() &&
              (got.empty() ||
               std::memcmp(got.data(), payload.expected.data(), got.size()) == 0);
    LUISA_INFO("cross-backend {}: {} byte(s) -> {} byte(s): {}.",
               what, payload.source.size(), compressed.size(), ok ? "OK" : "MISMATCH");
    boost::ut::expect(ok)
        << luisa::format("cross-backend GDeflate interop ({}) must reproduce the payload", what);
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return ok;
}

/// DX <-> VK GDeflate binary interoperability: the standard DirectStorage wire
/// format must be readable across backends, i.e. a stream produced by one
/// backend's codec must decode byte-exactly with the other backend's decoder.
/// Both directions run, over a multi-tile buffer and two textures.
void check_cross_backend_interop(Device &device, DStorageExt &ext,
                                 luisa::string_view program_path) noexcept {
    auto backend = luisa::string{device.backend_name()};
    luisa::string sibling;
    if (backend == "dx") {
        sibling = "vk";
    } else if (backend == "vk") {
        sibling = "dx";
    } else {
        return;// the cross-backend check only pairs DX with VK
    }
    if (!ext.supports_compression(DStorageCompression::GDeflate)) {
        LUISA_INFO("cross-backend interop: '{}' has no GDeflate codec; skipping.", backend);
        return;
    }
    // One Context per backend: the sibling device must be alive while its streams
    // read the streams produced by the current backend (declared before the device
    // so it is destroyed after it).
    Context sibling_context{program_path};
    // An uninstalled backend plugin aborts inside `create_device()`, so its
    // availability has to be checked first; the null guard below only covers a
    // backend that is installed but cannot create a device here.
    auto installed = sibling_context.installed_backends();
    if (std::find(installed.begin(), installed.end(), sibling) == installed.end()) {
        LUISA_INFO("cross-backend interop: '{}' backend is not installed; skipping.", sibling);
        return;
    }
    auto sibling_device = sibling_context.create_device(sibling);
    if (!sibling_device) {
        LUISA_INFO("cross-backend interop: '{}' device unavailable; skipping.", sibling);
        return;
    }
    auto *sibling_ext = sibling_device.extension<DStorageExt>();
    if (sibling_ext == nullptr ||
        !sibling_ext->supports_compression(DStorageCompression::GDeflate)) {
        LUISA_INFO("cross-backend interop: '{}' has no DStorage GDeflate support; skipping.",
                   sibling);
        return;
    }
    LUISA_INFO("cross-backend interop: '{}' <-> '{}' GDeflate streams.", backend, sibling);
    auto payloads = luisa::vector<InteropPayload>{};
    payloads.emplace_back(make_interop_buffer_payload());
    payloads.emplace_back(make_interop_texture_payload(PixelStorage::BYTE4, 100u, 64u));
    payloads.emplace_back(make_interop_texture_payload(PixelStorage::BC7, 128u, 128u));
    for (auto const &payload : payloads) {
        cross_backend_direction(sibling_device, *sibling_ext, ext, payload,
                                luisa::format("{}->{} {}", backend, sibling, payload.label));
        cross_backend_direction(device, ext, *sibling_ext, payload,
                                luisa::format("{}->{} {}", sibling, backend, payload.label));
    }
}

/// Full GDeflate round trip for one extent: synthesize the pitch-aligned source,
/// compress it with the backend's own codec, decompress it into a `width`x`height`
/// image and require the tightly packed pixels back byte for byte.
void check_gdeflate_round_trip(Device &device, DStorageExt &ext,
                               Stream &dstream, Stream &compute_stream,
                               PixelStorage storage,
                               uint32_t width, uint32_t height) noexcept {
    luisa::vector<uint8_t> expected;
    auto source = make_padded_source(storage, width, height, expected);
    luisa::vector<std::byte> compressed;
    ext.compress(source.data(), source.size(), DStorageCompression::GDeflate,
                 DStorageCompressionQuality::Default, compressed);
    auto path = std::filesystem::temp_directory_path() /
                luisa::format("test_dstorage_decompression_{}x{}.gdeflate",
                              width, height);
    {
        std::ofstream out{path, std::ios::binary | std::ios::trunc};
        out.write(reinterpret_cast<const char *>(compressed.data()),
                  static_cast<std::streamsize>(compressed.size()));
    }
    LUISA_INFO("GDeflate round trip {}x{}: {} byte(s) -> {} byte(s).",
               width, height, source.size(), compressed.size());
    auto file = ext.open_file(path.string());
    auto image = device.create_image<float>(storage, make_uint2(width, height));
    dstream << file.copy_to(image, DStorageCompression::GDeflate) << synchronize();
    luisa::vector<uint8_t> pixels(image.view().size_bytes());
    compute_stream << image.copy_to(luisa::span{pixels}) << synchronize();
    auto mismatches = size_t{0u};
    if (pixels.size() != expected.size()) {
        LUISA_ERROR("GDeflate round trip {}x{}: {} byte(s) read back, {} expected.",
                    width, height, pixels.size(), expected.size());
        mismatches = 1u;
    } else {
        for (size_t i = 0; i < pixels.size(); ++i) {
            if (pixels[i] != expected[i]) { ++mismatches; }
        }
        if (mismatches != 0u) {
            LUISA_ERROR("GDeflate round trip {}x{}: {} of {} byte(s) differ.",
                        width, height, mismatches, pixels.size());
        }
    }
    boost::ut::expect(mismatches == 0u)
        << luisa::format("GDeflate-compressed {}x{} texture read must reproduce "
                         "the source exactly",
                         width, height);
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

}// namespace

void test_dstorage_decompression(Device &device, luisa::string_view program_path) {

    auto opts = luisa::test::ImageTestOptions::parse(
        boost::ut::detail::cfg::largc,
        boost::ut::detail::cfg::largv);
    auto dstorage_ext = device.extension<DStorageExt>();
    if (dstorage_ext == nullptr) {
        LUISA_INFO("Skipping direct-storage decompression test: backend '{}' does not provide DStorageExt.", device.backend_name());
        return;
    }

    luisa::filesystem::path compressed_path;
    luisa::vector<uint8_t> expected_pixels;// set when we synthesized the input
    if (opts.input_path) {
        compressed_path = *opts.input_path;
        if (!luisa::filesystem::is_regular_file(compressed_path)) {
            boost::ut::expect(false) << "Missing direct-storage test input: " << compressed_path;
            return;
        }
    } else if (dstorage_ext->supports_compression(DStorageCompression::GDeflate)) {
        LUISA_INFO("test_dstorage_decompression: no --input given; generating a {}x{} "
                   "GDeflate file with the backend's own codec.",
                   kWidth, kHeight);
        auto source = make_padded_source(PixelStorage::BYTE4, kWidth, kHeight,
                                         expected_pixels);
        luisa::vector<std::byte> compressed;
        dstorage_ext->compress(source.data(), source.size(),
                               DStorageCompression::GDeflate,
                               DStorageCompressionQuality::Default, compressed);
        LUISA_INFO("GDeflate: {} byte(s) -> {} byte(s).", source.size(), compressed.size());
        compressed_path =
            std::filesystem::temp_directory_path() / "test_dstorage_decompression_generated.gdeflate";
        std::ofstream out{compressed_path, std::ios::binary | std::ios::trunc};
        out.write(reinterpret_cast<const char *>(compressed.data()),
                  static_cast<std::streamsize>(compressed.size()));
        out.close();
    } else {
        boost::ut::expect(false)
            << "Direct-storage decompression requires --input <file.gdeflate> "
               "(this backend does not provide a GDeflate compressor).";
        return;
    }

    auto dstorage_stream = dstorage_ext->create_stream();
    auto compressed_path_string = compressed_path.string();
    auto dstorage_file = dstorage_ext->open_file(compressed_path_string);
    auto image = device.create_image<float>(PixelStorage::BYTE4, make_uint2(kWidth, kHeight));
    dstorage_stream << dstorage_file.copy_to(image, DStorageCompression::GDeflate) << synchronize();

    luisa::vector<uint8_t> pixels(image.view().size_bytes());
    auto compute_stream = device.create_stream();
    compute_stream << image.copy_to(luisa::span{pixels}) << synchronize();

    stbi_write_png("test_dstorage_decompression.png", kWidth, kHeight, 4, pixels.data(), 0);

    if (!expected_pixels.empty()) {
        // Self-generated input: the strongest available check is a byte-exact
        // round trip against the data we compressed.
        auto mismatches = size_t{0u};
        for (size_t i = 0; i < pixels.size(); ++i) {
            if (pixels[i] != expected_pixels[i]) { ++mismatches; }
        }
        if (mismatches != 0u) {
            LUISA_ERROR("GDeflate round trip: {} of {} byte(s) differ.", mismatches, pixels.size());
        }
        boost::ut::expect(mismatches == 0u)
            << "GDeflate-compressed texture read must reproduce the source exactly";
        std::error_code ec;
        std::filesystem::remove(compressed_path, ec);
    }
    if (opts.compare_path) {
        auto result = luisa::test::compare_with_reference_file(
            pixels.data(), kWidth, kHeight, 4,
            *opts.compare_path);
        LUISA_INFO("Reference comparison [test_dstorage_decompression]: {} ({})", result.passed ? "PASSED" : "FAILED", result.message);
        if (!result.passed) {
            boost::ut::expect(static_cast<bool>(result.passed)) << result.message;
            return;
        }
    }

    // Non-256-byte-aligned texture width: 100 BYTE4 texels are 400 bytes per
    // row, padded to 512.  The decompressed payload is therefore the *padded*
    // footprint (not `pixel_storage_size`), which is the shape that used to
    // overflow the CUDA decompression staging buffer.
    if (dstorage_ext->supports_compression(DStorageCompression::GDeflate)) {
        auto const_100 = 100u;
        expect(dstorage_texture_row_pitch(PixelStorage::BYTE4, const_100) == 512u)
            << "the narrow case must use a non-pitch-aligned row width";
        check_gdeflate_round_trip(device, *dstorage_ext, dstorage_stream,
                compute_stream, PixelStorage::BYTE4,
                const_100, 64u);
    }

    // ---- cross-backend DX <-> VK GDeflate binary interoperability ----------
    // The wire format is what makes a `.gdeflate` asset portable: a stream written
    // by one backend's compressor has to decode byte-exactly on the other backend.
    check_cross_backend_interop(device, *dstorage_ext, program_path);
}

int main(int argc, char *argv[]) {
    auto dc = luisa::test::create_device_from_ut(argc, argv);
    if (!dc) {
        return 0;
    }
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
    auto &device = dc->device;
    test_dstorage_decompression(device, luisa::test::safe_argv0());
}
