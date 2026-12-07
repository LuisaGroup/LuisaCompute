// Direct-storage integration test.
//
// Covers the public DStorageExt surface on the backends that implement it
// (real DirectStorage on DX, the host-staged fallback on VK, mapped files on
// CUDA / MTLIO on Metal):
//
//   1. extension discovery + compression capability probe
//   2. file open/close, size round-trip, invalid path, zero-length subviews
//   3. file -> buffer (exact bytes, sub-view, clamping, > staging-size split)
//   4. file -> image 2D (full region, split across the staging buffer,
//      pitch-aligned file layout, sub-region + mip level)
//   5. file -> volume 3D
//   6. pinned host memory -> buffer / image / raw memory
//   7. AnySource streams
//   8. GDeflate compression round-trip (backends that advertise it)
//   9. device-only synchronization (signal & wait, zero host sync) between a
//      DStorage stream and compute/copy streams via Event and TimelineEvent
//  10. repeatability / staging reuse

#include "ut/ut.hpp"
#include "test_device.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

#if !defined(_WIN32)
#include <unistd.h>
#endif

#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/image.h>
#include <luisa/runtime/volume.h>
#include <luisa/runtime/event.h>
#include <luisa/dsl/syntax.h>
#include <luisa/core/logging.h>
#include <luisa/backends/ext/dstorage_ext.hpp>

using namespace luisa;
using namespace luisa::compute;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

// A 1 MiB staging buffer keeps the DX staging-buffer global small enough to
// force request splitting while every individual sub-request still fits.
constexpr size_t kStagingBufferSize = 1ull << 20;
constexpr uint32_t kPatternSeed = 0x9e3779b9u;

// --- fail-closed boundary (must run in a child process) ---------------------
// `LUISA_ERROR` terminates the process, so the documented rejection of a
// compressed read on a backend without a compressed path can only be observed
// from outside.  The child re-runs this binary with `--negative`.
constexpr auto kNegativeFlag = "--negative";
constexpr auto kNegativeDiagnostic = "cannot decompress";


[[nodiscard]] uint8_t pattern_byte(size_t i) noexcept {
    auto v = static_cast<uint32_t>(i) * 2654435761u + kPatternSeed;
    return static_cast<uint8_t>((v >> 13u) ^ v);
}

[[nodiscard]] luisa::vector<uint8_t> make_pattern(size_t size, uint32_t seed = kPatternSeed) noexcept {
    luisa::vector<uint8_t> data(size);
    for (size_t i = 0; i < size; ++i) {
        auto v = static_cast<uint32_t>(i) * 2654435761u + seed;
        data[i] = static_cast<uint8_t>((v >> 13u) ^ v);
    }
    return data;
}

constexpr uint32_t kLcgA = 1664525u;
constexpr uint32_t kLcgC = 1013904223u;

struct LcgAffine {
    uint32_t a{1u};
    uint32_t c{0u};
};

[[nodiscard]] LcgAffine lcg_power(uint32_t steps) noexcept {
    LcgAffine cur{kLcgA, kLcgC};
    LcgAffine res{1u, 0u};
    while (steps != 0u) {
        if ((steps & 1u) != 0u) {
            res = {cur.a * res.a, cur.a * res.c + cur.c};
        }
        cur = {cur.a * cur.a, cur.a * cur.c + cur.c};
        steps >>= 1u;
    }
    return res;
}

[[nodiscard]] luisa::vector<uint32_t> bytes_to_u32(luisa::span<const uint8_t> bytes) noexcept {
    luisa::vector<uint32_t> out(bytes.size() / sizeof(uint32_t));
    if (!out.empty()) {
        std::memcpy(out.data(), bytes.data(), out.size() * sizeof(uint32_t));
    }
    return out;
}

[[nodiscard]] luisa::vector<uint32_t> expected_transform(
    luisa::span<const uint8_t> src_bytes,
    uint32_t xor_key,
    uint32_t spin_iters) noexcept {
    auto src = bytes_to_u32(src_bytes);
    auto aff = lcg_power(spin_iters);
    luisa::vector<uint32_t> out(src.size());
    for (size_t i = 0u; i < src.size(); ++i) {
        auto acc = aff.a * static_cast<uint32_t>(i) + aff.c;
        out[i] = src[i] ^ xor_key ^ acc;
    }
    return out;
}

[[nodiscard]] luisa::vector<uint32_t> expected_fill(
    size_t count,
    uint32_t value,
    uint32_t spin_iters) noexcept {
    auto aff = lcg_power(spin_iters);
    luisa::vector<uint32_t> out(count);
    for (size_t i = 0u; i < count; ++i) {
        auto acc = aff.a * static_cast<uint32_t>(i) + aff.c;
        out[i] = value ^ acc;
    }
    return out;
}

[[nodiscard]] std::filesystem::path temp_root() noexcept {
    auto dir = std::filesystem::temp_directory_path() / "luisa_dstorage_test";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    return dir;
}

[[nodiscard]] std::filesystem::path write_file(luisa::string_view name,
                                               luisa::span<const uint8_t> data) noexcept {
    auto path = temp_root() / std::string{name};
    std::ofstream out{path, std::ios::binary | std::ios::trunc};
    out.write(reinterpret_cast<const char *>(data.data()),
              static_cast<std::streamsize>(data.size()));
    out.close();
    return path;
}

[[nodiscard]] luisa::vector<uint8_t> read_file(const std::filesystem::path &path) noexcept {
    std::ifstream in{path, std::ios::binary | std::ios::ate};
    auto size = static_cast<size_t>(in.tellg());
    in.seekg(0);
    luisa::vector<uint8_t> data(size);
    in.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(size));
    return data;
}

/// Byte-wise comparison with a diagnostic that survives the token filter.
[[nodiscard]] bool bytes_equal(luisa::span<const uint8_t> a,
                               luisa::span<const uint8_t> b,
                               luisa::string_view what) noexcept {
    if (a.size() != b.size()) {
        LUISA_ERROR("[{}] size mismatch: got {} byte(s), expected {} byte(s).",
                    what, a.size(), b.size());
        return false;
    }
    size_t bad = 0u;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            ++bad;
            if (bad == 1u) {
                LUISA_ERROR("[{}] first mismatch at byte {}: got 0x{:02x}, expected 0x{:02x}.",
                            what, i, a[i], b[i]);
            }
        }
    }
    if (bad != 0u) {
        LUISA_ERROR("[{}] {} of {} byte(s) differ.", what, bad, a.size());
        return false;
    }
    return true;
}

[[nodiscard]] bool u32_equal(luisa::span<const uint32_t> a,
                             luisa::span<const uint32_t> b,
                             luisa::string_view what) noexcept {
    return bytes_equal(
        luisa::span{reinterpret_cast<const uint8_t *>(a.data()), a.size() * sizeof(uint32_t)},
        luisa::span{reinterpret_cast<const uint8_t *>(b.data()), b.size() * sizeof(uint32_t)},
        what);
}

/// A pitch-aligned direct-storage texture source (file layout) plus the tightly
/// packed reference the destination texture is expected to hold.
struct TextureSource {
    luisa::vector<uint8_t> padded;// rows padded to the 256-byte pitch (file bytes)
    luisa::vector<uint8_t> tight; // tightly packed rows (expected texture content)
};

[[nodiscard]] TextureSource make_texture_source(PixelStorage storage,
                                                uint3 size) noexcept {
    auto pitch = dstorage_texture_row_pitch(storage, size.x);
    auto tight_row = pixel_storage_size(storage, make_uint3(size.x, 1u, 1u));
    auto rows = static_cast<size_t>(size.y) * size.z;
    TextureSource source;
    source.tight.resize(tight_row * rows);
    source.padded.resize(pitch * rows, 0x5au);// padding bytes are never visible
    for (size_t row = 0; row < rows; ++row) {
        for (size_t i = 0; i < tight_row; ++i) {
            auto v = pattern_byte(row * tight_row + i);
            source.tight[row * tight_row + i] = v;
            source.padded[row * pitch + i] = v;
        }
    }
    return source;
}

[[nodiscard]] std::string read_text_file(const std::filesystem::path &path) noexcept {
    std::ifstream in{path, std::ios::binary};
    return {std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
}

/// Child mode: a compressed read must be rejected (fail-closed), so this must
/// never return normally.
void run_negative_case(Device &device, DStorageExt &ext) noexcept {
    auto path = write_file("negative_compressed.bin", make_pattern(4096u));
    auto file = ext.open_file(path.string());
    if (!file) { LUISA_ERROR("negative case: could not open its input file."); }
    auto image = device.create_image<float>(PixelStorage::BYTE4, make_uint2(8u, 8u));
    auto stream = ext.create_stream();
    LUISA_INFO("negative case: dispatching a compressed read that must be rejected.");
    stream << file.copy_to(image, DStorageCompression::GDeflate) << synchronize();
    LUISA_ERROR("negative case: the compressed read was accepted, but it must be rejected.");
}

/// Absolute path of this process's own executable, captured in `main` before the
/// negative case runs.
///
/// It cannot be recovered from `argv[0]` alone: the child is spawned through
/// `system()`, i.e. through a shell, and a shell resolves a bare file name
/// against `PATH` instead of the loader search the parent used.  Windows asks the
/// loader directly (`ctest` also launches the binary through a relative
/// `argv[0]`); Linux reads the `/proc/self/exe` link.  Both fall back to
/// `std::filesystem::absolute(argv[0])`.
std::string g_executable_path;

[[nodiscard]] std::string resolve_executable_path(const char *argv0) noexcept {
#ifdef _WIN32
    char buffer[MAX_PATH]{};
    if (::GetModuleFileNameA(nullptr, buffer, static_cast<DWORD>(sizeof(buffer))) != 0u) {
        return std::string{buffer};
    }
#else
    char buffer[4096]{};
    auto length = ::readlink("/proc/self/exe", buffer, sizeof(buffer) - 1u);
    if (length > 0) {
        return std::string{buffer, static_cast<size_t>(length)};
    }
#endif
    std::error_code ec;
    auto absolute = std::filesystem::absolute(argv0 == nullptr ? "" : argv0, ec);
    if (ec || absolute.empty()) {
        return argv0 == nullptr ? std::string{} : std::string{argv0};
    }
    return absolute.string();
}

/// Runs `this <backend> --negative` in a child process and reports whether it
/// died with the documented diagnostic (and a non-zero status).
///
/// The command line is built for the host shell, because `system()` runs it
/// through one on every platform: `/bin/sh -c` on POSIX, `cmd /c` on Windows.
/// Windows needs the whole line quoted on top of the per-path quotes (see
/// `test_backend_fatal_rejections.cpp`): MSVC's `std::system` wraps its argument
/// in quotes and `cmd.exe` strips the outer pair, which would swallow the
/// redirect.
[[nodiscard]] bool negative_case_rejected(luisa::string_view backend,
                                         luisa::string_view expected_diagnostic) noexcept {
    auto log_path = temp_root() / "negative_case.log";
    std::error_code ec;
    std::filesystem::remove(log_path, ec);
    auto command = luisa::format(
        "\"{}\" {} {} > \"{}\" 2>&1",
        g_executable_path,
        std::string_view{backend.data(), backend.size()},
        kNegativeFlag,
        log_path.string());
#ifdef _WIN32
    command = luisa::format("\"{}\"", command);
#endif
    auto status = std::system(command.c_str());
    auto log = read_text_file(log_path);
    std::filesystem::remove(log_path, ec);
    auto saw_diagnostic =
        log.find(std::string{expected_diagnostic.data(), expected_diagnostic.size()}) !=
        std::string::npos;
    LUISA_INFO("negative case '{}': child status = {}, documented diagnostic "
               "captured = {}, log tail = {} byte(s).",
               backend, status, saw_diagnostic, log.size());
    if (!saw_diagnostic) {
        LUISA_WARNING("negative case: the child did not report the documented "
                      "diagnostic; the log held {} byte(s).",
                      log.size());
    }
    return status != 0 && saw_diagnostic;
}

[[nodiscard]] luisa::vector<uint8_t> readback_buffer(Stream &stream,
                                                     const Buffer<uint8_t> &buffer) noexcept {
    luisa::vector<uint8_t> data(buffer.size());
    stream << buffer.copy_to(luisa::span{data}) << synchronize();
    return data;
}

[[nodiscard]] luisa::vector<uint8_t> readback_image_level(Stream &stream,
                                                          Image<float> &image,
                                                          uint32_t level) noexcept {
    auto view = image.view(level);
    luisa::vector<uint8_t> data(view.size_bytes());
    stream << view.copy_to(luisa::span{data}) << synchronize();
    return data;
}

[[nodiscard]] luisa::vector<uint8_t> readback_image(Stream &stream,
                                                    Image<float> &image) noexcept {
    return readback_image_level(stream, image, 0u);
}

[[nodiscard]] luisa::vector<uint8_t> readback_volume(Stream &stream,
                                                     Volume<float> &volume) noexcept {
    luisa::vector<uint8_t> data(volume.view().size_bytes());
    stream << volume.copy_to(luisa::span{data}) << synchronize();
    return data;
}

void test_dstorage(Device &device, luisa::string_view requested_backend) {

    auto *ext = device.extension<DStorageExt>();
    if (ext == nullptr) {
        LUISA_INFO("Skipping direct-storage test: backend '{}' does not provide DStorageExt.",
                   device.backend_name());
        return;
    }

    // ---- 1. discovery ------------------------------------------------------
    auto supports_none = ext->supports_compression(DStorageCompression::None);
    auto supports_gdeflate = ext->supports_compression(DStorageCompression::GDeflate);
    LUISA_INFO("DStorage on '{}': supports_compression(None) = {}, supports_compression(GDeflate) = {}.",
               device.backend_name(), supports_none, supports_gdeflate);
    expect(supports_none) << "DStorageCompression::None must always be supported";
    if (requested_backend == "vk") {
        // The Vulkan fallback is host-staged and ships no compressor: if it ever
        // started advertising one, a compressed read would silently be wrong.
        expect(!supports_gdeflate) << "the Vulkan DirectStorage fallback must not advertise GDeflate";
        // ...and a compressed read must fail closed rather than produce garbage.
        expect(negative_case_rejected(requested_backend, kNegativeDiagnostic))
            << "a compressed read on the Vulkan fallback must be rejected";
    }

    auto compute_stream = device.create_stream();

    // ---- 2. stream + file basics ------------------------------------------
    DStorageStreamOption option;
    option.source = DStorageStreamSource::AnySource;
    option.staging_buffer_size = kStagingBufferSize;
    auto dstream = ext->create_stream(option);
    if (!dstream) {
        LUISA_INFO("Skipping direct-storage test: backend '{}' could not create a "
                   "DStorage stream (the DirectStorage runtime may be missing).",
                   device.backend_name());
        return;
    }

    {
        auto missing = ext->open_file((temp_root() / "does_not_exist.bin").string());
        expect(!missing) << "opening a missing path must produce an invalid DStorageFile";
    }

    auto basic_path = write_file("basic.bin", make_pattern(4096u));
    auto basic_file = ext->open_file(basic_path.string());
    expect(static_cast<bool>(basic_file)) << "opening an existing file must succeed";
    expect(basic_file.size_bytes() == 4096u) << "size_bytes() must round-trip";
    // Zero-length views at (and fractions of) the end of the file are legal.
    expect(basic_file.view(basic_file.size_bytes(), 0u).size_bytes() == 0u);
    expect(basic_file.view().subview(0u, 0u).size_bytes() == 0u);
    expect(basic_file.view(1024u, 2048u).size_bytes() == 2048u);
    {
        auto reopened = ext->open_file(basic_path.string());
        expect(static_cast<bool>(reopened)) << "opening the same file twice must succeed";
    }

    // ---- 3. file -> buffer -------------------------------------------------
    {
        auto buffer = device.create_buffer<uint8_t>(4096u);
        dstream << basic_file.copy_to(buffer) << synchronize();
        auto got = readback_buffer(compute_stream, buffer);
        expect(bytes_equal(got, make_pattern(4096u), "file->buffer exact")) << "file -> buffer must be byte exact";
    }
    {
        // Sub-view: only the addressed window may be written.
        auto buffer = device.create_buffer<uint8_t>(4096u);
        auto fill = luisa::vector<uint8_t>(4096u, 0xabu);
        compute_stream << buffer.copy_from(luisa::span{fill}) << synchronize();
        dstream << basic_file.view(1024u, 512u).copy_to(buffer.view(2048u, 512u)) << synchronize();
        auto got = readback_buffer(compute_stream, buffer);
        auto expected = fill;
        auto src = make_pattern(4096u);
        std::memcpy(expected.data() + 2048u, src.data() + 1024u, 512u);
        expect(bytes_equal(got, expected, "file(view)->buffer(view)")) << "sub-view copy must touch only the window";
    }
    {
        // Clamping: a short source view must never read past the view, and the
        // tail of the destination must stay untouched (the regression test for
        // the EOF over-read bug).
        auto buffer = device.create_buffer<uint8_t>(4096u);
        auto fill = luisa::vector<uint8_t>(4096u, 0xcdu);
        compute_stream << buffer.copy_from(luisa::span{fill}) << synchronize();
        dstream << basic_file.view(0u, 128u).copy_to(buffer) << synchronize();
        auto got = readback_buffer(compute_stream, buffer);
        auto expected = fill;
        auto src = make_pattern(4096u);
        std::memcpy(expected.data(), src.data(), 128u);
        expect(bytes_equal(got, expected, "clamped file->buffer")) << "the request size must be clamped to the source view";
    }
    {
        // Above the staging buffer size: the copy must be split transparently.
        auto big_size = kStagingBufferSize * 3u + 12345u;
        auto big_path = write_file("big.bin", make_pattern(big_size));
        auto big_file = ext->open_file(big_path.string());
        expect(static_cast<bool>(big_file));
        expect(big_file.size_bytes() == big_size);
        auto buffer = device.create_buffer<uint8_t>(big_size);
        dstream << big_file.copy_to(buffer) << synchronize();
        auto got = readback_buffer(compute_stream, buffer);
        expect(bytes_equal(got, make_pattern(big_size), "large file->buffer")) << "splitting across the staging buffer must be transparent";
    }

    // ---- 4. file -> image (2D) --------------------------------------------
    {
        // 1024x1024 BYTE4 -> 4 MiB padded, i.e. 4 staging-sized requests on DX.
        constexpr uint32_t w = 1024u, h = 1024u;
        auto source = make_texture_source(PixelStorage::BYTE4, uint3{w, h, 1u});
        auto path = write_file("image2d.bin", source.padded);
        auto file = ext->open_file(path.string());
        expect(static_cast<bool>(file));
        auto image = device.create_image<float>(PixelStorage::BYTE4, make_uint2(w, h));
        dstream << file.copy_to(image) << synchronize();
        auto got = readback_image(compute_stream, image);
        expect(bytes_equal(got, source.tight, "file->image2d")) << "pitch-aligned file -> tightly packed image must match";
    }
    {
        // Non-pitch-aligned width: 100 texels of BYTE4 is 400 bytes per row,
        // padded to 512.  The VK fallback must repack and DX/CUDA must read the
        // padded source with the 256-byte pitch.
        constexpr uint32_t w = 100u, h = 32u;
        expect(dstorage_texture_row_pitch(PixelStorage::BYTE4, w) == 512u);
        auto source = make_texture_source(PixelStorage::BYTE4, uint3{w, h, 1u});
        expect(source.padded.size() == 512u * h) << "the padded layout must pad every row to 256 bytes";
        auto path = write_file("image2d_padded.bin", source.padded);
        auto file = ext->open_file(path.string());
        auto image = device.create_image<float>(PixelStorage::BYTE4, make_uint2(w, h));
        dstream << file.copy_to(image) << synchronize();
        auto got = readback_image(compute_stream, image);
        expect(bytes_equal(got, source.tight, "file->image2d(padded rows)"))
            << "a non-256-aligned row width must still be handled by every backend";
    }
    {
        // Sub-region at a non-zero coordinate + mip 0, plus a mip level.
        constexpr uint32_t w = 256u, h = 256u;
        auto image = device.create_image<float>(PixelStorage::BYTE4, make_uint2(w, h), 2u);
        // Device memory is not guaranteed to be zero-initialized, so clear the
        // level explicitly before checking that only the region is written.
        auto zeros = luisa::vector<uint8_t>(w * h * 4u, 0u);
        compute_stream << image.copy_from(luisa::span{zeros}) << synchronize();
        auto region = make_texture_source(PixelStorage::BYTE4, uint3{64u, 48u, 1u});
        auto path = write_file("image2d_sub.bin", region.padded);
        auto file = ext->open_file(path.string());
        dstream << file.view().copy_to(image, make_uint2(32u, 16u), make_uint2(64u, 48u), 0u) << synchronize();
        auto got = readback_image(compute_stream, image);
        auto expected = luisa::vector<uint8_t>(w * h * 4u, 0u);
        for (uint32_t y = 0; y < 48u; ++y) {
            std::memcpy(expected.data() + ((16u + y) * w + 32u) * 4u,
                        region.tight.data() + y * 64u * 4u, 64u * 4u);
        }
        expect(bytes_equal(got, expected, "file->image2d(sub-region)")) << "sub-region copy must land at the right texels";

        // Mip level 1 (128x128 for a 256x256 image): the copy must target that
        // level only.
        auto mip_source = make_texture_source(PixelStorage::BYTE4, uint3{128u, 128u, 1u});
        auto mip_path = write_file("image2d_mip1.bin", mip_source.padded);
        auto mip_file = ext->open_file(mip_path.string());
        auto mip_image = device.create_image<float>(PixelStorage::BYTE4, make_uint2(w, h), 2u);
        dstream << mip_file.copy_to(mip_image.view(1u)) << synchronize();
        auto mip_got = readback_image_level(compute_stream, mip_image, 1u);
        expect(bytes_equal(mip_got, mip_source.tight, "file->image2d(mip1)")) << "copying into a mip level must target that level only";
    }

    // ---- 5. file -> volume (3D) -------------------------------------------
    {
        constexpr uint32_t w = 128u, h = 64u, d = 40u;
        auto source = make_texture_source(PixelStorage::BYTE4, uint3{w, h, d});
        // 512 * 64 * 40 = 1.25 MiB -> split across a 1 MiB staging buffer.
        expect(source.padded.size() > kStagingBufferSize) << "the volume case must exercise splitting";
        auto path = write_file("volume3d.bin", source.padded);
        auto file = ext->open_file(path.string());
        expect(static_cast<bool>(file));
        auto volume = device.create_volume<float>(PixelStorage::BYTE4, make_uint3(w, h, d));
        dstream << file.copy_to(volume) << synchronize();
        auto got = readback_volume(compute_stream, volume);
        expect(bytes_equal(got, source.tight, "file->volume3d")) << "volume copy must match, including across the staging split";
    }

    // ---- 5b. lifetimes: non-owning views, file outliving its reads -------
    {
        // A `DStorageFileView` is non-owning, so it may die before the transfer
        // completes; the file itself must outlive its pending reads (see the
        // lifetime contract in dstorage_ext_interface.h).
        auto file = ext->open_file(basic_path.string());
        expect(static_cast<bool>(file));
        auto buffer = device.create_buffer<uint8_t>(1024u);
        {
            auto view = file.view(512u, 1024u);// destroyed at the end of this scope
            dstream << view.copy_to(buffer) << synchronize();
        }
        auto expected = make_pattern(4096u);
        auto slice = luisa::vector<uint8_t>(expected.begin() + 512, expected.begin() + 512 + 1024);
        expect(bytes_equal(readback_buffer(compute_stream, buffer), slice, "dead-view read"))
            << "a read must stay valid after its view has been destroyed";
        // The same file handle is still usable for a second read.
        auto small = device.create_buffer<uint8_t>(128u);
        dstream << file.view(0u, 128u).copy_to(small) << synchronize();
        auto head = luisa::vector<uint8_t>(expected.begin(), expected.begin() + 128);
        expect(bytes_equal(readback_buffer(compute_stream, small), head, "reused file handle"))
            << "a file handle must remain usable after a synchronized read";
    }

    // ---- 6. pinned host memory --------------------------------------------
    {
        auto host = make_pattern(kStagingBufferSize + 4096u);
        auto pinned = ext->pin_memory(host.data(), host.size());
        expect(static_cast<bool>(pinned)) << "pin_memory must succeed for a valid range";
        {
            auto buffer = device.create_buffer<uint8_t>(host.size());
            dstream << pinned.copy_to(buffer) << synchronize();
            auto got = readback_buffer(compute_stream, buffer);
            expect(bytes_equal(got, host, "pinned->buffer")) << "memory source -> buffer must be byte exact";
        }
        {
            auto source = make_texture_source(PixelStorage::BYTE4, uint3{128u, 64u, 1u});
            std::memcpy(host.data(), source.padded.data(), source.padded.size());
            auto image = device.create_image<float>(PixelStorage::BYTE4, make_uint2(128u, 64u));
            dstream << pinned.view(0u, source.padded.size()).copy_to(image) << synchronize();
            auto got = readback_image(compute_stream, image);
            expect(bytes_equal(got, source.tight, "pinned->image2d")) << "memory source -> texture must be pitch aligned";
        }
        {
            luisa::vector<uint8_t> out(host.size(), 0u);
            dstream << pinned.copy_to(out.data(), out.size()) << synchronize();
            expect(bytes_equal(out, host, "pinned->memory")) << "memory source -> raw memory must be byte exact";
        }
        expect(basic_file.size_bytes() == 4096u) << "pinning/unpinning must not disturb other resources";
    }
    {
        // Source-specific streams still accept their own source type.
        auto memory_stream = ext->create_stream(
            DStorageStreamOption{DStorageStreamSource::MemorySource, kStagingBufferSize});
        expect(static_cast<bool>(memory_stream));
        auto host = make_pattern(4096u);
        auto pinned = ext->pin_memory(host.data(), host.size());
        auto buffer = device.create_buffer<uint8_t>(4096u);
        memory_stream << pinned.copy_to(buffer) << synchronize();
        auto got = readback_buffer(compute_stream, buffer);
        expect(bytes_equal(got, host, "memory-only stream")) << "a MemorySource stream must serve memory reads";
    }

    // ---- 7. AnySource stream: both source kinds in one queue ---------------
    {
        auto host = make_pattern(2048u);
        auto pinned = ext->pin_memory(host.data(), host.size());
        auto from_file = device.create_buffer<uint8_t>(4096u);
        auto from_memory = device.create_buffer<uint8_t>(2048u);
        dstream << basic_file.copy_to(from_file)
                << pinned.copy_to(from_memory)
                << synchronize();
        expect(bytes_equal(readback_buffer(compute_stream, from_file), make_pattern(4096u), "AnySource(file)"))
            << "an AnySource stream must serve file-sourced reads";
        expect(bytes_equal(readback_buffer(compute_stream, from_memory), host, "AnySource(memory)"))
            << "an AnySource stream must serve memory-sourced reads";
    }

    // ---- 8. compression ----------------------------------------------------
    if (supports_gdeflate) {
        // 200 texels of BYTE4 is 800 bytes per row: not 256-byte aligned, so
        // the padded source layout (1024 B/row) differs from the tightly packed
        // destination footprint.  This is what distinguishes a correct
        // `UncompressedSize` (copyable footprint) from the tightly packed one.
        constexpr uint32_t w = 200u, h = 64u;
        expect(dstorage_texture_row_pitch(PixelStorage::BYTE4, w) != w * 4u)
            << "the compression case must use a non-pitch-aligned width";
        auto source = make_texture_source(PixelStorage::BYTE4, uint3{w, h, 1u});
        luisa::vector<std::byte> compressed;
        ext->compress(source.padded.data(), source.padded.size(),
                      DStorageCompression::GDeflate,
                      DStorageCompressionQuality::Default, compressed);
        expect(!compressed.empty()) << "compress() must produce output";
        LUISA_INFO("GDeflate: {} byte(s) -> {} byte(s).", source.padded.size(), compressed.size());
        auto path = write_file("compressed.gdeflate",
                               luisa::span{reinterpret_cast<const uint8_t *>(compressed.data()),
                                           compressed.size()});
        auto file = ext->open_file(path.string());
        expect(static_cast<bool>(file));
        auto image = device.create_image<float>(PixelStorage::BYTE4, make_uint2(w, h));
        dstream << file.copy_to(image, DStorageCompression::GDeflate) << synchronize();
        auto got = readback_image(compute_stream, image);
        expect(bytes_equal(got, source.tight, "gdeflate->image2d")) << "GDeflate decompression must reproduce the source";
    } else {
        LUISA_INFO("Backend '{}' does not support GDeflate; skipping the compression round-trip.",
                   device.backend_name());
    }

    // ---- 9. device-only Event / TimelineEvent signal & wait ----------------
    // All sub-cases below chain DStorage stream <-> compute/copy streams via
    // `Event` and `TimelineEvent` with ZERO host `synchronize()` between
    // producer and consumer; only one final readback sync runs at the end of
    // each sub-case to verify the GPU-ordered results.
    {
        Kernel1D transform_kernel = [](BufferUInt src, BufferUInt dst,
                                       UInt xor_key, UInt spin_iters) noexcept {
            auto i = dispatch_id().x;
            auto v0 = src.read(i);
            UInt acc = i;
            for (auto k : dynamic_range(spin_iters)) {
                static_cast<void>(k);
                acc = acc * kLcgA + kLcgC;
            }
            auto v1 = src.read(i);
            dst.write(i, ite(v0 == v1, v1 ^ xor_key ^ acc, 0xdeadbeefu));
        };
        Kernel1D fill_kernel = [](BufferUInt dst, UInt value, UInt spin_iters) noexcept {
            auto i = dispatch_id().x;
            UInt acc = i;
            for (auto k : dynamic_range(spin_iters)) {
                static_cast<void>(k);
                acc = acc * kLcgA + kLcgC;
            }
            dst.write(i, value ^ acc);
        };
        auto transform_shader = device.compile(transform_kernel);
        auto fill_shader = device.compile(fill_kernel);

        constexpr uint32_t kSpinIters = 512u;
        // 5 MiB exceeds both DX's 1 MiB staging buffer and VK's 4 MiB ring slot,
        // so device-side event waits/signals must hold across multi-chunk splits.
        constexpr size_t kLargeBytes = 5ull << 20;
        constexpr uint32_t kLargeElems = static_cast<uint32_t>(kLargeBytes / sizeof(uint32_t));

        auto pat_a = make_pattern(kLargeBytes, 0x13579bdfu);
        auto pat_b = make_pattern(kLargeBytes, 0x2468ace0u);
        auto pat_c = make_pattern(kLargeBytes, 0x369cf147u);
        auto pat_d = make_pattern(kLargeBytes, 0x48bf258eu);
        auto file_a_path = write_file("event_sync_a.bin", pat_a);
        auto file_b_path = write_file("event_sync_b.bin", pat_b);
        auto file_c_path = write_file("event_sync_c.bin", pat_c);
        auto file_a = ext->open_file(file_a_path.string());
        auto file_b = ext->open_file(file_b_path.string());
        auto file_c = ext->open_file(file_c_path.string());
        auto pinned_b = ext->pin_memory(pat_b.data(), pat_b.size());
        auto pinned_d = ext->pin_memory(pat_d.data(), pat_d.size());
        expect(static_cast<bool>(file_a) && static_cast<bool>(file_b) && static_cast<bool>(file_c));
        expect(static_cast<bool>(pinned_b) && static_cast<bool>(pinned_d));

        // 9a. `Event` bidirectional RAW + WAR ping-pong on one shared 5 MiB
        // buffer (multi-chunk / multi-slot), zero host sync between streams.
        {
            LUISA_INFO("DStorage event sync 9a: Event RAW+WAR ping-pong...");
            auto evt_d2c = device.create_event();
            auto evt_c2d = device.create_event();
            auto shared_buf = device.create_buffer<uint32_t>(kLargeElems);
            auto out_a = device.create_buffer<uint32_t>(kLargeElems);
            auto out_b = device.create_buffer<uint32_t>(kLargeElems);
            luisa::vector<uint32_t> got_a(kLargeElems);
            luisa::vector<uint32_t> got_b(kLargeElems);

            dstream << file_a.copy_to(shared_buf) << evt_d2c.signal();
            compute_stream << evt_d2c.wait()
                           << transform_shader(shared_buf, out_a, 0x11223344u, kSpinIters).dispatch(kLargeElems)
                           << evt_c2d.signal();
            dstream << evt_c2d.wait()
                    << file_b.copy_to(shared_buf)
                    << evt_d2c.signal();
            compute_stream << evt_d2c.wait()
                           << transform_shader(shared_buf, out_b, 0x55667788u, kSpinIters).dispatch(kLargeElems)
                           << out_a.copy_to(luisa::span{got_a})
                           << out_b.copy_to(luisa::span{got_b})
                           << synchronize();

            expect(u32_equal(got_a, expected_transform(pat_a, 0x11223344u, kSpinIters),
                             "event RAW+WAR round 0"))
                << "dstream wait must prevent overwriting shared_buf while compute_stream reads pat_a";
            expect(u32_equal(got_b, expected_transform(pat_b, 0x55667788u, kSpinIters),
                             "event RAW+WAR round 1"))
                << "compute_stream wait must observe pat_b after dstream completes";
        }

        // 9b. Single `Event` WAW hazard (compute slow-fill -> dstream wait +
        // overwrite -> compute wait + readback), exercising both FileSource and
        // MemorySource on the same AnySource stream with zero host sync.
        {
            LUISA_INFO("DStorage event sync 9b: Event WAW file+memory...");
            auto evt = device.create_event();
            auto shared_buf = device.create_buffer<uint32_t>(kLargeElems);
            auto out_file_buf = device.create_buffer<uint32_t>(kLargeElems);
            auto out_mem_buf = device.create_buffer<uint32_t>(kLargeElems);
            luisa::vector<uint32_t> got_file(kLargeElems);
            luisa::vector<uint32_t> got_mem(kLargeElems);

            compute_stream << fill_shader(shared_buf, 0x55555555u, kSpinIters).dispatch(kLargeElems)
                           << evt.signal();
            dstream << evt.wait()
                    << file_a.copy_to(shared_buf)
                    << evt.signal();
            compute_stream << evt.wait()
                           << shared_buf.view().copy_to(out_file_buf.view())
                           << fill_shader(shared_buf, 0xaaaaaaaau, kSpinIters).dispatch(kLargeElems)
                           << evt.signal();
            dstream << evt.wait()
                    << pinned_b.copy_to(shared_buf)
                    << evt.signal();
            compute_stream << evt.wait()
                           << shared_buf.view().copy_to(out_mem_buf.view())
                           << out_file_buf.copy_to(luisa::span{got_file})
                           << out_mem_buf.copy_to(luisa::span{got_mem})
                           << synchronize();

            expect(u32_equal(got_file, bytes_to_u32(pat_a), "event WAW file->buffer"))
                << "dstream wait (file) must run after compute_stream fill_shader";
            expect(u32_equal(got_mem, bytes_to_u32(pat_b), "event WAW pinned->buffer"))
                << "dstream wait (pinned memory) must run after compute_stream fill_shader";
        }

        // 9c. `TimelineEvent` 4-round ping-pong pipeline alternating FileSource
        // and MemorySource on one reused GPU buffer with zero host sync in the loop.
        {
            LUISA_INFO("DStorage event sync 9c: TimelineEvent 4-round ping-pong...");
            auto timeline = device.create_timeline_event();
            auto shared_buf = device.create_buffer<uint32_t>(kLargeElems);
            luisa::vector<Buffer<uint32_t>> out_bufs;
            out_bufs.reserve(4u);
            for (size_t r = 0u; r < 4u; ++r) {
                out_bufs.emplace_back(device.create_buffer<uint32_t>(kLargeElems));
            }
            const DStorageFile *sources[4]{&file_a, &pinned_b, &file_c, &pinned_d};
            luisa::span<const uint8_t> expected_src[4]{pat_a, pat_b, pat_c, pat_d};
            const uint32_t keys[4]{0x10203040u, 0x20304050u, 0x30405060u, 0x40506070u};

            for (uint64_t r = 0u; r < 4u; ++r) {
                if (r > 0u) {
                    dstream << timeline.wait(2u * r);
                }
                dstream << sources[r]->copy_to(shared_buf)
                        << timeline.signal(2u * r + 1u);
                compute_stream << timeline.wait(2u * r + 1u)
                               << transform_shader(shared_buf, out_bufs[r], keys[r], kSpinIters).dispatch(kLargeElems)
                               << timeline.signal(2u * r + 2u);
            }

            luisa::vector<luisa::vector<uint32_t>> got(4u);
            for (size_t r = 0u; r < 4u; ++r) {
                got[r].resize(kLargeElems);
                compute_stream << out_bufs[r].copy_to(luisa::span{got[r]});
            }
            compute_stream << synchronize();

            for (size_t r = 0u; r < 4u; ++r) {
                expect(u32_equal(got[r], expected_transform(expected_src[r], keys[r], kSpinIters),
                                 luisa::format("timeline ping-pong round {}", r)))
                    << "4-round TimelineEvent device-only ping-pong must preserve every round's data";
            }
        }

        // 9d. Multi-stream wait (`compute_stream` + `copy_stream` -> `dstream`
        // waits on BOTH events) and pure wait->signal event relay on `dstream`,
        // zero host sync.
        {
            LUISA_INFO("DStorage event sync 9d: multi-stream wait + relay...");
            constexpr size_t kSmallBytes = 256ull << 10;
            constexpr uint32_t kSmallElems = static_cast<uint32_t>(kSmallBytes / sizeof(uint32_t));
            auto copy_stream = device.create_stream(StreamTag::COPY);
            auto evt_compute = device.create_event();
            auto evt_copy = device.create_event();
            auto evt_done = device.create_event();
            auto buf1 = device.create_buffer<uint32_t>(kSmallElems);
            auto buf2 = device.create_buffer<uint32_t>(kSmallElems);
            auto host_junk = luisa::vector<uint32_t>(kSmallElems, 0x77777777u);
            luisa::vector<uint32_t> got1(kSmallElems);
            luisa::vector<uint32_t> got2(kSmallElems);

            compute_stream << fill_shader(buf1, 0x11111111u, kSpinIters).dispatch(kSmallElems)
                           << evt_compute.signal();
            copy_stream << buf2.copy_from(luisa::span{host_junk})
                        << evt_copy.signal();
            dstream << evt_compute.wait()
                    << evt_copy.wait()
                    << file_a.view(0u, kSmallBytes).copy_to(buf1)
                    << file_b.view(0u, kSmallBytes).copy_to(buf2)
                    << evt_done.signal();
            compute_stream << evt_done.wait()
                           << buf1.copy_to(luisa::span{got1})
                           << buf2.copy_to(luisa::span{got2})
                           << synchronize();

            expect(u32_equal(got1, bytes_to_u32(luisa::span{pat_a.data(), kSmallBytes}),
                             "multi-wait buf1"))
                << "dstream multi-event wait must order after compute_stream";
            expect(u32_equal(got2, bytes_to_u32(luisa::span{pat_b.data(), kSmallBytes}),
                             "multi-wait buf2"))
                << "dstream multi-event wait must order after copy_stream";

            // Pure event relay: compute_stream -> evt_in -> dstream -> evt_out -> copy_stream
            auto evt_in = device.create_event();
            auto evt_out = device.create_event();
            luisa::vector<uint32_t> got_relay(kSmallElems);
            compute_stream << fill_shader(buf1, 0x33333333u, kSpinIters).dispatch(kSmallElems)
                           << evt_in.signal();
            dstream << evt_in.wait() << evt_out.signal();
            copy_stream << evt_out.wait()
                        << buf1.copy_to(luisa::span{got_relay})
                        << synchronize();

            expect(u32_equal(got_relay, expected_fill(kSmallElems, 0x33333333u, kSpinIters),
                             "dstream event wait->signal relay"))
                << "dstream wait()->signal() relay must preserve GPU ordering without host sync";
        }

        // 9e. Device-only `Event` synchronization for Texture2D (compute_stream
        // writes image -> signal -> dstream waits + overwrites image -> signal
        // -> compute_stream waits + reads back), zero host sync.
        {
            LUISA_INFO("DStorage event sync 9e: Texture2D Event sync...");
            constexpr uint32_t w = 256u, h = 256u;
            auto tex_src = make_texture_source(PixelStorage::BYTE4, uint3{w, h, 1u});
            auto tex_path = write_file("event_sync_tex.bin", tex_src.padded);
            auto tex_file = ext->open_file(tex_path.string());
            expect(static_cast<bool>(tex_file));
            auto image = device.create_image<float>(PixelStorage::BYTE4, make_uint2(w, h));
            auto sentinel = luisa::vector<uint8_t>(w * h * 4u, 0xeeu);
            auto evt_c2d = device.create_event();
            auto evt_d2c = device.create_event();
            luisa::vector<uint8_t> got_tex(w * h * 4u);

            compute_stream << image.copy_from(luisa::span{sentinel})
                           << evt_c2d.signal();
            dstream << evt_c2d.wait()
                    << tex_file.copy_to(image)
                    << evt_d2c.signal();
            compute_stream << evt_d2c.wait()
                           << image.copy_to(luisa::span{got_tex})
                           << synchronize();

            expect(bytes_equal(got_tex, tex_src.tight, "event device-only texture"))
                << "device-only Event wait/signal must order texture copies on dstream";
        }

        // 9f. Dedicated FileSource-only and MemorySource-only streams with
        // device-only `Event` signal & wait.
        {
            LUISA_INFO("DStorage event sync 9f: dedicated FileSource/MemorySource streams...");
            DStorageStreamOption file_opt;
            file_opt.source = DStorageStreamSource::FileSource;
            file_opt.staging_buffer_size = kStagingBufferSize;
            auto file_stream = ext->create_stream(file_opt);

            DStorageStreamOption mem_opt;
            mem_opt.source = DStorageStreamSource::MemorySource;
            mem_opt.staging_buffer_size = kStagingBufferSize;
            auto mem_stream = ext->create_stream(mem_opt);

            expect(static_cast<bool>(file_stream) && static_cast<bool>(mem_stream));
            auto evt = device.create_event();
            auto shared_buf = device.create_buffer<uint32_t>(kLargeElems);
            auto out_a = device.create_buffer<uint32_t>(kLargeElems);
            auto out_b = device.create_buffer<uint32_t>(kLargeElems);
            luisa::vector<uint32_t> got_a(kLargeElems);
            luisa::vector<uint32_t> got_b(kLargeElems);

            compute_stream << fill_shader(shared_buf, 0x99999999u, kSpinIters).dispatch(kLargeElems)
                           << evt.signal();
            file_stream << evt.wait()
                        << file_c.copy_to(shared_buf)
                        << evt.signal();
            compute_stream << evt.wait()
                           << transform_shader(shared_buf, out_a, 0xdead0001u, kSpinIters).dispatch(kLargeElems)
                           << evt.signal();
            mem_stream << evt.wait()
                       << pinned_d.copy_to(shared_buf)
                       << evt.signal();
            compute_stream << evt.wait()
                           << transform_shader(shared_buf, out_b, 0xdead0002u, kSpinIters).dispatch(kLargeElems)
                           << out_a.copy_to(luisa::span{got_a})
                           << out_b.copy_to(luisa::span{got_b})
                           << synchronize();

            expect(u32_equal(got_a, expected_transform(pat_c, 0xdead0001u, kSpinIters),
                             "dedicated FileSource event sync"))
                << "dedicated FileSource stream must support device-only wait/signal";
            expect(u32_equal(got_b, expected_transform(pat_d, 0xdead0002u, kSpinIters),
                             "dedicated MemorySource event sync"))
                << "dedicated MemorySource stream must support device-only wait/signal";
        }
    }

    // ---- 10. repeatability (staging reuse) ---------------------------------
    for (size_t iteration = 0u; iteration < 3u; ++iteration) {
        static_cast<void>(iteration);
        auto source = make_texture_source(PixelStorage::BYTE4, uint3{256u, 128u, 1u});
        auto path = write_file("repeat.bin", source.padded);
        auto file = ext->open_file(path.string());
        auto buffer = device.create_buffer<uint8_t>(source.padded.size());
        auto image = device.create_image<float>(PixelStorage::BYTE4, make_uint2(256u, 128u));
        dstream << file.copy_to(buffer) << synchronize();
        dstream << file.copy_to(image) << synchronize();
        expect(bytes_equal(readback_buffer(compute_stream, buffer), source.padded, "repeat->buffer"))
            << "repeated copies must reuse the staging ring correctly";
        expect(bytes_equal(readback_image(compute_stream, image), source.tight, "repeat->image"))
            << "repeated texture copies must reuse the staging ring correctly";
    }

    LUISA_INFO("Direct-storage test finished on backend '{}'.", device.backend_name());
}

}// namespace

int main(int argc, char *argv[]) {
    // Resolve the executable before anything else: the fail-closed child process
    // has to be spawned by absolute path (see `negative_case_rejected`).
    g_executable_path = resolve_executable_path(argc > 0 ? argv[0] : nullptr);
    // `--validation` runs everything through the validation-layer device (see
    // the `test` skill); the default is the raw backend.
    auto enable_validation = false;
    auto negative = false;
    for (auto i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--validation") == 0) {
            enable_validation = true;
        } else if (std::strcmp(argv[i], kNegativeFlag) == 0) {
            negative = true;
        }
    }
    auto dc = luisa::test::create_device_from_ut(argc, argv, nullptr, enable_validation);
    if (!dc) {
        return 0;
    }
    auto &device = dc->device;
    auto *ext = device.extension<DStorageExt>();
    if (negative) {
        // Child mode: perform only the read that must be rejected.
        if (ext == nullptr) {
            LUISA_ERROR("negative case: backend '{}' does not provide DStorageExt.", argv[1]);
        }
        run_negative_case(device, *ext);
        return 0;
    }
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
    if (enable_validation) {
        LUISA_INFO("Direct-storage test running with the validation layer enabled.");
    }
    test_dstorage(device, argc > 1 && argv[1] != nullptr ? luisa::string_view{argv[1]} : luisa::string_view{});
}
