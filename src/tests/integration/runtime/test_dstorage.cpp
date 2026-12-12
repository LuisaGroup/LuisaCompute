// Direct-storage integration test.
//
// Covers the public direct-storage surface on the backends that implement it
// (real DirectStorage on DX, the host-staged fallback on VK, mapped files on
// CUDA / MTLIO on Metal):
//
// 1. runtime capability discovery + compression capability probe
//   2. file open/close, size round-trip, invalid path, zero-length subviews,
//      non-ASCII (UTF-8) paths
//   3. file -> buffer (exact bytes, sub-view, clamping, > staging-size split)
//   4. file -> image 2D (full region, split across the staging buffer,
//      pitch-aligned file layout, sub-region + mip level, block-compressed
//      BC1/BC7 sources whose layout is measured in block rows)
//   5. file -> volume 3D
//   6. pinned host memory -> buffer / image / raw memory (mutable and read-only
//      ranges)
//   7. AnySource streams, including a 64-round file/memory WAW alternation in a
//      single command list
//   8. GDeflate compression round-trip (backends that advertise it) and
//      concurrent `compress()` from 8 threads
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
#include <thread>
#include <vector>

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
#include <luisa/core/stl/filesystem.h>
#include <luisa/runtime/dstorage.h>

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

/// The block-compressed variant of `make_texture_source`: a BC / ASTC plane has
/// one *source* row per block row (`dstorage_texture_row_count`), so a 32x32 BC1
/// image occupies 8 rows of 8 blocks instead of 32 rows of 32 texels.
[[nodiscard]] TextureSource make_block_texture_source(PixelStorage storage,
                                                     uint2 size) noexcept {
    auto pitch = dstorage_texture_row_pitch(storage, size.x);
    auto tight_row = pixel_storage_size(storage, make_uint3(size.x, 1u, 1u));
    auto rows = dstorage_texture_row_count(storage, size.y);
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

/// A texture source laid out with explicit row / slice pitches
/// (`DStorageTextureLayout`), plus the tightly packed reference the destination
/// texture must end up holding.  The padding bytes are deliberately garbage, so a
/// backend that reads a padded row as if it were tight is caught.
struct LayoutTextureSource {
    luisa::vector<uint8_t> data; // file / host-memory bytes (row padding included)
    luisa::vector<uint8_t> tight;// tightly packed rows (expected texture content)
};

[[nodiscard]] LayoutTextureSource make_layout_texture_source(
    PixelStorage storage, uint3 size, DStorageTextureLayout layout,
    uint32_t row_pitch_bytes, uint32_t slice_pitch_bytes,
    uint8_t padding = 0xcd) noexcept {
    auto tight_row = dstorage_texture_tight_row_pitch(storage, size.x);
    auto rows = dstorage_texture_row_count(storage, size.y);
    auto eff_row = dstorage_texture_effective_row_pitch(
        storage, size.x, layout, row_pitch_bytes);
    auto eff_slice = dstorage_texture_effective_slice_pitch(
        storage, size.xy(), layout, row_pitch_bytes, slice_pitch_bytes);
    auto bytes = dstorage_texture_source_size(
        storage, size, layout, row_pitch_bytes, slice_pitch_bytes);
    LayoutTextureSource source;
    source.data.assign(bytes, padding);
    source.tight.resize(tight_row * rows * size.z);
    for (size_t z = 0; z < size.z; ++z) {
        for (size_t y = 0; y < rows; ++y) {
            for (size_t i = 0; i < tight_row; ++i) {
                auto v = pattern_byte(((z * rows) + y) * tight_row + i);
                source.tight[((z * rows) + y) * tight_row + i] = v;
                source.data[z * eff_slice + y * eff_row + i] = v;
            }
        }
    }
    return source;
}

[[nodiscard]] std::string read_text_file(const std::filesystem::path &path) noexcept {
    std::ifstream in{path, std::ios::binary};
    return {std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
}

/// Child mode: a read with a codec the backend does not implement (LZMA) must be
    /// rejected (fail-closed), so this must never return normally.
void run_negative_case(Device &device) noexcept {
    auto path = write_file("negative_compressed.bin", make_pattern(4096u));
    auto file = device.open_dstorage_file(path.string());
    if (!file) { LUISA_ERROR("negative case: could not open its input file."); }
    auto image = device.create_image<float>(PixelStorage::BYTE4, make_uint2(8u, 8u));
    auto stream = device.create_dstorage_stream();
    LUISA_INFO("negative case: dispatching a compressed read that must be rejected.");
stream << file.copy_to(image, DStorageCompression::LZMA) << synchronize();
    LUISA_ERROR("negative case: the unsupported-codec read was accepted, but it must be rejected.");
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

/// `LUISA_DSTORAGE_SKIP_EVENT_SYNC=1` skips the device-only Event section.
///
/// The CUDA backend implements events with Vulkan timeline semaphores and
/// aborts when no Vulkan ICD exposes the same physical device (a WSL2
/// distribution without the vendor Vulkan driver, for instance).  That has
/// nothing to do with the direct-storage paths this test covers, so CI on such
/// a host can still run everything else.
bool g_skip_event_sync = false;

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
#ifdef _WIN32
    auto process_id = static_cast<uint32_t>(::GetCurrentProcessId());
#else
    auto process_id = static_cast<uint32_t>(::getpid());
#endif
    auto log_path = temp_root() / luisa::format(
        "negative_case_{}_{}.log", backend, process_id);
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

#if defined(_WIN32)
// A support-DLL load would be invisible in the payload bytes but fatal for a
// deployment that has no DirectStorage runtime, so every direct-storage section
// asserts the modules stayed unloaded.
void expect_no_dstorage_modules(char const *where) noexcept {
    if (::GetModuleHandleW(L"dstorage.dll") != nullptr) {
        expect(false) << "dstorage.dll must never be loaded (" << where << ")";
    }
    if (::GetModuleHandleW(L"dstoragecore.dll") != nullptr) {
        expect(false) << "dstoragecore.dll must never be loaded (" << where << ")";
    }
}
#else
void expect_no_dstorage_modules(char const *) noexcept {}
#endif

void test_dstorage(Device &device, luisa::string_view requested_backend,
                   bool validation_enabled) {

    auto *ext = &device;
    if (ext == nullptr) {
        LUISA_INFO("Skipping direct-storage test: backend '{}' has no direct storage.",
                   device.backend_name());
        return;
    }

    expect_no_dstorage_modules("test entry");
    // ---- 1. discovery ------------------------------------------------------
    auto supports_none = ext->supports_dstorage_compression(DStorageCompression::None);
    auto supports_gdeflate = ext->supports_dstorage_compression(DStorageCompression::GDeflate);
    LUISA_INFO("DStorage on '{}': supports_compression(None) = {}, supports_compression(GDeflate) = {}.",
               device.backend_name(), supports_none, supports_gdeflate);
    expect(supports_none) << "DStorageCompression::None must always be supported";
    if (requested_backend == "dx" || requested_backend == "vk") {
        // Both decode the standard DirectStorage GDeflate 1.0 wire format (DX on
        // the GPU through `dstorage.dll`, VK with the shared CPU codec).
        expect(supports_gdeflate)
            << "DX and the Vulkan fallback must advertise GDeflate";
    }
    if (requested_backend == "cuda" && !supports_gdeflate) {
        LUISA_INFO("CUDA was built without nvCOMP; GDeflate cases will be skipped.");
    }
    // No backend implements LZMA, so it must be reported as unsupported...
    expect(!ext->supports_dstorage_compression(DStorageCompression::LZMA))
        << "no backend implements DStorageCompression::LZMA";
    if (requested_backend == "vk" || requested_backend == "dx") {
        // ...and dispatching it must fail closed instead of producing garbage.
        expect(negative_case_rejected(requested_backend, kNegativeDiagnostic))
            << "an unsupported codec must be rejected";
    }

    // ---- 1b. Phase 1: explicit configuration + capability probing --------
    // `configure()` is applied *before* the first stream/file, which is the only
    // point where DX can still set the process-global DirectStorage
    // configuration (`DStorageSetConfiguration1` must precede the factory).
    DStorageCapabilities caps{};
    {
        DStorageConfig config;
        config.staging_buffer_size = kStagingBufferSize;
        config.supports_hdd = false;
        config.io_threads = 0u;
        config.disable_gpu_decompression = false;
        expect(ext->configure_dstorage(config))
            << "configure() before the first stream must be accepted";
        caps = ext->query_dstorage_capabilities();
        LUISA_INFO("DStorage capabilities on '{}': compressions = 0x{:x}, "
                   "staging = {}, max_compressed = {}, max_queue = {}, "
                   "file_align = {}, host_align = {}, row_pitch = {}, "
                   "direct_io = {}, gpu_decompression = {}, sparse = {}, "
                   "multi_subresource = {}, host_alloc = {}.",
                   device.backend_name(), caps.supported_compressions,
                   caps.effective_staging_buffer_size,
                   caps.max_compressed_request_bytes, caps.max_queue_capacity,
                   caps.file_offset_alignment, caps.host_memory_alignment,
                   caps.preferred_texture_row_pitch, caps.hardware_direct_io,
                   caps.gpu_decompression, caps.supports_sparse_texture,
                   caps.supports_multi_subresource, caps.supports_host_allocation);
        // The bitmask must agree with the per-algorithm probe.
        expect(((caps.supported_compressions & 1u) != 0u) == supports_none)
            << "supported_compressions must agree with supports_compression(None)";
        expect((((caps.supported_compressions >>
                  to_underlying(DStorageCompression::GDeflate)) &
                 1u) != 0u) == supports_gdeflate)
            << "supported_compressions must agree with supports_compression(GDeflate)";
        expect(caps.file_offset_alignment >= 1u)
            << "file_offset_alignment must be at least 1";
        expect(caps.host_memory_alignment >= 1u)
            << "host_memory_alignment must be at least 1";
        expect(caps.preferred_texture_row_pitch >= 1u)
            << "preferred_texture_row_pitch must be at least 1";
        expect(caps.effective_staging_buffer_size == kStagingBufferSize)
            << "effective_staging_buffer_size must report the configured value";
        expect(caps.supports_host_allocation)
            << "DX / VK / CUDA all provide allocate_host_memory()";
        if (requested_backend == "dx") {
        // DX uploads are host staged software now: there is no native request
        // queue, no BypassIO and no hardware decoder, and the sparse-tile route is
        // not implemented (the uploader rejects it instead of claiming it).
        expect(caps.max_queue_capacity == 0u)
            << "DX has no native request queue, so max_queue_capacity must be 0";
        expect(!caps.hardware_direct_io)
            << "the DX uploader is host staged (positional reads + COPY queue)";
        expect(!caps.gpu_decompression)
            << "every DX GDeflate decode runs on the CPU";
        expect(!caps.supports_sparse_texture && caps.supports_multi_subresource)
            << "DX implements multi-subresource uploads but not sparse tiles";
        expect(caps.supports_upload_host_staged_io)
            << "DX must advertise its real host-staged upload route";
        // Configuration is recorded per device and applies to subsequently created
        // engines, so a re-configuration is accepted instead of rejected while the
        // existing stream keeps the geometry it resolved.
        DStorageConfig reconfigured;
        reconfigured.staging_buffer_size = kStagingBufferSize / 2u;
        expect(ext->configure_dstorage(reconfigured))
            << "a DX re-configuration must be recorded for future streams";
        expect(ext->configure_dstorage(config))
            << "restoring the original DX configuration must be accepted";
        } else {
            expect(!caps.hardware_direct_io)
                << "the host-staged fallbacks report no direct I/O";
            expect(!caps.gpu_decompression)
                << "the host-staged fallbacks report no GPU decompression";
            if (requested_backend == "vk") {
                expect(caps.preferred_texture_row_pitch == 1u)
                    << "the VK fallback repacks texture rows, so tightly packed is preferred";
                // A mip chain is lowered into one texture upload per level.
                expect(!caps.supports_sparse_texture && caps.supports_multi_subresource);
            }
            if (requested_backend == "cuda") {
                expect(caps.preferred_texture_row_pitch == 1u);
                expect(caps.gpu_decompression == supports_gdeflate);
            }
        }
    }

    auto compute_stream = device.create_stream();

    // ---- 2. stream + file basics ------------------------------------------
    DStorageStreamOption option;
    option.source = DStorageStreamSource::AnySource;
    option.staging_buffer_size = kStagingBufferSize;
    auto dstream = ext->create_dstorage_stream(option);
    // An upload stream is mandatory now: every backend either creates one or the
    // whole direct-storage feature is unusable (there is no support runtime that
    // could be "missing" any more).
    expect(static_cast<bool>(dstream))
        << "creating a DStorage upload stream must succeed on '" << device.backend_name() << "'";
    if (!dstream) { return; }

    {
        auto missing = ext->open_dstorage_file((temp_root() / "does_not_exist.bin").string());
        expect(!missing) << "opening a missing path must produce an invalid DStorageFile";
    }

    {
        auto probe_size = kStagingBufferSize * 3u + 12345u;
        auto probe_path = write_file("big_probe.bin", make_pattern(probe_size));
        auto probe_file = ext->open_dstorage_file(probe_path.string());
    }
    auto basic_path = write_file("basic.bin", make_pattern(4096u));
    auto basic_file = ext->open_dstorage_file(basic_path.string());
    expect(static_cast<bool>(basic_file)) << "opening an existing file must succeed";
    expect(basic_file.size_bytes() == 4096u) << "size_bytes() must round-trip";
    // Zero-length views at (and fractions of) the end of the file are legal.
    expect(basic_file.view(basic_file.size_bytes(), 0u).size_bytes() == 0u);
    expect(basic_file.view().subview(0u, 0u).size_bytes() == 0u);
    expect(basic_file.view(1024u, 2048u).size_bytes() == 2048u);
    {
        auto reopened = ext->open_dstorage_file(basic_path.string());
        expect(static_cast<bool>(reopened)) << "opening the same file twice must succeed";
    }

    // ---- 2b. non-ASCII (UTF-8) path ---------------------------------------
    // DirectStorage's `OpenFile` takes a UTF-16 name and the VK/CUDA mapped-file
    // paths used `CreateFileA`, which decodes the bytes in the ANSI code page: a
    // UTF-8 name either failed to open or silently opened a different file.  The
    // name is written as explicit UTF-8 escapes so the test does not depend on
    // the source/execution charset ("测试_dstorage_αβ.bin").
    {
        constexpr luisa::string_view utf8_name =
            "\xe6\xb5\x8b" "\xe8\xaf\x95_dstorage_" "\xce\xb1" "\xce\xb2" ".bin";
        luisa::filesystem::path utf8_path;
        auto representable = luisa::path_from_utf8(utf8_name, utf8_path);
        expect(representable) << "the UTF-8 test name must be representable on this host";
        if (representable) {
            auto payload = make_pattern(4096u, 0x13572468u);
            {
                // The file name is created from the *decoded* path, so the bytes on
                // disk are a genuine non-ASCII name on every code page.
                std::ofstream out{utf8_path, std::ios::binary | std::ios::trunc};
                out.write(reinterpret_cast<const char *>(payload.data()),
                          static_cast<std::streamsize>(payload.size()));
                out.close();
            }
            expect(std::filesystem::is_regular_file(utf8_path))
                << "the non-ASCII test file must have been created";
            {
                auto file = ext->open_dstorage_file(utf8_name);
                expect(static_cast<bool>(file))
                    << "a non-ASCII UTF-8 path must open (UTF-8 -> UTF-16 conversion)";
                if (file) {
                    expect(file.size_bytes() == payload.size());
                    auto buffer = device.create_buffer<uint8_t>(payload.size());
                    dstream << file.copy_to(buffer) << synchronize();
                    expect(bytes_equal(readback_buffer(compute_stream, buffer), payload,
                                       "utf-8 path read"))
                        << "a file opened through a non-ASCII path must read back exactly";
                }
            }
            // Wait for any deferred file close before unlinking on Windows.
            dstream << synchronize();
            std::error_code ec;
            std::filesystem::remove(utf8_path, ec);
        }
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
        auto big_file = ext->open_dstorage_file(big_path.string());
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
        auto file = ext->open_dstorage_file(path.string());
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
        auto file = ext->open_dstorage_file(path.string());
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
        auto file = ext->open_dstorage_file(path.string());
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
        auto mip_file = ext->open_dstorage_file(mip_path.string());
        auto mip_image = device.create_image<float>(PixelStorage::BYTE4, make_uint2(w, h), 2u);
        dstream << mip_file.copy_to(mip_image.view(1u)) << synchronize();
        auto mip_got = readback_image_level(compute_stream, mip_image, 1u);
        expect(bytes_equal(mip_got, mip_source.tight, "file->image2d(mip1)")) << "copying into a mip level must target that level only";

        // Sub-region of mip 1: level 1 of a 256x256 image is 128x128, so a 64x48
        // window at (32, 16) has to be validated against *that* level's extent
        // (`max(size >> mip_level, 1)`) and must only touch level 1.
        auto sub_image = device.create_image<float>(PixelStorage::BYTE4, make_uint2(w, h), 3u);
        auto mip_size = luisa::max(make_uint2(w, h) >> 1u, 1u);
        auto mip_zeros = luisa::vector<uint8_t>(
            static_cast<size_t>(mip_size.x) * mip_size.y * 4u, 0u);
        compute_stream << sub_image.view(1u).copy_from(luisa::span{mip_zeros}) << synchronize();
        auto sub_region = make_texture_source(PixelStorage::BYTE4, uint3{64u, 48u, 1u});
        auto sub_path = write_file("image2d_mip1_sub.bin", sub_region.padded);
        auto sub_file = ext->open_dstorage_file(sub_path.string());
        dstream << sub_file.copy_to(sub_image, make_uint2(32u, 16u), make_uint2(64u, 48u), 1u) << synchronize();
        auto sub_got = readback_image_level(compute_stream, sub_image, 1u);
        auto sub_expected = mip_zeros;
        for (uint32_t y = 0; y < 48u; ++y) {
            std::memcpy(sub_expected.data() + ((16u + y) * mip_size.x + 32u) * 4u,
                        sub_region.tight.data() + y * 64u * 4u, 64u * 4u);
        }
        expect(bytes_equal(sub_got, sub_expected, "file->image2d(mip1 sub-region)"))
            << "a sub-region on a non-zero mip must be placed on that level only";
    }

    // ---- 4b. block-compressed (BC1 / BC7) textures -------------------------
    // A BC plane has one source row per *block* row: 32x32 BC1 is 8x8 blocks,
    // i.e. 8 source rows of 64 bytes padded to the 256-byte pitch instead of 32
    // rows of 32 texels.  Sizing the source by the texel height (the old
    // `dstorage_texture_source_size`) made the DX split misalign `D3D12_BOX` and
    // the VK repack read up to 4x past the padded source.
    {
        struct BlockCase {
            PixelStorage storage;
            uint32_t width;
            uint32_t height;
            bool forces_split;
        };
        constexpr BlockCase block_cases[]{
            {PixelStorage::BC1, 32u, 32u, false},   // 64-byte rows: the pitch pads them
            {PixelStorage::BC7, 64u, 64u, false},   // 256-byte rows: pitch == tight row
            {PixelStorage::BC1, 100u, 64u, false},  // 25 blocks per row, padded
            {PixelStorage::BC7, 100u, 64u, false},
            {PixelStorage::BC1, 2048u, 2048u, true},// 2 MiB: split by block rows
        };
        expect(all(dstorage_texture_block_size(PixelStorage::BC1) == make_uint2(4u, 4u)));
        expect(all(dstorage_texture_block_size(PixelStorage::BC7) == make_uint2(4u, 4u)));
        expect(all(dstorage_texture_block_size(PixelStorage::ASTC_12x12) == make_uint2(12u, 12u)));
        // `BYTE4_SRGB` sits numerically between `BC7_SRGB` and `ASTC_4x4`, so a
        // range check would misclassify it: it must stay per-texel.
        expect(all(dstorage_texture_block_size(PixelStorage::BYTE4_SRGB) == make_uint2(1u, 1u)));
        expect(all(dstorage_texture_block_size(PixelStorage::BYTE4) == make_uint2(1u, 1u)));
        for (auto const &c : block_cases) {
            auto rows = dstorage_texture_row_count(c.storage, c.height);
            expect(rows == (c.height + 3u) / 4u) << "a BC plane has one row per block row";
            auto source = make_block_texture_source(c.storage, make_uint2(c.width, c.height));
            expect(source.padded.size() ==
                   dstorage_texture_row_pitch(c.storage, c.width) * rows)
                << "the BC source layout must be sized in block rows";
            if (c.forces_split) {
                expect(source.padded.size() > kStagingBufferSize)
                    << "the large BC case must exercise the staging split";
            }
            auto name = luisa::format("bc_{}x{}_{}.bin", c.width, c.height,
                                      luisa::to_underlying(c.storage));
            auto path = write_file(name, source.padded);
            auto file = ext->open_dstorage_file(path.string());
            expect(static_cast<bool>(file));
            auto image = device.create_image<float>(c.storage, make_uint2(c.width, c.height));
            dstream << file.copy_to(image) << synchronize();
            auto got = readback_image(compute_stream, image);
            expect(bytes_equal(got, source.tight,
                               luisa::format("file->image({} {}x{})",
                                             to_string(c.storage), c.width, c.height)))
                << "a block-compressed texture source must be laid out in block rows";
        }
        // Sub-region of a BC7 image: 32x32 texels = 8x8 blocks starting at block
        // (4, 4).  The transfer must land exactly there and leave the rest alone.
        // The CUDA backend rejects a block-compressed sub-region with a
        // non-zero x offset (`dstXInBytes` would need block-granular
        // arithmetic), so that case is skipped there.  The validation layer may
        // hide the underlying backend name, hence the `requested_backend` test.
        auto is_cuda = requested_backend == "cuda" || device.backend_name() == "cuda";
        if (!is_cuda) {
            constexpr uint32_t w = 64u, h = 64u;
            auto image = device.create_image<float>(PixelStorage::BC7, make_uint2(w, h));
            auto zeros = luisa::vector<uint8_t>(
                pixel_storage_size(PixelStorage::BC7, make_uint3(w, h, 1u)), 0u);
            compute_stream << image.copy_from(luisa::span{zeros}) << synchronize();
            auto region = make_block_texture_source(PixelStorage::BC7, make_uint2(32u, 32u));
            auto path = write_file("bc7_sub_region.bin", region.padded);
            auto file = ext->open_dstorage_file(path.string());
            dstream << file.copy_to(image, make_uint2(16u, 16u),
                                    make_uint2(32u, 32u), 0u)
                    << synchronize();
            auto got = readback_image(compute_stream, image);
            auto expected = zeros;
            auto image_row = pixel_storage_size(PixelStorage::BC7, make_uint3(w, 1u, 1u));
            auto region_row = pixel_storage_size(PixelStorage::BC7, make_uint3(32u, 1u, 1u));
            expect(image_row == 256u && region_row == 128u);
            for (size_t r = 0; r < 8u; ++r) {
                std::memcpy(expected.data() + (4u + r) * image_row + 4u * 16u,
                            region.tight.data() + r * region_row, region_row);
            }
            expect(bytes_equal(got, expected, "bc7 sub-region"))
                << "a block-aligned sub-region must land on its own blocks";
        }
    }

    // ---- 5. file -> volume (3D) -------------------------------------------
    {
        constexpr uint32_t w = 128u, h = 64u, d = 40u;
        auto source = make_texture_source(PixelStorage::BYTE4, uint3{w, h, d});
        // 512 * 64 * 40 = 1.25 MiB -> split across a 1 MiB staging buffer.
        expect(source.padded.size() > kStagingBufferSize) << "the volume case must exercise splitting";
        auto path = write_file("volume3d.bin", source.padded);
        auto file = ext->open_dstorage_file(path.string());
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
        // lifetime contract in luisa/runtime/rhi/device_interface.h).
        auto file = ext->open_dstorage_file(basic_path.string());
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
        auto pinned = ext->pin_dstorage_memory(host.data(), host.size());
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
        // `pin_memory(const void *, size_t)`: the DStorage path only ever reads a
        // pinned range, so a read-only host pointer must be accepted without
        // const_cast-ing at the call site.
        auto host = make_pattern(8192u, 0x0f0f0f0fu);
        auto const_bytes = luisa::span<const uint8_t>{host.data(), host.size()};
        auto pinned = ext->pin_dstorage_memory(const_bytes.data(), const_bytes.size());
        expect(static_cast<bool>(pinned))
            << "pin_memory(const void *, size_t) must accept a read-only range";
        auto buffer = device.create_buffer<uint8_t>(host.size());
        dstream << pinned.copy_to(buffer) << synchronize();
        expect(bytes_equal(readback_buffer(compute_stream, buffer), host, "const pin_memory"))
            << "a read-only pinned range must read back exactly";
    }
    {
        // Source-specific streams still accept their own source type.
        auto memory_stream = ext->create_dstorage_stream(
            DStorageStreamOption{DStorageStreamSource::MemorySource, kStagingBufferSize});
        expect(static_cast<bool>(memory_stream));
        auto host = make_pattern(4096u);
        auto pinned = ext->pin_dstorage_memory(host.data(), host.size());
        auto buffer = device.create_buffer<uint8_t>(4096u);
        memory_stream << pinned.copy_to(buffer) << synchronize();
        auto got = readback_buffer(compute_stream, buffer);
        expect(bytes_equal(got, host, "memory-only stream")) << "a MemorySource stream must serve memory reads";
    }

    // ---- 7. AnySource stream: both source kinds in one queue ---------------
    {
        auto host = make_pattern(2048u);
        auto pinned = ext->pin_dstorage_memory(host.data(), host.size());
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

    // ---- 7b. AnySource WAW stress: alternating sources, one command list ----
    // An `AnySource` stream is backed by two *independent* native queues (one per
    // source type), so alternating file- and memory-sourced writes to the same
    // buffer is a WAW hazard: without an explicit cross-queue fence the memory
    // queue can overtake the file queue and the final content becomes
    // non-deterministic.  Every round count is dispatched as a single
    // `CommandList`, so the ordering *within* one submission is covered too.
    {
        constexpr size_t kBytes = 4096u;
        constexpr uint32_t kRoundCounts[]{1u, 2u, 3u, 4u, 8u, 64u};
        auto file_pattern = make_pattern(kBytes, 0x1234abcdu);
        auto memory_pattern = make_pattern(kBytes, 0x5678ef01u);
        auto waw_path = write_file("waw_file.bin", file_pattern);
        auto file = ext->open_dstorage_file(waw_path.string());
        auto pinned = ext->pin_dstorage_memory(memory_pattern.data(), memory_pattern.size());
        expect(static_cast<bool>(file) && static_cast<bool>(pinned));
        auto sentinel = luisa::vector<uint8_t>(kBytes, 0x77u);
        // Reported without aborting so one failure still shows every round count.
        auto matches = [](luisa::span<const uint8_t> got,
                          luisa::span<const uint8_t> want,
                          uint32_t rounds) noexcept {
            if (got.size() != want.size()) {
                LUISA_WARNING("[AnySource WAW stress, {} round(s)] size mismatch: "
                              "{} byte(s) vs {} byte(s).",
                              rounds, got.size(), want.size());
                return false;
            }
            for (size_t i = 0u; i < got.size(); ++i) {
                if (got[i] != want[i]) {
                    LUISA_WARNING("[AnySource WAW stress, {} round(s)] first mismatch "
                                  "at byte {}: got 0x{:02x}, expected 0x{:02x}.",
                                  rounds, i, got[i], want[i]);
                    return false;
                }
            }
            return true;
        };
        for (auto rounds : kRoundCounts) {
            auto shared = device.create_buffer<uint8_t>(kBytes);
            compute_stream << shared.copy_from(luisa::span{sentinel}) << synchronize();
            if (validation_enabled) {
                // The validation layer rejects two `DStorageReadCommand`s that
                // write the same destination range *within one submission*, so the
                // alternation is dispatched one submission per round here.  That
                // still covers the cross-submission half of the ordering contract.
                for (uint32_t round = 0u; round < rounds; ++round) {
                    if (round % 2u == 0u) {
                        dstream << file.copy_to(shared);
                    } else {
                        dstream << pinned.copy_to(shared);
                    }
                }
                dstream << synchronize();
            } else {
                DStorageCommandList alternation;
                alternation.reserve(rounds, 0u);
                for (uint32_t round = 0u; round < rounds; ++round) {
                    // Even rounds read the file, odd rounds the pinned range.
                    if (round % 2u == 0u) {
                        alternation << file.copy_to(shared);
                    } else {
                        alternation << pinned.copy_to(shared);
                    }
                }
                dstream << alternation.commit() << synchronize();
            }
            // Rounds are 0-based, so an even round count ends on a memory write.
            auto expected = (rounds % 2u == 0u) ? memory_pattern : file_pattern;
            expect(matches(readback_buffer(compute_stream, shared), expected, rounds))
                << luisa::format("alternating file/memory writes on one AnySource "
                                 "stream must stay ordered ({} round(s))",
                                 rounds);
        }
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
        ext->dstorage_compress(source.padded.data(), source.padded.size(),
                      DStorageCompression::GDeflate,
                      DStorageCompressionQuality::Default, compressed);
        expect(!compressed.empty()) << "compress() must produce output";
        LUISA_INFO("GDeflate: {} byte(s) -> {} byte(s).", source.padded.size(), compressed.size());
        auto path = write_file("compressed.gdeflate",
                               luisa::span{reinterpret_cast<const uint8_t *>(compressed.data()),
                                           compressed.size()});
        auto file = ext->open_dstorage_file(path.string());
        expect(static_cast<bool>(file));
        auto image = device.create_image<float>(PixelStorage::BYTE4, make_uint2(w, h));
        dstream << file.copy_to(image, DStorageCompression::GDeflate) << synchronize();
        auto got = readback_image(compute_stream, image);
        expect(bytes_equal(got, source.tight, "gdeflate->image2d")) << "GDeflate decompression must reproduce the source";
    } else {
        LUISA_INFO("Backend '{}' does not support GDeflate; skipping the compression round-trip.",
                   device.backend_name());
    }

    // ---- 8b. concurrent `compress()` ---------------------------------------
    // `IDStorageCompressionCodec` is documented as *not* thread-safe, so a single
    // shared codec corrupts the output (or worse) as soon as two callers compress
    // concurrently.  Eight threads compressing the same input must therefore all
    // produce an identical, decodable stream.
    if (supports_gdeflate) {
        constexpr size_t kWorkers = 8u;
        constexpr size_t kCompressBytes = 64u << 10;
        auto payload = make_pattern(kCompressBytes, 0x24681357u);
        luisa::vector<luisa::vector<std::byte>> outputs(kWorkers);
        luisa::vector<std::thread> workers(kWorkers);
        for (size_t i = 0u; i < kWorkers; ++i) {
            workers[i] = std::thread{[&ext, &payload, &outputs, i] {
                ext->dstorage_compress(payload.data(), payload.size(),
                              DStorageCompression::GDeflate,
                              DStorageCompressionQuality::Default, outputs[i]);
            }};
        }
        for (auto &worker : workers) { worker.join(); }
        auto identical = outputs[0].size() != 0u;
        for (size_t i = 1u; i < kWorkers && identical; ++i) {
            identical = outputs[i].size() == outputs[0].size() &&
                        std::memcmp(outputs[i].data(), outputs[0].data(),
                                    outputs[0].size()) == 0;
        }
        expect(identical) << "concurrent compress() calls must produce identical streams";
        for (size_t i = 0u; i < kWorkers; ++i) {
            auto path = write_file(
                luisa::format("concurrent_compress_{}.gdeflate", i),
                luisa::span{reinterpret_cast<const uint8_t *>(outputs[i].data()),
                            outputs[i].size()});
            auto file = ext->open_dstorage_file(path.string());
            expect(static_cast<bool>(file));
            auto buffer = device.create_buffer<uint8_t>(kCompressBytes);
            dstream << file.copy_to(buffer, DStorageCompression::GDeflate) << synchronize();
            expect(bytes_equal(readback_buffer(compute_stream, buffer), payload,
                               luisa::format("concurrent compress round trip {}", i)))
                << "a stream produced by a concurrent compress() must decode exactly";
        }
    }

    // ---- 9. device-only Event / TimelineEvent signal & wait ----------------
    // All sub-cases below chain DStorage stream <-> compute/copy streams via
    // `Event` and `TimelineEvent` with ZERO host `synchronize()` between
    // producer and consumer; only one final readback sync runs at the end of
    // each sub-case to verify the GPU-ordered results.
    if (!g_skip_event_sync) {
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
        auto file_a = ext->open_dstorage_file(file_a_path.string());
        auto file_b = ext->open_dstorage_file(file_b_path.string());
        auto file_c = ext->open_dstorage_file(file_c_path.string());
        auto pinned_b = ext->pin_dstorage_memory(pat_b.data(), pat_b.size());
        auto pinned_d = ext->pin_dstorage_memory(pat_d.data(), pat_d.size());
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
            auto tex_file = ext->open_dstorage_file(tex_path.string());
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
            auto file_stream = ext->create_dstorage_stream(file_opt);

            DStorageStreamOption mem_opt;
            mem_opt.source = DStorageStreamSource::MemorySource;
            mem_opt.staging_buffer_size = kStagingBufferSize;
            auto mem_stream = ext->create_dstorage_stream(mem_opt);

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
        auto file = ext->open_dstorage_file(path.string());
        auto buffer = device.create_buffer<uint8_t>(source.padded.size());
        auto image = device.create_image<float>(PixelStorage::BYTE4, make_uint2(256u, 128u));
        dstream << file.copy_to(buffer) << synchronize();
        dstream << file.copy_to(image) << synchronize();
        expect(bytes_equal(readback_buffer(compute_stream, buffer), source.padded, "repeat->buffer"))
            << "repeated copies must reuse the staging ring correctly";
        expect(bytes_equal(readback_image(compute_stream, image), source.tight, "repeat->image"))
            << "repeated texture copies must reuse the staging ring correctly";
    }

    // ---- 11. backend-allocated host memory (allocate_host_memory) ---------
    // A backend allocation is DMA-ready, so a memory-sourced read of it is a
    // zero-copy transfer on VK/CUDA (DX copies it through the staging buffer,
    // which is still correct).
    {
        auto host_memory_case = [&](bool write_combined) {
            auto label = write_combined ? " (write_combined)" : " (cached)";
            DStorageHostMemoryOption mem_option;
            mem_option.write_combined = write_combined;
            auto payload = make_pattern(kStagingBufferSize, 0x5a5a0001u);
            auto mem = ext->allocate_dstorage_host_memory(payload.size(), mem_option);
            if (!mem) {
                expect(!caps.supports_host_allocation)
                    << "allocate_host_memory() must succeed when the backend reports support";
                return;
            }
            expect(mem.size_bytes() == payload.size())
                << "allocate_host_memory() must round-trip the requested size";
            expect(mem.data() != nullptr);
            expect(mem.span().size() == payload.size());
            std::memcpy(mem.data(), payload.data(), payload.size());

            // host memory -> buffer
            {
                auto buffer = device.create_buffer<uint8_t>(payload.size());
                dstream << mem.view().copy_to(buffer) << synchronize();
                expect(bytes_equal(readback_buffer(compute_stream, buffer), payload,
                                   luisa::string{"host_memory"} + label + "->buffer"))
                    << "allocate_host_memory -> buffer must be byte exact";
            }
            // host memory -> 2D image (pitch-aligned source layout)
            {
                constexpr uint32_t w = 128u, h = 64u;
                auto source = make_texture_source(PixelStorage::BYTE4, uint3{w, h, 1u});
                expect(source.padded.size() <= mem.size_bytes())
                    << "the texture source must fit into the host allocation";
                std::memcpy(mem.data(), source.padded.data(), source.padded.size());
                auto image = device.create_image<float>(PixelStorage::BYTE4, make_uint2(w, h));
                dstream << mem.view(0u, source.padded.size()).copy_to(image) << synchronize();
                expect(bytes_equal(readback_image(compute_stream, image), source.tight,
                                   luisa::string{"host_memory"} + label + "->image"))
                    << "allocate_host_memory -> image must be byte exact";
            }
            // file -> raw host memory (the destination side of a read)
            {
                auto path = write_file("host_memory_dst.bin", make_pattern(4096u, 0x1234u));
                auto file = ext->open_dstorage_file(path.string());
                expect(static_cast<bool>(file));
                std::memset(mem.data(), 0, 4096u);
                dstream << file.copy_to(mem.data(), 4096u) << synchronize();
                expect(bytes_equal(luisa::span{static_cast<const uint8_t *>(mem.data()), size_t{4096u}},
                                   make_pattern(4096u, 0x1234u),
                                   luisa::string{"file->host_memory"} + label))
                    << "file -> raw host memory must be byte exact";
            }
        };
        host_memory_case(false);
        host_memory_case(true);
    }

    // ---- 12. batched reads (DStorageReadBatchCommand) ---------------------
    // An ordered batch: several sources and every destination kind, in one
    // command.  Ordering must behave exactly like the equivalent sequence of
    // single reads.
    {
        constexpr size_t kFragmentBytes = 4096u;
        auto payload_a = make_pattern(kFragmentBytes * 4u, 0xaa000001u);
        auto payload_b = make_pattern(kFragmentBytes * 4u, 0xbb000002u);
        auto path_a = write_file("batch_a.bin", payload_a);
        auto path_b = write_file("batch_b.bin", payload_b);
        auto batch_a = ext->open_dstorage_file(path_a.string());
        auto batch_b = ext->open_dstorage_file(path_b.string());
        expect(static_cast<bool>(batch_a) && static_cast<bool>(batch_b));

        auto buffer = device.create_buffer<uint8_t>(kFragmentBytes * 8u);
        auto fill = luisa::vector<uint8_t>(kFragmentBytes * 8u, 0x5au);
        compute_stream << buffer.copy_from(luisa::span{fill}) << synchronize();
        auto raw = luisa::vector<uint8_t>(kFragmentBytes, 0u);
        auto source = make_texture_source(PixelStorage::BYTE4, uint3{16u, 16u, 1u});
        auto texture_path = write_file("batch_tex.bin", source.padded);
        auto texture_file = ext->open_dstorage_file(texture_path.string());
        auto image = device.create_image<float>(PixelStorage::BYTE4, make_uint2(16u, 16u));
        auto host_memory = ext->allocate_dstorage_host_memory(kFragmentBytes, {});

        DStorageReadBatchBuilder builder;
        builder.reserve(5u);
        builder.set_tag(0x1234u);
        builder.add(batch_a.view(0u, kFragmentBytes), buffer.view(0u, kFragmentBytes));
        builder.add(batch_b.view(kFragmentBytes, kFragmentBytes),
                    buffer.view(kFragmentBytes, kFragmentBytes));
        builder.add(batch_a.view(kFragmentBytes, kFragmentBytes),
                    buffer.view(kFragmentBytes * 2u, kFragmentBytes));
        builder.add(texture_file, image);
        builder.add(batch_b.view(0u, kFragmentBytes / 2u), raw.data(), kFragmentBytes / 2u);
        expect(builder.size() == 5u);
        expect(!builder.empty());
        expect(builder.tag() == 0x1234u);
        expect(to_underlying(builder.flags()) == 0u) << "an ordered batch carries no flags";
        dstream << builder.build() << synchronize();
        expect(builder.empty()) << "build() must hand the descriptors over";

        auto got = readback_buffer(compute_stream, buffer);
        auto expected = fill;
        std::memcpy(expected.data(), payload_a.data(), kFragmentBytes);
        std::memcpy(expected.data() + kFragmentBytes, payload_b.data() + kFragmentBytes, kFragmentBytes);
        std::memcpy(expected.data() + kFragmentBytes * 2u, payload_a.data() + kFragmentBytes, kFragmentBytes);
        expect(bytes_equal(got, expected, "ordered batch -> buffer"))
            << "an ordered batch must behave like the equivalent single reads";
        expect(bytes_equal(readback_image(compute_stream, image), source.tight,
                           "ordered batch -> image"))
            << "an ordered batch must fill a texture destination";
        expect(bytes_equal(luisa::span{raw.data(), kFragmentBytes / 2u},
                           luisa::span{payload_b.data(), kFragmentBytes / 2u},
                           "ordered batch -> raw memory"))
            << "an ordered batch must fill a raw-memory destination";
        if (host_memory) {
            // Host memory as a *source* inside a batch.
            auto mem_source = make_pattern(kFragmentBytes, 0xcc000003u);
            std::memcpy(host_memory.data(), mem_source.data(), kFragmentBytes);
            DStorageReadBatchBuilder host_builder;
            host_builder.add(host_memory, buffer.view(kFragmentBytes * 3u, kFragmentBytes));
            dstream << host_builder.build() << synchronize();
            auto got_host = readback_buffer(compute_stream, buffer);
            auto expected_host = expected;
            std::memcpy(expected_host.data() + kFragmentBytes * 3u, mem_source.data(), kFragmentBytes);
            expect(bytes_equal(got_host, expected_host, "batch(host memory) -> buffer"))
                << "a batch entry may read backend-allocated host memory";
        }
    }
    // An `UnorderedDestinations` batch: 256 scattered 4 KiB fragments submitted
    // in *reverse* destination order.  Byte-exactness proves that neither the
    // reordering (DX/NVMe coalescing, CUDA batch submission) nor the skipped
    // overlap barriers (VK) ever drop or swap a fragment.
    {
        constexpr size_t kFragments = 256u;
        constexpr size_t kFragmentBytes = 4096u;
        auto payload = make_pattern(kFragments * kFragmentBytes, 0xdd000004u);
        auto path = write_file("batch_unordered.bin", payload);
        auto file = ext->open_dstorage_file(path.string());
        expect(static_cast<bool>(file));
        auto buffer = device.create_buffer<uint8_t>(kFragments * kFragmentBytes);
        auto fill = luisa::vector<uint8_t>(kFragments * kFragmentBytes, 0x77u);
        compute_stream << buffer.copy_from(luisa::span{fill}) << synchronize();

        DStorageReadBatchBuilder builder;
        builder.reserve(kFragments);
        builder.set_unordered();
        expect(to_underlying(builder.flags()) ==
               to_underlying(DStorageBatchFlags::UnorderedDestinations))
            << "set_unordered() must record the flag";
        for (size_t i = 0u; i < kFragments; ++i) {
            auto fragment = kFragments - 1u - i;// reversed destination order
            builder.add(file.view(fragment * kFragmentBytes, kFragmentBytes),
                        buffer.view(fragment * kFragmentBytes, kFragmentBytes));
        }
        expect(builder.size() == kFragments);
        dstream << builder.build() << synchronize();
        expect(bytes_equal(readback_buffer(compute_stream, buffer), payload,
                           "unordered batch (256 fragments, reversed)"))
            << "an UnorderedDestinations batch must be byte exact";
    }

    // ---- 13. streaming file open (no whole-file mapping) ------------------
    // `allow_full_mmap = false` + `bypass_os_cache = true` exercises the
    // streaming fallback on CUDA (positional reads, no cuMemHostRegister) and
    // the unmapped positional-read path on VK; DX keeps its native BypassIO
    // path and only logs the conflict.
    {
        DStorageFileOpenOption open_option;
        open_option.sequential_access = true;
        open_option.bypass_os_cache = true;
        open_option.allow_full_mmap = false;
        auto payload = make_pattern(kStagingBufferSize * 3u + 4321u, 0xee000005u);
        auto path = write_file("streaming.bin", payload);
        auto file = ext->open_dstorage_file(path.string(), open_option);
        expect(static_cast<bool>(file)) << "a streaming open must succeed";
        expect(file.size_bytes() == payload.size());
        auto buffer = device.create_buffer<uint8_t>(payload.size());
        dstream << file.copy_to(buffer) << synchronize();
        expect(bytes_equal(readback_buffer(compute_stream, buffer), payload,
                           "streaming file -> buffer"))
            << "a streamed file must read back byte exact";

        auto source = make_texture_source(PixelStorage::BYTE4, uint3{256u, 128u, 1u});
        auto texture_path = write_file("streaming_tex.bin", source.padded);
        auto texture_file = ext->open_dstorage_file(texture_path.string(), open_option);
        expect(static_cast<bool>(texture_file));
        auto image = device.create_image<float>(PixelStorage::BYTE4, make_uint2(256u, 128u));
        dstream << texture_file.copy_to(image) << synchronize();
        expect(bytes_equal(readback_image(compute_stream, image), source.tight,
                           "streaming file -> image"))
            << "a streamed file must fill a texture destination";

    // ---- 13b. CUDA bounded positional-upload ring geometry ----------------
    // The default `Auto` route stays lazy: mapped files never allocate the ring.
    // positional read initializes it on demand, while forced HostStaged creates
    // it eagerly.  A one-page/one-slot stream must sustain the whole multi-MiB
    // payload without the removed pageable+stream-synchronize fallback.
    if (device.backend_name() == "cuda" &&
        ext->query_dstorage_capabilities().supports_upload_host_staged_io) {
        auto lazy_stream = ext->create_dstorage_stream(DStorageStreamOption{});
        expect(static_cast<bool>(lazy_stream)) << "a lazy Auto upload stream is creatable";
        if (lazy_stream) {
            expect(lazy_stream.query_info().effective_staging_buffer_size == 0u)
                << "Auto does not allocate a positional ring before its first use";
            lazy_stream << file.copy_to(buffer) << synchronize();
            expect(bytes_equal(readback_buffer(compute_stream, buffer), payload,
                               "lazy positional file -> buffer"))
                << "the first positional use initializes a correct ring";
            auto lazy_info = lazy_stream.query_info();
            expect(lazy_info.effective_staging_buffer_size != 0u)
                << "the initialized Auto ring reports its actual geometry";
            expect(lazy_info.effective_io_threads != 0u)
                << "the initialized ring reports its reader count";
        }

        DStorageStreamOption single_slot_option;
        single_slot_option.staging_buffer_size = 4096u;
        single_slot_option.upload_file_io_mode = DStorageUploadFileIOMode::HostStaged;
        auto single_slot = ext->create_dstorage_stream(single_slot_option);
        expect(static_cast<bool>(single_slot)) << "a one-page HostStaged ring is creatable";
        if (single_slot) {
            expect(single_slot.query_info().effective_staging_buffer_size == 4096u)
                << "forced HostStaged eagerly allocates exactly the one-page budget";
            single_slot << file.copy_to(buffer) << synchronize();
            expect(bytes_equal(readback_buffer(compute_stream, buffer), payload,
                               "single-slot positional file -> buffer"))
                << "a single slot sustains hundreds of reads and H2D copies";
        }

        auto sub_page_option = single_slot_option;
        sub_page_option.staging_buffer_size = 100u;
        auto sub_page = ext->create_dstorage_stream(sub_page_option);
        expect(!sub_page)
            << "a sub-page explicit HostStaged budget is rejected, never rounded up";
    }
    }

    // ---- 14. stream priority + queue capacity -----------------------------
    {
        DStorageStreamOption priority_option;
        priority_option.source = DStorageStreamSource::AnySource;
        priority_option.staging_buffer_size = kStagingBufferSize;
        priority_option.priority = DStoragePriority::High;
        priority_option.queue_capacity = 256u;
        auto priority_stream = ext->create_dstorage_stream(priority_option);
        expect(static_cast<bool>(priority_stream))
            << "a stream with an explicit priority/queue capacity must be created";
        if (priority_stream) {
            auto buffer = device.create_buffer<uint8_t>(4096u);
            priority_stream << basic_file.copy_to(buffer) << synchronize();
            expect(bytes_equal(readback_buffer(compute_stream, buffer), make_pattern(4096u),
                               "high-priority stream read"))
                << "an explicitly prioritized stream must still copy byte exact";
        }
    }


    // ---- 15. Phase 2: explicit texture source layouts (Tight / Custom) -----
    // `Tight` (no row padding at all) and `Custom` (caller-supplied pitches) must
    // produce exactly the same texels as the historical 256-byte-aligned layout,
    // from a file *and* from host memory, on every backend.
    {
        struct LayoutCase {
            PixelStorage storage;
            uint32_t width;
            uint32_t height;
            DStorageTextureLayout layout;
            uint32_t row_pitch;
        };
        constexpr LayoutCase layout_cases[]{
            {PixelStorage::BYTE4, 100u, 32u, DStorageTextureLayout::Tight, 0u},
            {PixelStorage::BYTE4, 100u, 32u, DStorageTextureLayout::Custom, 512u},
            {PixelStorage::BYTE4, 33u, 17u, DStorageTextureLayout::Tight, 0u},
            {PixelStorage::BYTE4, 33u, 17u, DStorageTextureLayout::Custom, 512u},
            {PixelStorage::BC7, 32u, 32u, DStorageTextureLayout::Tight, 0u},
            {PixelStorage::BC7, 32u, 32u, DStorageTextureLayout::Custom, 512u},
        };
        for (auto index = 0u; index < static_cast<uint32_t>(std::size(layout_cases)); ++index) {
            auto const &c = layout_cases[index];
            auto size = make_uint3(c.width, c.height, 1u);
            auto source = make_layout_texture_source(c.storage, size, c.layout, c.row_pitch, 0u);
            auto tight_row = dstorage_texture_tight_row_pitch(c.storage, c.width);
            auto label = luisa::format("{}({}) {}x{} tight_row={} pitch={} bytes={}",
                                       to_underlying(c.storage), index, c.width, c.height,
                                       tight_row,
                                       dstorage_texture_effective_row_pitch(
                                           c.storage, c.width, c.layout, c.row_pitch),
                                       source.data.size());
            expect(source.tight.size() ==
                   pixel_storage_size(c.storage, size))
                << "the tight reference must match the destination footprint";
            if (c.layout == DStorageTextureLayout::Tight) {
                expect(source.data.size() == source.tight.size())
                    << "a Tight source must be exactly the tightly packed footprint";
            }
            // file -> texture
            {
                auto path = write_file(luisa::format("layout_{}.bin", index), source.data);
                auto file = ext->open_dstorage_file(path.string());
                expect(static_cast<bool>(file));
                auto image = device.create_image<float>(c.storage, make_uint2(c.width, c.height));
                dstream << file.copy_to(image, c.layout, DStorageCompression::None,
                                        c.row_pitch, 0u)
                        << synchronize();
                expect(bytes_equal(readback_image(compute_stream, image), source.tight,
                                   label + " file"))
                    << "a " << label << " source read from a file must reproduce the texels";
            }
            // host memory -> texture
            {
                auto mem = ext->allocate_dstorage_host_memory(source.data.size());
                expect(static_cast<bool>(mem));
                std::memcpy(mem.data(), source.data.data(), source.data.size());
                auto image = device.create_image<float>(c.storage, make_uint2(c.width, c.height));
                dstream << mem.view().copy_to(image, c.layout, DStorageCompression::None,
                                              c.row_pitch, 0u)
                        << synchronize();
                expect(bytes_equal(readback_image(compute_stream, image), source.tight,
                                   label + " memory"))
                    << "a " << label << " source read from host memory must reproduce the texels";
            }
        }
    }

    // ---- 16. Phase 2: mip chains (`copy_to_mips`) --------------------------
    // A whole 5-level chain (128x128 -> 8x8) is loaded by ONE request, with both
    // the pitch-aligned and the tight source layout, and every level is verified.
    {
        constexpr uint32_t kBase = 128u;
        constexpr uint32_t kLevels = 5u;
        for (auto tight : {false, true}) {
            auto layout = tight ? DStorageTextureLayout::Tight
                                : DStorageTextureLayout::RowPitchAligned256;
            luisa::vector<uint8_t> chain;
            luisa::vector<luisa::vector<uint8_t>> expected;
            for (auto level = 0u; level < kLevels; ++level) {
                auto mip = make_uint3(std::max(kBase >> level, 1u),
                                      std::max(kBase >> level, 1u), 1u);
                auto source = make_layout_texture_source(
                    PixelStorage::BYTE4, mip, layout, 0u, 0u, 0x7e);
                chain.insert(chain.end(), source.data.begin(), source.data.end());
                expected.emplace_back(std::move(source.tight));
            }
            auto bytes = dstorage_multi_subresource_source_size(
                PixelStorage::BYTE4, make_uint3(kBase, kBase, 1u), 0u, kLevels, layout);
            expect(bytes == chain.size())
                << "the packed chain size must match dstorage_multi_subresource_source_size()";
            auto label = tight ? "tight" : "pitch-aligned";
            auto path = write_file(luisa::format("mip_chain_{}.bin", label), chain);
            auto file = ext->open_dstorage_file(path.string());
            expect(static_cast<bool>(file));
            auto image = device.create_image<float>(PixelStorage::BYTE4,
                                                   make_uint2(kBase, kBase), kLevels);
            expect(image.mip_levels() >= kLevels)
                << "the destination image must have the whole chain";
            dstream << file.copy_to_mips(image, 0u, kLevels, layout) << synchronize();
            for (auto level = 0u; level < kLevels; ++level) {
                expect(bytes_equal(readback_image_level(compute_stream, image, level),
                                   expected[level],
                                   luisa::format("mip chain {} level {}", label, level)))
                    << "every mip level of a single copy_to_mips() must be byte exact";
            }
        }
    }

    // ---- 17. Phase 2: stateful `DStorageCompressor` ------------------------
    if (supports_gdeflate) {
        constexpr size_t kCompressBytes = 200u * 1024u;
        auto payload = make_pattern(kCompressBytes, 0x51ed270bu);
        auto compressor = ext->create_dstorage_compressor(DStorageCompression::GDeflate);
        expect(compressor != nullptr)
            << "create_compressor(GDeflate) must return a compressor";
        auto copy_compressor = ext->create_dstorage_compressor(DStorageCompression::None);
        expect(copy_compressor != nullptr)
            << "create_compressor(None) must return a compressor";
        expect(!ext->create_dstorage_compressor(DStorageCompression::LZMA))
            << "create_compressor() must return null for an unsupported codec";
        // `None` is an exact copy.
        {
            auto bound = copy_compressor->compress_bound(payload.size());
            expect(bound >= payload.size()) << "compress_bound() must cover the input";
            luisa::vector<std::byte> copied(bound);
            auto written = copy_compressor->compress(payload.data(), payload.size(),
                                                     copied.data(), copied.size());
            expect(written == payload.size()) << "the copy compressor must return the input size";
            expect(std::memcmp(copied.data(), payload.data(), payload.size()) == 0)
                << "the copy compressor must be byte exact";
        }
        auto bound = compressor->compress_bound(payload.size());
        expect(bound >= payload.size()) << "GDeflate compress_bound() must cover the input";
        // One allocation for the whole loop: `compress()` writes the caller's
        // buffer and must never reallocate or leave the tail in place.
        luisa::vector<std::byte> buffer(bound);
        auto first = compressor->compress(payload.data(), payload.size(),
                                          buffer.data(), buffer.size());
        expect(first != 0u) << "GDeflate compress() must succeed";
        expect(first <= buffer.size()) << "compress() must stay inside the given buffer";
        luisa::vector<std::byte> reference(first);
        std::memcpy(reference.data(), buffer.data(), first);
        for (auto round = 0u; round < 4u; ++round) {
            std::memset(buffer.data(), 0xcd, buffer.size());
            auto again = compressor->compress(payload.data(), payload.size(),
                                              buffer.data(), buffer.size());
            expect(again == first)
                << "repeated compress() calls must be deterministic";
            expect(again == first &&
                   std::memcmp(buffer.data(), reference.data(), first) == 0)
                << "repeated compress() calls must be byte identical";
        }
        // A destination smaller than `compress_bound()` may fail or be truncated
        // (DirectStorage's `CompressBuffer` reports success with a short stream),
        // but it must never claim to have written past the caller's buffer.
        luisa::vector<std::byte> too_small(16u);
        auto truncated = compressor->compress(payload.data(), payload.size(),
                                             too_small.data(), too_small.size());
        expect(truncated <= too_small.size())
            << "compress() must never report more byte(s) than the destination holds";
        // The stream produced by the compressor must decode through the backend.
        auto path = write_file("compressor.gdeflate",
                               luisa::span{reinterpret_cast<const uint8_t *>(reference.data()),
                                           reference.size()});
        auto file = ext->open_dstorage_file(path.string());
        expect(static_cast<bool>(file));
        auto decoded = device.create_buffer<uint8_t>(payload.size());
        dstream << file.copy_to(decoded, DStorageCompression::GDeflate) << synchronize();
        expect(bytes_equal(readback_buffer(compute_stream, decoded), payload,
                           "compressor->buffer"))
            << "a stream produced by DStorageCompressor must decode exactly";
        // One exclusively owned compressor per thread: no locking, no shared state.
        constexpr uint32_t kWorkers = 4u;
        luisa::vector<luisa::unique_ptr<DStorageCompressor>> compressors(kWorkers);
        luisa::vector<luisa::vector<std::byte>> outputs(kWorkers);
        for (auto i = 0u; i < kWorkers; ++i) {
            compressors[i] = ext->create_dstorage_compressor(
                DStorageCompression::GDeflate,
                DStorageCompressionQuality::Default, 2u);
            expect(compressors[i] != nullptr)
                << "create_compressor() must honour an explicit thread count";
            outputs[i].resize(compressors[i]->compress_bound(payload.size()));
        }
        luisa::vector<std::thread> workers(kWorkers);
        for (auto i = 0u; i < kWorkers; ++i) {
            workers[i] = std::thread{[&, i] {
                auto written = compressors[i]->compress(
                    payload.data(), payload.size(),
                    outputs[i].data(), outputs[i].size());
                outputs[i].resize(written);
            }};
        }
        for (auto &worker : workers) { worker.join(); }
        for (auto i = 0u; i < kWorkers; ++i) {
            expect(outputs[i].size() == reference.size() &&
                   (reference.empty() ||
                    std::memcmp(outputs[i].data(), reference.data(), reference.size()) == 0))
                << "a per-thread compressor must produce the same stream";
        }
    } else {
        LUISA_INFO("Backend '{}' has no GDeflate compressor; skipping the "
                   "DStorageCompressor section.", device.backend_name());
    }

    // ---- 18. Phase 3: fire-and-forget lifetime (deferred retirement) ------
    // A `DStorageFile` (from `open_file()`) and a `DStorageHostMemory` (from
    // `allocate_host_memory()`) are owned by the backend for every in-flight
    // request, so destroying the frontend handle right after the dispatch is both
    // safe and non-blocking: the transfer still completes byte-exact.
    {
        constexpr size_t kDeferredBytes = 4ull << 20;
        auto payload = make_pattern(kDeferredBytes, 0x5a17c0deu);
        auto path = write_file("deferred_retire.bin", payload);
        // 18.1: file destroyed before `synchronize()`.
        {
            auto buffer = device.create_buffer<uint8_t>(kDeferredBytes);
            {
                auto file = ext->open_dstorage_file(path.string());
                expect(static_cast<bool>(file));
                dstream << file.copy_to(buffer);
                // No `synchronize()`: `file` dies while the transfer is in flight.
            }
            dstream << synchronize();
            expect(bytes_equal(readback_buffer(compute_stream, buffer), payload,
                               "deferred file"))
                << "a DStorageFile destroyed before synchronize() must still transfer "
                   "byte-exact contents";
        }
        // 18.2: backend-allocated host memory destroyed before `synchronize()`.
        {
            auto buffer = device.create_buffer<uint8_t>(kDeferredBytes);
            {
                auto mem = ext->allocate_dstorage_host_memory(kDeferredBytes);
                expect(static_cast<bool>(mem))
                    << "every DStorage backend of this test provides allocate_host_memory()";
                if (mem) {
                    std::memcpy(mem.data(), payload.data(), payload.size());
                    dstream << mem.copy_to(buffer);
                    // `mem` dies here, before the stream is synchronized.
                }
            }
            dstream << synchronize();
            expect(bytes_equal(readback_buffer(compute_stream, buffer), payload,
                               "deferred host memory"))
                << "a DStorageHostMemory destroyed before synchronize() must still "
                   "transfer byte-exact contents";
        }
        // 18.3: Stream A moves 32 MiB while Stream B opens, submits and closes 16
        // files - Stream B's teardown must neither stall nor corrupt Stream A.
        {
            constexpr size_t kBigBytes = 32ull << 20;
            constexpr uint32_t kSmallFiles = 16u;
            constexpr size_t kSmallBytes = 256ull << 10;
            auto big_payload = make_pattern(kBigBytes, 0x2b19u);
            auto big_path = write_file("deferred_big.bin", big_payload);
            auto big_buffer = device.create_buffer<uint8_t>(kBigBytes);
            auto stream_a = ext->create_dstorage_stream(option);
            auto stream_b = ext->create_dstorage_stream(option);
            expect(static_cast<bool>(stream_a) && static_cast<bool>(stream_b))
                << "two more DStorage streams must be creatable";
            if (stream_a && stream_b) {
                auto big_file = ext->open_dstorage_file(big_path.string());
                expect(static_cast<bool>(big_file));
                stream_a << big_file.copy_to(big_buffer);
                luisa::vector<luisa::vector<uint8_t>> small_payloads;
                luisa::vector<Buffer<uint8_t>> small_buffers;
                small_payloads.reserve(kSmallFiles);
                small_buffers.reserve(kSmallFiles);
                for (auto i = 0u; i < kSmallFiles; ++i) {
                    auto small = make_pattern(kSmallBytes, 0x1000u + i);
                    auto small_path = write_file(
                        luisa::format("deferred_multi_{}.bin", i), small);
                    auto small_buffer = device.create_buffer<uint8_t>(kSmallBytes);
                    {
                        auto small_file = ext->open_dstorage_file(small_path.string());
                        expect(static_cast<bool>(small_file));
                        stream_b << small_file.copy_to(small_buffer);
                        // The handle dies here, while Stream A is still moving the
                        // 32 MiB payload.
                    }
                    small_payloads.emplace_back(std::move(small));
                    small_buffers.emplace_back(std::move(small_buffer));
                }
                stream_a << synchronize();
                stream_b << synchronize();
                expect(bytes_equal(readback_buffer(compute_stream, big_buffer), big_payload,
                                   "multi-stream big"))
                    << "closing files on another stream must not disturb a transfer";
                for (auto i = 0u; i < kSmallFiles; ++i) {
                    expect(bytes_equal(readback_buffer(compute_stream, small_buffers[i]),
                                       small_payloads[i],
                                       luisa::format("multi-stream file {}", i)))
                        << "every fire-and-forget file of the teardown loop must be "
                           "byte exact";
                }
            }
        }
        LUISA_INFO("DStorage deferred retirement (fire-and-forget lifetime) verified on '{}'.",
                   device.backend_name());
    }

    // ---- 19. Phase 3: non-fatal asynchronous error reporting --------------
    // With a handler installed, a recoverable failure becomes a
    // `DStorageErrorRecord` (and is reachable through `poll_last_error()`) instead
    // of aborting the process.  Without one, the fail-loud default is kept - that
    // is exactly what the `--negative` child-process case above verifies.
    {
        auto err_stream = ext->create_dstorage_stream(option);
        expect(static_cast<bool>(err_stream));
        if (err_stream) {
            luisa::vector<DStorageErrorRecord> records;
            std::mutex record_mtx;
            auto collect = [&]() noexcept {
                std::lock_guard lck{record_mtx};
                auto taken = std::move(records);
                records.clear();
                return taken;
            };
            err_stream.set_error_callback([&](const DStorageErrorRecord &record) noexcept {
                std::lock_guard lck{record_mtx};
                records.emplace_back(record);
            });
            // A healthy stream has nothing to report.
            expect(!err_stream.poll_last_error())
                << "poll_last_error() must be empty on a healthy stream";
            // 19.1: a corrupt GDeflate payload is decoded on the CPU by both the
            // Vulkan fallback and the DX software uploader, so the failure is a
            // pure `DecompressionError` that leaves the stream fully usable.
            if (supports_gdeflate && (requested_backend == "vk" || requested_backend == "dx")) {
                constexpr size_t kGarbageBytes = 64u * 1024u;// one GDeflate tile
                luisa::vector<uint8_t> garbage(kGarbageBytes);
                for (size_t i = 0; i + 3u < garbage.size(); i += 4u) {
                    garbage[i + 0u] = 0xde;
                    garbage[i + 1u] = 0xad;
                    garbage[i + 2u] = 0xbe;
                    garbage[i + 3u] = 0xef;
                }
                auto path = write_file("corrupt_gdeflate.bin", garbage);
                auto dest = device.create_buffer<uint8_t>(kGarbageBytes);
                auto file = ext->open_dstorage_file(path.string());
                expect(static_cast<bool>(file));
                err_stream << file.copy_to(dest, DStorageCompression::GDeflate);
                err_stream << synchronize();// must not abort the process
                auto delivered = collect();
                expect(!delivered.empty())
                    << "a corrupt GDeflate payload must reach the error callback";
                if (!delivered.empty()) {
                    expect(delivered.front().code != DStorageErrorCode::Ok)
                        << "the reported record must carry a failure code";
                    expect(delivered.front().failure_count >= 1u)
                        << "the reported record must count at least one failure";
                    LUISA_INFO("DStorage async error callback: code = {}, native = {}, "
                               "tag = {:#x}, failures = {}, message = '{}'.",
                               to_underlying(delivered.front().code),
                               delivered.front().native_error_code,
                               delivered.front().cancellation_tag,
                               delivered.front().failure_count,
                               delivered.front().message);
                }
                auto polled = err_stream.poll_last_error();
                expect(static_cast<bool>(polled))
                    << "poll_last_error() must report the asynchronous failure";
                expect(!err_stream.poll_last_error())
                    << "poll_last_error() must clear the record it returned";
                // The stream survives: a following read is byte exact.
                auto payload = make_pattern(64u * 1024u, 0x5151u);
                auto path2 = write_file("after_error.bin", payload);
                auto file2 = ext->open_dstorage_file(path2.string());
                auto dest2 = device.create_buffer<uint8_t>(payload.size());
                err_stream << file2.copy_to(dest2) << synchronize();
                expect(bytes_equal(readback_buffer(compute_stream, dest2), payload,
                                   "after-error read"))
                    << "a reported decompression failure must not break the stream";
            }
            // 19.2: a cancelled request is reported through the same channel, as
            // `Cancelled`, and never aborts the process.
            {
                constexpr uint64_t kTag = 0x200u;
                constexpr size_t kBytes = 64u * 1024u;
                auto payload = make_pattern(kBytes, 0x2badu);
                auto path = write_file("cancel_error.bin", payload);
                auto file = ext->open_dstorage_file(path.string());
                expect(static_cast<bool>(file));
                auto dst = device.create_buffer<uint8_t>(kBytes);
                auto cmd = file.copy_to(dst);
                cmd->set_cancellation_tag(kTag);
                err_stream << std::move(cmd);
                err_stream.cancel_requests(0xff0u, kTag);
                err_stream << synchronize();// must return, cancelled or not
                auto delivered = collect();
                auto polled = err_stream.poll_last_error();
                if (!delivered.empty()) {
                    expect(delivered.front().code == DStorageErrorCode::Cancelled)
                        << "a cancelled request must be classified as Cancelled";
                }
                if (polled) {
                    expect(polled.code == DStorageErrorCode::Cancelled)
                        << "poll_last_error() must classify a cancelled request as Cancelled";
                    LUISA_INFO("DStorage cancellation record: code = {}, native = 0x{:08x}, "
                               "tag = {:#x}.",
                               to_underlying(polled.code),
                               polled.native_error_code, polled.cancellation_tag);
                }
                LUISA_INFO("DStorage cancellation error reporting exercised on '{}' "
                           "(callback records = {}).",
                           device.backend_name(), delivered.size());
            }
            // Clearing the handler restores the fail-loud default.
            err_stream.set_error_callback({});
            expect(!err_stream.poll_last_error())
                << "poll_last_error() must stay empty after clearing the handler";
            LUISA_INFO("DStorage non-fatal error reporting verified on '{}'.",
                       device.backend_name());
        }
    }


    // ---- 20. Phase 3: queue backpressure query & request cancellation -----
    {
        dstream << synchronize();
        auto status = dstream.query_queue_status();
        LUISA_INFO("DStorage queue status on '{}': pending_requests = {}, "
                   "available_slots = 0x{:x}, pending_bytes = {}.",
                   device.backend_name(), status.pending_requests,
                   status.available_slots, status.pending_bytes);
        // Every backend is host staged now: there is no native queue whose free
        // depth could be reported, so the unbounded convention applies everywhere.
        expect(status.available_slots == 0xffffffffu)
            << "a host-staged stream must report an unbounded queue";
        expect(status.pending_requests == 0u)
            << "an idle stream must report no pending request";

        constexpr uint64_t kCancelTag = 0x100u;
        constexpr size_t kCancelBytes = 64u * 1024u;
        auto payload = make_pattern(kCancelBytes, 0xca11ce5u);
        auto path = write_file("cancel_tagged.bin", payload);
        auto file = ext->open_dstorage_file(path.string());
        expect(static_cast<bool>(file));
        auto dst_batch = device.create_buffer<uint8_t>(kCancelBytes);
        auto dst_single = device.create_buffer<uint8_t>(kCancelBytes);
        // One tagged batch ...
        DStorageReadBatchBuilder builder;
        builder.set_tag(kCancelTag);
        builder.add(file, dst_batch);
        // ... and one tagged single read, submitted in the same command list.
        auto single = file.copy_to(dst_single);
        single->set_cancellation_tag(kCancelTag);
        dstream << builder.build() << std::move(single);
        // `(tag & 0xff0) == 0x100` matches both requests above.
        dstream.cancel_requests(0xff0u, kCancelTag);
        dstream << synchronize();// must return: a cancelled request never hangs
        auto after = dstream.query_queue_status();
        expect(after.pending_requests == 0u)
            << "a cancelled submission must retire cleanly";
        expect(after.pending_bytes == 0u)
            << "a cancelled submission must release its backlog bytes";
        // A cancellation filter never breaks the stream: the next, untagged read
        // (the filter was cleared by the synchronize() above) must be byte exact.
        auto dst_after = device.create_buffer<uint8_t>(kCancelBytes);
        dstream << file.copy_to(dst_after) << synchronize();
        expect(bytes_equal(readback_buffer(compute_stream, dst_after), payload,
                           "post-cancel read"))
            << "the stream must keep working after cancel_requests()";
        // Cancelling an idle stream is a no-op, not an error.
        dstream.cancel_requests(0xff0u, 0x200u);
        dstream << synchronize();
        expect(dstream.query_queue_status().pending_requests == 0u);
        LUISA_INFO("DStorage cancel/backpressure section verified on '{}'.",
                   device.backend_name());
    }

    // ---- 21. Software uploader regression tests ---------------------------
    // Covers byte-granular unaligned buffer views (preserving head/tail bytes),
    // multi-slot texture uploads, BC mip chains down to 1x1, compressed
    // non-zero-offset textures, compressed mip chains, and host-only callback
    // ordering.
    {
        // 21a. Byte-granular unaligned buffer upload preserving surrounding bytes.
        {
            constexpr size_t kTotal = 8256u;
            constexpr size_t kOffset = 1u;
            constexpr size_t kPatchLen = 8197u;
            auto base = make_pattern(kTotal, 0x1357u);
            auto patch = make_pattern(kPatchLen, 0x2468u);
            auto buf = device.create_buffer<uint8_t>(kTotal);
            compute_stream << buf.copy_from(base.data()) << synchronize();

            auto patch_path = write_file("unaligned_patch.bin", patch);
            auto patch_file = ext->open_dstorage_file(patch_path.string());
            expect(static_cast<bool>(patch_file));
            dstream << patch_file.copy_to(buf.view(kOffset, kPatchLen)) << synchronize();

            auto expected = base;
            std::memcpy(expected.data() + kOffset, patch.data(), kPatchLen);
            expect(bytes_equal(readback_buffer(compute_stream, buf), expected,
                               "unaligned buffer view head/tail preservation"))
                << "unaligned buffer upload must preserve surrounding head and tail bytes";
        }

        // 21b. Multi-slot texture upload (staging budget smaller than one texture).
        {
            DStorageStreamOption small_opt{};
            small_opt.source = DStorageStreamSource::AnySource;
            small_opt.staging_buffer_size = 64u * 1024u;// 8 KiB slots on DX
            auto small_stream = ext->create_dstorage_stream(small_opt);
            expect(static_cast<bool>(small_stream));
            if (small_stream) {
                auto tex_src = make_texture_source(PixelStorage::BYTE4, uint3{128u, 128u, 1u});
                auto tex_path = write_file("multislot_tex.bin", tex_src.padded);
                auto tex_file = ext->open_dstorage_file(tex_path.string());
                expect(static_cast<bool>(tex_file));
                auto img = device.create_image<float>(PixelStorage::BYTE4, make_uint2(128u, 128u));
                small_stream << tex_file.copy_to(img) << synchronize();
                expect(bytes_equal(readback_image(compute_stream, img), tex_src.tight,
                                   "multi-slot texture"))
                    << "a texture spanning multiple staging slots must remain byte exact";
            }
        }

        // 21c. BC7 mip chain down to 1x1 (exercises 1x1 / 2x2 BC footprint heights).
        if (requested_backend == "dx" || requested_backend == "vk") {
            auto bc_img = device.create_image<float>(PixelStorage::BC7, make_uint2(8u, 8u), 4u);
            luisa::vector<uint8_t> chain_bytes;
            luisa::vector<luisa::vector<uint8_t>> expected_tight;
            for (uint32_t lvl = 0u; lvl < 4u; lvl++) {
                auto s = std::max<uint32_t>(8u >> lvl, 1u);
                auto lvl_src = make_block_texture_source(PixelStorage::BC7, make_uint2(s, s));
                chain_bytes.insert(chain_bytes.end(), lvl_src.padded.begin(), lvl_src.padded.end());
                expected_tight.emplace_back(std::move(lvl_src.tight));
            }
            auto bc_path = write_file("bc7_mipchain_1x1.bin", chain_bytes);
            auto bc_file = ext->open_dstorage_file(bc_path.string());
            expect(static_cast<bool>(bc_file));
            dstream << bc_file.copy_to_mips(bc_img, 0u, 4u) << synchronize();
            for (uint32_t lvl = 0u; lvl < 4u; lvl++) {
                expect(bytes_equal(readback_image_level(compute_stream, bc_img, lvl),
                                   expected_tight[lvl], "bc7 mip chain"))
                    << "BC7 mip level " << lvl << " (down to 1x1) must match";
            }
        }

        // 21d. Compressed mip chain.
        if (supports_gdeflate && caps.supports_multi_subresource) {
            auto mip_img = device.create_image<float>(PixelStorage::BYTE4, make_uint2(16u, 16u), 3u);
            luisa::vector<uint8_t> chain_bytes;
            luisa::vector<luisa::vector<uint8_t>> expected_tight;
            for (uint32_t lvl = 0u; lvl < 3u; lvl++) {
                auto s = std::max<uint32_t>(16u >> lvl, 1u);
                auto lvl_src = make_texture_source(PixelStorage::BYTE4, uint3{s, s, 1u});
                chain_bytes.insert(chain_bytes.end(), lvl_src.padded.begin(), lvl_src.padded.end());
                expected_tight.emplace_back(std::move(lvl_src.tight));
            }
            luisa::vector<std::byte> compressed;
            ext->dstorage_compress(chain_bytes.data(), chain_bytes.size(),
                                   DStorageCompression::GDeflate,
                                   DStorageCompressionQuality::Default, compressed);
            auto comp_path = write_file(
                "compressed_mipchain.bin",
                luisa::span{reinterpret_cast<const uint8_t *>(compressed.data()), compressed.size()});
            auto comp_file = ext->open_dstorage_file(comp_path.string());
            expect(static_cast<bool>(comp_file));
            dstream << comp_file.copy_to_mips(mip_img, 0u, 3u,
                                              DStorageTextureLayout::RowPitchAligned256,
                                              DStorageCompression::GDeflate)
                    << synchronize();
            for (uint32_t lvl = 0u; lvl < 3u; lvl++) {
                expect(bytes_equal(readback_image_level(compute_stream, mip_img, lvl),
                                   expected_tight[lvl], "compressed mip chain"))
                    << "compressed mip level " << lvl << " must match";
            }
        }

        // 21e. Host-only MemoryRequest completion callback must run and stay ordered.
        {
            auto payload = make_pattern(4096u, 0x4321u);
            auto path = write_file("host_cb_test.bin", payload);
            auto file = ext->open_dstorage_file(path.string());
            expect(static_cast<bool>(file));
            luisa::vector<uint8_t> host_dst(payload.size(), 0u);
            std::atomic<uint32_t> callback_count{0u};
            dstream << file.copy_to(luisa::span<uint8_t>{host_dst})
                    << [&callback_count]() noexcept {
                           callback_count.fetch_add(1u, std::memory_order_acq_rel);
                       }
                    << synchronize();
            expect(bytes_equal(host_dst, payload, "host-only copy with callback"))
                << "host-only destination bytes must match";
            expect(callback_count.load(std::memory_order_acquire) == 1u)
                << "host-only frame completion callback must execute";
        }
        expect_no_dstorage_modules("regression section");
        LUISA_INFO("DStorage regression section 21 verified on '{}'.",
                   device.backend_name());
    }

    LUISA_INFO("Direct-storage test finished on backend '{}'.", device.backend_name());
}

}// namespace

int main(int argc, char *argv[]) {
    // Resolve the executable before anything else: the fail-closed child process
    // has to be spawned by absolute path (see `negative_case_rejected`).
    g_executable_path = resolve_executable_path(argc > 0 ? argv[0] : nullptr);
    g_skip_event_sync = []() noexcept {
        auto *env = std::getenv("LUISA_DSTORAGE_SKIP_EVENT_SYNC");
        return env != nullptr && env[0] != '\0' && env[0] != '0';
    }();
    if (g_skip_event_sync) {
        LUISA_INFO("Skipping the device-only Event/TimelineEvent section "
                   "(LUISA_DSTORAGE_SKIP_EVENT_SYNC).");
    }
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
    auto *ext = &device;
    if (negative) {
        // Child mode: perform only the read that must be rejected.
        if (ext == nullptr) {
            LUISA_ERROR("negative case: backend '{}' has no direct storage.", argv[1]);
        }
        run_negative_case(device);
        return 0;
    }
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
    if (enable_validation) {
        LUISA_INFO("Direct-storage test running with the validation layer enabled.");
    }
    test_dstorage(device, argc > 1 && argv[1] != nullptr ? luisa::string_view{argv[1]} : luisa::string_view{},
                  enable_validation);
}
