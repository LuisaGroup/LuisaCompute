// Direct-storage *download* integration test.
//
// It exercises the device-to-host direction of the runtime direct-storage API on every backend
// that implements it: the CUDA staged engine, the Vulkan engine and the DirectX
// D3D12-COPY-queue + Win32 engine.  The shared matrix covers:
//
// 1. capability/route report (`supports_download`, truthful sparse/native claims)
// 2. stream direction, ring geometry and `query_stream_info`
// 3. buffer -> raw pageable span (bounded readback ring + deferred host copy)
// 4. buffer -> backend-owned pinned host memory (direct D2H, no ring)
// 5. buffer -> file, fixed write, positioned grow and append
// 6. growth reservation, zero-fill of the reserved gap and commit ordering
// 7. texture -> file with the `Tight`/`RowPitchAligned256`/`Custom` layouts,
//    mip chains, block-compressed edge clipping and sparse tiles
// 8. payload-before-event ordering (`stream << write << event.signal`)
// 9. negative capability checks (forced `Native`/hardware-direct stream options,
//    fixed-view/growth/receipt contract asserts) and the fail-closed child-process
//    matrix that observes every one of them as a non-zero exit plus its documented
//    diagnostic
//
// Backends without download support skip the device part after pinning the
// documented "no download" capability.  A few rows describe a contract that only
// one backend's stream object can express (mixed-direction commands on CUDA,
// the sparse residency registry on Vulkan, the runtime-DLL fault injection on
// Vulkan); they stay gated to that backend.  On DirectX, a mixed-direction
// command is a direction violation by design: the download engine reports it through
// the stream error path, i.e. recoverable once a `DStorageErrorCallback` is installed
// and fail-loud (fatal) without one - which is what the child-process cases observe.
// A sparse unmap while a download is in flight is rejected fail-closed instead of
// being serialized.

#include "ut/ut.hpp"
#include "test_device.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <thread>
#if !defined(_WIN32)
#include <unistd.h>
#endif
#if defined(_WIN32)
#include <malloc.h>
#define NOMINMAX
#include <windows.h>
#endif
#include <filesystem>
#include <fstream>

#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/image.h>
#include <luisa/runtime/volume.h>
#include <luisa/runtime/event.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/sparse_image.h>
#include <luisa/runtime/sparse_volume.h>
#include <luisa/runtime/sparse_heap.h>
#include <luisa/runtime/sparse_command_list.h>
#include <luisa/core/logging.h>
#include <luisa/runtime/dstorage.h>
#if defined(_WIN32)
#include <luisa/backends/ext/dx_cuda_interop.h>
#endif

using namespace luisa;
using namespace luisa::compute;
using namespace boost::ut;

namespace {

constexpr uint32_t kPatternSeed = 0x9e3779b9u;
/// Byte every destination is pre-filled with, so padding/tail bytes that a
/// download fails to publish cannot pass on a zero-filled file or buffer.
constexpr uint8_t kPoison = 0x5a;

/// Page-aligned host scratch: a mutable `pin_memory(void *, size)` range only takes
/// the zero-copy import path when the pointer honours the device's minimum imported
/// host pointer alignment.
struct AlignedHostScratch {
    void *ptr{nullptr};
    explicit AlignedHostScratch(size_t size, size_t alignment = 4096u) noexcept {
#if defined(_WIN32)
        ptr = _aligned_malloc(size, alignment);
#else
        if (::posix_memalign(&ptr, alignment, size) != 0) { ptr = nullptr; }
#endif
    }
    ~AlignedHostScratch() noexcept {
        if (ptr != nullptr) {
#if defined(_WIN32)
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
        }
    }
    AlignedHostScratch(AlignedHostScratch const &) = delete;
    AlignedHostScratch &operator=(AlignedHostScratch const &) = delete;
};

[[nodiscard]] luisa::vector<uint8_t> make_pattern(size_t size, uint32_t seed = kPatternSeed) noexcept {
    luisa::vector<uint8_t> data(size);
    for (size_t i = 0; i < size; ++i) {
        auto v = static_cast<uint32_t>(i) * 2654435761u + seed;
        data[i] = static_cast<uint8_t>((v >> 13u) ^ v);
    }
    return data;
}

[[nodiscard]] luisa::filesystem::path temp_path(luisa::string_view name) noexcept {
    auto dir = std::filesystem::temp_directory_path();
    return luisa::filesystem::path{dir / luisa::string{name}};
}

void write_host_file(luisa::filesystem::path const &path, luisa::span<const uint8_t> bytes) noexcept {
    std::ofstream file{path, std::ios::binary | std::ios::trunc};
    file.write(reinterpret_cast<const char *>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
}

void write_host_file_range(luisa::filesystem::path const &path, size_t offset,
                           luisa::span<const uint8_t> bytes) noexcept {
    std::fstream file{path, std::ios::binary | std::ios::in | std::ios::out};
    file.seekp(static_cast<std::streamoff>(offset));
    file.write(reinterpret_cast<const char *>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    file.flush();
}

[[nodiscard]] luisa::vector<uint8_t> read_host_file(luisa::filesystem::path const &path) noexcept {
    std::ifstream file{path, std::ios::binary};
    return luisa::vector<uint8_t>{std::istreambuf_iterator<char>{file},
                                  std::istreambuf_iterator<char>{}};
}

[[nodiscard]] bool bytes_equal(luisa::span<const uint8_t> a,
                               luisa::span<const uint8_t> b) noexcept {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size()) == 0);
}

// ---------------------------------------------------------------------------
// Fail-closed boundary (observed from a child process)
// ---------------------------------------------------------------------------
// Every case below terminates the process, and each one for a *documented* reason:
//  * a wrong-direction command reaches an `LUISA_ERROR` in the validation layer
//    (when it is enabled) or in the backend that re-checks the direction (because
//    validation is optional);
//  * an unsupported forced route hits the generic `create_stream()` guard;
//  * an access/growth/receipt violation hits a frontend `LUISA_ASSERT` while the
//    request is being manufactured.  `LUISA_ASSERT` is not compiled out in release
//    builds (unlike `LUISA_DEBUG_ASSERT`), so those cases are portable and do not
//    depend on the build mode - they are still only claimed where the frontend really
//    asserts instead of returning a recoverable error.
// A process cannot testify about its own abort, so the parent spawns this binary
// again with `--negative <case>` and checks the exit status plus the documented
// diagnostic.
//
// The child deliberately installs *no* error callback.  That is what makes the
// observation meaningful: `DStorageErrorCallback` is exactly the opt-in that turns a
// recoverable request/I-O failure into a *report*.  On DX the download engine reports
// a read submitted to a Download stream through that path, i.e. it is recoverable
// *with* a callback and fail-loud without one; the child observes the latter.  Nothing
// here converts a recoverable failure into an expected abort.
//
// `--validation` is forwarded when the parent runs with it: the same misuse must be
// rejected with *and* without the validation layer, and the two layers print
// different (each documented) diagnostics.
constexpr auto kNegativeFlag = "--negative";

/// Absolute path of this process's own executable, resolved in `main()` before the
/// negative matrix runs.
///
/// The child is spawned through `system()`, i.e. through a shell, so a bare file name
/// would be resolved against `PATH` instead of the loader search the parent used.
/// Windows asks the loader, Linux reads `/proc/self/exe`, and both fall back to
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

[[nodiscard]] std::string read_text_file(const std::filesystem::path &path) noexcept {
    std::ifstream in{path, std::ios::binary};
    return {std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
}

/// Process id, used to make the per-case child log unique.
[[nodiscard]] unsigned long current_process_id() noexcept {
#ifdef _WIN32
    return static_cast<unsigned long>(::GetCurrentProcessId());
#else
    return static_cast<unsigned long>(::getpid());
#endif
}

/// Deletes a file when it goes out of scope.
///
/// The fail-closed matrix runs one child per case, so every early return of
/// `negative_case_rejected()` has to remove its log: a stale log from a previous run
/// must never be mistaken for this run's diagnostics.
class ScopedFileRemoval {

private:
    std::filesystem::path _path;

public:
    explicit ScopedFileRemoval(std::filesystem::path path) noexcept
        : _path{std::move(path)} {}
    ScopedFileRemoval(ScopedFileRemoval const &) = delete;
    ScopedFileRemoval &operator=(ScopedFileRemoval const &) = delete;
    ~ScopedFileRemoval() noexcept {
        std::error_code ec;
        std::filesystem::remove(_path, ec);
    }
    [[nodiscard]] auto const &path() const noexcept { return _path; }
};

/// Unique log path of one child run: backend, case, mode and *this* process.
///
/// A single fixed name would let two concurrent runs (or two backends of one run)
/// overwrite each other's child log and pass with a foreign diagnostic.
[[nodiscard]] std::filesystem::path negative_log_path(luisa::string_view backend,
                                                    luisa::string_view case_name,
                                                    bool validation) noexcept {
    auto name = std::string{"lc_dsd_dl_neg_"} + std::string{backend} + '_' +
                std::string{case_name} + (validation ? "_val_" : "_raw_") +
                std::to_string(current_process_id()) + ".log";
    return temp_path(name);
}

/// Runs `this <backend> [--validation] --negative <case>` in a child process and
/// reports whether it died with the documented diagnostic and a non-zero status.
///
/// The command line is built for the host shell because `system()` runs it through
/// one on every platform (`/bin/sh -c`, `cmd /c`).  The *executable* is quoted on both
/// platforms: the shell would otherwise split a checkout path with spaces into several
/// "commands".  Windows needs the whole line quoted on top of that: MSVC's
/// `std::system` wraps its argument in quotes and `cmd.exe` strips the outer pair,
/// which would swallow the redirect.
[[nodiscard]] bool negative_case_rejected(luisa::string_view backend,
                                         luisa::string_view case_name, bool validation,
                                         luisa::string_view expected_diagnostic) noexcept {
    auto log_path = negative_log_path(backend, case_name, validation);
    {
        // Never inherit a log of an earlier (possibly crashed) run.
        std::error_code ec;
        std::filesystem::remove(log_path, ec);
    }
    ScopedFileRemoval log_cleanup{log_path};
    auto command = "\"" + g_executable_path + "\" " + std::string{backend};
    if (validation) { command += " --validation"; }
    command += " ";
    command += kNegativeFlag;
    command += " ";
    command += std::string{case_name};
    command += " > \"";
    command += log_path.string();
    command += "\" 2>&1";
#ifdef _WIN32
    command = "\"" + command + "\"";
#endif
    auto status = std::system(command.c_str());
    auto log = read_text_file(log_path);
    auto saw_diagnostic =
        log.find(std::string{expected_diagnostic.data(), expected_diagnostic.size()}) !=
        std::string::npos;
    LUISA_INFO("negative case '{}' (validation {}): child status = {}, documented "
               "diagnostic captured = {}.",
               case_name, validation, status, saw_diagnostic);
    if (!saw_diagnostic) {
        LUISA_WARNING("negative case '{}': the child did not report \"{}\"; the log \"{}\" "
                      "held {} byte(s).",
                      case_name, expected_diagnostic, log_path.string(), log.size());
        LUISA_WARNING("child log tail: {}",
                      log.size() > 400u ? log.substr(log.size() - 400u) : log);
    }
    return status != 0 && saw_diagnostic;
}

/// Child mode: performs exactly one operation that must be rejected, so this must
/// never return normally.
void run_download_negative_case(Device &device, Device &ext,
                                luisa::string_view case_name) noexcept {
    constexpr auto kSize = size_t{64u} * 1024u;
    auto pattern = make_pattern(kSize, 0x2468aceu);
    auto scratch_stream = device.create_stream(StreamTag::COPY);
    Buffer<float> source = device.create_buffer<float>(kSize / sizeof(float));
    scratch_stream << source.copy_from(luisa::span<const float>{
                          reinterpret_cast<const float *>(pattern.data()),
                          kSize / sizeof(float)})
                   << synchronize();
    DStorageDeviceView source_view{source};
    auto input_path = temp_path("lc_dstorage_download_negative_in.bin");
    write_host_file(input_path, pattern);
    auto output_path = temp_path("lc_dstorage_download_negative_out.bin");
    LUISA_INFO("negative case '{}': performing the operation that must be rejected.",
               case_name);
    if (case_name == "read-on-download") {
        // A read command on a Download stream: the upload direction owns reads.
        auto file = ext.open_dstorage_file(input_path.string());
        if (!file) { LUISA_ERROR("negative case: could not open its input file."); }
        auto download_stream = ext.create_dstorage_stream(
            DStorageStreamOption{.type = DStorageStreamType::Download});
        if (!download_stream) { LUISA_ERROR("negative case: no Download stream."); }
        download_stream << file.copy_to(source) << synchronize();
    } else if (case_name == "write-on-upload") {
        // A write command on an Upload stream: the download direction owns writes.
        auto file = ext.create_dstorage_file(output_path.string(), kSize);
        if (!file) { LUISA_ERROR("negative case: could not create its output file."); }
        auto upload_stream = ext.create_dstorage_stream();
        if (!upload_stream) { LUISA_ERROR("negative case: no Upload stream."); }
        upload_stream << source_view.copy_to(file.view()) << synchronize();
    } else if (case_name == "unknown-direction") {
        // An out-of-range direction is rejected instead of degenerating into Upload.
        auto stream = ext.create_dstorage_stream(DStorageStreamOption{
            .type = static_cast<DStorageStreamType>(7)});
        (void)stream;
    } else if (case_name == "download-native-io") {
        auto stream = ext.create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .download_file_io_mode = DStorageFileIOMode::Native});
        (void)stream;
    } else if (case_name == "download-hardware-direct") {
        auto stream = ext.create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .require_hardware_direct_io = true});
        (void)stream;
    } else if (case_name == "upload-host-staged") {
        auto stream = ext.create_dstorage_stream(DStorageStreamOption{
            .upload_file_io_mode = DStorageUploadFileIOMode::HostStaged});
        (void)stream;
    } else if (case_name == "write-readonly-file") {
        // A read-only handle may not be a growing write destination.
        auto file = ext.open_dstorage_file(input_path.string());
        if (!file) { LUISA_ERROR("negative case: could not open its input file."); }
        auto command = file.copy_from(0u, source_view);
        (void)command;
    } else if (case_name == "write-const-pinned") {
        // A `const void *` pin is upload-only, so it may not be a destination.
        auto pinned = ext.pin_dstorage_memory(static_cast<const void *>(pattern.data()),
                                     pattern.size());
        if (!pinned) { LUISA_ERROR("negative case: could not pin its host range."); }
        auto command = source_view.copy_to(pinned);
        (void)command;
    } else if (case_name == "upload-download-only-memory") {
        // A Download-only host allocation may not be read as a MemorySource.
        auto memory = ext.allocate_dstorage_host_memory(
            kSize, DStorageHostMemoryOption{.usage = DStorageHostMemoryUsage::Download});
        if (!memory) { LUISA_ERROR("negative case: could not allocate host memory."); }
        auto view = memory.view();
        (void)view;
    } else if (case_name == "raw-destination-too-small") {
        // A fixed destination is never truncated: a short raw range is an error.
        luisa::vector<uint8_t> too_small(kSize / 2u, 0u);
        auto command = source_view.copy_to(too_small.data(), too_small.size());
        (void)command;
    } else if (case_name == "upload-native-io") {
        // A forced Native *upload* route needs `supports_native_file_upload`; no
        // backend of this SDK reports it, so the request must fail closed instead of
        // being served by the backend-selected mmap route.
        auto stream = ext.create_dstorage_stream(DStorageStreamOption{
            .upload_file_io_mode = DStorageUploadFileIOMode::Native});
        (void)stream;
    } else if (case_name == "upload-hardware-direct") {
        // A forced hardware-direct *upload* needs `upload_hardware_direct_io`, which
        // no backend of this SDK can prove: a documented contradiction.
        auto stream = ext.create_dstorage_stream(DStorageStreamOption{
            .require_hardware_direct_io = true});
        (void)stream;
    } else if (case_name == "write-fixed-view-too-large") {
        // A file view is an immutable snapshot of a *committed* range: a view that
        // reaches past the committed size is a frontend assert, on every backend and
        // in every build (`LUISA_ASSERT` is not compiled out).
        auto file = ext.create_dstorage_file(output_path.string(), kSize);
        if (!file) { LUISA_ERROR("negative case: could not create its output file."); }
        auto view = file.view(0u, kSize + 1u);
        (void)view;
    } else if (case_name == "grow-pinned-range") {
        // Positioned growth applies only to OS files.  A pinned host range is a fixed
        // memory destination, so asking it to grow is a frontend assert - again
        // backend independent and not a recoverable I/O failure.
        luisa::vector<uint8_t> mutable_host(kSize, 0u);
        auto pinned = ext.pin_dstorage_memory(mutable_host.data(), mutable_host.size());
        if (!pinned) { LUISA_ERROR("negative case: could not pin its host range."); }
        auto command = pinned.copy_from(0u, source_view);
        (void)command;
    } else if (case_name == "append-receipt-offset-early") {
        // The reserved offset is only known after the reservation happened, so reading
        // it from a still pending receipt is a frontend assert.
        auto file = ext.create_dstorage_file(output_path.string(), 0u);
        if (!file) { LUISA_ERROR("negative case: could not create its output file."); }
        auto request = file.append_from(source_view);
        auto offset = request.receipt->offset_bytes();
        (void)offset;
    } else if (case_name == "append-receipt-committed-early") {
        // The committed size is only valid once the append completed.
        auto file = ext.create_dstorage_file(output_path.string(), 0u);
        if (!file) { LUISA_ERROR("negative case: could not create its output file."); }
        auto request = file.append_from(source_view);
        auto committed = request.receipt->committed_size();
        (void)committed;

    } else {
        LUISA_ERROR("negative case '{}' is not a known case.", case_name);
    }
    LUISA_ERROR("negative case '{}' was accepted, but it must be rejected "
                "(fail-closed contract).",
                case_name);
}

/// Documented diagnostic of one negative case, or `nullptr` when the case does not
/// apply to this backend (the diagnostic text itself is layer- and backend-independent:
/// every case below is rejected by the frontend before a backend or the validation
/// layer sees the request).
[[nodiscard]] const char *negative_expected_diagnostic(luisa::string_view case_name,
                                                      const DStorageCapabilities &caps) noexcept {
    if (case_name == "read-on-download" || case_name == "write-on-upload") {
        if (!caps.supports_download) { return nullptr; }
        // The direction contract is owned by the *frontend* (`DStorageStream`'s
        // direction guard): a stream accepts one direction only, so the wrong
        // direction is rejected before any backend or layer sees the list.  The
        // wording therefore has to match `src/runtime/dstorage_stream.cpp`, and it
        // is the same with and without `--validation`.
        return case_name == "read-on-download"
                   ? "accepts write/write-batch requests only"
                   : "accepts read/read-batch requests only";
    }
    if (case_name == "unknown-direction") {
        // `DStorageStreamOption::type` outside the enum is rejected while the stream
        // is created, again in the frontend and in both modes.
        return "unknown direction";
    }
    if (case_name == "download-native-io") {
        return caps.supports_download ? "download Native file I/O requires" : nullptr;
    }
    if (case_name == "download-hardware-direct") {
        return caps.supports_download ? "download_hardware_direct_io" : nullptr;
    }
    if (case_name == "upload-host-staged") {
        // Only a backend without a staged upload ring has to reject the request.
        return !caps.supports_upload_host_staged_io ? "supports_upload_host_staged_io"
                                                    : nullptr;
    }
    if (case_name == "upload-native-io") {
        // Forced Native upload without `supports_native_file_upload`.
        return !caps.supports_native_file_upload ? "upload Native file I/O requires"
                                                 : nullptr;
    }
    if (case_name == "upload-hardware-direct") {
        // Forced hardware-direct upload without a hard proof.
        return !caps.upload_hardware_direct_io
                   ? "require_hardware_direct_io on an upload stream requires"
                   : nullptr;
    }
    if (case_name == "write-fixed-view-too-large") { return "Size out of range"; }
    if (case_name == "grow-pinned-range") {
        return "Positioned growth applies only to OS files";
    }
    if (case_name == "append-receipt-offset-early") { return "needs a reservation"; }
    if (case_name == "append-receipt-committed-early") {
        return "only valid after the append completed";
    }
    if (case_name == "write-readonly-file") { return "WriteOnly"; }
    if (case_name == "write-const-pinned") { return "upload-only"; }
    if (case_name == "upload-download-only-memory") {
        return caps.supports_host_allocation ? "cannot be a MemorySource" : nullptr;
    }
    if (case_name == "raw-destination-too-small") { return "raw destination"; }
    return nullptr;
}

/// Drives the whole fail-closed matrix for `backend`.
///
/// The direction cases run twice (with and without `--validation`) because the two
/// layers reject them independently; the forced-route and access cases are decided
/// by the frontend before any layer is involved, so they run once in the parent's
/// own mode.
void test_negative_download_cases(Device &ext, luisa::string_view backend, bool validation,
                                 const DStorageCapabilities &caps) noexcept {
    // A case is only run when this process can actually build the fixture it needs:
    // a DX upload stream needs the DirectStorage runtime, so a download-only host
    // (the documented `LUISA_DX_DSTORAGE_DOWNLOAD_ONLY_NO_DLL` configuration) must
    // skip that case instead of reporting a wrong-direction failure that comes from
    // the missing runtime.
    auto can_create = [&ext](DStorageStreamType type) noexcept {
        auto stream = ext.create_dstorage_stream(DStorageStreamOption{.type = type});
        return static_cast<bool>(stream);
    };
    auto const upload_available = can_create(DStorageStreamType::Upload);
    auto const download_available = caps.supports_download &&
                                    can_create(DStorageStreamType::Download);
    if (!upload_available || !download_available) {
        LUISA_INFO("Fail-closed matrix: upload stream available = {}, download stream "
                   "available = {}; the cases that need a missing side are skipped.",
                   upload_available, download_available);
    }
    // Cases the frontend direction guard owns: both modes are mandatory, so the
    // rejection is proven not to depend on the validation layer being installed.
    constexpr const char *kBothModeCases[] = {
        "read-on-download",
        "write-on-upload",
        "unknown-direction",
    };
    // Cases rejected by the frontend guard / asserts: one run in the parent's mode.
    constexpr const char *kSingleModeCases[] = {
        "download-native-io",
        "download-hardware-direct",
        "upload-host-staged",
        "write-readonly-file",
        "write-const-pinned",
        "upload-download-only-memory",
        "raw-destination-too-small",
        "upload-native-io",
        "upload-hardware-direct",
        "write-fixed-view-too-large",
        "grow-pinned-range",
        "append-receipt-offset-early",
        "append-receipt-committed-early",
    };
    auto checked = size_t{0u};
    auto skipped = size_t{0u};
    for (auto const *name : kBothModeCases) {
        auto const case_name = luisa::string_view{name};
        // `unknown-direction` needs no fixture at all: the frontend rejects the enum
        // before a stream is involved.
        auto const usable = case_name == "write-on-upload" ? upload_available
                          : case_name == "read-on-download" ? download_available
                                                            : true;
        if (!usable) {
            skipped += 2u;
            continue;
        }
        for (auto mode : {false, true}) {
            if (auto expected = negative_expected_diagnostic(name, caps)) {
                expect(negative_case_rejected(backend, name, mode, expected))
                    << "a wrong-direction command must be rejected";
                checked++;
            } else {
                skipped++;
            }
        }
    }
    for (auto const *name : kSingleModeCases) {
        auto const case_name = luisa::string_view{name};
        // A forced-route rejection needs a *Download* stream the backend would
        // otherwise create: on an upload-only backend the direction guard fires
        // first and the case is not applicable.  The upload-side cases need an
        // upload stream, the frontend-only asserts need no stream at all.
        auto const needs_download = case_name == "download-native-io" ||
                                    case_name == "download-hardware-direct";
        auto const needs_upload = case_name == "upload-native-io" ||
                                  case_name == "upload-hardware-direct";
        auto const usable = needs_download ? download_available
                            : needs_upload ? upload_available
                                           : true;
        if (!usable) {
            skipped++;
            continue;
        }
        if (auto expected = negative_expected_diagnostic(name, caps)) {
            expect(negative_case_rejected(backend, name, validation, expected))
                << "an unsupported or illegal request must be rejected";
            checked++;
        } else {
            skipped++;
        }
    }
    expect(checked != 0u) << "the fail-closed matrix runs at least one case";
    LUISA_INFO("Fail-closed matrix on '{}': {} child process(es) verified, {} case(s) "
               "not applicable to this backend.",
               backend, checked, skipped);
}

/// Submit one sparse map/unmap operation on `stream` and wait for it.
template<typename Update>
void submit_sparse_update(Stream &stream, Update &&update) noexcept {
    SparseCommandList list;
    list << std::forward<Update>(update);
    stream << list.commit() << synchronize();
}

/// Expected bytes of one mip level in the external layout of
/// `layout`/`row_pitch`/`slice_pitch`: the tight rows of `texels` placed at the
/// layout's row pitch, every hole filled with `padding` (0 is what a correct
/// download publishes) and the trailing padding *inside* the returned size.
[[nodiscard]] luisa::vector<uint8_t> expected_texture_bytes(
    luisa::span<const uint8_t> texels, PixelStorage storage, uint32_t width,
    uint32_t height, DStorageTextureLayout layout, uint8_t padding = 0u,
    uint32_t row_pitch_bytes = 0u, uint32_t slice_pitch_bytes = 0u) noexcept {
    auto tight_row = dstorage_texture_tight_row_pitch(storage, width);
    auto rows = dstorage_texture_row_count(storage, height);
    auto row_pitch = dstorage_texture_effective_row_pitch(
        storage, width, layout, row_pitch_bytes);
    auto bytes = dstorage_texture_source_size(
        storage, uint3{width, height, 1u}, layout, row_pitch_bytes,
        slice_pitch_bytes);
    LUISA_ASSERT(texels.size() == tight_row * rows,
                 "the reference rows of a {}x{} texture are {} byte(s), got {}.",
                 width, height, tight_row * rows, texels.size());
    luisa::vector<uint8_t> out(bytes, padding);
    for (auto y = 0u; y < rows; ++y) {
        std::memcpy(out.data() + y * row_pitch,
                    texels.data() + y * tight_row, tight_row);
    }
    return out;
}

/// `expected_texture_bytes` for a `FLOAT1` image.
[[nodiscard]] luisa::vector<uint8_t> expected_float_texture_bytes(
    luisa::span<const float> texels, uint32_t width, uint32_t height,
    DStorageTextureLayout layout, uint8_t padding = 0u,
    uint32_t row_pitch_bytes = 0u, uint32_t slice_pitch_bytes = 0u) noexcept {
    return expected_texture_bytes(
        luisa::span<const uint8_t>{
            reinterpret_cast<const uint8_t *>(texels.data()),
            texels.size() * sizeof(float)},
        PixelStorage::FLOAT1, width, height, layout, padding,
        row_pitch_bytes, slice_pitch_bytes);
}

#if defined(_WIN32)
/// Create a download stream whose host stages (ring memcpy / positional write /
/// flush / growth commit) are delayed by `delay_ms`.
///
/// `DxDownloadEngine` samples `LUISA_DX_DSTORAGE_HOST_DELAY_MS` when a stream is
/// *created*, so a per-stream delay is just an environment window around the
/// creation: the publication of the delayed stream provably stays pending while
/// an unrelated stream runs.  Never used outside the DirectX event rows.
[[nodiscard]] DStorageStream make_delayed_download_stream(Device *ext,
                                                  uint32_t delay_ms) noexcept {
    char text[16];
    std::snprintf(text, sizeof(text), "%u", delay_ms);
    _putenv_s("LUISA_DX_DSTORAGE_HOST_DELAY_MS", text);
    auto stream = ext->create_dstorage_stream(DStorageStreamOption{
        .type = DStorageStreamType::Download});
    _putenv_s("LUISA_DX_DSTORAGE_HOST_DELAY_MS", "");
    return stream;
}
#endif

#if defined(_WIN32)
/// Set an environment variable for a deterministic test window.
void dx_set_env(char const *name, char const *value) noexcept {
    _putenv_s(name, value);
}
void dx_clear_env(char const *name) noexcept {
    _putenv_s(name, "");
}

/// Create a download stream whose *file stage* fault hook is `spec`
/// (`LUISA_DX_DSTORAGE_FAULT_STAGE`), e.g. `"write:2"`, `"zero:1"`, `"flush:1"`
/// or `"short:1"`.  `chunk`/`slots`/`capacity` are the requested ring geometry
/// (0 = backend default).  The DirectX engine samples the hook when the stream is
/// created, so the environment window is exactly the lifetime of this call.
///
/// `serial` additionally selects the documented serial diagnostic schedule
/// (`LUISA_DX_DSTORAGE_SCHEDULE=serial`), which dispatches one file stage at a
/// time.  A row that asserts on the *bytes* a failed publication left in the file
/// needs it: the pipelined schedule deliberately keeps the next stage of the same
/// publication in flight (the dispatch window is 2..8), so a later stage may already
/// have been dispatched when an earlier one fails.  What the pipelined engine
/// guarantees is that the request fails and never commits; "no later stage is
/// dispatched" is the serial schedule's contract.
[[nodiscard]] DStorageStream make_fault_download_stream(Device *ext, char const *spec,
                                                size_t chunk = 0u, uint32_t slots = 0u,
                                                uint32_t capacity = 0u,
                                                bool serial = false) noexcept {
    dx_set_env("LUISA_DX_DSTORAGE_FAULT_STAGE", spec);
    if (serial) { dx_set_env("LUISA_DX_DSTORAGE_SCHEDULE", "serial"); }
    auto stream = ext->create_dstorage_stream(DStorageStreamOption{
        .type = DStorageStreamType::Download,
        .download_staging_buffer_size = chunk == 0u ? 0u : chunk * slots,
        .download_queue_capacity = capacity,
        .download_chunk_size = chunk,
        .download_ring_slots = slots});
    dx_clear_env("LUISA_DX_DSTORAGE_FAULT_STAGE");
    if (serial) { dx_clear_env("LUISA_DX_DSTORAGE_SCHEDULE"); }
    return stream;
}

/// Create a writable file whose *write completions* are delayed by `delay_ms`
/// (`LUISA_DX_DSTORAGE_IO_DELAY_MS`, sampled when the file is created).  The
/// delay is injected on the I/O worker, so the public event/`Complete()` of the
/// file still wait for it while unrelated readback/host work keeps running.
[[nodiscard]] DStorageFile make_io_delayed_file(Device *ext,
                                                luisa::string_view path,
                                                size_t size,
                                                uint32_t delay_ms) noexcept {
    char text[16];
    std::snprintf(text, sizeof(text), "%u", delay_ms);
    dx_set_env("LUISA_DX_DSTORAGE_IO_DELAY_MS", text);
    auto file = ext->create_dstorage_file(luisa::string{path}, size);
    dx_clear_env("LUISA_DX_DSTORAGE_IO_DELAY_MS");
    return file;
}
#endif

#if defined(_WIN32)
/// Keep one *scoped* extra reference on an event timeline.
///
/// A broken publication ordering could make `LCEvent::~LCEvent` wait a fence value
/// that will never land, which would hang the whole suite instead of failing an
/// assertion.  The guard is declared *after* the event and is therefore destroyed
/// *before* it: the extra reference is always released again before the event
/// handle is destroyed, so the destruction path itself is still exercised (and an
/// early-destruction row simply omits the guard).
struct ScopedEventRetain {
    Event *extra{nullptr};
    explicit ScopedEventRetain(Event const &event) noexcept {
        if (event) { extra = new Event{event}; }
    }
    ~ScopedEventRetain() noexcept { delete extra; }
    ScopedEventRetain(ScopedEventRetain const &) = delete;
    ScopedEventRetain &operator=(ScopedEventRetain const &) = delete;
    ScopedEventRetain(ScopedEventRetain &&) = delete;
    ScopedEventRetain &operator=(ScopedEventRetain &&) = delete;
};
#endif

/// Poll `predicate` until it holds or `timeout` elapsed.  Used so a regression
/// *fails* an assertion instead of hanging the suite: every wait in the DirectX
/// event rows is a bounded poll of the frontend-visible completion state.
template<typename Predicate>
[[nodiscard]] bool poll_until(Predicate &&predicate,
                              std::chrono::milliseconds timeout) noexcept {
    auto const deadline = std::chrono::steady_clock::now() + timeout;
    for (;;) {
        if (predicate()) { return true; }
        if (std::chrono::steady_clock::now() >= deadline) { return false; }
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
}


/// Run `task` on a helper thread and give up after `timeout_ms`.
/// @details Several corrections below test for a *hang* (a wait routed to a fence no
/// producer ever signals), which an ordinary assertion cannot express: the task runs
/// off the main thread, so the row fails instead of blocking the whole suite.  A task
/// that does not finish leaks its (detached) thread and the resources it holds -- a
/// hung stream cannot be torn down safely anyway.
template<typename Task>
[[nodiscard]] bool run_bounded(uint32_t timeout_ms, Task &&task) noexcept {
    auto done = std::make_shared<std::atomic_bool>(false);
    std::thread worker{[task = std::forward<Task>(task), done]() mutable {
        task();
        done->store(true, std::memory_order_release);
    }};
    auto const deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds{timeout_ms};
    for (;;) {
        if (done->load(std::memory_order_acquire)) {
            worker.join();
            return true;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            worker.detach();
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds{5});
    }
}

#if defined(_WIN32)
/// DirectX event/publication ordering rows (plan 05 section 7).
///
/// The DirectX `LCEvent` has two producers: GPU queues signal the *public*
/// `ID3D12Fence`, while a download stream's signal is a deferred *host*
/// publication (file write / flush / memcpy) that is published on a dedicated
/// host-only fence.  The rows below pin that contract down:
///
///  - a later GPU value waits the earlier host publication (never overtakes it),
///  - a later host publication on another download worker waits the earlier one,
///  - a host publication waits the earlier GPU value's real completion,
///  - a queued `wait_event` is honored by signal-only and `Complete()` submits,
///  - a public fence's completed value is never lowered, and destroying an event
///    right after queued signals neither loses a publication nor touches freed
///    memory.
void test_dx_event_publication(Device &device, Device *ext,
                               Stream &staging_stream) {
    constexpr auto kSize = size_t{256u} * 1024u;
    auto pattern = make_pattern(kSize, 0x5eed1234u);
    Buffer<float> source_buffer =
        device.create_buffer<float>(kSize / sizeof(float));
    staging_stream << source_buffer.copy_from(luisa::span<const float>{
                          reinterpret_cast<const float *>(pattern.data()),
                          kSize / sizeof(float)})
                   << synchronize();
    DStorageDeviceView source{source_buffer};
    auto const early_poll = std::chrono::milliseconds{120};

    // ---- (a) a later GPU value may not overtake a pending host value ------
    {
        auto path = temp_path("lc_dstorage_download_event_gpu_overtake.bin");
        auto file = ext->create_dstorage_file(path.string(), kSize);
        auto slow = make_delayed_download_stream(ext, 250u);
        expect(static_cast<bool>(file) && static_cast<bool>(slow))
            << "an overtake output file and a delayed download stream are creatable";
        if (file && slow) {
            auto event = device.create_event();
            ScopedEventRetain event_retain{event};
            auto graphics_stream = device.create_stream(StreamTag::GRAPHICS);
            auto command = source.copy_to(file.view());
            // Host value 1 (the file write is deferred by 250 ms), then GPU value 2.
            slow << std::move(command) << event.signal();
            auto host_value = event.last_fence();
            graphics_stream << event.signal();
            auto gpu_value = event.last_fence();
            expect(host_value == 1u && gpu_value == 2u)
                << "the two signals claim consecutive timeline values";
            auto early = poll_until(
                [&] {
                    return event.is_completed(host_value) ||
                           event.is_completed(gpu_value);
                },
                early_poll);
            expect(!early)
                << "with the host publication pending, neither the host value nor a "
                   "later GPU value may report completion";
            expect(!bytes_equal(read_host_file(path), pattern))
                << "the delayed file write really is still pending";
            graphics_stream << synchronize();
            // `is_completed` must stay false until the host publication landed,
            // even though the GPU signal of value 2 already executed.
            event.synchronize();
            expect(event.is_completed(host_value) && event.is_completed(gpu_value))
                << "both values complete once the host publication landed";
            expect(bytes_equal(read_host_file(path), pattern))
                << "the event covers the file bytes of the host value";
        }
    }
    // The public fence is GPU-only: a host publication never lowers it.
    {
        auto path = temp_path("lc_dstorage_download_event_no_lowering.bin");
        auto file = ext->create_dstorage_file(path.string(), kSize);
        auto slow = make_delayed_download_stream(ext, 200u);
        if (file && slow) {
            auto event = device.create_event();
            ScopedEventRetain event_retain{event};
            auto graphics_stream = device.create_stream(StreamTag::GRAPHICS);
            // GPU value 1 first, then a *host* value 2 whose host stage is delayed.
            graphics_stream << event.signal();
            auto gpu_value = event.last_fence();
            auto command = source.copy_to(file.view());
            slow << std::move(command) << event.signal();
            auto host_value = event.last_fence();
            expect(gpu_value == 1u && host_value == 2u);
            graphics_stream << synchronize();
            expect(poll_until([&] { return event.is_completed(gpu_value); },
                              std::chrono::milliseconds{5000}))
                << "the GPU value completes on its own";
            auto premature = poll_until(
                [&] { return event.is_completed(host_value); }, early_poll);
            expect(!premature)
                << "the host value is not observable before its file write landed";
            event.synchronize();
            expect(event.is_completed(host_value))
                << "the host value completes after its publication";
            expect(bytes_equal(read_host_file(path), pattern));
        }
    }
    // ---- (b) two download workers publish one timeline in value order -----
    {
        auto path = temp_path("lc_dstorage_download_event_two_workers.bin");
        auto file = ext->create_dstorage_file(path.string(), kSize);
        auto slow = make_delayed_download_stream(ext, 250u);
        auto fast = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download});
        if (file && slow && fast) {
            auto event = device.create_event();
            ScopedEventRetain event_retain{event};
            // Value 1 is a delayed file publication, value 2 a signal-only
            // publication on a second worker: the fast worker must wait the
            // earlier host value instead of publishing past it.
            auto command = source.copy_to(file.view());
            slow << std::move(command) << event.signal();
            auto first_value = event.last_fence();
            fast << event.signal();
            auto second_value = event.last_fence();
            expect(first_value == 1u && second_value == 2u);
            auto early = poll_until(
                [&] {
                    return event.is_completed(first_value) ||
                           event.is_completed(second_value);
                },
                early_poll);
            expect(!early)
                << "a later host publication on another download worker must not "
                   "overtake the pending earlier one";
            expect(!bytes_equal(read_host_file(path), pattern))
                << "the delayed worker's bytes are still pending";
            event.synchronize();
            expect(event.is_completed(first_value) &&
                   event.is_completed(second_value))
                << "value order is preserved across two download workers";
            expect(bytes_equal(read_host_file(path), pattern))
                << "the bytes of value 1 are published before value 2 completes";
        }
    }
    // ---- (c) a host publication waits the earlier GPU value's readiness ---
    {
        auto gate_path = temp_path("lc_dstorage_download_event_gate.bin");
        auto path = temp_path("lc_dstorage_download_event_after_gpu.bin");
        auto gate_file = ext->create_dstorage_file(gate_path.string(), kSize);
        auto file = ext->create_dstorage_file(path.string(), kSize);
        auto slow = make_delayed_download_stream(ext, 250u);
        auto fast = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download});
        if (gate_file && file && slow && fast) {
            auto gate = device.create_event();
            ScopedEventRetain gate_retain{gate};
            auto gate_command = source.copy_to(gate_file.view());
            slow << std::move(gate_command) << gate.signal();
            auto graphics_stream = device.create_stream(StreamTag::GRAPHICS);
            auto event = device.create_event();
            ScopedEventRetain event_retain{event};
            // A GPU value that cannot execute before the gate (a host value of an
            // unrelated event) has published: the host publication below has to
            // wait *that* GPU signal, not just the record order.
            graphics_stream << gate.wait() << event.signal();
            auto gpu_value = event.last_fence();
            auto command = source.copy_to(file.view());
            fast << std::move(command) << event.signal();
            auto host_value = event.last_fence();
            expect(gpu_value == 1u && host_value == 2u);
            auto early = poll_until(
                [&] {
                    return event.is_completed(host_value) ||
                           event.is_completed(gpu_value);
                },
                early_poll);
            expect(!early)
                << "a host publication must not publish before the earlier GPU "
                   "value really completed";
            event.synchronize();
            expect(event.is_completed(gpu_value) && event.is_completed(host_value));
            expect(bytes_equal(read_host_file(path), pattern));
            expect(bytes_equal(read_host_file(gate_path), pattern));
            // A download stream may also wait the *GPU* value of the event: that
            // wait routes to the public fence (the value is not host-sourced), so the
            // copy behind it is ordered after the GPU signal and the request retires.
            auto gpu_wait_path = temp_path("lc_dstorage_download_event_gpu_wait.bin");
            auto gpu_wait_file = ext->create_dstorage_file(gpu_wait_path.string(), kSize);
            auto gpu_consumer = ext->create_dstorage_stream(DStorageStreamOption{
                .type = DStorageStreamType::Download});
            expect(static_cast<bool>(gpu_wait_file) &&
                   static_cast<bool>(gpu_consumer))
                << "a GPU-value wait output file and stream are creatable";
            if (gpu_wait_file && gpu_consumer) {
                auto command = source.copy_to(gpu_wait_file.view());
                gpu_consumer << event.wait(gpu_value) << std::move(command)
                             << synchronize();
                expect(bytes_equal(read_host_file(gpu_wait_path), pattern))
                    << "a download stream's wait for a GPU value routes to the public "
                       "fence and orders its copy after that signal";
            }
        }
    }
    // ---- (d) a queued wait for a host value is honored without a copy list -
    {
        auto path = temp_path("lc_dstorage_download_event_wait.bin");
        auto file = ext->create_dstorage_file(path.string(), kSize);
        auto slow = make_delayed_download_stream(ext, 250u);
        auto consumer_stream = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download});
        if (file && slow && consumer_stream) {
            auto producer = device.create_event();
            ScopedEventRetain producer_retain{producer};
            auto command = source.copy_to(file.view());
            slow << std::move(command) << producer.signal();
            auto producer_value = producer.last_fence();
            // (i) wait_event + signal-only (no copy list at all).
            auto consumer = device.create_event();
            ScopedEventRetain consumer_retain{consumer};
            consumer_stream << producer.wait() << consumer.signal();
            auto consumer_value = consumer.last_fence();
            auto early = poll_until(
                [&] {
                    return producer.is_completed(producer_value) ||
                           consumer.is_completed(consumer_value);
                },
                early_poll);
            expect(!early)
                << "wait_event + signal-only must not complete before the producer's "
                   "host publication";
            consumer_stream << synchronize();
            expect(producer.is_completed(producer_value))
                << "the consumer's synchronize() waited the producer's host value";
            expect(consumer.is_completed(consumer_value))
                << "the consumer's own signal-only value completes afterwards";
            expect(bytes_equal(read_host_file(path), pattern));
            // (ii) wait_event + Complete() (synchronize) with no copy and no signal.
            auto second_path = temp_path("lc_dstorage_download_event_wait2.bin");
            auto second_file = ext->create_dstorage_file(second_path.string(), kSize);
            auto slow2 = make_delayed_download_stream(ext, 250u);
            auto consumer2_stream = ext->create_dstorage_stream(DStorageStreamOption{
                .type = DStorageStreamType::Download});
            if (second_file && slow2 && consumer2_stream) {
                auto producer2 = device.create_event();
                ScopedEventRetain producer2_retain{producer2};
                auto command2 = source.copy_to(second_file.view());
                slow2 << std::move(command2) << producer2.signal();
                auto producer2_value = producer2.last_fence();
                consumer2_stream << producer2.wait();
                auto early2 = poll_until(
                    [&] { return producer2.is_completed(producer2_value); },
                    early_poll);
                expect(!early2) << "the second producer is still pending";
                // `Complete()` has to apply the dangling wait instead of returning
                // before the host publication of the producer.
                consumer2_stream << synchronize();
                expect(producer2.is_completed(producer2_value))
                    << "Complete() with no copy list must honor a pending event wait";
                expect(bytes_equal(read_host_file(second_path), pattern));
            }
        }
    }
    // ---- (e) an event destroyed right after queued signals ----------------
    {
        auto path = temp_path("lc_dstorage_download_event_destroyed.bin");
        auto file = ext->create_dstorage_file(path.string(), kSize);
        auto slow = make_delayed_download_stream(ext, 60u);
        if (file && slow) {
            {
                // Deliberately *no* extra reference here: the frontend handle is the
                // only owner, so it is destroyed while the publication is still
                // queued (which is exactly what this row proves).
                auto event = device.create_event();
                auto command = source.copy_to(file.view());
                // The host publication (and the event's own reference) outlives the
                // frontend handle: the deferred signal must still land.
                slow << std::move(command) << event.signal();
            }
            slow << synchronize();
            expect(bytes_equal(read_host_file(path), pattern))
                << "destroying the event right after a queued host signal must not "
                   "drop the publication";
        }
        auto gpu_path = temp_path("lc_dstorage_download_event_destroyed_gpu.bin");
        auto gpu_file = ext->create_dstorage_file(gpu_path.string(), kSize);
        if (gpu_file) {
            auto graphics_stream = device.create_stream(StreamTag::GRAPHICS);
            {
                // See above: no extra reference, the handle really dies here.
                auto event = device.create_event();
                auto command = source.copy_to(gpu_file.view());
                // GPU value 1 (main stream) and host value 2 (download stream), both
                // queued, then the handle dies: the retire callbacks and the
                // publication each hold their own reference.
                graphics_stream << event.signal();
                slow << std::move(command) << event.signal();
            }
            slow << synchronize();
            graphics_stream << synchronize();
            expect(bytes_equal(read_host_file(gpu_path), pattern))
                << "an event destroyed after mixed queued signals must not lose the "
                   "host publication or crash its retire callback";
        }
    }
}
#endif
#if defined(_WIN32)
/// DirectX growth/sparse regression rows for the phase05 corrections that are
/// independent of asynchronous file I/O.
///
///  - two download streams growing one shared file: the delayed (earlier)
///    reservation must not truncate the later growth's bytes,
///  - a sparse map recorded without a host synchronize: the download's COPY queue
///    waits the recorded mapping token instead of reading not-yet-mapped tiles,
///  - a disjoint sparse map recorded while a delayed sparse download proof is
///    active: the residency update drains the proof instead of aborting,
///  - a sparse tile box into a backend-owned `Download` readback range: the bytes
///    match the file route exactly (the READBACK mapping itself is never written
///    by the CPU; the tile template is assembled in the bounce and copied by the
///    GPU).
void test_dx_growth_and_sparse(Device &device, Device *ext,
                               Stream &staging_stream, DStorageStream &download_stream) {
    // ---- (f) a delayed append may not truncate a later one ----------------
    {
        constexpr auto kChunk = size_t{64u} * 1024u;
        auto first = make_pattern(kChunk, 0x0a0b0c0du);
        auto second = make_pattern(kChunk, 0x01020304u);
        Buffer<float> first_buffer =
            device.create_buffer<float>(kChunk / sizeof(float));
        Buffer<float> second_buffer =
            device.create_buffer<float>(kChunk / sizeof(float));
        staging_stream << first_buffer.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(first.data()),
                              kChunk / sizeof(float)})
                       << second_buffer.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(second.data()),
                              kChunk / sizeof(float)})
                       << synchronize();
        auto path = temp_path("lc_dstorage_download_grow_race.bin");
        auto file = ext->create_dstorage_file(path.string(), 0u);
        auto slow = make_delayed_download_stream(ext, 250u);
        auto fast = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download});
        expect(static_cast<bool>(file) && static_cast<bool>(slow) &&
               static_cast<bool>(fast))
            << "a shared growing file and two download streams are creatable";
        if (file && slow && fast) {
            DStorageDeviceView first_source{first_buffer};
            DStorageDeviceView second_source{second_buffer};
            auto request_a = file.append_from(first_source);
            auto receipt_a = request_a.receipt;
            expect(receipt_a != nullptr);
            // Record the earlier append first (it reserves [0, 64 KiB)) but publish
            // it slowly, so the later append's growth to 128 KiB lands first.
            slow << std::move(request_a.command);
            auto request_b = file.append_from(second_source);
            auto receipt_b = request_b.receipt;
            expect(receipt_b != nullptr);
            fast << std::move(request_b.command) << synchronize();
            expect(receipt_a != nullptr && !receipt_a->complete())
                << "the earlier (delayed) append is still pending";
            // Commit order is the *reservation* order: the later append may not
            // publish its receipt past the unfinished predecessor, even though its
            // own write already landed.
            expect(!receipt_b->complete())
                << "a later append's receipt must not publish past its unfinished "
                   "predecessor";
            auto pending_bytes = read_host_file(path);
            expect(pending_bytes.size() == 2u * kChunk)
                << "the later growth's 128 KiB frontier must not be truncated back "
                   "to the pending append's own 64 KiB frontier";
            if (pending_bytes.size() == 2u * kChunk) {
                expect(bytes_equal(
                           luisa::span<const uint8_t>{
                               pending_bytes.data() + kChunk, kChunk},
                           second))
                    << "the later append's bytes survive the still-pending earlier "
                       "append";
            }
            slow << synchronize();
            expect(receipt_a->complete()) << "the delayed append completes";
            expect(receipt_b->complete())
                << "the later append's receipt publishes once its predecessor did";
            expect(receipt_a->committed_size() == kChunk)
                << "the delayed append commits its own frontier";
            expect(receipt_b->committed_size() == 2u * kChunk)
                << "the later append commits the shared 128 KiB frontier";
            auto final_bytes = read_host_file(path);
            expect(final_bytes.size() == 2u * kChunk)
                << "the grown file ends at the reserved frontier";
            if (final_bytes.size() == 2u * kChunk) {
                expect(bytes_equal(
                           luisa::span<const uint8_t>{final_bytes.data(), kChunk},
                           first))
                    << "the delayed append wrote its own bytes";
                expect(bytes_equal(
                           luisa::span<const uint8_t>{
                               final_bytes.data() + kChunk, kChunk},
                           second))
                    << "the later append's bytes are still intact after the commit";
            }
        }
    }
    // ---- (g)/(h)/(i) sparse residency, mapping token and owned readback ---
    if (ext->query_dstorage_capabilities().supports_sparse_download) {
        constexpr auto kSparseExtent = 512u;
        auto image = device.create_sparse_image<float>(
            PixelStorage::FLOAT1, kSparseExtent, kSparseExtent, 1u);
        if (image) {
            auto tile = image.tile_size();
            auto stride = image.tile_size_bytes();
            auto grid = uint2{(kSparseExtent + tile.x - 1u) / tile.x,
                              (kSparseExtent + tile.y - 1u) / tile.y};
            auto tiles = size_t{grid.x} * grid.y;
            auto required = tiles * stride;
            luisa::vector<float> texels(size_t{kSparseExtent} * kSparseExtent);
            for (auto i = 0u; i < texels.size(); ++i) {
                texels[i] = static_cast<float>(i) * 0.5f - 4.0f;
            }
            auto heap = device.allocate_sparse_texture_heap(required);
            expect(static_cast<bool>(heap)) << "a full-grid sparse heap is allocatable";
            if (heap) {
                submit_sparse_update(staging_stream,
                                     image.map_tile(uint2{0u}, grid, 0u, heap));
                staging_stream << image.copy_from(uint2{0u}, grid, 0u, texels.data())
                               << synchronize();
                auto view = DStorageDeviceView::tiles(image, uint2{0u}, grid, 0u);
                // The reference is the file route of the very same tile box, which
                // the section 7g rows already validate against the frontend readback.
                luisa::vector<uint8_t> expected(required, kPoison);
                {
                    auto command = view.copy_to(expected.data(), expected.size());
                    download_stream << std::move(command) << synchronize();
                }
                auto decoded = false;
                for (auto byte : expected) {
                    if (byte != kPoison) {
                        decoded = true;
                        break;
                    }
                }
                expect(decoded) << "the reference download really published bytes";
                // ---- (g) map without a host synchronize -------------------
                {
                    // Unmap the whole grid and wait: the tiles are really unmapped.
                    submit_sparse_update(staging_stream,
                                         image.unmap_tile(uint2{0u}, grid, 0u));
                    // A delayed host publication is the gate the mapping stream
                    // waits, so the re-map below is still queued (and the tiles are
                    // still unmapped) when the download is recorded.  The download's
                    // COPY queue must wait the recorded mapping token instead of
                    // copying zeros.
                    constexpr auto gate_size = size_t{64u} * 1024u;
                    auto gate_path = temp_path("lc_dstorage_download_map_gate.bin");
                    auto gate_file = ext->create_dstorage_file(gate_path.string(), gate_size);
                    auto gate_stream = make_delayed_download_stream(ext, 250u);
                    expect(static_cast<bool>(gate_file) && static_cast<bool>(gate_stream))
                        << "a mapping gate file and stream are creatable";
                    if (gate_file && gate_stream) {
                        Buffer<float> gate_buffer =
                            device.create_buffer<float>(gate_size / sizeof(float));
                        auto gate_pattern = make_pattern(gate_size, 0x0f0e0d0cu);
                        staging_stream << gate_buffer.copy_from(luisa::span<const float>{
                                              reinterpret_cast<const float *>(
                                                  gate_pattern.data()),
                                              gate_size / sizeof(float)})
                                       << synchronize();
                        DStorageDeviceView gate_source{gate_buffer};
                        auto gate = device.create_event();
                        auto gate_command = gate_source.copy_to(gate_file.view());
                        gate_stream << std::move(gate_command) << gate.signal();
                        // The map is ordered behind the gate on the staging queue but
                        // is *not* host-synchronized.
                        staging_stream << gate.wait();
                        SparseCommandList map_list;
                        map_list << image.map_tile(uint2{0u}, grid, 0u, heap);
                        staging_stream << map_list.commit();
                        luisa::vector<uint8_t> remapped(required, kPoison);
                        {
                            auto command = view.copy_to(remapped.data(), remapped.size());
                            download_stream << std::move(command) << synchronize();
                        }
                        expect(bytes_equal(remapped, expected))
                            << "a sparse download recorded while the re-map is not "
                               "host-synchronized must wait the mapping token and read "
                               "the re-mapped tiles, not zeros";
                        gate_stream << synchronize();
                        staging_stream << synchronize();
                        expect(bytes_equal(read_host_file(gate_path), gate_pattern))
                            << "the mapping gate published its own bytes";
                    }
                }
                // ---- (h) a disjoint map during a delayed sparse proof -----
                if (grid.y > 1u) {
                    auto upper_rows = grid.y - 1u;
                    auto region_bytes = size_t{grid.x} * upper_rows * stride;
                    auto upper_heap = device.allocate_sparse_texture_heap(region_bytes);
                    expect(static_cast<bool>(upper_heap))
                        << "a disjoint sparse region heap is allocatable";
                    if (upper_heap) {
                        auto path = temp_path("lc_dstorage_download_sparse_proof.bin");
                        auto file = ext->create_dstorage_file(path.string(), required);
                        auto slow = make_delayed_download_stream(ext, 250u);
                        expect(static_cast<bool>(file) && static_cast<bool>(slow))
                            << "a sparse proof file and a delayed stream are creatable";
                        if (file && slow) {
                            // Start the (delayed) sparse download: it holds a residency
                            // proof for the whole tile box.
                            auto command = view.copy_to(file.view());
                            slow << std::move(command);
                            // A *disjoint* residency update has to drain the proof of
                            // the in-flight `CopyTiles` instead of aborting the process
                            // or deadlocking.  The map really waited when it took about
                            // as long as the delayed host publication (a lower bound is
                            // robust: scheduling can only make it longer).
                            auto const drain_begin = std::chrono::steady_clock::now();
                            submit_sparse_update(
                                staging_stream,
                                image.map_tile(uint2{0u, 1u},
                                               uint2{grid.x, upper_rows}, 0u,
                                               upper_heap));
                            auto const drained_ms =
                                std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - drain_begin)
                                    .count();
                            expect(drained_ms >= 100)
                                << "a disjoint sparse map must drain the in-flight "
                                   "download proof (" +
                                       luisa::format("{} ms", drained_ms) + ")";
                            slow << synchronize();
                            auto bytes = read_host_file(path);
                            expect(bytes_equal(bytes, expected))
                                << "the delayed sparse download published the exact "
                                   "tile bytes after the disjoint map drained";
                            submit_sparse_update(
                                staging_stream,
                                image.unmap_tile(uint2{0u, 1u},
                                                 uint2{grid.x, upper_rows}, 0u));
                        }
                    }
                }
                // ---- (i) a sparse tile box into an owned readback range ---
                // Only the first tile row is still resident here (the disjoint row
                // above was released), so this is the row-0 tile box.
                {
                    auto resident_rows = uint2{grid.x, 1u};
                    auto row_view = DStorageDeviceView::tiles(
                        image, uint2{0u}, resident_rows, 0u);
                    auto row_bytes = size_t{grid.x} * stride;
                    auto owned = ext->allocate_dstorage_host_memory(
                        row_bytes, DStorageHostMemoryOption{
                                       .usage = DStorageHostMemoryUsage::Download});
                    expect(static_cast<bool>(owned))
                        << "a sparse-row-sized Download range is allocatable";
                    if (owned) {
                        // The destination is a D3D12 READBACK resource: its mapping
                        // is CPU-read-only, so neither the engine nor this test may
                        // write it (a host `memset` into it is undefined behaviour and
                        // would make the comparison below prove less than it claims).
                        // The poison is established through a *legal* GPU route
                        // instead: a GPU buffer filled with `kPoison` is downloaded
                        // into the owned range first, so the tile download has to
                        // overwrite every byte.
                        Buffer<float> poison_buffer =
                            device.create_buffer<float>(row_bytes / sizeof(float));
                        luisa::vector<uint8_t> poison_bytes(row_bytes, kPoison);
                        staging_stream << poison_buffer.copy_from(luisa::span<const float>{
                                              reinterpret_cast<const float *>(
                                                  poison_bytes.data()),
                                              poison_bytes.size() / sizeof(float)})
                                       << synchronize();
                        DStorageDeviceView poison_source{poison_buffer};
                        auto poison_command = poison_source.copy_to(owned);
                        auto command = row_view.copy_to(owned);
                        download_stream << std::move(poison_command)
                                        << std::move(command) << synchronize();
                        auto *got = static_cast<const uint8_t *>(owned.native_handle());
                        expect(got != nullptr &&
                               std::memcmp(got, expected.data(), row_bytes) == 0)
                            << "a sparse tile box must reach a backend-owned readback "
                               "range byte-for-byte like the file route (the staging "
                               "bounce is GPU-copied, the READBACK mapping is never "
                               "written by the CPU)";
                    }
                }
                submit_sparse_update(staging_stream,
                                     image.unmap_tile(uint2{0u}, grid, 0u));
            }
        }
    }
}
#endif
#if defined(_WIN32)
/// DirectX asynchronous file-output rows (plan 05 section 6/7).
///
/// Every writable/download file of this backend is a real
/// `FILE_FLAG_OVERLAPPED` handle whose writes are positional `WriteFile`
/// operations drained through a shared IOCP service; the publication
/// coordinator only *orders* those records.  The rows below pin that pipeline
/// down deterministically:
///
///  - an injected host-stage failure (`LUISA_DX_DSTORAGE_FAULT_STAGE`) fails the
///    whole operation, fails its receipt, stops every later chunk, never
///    publishes a success event and never leaks the backlog,
///  - a failed *fixed* write keeps future growth of the handle usable, a failed
///    *growing* write (middle chunk or gap fill) poisons growth and never
///    advances the committed watermark over a hole,
///  - a short write and a failing flush are failures, not successes,
///  - a delayed write (`LUISA_DX_DSTORAGE_IO_DELAY_MS`) keeps its ring slot and
///    its publication pending while independent readback/host work completes,
///  - several streams growing one file keep submission-order offsets, a zero gap
///    and a contiguous committed prefix.
void test_dx_async_file_io(Device &device, Device *ext,
                           Stream &staging_stream) {
    constexpr auto kChunk = size_t{4096u};
    constexpr auto kFixedSize = size_t{64u} * 1024u;
    auto pattern = make_pattern(kFixedSize, 0x51f0a1b2u);
    Buffer<float> source_buffer = device.create_buffer<float>(kFixedSize / sizeof(float));
    staging_stream << source_buffer.copy_from(luisa::span<const float>{
                          reinterpret_cast<const float *>(pattern.data()),
                          kFixedSize / sizeof(float)})
                   << synchronize();
    DStorageDeviceView source_view{source_buffer};
    // A device view is a small value type; several rows reuse one by copying it
    // (a copied view keeps its own flag bits).
    auto expect_all_zero = [](luisa::span<const uint8_t> bytes) noexcept {
        for (auto b : bytes) {
            if (b != 0u) { return false; }
        }
        return true;
    };

    // ---- (1) an injected fixed-write failure -------------------------------
    // The failure is reported exactly once, the record publishes no event, the
    // request still retires, the handle keeps working (a fixed write never
    // poisons growth) and the next write on the same stream succeeds.
    {
        auto path = temp_path("lc_dx_async_fixed_fault.bin");
        auto file = ext->create_dstorage_file(path.string(), kFixedSize);
        expect(static_cast<bool>(file)) << "a fault-test file is creatable";
        if (file) {
            auto stream = make_fault_download_stream(ext, "write:1");
            expect(static_cast<bool>(stream))
                << "a host-stage fault injection stream is creatable";
            if (stream) {
                std::atomic_uint32_t reports{0u};

                    stream.set_error_callback([&reports](const DStorageErrorRecord &record) noexcept {
                        if (record.code == DStorageErrorCode::IoError) {
                            reports.fetch_add(1u, std::memory_order_acq_rel);
                        }
                    });
                auto event = device.create_event();
                ScopedEventRetain event_retain{event};
                auto command = source_view.copy_to(file.view());
                stream << std::move(command) << event.signal() << synchronize();
                auto value = event.last_fence();
                expect(reports.load(std::memory_order_acquire) == 1u)
                    << "the injected fixed-write failure reaches the handler exactly "
                       "once";
                // The stream's signal is a *separate* ordered record: it retires
                // (so a waiter never hangs on a failed submission) while the
                // failed record itself publishes nothing -- the assertion below
                // proves the payload is absent when the value becomes observable.
                expect(event.is_completed(value))
                    << "the stream's retirement marker advances instead of hanging a "
                       "waiter on a failed submission";
                expect(stream.query_queue_status().pending_requests == 0u)
                    << "a failed request still retires its queue accounting";
                auto info = ext->query_dstorage_file_info(file);
                expect(!info.growth_failed)
                    << "a failed *fixed* write must not poison growth";
                expect(info.committed_logical_size == kFixedSize)
                    << "the committed size of a created file is untouched";
                auto bytes = read_host_file(path);
                expect(bytes.size() == kFixedSize &&
                       expect_all_zero(bytes))
                    << "a failed write publishes no bytes at all (no torn payload)";
                // Recovery on the very same stream: the injected fault is a
                // one-shot stage ordinal, so the next write really executes.
                auto recovery = source_view.copy_to(file.view());
                stream << std::move(recovery) << synchronize();
                expect(bytes_equal(read_host_file(path), pattern))
                    << "the stream recovers after a failed write";
                expect(stream.query_queue_status().pending_requests == 0u);
                stream.set_error_callback(nullptr);
            }
        }
    }

    // ---- (2) a middle growth chunk failure ---------------------------------
    // Four chunks over a single-slot ring: the *second* write fails.  The
    // operation-wide failure must stop the remaining chunks (no bytes after the
    // failure), fail the receipt, poison growth, keep the committed watermark at
    // zero and reject a later growth of the same handle.
    {
        constexpr auto kMultiSize = size_t{4u} * kChunk;
        auto multi_pattern = make_pattern(kMultiSize, 0x5a5aa5a5u);
        Buffer<float> multi_buffer =
            device.create_buffer<float>(kMultiSize / sizeof(float));
        staging_stream << multi_buffer.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(multi_pattern.data()),
                              kMultiSize / sizeof(float)})
                       << synchronize();
        auto path = temp_path("lc_dx_async_middle_fault.bin");
        auto file = ext->create_dstorage_file(path.string(), 0u);
        expect(static_cast<bool>(file)) << "a multi-chunk fault file is creatable";
        if (file) {
            // Serial schedule: this row asserts on the file bytes, so the "no
            // chunk after the failure is published" claim needs the deterministic
            // one-stage-at-a-time dispatch (see `make_fault_download_stream`).
            auto stream = make_fault_download_stream(ext, "write:2", kChunk, 1u, 8u,
                                                     /* serial */ true);
            expect(static_cast<bool>(stream))
                << "a multi-chunk fault stream is creatable";
            if (stream) {
                std::atomic_uint32_t reports{0u};

                    stream.set_error_callback([&reports](const DStorageErrorRecord &record) noexcept {
                        if (record.code == DStorageErrorCode::IoError) {
                            reports.fetch_add(1u, std::memory_order_acq_rel);
                        }
                    });
                DStorageDeviceView multi_view{multi_buffer};
                auto request = file.append_from(multi_view);
                auto receipt = request.receipt;
                stream << std::move(request.command) << synchronize();
                expect(receipt->failed())
                    << "a middle-chunk failure fails the append receipt";
                expect(!receipt->complete());
                expect(reports.load(std::memory_order_acquire) == 1u)
                    << "a middle-chunk failure is reported exactly once";
                auto info = ext->query_dstorage_file_info(file);
                expect(info.growth_failed)
                    << "a middle chunk of a growing request poisons growth";
                expect(info.committed_logical_size == 0u)
                    << "the committed watermark never advances over a hole";
                expect(stream.query_queue_status().pending_requests == 0u)
                    << "a failed multi-chunk request still retires its backlog";
                // A later growth is rejected at the frontend boundary
                // (`DStorageFile::append_from` asserts on a poisoned handle), so
                // the backend never sees it; what matters here is that the poison
                // is really visible through the shared file report and that a
                // *fixed* write of the same handle still works.
                auto later_view = file.view();
                expect(!later_view.is_writable() || later_view.size_bytes() == 0u)
                    << "a poisoned handle exposes no writable fixed range (its "
                       "committed size never advanced)";
                // The reservation made the range addressable, so the file may be
                // kMultiSize bytes; what matters is that only the chunk that
                // published *before* the failure carries data.
                auto bytes = read_host_file(path);
                expect(bytes.size() == kMultiSize)
                    << "the reservation sizes the addressable range, never the "
                       "committed one";
                if (bytes.size() == kMultiSize) {
                    expect(std::memcmp(bytes.data(), multi_pattern.data(), kChunk) == 0)
                        << "the chunk before the failure published its exact bytes";
                    expect_all_zero(luisa::span<const uint8_t>{
                        bytes.data() + kChunk, kMultiSize - kChunk});
                    expect(expect_all_zero(luisa::span<const uint8_t>{
                               bytes.data() + kChunk, kMultiSize - kChunk}))
                        << "no chunk after the failed one publishes its bytes";
                }
                stream.set_error_callback(nullptr);
            }
        }
    }

    // ---- (3) a failed gap fill ---------------------------------------------
    // A positioned grow that exposes [0, 8192) as a gap: the injected zero-fill
    // failure must stop the data write and the growth commit as well.
    {
        auto gap_pattern = make_pattern(kChunk, 0x0f0f0f0fu);
        Buffer<float> gap_buffer = device.create_buffer<float>(kChunk / sizeof(float));
        staging_stream << gap_buffer.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(gap_pattern.data()),
                              kChunk / sizeof(float)})
                       << synchronize();
        auto path = temp_path("lc_dx_async_zero_fault.bin");
        auto file = ext->create_dstorage_file(path.string(), 0u);
        expect(static_cast<bool>(file)) << "a zero-gap fault file is creatable";
        if (file) {
            // Serial schedule, same reason as the middle-chunk row above: with the
            // pipelined window the data chunk may already be in flight when the gap
            // fill fails, and this row asserts on the raw file bytes.
            auto stream = make_fault_download_stream(ext, "zero:1", kChunk, 2u, 8u,
                                                     /* serial */ true);
            if (stream) {
                std::atomic_uint32_t reports{0u};

                    stream.set_error_callback([&reports](const DStorageErrorRecord &record) noexcept {
                        reports.fetch_add(1u, std::memory_order_acq_rel);
                    });
                DStorageDeviceView gap_view{gap_buffer};
                auto command = file.copy_from(2u * kChunk, gap_view);
                expect(command != nullptr) << "a positioned grow is manufacturable";
                if (command) {
                    stream << std::move(command) << synchronize();
                }
                expect(reports.load(std::memory_order_acquire) == 1u)
                    << "the injected gap-fill failure is reported";
                auto info = ext->query_dstorage_file_info(file);
                expect(info.growth_failed)
                    << "a failed gap fill poisons growth of the handle";
                expect(info.committed_logical_size == 0u)
                    << "the gap failure never commits its frontier";
                auto bytes = read_host_file(path);
                expect(bytes.size() == 3u * kChunk)
                    << "preparing the reservation sizes the addressable range";
                if (bytes.size() == 3u * kChunk) {
                    expect(expect_all_zero(bytes))
                        << "neither the gap nor the data range of a failed fill is "
                           "published";
                }
                expect(stream.query_queue_status().pending_requests == 0u);
                stream.set_error_callback(nullptr);
            }
        }
    }

    // ---- (4) a failing flush -----------------------------------------------
    // The bytes are already written when the durability proof fails, but the
    // record must still fail: its event is never published and the handler sees
    // one failure.  A fixed write keeps growth usable.
    {
        auto path = temp_path("lc_dx_async_flush_fault.bin");
        auto file = ext->create_dstorage_file(path.string(), kFixedSize);
        expect(static_cast<bool>(file)) << "a flush-fault file is creatable";
        if (file) {
            auto stream = make_fault_download_stream(ext, "flush:1");
            if (stream) {
                std::atomic_uint32_t reports{0u};

                    stream.set_error_callback([&reports](const DStorageErrorRecord &record) noexcept {
                        if (record.code == DStorageErrorCode::IoError) {
                            reports.fetch_add(1u, std::memory_order_acq_rel);
                        }
                    });
                auto event = device.create_event();
                ScopedEventRetain event_retain{event};
                DStorageDeviceView flush_view{source_buffer};
                flush_view.set_flush_on_completion(true);
                auto command = flush_view.copy_to(file.view());
                stream << std::move(command) << event.signal() << synchronize();
                auto value = event.last_fence();
                expect(reports.load(std::memory_order_acquire) == 1u)
                    << "the injected flush failure reaches the handler";
                expect(event.is_completed(value))
                    << "the stream's retirement marker advances instead of hanging a "
                       "waiter on a failed flush";
                expect(!ext->query_dstorage_file_info(file).growth_failed)
                    << "a failed flush of a fixed write does not poison growth";
                expect(stream.query_queue_status().pending_requests == 0u);
                expect(bytes_equal(read_host_file(path), pattern))
                    << "the data stage wrote its bytes; only the durability proof "
                       "failed, and the record reports that failure";
                stream.set_error_callback(nullptr);
            }
        }
    }

    // ---- (5) a short write --------------------------------------------------
    // A short completion is a failure, and the destination must not publish the
    // partial payload as if it were the transfer.
    {
        auto path = temp_path("lc_dx_async_short_fault.bin");
        auto file = ext->create_dstorage_file(path.string(), kFixedSize);
        expect(static_cast<bool>(file)) << "a short-write fault file is creatable";
        if (file) {
            auto stream = make_fault_download_stream(ext, "short:1");
            if (stream) {
                std::atomic_uint32_t reports{0u};

                    stream.set_error_callback([&reports](const DStorageErrorRecord &record) noexcept {
                        reports.fetch_add(1u, std::memory_order_acq_rel);
                    });
                auto event = device.create_event();
                ScopedEventRetain event_retain{event};
                auto command = source_view.copy_to(file.view());
                stream << std::move(command) << event.signal() << synchronize();
                auto value = event.last_fence();
                expect(reports.load(std::memory_order_acquire) == 1u)
                    << "a short write is reported as a failure, not a success";
                expect(event.is_completed(value))
                    << "the stream's retirement marker advances instead of hanging a "
                       "waiter on a short write";
                auto bytes = read_host_file(path);
                expect(bytes.size() == kFixedSize && expect_all_zero(bytes))
                    << "a short write publishes no partial payload";
                expect(!ext->query_dstorage_file_info(file).growth_failed);
                stream.set_error_callback(nullptr);
            }
        }
    }

    // ---- (6) delayed writes: independent work keeps running ----------------
    // A file whose write completions are delayed keeps its publication (and the
    // ring slots its writes read from) pending; an independent raw download on
    // another stream must complete first, the file event and `synchronize()`
    // must wait for the delayed writes, and the payload must arrive exactly
    // (no chunk is recycled or dropped under a pending `WriteFile`).
    {
        // The ring holds the whole request on purpose.  With fewer slots than
        // chunks the dispatch itself blocks on slot credit: it returns only
        // after the first (chunks - slots) completions, i.e. after most of the
        // injected delay is already spent, and "still pending right after the
        // dispatch" would then depend on how long the waiting took.  With
        // every chunk queued up front the submission returns immediately and
        // the completions stay serialised behind the 150 ms gate, so the file
        // (and its publication) is provably incomplete for 12 * 150 ms while
        // the independent work of the other stream finishes.
        constexpr auto kChunks = size_t{12u};
        constexpr auto kSize = kChunks * kChunk;
        auto small_pattern = make_pattern(kSize, 0x1234abcdu);
        Buffer<float> small_buffer = device.create_buffer<float>(kSize / sizeof(float));
        staging_stream << small_buffer.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(small_pattern.data()),
                              kSize / sizeof(float)})
                       << synchronize();
        auto path = temp_path("lc_dx_async_io_delay.bin");
        // The fixture is reused across process runs.  Seed it with bytes that
        // differ from the payload so the early "still pending" check measures
        // this run's delayed writes rather than accidentally comparing against
        // the previous run's already-complete output.
        luisa::vector<uint8_t> pending_poison(kSize, kPoison);
        write_host_file(path, luisa::span<const uint8_t>{pending_poison});
        auto file = make_io_delayed_file(ext, path.string(), kSize, 150u);
        expect(static_cast<bool>(file)) << "a delayed-write file is creatable";
        auto slow = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .download_staging_buffer_size = kChunk * kChunks,
            .download_queue_capacity = 8u,
            .download_chunk_size = kChunk,
            .download_ring_slots = kChunks});
        auto fast = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download});
        expect(static_cast<bool>(slow) && static_cast<bool>(fast))
            << "the delayed and the independent stream are creatable";
        if (file && slow && fast) {
            auto other_path = temp_path("lc_dx_async_io_delay_other.bin");
            auto other_file = ext->create_dstorage_file(other_path.string(), kSize);
            expect(static_cast<bool>(other_file))
                << "the independent file of the delayed-I/O row is creatable";
            auto slow_event = device.create_event();
            ScopedEventRetain slow_event_retain{slow_event};
            DStorageDeviceView slow_view{small_buffer};
            auto t0 = std::chrono::steady_clock::now();
            slow << slow_view.copy_to(file.view()) << slow_event.signal();
            auto t1 = std::chrono::steady_clock::now();
            auto slow_value = slow_event.last_fence();
            // Immediately after the dispatch (microseconds later) no chunk has
            // completed yet: the submission queued all 12 of them and every
            // completion is held back by 150 ms, one after another.
            auto t2 = std::chrono::steady_clock::now();
            auto snap = read_host_file(path);
            auto t3 = std::chrono::steady_clock::now();
            LUISA_INFO("DBG delay row: dispatch {} ms, read {} ms, equal={}",
                       std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count(),
                       std::chrono::duration_cast<std::chrono::milliseconds>(t3 - t2).count(),
                       bytes_equal(snap, small_pattern));
            expect(!bytes_equal(snap, small_pattern))
                << "the delayed file writes really are still pending";
            // Independent later work on another download stream: a raw host
            // destination (ring + memcpy) and an unrelated file write must not
            // wait for the delayed file.
            luisa::vector<uint8_t> raw(kSize, kPoison);
            auto fast_event = device.create_event();
            ScopedEventRetain fast_event_retain{fast_event};
            DStorageDeviceView fast_view{small_buffer};
            auto fast_file_command = other_file
                                         ? fast_view.copy_to(other_file.view())
                                         : luisa::unique_ptr<DStorageWriteCommand>{};
            fast << fast_view.copy_to(raw.data(), raw.size());
            if (fast_file_command) { fast << std::move(fast_file_command); }
            fast << fast_event.signal() << synchronize();
            auto fast_value = fast_event.last_fence();
            expect(fast_event.is_completed(fast_value))
                << "the independent raw download completes while the delayed write "
                   "is still pending";
            expect(bytes_equal(raw, small_pattern))
                << "the independent raw download is byte exact";
            if (other_file) {
                expect(bytes_equal(read_host_file(other_path), small_pattern))
                    << "an unrelated file write of the other stream completes while "
                       "the delayed file is still pending";
            }
            expect(!slow_event.is_completed(slow_value))
                << "the delayed file publication must still be pending";
            slow << synchronize();
            expect(slow_event.is_completed(slow_value))
                << "the file event completes only once every delayed write landed";
            expect(bytes_equal(read_host_file(path), small_pattern))
                << "the payload lands exactly once every delayed write completed";
            expect(slow.query_queue_status().available_slots == kChunks)
                << "every ring slot is retired after the delayed publication";
            expect(slow.query_queue_status().pending_requests == 0u);
        }
    }

    // ---- (7) several streams growing one file ------------------------------
    // Two appends and one positioned grow with a gap, reserved in that order but
    // written by two streams (one of them delayed): the offsets stay in
    // reservation order, the gap reads as zeros and the committed prefix is
    // contiguous.
    {
        constexpr auto kPart = size_t{8u} * 1024u;
        auto first = make_pattern(kPart, 0x11112222u);
        auto second = make_pattern(kPart, 0x33334444u);
        Buffer<float> first_buffer = device.create_buffer<float>(kPart / sizeof(float));
        Buffer<float> second_buffer = device.create_buffer<float>(kPart / sizeof(float));
        staging_stream << first_buffer.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(first.data()),
                              kPart / sizeof(float)})
                       << second_buffer.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(second.data()),
                              kPart / sizeof(float)})
                       << synchronize();
        auto path = temp_path("lc_dx_async_multi_stream.bin");
        auto file = make_io_delayed_file(ext, path.string(), 0u, 80u);
        expect(static_cast<bool>(file))
            << "a delayed multi-stream growth file is creatable";
        auto slow = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .download_staging_buffer_size = kChunk * 4u,
            .download_queue_capacity = 8u,
            .download_chunk_size = kChunk,
            .download_ring_slots = 4u});
        auto fast = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .download_staging_buffer_size = kChunk * 4u,
            .download_queue_capacity = 8u,
            .download_chunk_size = kChunk,
            .download_ring_slots = 4u});
        expect(static_cast<bool>(slow) && static_cast<bool>(fast));
        if (file && slow && fast) {
            DStorageDeviceView first_view{first_buffer};
            DStorageDeviceView second_view{second_buffer};
            // Reservation order decides the offsets, not submission order.
            auto request_a = file.append_from(first_view);
            auto request_b = file.append_from(second_view);
            auto request_c = file.copy_from(3u * kPart, first_view);
            expect(request_a.command != nullptr && request_b.command != nullptr &&
                   request_c != nullptr)
                << "both appends and the positioned grow are manufacturable";
            auto receipt_a = request_a.receipt;
            auto receipt_b = request_b.receipt;
            slow << std::move(request_a.command);
            fast << std::move(request_b.command) << std::move(request_c)
                 << synchronize();
            slow << synchronize();
            expect(receipt_a->complete() && receipt_b->complete())
                << "both appends complete once their ordered commits ran";
            expect(receipt_a->offset_bytes() == 0u)
                << "the first append keeps the first reserved offset";
            expect(receipt_a->committed_size() == kPart);
            expect(receipt_b->offset_bytes() == kPart)
                << "the second append keeps the second reserved offset";
            expect(receipt_b->committed_size() == 2u * kPart);
            auto info = ext->query_dstorage_file_info(file);
            expect(!info.growth_failed);
            expect(info.committed_logical_size == 4u * kPart)
                << "the positioned grow commits the contiguous prefix";
            expect(info.reserved_size == 4u * kPart)
                << "no reservation is left pending";
            expect(file.size_bytes() == 4u * kPart);
            auto bytes = read_host_file(path);
            expect(bytes.size() == 4u * kPart);
            if (bytes.size() == 4u * kPart) {
                expect(std::memcmp(bytes.data(), first.data(), kPart) == 0)
                    << "the first append of the multi-stream file is exact";
                expect(std::memcmp(bytes.data() + kPart, second.data(), kPart) == 0)
                    << "the second append of the multi-stream file is exact";
                expect(expect_all_zero(luisa::span<const uint8_t>{
                    bytes.data() + 2u * kPart, kPart}))
                    << "the reserved gap of the multi-stream file reads as zeros";
                expect(std::memcmp(bytes.data() + 3u * kPart, first.data(), kPart) == 0)
                    << "the positioned grow of the multi-stream file is exact";
            }
            expect(slow.query_queue_status().pending_requests == 0u);
            expect(fast.query_queue_status().pending_requests == 0u);
        }
    }

    // ---- (8) a ReadWrite open is a real overlapped Win32 handle ------------
    // The non-destructive `open_file(..., ReadWrite)` route shares the storage
    // with the created-file route, so a download write must work through a
    // handle this backend did not create (positional overlapped I/O, no shared
    // OS file pointer).
    {
        auto path = temp_path("lc_dx_async_readwrite.bin");
        write_host_file(path, luisa::span<const uint8_t>{
                                  luisa::vector<uint8_t>(kFixedSize, kPoison)});
        auto file = ext->open_dstorage_file(
            path.string(), DStorageFileOpenOption{
                               .allow_full_mmap = false,
                               .access = DStorageFileAccess::ReadWrite});
        expect(static_cast<bool>(file)) << "a ReadWrite open of an existing file works";
        if (file) {
            expect(file.size_bytes() == kFixedSize)
                << "a ReadWrite open reports the existing size";
            auto stream = ext->create_dstorage_stream(DStorageStreamOption{
                .type = DStorageStreamType::Download});
            expect(static_cast<bool>(stream));
            if (stream) {
                auto command = source_view.copy_to(file.view());
                stream << std::move(command) << synchronize();
                expect(bytes_equal(read_host_file(path), pattern))
                    << "a download write through a ReadWrite (overlapped) handle is "
                       "byte exact and keeps the file size";
                expect(file.size_bytes() == kFixedSize);
                expect(ext->query_dstorage_file_info(file).committed_logical_size == kFixedSize);
            }
        }
    }

    // ---- (9) the reported I/O geometry is the real pool --------------------
    {
        auto probe = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download});
        expect(static_cast<bool>(probe)) << "a geometry probe stream is creatable";
        if (probe) {
            auto info = probe.query_info();
            {
                // This row only runs on DirectX (the caller is DX-gated), and the DX
                // engine resolves `DStorageConfig::io_threads` into a real pool when its
                // documented auto resolution -- hardware concurrency clamped to
                // [2, 8] -- and not a hard-coded number.
                auto io_hardware = std::thread::hardware_concurrency();
                if (io_hardware == 0u) { io_hardware = 4u; }
                auto io_expected = std::clamp<uint32_t>(io_hardware, 2u, 8u);
                expect(info.effective_io_threads == io_expected)
                    << "the effective io-thread count is the resolved pool size ("
                    << info.effective_io_threads << " vs " << io_expected << ")";
            }
            expect(info.effective_io_threads >= 1u && info.effective_io_threads <= 64u)
                << "the stream reports the real number of file I/O workers";
            expect(info.effective_download_ring_slots != 0u &&
                   info.effective_download_chunk_size != 0u &&
                   info.effective_download_queue_capacity != 0u)
                << "the reported download geometry is complete";
            expect(info.effective_download_staging_buffer_size ==
                   info.effective_download_chunk_size *
                       info.effective_download_ring_slots)
                << "the reported budget is exactly the ring the engine allocated";
            auto other = ext->create_dstorage_stream(DStorageStreamOption{
                .type = DStorageStreamType::Download});
            if (other) {
                expect(other.query_info().effective_io_threads ==
                       info.effective_io_threads)
                    << "every download stream of one device shares the same real "
                       "worker pool";
            }
        }
    }
}
#endif
#if defined(_WIN32)
/// DirectX rows of the second corrective pass of plan 05.
///
/// They cover the defects an independent review found in the first candidate that
/// no shared row reaches:
///
///  - a single request with *more chunks than the dispatch window* on a
///    single-credit queue (the record-retirement race that freed an in-flight
///    `OVERLAPPED`),
///  - a texture row wider than one ring slot into a **file** and into a
///    backend-owned readback range (the multi-band row that used to keep only its
///    last band), including a block-compressed partial edge block,
///  - an owned `Download` range destroyed right after submission and re-allocated
///    immediately (lifetime + reuse), published through legal GPU routes only,
///  - dispatches whose **only** command is a host-only stage (a zero-length append
///    and a zero-length `FlushOnCompletion` write),
///  - a **re-entrant submit** from a publication callback into the full stream it
///    is finalizing,
///  - `wait` recorded **before** the matching `signal` (host- and GPU-published),
///    which only works when the event has one complete mirror timeline,
///  - the documented sparse tile shapes of every standard format class.
void test_dx_phase05_corrections(Device &device, Device *ext,
                                 Stream &staging_stream) {
    // ---- (p) one request with more chunks than the dispatch window ----------
    // `io_dispatch_window` is at most 8 and `download_queue_capacity` is 1 here, so
    // a 128 KiB request on a 4 KiB ring is split into 32 chunks: the publication
    // coordinator keeps dispatching stages of *one* record while earlier ones retire.
    // A lost retirement increment would free the record (and its embedded OVERLAPPED)
    // while a `WriteFile` is still in flight and recycle the ring slot it reads, which
    // the payload comparison below catches (or crashes).
    {
        constexpr auto chunk = size_t{4096u};
        constexpr auto total = size_t{128u} * 1024u;
        constexpr auto iterations = 12u;
        Buffer<float> stress_source =
            device.create_buffer<float>(total / sizeof(float));
        for (auto iteration = 0u; iteration < iterations; ++iteration) {
            auto stress_pattern = make_pattern(total, 0x1000u + iteration);
            staging_stream << stress_source.copy_from(luisa::span<const float>{
                                  reinterpret_cast<const float *>(stress_pattern.data()),
                                  total / sizeof(float)})
                           << synchronize();
            auto path = temp_path(luisa::format("lc_dx_jobs_left_{}.bin", iteration));
            auto file = ext->create_dstorage_file(path.string(), total);
            auto stream = ext->create_dstorage_stream(DStorageStreamOption{
                .type = DStorageStreamType::Download,
                .download_staging_buffer_size = 2u * chunk,
                .download_queue_capacity = 1u,
                .download_chunk_size = chunk,
                .download_ring_slots = 2u});
            expect(static_cast<bool>(file) && static_cast<bool>(stream))
                << "a single-credit multi-chunk stream is creatable";
            if (file && stream) {
                DStorageDeviceView view{stress_source};
                auto command = view.copy_to(file.view());
                stream << std::move(command) << synchronize();
                expect(bytes_equal(read_host_file(path), stress_pattern))
                    << "every chunk of a request larger than the dispatch window must "
                       "land (a lost job-retirement increment recycles its ring slot)";
                expect(stream.query_queue_status().pending_requests == 0u)
                    << "the request retires exactly once";
                expect(stream.query_queue_status().available_slots == 2u)
                    << "the ring credits are all back after the request retired";
            }
        }
    }

    // ---- (q) a texture row wider than one ring slot -------------------------
    // 16384 FLOAT1 texels are a 64 KiB tight row; on a 4 KiB ring the row is split
    // into 18 x-bands.  Every band of every row has to reach the destination, and the
    // padding/tail bytes have to be zero: the file route writes a band-sized payload
    // per band, the owned route assembles the row in the CPU-writable bounce and lets
    // the GPU copy it (never a CPU write into a READBACK mapping).
    {
        constexpr auto width = 16384u;
        constexpr auto height = 3u;
        luisa::vector<float> texels(size_t{width} * height);
        for (auto i = 0u; i < texels.size(); ++i) {
            texels[i] = static_cast<float>(i) * 0.125f - 11.0f;
        }
        auto image = device.create_image<float>(PixelStorage::FLOAT1, width, height);
        staging_stream << image.copy_from(luisa::span<const float>{
                              texels.data(), texels.size()})
                       << synchronize();
        auto stream = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .download_staging_buffer_size = 64u * 1024u,
            .download_queue_capacity = 4u,
            .download_chunk_size = 4096u,
            .download_ring_slots = 16u});
        expect(static_cast<bool>(stream)) << "a banding download stream is creatable";
        if (stream) {
            auto band_info = stream.query_info();
            expect(band_info.effective_download_chunk_size == 4096u);
            for (auto layout : {DStorageTextureLayout::Tight,
                                DStorageTextureLayout::RowPitchAligned256}) {
                auto expected = expected_float_texture_bytes(
                    texels, width, height, layout);
                expect(expected.size() > 18u * 4096u)
                    << "the row really is split into many bands";
                auto suffix = layout == DStorageTextureLayout::Tight ? "tight" : "aligned";
                auto path = temp_path(
                    luisa::format("lc_dx_multiband_file_{}.bin", suffix));
                auto file = ext->create_dstorage_file(path.string(), expected.size());
                expect(static_cast<bool>(file))
                    << "a multi-band output file is creatable";
                if (file) {
                    DStorageDeviceView source{image, layout, 0u, 0u};
                    auto command = source.copy_to(file.view());
                    stream << std::move(command) << synchronize();
                    auto got = read_host_file(path);
                    expect(got.size() == expected.size());
                    if (got.size() == expected.size()) {
                        auto first_bad = size_t{0u};
                        auto ok = true;
                        for (auto i = 0u; i < got.size(); ++i) {
                            if (got[i] != expected[i]) {
                                ok = false;
                                first_bad = i;
                                break;
                            }
                        }
                        expect(ok)
                            << luisa::format("a {}-layout texture row split into "
                                             "bands must land every band (first "
                                             "mismatching byte {})",
                                             suffix, first_bad);
                    }
                }
                auto owned = ext->allocate_dstorage_host_memory(
                    expected.size(),
                    DStorageHostMemoryOption{
                        .usage = DStorageHostMemoryUsage::Download});
                expect(static_cast<bool>(owned))
                    << "a multi-band sized Download range is allocatable";
                if (owned) {
                    DStorageDeviceView source{image, layout, 0u, 0u};
                    auto command = source.copy_to(owned);
                    stream << std::move(command) << synchronize();
                    auto *got = static_cast<const uint8_t *>(owned.native_handle());
                    expect(got != nullptr &&
                           std::memcmp(got, expected.data(), expected.size()) == 0)
                        << luisa::format("a {}-layout multi-band texture download "
                                         "into an owned readback range must publish "
                                         "every band and zero its padding",
                                         suffix);
                }
            }
            // A block-compressed row that is both wider than a slot and not a
            // multiple of the 4-texel block width: the bands cover whole blocks and
            // the final partial block stays zero.
            constexpr auto bc_width = 4090u;
            constexpr auto bc_height = 66u;
            auto bc_tight_row = dstorage_texture_tight_row_pitch(
                PixelStorage::BC7, bc_width);
            auto bc_rows = dstorage_texture_row_count(PixelStorage::BC7, bc_height);
            luisa::vector<uint8_t> blocks(bc_tight_row * bc_rows);
            for (auto i = 0u; i < blocks.size(); ++i) {
                blocks[i] = static_cast<uint8_t>((i * 77u + 3u) & 0xffu);
            }
            auto bc_image = device.create_image<float>(
                PixelStorage::BC7, bc_width, bc_height);
            staging_stream << bc_image.copy_from(luisa::span<const uint8_t>{
                                  blocks.data(), blocks.size()})
                           << synchronize();
            auto bc_expected = expected_texture_bytes(
                luisa::span<const uint8_t>{blocks.data(), blocks.size()},
                PixelStorage::BC7, bc_width, bc_height,
                DStorageTextureLayout::Tight);
            // The native copy only addresses whole 4-texel blocks: the trailing
            // partial block of every row and the trailing partial block row (66 is
            // not a multiple of 4) are zero in the external layout.
            auto bc_copied_row_bytes = dstorage_texture_tight_row_pitch(
                PixelStorage::BC7, bc_width - bc_width % 4u);
            auto bc_copied_rows = bc_rows;
            if (bc_height % 4u != 0u) { bc_copied_rows = bc_height / 4u; }
            for (auto bc_r = 0u; bc_r < bc_rows; ++bc_r) {
                auto begin = bc_r < bc_copied_rows
                              ? bc_r * bc_tight_row + bc_copied_row_bytes
                              : bc_r * bc_tight_row;
                std::fill(bc_expected.begin() + static_cast<std::ptrdiff_t>(begin),
                      bc_expected.begin() + static_cast<std::ptrdiff_t>(
                              (bc_r + 1u) * bc_tight_row),
                      0u);
            }
            auto bc_path = temp_path("lc_dx_multiband_bc7.bin");
            auto bc_file = ext->create_dstorage_file(bc_path.string(), bc_expected.size());
            expect(static_cast<bool>(bc_file))
                << "a block-compressed multi-band file is creatable";
            if (bc_file) {
                DStorageDeviceView source{bc_image, DStorageTextureLayout::Tight,
                                          0u, 0u};
                auto command = source.copy_to(bc_file.view());
                stream << std::move(command) << synchronize();
                auto got = read_host_file(bc_path);
                expect(got.size() == bc_expected.size());
                if (got.size() == bc_expected.size()) {
                    auto first_bad = size_t{0u};
                    auto ok = true;
                    for (auto i = 0u; i < got.size(); ++i) {
                        if (got[i] != bc_expected[i]) {
                            ok = false;
                            first_bad = i;
                            break;
                        }
                    }
                    expect(ok)
                        << luisa::format("a block-compressed row split into bands "
                                         "must land every whole block and zero the "
                                         "partial ones (first mismatching byte {})",
                                         first_bad);
                }
            }
            auto bc_owned = ext->allocate_dstorage_host_memory(
                bc_expected.size(),
                DStorageHostMemoryOption{.usage = DStorageHostMemoryUsage::Download});
            expect(static_cast<bool>(bc_owned))
                << "a block-compressed multi-band Download range is allocatable";
            if (bc_owned) {
                DStorageDeviceView source{bc_image, DStorageTextureLayout::Tight,
                                          0u, 0u};
                auto command = source.copy_to(bc_owned);
                stream << std::move(command) << synchronize();
                auto *got = static_cast<const uint8_t *>(bc_owned.native_handle());
                expect(got != nullptr &&
                       std::memcmp(got, bc_expected.data(), bc_expected.size()) == 0)
                    << "a block-compressed multi-band download into an owned range "
                       "must publish every whole block and zero every partial one";
            }
        }
    }

    // ---- (r) an owned readback destination destroyed while in flight --------
    // The destination handle is dropped right after the dispatch and a same-sized
    // range is allocated immediately (the driver is likely to hand out the same
    // address).  Both payloads are published through legal GPU routes only: no CPU
    // write into a READBACK mapping anywhere in this row.
    {
        constexpr auto size = size_t{256u} * 1024u;
        auto doomed_pattern = make_pattern(size, 0xdeadbeefu);
        auto reused_pattern = make_pattern(size, 0xfeedfaceu);
        Buffer<float> doomed_source = device.create_buffer<float>(size / sizeof(float));
        Buffer<float> reused_source = device.create_buffer<float>(size / sizeof(float));
        staging_stream << doomed_source.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(doomed_pattern.data()),
                              size / sizeof(float)})
                       << reused_source.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(reused_pattern.data()),
                              size / sizeof(float)})
                       << synchronize();
        auto stream = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .download_staging_buffer_size = 64u * 1024u,
            .download_queue_capacity = 4u,
            .download_chunk_size = 16u * 1024u,
            .download_ring_slots = 4u});
        expect(static_cast<bool>(stream));
        if (stream) {
            auto doomed = ext->allocate_dstorage_host_memory(
                size, DStorageHostMemoryOption{
                          .usage = DStorageHostMemoryUsage::Download});
            expect(static_cast<bool>(doomed))
                << "a doomed Download range is allocatable";
            if (doomed) {
                {
                    DStorageDeviceView source{doomed_source};
                    auto command = source.copy_to(doomed);
                    stream << std::move(command);
                }
                // The handle (and therefore the caller's reference) is gone while
                // the engine's own retain is the only thing keeping the resource
                // alive.
                auto reused = ext->allocate_dstorage_host_memory(
                    size, DStorageHostMemoryOption{
                              .usage = DStorageHostMemoryUsage::Download});
                expect(static_cast<bool>(reused))
                    << "a same-sized Download range is allocatable after the drop";
                stream << synchronize();
                if (reused) {
                    {
                        DStorageDeviceView source{reused_source};
                        auto command = source.copy_to(reused);
                        stream << std::move(command) << synchronize();
                    }
                    auto *got = static_cast<const uint8_t *>(reused.native_handle());
                    expect(got != nullptr &&
                           std::memcmp(got, reused_pattern.data(), size) == 0)
                        << "a reused Download range only ever contains its own bytes "
                           "(the early-destroyed request must not write into a freed "
                           "block)";
                }
            }
        }
    }

    // ---- (s) dispatches whose only command is a host-only stage -------------
    // A zero-length append (CommitGrowth + Flush) and a zero-length
    // `FlushOnCompletion` write need no GPU command list at all.  Dropping them left
    // the append receipt `Reserved` forever and the request counted as pending.
    {
        constexpr auto chunk = size_t{64u} * 1024u;
        auto file_path = temp_path("lc_dx_noop_append.bin");
        auto append_file = ext->create_dstorage_file(file_path.string(), 0u);
        Buffer<float> empty_source_buffer =
            device.create_buffer<float>(chunk / sizeof(float));
        expect(static_cast<bool>(append_file))
            << "a zero-length append file is creatable";
        if (append_file) {
            auto stream = ext->create_dstorage_stream(DStorageStreamOption{
                .type = DStorageStreamType::Download,
                .download_staging_buffer_size = 2u * 4096u,
                .download_queue_capacity = 1u,
                .download_chunk_size = 4096u,
                .download_ring_slots = 2u});
            expect(static_cast<bool>(stream));
            if (stream) {
                auto ring_slots = stream.query_info()
                                      .effective_download_ring_slots;
                DStorageDeviceView empty_source{empty_source_buffer.view(0u, 0u)};
                auto request = append_file.append_from(empty_source);
                auto receipt = request.receipt;
                expect(receipt != nullptr);
                // The one and only command of this dispatch.
                stream << std::move(request.command);
                expect(receipt != nullptr &&
                          poll_until([&] { return receipt->complete(); },
                          std::chrono::milliseconds{5000}))
                    << "a zero-length append as the sole command of a dispatch must "
                       "commit its growth and complete its receipt";
                expect(receipt != nullptr && !receipt->failed());
                expect(stream.query_queue_status().pending_requests == 0u)
                    << "a host-only dispatch retires its request accounting";
                expect(stream.query_queue_status().available_slots == ring_slots)
                    << "a host-only dispatch leaves the ring drained";
                expect(append_file.size_bytes() == 0u)
                    << "a zero-length append does not grow the file";
                // The same for a zero-length fixed write with `FlushOnCompletion`:
                // only the flush stage remains, and it still has to be published.
                auto flush_path = temp_path("lc_dx_noop_flush.bin");
                auto flush_file = ext->create_dstorage_file(flush_path.string(), 0u);
                expect(static_cast<bool>(flush_file));
                if (flush_file) {
                    auto flush_event = device.create_event();
                    ScopedEventRetain flush_retain{flush_event};
                    DStorageDeviceView flush_source{empty_source_buffer.view(0u, 0u)};
                    flush_source.set_flush_on_completion(true);
                    auto command = flush_source.copy_to(flush_file.view());
                    stream << std::move(command) << flush_event.signal();
                    auto value = flush_event.last_fence();
                    expect(poll_until(
                               [&] { return flush_event.is_completed(value); },
                               std::chrono::milliseconds{5000}))
                        << "a zero-length FlushOnCompletion dispatch must publish its "
                           "ordered event";
                    expect(stream.query_queue_status().pending_requests == 0u)
                        << "a zero-length flush dispatch retires its request";
                }
            }
        }
    }

    // ---- (t) a re-entrant submit from a publication callback ----------------
    // The callback runs on the stream's publication coordinator, i.e. *while* the
    // record is finalized.  It submits another download to the same, completely full
    // stream: the slot of the finalized record must already be back (released before
    // the callback), otherwise the submission waits for a credit only this very
    // coordinator could produce.
    {
        constexpr auto payload = size_t{8192u};
        auto pattern = make_pattern(payload, 0x0f1e2d3cu);
        Buffer<float> source = device.create_buffer<float>(payload / sizeof(float));
        staging_stream << source.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(pattern.data()),
                              payload / sizeof(float)})
                       << synchronize();
        auto first_path = temp_path("lc_dx_reentrant_first.bin");
        auto second_path = temp_path("lc_dx_reentrant_second.bin");
        auto first_file = ext->create_dstorage_file(first_path.string(), payload);
        auto second_file = ext->create_dstorage_file(second_path.string(), payload);
        auto stream = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .download_staging_buffer_size = 2u * 4096u,
            .download_queue_capacity = 4u,
            .download_chunk_size = 4096u,
            .download_ring_slots = 2u});
        expect(static_cast<bool>(first_file) && static_cast<bool>(second_file) &&
               static_cast<bool>(stream))
            << "a two-slot re-entrancy setup is creatable";
        if (first_file && second_file && stream) {
            std::atomic_bool submitted{false};
            DStorageDeviceView source_view{source};
            auto first_command = source_view.copy_to(first_file.view());
            auto second_command = source_view.copy_to(second_file.view());
            DStorageCommandList list;
            list << std::move(first_command);
            auto self = stream;
            list.add_callback(
                [&submitted, self, command = std::move(second_command)]() mutable {
                    // Submits to the stream whose ring was completely full when this
                    // record was finalized.
                    self << std::move(command);
                    submitted.store(true, std::memory_order_release);
                });
            stream << list.commit() << synchronize();
            expect(submitted.load(std::memory_order_acquire))
                << "a callback may submit to the full stream it is finalizing";
            expect(bytes_equal(read_host_file(first_path), pattern) &&
                   bytes_equal(read_host_file(second_path), pattern))
                << "both the re-entrant and the original request publish their bytes";
            expect(poll_until(
                   [&] { return stream.query_queue_status().pending_requests == 0u; },
                   std::chrono::milliseconds{5000}))
                << "the re-entrant request retires";
        }
    }

    // ---- (u) a wait recorded before its signal -----------------------------
    // The event has no value yet when the wait is recorded, and the value is later
    // published by a *host* publication (a delayed download stream) and by a *GPU*
    // signal.  Only a single complete mirror timeline makes that work; a value/kind
    // routing table hangs the consumer instead.
    {
        constexpr auto payload = size_t{64u} * 1024u;
        auto pattern = make_pattern(payload, 0x5a6b7c8du);
        Buffer<float> source = device.create_buffer<float>(payload / sizeof(float));
        staging_stream << source.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(pattern.data()),
                              payload / sizeof(float)})
                       << synchronize();
        auto graphics_stream = device.create_stream(StreamTag::GRAPHICS);
        auto wait_pattern = pattern;
        // (i) wait-before-GPU-signal.
        {
            auto path = temp_path("lc_dx_wait_before_gpu.bin");
            auto file = ext->create_dstorage_file(path.string(), payload);
            auto consumer = ext->create_dstorage_stream(DStorageStreamOption{
                .type = DStorageStreamType::Download});
            expect(static_cast<bool>(file) && static_cast<bool>(consumer));
            if (file && consumer) {
                auto timeline = device.create_timeline_event();
                DStorageDeviceView view{source};
                auto command = view.copy_to(file.view());
                // Value 7 does not exist yet anywhere on the timeline: the wait is
                // recorded first, the GPU signal comes later.
                consumer << timeline.wait(7u) << std::move(command);
                graphics_stream << timeline.signal(7u) << synchronize();
                consumer << synchronize();
                expect(bytes_equal(read_host_file(path), wait_pattern))
                    << "a wait recorded before its GPU signal must complete and order "
                       "the copy behind that signal";
                expect(poll_until([&] { return timeline.is_completed(7u); },
                                  std::chrono::milliseconds{5000}))
                    << "the GPU-published value completes";
            }
        }
        // (ii) wait-before-host-signal: the value is published by a *delayed*
        // download stream after its file write, and the consumer must not run before.
        {
            auto path = temp_path("lc_dx_wait_before_host.bin");
            auto file = ext->create_dstorage_file(path.string(), payload);
            auto consumer = ext->create_dstorage_stream(DStorageStreamOption{
                .type = DStorageStreamType::Download});
            auto slow = make_delayed_download_stream(ext, 250u);
            auto gate_path = temp_path("lc_dx_wait_host_producer.bin");
            auto gate_file = ext->create_dstorage_file(gate_path.string(), payload);
            expect(static_cast<bool>(file) && static_cast<bool>(consumer) &&
                   static_cast<bool>(slow) && static_cast<bool>(gate_file));
            if (file && consumer && slow && gate_file) {
                auto timeline = device.create_timeline_event();
                DStorageDeviceView gate_view{source};
                auto gate_command = gate_view.copy_to(gate_file.view());
                slow << std::move(gate_command) << timeline.signal(11u);
                DStorageDeviceView view{source};
                auto command = view.copy_to(file.view());
                // The consumer waits value 11 before it even exists as a publication
                // (the host stage is delayed by 250 ms).
                consumer << timeline.wait(11u) << std::move(command);
                auto premature = poll_until(
                    [&] { return timeline.is_completed(11u); },
                    std::chrono::milliseconds{100});
                expect(!premature)
                    << "the delayed host publication really is still pending";
                consumer << synchronize();
                expect(bytes_equal(read_host_file(gate_path), wait_pattern))
                    << "the host publication landed";
                expect(bytes_equal(read_host_file(path), wait_pattern))
                    << "a wait recorded before its host publication must complete and "
                       "order the copy behind that publication";
            }
        }
        // (iii) GPU value -> host value -> GPU value on one timeline.
        {
            auto path = temp_path("lc_dx_wait_mixed.bin");
            auto file = ext->create_dstorage_file(path.string(), payload);
            auto slow = make_delayed_download_stream(ext, 120u);
            auto consumer = ext->create_dstorage_stream(DStorageStreamOption{
                .type = DStorageStreamType::Download});
            auto host_path = temp_path("lc_dx_wait_mixed_host.bin");
            auto host_file = ext->create_dstorage_file(host_path.string(), payload);
            expect(static_cast<bool>(file) && static_cast<bool>(consumer) &&
                   static_cast<bool>(slow) && static_cast<bool>(host_file));
            if (file && consumer && slow && host_file) {
                auto timeline = device.create_timeline_event();
                // GPU value 1.
                graphics_stream << timeline.signal(1u) << synchronize();
                // Host value 2, delayed by the download stream's host stage.
                DStorageDeviceView host_view{source};
                auto host_command = host_view.copy_to(host_file.view());
                slow << std::move(host_command) << timeline.signal(2u);
                // GPU value 3 may not overtake the pending host value 2, and the
                // consumer waits 3 (a value that did not exist when it was queued).
                graphics_stream << timeline.wait(2u) << timeline.signal(3u);
                DStorageDeviceView view{source};
                auto command = view.copy_to(file.view());
                consumer << timeline.wait(3u) << std::move(command)
                         << synchronize();
                expect(bytes_equal(read_host_file(path), wait_pattern))
                    << "a GPU->host->GPU timeline orders a future wait correctly";
                expect(poll_until([&] { return timeline.is_completed(3u); },
                                  std::chrono::milliseconds{5000}))
                    << "every value of the mixed timeline completes";
            }
        }
    }

// ---- (w) a re-entrant synchronize() from a publication callback ---------
    // The callback runs on the publication coordinator: `synchronize()` must return
    // (waiting for the queue it is draining would dead-lock) and must not clear the
    // live backlog accounting of the record it is finalizing.
    {
        constexpr auto payload = size_t{64u} * 1024u;
        auto pattern = make_pattern(payload, 0x0c0ffee0u);
        Buffer<float> source = device.create_buffer<float>(payload / sizeof(float));
        staging_stream << source.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(pattern.data()),
                              payload / sizeof(float)})
                       << synchronize();
        auto path = temp_path("lc_dx_reentrant_sync.bin");
        auto file = ext->create_dstorage_file(path.string(), payload);
        auto stream = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .download_staging_buffer_size = 4u * 4096u,
            .download_queue_capacity = 2u,
            .download_chunk_size = 4096u,
            .download_ring_slots = 2u});
        expect(static_cast<bool>(file) && static_cast<bool>(stream));
        if (file && stream) {
            std::atomic_bool callback_ran{false};
            DStorageDeviceView view{source};
            auto command = view.copy_to(file.view());
            DStorageCommandList list;
            list << std::move(command);
            auto self = stream;
            list.add_callback([&callback_ran, self]() mutable {
                self.synchronize();
                callback_ran.store(true, std::memory_order_release);
            });
            stream << list.commit() << synchronize();
            expect(callback_ran.load(std::memory_order_acquire))
                << "a re-entrant synchronize() from a publication callback returns";
            expect(stream.query_queue_status().pending_requests == 0u)
                << "a re-entrant synchronize() must not corrupt the backlog counters";
            expect(bytes_equal(read_host_file(path), pattern))
                << "a re-entrant synchronize() must not lose the published bytes";
        }
    }

    // ---- (x) a failed payload is a separate record from the event -----------
    // The reported failure belongs to the write; the event's value is published by
    // its own ordered record, so it completes (a waiter never hangs on a failed
    // submission) and the timeline stays usable afterwards.  A *failed publication of
    // the event itself* is the only case that poisons the timeline, which requires a
    // signal failure or a removed device (see the phase report).
    {
        constexpr auto payload = size_t{64u} * 1024u;
        auto pattern = make_pattern(payload, 0xbadf00d1u);
        Buffer<float> source = device.create_buffer<float>(payload / sizeof(float));
        staging_stream << source.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(pattern.data()),
                              payload / sizeof(float)})
                       << synchronize();
        auto path = temp_path("lc_dx_failed_payload_event.bin");
        auto file = ext->create_dstorage_file(path.string(), payload);
        expect(static_cast<bool>(file));
        auto stream = make_fault_download_stream(ext, "write:1", 4096u, 2u, 2u);
        expect(static_cast<bool>(stream))
            << "a fault-injection stream is creatable for the event rows";
        if (file && stream) {
            std::atomic_uint32_t reports{0u};

                stream.set_error_callback([&reports](const DStorageErrorRecord &record) noexcept {
                    if (record.code == DStorageErrorCode::IoError) {
                        reports.fetch_add(1u, std::memory_order_acq_rel);
                    }
                });
            auto event = device.create_event();
            ScopedEventRetain event_retain{event};
            DStorageDeviceView view{source};
            stream << view.copy_to(file.view()) << event.signal() << synchronize();
            auto first_value = event.last_fence();
            expect(reports.load(std::memory_order_acquire) == 1u)
                << "the payload failure is reported exactly once";
            expect(poll_until([&] { return event.is_completed(first_value); },
                              std::chrono::milliseconds{5000}))
                << "the event value of a failed submission still completes (it is a "
                   "separate record) so no waiter hangs";
            std::atomic_uint32_t late_reports{0u};

                stream.set_error_callback([&late_reports](const DStorageErrorRecord &record) noexcept {
                    if (record.code == DStorageErrorCode::IoError) {
                        late_reports.fetch_add(1u, std::memory_order_acq_rel);
                    }
                });
            stream << event.signal() << synchronize();
            auto second_value = event.last_fence();
            expect(second_value > first_value);
            expect(poll_until([&] { return event.is_completed(second_value); },
                              std::chrono::milliseconds{5000}))
                << "a payload failure must not poison the event timeline: a later "
                   "value still publishes";
            expect(late_reports.load(std::memory_order_acquire) == 0u)
                << "the later publication has no failure of its own";
            stream.set_error_callback(nullptr);
        }
    }
    // ---- (v) sparse tile shapes of every standard format class -------------
    // The planner table has to describe the documented standard shapes; a wrong
    // entry used to abort (`LUISA_ERROR`) on a perfectly legal resource.
    {
        auto expect_tile = [](auto &&resource, uint3 expected,
                              char const *what) noexcept {
            auto ok = static_cast<bool>(resource);
            if (ok) {
                auto tile = resource.tile_size();
                auto tile3 = uint3{tile.x, tile.y, 0u};
                if constexpr (requires { tile.z; }) {
                    tile3.z = tile.z;
                } else {
                    tile3.z = 1u;
                }
                ok = tile3.x == expected.x && tile3.y == expected.y &&
                     tile3.z == expected.z;
                expect(ok) << luisa::format(
                    "the {} sparse tile shape must be ({}, {}, {}), got ({}, {}, {})",
                    what, expected.x, expected.y, expected.z,
                    tile3.x, tile3.y, tile3.z);
            } else {
                expect(ok) << luisa::format("a {} sparse resource is creatable", what);
            }
        };
        expect_tile(device.create_sparse_image<float>(
                        PixelStorage::BYTE1, 1024u, 1024u, 1u),
                    uint3{256u, 256u, 1u}, "8 bpp 2D");
        expect_tile(device.create_sparse_image<float>(
                        PixelStorage::SHORT1, 1024u, 1024u, 1u),
                    uint3{256u, 128u, 1u}, "16 bpp 2D");
        expect_tile(device.create_sparse_image<float>(
                        PixelStorage::FLOAT4, 512u, 512u, 1u),
                    uint3{64u, 64u, 1u}, "128 bpp 2D");
        expect_tile(device.create_sparse_volume<float>(
                        PixelStorage::BYTE1, 256u, 256u, 128u, 1u),
                    uint3{64u, 32u, 32u}, "8 bpp 3D");
        expect_tile(device.create_sparse_volume<float>(
                        PixelStorage::SHORT1, 256u, 256u, 128u, 1u),
                    uint3{32u, 32u, 32u}, "16 bpp 3D");
        expect_tile(device.create_sparse_volume<float>(
                        PixelStorage::FLOAT1, 256u, 256u, 128u, 1u),
                    uint3{32u, 32u, 16u}, "32 bpp 3D");
        expect_tile(device.create_sparse_volume<float>(
                        PixelStorage::FLOAT2, 256u, 256u, 128u, 1u),
                    uint3{32u, 16u, 16u}, "64 bpp 3D");
        expect_tile(device.create_sparse_image<float>(
                        PixelStorage::BC1, 1024u, 512u, 1u),
                    uint3{512u, 256u, 1u}, "BC1 2D (128 x 64 blocks)");
        expect_tile(device.create_sparse_volume<float>(
                        PixelStorage::BC1, 512u, 512u, 64u, 1u),
                    uint3{128u, 64u, 16u}, "BC1 3D (32 x 16 x 16 blocks)");
    }
// ---- (w) one sparse texture mapped from two streams with deliberately
    //          different fence counters, downloaded without a host sync ----------
    // Every `UpdateTileMappings` submission publishes its own `(fence, value)` token.
    // Folding the tokens into "last fence + maximum value" names a value the *other*
    // fence never reaches (an idle stream keeps its low counter), and the download
    // COPY queue then waits that value forever.  The row raises one stream's counter,
    // maps tile 0 through it and tile 1 through a fresh stream, then downloads the
    // two-tile box with no host synchronization at all.
    {
        constexpr auto kExtentX = 256u;
        constexpr auto kExtentY = 128u;
        auto image = device.create_sparse_image<float>(
            PixelStorage::FLOAT1, kExtentX, kExtentY, 1u);
        expect(static_cast<bool>(image))
            << "a two-tile sparse image is creatable";
        auto heap_0 = device.allocate_sparse_texture_heap(64u * 1024u);
        auto heap_1 = device.allocate_sparse_texture_heap(64u * 1024u);
        auto download_stream = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download});
        expect(static_cast<bool>(heap_0) && static_cast<bool>(heap_1) &&
               static_cast<bool>(download_stream))
            << "two one-tile sparse heaps and a download stream are creatable";
        if (image && heap_0 && heap_1 && download_stream) {
            auto tile = image.tile_size();
            auto stride = image.tile_size_bytes();
            auto grid = uint2{(kExtentX + tile.x - 1u) / tile.x,
                              (kExtentY + tile.y - 1u) / tile.y};
            expect(grid.x == 2u && grid.y == 1u)
                << "the row needs a 2x1 tile grid";
            if (grid.x == 2u && grid.y == 1u) {
                // The payload is established with a host-synchronized mapping of the
                // very heap ranges the two streams re-map below, so the reference bytes
                // are exactly what the download has to publish.
                submit_sparse_update(
                    staging_stream,
                    image.map_tile(uint2{0u}, uint2{1u}, 0u, heap_0));
                submit_sparse_update(
                    staging_stream,
                    image.map_tile(uint2{1u, 0u}, uint2{1u}, 0u, heap_1));
                luisa::vector<float> texels(size_t{kExtentX} * kExtentY);
                for (auto i = 0u; i < texels.size(); ++i) {
                    texels[i] = static_cast<float>(i % 977u) * 0.25f - 3.0f;
                }
                staging_stream << image.copy_from(uint2{0u}, grid, 0u, texels.data())
                               << synchronize();
                auto box = DStorageDeviceView::tiles(image, uint2{0u}, grid, 0u);
                luisa::vector<uint8_t> reference(size_t{grid.x} * stride, kPoison);
                {
                    auto command = box.copy_to(reference.data(), reference.size());
                    download_stream << std::move(command) << synchronize();
                }
                auto reference_has_bytes = false;
                for (auto byte : reference) {
                    if (byte != kPoison) {
                        reference_has_bytes = true;
                        break;
                    }
                }
                expect(reference_has_bytes)
                    << "the reference download really published the sparse tile bytes";
                submit_sparse_update(staging_stream,
                                     image.unmap_tile(uint2{0u}, grid, 0u));
                // Two independent streams: `high_stream` is pushed 48 submissions
                // ahead (one command-fence increment per submission), `low_stream`
                // stays at its first submission.  Mapping tile 1 with the *low*
                // stream last is what produced the unreachable `(low_fence, 49)` pair.
                auto high_stream = device.create_stream();
                auto low_stream = device.create_stream();
                auto advance_buffer = device.create_buffer<uint32_t>(16u);
                luisa::vector<uint32_t> advance_host(16u, 0u);
                for (auto i = 0u; i < 48u; ++i) {
                    high_stream << advance_buffer.copy_from(
                        luisa::span<const uint32_t>{advance_host});
                }
                {
                    SparseCommandList list;
                    list << image.map_tile(uint2{0u}, uint2{1u}, 0u, heap_0);
                    high_stream << list.commit();
                }
                {
                    SparseCommandList list;
                    list << image.map_tile(uint2{1u, 0u}, uint2{1u}, 0u, heap_1);
                    low_stream << list.commit();
                }
                // No synchronize() of either mapping stream: the download is recorded
                // while both transactions are still queued.
                luisa::vector<uint8_t> got(size_t{grid.x} * stride, kPoison);
                auto command = box.copy_to(got.data(), got.size());
                auto stream_copy = download_stream;
                auto completed = run_bounded(
                    30000u, [stream_copy, command = std::move(command)]() mutable {
                        stream_copy << std::move(command) << synchronize();
                    });
                expect(completed)
                    << "a sparse download of tiles mapped by two streams with different "
                       "fence counters must complete instead of waiting a value the "
                       "other fence never reaches";
                if (completed) {
                    expect(bytes_equal(got, reference))
                        << "the two-tile sparse box must publish the exact bytes even "
                           "though the last mapping came from the stream with the "
                           "lower fence counter";
                    submit_sparse_update(staging_stream,
                                         image.unmap_tile(uint2{0u}, grid, 0u));
                }
            }
        }
    }

// ---- (x) a duplicate signal of the same timeline value ---------------------
    // `TimelineEvent::signal(v)` used twice on one timeline.  The ordering edge of a
    // publication used to be `min(v, last_recorded)`, i.e. the value itself whenever the
    // same value was published twice: the second publication then waited a mirror value
    // only that very publication could signal.  The predecessor is now
    // `min(v - 1, last_recorded)`, so a duplicate has a real predecessor (or none).
    // A payload failure of a preceding write does *not* poison the timeline (the event
    // value is its own record -- see the existing "a payload failure is a separate
    // record from the event" row), so the duplicate is exercised on a live timeline:
    // with the value-1 edge both the duplicate GPU signal and the duplicate host
    // publication complete; with the self-edge they would hang the queue.
    {
        auto timeline = device.create_timeline_event();
        auto gpu_stream = device.create_stream();
        auto fault_path = temp_path("lc_dx_event_duplicate_value.bin");
        auto fault_file = ext->create_dstorage_file(fault_path.string(), 4096u);
        auto fault_stream = make_fault_download_stream(ext, "write:1");
        auto write_source = device.create_buffer<float>(1024u);
        luisa::vector<float> write_host(1024u, 1.0f);
        staging_stream << write_source.copy_from(luisa::span<const float>{write_host})
                       << synchronize();
        expect(static_cast<bool>(timeline) && static_cast<bool>(gpu_stream) &&
               static_cast<bool>(fault_file) && static_cast<bool>(fault_stream))
            << "a timeline, a GPU stream and a faulting download stream are creatable";
        if (timeline && gpu_stream && fault_file && fault_stream) {
            DStorageDeviceView write_view{write_source};
            // Value 1: a plain GPU signal, published on the mirror.
            gpu_stream << timeline.signal(1u) << synchronize();
            expect(timeline.is_completed(1u))
                << "the GPU value of a live timeline is published";
            // Value 2: a host publication whose write fails.  The payload record fails,
            // but the event value is a separate ordered record, so the timeline keeps
            // working (the documented contract the existing rows pin down).
            auto command = write_view.copy_to(fault_file.view());
            fault_stream << std::move(command) << timeline.signal(2u) << synchronize();
            expect(timeline.is_completed(2u))
                << "an event value is its own record: a failed payload write does not "
                   "swallow the value it was ordered with";
            // The duplicates: value 2 again from the GPU queue and from a second
            // download stream.  Both must retire promptly (never wait themselves).
            auto other_stream = ext->create_dstorage_stream(DStorageStreamOption{
                .type = DStorageStreamType::Download});
            expect(static_cast<bool>(other_stream))
                << "a second download stream is creatable";
            if (other_stream) {
                auto gpu_copy = gpu_stream;
                auto other_copy = other_stream;
                auto timeline_copy = timeline;
                auto completed = run_bounded(
                    20000u, [gpu_copy, other_copy, timeline_copy]() mutable {
                        gpu_copy << timeline_copy.signal(2u) << synchronize();
                        other_copy << timeline_copy.signal(2u) << synchronize();
                    });
                expect(completed)
                    << "a duplicate signal of an already published value must not plan "
                       "a wait of the value it is publishing";
                expect(timeline.is_completed(2u))
                    << "the duplicated value stays published";
                // Waiting the value must complete as well (the mirror already reached
                // it).
                auto timeline_wait = timeline;
                auto waited = run_bounded(10000u, [timeline_wait]() mutable {
                    timeline_wait.synchronize(2u);
                });
                expect(waited) << "synchronize() of the published value returns";
            }
        }
    }

    // ---- (y) a sparse download outliving the destruction of its SparseImage -----
    // The download proof must never dereference the backend wrapper: the frontend may
    // destroy the image right after the dispatch, and the proof (released only after
    // the GPU consumed the copy) would then touch a freed `SparseTexture`.  The native
    // resource is retained by the publication, so the bytes still have to land.
    {
        // Standard D3D12 sparse tile size; the image below asserts it.
        constexpr auto kTileBytes = size_t{64u} * 1024u;
        auto heap = device.allocate_sparse_texture_heap(kTileBytes);
        auto download_stream = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download});
        auto path = temp_path("lc_dx_sparse_proof_lifetime.bin");
        auto file = ext->create_dstorage_file(path.string(), kTileBytes);
        expect(static_cast<bool>(heap) && static_cast<bool>(download_stream) &&
               static_cast<bool>(file))
            << "a one-tile sparse heap, a download stream and a file are creatable";
        luisa::vector<uint8_t> expected(kTileBytes, kPoison);
        if (heap && download_stream && file) {
            {
                auto image = device.create_sparse_image<float>(
                    PixelStorage::FLOAT1, 128u, 128u, 1u);
                expect(static_cast<bool>(image))
                    << "a single-tile sparse image is creatable";
                if (image) {
                    expect(image.tile_size_bytes() == kTileBytes)
                        << "one sparse tile is the standard 64 KiB";
                    auto grid = uint2{1u, 1u};
                    submit_sparse_update(staging_stream,
                                         image.map_tile(uint2{0u}, grid, 0u, heap));
                    luisa::vector<float> texels(128u * 128u);
                    for (auto i = 0u; i < texels.size(); ++i) {
                        texels[i] = static_cast<float>(i) * 0.125f + 1.0f;
                    }
                    staging_stream << image.copy_from(uint2{0u}, grid, 0u, texels.data())
                                   << synchronize();
                    {
                        auto view = DStorageDeviceView::tiles(image, uint2{0u}, grid, 0u);
                        auto command = view.copy_to(expected.data(), expected.size());
                        download_stream << std::move(command) << synchronize();
                    }
                    auto reference_has_bytes = false;
                    for (auto byte : expected) {
                        if (byte != kPoison) {
                            reference_has_bytes = true;
                            break;
                        }
                    }
                    expect(reference_has_bytes)
                        << "the reference download really published the tile bytes";
                    auto view = DStorageDeviceView::tiles(image, uint2{0u}, grid, 0u);
                    auto command = view.copy_to(file.view());
                    // Submitted, *not* synchronized: the image dies below while the
                    // `CopyTiles` stage (and its residency proof) is still pending.
                    download_stream << std::move(command);
                }
            }// <- `image` is destroyed here, before the download completed
            auto stream_copy = download_stream;
            auto completed = run_bounded(30000u, [stream_copy]() mutable {
                stream_copy << synchronize();
            });
            expect(completed)
                << "a sparse download must complete after its frontend image was "
                   "destroyed (the proof retains shared residency state, never the "
                   "wrapper)";
            if (completed) {
                expect(bytes_equal(read_host_file(path), expected))
                    << "the sparse download publishes the exact tile bytes although "
                       "its SparseImage no longer exists";
            }
        }
    }


    // ---- (z) an error handler that re-enters the stream -------------------------
    // The handler runs on the coordinator *after* the failing job dropped its in-flight
    // count: a handler that polls the stream and synchronizes it must neither deadlock
    // nor receive the record twice.
    {
        auto path = temp_path("lc_dx_handler_reentry.bin");
        auto file = ext->create_dstorage_file(path.string(), 64u * 1024u);
        auto stream = make_fault_download_stream(ext, "write:1");
        auto source = device.create_buffer<float>(4096u);
        luisa::vector<float> source_host(4096u, 2.0f);
        staging_stream << source.copy_from(luisa::span<const float>{source_host})
                       << synchronize();
        expect(static_cast<bool>(file) && static_cast<bool>(stream))
            << "a re-entrancy file and a faulting download stream are creatable";
        if (file && stream) {
            std::atomic_uint32_t reports{0u};
            std::atomic_bool polled{false};
            std::atomic_bool resynced{false};

                stream.set_error_callback([&reports, &polled, &resynced, ext,
                         stream](const DStorageErrorRecord &record) mutable noexcept {
                    if (record.code != DStorageErrorCode::IoError) { return; }
                    reports.fetch_add(1u, std::memory_order_acq_rel);
                    // Both calls are legal from a handler and must not wait the
                    // in-flight count of the very job that is reporting.
                    if (stream.poll_last_error().code ==
                        DStorageErrorCode::IoError) {
                        polled.store(true, std::memory_order_release);
                    }
                    stream << synchronize();
                    resynced.store(true, std::memory_order_release);
                });
            DStorageDeviceView source_view{source};
            auto command = source_view.copy_to(file.view());
            auto stream_copy = stream;
            auto completed = run_bounded(
                20000u, [stream_copy, command = std::move(command)]() mutable {
                    stream_copy << std::move(command) << synchronize();
                });
            expect(completed)
                << "an error handler that polls and synchronizes the stream it was "
                   "called for must not deadlock";
            expect(reports.load(std::memory_order_acquire) == 1u)
                << "the failure is reported exactly once (deferred to the coordinator, "
                   "not repeated by it)";
            expect(polled.load(std::memory_order_acquire))
                << "poll_last_error() from inside the handler reports the failure";
            expect(resynced.load(std::memory_order_acquire))
                << "synchronize() from inside the handler really ran";
            expect(stream.poll_last_error().code == DStorageErrorCode::Ok)
                << "the record was delivered once, so nothing is left to poll";
            expect(stream.query_queue_status().pending_requests == 0u)
                << "a failure reported through the deferred path still retires its "
                   "backlog";
            stream.set_error_callback(nullptr);
        }
    }
}
#endif
#if defined(_WIN32)
/// DirectX <-> CUDA timeline-event interoperability (`DxCudaTimelineEvent`).
///
/// A CUDA stream signals the *public* fence of a DirectX timeline event (the event's
/// private completion mirror is a DirectX-backend detail CUDA cannot see), so a DirectX
/// wait of that value has to observe the public fence.  Routing it to the mirror -- what
/// a generic wait of an unrecorded value used to do -- never completes, so the round
/// trip below is bounded: a regression fails the row instead of hanging the suite.
void test_dx_cuda_interop_timeline(Device &device, Context &context,
                                   luisa::string_view requested_backend) noexcept {
    auto backend = requested_backend.empty() ? luisa::string_view{device.backend_name()}
                                             : requested_backend;
    if (backend != "dx") { return; }
    auto *interop = device.extension<DxCudaInterop>();
    expect(interop != nullptr) << "the DirectX backend exposes DxCudaInterop";
    if (interop == nullptr) { return; }
    if (interop->cuda_device_index() < 0) {
        LUISA_INFO("Skipping the DX/CUDA interop rows: no CUDA device shares the adapter "
                   "of the DirectX device.");
        return;
    }
    auto has_cuda_backend = false;
    for (auto &&name : context.installed_backends()) {
        if (name == "cuda") {
            has_cuda_backend = true;
            break;
        }
    }
    if (!has_cuda_backend) {
        LUISA_INFO("Skipping the DX/CUDA interop rows: the CUDA backend is not installed.");
        return;
    }
    auto cuda_device = context.create_device("cuda");
    expect(static_cast<bool>(cuda_device))
        << "a CUDA device is creatable next to the DirectX device";
    if (!cuda_device) { return; }
    auto cu_stream = cuda_device.create_stream();
    // Heap-owned (and leaked on the timeout path): a hung round trip must not leave a
    // detached thread pointing at a destroyed timeline event.
    auto timeline = std::make_unique<DxCudaTimelineEvent>(
        interop->create_timeline_event());
    expect(static_cast<bool>(*timeline))
        << "a DX/CUDA interop timeline event is creatable";
    if (!*timeline) { return; }
    constexpr auto kMarkerValue = 0x5a17c0deu;
    constexpr auto kMarkerWords = 16u;
    auto marker = device.create_buffer<uint32_t>(kMarkerWords);
    luisa::vector<uint32_t> marker_host(kMarkerWords, kMarkerValue);
    luisa::vector<uint32_t> readback(kMarkerWords, 0u);
    auto dx_stream = device.create_stream();
    // The stream events are move-only rvalues, so they are created *inside* the
    // bounded worker from the (heap-owned, leaked on the timeout path) timeline.
    auto *timeline_ptr = timeline.get();
    // (1) DirectX publishes value 1 on the public fence; (2) CUDA waits it and publishes
    // value 2 on the same public fence; (3) DirectX waits value 2 and only then uploads
    // the marker.  No host synchronization participates in the round trip, so the flow
    // only completes when every wait observes the fence the producer really signals.
    auto cu_copy = cu_stream;
    auto dx_copy = dx_stream;
    auto marker_copy = marker;
    auto marker_span = luisa::span<const uint32_t>{marker_host};
    auto completed = run_bounded(
        30000u, [cu_copy, dx_copy, marker_copy, marker_span,
                 timeline_ptr]() mutable {
            dx_copy << timeline_ptr->dx_signal(1u);
            cu_copy << timeline_ptr->cuda_wait(1u);
            cu_copy << timeline_ptr->cuda_signal(2u);
            dx_copy << timeline_ptr->dx_wait(2u)
                    << marker_copy.copy_from(marker_span);
            dx_copy << synchronize();
        });
    expect(completed)
        << "cuda_signal -> dx_wait must complete: a CUDA-signalled value lands on the "
           "public fence and the DirectX wait of it has to observe that fence";
    if (!completed) {
        // The worker is detached inside a stream wait: leaking the event keeps its
        // semaphore (and the timeline it points at) alive for that thread.
        (void)timeline.release();
        return;
    }
    dx_copy << marker.copy_to(luisa::span<uint32_t>{readback}) << synchronize();
    auto marker_ok = true;
    for (auto i = 0u; i < kMarkerWords; ++i) {
        if (readback[i] != marker_host[i]) {
            marker_ok = false;
            break;
        }
    }
    expect(marker_ok)
        << "the DirectX work behind the dx_wait of a CUDA-signalled value really ran";
    // A second wait of the same value has to be a no-op now that the public fence
    // already reached it (never a wait of the mirror, which CUDA does not signal).
    auto explicit_ok = run_bounded(10000u, [dx_copy, timeline_ptr]() mutable {
        dx_copy << timeline_ptr->dx_wait(2u) << synchronize();
    });
    expect(explicit_ok) << "a second dx_wait of the same value completes immediately";
}
#endif

// ---------------------------------------------------------------------------
// Phase 07: performance-phase diagnostics
// ---------------------------------------------------------------------------
// The rows below only *observe* the public by-value report
// (`DStorageStreamInfo::counters_reported` / `schedule` / `timestamp_source` /
// `timestamp_valid_bits` / `counters`) and the two creation-scoped backend controls
// `LUISA_<BACKEND>_DSTORAGE_SCHEDULE` and `_DELAY_US`.  Both controls are sampled
// exactly once, at `create_stream()`, so each row arms the environment for that one
// call and restores the previous state immediately: a leaked setting would silently
// change every later stream of this suite.  No row sleeps in the harness to fake a
// slow stage - the delay rows require the backend's own `delay_injections` /
// `injected_delay_microseconds` counters, i.e. proof that the hook blocked the
// pipeline at the real OS/metadata wait point.

/// Diagnostic environment variable name of one backend
/// (`LUISA_<BACKEND>_DSTORAGE_<suffix>`), i.e. the exact spelling the backends
/// sample at stream creation.
[[nodiscard]] std::string dstorage_diag_env_name(luisa::string_view backend,
                                                 luisa::string_view suffix) noexcept {
    std::string name{"LUISA_"};
    for (auto i = 0u; i < backend.size(); ++i) {
        auto c = backend[i];
        if (c >= 'a' && c <= 'z') { c = static_cast<char>(c - 'a' + 'A'); }
        name.push_back(c);
    }
    name += "_DSTORAGE_";
    name.append(suffix.data(), suffix.size());
    return name;
}

/// True for the backends that implement the phase 07 diagnostic controls.
[[nodiscard]] bool dstorage_diag_env_supported(luisa::string_view backend) noexcept {
    return backend == "cuda" || backend == "vk" || backend == "dx";
}

/// Set one backend diagnostic variable for exactly one stream-creation window and
/// restore the previous state (its value, or its absence) in the destructor.
class ScopedDiagEnv {

private:
    std::string _name;
    std::string _previous;
    bool _had_previous{false};

public:
    ScopedDiagEnv(std::string name, std::string value) noexcept
        : _name{std::move(name)} {
        if (auto *previous = std::getenv(_name.c_str()); previous != nullptr) {
            _had_previous = true;
            _previous = previous;
        }
#if defined(_WIN32)
        _putenv_s(_name.c_str(), value.c_str());
#else
        ::setenv(_name.c_str(), value.c_str(), 1);
#endif
    }
    ScopedDiagEnv(ScopedDiagEnv const &) = delete;
    ScopedDiagEnv &operator=(ScopedDiagEnv const &) = delete;
    ~ScopedDiagEnv() noexcept {
#if defined(_WIN32)
        // An empty value is how `_putenv_s` removes the variable again.
        _putenv_s(_name.c_str(), _had_previous ? _previous.c_str() : "");
#else
        if (_had_previous) {
            ::setenv(_name.c_str(), _previous.c_str(), 1);
        } else {
            ::unsetenv(_name.c_str());
        }
#endif
    }
};

/// True when every byte at or above `guard_offset` still holds `kPoison`, i.e. a
/// download published exactly the requested range of a raw destination.
[[nodiscard]] bool raw_guard_intact(luisa::span<const uint8_t> bytes,
                                    size_t guard_offset) noexcept {
    for (auto i = guard_offset; i < bytes.size(); ++i) {
        if (bytes[i] != kPoison) { return false; }
    }
    return true;
}

/// Phase 07 (1): the counter report of a default download stream.
///
/// A fresh stream has to *say* that it measures (`counters_reported`), report the
/// production pipelined schedule and never claim a GPU timestamp (its completion
/// evidence is a host marker / fence / recorded event, so `timestamp_valid_bits`
/// stays 0, exactly like the plan requires from a path that collects none).  Real,
/// byte-verified traffic then has to advance the command, D2H / GPU-ready,
/// host-retired and OS-write counters, while the reported peaks stay inside the
/// effective geometry (and cover the backend's documented auxiliary staging) and
/// repeated identical rounds allocate nothing new.
void test_download_stream_counters(Device &device, Device *ext,
                                   luisa::string_view backend,
                                   Stream &staging_stream) {
    constexpr auto kSize = size_t{256u} * 1024u;
    constexpr auto kGuard = size_t{512u};
    constexpr auto kRounds = 2u;
    auto stream = ext->create_dstorage_stream(
        DStorageStreamOption{.type = DStorageStreamType::Download});
    expect(static_cast<bool>(stream))
        << "a default download stream is creatable for the counter report";
    if (!stream) { return; }
    auto info = stream.query_info();
    expect(info.counters_reported)
        << "the download engine reports its performance counters";
    expect(info.schedule == DStorageStreamSchedule::Pipelined)
        << "the default diagnostic schedule is the production pipelined one";
    expect(info.timestamp_source != DStorageTimestampSource::NotReported &&
           info.timestamp_source != DStorageTimestampSource::GpuTimestamp)
        << "completion evidence is a host marker / fence / recorded event, never "
           "a GPU timestamp";
    expect(info.timestamp_valid_bits == 0u)
        << "without a GPU timestamp source there are no valid timestamp bits";
    auto const budget = info.effective_download_staging_buffer_size;
    auto const chunk = info.effective_download_chunk_size;
    expect(budget != 0u && chunk != 0u &&
           info.effective_download_ring_slots != 0u)
        << "the reported geometry is real before any peak is compared with it";
    auto const baseline = info.counters;
    expect(baseline.commands == 0u && baseline.d2h_copies == 0u &&
           baseline.d2h_bytes == 0u && baseline.gpu_ready_requests == 0u &&
           baseline.host_retired_requests == 0u && baseline.io_writes == 0u &&
           baseline.bytes_written == 0u && baseline.delay_injections == 0u)
        << "a fresh stream reports zero traffic instead of an estimate";
    auto pattern = make_pattern(kSize, 0x51c0ffe1u);
    Buffer<float> source = device.create_buffer<float>(kSize / sizeof(float));
    staging_stream << source.copy_from(luisa::span<const float>{
                          reinterpret_cast<const float *>(pattern.data()),
                          kSize / sizeof(float)})
                   << synchronize();
    DStorageDeviceView view{source};
    auto path = temp_path("lc_dstorage_download_counters.bin");
    auto file = ext->create_dstorage_file(path.string(), kSize);
    expect(static_cast<bool>(file))
        << "a counter-report file of the requested size is creatable";
    if (!file) { return; }
    // Identical verified rounds: the counters of the second one may only add
    // traffic, never another allocation.
    for (auto round = 0u; round < kRounds; ++round) {
        stream << view.copy_to(file.view()) << synchronize();
        expect(bytes_equal(read_host_file(path), pattern))
            << "every counted round writes the exact file bytes";
    }
    auto const after_file_rounds = stream.query_info().counters;
    // A raw pageable destination (bounded ring + deferred host copy) with a poisoned
    // guard tail the request must never touch.
    auto raw = luisa::vector<uint8_t>(kSize + kGuard, kPoison);
    stream << view.copy_to(raw.data(), kSize) << synchronize();
    expect(bytes_equal(luisa::span<const uint8_t>{raw.data(), kSize}, pattern))
        << "a counted raw download publishes the exact bytes";
    expect(raw_guard_intact(luisa::span<const uint8_t>{raw.data(), raw.size()}, kSize))
        << "a counted raw download never writes past its requested range";
    auto const after = stream.query_info().counters;
    auto const requests = static_cast<uint64_t>(kRounds) + 1u;
    auto const traffic_bytes = static_cast<uint64_t>(kSize) * requests;
    expect(after.commands > baseline.commands)
        << "every submitted download command is counted";
    expect(after.d2h_copies > baseline.d2h_copies)
        << "the staged device-to-host copies are counted";
    expect(after.d2h_bytes >= traffic_bytes)
        << "every staged D2H byte is counted";
    expect(after.gpu_ready_requests > baseline.gpu_ready_requests)
        << "the GPU-ready watermark advances with real readbacks";
    expect(after.gpu_ready_bytes >= traffic_bytes)
        << "the GPU-ready byte watermark covers the submitted requests";
    expect(after.host_retired_requests > baseline.host_retired_requests)
        << "the host-retired watermark advances with real publications";
    expect(after.host_retired_bytes >= traffic_bytes)
        << "the host-retired byte watermark covers the published requests";
    expect(after.io_writes >= static_cast<uint64_t>(kRounds))
        << "each verified file write is one positional OS write";
    expect(after.io_submissions >= after.io_writes);
    expect(after.bytes_written >= static_cast<uint64_t>(kSize) * kRounds)
        << "the written file bytes are counted";
    expect(after.short_writes == baseline.short_writes)
        << "a verified download reports no short write";
    expect(after.delay_injections == baseline.delay_injections)
        << "the normal run never arms the injected-delay hook";
    expect(after.peak_readback_bytes != 0u && after.peak_readback_bytes <= budget)
        << "the readback peak is reported and stays inside the effective budget";
    expect(after.peak_readback_bytes == after_file_rounds.peak_readback_bytes)
        << "the peak is a high-water mark, not a running sum";
    expect(after.allocation_operations == baseline.allocation_operations &&
           after.allocation_operations == after_file_rounds.allocation_operations)
        << "repeated identical rounds allocate nothing new";
    if (backend == "cuda") {
        // The staged writer owns one pinned readback arena; it is the only steady
        // allocation and it has to fit the budget the stream reports.
        expect(after.peak_pinned_bytes != 0u && after.peak_pinned_bytes <= budget)
            << "the pinned readback arena is reported inside the budget";
    } else if (backend == "vk") {
        expect(after.peak_readback_bytes == budget)
            << "the Vulkan readback ring is exactly the reported budget";
        expect(after.peak_pinned_bytes == 0u &&
               after.peak_device_staging_bytes == 0u)
            << "the Vulkan engine owns no additional pinned/device staging";
    } else if (backend == "dx") {
        expect(after.peak_readback_bytes == budget)
            << "the DirectX readback ring is exactly the reported budget";
        expect(after.peak_pinned_bytes >= static_cast<uint64_t>(chunk * 2u))
            << "the auxiliary bounce and zero source are reported as pinned staging";
        expect(after.peak_device_staging_bytes == 0u)
            << "the DirectX engine allocates no device-local staging";
    }
    expect(stream.query_queue_status().pending_requests == 0u)
        << "the counted requests all retired at their final completion";
}

/// Phase 07 (2): the creation-scoped diagnostic schedule.
///
/// `serial` is a *measured* baseline, so a backend asked for it has to report it
/// back and still produce the exact bytes of a multi-chunk transfer: a schedule
/// that deadlocks (or silently runs pipelined) is not a baseline.  The variable is
/// armed only around `create_stream()` and restored immediately afterwards.
void test_download_serial_schedule(Device &device, Device *ext,
                                   luisa::string_view backend,
                                   Stream &staging_stream) {
    constexpr auto kChunk = size_t{64u} * 1024u;
    constexpr auto kSize = kChunk * 3u;
    constexpr auto kGuard = size_t{512u};
    auto const env_name = dstorage_diag_env_name(backend, "SCHEDULE");
    auto const *previous = std::getenv(env_name.c_str());
    auto const had_previous = previous != nullptr;
    auto const saved = had_previous ? std::string{previous} : std::string{};
    auto pattern = make_pattern(kSize, 0x5e71a1u);
    Buffer<float> source = device.create_buffer<float>(kSize / sizeof(float));
    staging_stream << source.copy_from(luisa::span<const float>{
                          reinterpret_cast<const float *>(pattern.data()),
                          kSize / sizeof(float)})
                   << synchronize();
    DStorageDeviceView view{source};
    auto path = temp_path("lc_dstorage_download_serial_schedule.bin");
    auto file = ext->create_dstorage_file(path.string(), kSize);
    expect(static_cast<bool>(file)) << "a serial-schedule file is creatable";
    if (!file) { return; }
    auto raw = std::make_shared<luisa::vector<uint8_t>>(kSize + kGuard, kPoison);
    DStorageStream stream;
    {
        ScopedDiagEnv serial{env_name, std::string{"serial"}};
        stream = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .download_staging_buffer_size = kChunk * 4u,
            .download_queue_capacity = 4u,
            .download_chunk_size = kChunk,
            .download_ring_slots = 4u});
    }
    auto const *restored = std::getenv(env_name.c_str());
    expect(had_previous ? (restored != nullptr && saved == restored)
                        : restored == nullptr)
        << "the creation-scoped schedule variable is restored immediately";
    expect(static_cast<bool>(stream)) << "a serial-schedule stream is creatable";
    if (!stream) { return; }
    auto info = stream.query_info();
    expect(info.counters_reported) << "the serial stream still reports its counters";
    expect(info.schedule == DStorageStreamSchedule::Serial)
        << "the backend reports the serial diagnostic schedule it was created under";
    expect(info.effective_download_chunk_size != 0u &&
           kSize > info.effective_download_chunk_size)
        << "the serial transfer really spans several readback chunks";
    if (backend == "dx") {
        expect(info.effective_download_ring_slots == 1u &&
               info.effective_download_queue_capacity == 1u &&
               info.effective_download_staging_buffer_size == info.effective_download_chunk_size)
            << "the DX serial baseline really forces final host retirement between chunks";
    }
    auto file_command = view.copy_to(file.view());
    auto raw_command = view.copy_to(raw->data(), kSize);
    // A hang is a failure of the row, not of the suite: the transfer runs off the
    // main thread under a bound (the documented `run_bounded` pattern).
    auto completed = run_bounded(
        60000u, [stream_copy = stream, file_command = std::move(file_command),
                 raw_command = std::move(raw_command),
                 backend_copy = std::string{backend}]() mutable {
            // Two separate dispatches (each `<<` commits its own command list), so the
            // serial schedule really has to order two independent submissions.  The
            // second carries a same-stream callback on Vulkan to exercise the
            // publication worker's re-entrant synchronize path as well.
            stream_copy << std::move(file_command);
            if (backend_copy == "vk") {
                DStorageCommandList raw_list;
                raw_list << std::move(raw_command);
                raw_list.add_callback([callback_stream = stream_copy]() mutable {
                    callback_stream << synchronize();
                });
                stream_copy << raw_list.commit();
            } else {
                // This probe is specifically for Vulkan's publication-worker
                // re-entrancy contract; do not turn it into a new CUDA callback
                // requirement unrelated to the download worker.
                stream_copy << std::move(raw_command);
            }
            stream_copy << synchronize();
        });
    expect(completed) << "the serial diagnostic schedule completes a multi-chunk "
                         "transfer without deadlock";
    if (completed) {
        expect(bytes_equal(read_host_file(path), pattern))
            << "the serial schedule publishes the exact multi-chunk file bytes";
        expect(bytes_equal(luisa::span<const uint8_t>{raw->data(), kSize}, pattern))
            << "the serial schedule publishes the exact multi-chunk raw bytes";
        expect(raw_guard_intact(luisa::span<const uint8_t>{raw->data(), raw->size()},
                                kSize))
            << "the serial schedule never writes past the requested raw range";
        expect(stream.query_queue_status().pending_requests == 0u)
            << "the serial transfer retired its backlog";
    }
}

/// Phase 07 (3): the creation-scoped stage-delay hook.
///
/// The plan forbids a harness sleep: the backend has to inject the delay at its
/// real OS-write wait point and *count* it.  The value syntax is backend specific
/// (Vulkan/DirectX append a stage selector after a colon, CUDA uses a second
/// variable), so the row arms exactly the documented spelling of `backend`.
void test_download_delay_injection(Device &device, Device *ext,
                                   luisa::string_view backend,
                                   Stream &staging_stream) {
    constexpr auto kChunk = size_t{64u} * 1024u;
    constexpr auto kSize = kChunk * 3u;
    constexpr auto kDelayUs = uint32_t{1000u};
    auto const delay_env = dstorage_diag_env_name(backend, "DELAY_US");
    auto const stage_env = dstorage_diag_env_name(backend, "DELAY_STAGE");
    auto delay_value = std::string{};
    auto uses_stage_env = false;
    if (backend == "vk") {
        // `<us>:<stage>` (Vulkan stage selector suffix).
        delay_value = std::to_string(kDelayUs) + ":write";
    } else if (backend == "dx") {
        // `<stage>:<us>` (DirectX stage selector prefix).
        delay_value = std::string{"write:"} + std::to_string(kDelayUs);
    } else {
        // CUDA: a plain integer plus `LUISA_CUDA_DSTORAGE_DELAY_STAGE`.
        delay_value = std::to_string(kDelayUs);
        uses_stage_env = true;
    }
    auto const *previous_delay = std::getenv(delay_env.c_str());
    auto const had_delay = previous_delay != nullptr;
    auto const saved_delay = had_delay ? std::string{previous_delay} : std::string{};
    auto const *previous_stage = std::getenv(stage_env.c_str());
    auto const had_stage = previous_stage != nullptr;
    auto const saved_stage = had_stage ? std::string{previous_stage} : std::string{};
    auto pattern = make_pattern(kSize, 0x1d1a7u);
    Buffer<float> source = device.create_buffer<float>(kSize / sizeof(float));
    staging_stream << source.copy_from(luisa::span<const float>{
                          reinterpret_cast<const float *>(pattern.data()),
                          kSize / sizeof(float)})
                   << synchronize();
    DStorageDeviceView view{source};
    auto path = temp_path("lc_dstorage_download_delay_injection.bin");
    auto file = ext->create_dstorage_file(path.string(), kSize);
    expect(static_cast<bool>(file)) << "a delayed-write file is creatable";
    if (!file) { return; }
    DStorageStreamOption const option{
        .type = DStorageStreamType::Download,
        .download_staging_buffer_size = kChunk * 4u,
        .download_queue_capacity = 4u,
        .download_chunk_size = kChunk,
        .download_ring_slots = 4u};
    DStorageStream stream;
    {
        ScopedDiagEnv delay{delay_env, delay_value};
        if (uses_stage_env) {
            ScopedDiagEnv stage{stage_env, std::string{"write"}};
            stream = ext->create_dstorage_stream(option);
        } else {
            stream = ext->create_dstorage_stream(option);
        }
    }
    auto const *restored_delay = std::getenv(delay_env.c_str());
    expect(had_delay ? (restored_delay != nullptr && saved_delay == restored_delay)
                     : restored_delay == nullptr)
        << "the creation-scoped delay variable is restored immediately";
    if (uses_stage_env) {
        auto const *restored_stage = std::getenv(stage_env.c_str());
        expect(had_stage ? (restored_stage != nullptr && saved_stage == restored_stage)
                         : restored_stage == nullptr)
            << "the creation-scoped delay-stage variable is restored immediately";
    }
    expect(static_cast<bool>(stream)) << "a delayed-write stream is creatable";
    if (!stream) { return; }
    auto info = stream.query_info();
    expect(info.counters_reported) << "the delayed stream reports its counters";
    auto const baseline = info.counters;
    expect(info.effective_download_chunk_size != 0u &&
           kSize > info.effective_download_chunk_size)
        << "the delayed request really spans several file stages";
    expect(baseline.delay_injections == 0u)
        << "arming the hook is not an injection";
    stream << view.copy_to(file.view()) << synchronize();
    expect(bytes_equal(read_host_file(path), pattern))
        << "the injected delay still publishes the exact file bytes";
    auto const after = stream.query_info().counters;
    expect(after.delay_injections > baseline.delay_injections)
        << "the injected delay really blocked the backend worker at its documented "
           "metadata/write-completion wait point";
    expect(after.injected_delay_microseconds > 0u)
        << "the injected microseconds are counted, not estimated";
    expect(after.injected_delay_microseconds >=
           after.delay_injections * (kDelayUs / 2u))
        << "every counted injection covers at least half the requested delay";
    expect(after.io_writes > baseline.io_writes)
        << "the delayed request still performs its positional OS writes";
    expect(after.bytes_written >= static_cast<uint64_t>(kSize))
        << "the delayed request still publishes every byte";
    expect(stream.query_queue_status().pending_requests == 0u);
}

#if defined(_WIN32)
/// Phase 07 (4): DirectX same-stream independence of an injected file stage.
///
/// A delayed file stage may only hold back *its own* publication.  The row arms
/// `LUISA_DX_DSTORAGE_DELAY_US` for the stream's creation and submits a growing file
/// write, whose ordered `PrepareCapacity` -> data writes -> `CommitGrowth` jobs are
/// the delayed ones.  Once the injection counter proves that a worker really
/// blocked, a later, independent raw host request is submitted to the *same*
/// multi-slot stream; its GPU-ready observation and final-consumer credit must
/// arrive while the earlier file request is still unpublished (pending queue,
/// unfinished event, no ordered host retirement).  Only the final `synchronize()`
/// publishes both and reads the raw bytes, avoiding a host-side polling race.
void test_dx_download_delay_independence(Device &device, Device *ext,
                                         Stream &staging_stream) {
    constexpr auto kChunk = size_t{4096u};
    constexpr auto kChunks = 3u;
    constexpr auto kSize = kChunk * kChunks;
    constexpr auto kRawSize = kChunk;
    constexpr auto kGuard = size_t{512u};
    constexpr auto kDelayUs = uint32_t{20000u};
    auto const delay_env = dstorage_diag_env_name("dx", "DELAY_US");
    auto pattern = make_pattern(kSize, 0x1ad5c0deu);
    Buffer<float> source = device.create_buffer<float>(kSize / sizeof(float));
    staging_stream << source.copy_from(luisa::span<const float>{
                          reinterpret_cast<const float *>(pattern.data()),
                          kSize / sizeof(float)})
                   << synchronize();
    DStorageDeviceView view{source};
    auto path = temp_path("lc_dx_download_delay_independence.bin");
    // A growing destination: `create_file(path, 0)` makes the append reserve and
    // commit a real growth, whose barrier stages are the ordered (delayed) tail that
    // keeps the publication pending after the last data write.
    auto file = ext->create_dstorage_file(path.string(), 0u);
    expect(static_cast<bool>(file)) << "the delayed growth file is creatable";
    if (!file) { return; }
    auto const *previous_delay = std::getenv(delay_env.c_str());
    auto const had_delay = previous_delay != nullptr;
    auto const saved_delay = had_delay ? std::string{previous_delay} : std::string{};
    DStorageStream stream;
    {
        // No stage selector: every file stage of this stream is delayed, so the
        // ordered prepare/write/commit chain really blocks the pipeline.
        ScopedDiagEnv delay{delay_env, std::to_string(kDelayUs)};
        ScopedDiagEnv stage{dstorage_diag_env_name("dx", "DELAY_STAGE"), "any"};
        stream = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .download_staging_buffer_size = kChunk * 4u,
            .download_queue_capacity = 4u,
            .download_chunk_size = kChunk,
            .download_ring_slots = 4u});
    }
    auto const *restored_delay = std::getenv(delay_env.c_str());
    expect(had_delay ? (restored_delay != nullptr && saved_delay == restored_delay)
                     : restored_delay == nullptr)
        << "the creation-scoped delay variable is restored immediately";
    expect(static_cast<bool>(stream)) << "the independence stream is creatable";
    if (!stream) { return; }
    auto info = stream.query_info();
    expect(info.counters_reported && info.effective_download_ring_slots == 4u)
        << "the row runs on a reported four-slot stream";
    expect(info.counters.delay_injections == 0u);
    auto file_event = device.create_event();
    ScopedEventRetain file_event_retain{file_event};
    auto request = file.append_from(view);
    auto receipt = request.receipt;
    stream << std::move(request.command) << file_event.signal();
    auto const file_value = file_event.last_fence();
    // ---- (a) the injected file stage really blocked, and the file request is still
    // unpublished: the delay counter can only advance once a worker was really held.
    expect(poll_until(
               [&] {
                   return stream.query_info().counters.delay_injections > 0u;
               },
               std::chrono::milliseconds{10000}))
        << "the injected file-stage delay really fired";
    expect(!file_event.is_completed(file_value))
        << "the delayed file publication is still pending after the injection fired";
    expect(stream.query_queue_status().pending_requests != 0u)
        << "the queue still counts the earlier file request";
    expect(receipt != nullptr && !receipt->complete())
        << "the append receipt stays reserved while its growth commit is pending";
    // ---- (b) a later, independent raw request on the *same* multi-slot stream: a
    // raw pageable host destination (ring slot + inline host copy) with a poisoned
    // guard tail the request must never touch.
    auto raw = std::make_shared<luisa::vector<uint8_t>>(kRawSize + kGuard, kPoison);
    DStorageDeviceView raw_view{source.view(0u, kRawSize / sizeof(float))};
    stream << raw_view.copy_to(raw->data(), raw->size());
    auto const expected_raw = luisa::span<const uint8_t>{pattern.data(), kRawSize};
    // Do not read the raw bytes while the coordinator may memcpy into them: that
    // would be a host data race.  A returned ring credit is the backend's proof
    // that the raw request's final consumer finished, while gpu_ready_requests==2
    // proves that the later independent D2H was observed during the file delay.
    expect(poll_until(
               [&] {
                   return stream.query_info().counters.gpu_ready_requests == 2u &&
                          stream.query_queue_status().available_slots >= 1u;
               },
               std::chrono::milliseconds{10000}))
        << "the later raw request completed D2H and returned its final-consumer "
           "credit while the delayed file stage was still in flight";
    auto const pending_info = stream.query_info();
    auto const pending_status = stream.query_queue_status();
    expect(!file_event.is_completed(file_value))
        << "the earlier file publication is still pending";
    expect(pending_status.pending_requests != 0u)
        << "the queue still counts the earlier file request";
    expect(pending_info.counters.gpu_ready_requests == 2u)
        << "both requests' GPU readback was observed, so the raw copy was produced";
    expect(pending_info.counters.host_retired_requests == 0u)
        << "ordered retirement has not published the earlier file request";
    expect(receipt != nullptr && !receipt->complete())
        << "the append receipt is still unpublished while the raw bytes are complete";
    // ---- the final synchronization publishes both requests ----
    stream << synchronize();
    expect(file_event.is_completed(file_value))
        << "the file publication completes once the injected stages really retired";
    expect(receipt != nullptr && receipt->complete())
        << "the append receipt commits after the delayed growth stages";
    expect(bytes_equal(read_host_file(path), pattern))
        << "the delayed growth publishes the exact file bytes";
    expect(bytes_equal(luisa::span<const uint8_t>{raw->data(), kRawSize},
                       expected_raw))
        << "the independent raw destination is byte exact after the final sync";
    expect(raw_guard_intact(luisa::span<const uint8_t>{raw->data(), raw->size()},
                            kRawSize))
        << "the independent raw destination never wrote past its request";
    auto const final_info = stream.query_info();
    expect(final_info.counters.delay_injections >= 3u)
        << "the growth stages (capacity preparation, data writes, commit) each "
           "really blocked a worker";
    expect(final_info.counters.injected_delay_microseconds >=
           final_info.counters.delay_injections * (kDelayUs / 2u))
        << "every counted injection covers at least half the requested delay";
    expect(final_info.counters.host_retired_requests == 2u)
        << "both requests retired exactly once";
    expect(final_info.counters.host_retired_bytes >=
           static_cast<uint64_t>(kSize + kRawSize))
        << "the retired bytes cover both requests";
    auto const final_status = stream.query_queue_status();
    expect(final_status.pending_requests == 0u)
        << "the delayed stream retires its whole backlog";
    expect(final_status.available_slots == 4u)
        << "every ring slot of the delayed stream is returned";
}
#endif

/// CUDA's registered-pinned texture route emits one slot-less retirement entry
/// for the whole texture, while its copies are split into ring-sized windows.
/// Four windows catch accidental use of a window-relative destination without
/// the window base (which leaves the tail stale and overwrites earlier windows).
void test_cuda_multwindow_pinned_texture(Device &device, Device *ext,
                                         Stream &staging_stream) {
    constexpr auto kWidth = 2048u;
    constexpr auto kHeight = 2048u;
    constexpr auto kBytes = size_t{kWidth} * kHeight * 4u;
    constexpr auto kGuard = size_t{512u};
    auto pattern = make_pattern(kBytes, 0x77c0de12u);
    auto image = device.create_image<float>(PixelStorage::BYTE4, kWidth, kHeight);
    staging_stream << image.copy_from(luisa::span<const uint8_t>{pattern})
                   << synchronize();
    auto output = ext->allocate_dstorage_host_memory(
        kBytes + kGuard,
        DStorageHostMemoryOption{.usage = DStorageHostMemoryUsage::Download});
    expect(static_cast<bool>(output)) << "the multi-window pinned output is allocatable";
    if (!output) { return; }
    std::memset(output.data(), kPoison, kBytes + kGuard);
    DStorageStream stream = ext->create_dstorage_stream(DStorageStreamOption{
        .type = DStorageStreamType::Download});
    auto const info = stream.query_info();
    expect(info.effective_download_chunk_size != 0u &&
           kBytes > info.effective_download_chunk_size)
        << "the texture spans several registered-pinned copy windows";
    DStorageDeviceView source{image, DStorageTextureLayout::Tight, 0u, 0u};
    expect(source.required_destination_size_bytes() == kBytes);
    stream << source.copy_to(output) << synchronize();
    expect(std::memcmp(output.data(), pattern.data(), kBytes) == 0)
        << "every registered-pinned texture window lands at its absolute offset";
    expect(raw_guard_intact(
        luisa::span<const uint8_t>{static_cast<const uint8_t *>(output.data()),
                                   kBytes + kGuard}, kBytes))
        << "the multi-window texture leaves the guard tail untouched";
    auto const after = stream.query_info();
    expect(after.counters.gpu_ready_bytes == kBytes &&
           after.counters.d2h_bytes == kBytes)
        << "all four windows contribute their real D2H bytes exactly once";
    expect(after.counters.host_retired_requests == 1u &&
           after.counters.host_retired_bytes == kBytes)
        << "the slot-less registered route retires its one request exactly once";
}

void test_download(Device &device, luisa::string_view requested_backend,
                   bool enable_validation) {

    auto *ext = &device;
    if (ext == nullptr) {
        LUISA_INFO("Skipping direct-storage download test: backend '{}' has no "
                   "direct storage.",
                   device.backend_name());
        return;
    }
    auto caps = ext->query_dstorage_capabilities();

    // ---- 1. capabilities ---------------------------------------------------
    // The test is backend-generic: every row below runs on a backend that really
    // implements the staged download engine (CUDA and Vulkan), and an upload-only
    // backend keeps failing closed instead of being silently skipped.
    if (!caps.supports_download) {
        expect(!caps.supports_zero_copy_host_download)
            << "an upload-only backend must not claim a host download route";
        expect(!caps.supports_external_host_download)
            << "an upload-only backend must not accept raw host destinations";
        expect(!caps.supports_multi_subresource_download);
        LUISA_INFO("Skipping download section: backend '{}' reports no download "
            "engine.",
            device.backend_name());
        return;
    }
    expect(caps.supports_download) << "a download engine is advertised";
    expect(caps.supports_external_host_download) << "raw/pinned destinations are accepted";
    expect(!caps.supports_native_file_upload)
        << "no native file-read engine is claimed";
    expect(!caps.supports_native_file_download)
        << "no native file-write engine is claimed";
    expect(!caps.download_hardware_direct_io) << "staged output is never hardware-direct";
    expect(!caps.upload_hardware_direct_io) << "staged input is never hardware-direct";
    expect(caps.download_staging_buffer_size != 0u) << "the ring budget is reported";
    if (requested_backend == "cuda") {
        expect(caps.supports_zero_copy_host_download) << "pinned destinations are direct D2H";
        expect(caps.supports_multi_subresource_download) << "mip chains are one copy per level";
        expect(!caps.supports_sparse_download) << "CUDA has no sparse download";
        expect(!caps.supports_device_registration) << "no native buffer registration";
    } else if (requested_backend == "dx") {
        // DirectX: a backend-owned readback allocation is written by the copy itself
        // (the zero-copy route), every external/raw range is staged through the ring
        // plus a host copy, and nothing is hardware-direct.
        expect(caps.supports_zero_copy_host_download)
            << "a backend-owned Download range is a real readback target";
        expect(caps.supports_sparse_download)
            << "D3D12 CopyTiles implements sparse downloads";
        expect(!caps.supports_device_registration)
            << "DirectX has no native buffer registration";
        expect(!caps.supports_host_image_copy) << "DX has no host image copy";
        expect(caps.download_device_offset_alignment == 1u)
            << "D3D12 buffer copies address bytes";
        expect(caps.download_file_offset_alignment == 1u)
            << "the Win32 writer is byte-granular";
        expect(caps.download_file_size_alignment == 1u);
        expect(caps.host_memory_alignment == 4096u)
            << "backend-owned host ranges are page aligned";
        expect(caps.supports_multi_subresource_download)
            << "the DX engine reads back textures and mip chains";
        expect(!caps.supports_upload_host_staged_io)
            << "DX has no staged upload ring";
    } else if (requested_backend == "vk") {
        // Vulkan: a backend-owned host allocation (and a successful
        // `VK_EXT_external_memory_host` import) is written by the copy itself.  The
        // route needs the *direct* engine, so the debug escape hatch that forces the
        // COPY-stream engine must be reflected in the capability instead of claiming
        // a zero-copy route the stream cannot take.
        auto const direct_env = std::getenv("LUISA_VK_DSTORAGE_DIRECT");
        auto const direct_enabled =
            direct_env == nullptr || !(direct_env[0] == '0' && direct_env[1] == '\0');
        expect(caps.supports_zero_copy_host_download == direct_enabled)
            << "the zero-copy host claim follows the engine that can honour it";
        expect(!caps.supports_device_registration)
            << "Vulkan has no native buffer registration";
        expect(!caps.supports_host_image_copy)
            << "VK_EXT_host_image_copy is never claimed without an implementation";
        expect(caps.download_device_offset_alignment == 4u)
            << "vkCmdCopyBuffer requires 4-byte multiples";
        // Texture / mip-chain / block-compressed sources are read back through
        // `vkCmdCopyImageToBuffer2` on the internal COPY stream, so the whole shared
        // texture matrix runs on Vulkan too, and sparse-tile downloads use the same
        // engine with the resource's own tile stride.
        expect(caps.supports_multi_subresource_download)
            << "the Vulkan engine reads back textures and mip chains";
        expect(caps.supports_sparse_download)
            << "Vulkan implements packed sparse-tile downloads";
    }

    // A backend that can download a mip chain can download one level, so this is the
    // flag every texture row below is gated on: a backend that reports it false fails
    // such a request closed instead of being probed at dispatch.
    auto const texture_download_supported = caps.supports_multi_subresource_download;

    // ---- 2. stream direction and route ------------------------------------
    auto stream = ext->create_dstorage_stream(DStorageStreamOption{
        .type = DStorageStreamType::Download});
    expect(static_cast<bool>(stream)) << "a download stream must be creatable";
    if (!stream) { return; }
    auto info = stream.query_info();
    expect(info.type == DStorageStreamType::Download) << "the stream reports its direction";
    expect(info.effective_download_ring_slots != 0u) << "ring slots are reported";
    expect(info.effective_download_chunk_size != 0u) << "chunk size is reported";
    expect(info.effective_download_staging_buffer_size != 0u) << "ring budget is reported";
    expect(!info.native_download_stream_registered) << "no native stream registration";
    expect(info.effective_staging_buffer_size == 0u)
        << "a download stream has no upload staging ring";
    expect(!info.native_upload_stream_registered) << "directions register independently";

    auto status0 = stream.query_queue_status();
    expect(status0.pending_requests == 0u) << "a fresh stream has no backlog";
    expect(status0.available_slots == info.effective_download_ring_slots)
        << "available slots report the free ring credits";

    // The upload stream needs the DirectStorage runtime; a download-only run
    // (the runtime DLLs deliberately absent) must still work, so this
    // cross-check is conditional.  `test_dstorage` covers the upload route
    // when the runtime is present.
  DStorageStreamInfo upload_info{};
    auto upload_stream = ext->create_dstorage_stream(DStorageStreamOption{});
    // The runtime is present in the normal run: upload creation is asserted
    // (the DLL-absent proof runs in the dedicated download-only mode below
    // instead of weakening this row).
    expect(static_cast<bool>(upload_stream))
        << "an upload stream is created when the DirectStorage runtime is present";
    if (upload_stream) {
        upload_info = upload_stream.query_info();
        expect(upload_info.type == DStorageStreamType::Upload);
        expect(upload_info.effective_download_ring_slots == 0u)
            << "an upload stream has no download ring";
    } else {
        LUISA_INFO("DirectStorage upload stream unavailable (runtime absent); "
                   "the download-only route continues.");
    }

    // ---- 3. buffer -> raw pageable span -----------------------------------
    constexpr auto kRawSize = size_t{1u} << 20u;// split into several ring chunks
    auto pattern = make_pattern(kRawSize);
    Buffer<float> buffer = device.create_buffer<float>(kRawSize / sizeof(float));
    auto staging_stream = device.create_stream(StreamTag::COPY);
    staging_stream << buffer.copy_from(luisa::span<const float>{
                          reinterpret_cast<const float *>(pattern.data()),
                          kRawSize / sizeof(float)})
                   << synchronize();
    luisa::vector<uint8_t> raw_destination(kRawSize, 0xcd);
    {
        DStorageDeviceView view{buffer};
        auto command = view.copy_to(raw_destination.data(), raw_destination.size());
        stream << std::move(command) << synchronize();
    }
    expect(bytes_equal(raw_destination, pattern))
        << "a raw pageable destination must receive the exact bytes";
    expect(stream.query_queue_status().pending_requests == 0u)
        << "the request retires at its final completion";

    // ---- 4. buffer -> pinned host memory ----------------------------------
    auto pinned = ext->allocate_dstorage_host_memory(
        kRawSize, DStorageHostMemoryOption{.usage = DStorageHostMemoryUsage::Download});
    expect(static_cast<bool>(pinned)) << "a Download-usage host allocation is available";
    if (pinned) {
        {
            DStorageDeviceView view{buffer};
            auto command = view.copy_to(pinned);
            stream << std::move(command) << synchronize();
        }
        auto *bytes = static_cast<const uint8_t *>(pinned.native_handle());
        expect(bytes != nullptr);
        expect(bytes != nullptr && std::memcmp(bytes, pattern.data(), kRawSize) == 0)
            << "a pinned destination is written by the D2H copy itself";
    }

    // ---- 5. fixed file write ----------------------------------------------
    auto fixed_path = temp_path("lc_dstorage_download_fixed.bin");
    // The fixed write copies `buffer`, whose contents are `pattern`.
    constexpr auto kFixedSize = kRawSize;
    {
        auto file = ext->create_dstorage_file(fixed_path.string(), kFixedSize);
        expect(static_cast<bool>(file)) << "create_file must return a writable handle";
        if (file) {
            expect(file.size_bytes() == kFixedSize) << "creation sets the exact size";
            expect(file.is_writable()) << "the created handle is writable";
            auto file_info = ext->query_dstorage_file_info(file);
            expect(file_info.access == DStorageFileAccess::WriteOnly);
            expect(!file_info.hardware_direct_download);
            expect(file_info.selected_download_mode == DStorageFileIOMode::HostStaged)
                << "a writable handle reports the actual staged download route";
            auto view = file.view();
            expect(view.is_writable());
            {
                DStorageDeviceView source{buffer};
                auto command = source.copy_to(view);
                stream << std::move(command) << synchronize();
            }
            expect(file.size_bytes() == kFixedSize)
                << "a fixed write must not change the size";
        }
    }
    auto fixed_bytes = read_host_file(fixed_path);
    expect(fixed_bytes.size() == kRawSize)
        << "the fixed write copied the whole buffer into the created file";
    expect(bytes_equal(fixed_bytes, pattern))
        << "the fixed write must contain the exact source bytes";

    // ---- 6. append and positioned growth ----------------------------------
    auto grow_path = temp_path("lc_dstorage_download_grow.bin");
    constexpr auto kAppendSize = size_t{64u} * 1024u;
    auto append_bytes = make_pattern(kAppendSize, 0x0badc0deu);
    // The append source has to be exactly the append size: a growing write
    // reserves (and writes) the whole device source.
    Buffer<float> append_buffer = device.create_buffer<float>(kAppendSize / sizeof(float));
    staging_stream << append_buffer.copy_from(luisa::span<const float>{
                          reinterpret_cast<const float *>(append_bytes.data()),
                          kAppendSize / sizeof(float)})
                   << synchronize();
    DStorageDeviceView append_source{append_buffer};
    {
        auto file = ext->create_dstorage_file(grow_path.string(), 0u);
        expect(static_cast<bool>(file)) << "a zero-length writable file is valid";
        if (file) {
            expect(file.size_bytes() == 0u);
            expect(file.view().size_bytes() == 0u)
                << "a zero-length view is legal but empty";
            auto request_a = file.append_from(append_source);
            auto receipt_a = request_a.receipt;
            stream << std::move(request_a.command) << synchronize();
            expect(receipt_a->complete()) << "the first append completes";
            expect(receipt_a->offset_bytes() == 0u) << "the first append lands at 0";
            expect(receipt_a->committed_size() == kAppendSize)
                << "the append commits its frontier";
            expect(file.size_bytes() == kAppendSize) << "the shared control block grew";

                auto request_b = file.append_from(append_source);
                auto receipt_b = request_b.receipt;
                stream << std::move(request_b.command) << synchronize();
                expect(receipt_b->offset_bytes() == kAppendSize)
                    << "the second append continues at the frontier";
                expect(file.size_bytes() == 2u * kAppendSize);

                // Poison the physical tail through another handle without telling
                // the backend's size snapshot. Preparing the later growth therefore
                // cannot pass the zero-gap check merely through OS sparse zero fill.
                luisa::vector<uint8_t> physical_tail(3u * kAppendSize, kPoison);
                write_host_file_range(grow_path, 2u * kAppendSize, physical_tail);

                // Positioned growth with a gap: the gap must read as zeros and the
            // frontier must still commit.
            constexpr auto kGapOffset = size_t{4u} * kAppendSize;
            auto request_c = file.copy_from(kGapOffset, append_source);
            expect(request_c != nullptr) << "a positioned grow is manufacturable";
            if (request_c) {
                stream << std::move(request_c) << synchronize();
                expect(file.size_bytes() == kGapOffset + kAppendSize)
                    << "the gap commits the positioned frontier";
            }
        }
    }
    auto grow_bytes = read_host_file(grow_path);
    expect(grow_bytes.size() == 5u * kAppendSize) << "the grown file has the reserved size";
    if (grow_bytes.size() == 5u * kAppendSize) {
        expect(bytes_equal(luisa::span<const uint8_t>{grow_bytes.data(), kAppendSize}, append_bytes))
            << "the first append wrote the exact bytes";
        expect(bytes_equal(luisa::span<const uint8_t>{grow_bytes.data() + kAppendSize, kAppendSize}, append_bytes))
            << "the second append wrote the exact bytes";
        auto gap_ok = true;
        for (auto i = 2u * kAppendSize; i < 4u * kAppendSize; ++i) {
            if (grow_bytes[i] != 0u) {
                gap_ok = false;
                break;
            }
        }
        expect(gap_ok) << "the reserved gap is zero-filled";
        expect(bytes_equal(luisa::span<const uint8_t>{grow_bytes.data() + 4u * kAppendSize, kAppendSize}, append_bytes))
            << "the positioned grow wrote the exact bytes";
    }

    // ---- 6b. configured ring geometry, batching and capacity backpressure ---
    auto small_stream = ext->create_dstorage_stream(DStorageStreamOption{
        .type = DStorageStreamType::Download,
        .download_staging_buffer_size = 256u * 1024u,
        .download_queue_capacity = 8u,
        .download_chunk_size = 64u * 1024u,
        .download_ring_slots = 4u});
    expect(static_cast<bool>(small_stream)) << "a sized download stream is creatable";
    if (small_stream) {
        auto small_info = small_stream.query_info();
        expect(small_info.effective_download_ring_slots == 4u)
            << "download_ring_slots is honoured";
        expect(small_info.effective_download_chunk_size == 64u * 1024u)
            << "download_chunk_size is honoured";
        expect(small_info.effective_download_queue_capacity == 8u)
            << "download_queue_capacity is honoured";
        expect(small_info.effective_download_staging_buffer_size == 256u * 1024u)
            << "download_staging_buffer_size is honoured";
        expect(small_stream.query_queue_status().available_slots == 4u)
            << "free credits equal the ring slots";
        // A 2 MiB source on a 64 KiB ring is split into many chunks and has to
        // pipeline: the host stage of chunk N runs while chunk N+1 is copied.
        constexpr auto kBigSize = size_t{2u} * 1024u * 1024u;
        auto big_pattern = make_pattern(kBigSize, 0xabcdef01u);
        Buffer<float> big_buffer = device.create_buffer<float>(kBigSize / sizeof(float));
        staging_stream << big_buffer.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(big_pattern.data()),
                              kBigSize / sizeof(float)})
                       << synchronize();
        luisa::vector<uint8_t> big_destination(kBigSize, 0xee);
        {
            DStorageDeviceView big_view{big_buffer};
            auto command = big_view.copy_to(big_destination.data(), big_destination.size());
            small_stream << std::move(command) << synchronize();
        }
        expect(bytes_equal(big_destination, big_pattern))
            << "a multi-chunk download keeps the byte order";
        expect(small_stream.query_queue_status().pending_requests == 0u)
            << "all chunks retire";

        // Many queued writes: more than `download_queue_capacity` operations must
        // apply backpressure instead of allocating without bound.
        auto batch_path = temp_path("lc_dstorage_download_batch.bin");
        constexpr auto kEntrySize = size_t{64u} * 1024u;
        constexpr auto kEntries = 12u;
        auto batch_file = ext->create_dstorage_file(batch_path.string(), kEntrySize * kEntries);
        expect(static_cast<bool>(batch_file));
        if (batch_file) {
            DStorageWriteBatchBuilder builder;
            builder.set_flush_on_completion(true);
            auto batch_view = batch_file.view();
            // Twelve descriptors, each one chunk of the append buffer, into
            // disjoint fixed ranges of the created file.
            DStorageDeviceView entry_source{append_buffer};
            for (auto i = 0u; i < kEntries; ++i) {
                auto view = batch_view.subview(i * kEntrySize, kEntrySize);
                builder.add_fixed(entry_source, view);
            }
            auto batch = builder.build();
            expect(batch->size() == kEntries) << "the batch carries every descriptor";
            small_stream << std::move(batch) << synchronize();
            expect(small_stream.query_queue_status().pending_requests == 0u)
                << "every batch entry retired";
        }
        auto batch_bytes = read_host_file(batch_path);
        auto batch_ok = batch_bytes.size() == kEntrySize * kEntries;
        for (auto i = 0u; batch_ok && i < kEntries; ++i) {
            batch_ok = bytes_equal(
                luisa::span<const uint8_t>{batch_bytes.data() + i * kEntrySize, kEntrySize},
                append_bytes);
        }

        if (texture_download_supported) {
        // ---- 6c. a texture larger than one ring chunk on the small ring -----
        // 400 FLOAT1 texels are a 1600-byte tight row, so a 64 KiB chunk ends in
        // the middle of a row: the engine has to split the row itself (and, for
        // the padded layout, keep every 1792-byte row whole).
        constexpr auto kBigTexWidth = 400u;
        constexpr auto kBigTexHeight = 512u;
        luisa::vector<float> big_texels(size_t{kBigTexWidth} * kBigTexHeight);
        for (auto i = 0u; i < big_texels.size(); ++i) {
            big_texels[i] = static_cast<float>(i) * 1.5f - 7.0f;
        }
        Image<float> big_tex = device.create_image<float>(
            PixelStorage::FLOAT1, kBigTexWidth, kBigTexHeight);
        staging_stream << big_tex.copy_from(luisa::span<const float>{
                              big_texels.data(), big_texels.size()})
                       << synchronize();
        for (auto layout : {DStorageTextureLayout::Tight,
                            DStorageTextureLayout::RowPitchAligned256}) {
            auto expected = expected_float_texture_bytes(
                big_texels, kBigTexWidth, kBigTexHeight, layout);
            expect(expected.size() > small_info.effective_download_chunk_size)
                << "the texture has to be larger than one ring chunk";
            luisa::vector<uint8_t> destination(expected.size(), kPoison);
            {
                DStorageDeviceView source{big_tex, layout};
                auto command = source.copy_to(destination.data(), destination.size());
                small_stream << std::move(command) << synchronize();
            }
            expect(bytes_equal(destination, expected))
                << "a texture larger than one ring chunk must keep its rows";
            expect(small_stream.query_queue_status().pending_requests == 0u)
                << "every texture chunk retired";
        }

        }
        // ---- 6d. two multi-chunk appends in one submission -------------------
        auto grow_multi_path = temp_path("lc_dstorage_download_grow_multi.bin");
        constexpr auto kAppendChunk = size_t{256u} * 1024u;
        auto append_first = make_pattern(kAppendChunk, 0x11111111u);
        auto append_second = make_pattern(kAppendChunk, 0x22222222u);
        Buffer<float> append_first_buffer = device.create_buffer<float>(kAppendChunk / sizeof(float));
        Buffer<float> append_second_buffer = device.create_buffer<float>(kAppendChunk / sizeof(float));
        staging_stream << append_first_buffer.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(append_first.data()),
                              kAppendChunk / sizeof(float)})
                       << append_second_buffer.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(append_second.data()),
                              kAppendChunk / sizeof(float)})
                       << synchronize();
        {
            auto file = ext->create_dstorage_file(grow_multi_path.string(), 0u);
            expect(static_cast<bool>(file)) << "a multi-chunk growth file is creatable";
            if (file) {
                DStorageDeviceView first_source{append_first_buffer};
                DStorageDeviceView second_source{append_second_buffer};
                auto request_a = file.append_from(first_source);
                auto request_b = file.append_from(second_source);
                DStorageDeviceView empty_source{append_first_buffer.view(0u, 0u)};
                auto request_empty = file.append_from(empty_source);
                auto receipt_a = request_a.receipt;
                auto receipt_b = request_b.receipt;
                auto receipt_empty = request_empty.receipt;
                expect(receipt_a->pending() && receipt_b->pending() && receipt_empty->pending())
                    << "all append receipts start pending";
                expect(receipt_a->size_bytes() == kAppendChunk);
                // One submission, one synchronize: the second append is encoded
                // while the first one is still in flight, and each of them is
                // split over four 64 KiB ring chunks.
                small_stream << std::move(request_a.command)
                             << std::move(request_b.command)
                             << std::move(request_empty.command) << synchronize();
                expect(receipt_a->complete()) << "the first multi-chunk append completes";
                expect(receipt_b->complete()) << "the second multi-chunk append completes";
                expect(receipt_empty->complete())
                    << "a zero append completes after its ordered predecessors";
                expect(receipt_a->offset_bytes() == 0u) << "the first append starts at 0";
                expect(receipt_b->offset_bytes() == kAppendChunk)
                    << "the second append continues at the frontier";
                expect(receipt_a->committed_size() == kAppendChunk);
                expect(receipt_b->committed_size() == 2u * kAppendChunk);
                expect(receipt_empty->offset_bytes() == 2u * kAppendChunk)
                    << "a zero append uses but does not advance the reservation frontier";
                expect(receipt_empty->committed_size() == 2u * kAppendChunk);
                expect(file.size_bytes() == 2u * kAppendChunk)
                    << "both reservations are committed";
                auto grown_info = ext->query_dstorage_file_info(file);
                expect(grown_info.committed_logical_size == 2u * kAppendChunk)
                    << "the file report exposes the committed watermark";
                expect(grown_info.reserved_size == 2u * kAppendChunk)
                    << "no reservation is left pending after both commits";
                expect(!grown_info.growth_failed)
                    << "a successful append must not poison growth";
            }
        }
        auto grow_multi_bytes = read_host_file(grow_multi_path);
        expect(grow_multi_bytes.size() == 2u * kAppendChunk);
        if (grow_multi_bytes.size() == 2u * kAppendChunk) {
            expect(bytes_equal(luisa::span<const uint8_t>{
                                   grow_multi_bytes.data(), kAppendChunk},
                               append_first))
                << "the first multi-chunk append wrote the exact bytes";
            expect(bytes_equal(luisa::span<const uint8_t>{
                                   grow_multi_bytes.data() + kAppendChunk, kAppendChunk},
                               append_second))
                << "the second multi-chunk append wrote the exact bytes";
        }
    }

    // The texture / mip-chain / block-compressed rows need a texture readback engine; a
    // backend that reports `supports_multi_subresource_download == false` fails such a
    // request closed, so the rows are skipped instead of asserting on a route the
    // backend explicitly does not claim.
    if (!texture_download_supported) {
        LUISA_INFO("Skipping the texture/mip/BC download rows: backend '{}' does not "
                   "report a texture readback engine.",
                   device.backend_name());
    }
    if (texture_download_supported) {
    // ---- 7. texture -> file, tight and pitch-aligned layouts ---------------
    constexpr auto kWidth = 64u;
    constexpr auto kHeight = 32u;
    luisa::vector<float> texels(kWidth * kHeight);
    for (auto i = 0u; i < texels.size(); ++i) {
        texels[i] = static_cast<float>(i) * 0.5f;
    }
    Image<float> image = device.create_image<float>(PixelStorage::FLOAT1, kWidth, kHeight);
    staging_stream << image.copy_from(luisa::span<const float>{texels.data(), texels.size()})
                   << synchronize();
    auto check_texture_layout = [&](DStorageTextureLayout layout, const char *suffix) noexcept {
        auto path = temp_path(luisa::format("lc_dstorage_download_tex_{}.bin", suffix));
        auto expected = expected_float_texture_bytes(texels, kWidth, kHeight, layout);
        auto file = ext->create_dstorage_file(path.string(), expected.size());
        expect(static_cast<bool>(file)) << "a texture output file is creatable";
        if (!file) { return; }
        {
            DStorageDeviceView source{image, layout};
            expect(source.required_destination_size_bytes() == expected.size())
                << "the external layout sizes the request";
            auto command = source.copy_to(file.view());
            stream << std::move(command) << synchronize();
        }
        auto bytes = read_host_file(path);
        expect(bytes_equal(bytes, expected))
            << "the texture download must match the external layout bytes";
        // The file is still open, so it cannot be removed on Windows yet.
        LUISA_INFO("Texture ({}) download wrote {} byte(s) to '{}'.",
                   suffix, bytes.size(), path.string());
    };
    check_texture_layout(DStorageTextureLayout::Tight, "tight");
    check_texture_layout(DStorageTextureLayout::RowPitchAligned256, "aligned256");

    // A mip chain is one request: the levels are packed in ascending order, so
    // `supports_multi_subresource_download` is only claimed if that works.
    constexpr auto kMipWidth = 32u;
    constexpr auto kMipHeight = 16u;
    constexpr auto kMipLevels = 2u;
    luisa::vector<float> mip_texels(kMipWidth * kMipHeight);
    for (auto i = 0u; i < mip_texels.size(); ++i) {
        mip_texels[i] = static_cast<float>(i) * 0.25f;
    }
    Image<float> mip_image = device.create_image<float>(
        PixelStorage::FLOAT1, kMipWidth, kMipHeight, kMipLevels);
    staging_stream << mip_image.copy_from(luisa::span<const float>{mip_texels.data(), mip_texels.size()})
                   << synchronize();
    auto check_mip_chain = [&](DStorageTextureLayout layout, const char *suffix) noexcept {
        // The level-1 contents are not something the upload generated, so the
        // *packing* is verified without assuming them: the two-level request must
        // equal the concatenation of the single-level requests, in ascending
        // order, and the level-0 region must be the base level's external bytes.
        auto write_download = [&](DStorageDeviceView const &source,
                                  luisa::string_view name) noexcept {
            auto path = temp_path(luisa::format("lc_dstorage_download_{}.bin", name));
            auto file = ext->create_dstorage_file(path.string(), source.required_destination_size_bytes());
            expect(static_cast<bool>(file)) << "a mip-chain output file is creatable";
            if (!file) { return luisa::vector<uint8_t>{}; }
            auto command = source.copy_to(file.view());
            stream << std::move(command) << synchronize();
            return read_host_file(path);
        };
        auto whole = DStorageDeviceView::mips(mip_image, 0u, kMipLevels, layout);
        auto level0 = DStorageDeviceView::mips(mip_image, 0u, 1u, layout);
        auto level1 = DStorageDeviceView::mips(mip_image, 1u, 1u, layout);
        auto bytes_whole = write_download(whole, luisa::format("mips_{}_all", suffix));
        auto bytes_l0 = write_download(level0, luisa::format("mips_{}_l0", suffix));
        auto bytes_l1 = write_download(level1, luisa::format("mips_{}_l1", suffix));
        expect(bytes_l0.size() + bytes_l1.size() == bytes_whole.size())
            << "a mip chain is the packed concatenation of its levels";
        expect(bytes_whole.size() >= bytes_l0.size() &&
               std::memcmp(bytes_whole.data(), bytes_l0.data(), bytes_l0.size()) == 0)
            << "the base level comes first";
        expect(bytes_whole.size() >= bytes_l0.size() + bytes_l1.size() &&
               std::memcmp(bytes_whole.data() + bytes_l0.size(), bytes_l1.data(),
                           bytes_l1.size()) == 0)
            << "the levels are packed in ascending order without a gap";
        auto expected_base = expected_float_texture_bytes(
            luisa::span<const float>{mip_texels.data(), kMipWidth * kMipHeight},
            kMipWidth, kMipHeight, layout);
        expect(bytes_equal(bytes_l0, expected_base))
            << "the base level keeps its external layout";
    };
    check_mip_chain(DStorageTextureLayout::Tight, "tight");
    check_mip_chain(DStorageTextureLayout::RowPitchAligned256, "aligned256");

    // ---- 7b. non-256-aligned rows over pre-poisoned destinations -----------
    // 60 FLOAT1 texels are a 240-byte tight row, so `RowPitchAligned256` really
    // pads (256 vs 240) and the external layout ends 245 bytes after the last
    // copied byte.  Every destination is poisoned with 0x5a *before* the
    // download, so padding (and the trailing tail) that the engine does not
    // overwrite fails this check instead of passing on the OS zero-fill of a
    // fresh file.
    constexpr auto kPadWidth = 60u;
    constexpr auto kPadHeight = 33u;
    luisa::vector<float> pad_texels(size_t{kPadWidth} * kPadHeight);
    for (auto i = 0u; i < pad_texels.size(); ++i) {
        pad_texels[i] = static_cast<float>(i) * 0.75f - 3.0f;
    }
    Image<float> pad_image = device.create_image<float>(
        PixelStorage::FLOAT1, kPadWidth, kPadHeight);
    staging_stream << pad_image.copy_from(luisa::span<const float>{
                          pad_texels.data(), pad_texels.size()})
                   << synchronize();
    auto pad_texel_bytes = luisa::span<const uint8_t>{
        reinterpret_cast<const uint8_t *>(pad_texels.data()),
        pad_texels.size() * sizeof(float)};
    auto check_padded_output = [&](DStorageTextureLayout layout, uint32_t custom_row_pitch,
                                   const char *suffix) noexcept {
        auto expected = expected_texture_bytes(
            pad_texel_bytes, PixelStorage::FLOAT1, kPadWidth, kPadHeight,
            layout, 0u, custom_row_pitch, 0u);
        auto poisoned = luisa::vector<uint8_t>(expected.size(), kPoison);
        // (a) file destination
        auto path = temp_path(luisa::format("lc_dstorage_download_pad_{}.bin", suffix));
        auto file = ext->create_dstorage_file(path.string(), expected.size());
        expect(static_cast<bool>(file)) << "a padded texture output file is creatable";
        if (file) {
            // Poison the whole range through a second handle: the file is created
            // zero filled, so only the download itself can produce the zeros the
            // comparison below expects.
            write_host_file(path, luisa::span<const uint8_t>{poisoned});
            DStorageDeviceView source{pad_image, layout, custom_row_pitch, 0u};
            expect(source.required_destination_size_bytes() == expected.size())
                << "the external layout sizes the request";
            auto command = source.copy_to(file.view());
            stream << std::move(command) << synchronize();
        }
        auto bytes = read_host_file(path);
        expect(bytes_equal(bytes, expected))
            << "a file download must zero the whole external layout ("
            << suffix << ")";
        // (b) raw pageable destination
        {
            luisa::vector<uint8_t> raw(poisoned);
            DStorageDeviceView source{pad_image, layout, custom_row_pitch, 0u};
            auto command = source.copy_to(raw.data(), raw.size());
            stream << std::move(command) << synchronize();
            expect(bytes_equal(raw, expected))
                << "a raw download must zero the whole external layout ("
                << suffix << ")";
        }
        // (c) pinned destination (the zeroing must be stream ordered there, not a
        // host memset of caller memory)
        auto pinned_out = ext->allocate_dstorage_host_memory(
            expected.size(), DStorageHostMemoryOption{
                                 .usage = DStorageHostMemoryUsage::Download});
        expect(static_cast<bool>(pinned_out))
            << "a padded pinned output range is allocatable";
        if (pinned_out) {
            // Download memory is a CPU-read-only READBACK mapping on DX. Poison it
            // through a legal GPU copy rather than writing the mapping on the CPU.
            auto poison_buffer = device.create_buffer<float>(poisoned.size() / sizeof(float));
            staging_stream << poison_buffer.copy_from(luisa::span<const float>{
                                  reinterpret_cast<const float *>(poisoned.data()),
                                  poisoned.size() / sizeof(float)})
                           << synchronize();
            DStorageDeviceView poison_source{poison_buffer};
            stream << poison_source.copy_to(pinned_out) << synchronize();
            DStorageDeviceView source{pad_image, layout, custom_row_pitch, 0u};
            auto command = source.copy_to(pinned_out);
            stream << std::move(command) << synchronize();
            auto *got = static_cast<const uint8_t *>(pinned_out.native_handle());
            expect(got != nullptr &&
                   std::memcmp(got, expected.data(), expected.size()) == 0)
                << "a pinned download must zero the whole external layout ("
                << suffix << ")";
        }
    };
    check_padded_output(DStorageTextureLayout::Tight, 0u, "tight");
    check_padded_output(DStorageTextureLayout::RowPitchAligned256, 0u, "aligned256");
    // A caller-specified row pitch (`Custom`) is honoured, with the extra bytes
    // between the rows zeroed as well.
    check_padded_output(DStorageTextureLayout::Custom, 288u, "custom288");

    // ---- 7c. block-compressed output ------------------------------------
    // A BC7 plane has one *source* row per block row: 100x64 texels are 25x16
    // blocks, i.e. 16 rows of 400 bytes (512 for the aligned layout) instead of
    // 64 rows of texels.  Sizing the copy by the texel height would read past the
    // end of the external layout, and a padded layout would leave 112 bytes of
    // every row unzeroed.
    constexpr auto kBcWidth = 100u;
    constexpr auto kBcHeight = 64u;
    auto bc_tight_row = dstorage_texture_tight_row_pitch(PixelStorage::BC7, kBcWidth);
    auto bc_rows = dstorage_texture_row_count(PixelStorage::BC7, kBcHeight);
    expect(bc_rows == kBcHeight / 4u) << "a BC plane has one row per block row";
    expect(bc_tight_row == (kBcWidth / 4u) * 16u)
        << "a BC7 block row is 16 bytes per block";
    luisa::vector<uint8_t> bc_blocks(bc_tight_row * bc_rows);
    for (auto i = 0u; i < bc_blocks.size(); ++i) {
        bc_blocks[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xffu);
    }
    Image<float> bc_image = device.create_image<float>(
        PixelStorage::BC7, kBcWidth, kBcHeight);
    staging_stream << bc_image.copy_from(luisa::span<const uint8_t>{
                          bc_blocks.data(), bc_blocks.size()})
                   << synchronize();
    auto check_block_layout = [&](DStorageTextureLayout layout, const char *suffix) noexcept {
        auto expected = expected_texture_bytes(
            luisa::span<const uint8_t>{bc_blocks.data(), bc_blocks.size()},
            PixelStorage::BC7, kBcWidth, kBcHeight, layout);
        auto path = temp_path(luisa::format("lc_dstorage_download_bc7_{}.bin", suffix));
        auto file = ext->create_dstorage_file(path.string(), expected.size());
        expect(static_cast<bool>(file)) << "a block-compressed output file is creatable";
        if (!file) { return; }
        luisa::vector<uint8_t> poisoned(expected.size(), kPoison);
        write_host_file(path, luisa::span<const uint8_t>{poisoned});
        {
            DStorageDeviceView source{bc_image, layout};
            expect(source.required_destination_size_bytes() == expected.size())
                << "the block-row layout sizes the request";
            auto command = source.copy_to(file.view());
            stream << std::move(command) << synchronize();
        }
        auto bytes = read_host_file(path);
        expect(bytes_equal(bytes, expected))
            << "a block-compressed download must move block rows and zero the row "
               "padding ("
            << suffix << ")";
    };
    check_block_layout(DStorageTextureLayout::Tight, "tight");
    check_block_layout(DStorageTextureLayout::RowPitchAligned256, "aligned256");
    // A block-aligned sub-region (32x32 texels = 8x8 blocks at block (8, 8)) in
    // the tight layout: the copy has to start at block byte 8 * 16 and block row
    // 8.  A region offset that is not block aligned is a fatal contract error in
    // the backend and is therefore not exercised here.
    {
        constexpr auto kRegionBlocks = 8u;
        constexpr auto kRegionBlockOffset = 8u;
        constexpr auto kBlockBytes = 16u;
        luisa::vector<uint8_t> region_expected(
            kRegionBlocks * kBlockBytes * kRegionBlocks);
        for (auto j = 0u; j < kRegionBlocks; ++j) {
            std::memcpy(region_expected.data() + j * kRegionBlocks * kBlockBytes,
                        bc_blocks.data() +
                            (kRegionBlockOffset + j) * bc_tight_row +
                            kRegionBlockOffset * kBlockBytes,
                        kRegionBlocks * kBlockBytes);
        }
        auto path = temp_path("lc_dstorage_download_bc7_region.bin");
        auto file = ext->create_dstorage_file(path.string(), region_expected.size());
        expect(static_cast<bool>(file)) << "a block-region output file is creatable";
        if (file) {
            luisa::vector<uint8_t> poisoned(region_expected.size(), kPoison);
            write_host_file(path, luisa::span<const uint8_t>{poisoned});
            auto region = uint2{kRegionBlocks * 4u, kRegionBlocks * 4u};
            auto region_offset = uint2{kRegionBlockOffset * 4u, kRegionBlockOffset * 4u};
            DStorageDeviceView source{bc_image, region_offset, region, 0u,
                                      DStorageTextureLayout::Tight};
            expect(source.required_destination_size_bytes() == region_expected.size());
            auto command = source.copy_to(file.view());
            stream << std::move(command) << synchronize();
        }
        auto bytes = read_host_file(path);
        expect(bytes_equal(bytes, region_expected))
            << "a block-aligned sub-region must be read from whole block rows";
    }
    // A BC1 row larger than one slot forces a split in external-byte space.
    // The second chunk must convert its byte offset to a *texel* offset, and the
    // non-block-wide mip edge must clamp the final image extent instead of
    // rounding it beyond the subresource.
    {
        constexpr auto kWideBcWidth = 4093u;
        constexpr auto kWideBcHeight = 4u;
        auto const wide_row = dstorage_texture_tight_row_pitch(
            PixelStorage::BC1, kWideBcWidth);
        auto const wide_rows = dstorage_texture_row_count(
            PixelStorage::BC1, kWideBcHeight);
        expect(wide_row == 8192u && wide_rows == 1u)
            << "the BC1 split-row fixture has two 4 KiB chunks";
        luisa::vector<uint8_t> wide_blocks(wide_row * wide_rows);
        for (auto i = 0u; i < wide_blocks.size(); ++i) {
            wide_blocks[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xffu);
        }
        auto wide_image = device.create_image<float>(
            PixelStorage::BC1, kWideBcWidth, kWideBcHeight);
        staging_stream << wide_image.copy_from(luisa::span<const uint8_t>{
                              wide_blocks.data(), wide_blocks.size()})
                       << synchronize();
        auto split_stream = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .download_staging_buffer_size = 8192u,
            .download_chunk_size = 4096u,
            .download_ring_slots = 2u});
        luisa::vector<uint8_t> destination(wide_blocks.size(), kPoison);
        DStorageDeviceView source{wide_image};
        auto command = source.copy_to(destination.data(), destination.size());
        split_stream << std::move(command) << synchronize();
        auto complete_blocks_equal = true;
        constexpr auto bc1_block_bytes = 8u;
        for (auto row = 0u; row < wide_rows; ++row) {
            auto const block_count = wide_row / bc1_block_bytes;
            for (auto block = 0u; block + 1u < block_count; ++block) {
                auto const offset = row * wide_row + block * bc1_block_bytes;
                complete_blocks_equal &=
                    std::memcmp(destination.data() + offset,
                                wide_blocks.data() + offset,
                                bc1_block_bytes) == 0;
            }
        }
        // Texels outside the image in the final partial block have no portable
        // bit-pattern contract.  Every complete block must nevertheless match,
        // including those in the second slot.
        expect(complete_blocks_equal)
            << "a split BC1 row must use texel offsets and preserve every complete block";
    }
    if (requested_backend == "vk" || requested_backend == "dx") {
        // The same clipping rule applies to block rows: 66 texel rows produce
        // 17 external BC7 rows, but the native copy extent must clamp to the 66
        // texels of the mip edge, never round up to 68.
        constexpr auto kEdgeBcHeight = 66u;
        auto const edge_rows = dstorage_texture_row_count(
            PixelStorage::BC7, kEdgeBcHeight);
        luisa::vector<uint8_t> edge_blocks(bc_tight_row * edge_rows);
        for (auto i = 0u; i < edge_blocks.size(); ++i) {
            edge_blocks[i] = static_cast<uint8_t>((i * 29u + 5u) & 0xffu);
        }
        auto edge_image = device.create_image<float>(
            PixelStorage::BC7, kBcWidth, kEdgeBcHeight);
        staging_stream << edge_image.copy_from(luisa::span<const uint8_t>{
                              edge_blocks.data(), edge_blocks.size()})
                       << synchronize();
        luisa::vector<uint8_t> destination(edge_blocks.size(), kPoison);
        DStorageDeviceView source{edge_image, DStorageTextureLayout::Tight};
        auto command = source.copy_to(destination.data(), destination.size());
        stream << std::move(command) << synchronize();
        auto const complete_row_count = kEdgeBcHeight / 4u;
        expect(std::memcmp(destination.data(), edge_blocks.data(),
                           complete_row_count * bc_tight_row) == 0)
            << "a bottom-edge BC7 copy must clamp its block-row image extent";
    }

    // ---- 7d. custom layouts whose pitches are not Vulkan-expressible --------
    // A `Custom` row/slice pitch that is not a 4-byte multiple cannot be described
    // by a `VkBufferImageCopy2::bufferOffset` grid, so the engine has to record one
    // *tight* copy and re-pitch it on the host (the planner contract).  61 R8 texels
    // are a 61-byte tight row and a 61-byte custom row pitch, i.e. neither the row
    // nor the slice start is 4-byte aligned.
    {
        constexpr auto kOddWidth = 61u;
        constexpr auto kOddHeight = 17u;
        constexpr auto kOddDepth = 3u;
        auto odd_tight_row = dstorage_texture_tight_row_pitch(PixelStorage::BYTE1, kOddWidth);
        auto odd_rows = dstorage_texture_row_count(PixelStorage::BYTE1, kOddHeight);
        expect(odd_tight_row % 4u != 0u)
            << "the unaligned row pitch really is not a 4-byte multiple";
        luisa::vector<uint8_t> odd_texels(odd_tight_row * odd_rows);
        for (auto i = 0u; i < odd_texels.size(); ++i) {
            odd_texels[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xffu);
        }
        Image<float> odd_image = device.create_image<float>(
            PixelStorage::BYTE1, kOddWidth, kOddHeight);
        staging_stream << odd_image.copy_from(luisa::span<const uint8_t>{
                              odd_texels.data(), odd_texels.size()})
                       << synchronize();
        // (a) 2D image, custom row pitch equal to the tight (unaligned) row.
        {
            auto expected = expected_texture_bytes(
                luisa::span<const uint8_t>{odd_texels.data(), odd_texels.size()},
                PixelStorage::BYTE1, kOddWidth, kOddHeight,
                DStorageTextureLayout::Custom, 0u, kOddWidth, 0u);
            auto path = temp_path("lc_dstorage_download_odd_row.bin");
            auto file = ext->create_dstorage_file(path.string(), expected.size());
            expect(static_cast<bool>(file))
                << "an unaligned custom output file is creatable";
            if (file) {
                write_host_file(path, luisa::span<const uint8_t>{
                                          luisa::vector<uint8_t>(expected.size(), kPoison)});
                DStorageDeviceView source{odd_image, DStorageTextureLayout::Custom,
                                          kOddWidth, 0u};
                expect(source.required_destination_size_bytes() == expected.size())
                    << "the unaligned custom layout sizes the request";
                auto command = source.copy_to(file.view());
                stream << std::move(command) << synchronize();
                auto bytes = read_host_file(path);
                expect(bytes_equal(bytes, expected))
                    << "a custom row pitch that is not a 4-byte multiple must be "
                       "re-pitched on the host, not rejected";
            }
        }
        // (b) 3D volume with an unaligned slice pitch (`row_pitch * rows + 5`).
        constexpr auto kOddSlicePitch = uint32_t{61u * 17u + 5u};
        luisa::vector<uint8_t> odd_volume_texels(
            size_t{kOddWidth} * kOddHeight * kOddDepth);
        for (auto i = 0u; i < odd_volume_texels.size(); ++i) {
            odd_volume_texels[i] = static_cast<uint8_t>((i * 97u + 3u) & 0xffu);
        }
        Volume<float> odd_volume = device.create_volume<float>(
            PixelStorage::BYTE1, kOddWidth, kOddHeight, kOddDepth);
        staging_stream << odd_volume.copy_from(luisa::span<const uint8_t>{
                              odd_volume_texels.data(), odd_volume_texels.size()})
                       << synchronize();
        {
            auto eff_row = dstorage_texture_effective_row_pitch(
                PixelStorage::BYTE1, kOddWidth, DStorageTextureLayout::Custom, 0u);
            auto eff_slice = dstorage_texture_effective_slice_pitch(
                PixelStorage::BYTE1, uint2{kOddWidth, kOddHeight},
                DStorageTextureLayout::Custom, 0u, kOddSlicePitch);
            auto total = dstorage_texture_source_size(
                PixelStorage::BYTE1, uint3{kOddWidth, kOddHeight, kOddDepth},
                DStorageTextureLayout::Custom, 0u, kOddSlicePitch);
            expect(kOddSlicePitch % 4u != 0u)
                << "the unaligned slice pitch really is not a 4-byte multiple";
            luisa::vector<uint8_t> expected(total, 0u);
            for (auto z = 0u; z < kOddDepth; ++z) {
                for (auto y = 0u; y < odd_rows; ++y) {
                    std::memcpy(expected.data() + z * eff_slice + y * eff_row,
                                odd_volume_texels.data() + (z * odd_rows + y) * odd_tight_row,
                                odd_tight_row);
                }
            }
            luisa::vector<uint8_t> destination(expected.size(), kPoison);
            DStorageDeviceView source{odd_volume, DStorageTextureLayout::Custom,
                                      0u, kOddSlicePitch};
            expect(source.required_destination_size_bytes() == expected.size())
                << "the unaligned custom slice pitch sizes the request";
            auto command = source.copy_to(destination.data(), destination.size());
            stream << std::move(command) << synchronize();
            expect(bytes_equal(destination, expected))
                << "an unaligned custom slice pitch must be re-pitched on the host";
        }

        // ---- 7e. custom slice gap: gap-only chunk windows -------------------
        // `slice_pitch` = 8 KiB with 128 bytes of real data per slice leaves an
        // 8064-byte hole after every slice.  A 4 KiB readback chunk therefore has
        // windows that contain only hole, which must be published as *zeros* and must
        // not emit an image copy at all (a copy there would read the next slice into
        // the wrong slot offset).  The destination is pre-poisoned, so a gap the
        // engine forgets to zero fails the comparison.
        constexpr auto kGapSliceWidth = 8u;
        constexpr auto kGapSliceHeight = 4u;
        constexpr auto kGapSliceDepth = 3u;
        constexpr auto kGapSlicePitch = uint32_t{8192u};
        auto gap_tight_row = dstorage_texture_tight_row_pitch(
            PixelStorage::FLOAT1, kGapSliceWidth);
        auto gap_rows = dstorage_texture_row_count(
            PixelStorage::FLOAT1, kGapSliceHeight);
        luisa::vector<float> gap_volume_texels(
            size_t{kGapSliceWidth} * kGapSliceHeight * kGapSliceDepth);
        for (auto i = 0u; i < gap_volume_texels.size(); ++i) {
            gap_volume_texels[i] = static_cast<float>(i) * 1.25f - 9.0f;
        }
        Volume<float> gap_volume = device.create_volume<float>(
            PixelStorage::FLOAT1, kGapSliceWidth, kGapSliceHeight, kGapSliceDepth);
        staging_stream << gap_volume.copy_from(luisa::span<const float>{
                              gap_volume_texels.data(), gap_volume_texels.size()})
                       << synchronize();
        {
            luisa::vector<uint8_t> gap_expected(
                size_t{kGapSlicePitch} * kGapSliceDepth, 0u);
            for (auto z = 0u; z < kGapSliceDepth; ++z) {
                std::memcpy(gap_expected.data() + z * kGapSlicePitch,
                            gap_volume_texels.data() + z * kGapSliceWidth * kGapSliceHeight,
                            gap_tight_row * gap_rows);
            }
            auto gap_path = temp_path("lc_dstorage_download_slice_gap.bin");
            auto gap_file = ext->create_dstorage_file(gap_path.string(), gap_expected.size());
            expect(static_cast<bool>(gap_file))
                << "a custom-slice-gap output file is creatable";
            // A 4 KiB chunk turns every hole into a window of its own.
            auto gap_stream = ext->create_dstorage_stream(DStorageStreamOption{
                .type = DStorageStreamType::Download,
                .download_staging_buffer_size = 8u * 1024u,
                .download_chunk_size = 4096u,
                .download_ring_slots = 2u});
            expect(static_cast<bool>(gap_stream))
                << "a 4 KiB-chunk download stream is creatable";
            if (gap_file && gap_stream) {
                write_host_file(gap_path, luisa::span<const uint8_t>{
                                              luisa::vector<uint8_t>(
                                                  gap_expected.size(), kPoison)});
                DStorageDeviceView source{gap_volume, DStorageTextureLayout::Custom,
                                          0u, kGapSlicePitch};
                expect(source.required_destination_size_bytes() == gap_expected.size())
                    << "the slice-gap layout sizes the request";
                auto command = source.copy_to(gap_file.view());
                gap_stream << std::move(command) << synchronize();
                auto bytes = read_host_file(gap_path);
                expect(bytes_equal(bytes, gap_expected))
                    << "a custom slice gap must be published as zeros, not as an "
                       "out-of-region copy";
            }
            // The same request into a pre-poisoned raw destination.
            luisa::vector<uint8_t> gap_raw(gap_expected.size(), kPoison);
            {
                DStorageDeviceView source{gap_volume, DStorageTextureLayout::Custom,
                                          0u, kGapSlicePitch};
                auto command = source.copy_to(gap_raw.data(), gap_raw.size());
                stream << std::move(command) << synchronize();
            }
            expect(bytes_equal(gap_raw, gap_expected))
                << "a custom slice gap must be zero over a poisoned raw destination";
        }

        // ---- 7f. block-compressed extents that the copy cannot express ------
        // A 5x5 BC7 region at (0, 0) of a 100x64 mip is accepted by the frontend and
        // the planner, but the native copy (`vkCmdCopyImageToBuffer2` /
        // `CopyTextureRegion`) requires the extent to be a multiple of the block
        // size unless it reaches the mip edge on that axis.
        if (requested_backend == "vk" || requested_backend == "dx") {
            std::atomic_bool reported{false};
            std::atomic<uint32_t> code{0xffffffffu};

                stream.set_error_callback([&](const DStorageErrorRecord &record) noexcept {
                    reported.store(true, std::memory_order_release);
                    code.store(static_cast<uint32_t>(record.code),
                               std::memory_order_release);
                });
            constexpr auto kSubBlockWidth = 5u;
            auto sub_row = dstorage_texture_tight_row_pitch(PixelStorage::BC7, kSubBlockWidth);
            auto sub_rows = dstorage_texture_row_count(PixelStorage::BC7, kSubBlockWidth);
            luisa::vector<uint8_t> sub_destination(sub_row * sub_rows, kPoison);
            {
                DStorageDeviceView source{bc_image, uint2{0u, 0u},
                                          uint2{kSubBlockWidth, kSubBlockWidth}, 0u,
                                          DStorageTextureLayout::Tight};
                auto command = source.copy_to(sub_destination.data(),
                                              sub_destination.size());
                stream << std::move(command) << synchronize();
            }
            expect(reported.load(std::memory_order_acquire))
                << "a sub-block region of a block-compressed texture is rejected";
            expect(code.load(std::memory_order_acquire) ==
                   static_cast<uint32_t>(DStorageErrorCode::Unsupported))
                << "a sub-block region is an Unsupported request error";
            auto all_poison = true;
            for (auto byte : sub_destination) {
                if (byte != kPoison) {
                    all_poison = false;
                    break;
                }
            }
            expect(all_poison)
                << "a rejected block-compressed region must not write anything";
            stream.set_error_callback(nullptr);
        }
    }
    }

// ---- 7g. sparse-tile downloads ----------------------------------------
    // The packed output is the resource's own tile layout: tile `ordinal` at
    // `ordinal * tile_size_bytes`, x fastest and then y/z, with the tight footprint
    // first and every remaining byte up to the stride zero.  The reference is the
    // frontend's own tile readback (`SparseImage::copy_to`), i.e. a trusted
    // image-to-buffer copy of the very same tiles.
    if (caps.supports_sparse_download) {
        // Downloads one tile box into the packed layout and compares every tile
        // against the frontend readback of that tile.  Returns nothing; every step
        // asserts.
        auto check_sparse_image_2d = [&](SparseImage<float> &image, uint32_t level,
                                         uint2 mip_extent,
                                         luisa::span<const float> texels) noexcept {
            auto tile = image.tile_size();
            auto stride = image.tile_size_bytes();
            auto grid = uint2{(mip_extent.x + tile.x - 1u) / tile.x,
                              (mip_extent.y + tile.y - 1u) / tile.y};
            expect(stride != 0u) << "the resource reports its native tile size";
            auto heap = device.allocate_sparse_texture_heap(
                stride * size_t{grid.x} * grid.y);
            expect(static_cast<bool>(heap)) << "a sparse heap is allocatable";
            if (!heap) { return; }
            submit_sparse_update(staging_stream, image.map_tile(uint2{0u, 0u}, grid, level, heap));
            staging_stream << image.copy_from(uint2{0u, 0u}, grid, level, texels.data())
                           << synchronize();
            auto view = DStorageDeviceView::tiles(image, uint2{0u, 0u}, grid, level);
            auto const &layout = view.sparse_layout();
            expect(view.is_sparse_tiles()) << "the view is a sparse tile box";
            expect(layout.tile_size_bytes == stride)
                << "sparse_layout().tile_size_bytes is the resource's tile size";
            expect(luisa::all(layout.tile_shape == make_uint3(tile, 1u)))
                << "sparse_layout().tile_shape is the resource's tile shape";
            auto required = size_t{grid.x} * grid.y * stride;
            expect(view.required_destination_size_bytes() == required)
                << "the packed output is tile_count * native tile size";
            luisa::vector<uint8_t> packed(required, kPoison);
            {
                auto command = view.copy_to(packed.data(), packed.size());
                stream << std::move(command) << synchronize();
            }
            luisa::vector<uint8_t> reference(size_t{mip_extent.x} * mip_extent.y *
                                             sizeof(float));
            staging_stream << image.copy_to(uint2{0u, 0u}, grid, level, reference.data())
                           << synchronize();
            auto tight_row = dstorage_texture_tight_row_pitch(
                PixelStorage::FLOAT1, mip_extent.x);
            // The consumer below decodes the packed output from
            // `DStorageSparseTileLayout` *only* (`tile_shape` + `tile_size_bytes`): every
            // tile is stored at its full native tile-shape pitch, and every texel outside
            // the clipped extent - the row remainder, the rest of the tile rows and the
            // whole tail up to the stride - is zero.  It deliberately knows nothing about
            // the clipped-extent packing the backend used before.
            auto const unit = sizeof(float);
            auto const native_row = size_t{layout.tile_shape.x} * unit;
            auto const native_slice = size_t{layout.tile_shape.y} * native_row;
            auto tiles_ok = true;
            auto padding_ok = true;
            for (auto ty = 0u; ty < grid.y; ++ty) {
                for (auto tx = 0u; tx < grid.x; ++tx) {
                    auto ordinal = size_t{ty} * grid.x + tx;
                    auto ox = tx * tile.x;
                    auto oy = ty * tile.y;
                    auto w = std::min(tile.x, mip_extent.x - ox);
                    auto h = std::min(tile.y, mip_extent.y - oy);
                    auto *out = packed.data() + ordinal * layout.tile_size_bytes;
                    for (auto row = 0u; row < h; ++row) {
                        auto *want = reference.data() +
                                     (size_t{oy + row} * tight_row +
                                      size_t{ox} * unit);
                        if (std::memcmp(out + size_t{row} * native_row, want,
                                        size_t{w} * unit) != 0) {
                            tiles_ok = false;
                        }
                    }
                    // Row `row` is filled up to `w` texels; every byte after that (and
                    // every row past the clipped height) must have stayed zero.
                    for (auto row = 0u; row < layout.tile_shape.y; ++row) {
                        auto const filled = row < h ? size_t{w} * unit : size_t{0u};
                        auto const *row_bytes = out + size_t{row} * native_row;
                        for (auto i = filled; i < native_row; ++i) {
                            if (row_bytes[i] != 0u) {
                                padding_ok = false;
                                break;
                            }
                        }
                    }
                    for (auto i = std::min(stride, native_slice); i < stride; ++i) {
                        if (out[i] != 0u) {
                            padding_ok = false;
                            break;
                        }
                    }
                }
            }
            expect(tiles_ok)
                << "every sparse tile holds its own texels at the native tile pitch";
            expect(padding_ok)
                << "every byte outside the clipped extent up to the stride is zero";
            // An unmapped tile in the box is rejected, never read.
            std::atomic_bool unmapped_reported{false};
            std::atomic<uint32_t> unmapped_code{0xffffffffu};
            stream.set_error_callback([&](const DStorageErrorRecord &record) noexcept {
                                        unmapped_reported.store(true, std::memory_order_release);
                                        unmapped_code.store(static_cast<uint32_t>(record.code),
                                                            std::memory_order_release);
                                    });
            auto top_row_unmapped = false;
            if (grid.y > 1u) {
                top_row_unmapped = true;
                auto top = uint2{0u, grid.y - 1u};
                submit_sparse_update(staging_stream, image.unmap_tile(top, uint2{grid.x, 1u}, level));
                luisa::vector<uint8_t> rejected(required, kPoison);
                {
                    auto command = view.copy_to(rejected.data(), rejected.size());
                    stream << std::move(command) << synchronize();
                }
                expect(unmapped_reported.load(std::memory_order_acquire))
                    << "a sparse tile box with an unmapped tile is reported";
                expect(unmapped_code.load(std::memory_order_acquire) ==
                       static_cast<uint32_t>(DStorageErrorCode::Unsupported))
                    << "an unproven residency is an Unsupported request error";
                auto untouched = true;
                for (auto byte : rejected) {
                    if (byte != kPoison) {
                        untouched = false;
                        break;
                    }
                }
                expect(untouched)
                    << "a rejected sparse request must not publish any bytes";
                stream.set_error_callback(nullptr);
            }
            // The handler must be cleared on *every* path: a callback left installed keeps
            // capturing this row's (dead) locals, and the next report of the shared stream --
            // a cancelled request, for example -- would invoke a dangling callable.
            stream.set_error_callback(nullptr);
            // Release exactly the tiles that are still resident: a heap can only back
            // one live range, so the row above is not remapped just to unmap it again.
            submit_sparse_update(
                staging_stream,
                image.unmap_tile(uint2{0u, 0u},
                                 top_row_unmapped ? uint2{grid.x, grid.y - 1u} : grid,
                                 level));
        };
        // (a) 2D, edge tiles clipped at the mip edge (200x136 with a 64x64 tile grid).
        {
            auto image = device.create_sparse_image<float>(
                PixelStorage::FLOAT1, 200u, 136u, 1u);
            expect(static_cast<bool>(image))
                << "a sparse download test resource is creatable";
            if (image) {
                luisa::vector<float> texels(size_t{200u} * 136u);
                for (auto i = 0u; i < texels.size(); ++i) {
                    texels[i] = static_cast<float>(i) * 0.5f - 4.0f;
                }
                check_sparse_image_2d(image, 0u, uint2{200u, 136u},
                                      luisa::span<const float>{texels});
            }
        }
        // (b) a nonzero mip level.  512x512 with two levels keeps level 1 (256x256)
        // tile-resident: a level smaller than one tile is a mip *tail*, which the tile
        // API cannot represent and which the resource creation rejects.
        {
            auto image = device.create_sparse_image<float>(
                PixelStorage::FLOAT1, 512u, 512u, 2u);
            expect(static_cast<bool>(image))
                << "a multi-level sparse image is creatable";
            if (image) {
                luisa::vector<float> texels(size_t{256u} * 256u);
                for (auto i = 0u; i < texels.size(); ++i) {
                    texels[i] = static_cast<float>(i) * -0.5f + 2.0f;
                }
                check_sparse_image_2d(image, 1u, uint2{256u, 256u},
                                      luisa::span<const float>{texels});
            }
        }
        // (c) a 3D sparse volume: x/y/z-fastest tile order, z-fastest innermost.
        {
            auto volume = device.create_sparse_volume<float>(
                PixelStorage::FLOAT1, 128u, 128u, 16u, 1u);
            expect(static_cast<bool>(volume)) << "a sparse test volume is creatable";
            if (volume) {
                auto tile = volume.tile_size();
                auto stride = volume.tile_size_bytes();
                auto grid = uint3{(128u + tile.x - 1u) / tile.x,
                                  (128u + tile.y - 1u) / tile.y,
                                  (16u + tile.z - 1u) / tile.z};
                auto tiles = size_t{grid.x} * grid.y * grid.z;
                auto heap = device.allocate_sparse_texture_heap(stride * tiles);
                expect(static_cast<bool>(heap))
                    << "a sparse volume heap is allocatable";
                if (heap) {
                    submit_sparse_update(staging_stream, volume.map_tile(uint3{0u}, grid, 0u, heap));
                    luisa::vector<float> texels(size_t{128u} * 128u * 16u);
                    for (auto i = 0u; i < texels.size(); ++i) {
                        texels[i] = static_cast<float>(i) * 0.25f + 1.0f;
                    }
                    staging_stream << volume.copy_from(uint3{0u}, grid, 0u, texels.data())
                                   << synchronize();
                    auto view = DStorageDeviceView::tiles(volume, uint3{0u}, grid, 0u);
                    expect(view.sparse_layout().tile_size_bytes == stride)
                        << "the volume's native tile size drives the layout";
                    auto required = tiles * stride;
                    expect(view.required_destination_size_bytes() == required);
                    luisa::vector<uint8_t> packed(required, kPoison);
                    {
                        auto command = view.copy_to(packed.data(), packed.size());
                        stream << std::move(command) << synchronize();
                    }
                    luisa::vector<uint8_t> reference(texels.size() * sizeof(float));
                    staging_stream << volume.copy_to(uint3{0u}, grid, 0u, reference.data())
                                   << synchronize();
                    expect(std::memcmp(reference.data(), texels.data(),
                                       texels.size() * sizeof(float)) == 0)
                        << "the sparse volume upload/readback round trip is exact";
                    auto ok = true;
                    auto padding_ok = true;
                    auto tight_row = dstorage_texture_tight_row_pitch(
                        PixelStorage::FLOAT1, 128u);
                    // Native-pitch decode (see the 2D check above): rows are stored at
                    // the full tile width, slices of a tile at the full tile height.
                    auto const &volume_layout = view.sparse_layout();
                    auto const volume_unit = sizeof(float);
                    auto const native_row = size_t{volume_layout.tile_shape.x} * volume_unit;
                    auto const native_slice = size_t{volume_layout.tile_shape.y} * native_row;
                    for (size_t ordinal = 0; ordinal < tiles; ++ordinal) {
                        auto z = ordinal / (size_t{grid.x} * grid.y);
                        auto rem = ordinal % (size_t{grid.x} * grid.y);
                        auto y = rem / grid.x;
                        auto x = rem % grid.x;
                        auto ox = x * tile.x;
                        auto oy = y * tile.y;
                        auto oz = z * tile.z;
auto w = std::min<uint32_t>(tile.x, 128u - static_cast<uint32_t>(ox));
            auto h = std::min<uint32_t>(tile.y, 128u - static_cast<uint32_t>(oy));
            auto d = std::min<uint32_t>(tile.z, 16u - static_cast<uint32_t>(oz));
                        auto *out = packed.data() + ordinal * volume_layout.tile_size_bytes;
                        for (auto slice = 0u; slice < d; ++slice) {
                            for (auto row = 0u; row < h; ++row) {
                                auto *want = reference.data() +
                                             (((size_t{oz + slice} * 128u) + oy + row) *
                                                  tight_row + size_t{ox} * sizeof(float));
                                auto const off = size_t{slice} * native_slice +
                                                 size_t{row} * native_row;
                                if (std::memcmp(out + off, want,
                                                size_t{w} * sizeof(float)) != 0) {
                                    ok = false;
                                }
                            }
                        }
                        // Everything outside the clipped extent stays zero: the row
                        // remainder, the rest of the tile rows, the slices past the
                        // clipped depth and the tail up to the stride.  A 3D tile covers
                        // `tile_shape.z` slices, each `tile_shape.y` rows at the native
                        // row pitch.
                        for (auto slice = 0u; slice < volume_layout.tile_shape.z; ++slice) {
                            for (auto row = 0u; row < volume_layout.tile_shape.y; ++row) {
                                auto const filled = (slice < d && row < h)
                                                        ? size_t{w} * volume_unit
                                                        : size_t{0u};
                                auto const *row_bytes = out + size_t{slice} * native_slice +
                                                        size_t{row} * native_row;
                                for (auto i = filled; i < native_row; ++i) {
                                    if (row_bytes[i] != 0u) {
                                        padding_ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                        for (auto i = std::min(stride, size_t{volume_layout.tile_shape.z} *
                                                          native_slice);
                             i < stride; ++i) {
                            if (out[i] != 0u) {
                                padding_ok = false;
                                break;
                            }
                        }
                    }
                    if (!ok) {
                        LUISA_INFO("3D sparse mismatch: tile={} grid={} stride={} tiles={}",
                                   tile, grid, stride, tiles);
                    }
                    expect(ok) << "a 3D sparse tile box is packed x/y/z-fastest";
                    expect(padding_ok)
                        << "a 3D sparse tile's padding up to the stride is zero";
                    submit_sparse_update(staging_stream, volume.unmap_tile(uint3{0u}, grid, 0u));
                }
            }
        }
    } else {
        // A backend that does not advertise sparse downloads must reject a
        // sparse-tile request instead of producing bytes.
        expect(requested_backend != "vk")
            << "the Vulkan backend implements sparse-tile downloads";
    }

    // ---- 8. payload-before-event ordering ---------------------------------
    auto event_path = temp_path("lc_dstorage_download_event.bin");
    {
        auto file = ext->create_dstorage_file(event_path.string(), kRawSize);
        expect(static_cast<bool>(file));
        if (file) {
            auto event = device.create_event();
            DStorageDeviceView source{buffer};
            auto command = source.copy_to(file.view());
            // The event may only be signalled after the host stage published the
            // bytes, so waiting on it is a complete completion proof.
            stream << std::move(command) << event.signal();
            event.synchronize();
            auto bytes = read_host_file(event_path);
            expect(bytes_equal(bytes, pattern))
                << "the event covers the file bytes, not just the GPU copy";
        }
    }

    // ---- 8b. a user callback observes the published bytes -----------------
    auto callback_path = temp_path("lc_dstorage_download_callback.bin");
    {
        auto file = ext->create_dstorage_file(callback_path.string(), kRawSize);
        expect(static_cast<bool>(file)) << "a callback ordering output file is creatable";
        if (file) {
            std::atomic_bool bytes_complete{false};
            DStorageDeviceView source{buffer};
            auto command = source.copy_to(file.view());
            DStorageCommandList list;
            list << std::move(command);
            // A user callback is a completion observation: the deferred file stage
            // is not part of the CUDA work, so it has to be drained before the
            // callback can run.
            list.add_callback([&bytes_complete, callback_path] {
                auto bytes = read_host_file(callback_path);
                auto expected = make_pattern(kRawSize);
                bytes_complete.store(bytes_equal(bytes, expected),
                                     std::memory_order_release);
            });
            stream << list.commit() << synchronize();
            expect(bytes_complete.load(std::memory_order_acquire))
                << "a user callback must run after the deferred file stage";
        }
    }

  // A command of the opposite direction is a *contract violation* on a download
  // stream (the plan requires a stream to be exactly Upload or Download), so the
  // mixed upload+download batch below is only submitted on a backend whose stream
  // object also carries ordinary commands (CUDA's stream *is* a normal
  // `CUDAStream`).  Vulkan and DirectX reject it loudly, which is exactly what
  // their direction guards exist for: DX has no mixed-direction state machine
  // inside one stream.  The validation layer intentionally applies that same
  // DStorage-only command allow-list to CUDA, so this raw-backend compatibility
  // probe runs only without the layer; the opposite-direction custom commands
  // themselves are still exercised in both modes by the child-process matrix.
  if (requested_backend == "cuda" && !enable_validation) {
    // ---- 8c. a queued upload must not read a download destination early ---
    // The raw destination is published by a deferred host stage, so an upload that
    // is encoded afterwards in the *same* dispatch must first synchronize and drain
    // that stage - exactly like an overlapping `BufferDownloadCommand`.
    {
        constexpr auto kOverlapSize = size_t{256u} * 1024u;
        auto overlap_pattern = make_pattern(kOverlapSize, 0x5eed5eedu);
        Buffer<float> overlap_source = device.create_buffer<float>(kOverlapSize / sizeof(float));
        Buffer<float> overlap_consumer = device.create_buffer<float>(kOverlapSize / sizeof(float));
        staging_stream << overlap_source.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(overlap_pattern.data()),
                              kOverlapSize / sizeof(float)})
                       << synchronize();
        luisa::vector<uint8_t> overlap_destination(kOverlapSize, kPoison);
        {
            DStorageDeviceView source{overlap_source};
            auto command = source.copy_to(overlap_destination.data(),
                                          overlap_destination.size());
            stream << std::move(command) << synchronize();
              staging_stream << overlap_consumer.copy_from(luisa::span<const float>{
                                    reinterpret_cast<const float *>(overlap_destination.data()),
                                    kOverlapSize / sizeof(float)})
                             << synchronize();
        }
        luisa::vector<uint8_t> overlap_result(kOverlapSize, 0u);
        staging_stream << overlap_consumer.copy_to(luisa::span<float>{
                              reinterpret_cast<float *>(overlap_result.data()),
                              kOverlapSize / sizeof(float)})
                       << synchronize();
        expect(bytes_equal(overlap_result, overlap_pattern))
            << "an upload queued after a download must observe the published bytes";
    }

    }

    // ---- 8d. hostile ring geometry is clamped, never allocated ------------
    auto clamped_stream = ext->create_dstorage_stream(DStorageStreamOption{
        .type = DStorageStreamType::Download,
        .download_staging_buffer_size = 64u * 1024u,
        .download_queue_capacity = 100000u,
        .download_chunk_size = 8u * 1024u * 1024u,
        .download_ring_slots = 100000u});
    expect(static_cast<bool>(clamped_stream))
        << "a hostile ring geometry must still create a bounded stream";
    if (clamped_stream) {
        auto clamped = clamped_stream.query_info();
        expect(clamped.effective_download_ring_slots <= 64u)
            << "the slot table is bounded";
        expect(clamped.effective_download_chunk_size <= clamped.effective_download_staging_buffer_size)
            << "a chunk never exceeds the budget";
        expect(size_t{clamped.effective_download_ring_slots} *
                   clamped.effective_download_chunk_size <=
               clamped.effective_download_staging_buffer_size)
            << "the ring allocation stays inside the requested budget";
        expect(clamped.effective_download_staging_buffer_size <= 64u * 1024u)
            << "the budget itself is never widened";
        expect(clamped.effective_download_queue_capacity <= 4096u)
            << "the queue capacity is bounded";
        expect(clamped.effective_download_chunk_size >= 4096u)
            << "a chunk is at least one page";
        // A single 8 KiB texture row on a 4 KiB ring chunk: the row itself has to
        // be split (an uncompressed row can be split at any byte), which is the
        // case that used to overrun the slot or reject the whole transfer.
        if (texture_download_supported) {
      // 8192 FLOAT4 texels are a 128 KiB tight row, i.e. twice the 64 KiB chunk
      // of the clamped stream: the engine has to split the row itself.  A FLOAT4
      // row keeps the texture width inside D3D12's 16384-texel 2D limit (a
      // 32768-texel FLOAT1 image would not be creatable at all).
      constexpr auto kRowSplitWidth = 8192u;
      constexpr auto kRowSplitHeight = 8u;
      auto const row_split_tight_row = dstorage_texture_tight_row_pitch(
          PixelStorage::FLOAT4, kRowSplitWidth);
      luisa::vector<uint8_t> row_split_texels(
          row_split_tight_row * kRowSplitHeight);
      for (auto i = 0u; i < row_split_texels.size(); ++i) {
          row_split_texels[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xffu);
      }
      auto row_split_image = device.create_image<float>(
          PixelStorage::FLOAT4, kRowSplitWidth, kRowSplitHeight);
      staging_stream << row_split_image.copy_from(luisa::span<const uint8_t>{
                            row_split_texels.data(), row_split_texels.size()})
                     << synchronize();
      auto row_split_expected = expected_texture_bytes(
          row_split_texels, PixelStorage::FLOAT4, kRowSplitWidth, kRowSplitHeight,
          DStorageTextureLayout::Tight);
        expect(row_split_expected.size() / kRowSplitHeight >
               clamped.effective_download_chunk_size)
            << "one texture row has to be larger than the ring chunk";
        luisa::vector<uint8_t> row_split_destination(row_split_expected.size(), kPoison);
        {
            DStorageDeviceView source{row_split_image, DStorageTextureLayout::Tight};
            auto command = source.copy_to(row_split_destination.data(),
                                          row_split_destination.size());
            clamped_stream << std::move(command) << synchronize();
        }
        expect(bytes_equal(row_split_destination, row_split_expected))
            << "a row larger than one slot must be split, not truncated";
    }
        }

    // ---- 8e. mutable pinned host destination (zero-copy or staged) --------
    // `pin_memory(void *, size)` grants a *writable* range: on Vulkan a page-aligned
    // range is imported as a `VkBuffer` with `TRANSFER_DST` (the copy writes it
    // directly), and a range the import refuses (an unaligned pointer, or the import
    // disabled) has to be published through the readback ring instead.
    constexpr auto kPinSize = size_t{64u} * 1024u;
    {
        auto pin_pattern = make_pattern(kPinSize, 0x13572468u);
        Buffer<float> pin_source = device.create_buffer<float>(kPinSize / sizeof(float));
        staging_stream << pin_source.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(pin_pattern.data()),
                              kPinSize / sizeof(float)})
                       << synchronize();
        AlignedHostScratch scratch{kPinSize};
        expect(scratch.ptr != nullptr) << "a page-aligned host scratch is allocatable";
        if (scratch.ptr != nullptr) {
            auto *raw = static_cast<uint8_t *>(scratch.ptr);
            auto download_into = [&](void *ptr, size_t pin_size, size_t bytes) noexcept {
                auto pinned_file = ext->pin_dstorage_memory(ptr, pin_size);
                expect(static_cast<bool>(pinned_file)) << "a mutable pin is accepted";
                expect(!pinned_file || pinned_file.is_writable())
                    << "a mutable pin is a legal write destination";
                if (pinned_file) {
                    DStorageDeviceView source{pin_source.view(0u, bytes / sizeof(float))};
                    auto command = source.copy_to(pinned_file.view().subview(0u, bytes));
                    stream << std::move(command) << synchronize();
                }
            };
            // (a) page-aligned: the zero-copy import (when the device has the
            // extension) or the ring publishes the same bytes.
            std::memset(raw, kPoison, kPinSize);
            download_into(raw, kPinSize, kPinSize);
            expect(std::memcmp(raw, pin_pattern.data(), kPinSize) == 0)
                << "a mutable pinned destination must receive the exact bytes";
            // (b) an unaligned view of the same buffer: the import refuses it, so the
            // request must still be correct through the ring.
            std::memset(raw, kPoison, kPinSize);
            download_into(raw + 8u, kPinSize / 2u, kPinSize / 2u);
            expect(std::memcmp(raw + 8u, pin_pattern.data(), kPinSize / 2u) == 0)
                << "an unaligned pinned range must be staged, not corrupted";
            expect(raw[0] == kPoison && raw[7] == kPoison)
                << "an unaligned pinned range must not spill below its first byte";
            // (c) the same range with the host import disabled: the staged route is the
            // only one left, and it has to stay byte exact.
            if (requested_backend == "vk") {
                auto restore = [](const char *name) noexcept {
#if defined(_WIN32)
                    _putenv_s(name, "");
#else
                    ::unsetenv(name);
#endif
                };
#if defined(_WIN32)
                _putenv_s("LUISA_VK_DSTORAGE_HOST_IMPORT", "0");
#else
                ::setenv("LUISA_VK_DSTORAGE_HOST_IMPORT", "0", 1);
#endif
                std::memset(raw, kPoison, kPinSize);
                download_into(raw, kPinSize, kPinSize);
                restore("LUISA_VK_DSTORAGE_HOST_IMPORT");
                expect(std::memcmp(raw, pin_pattern.data(), kPinSize) == 0)
                    << "a pinned destination must be staged when the import is off";
            }
        }
    }

    // ---- 8f. non-coherent host allocation invalidation --------------------
    // A write-combined backend-owned range is not HOST_COHERENT, so the bytes a D2H
    // copy wrote are only visible after the engine invalidates the exact range it
    // published.  Reading it immediately after the copy is what proves that.
    //
    // D3D12 has no non-coherent host memory at all: a backend-owned Download range
    // there is a coherent READBACK allocation the CPU reads, so a `write_combined`
    // request is *rejected* by contract (see the DX
    // `allocate_dstorage_host_memory`), and there is no invalidation to prove.
    if (ext->query_dstorage_capabilities().supports_host_allocation) {
        constexpr auto kNonCoherentSize = size_t{256u} * 1024u;
        auto nc_pattern = make_pattern(kNonCoherentSize, 0x24681357u);
        auto nc_host = ext->allocate_dstorage_host_memory(
            kNonCoherentSize,
            DStorageHostMemoryOption{.write_combined = true,
                                     .gpu_read_only = false,
                                     .usage = DStorageHostMemoryUsage::Download});
        if (requested_backend == "dx") {
            expect(!nc_host)
                << "DX rejects a write-combined Download allocation instead of "
                   "silently downgrading it to coherent readback memory";
        } else {
            expect(static_cast<bool>(nc_host))
                << "a write-combined download allocation is available";
        }
        if (nc_host) {
            Buffer<float> nc_source = device.create_buffer<float>(
                kNonCoherentSize / sizeof(float));
            staging_stream << nc_source.copy_from(luisa::span<const float>{
                                  reinterpret_cast<const float *>(nc_pattern.data()),
                                  kNonCoherentSize / sizeof(float)})
                           << synchronize();
            {
                DStorageDeviceView source{nc_source};
                auto command = source.copy_to(nc_host);
                stream << std::move(command) << synchronize();
            }
            auto *got = static_cast<const uint8_t *>(nc_host.native_handle());
            expect(got != nullptr &&
                   std::memcmp(got, nc_pattern.data(), kNonCoherentSize) == 0)
                << "a non-coherent destination must be invalidated before the host "
                   "reads it";
        }
    }

    // ---- 8g. configured upload ring geometry ------------------------------
    // `configure(staging_buffer_size)` has to reach the *stream* the caller creates
    // afterwards, not only the capability report (the ring used to keep its default
    // depth while both the report and the created-stream log claimed the configured
    // value).
    {
        constexpr auto kConfiguredBudget = size_t{8u} * 1024u * 1024u;
        DStorageConfig config{};
        config.staging_buffer_size = kConfiguredBudget;
        if (ext->configure_dstorage(config)) {
            expect(ext->query_dstorage_capabilities().effective_staging_buffer_size ==
                   kConfiguredBudget)
                << "configure() is reported by the capabilities";
            auto configured_upload = ext->create_dstorage_stream(DStorageStreamOption{});
            expect(static_cast<bool>(configured_upload))
                << "an upload stream after configure() is creatable";
            if (configured_upload) {
                auto geometry = configured_upload.query_info();
                expect(geometry.type == DStorageStreamType::Upload);
                // Only a backend that reports its allocated upload ring can be held to
                // the budget; the Vulkan engine is the one this row is a regression for.
                if (requested_backend == "vk") {
                    expect(geometry.effective_staging_buffer_size != 0u)
                        << "the upload ring geometry is reported";
                    expect(geometry.effective_staging_buffer_size <= kConfiguredBudget)
                        << "the configured staging budget bounds the actual ring";
                }
            }
            // A per-stream option still wins over the configured default.
            auto explicit_upload = ext->create_dstorage_stream(DStorageStreamOption{
                .staging_buffer_size = 2u * 1024u * 1024u});
            expect(static_cast<bool>(explicit_upload))
                << "an explicit staging_buffer_size stream is creatable";
            if (explicit_upload && requested_backend == "vk") {
                expect(explicit_upload.query_info().effective_staging_buffer_size <=
                       2u * 1024u * 1024u)
                    << "an explicit per-stream budget bounds the actual ring";
            }
        }
    }

    // ---- 8h. ring/queue backpressure on a single-slot stream --------------
    // One credit, one 4 KiB slot and four independent requests: the encoder has to
    // block until a credit/slot returns (never allocate, never truncate) and every
    // byte must still arrive.
    {
        auto tiny_stream = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .download_staging_buffer_size = 4096u,
            .download_queue_capacity = 1u,
            .download_chunk_size = 4096u,
            .download_ring_slots = 1u});
        expect(static_cast<bool>(tiny_stream)) << "a single-slot download stream is creatable";
        if (tiny_stream) {
            auto info_tiny = tiny_stream.query_info();
            expect(info_tiny.effective_download_ring_slots == 1u);
            expect(info_tiny.effective_download_queue_capacity == 1u);
            constexpr auto kTinySize = size_t{4u} * 4096u;
            auto tiny_pattern = make_pattern(kTinySize, 0x0f0f0f0fu);
            Buffer<float> tiny_source = device.create_buffer<float>(
                kTinySize / sizeof(float));
            staging_stream << tiny_source.copy_from(luisa::span<const float>{
                                  reinterpret_cast<const float *>(tiny_pattern.data()),
                                  kTinySize / sizeof(float)})
                           << synchronize();
            // Four separate 4 KiB requests: one credit and one slot, so each request
            // waits for the publication of the previous one.
            luisa::vector<uint8_t> tiny_dst(kTinySize, kPoison);
            constexpr auto kTinyElements = 4096u / sizeof(float);
            for (auto i = 0u; i < 4u; ++i) {
                DStorageDeviceView view{
                    tiny_source.view(i * kTinyElements, kTinyElements)};
                auto command = view.copy_to(tiny_dst.data() + i * 4096u, 4096u);
                tiny_stream << std::move(command);
            }
            tiny_stream << synchronize();
            expect(bytes_equal(tiny_dst, tiny_pattern))
                << "a single-slot, single-credit stream must not truncate or reorder";
            expect(tiny_stream.query_queue_status().pending_requests == 0u)
                << "every backpressured request retires";
            expect(tiny_stream.query_queue_status().available_slots == 1u)
                << "the slot credit returns";
        }
    }

    // ---- 8i. positioned grow with a gap larger than one chunk -------------
    if (true) {
        auto gap_path = temp_path("lc_dstorage_download_gap.bin");
        constexpr auto kGapChunk = size_t{64u} * 1024u;
        auto gap_stream = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .download_staging_buffer_size = 256u * 1024u,
            .download_chunk_size = kGapChunk,
            .download_ring_slots = 2u});
        expect(static_cast<bool>(gap_stream)) << "a gap-test download stream is creatable";
        if (gap_stream) {
            auto gap_bytes = make_pattern(kGapChunk, 0x0badf00du);
            Buffer<float> gap_source = device.create_buffer<float>(
                kGapChunk / sizeof(float));
            staging_stream << gap_source.copy_from(luisa::span<const float>{
                                  reinterpret_cast<const float *>(gap_bytes.data()),
                                  kGapChunk / sizeof(float)})
                           << synchronize();
            // A 192 KiB hole (three chunks) before the data: the metadata preparation
            // and the gap fill have to happen before the *first* data chunk, and a hole
            // that spans several chunks must be zero anyway.
            constexpr auto kGapOffset = size_t{3u} * kGapChunk;
            auto gap_file = ext->create_dstorage_file(gap_path.string(), 0u);
            expect(static_cast<bool>(gap_file)) << "a gap-test file is creatable";
            if (gap_file) {
                DStorageDeviceView gap_view{gap_source};
                auto request = gap_file.copy_from(kGapOffset, gap_view);
                expect(request != nullptr) << "a multi-chunk-gap grow is manufacturable";
                if (request != nullptr) {
                    gap_stream << std::move(request) << synchronize();
                }
                expect(gap_file.size_bytes() == kGapOffset + kGapChunk)
                    << "the gap frontier commits";
            }
            auto gap_out = read_host_file(gap_path);
            expect(gap_out.size() == 4u * kGapChunk) << "the grown file has the reserved size";
            if (gap_out.size() == 4u * kGapChunk) {
                auto gap_zero = true;
                for (auto i = size_t{0u}; i < kGapOffset; ++i) {
                    if (gap_out[i] != 0u) {
                        gap_zero = false;
                        break;
                    }
                }
                expect(gap_zero)
                    << "a gap larger than one chunk must be zero-filled end to end";
                expect(std::memcmp(gap_out.data() + kGapOffset, gap_bytes.data(),
                                   kGapChunk) == 0)
                    << "the positioned grow writes the exact bytes";
            }
        }
    }

    // ---- 8j. a failed (cancelled) zero-byte append is terminal ------------
    // A zero-byte append only exists to publish an ordered receipt, so a dropped one
    // must still reach a terminal state instead of leaving the caller polling a
    // `Pending` receipt forever.
    {
        auto cancel_path = temp_path("lc_dstorage_download_cancel.bin");
        auto cancel_file = ext->create_dstorage_file(cancel_path.string(), 0u);
        expect(static_cast<bool>(cancel_file)) << "a cancel-test file is creatable";
        if (cancel_file) {
            DStorageDeviceView empty_source{append_buffer.view(0u, 0u)};
            auto request = cancel_file.append_from(empty_source);
            auto receipt = request.receipt;
            auto command = std::move(request.command);
            command->set_cancellation_tag(0xc0deu);
            stream.cancel_requests(0xffffu, 0xc0deu);
            stream << std::move(command) << synchronize();
            expect(!receipt->pending())
                << "a cancelled zero-byte append must reach a terminal state";
            expect(receipt->failed())
                << "a cancelled zero-byte append reports the cancellation";
            expect(cancel_file.size_bytes() == 0u)
                << "a cancelled append must not grow the file";
            // Complete() clears the cancellation state: the same tag must not keep
            // retiring later requests for the rest of the stream's life.
            DStorageDeviceView empty_source_again{append_buffer.view(0u, 0u)};
            auto again = cancel_file.append_from(empty_source_again);
            auto again_receipt = again.receipt;
            auto again_command = std::move(again.command);
            again_command->set_cancellation_tag(0xc0deu);
            stream << std::move(again_command) << synchronize();
            expect(!again_receipt->pending())
                << "a later request with the cancelled tag reaches a terminal state";
            // The DX/VK engines clear the cancellation state in Complete(); the CUDA
            // engine keeps its historical rule set (outside this phase).
            if (requested_backend != "cuda") {
            expect(!again_receipt->failed())
                << "Complete() cleared the cancellation rules of the stream";
            }
        }
    }

    // ---- 8k. destroying a stream without synchronizing --------------------
    // The destructor is a completion point: every dispatched request has to be
    // published before the retained file handle is released (and the bytes are on
    // disk), so a caller never has to call synchronize() just to tear down.
    {
        auto teardown_path = temp_path("lc_dstorage_download_teardown.bin");
        auto teardown_file = ext->create_dstorage_file(teardown_path.string(), kRawSize);
        expect(static_cast<bool>(teardown_file)) << "a teardown file is creatable";
        if (teardown_file) {
            auto teardown_stream = ext->create_dstorage_stream(DStorageStreamOption{
                .type = DStorageStreamType::Download});
            expect(static_cast<bool>(teardown_stream))
                << "a teardown download stream is creatable";
            if (teardown_stream) {
                DStorageDeviceView source{buffer};
                auto command = source.copy_to(teardown_file.view());
                teardown_stream << std::move(command);
                // No synchronize: the stream goes away with work pending.
            }
            auto teardown_stream_info = ext->query_dstorage_file_info(teardown_file);
            expect(!teardown_stream_info.growth_failed);
        }
        auto teardown_out = read_host_file(teardown_path);
        expect(bytes_equal(teardown_out, pattern))
            << "destroying a stream without synchronize still publishes the bytes";
    }


  // ---- 8k2. a destination destroyed right after its dispatch ------------
  // The backend retains the file object/host allocation until the publication
  // consumed it, so dropping the last wrapper right after `<<` is safe and the
  // bytes still reach the file.
  {
      auto early_path = temp_path("lc_dstorage_download_early_destroy.bin");
      {
          auto early_file = ext->create_dstorage_file(early_path.string(), kRawSize);
          expect(static_cast<bool>(early_file))
              << "an early-destroy output file is creatable";
          if (early_file) {
              DStorageDeviceView source{buffer};
              auto command = source.copy_to(early_file.view());
              stream << std::move(command);
              // The wrapper (and therefore the frontend handle) is destroyed
              // here while the request is still in flight.
          }
      }
      stream << synchronize();
      auto early_out = read_host_file(early_path);
      expect(bytes_equal(early_out, pattern))
          << "a file destroyed right after the dispatch still publishes";
      // A backend-owned host range dropped right after the dispatch must not be
      // freed under the deferred copy either (no read after it is released: the
      // engine owns the last reference until the host stage published).
      {
          auto early_host = ext->allocate_dstorage_host_memory(
              kRawSize,
              DStorageHostMemoryOption{.usage = DStorageHostMemoryUsage::Download});
          if (early_host) {
              DStorageDeviceView source{buffer};
              auto command = source.copy_to(early_host);
              stream << std::move(command);
              // Only the caller reference is released here.
          }
      }
      stream << synchronize();
  }

    // ---- 8l. page_aligned_io is enforced, never silently rounded ---------
    {
        auto aligned_stream = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .page_aligned_io = true});
        expect(static_cast<bool>(aligned_stream))
            << "a page_aligned_io download stream is creatable";
        if (aligned_stream) {
            std::atomic_bool reported{false};
            std::atomic<uint32_t> code{0xffffffffu};
            aligned_stream.set_error_callback([&](const DStorageErrorRecord &record) noexcept {
                                        reported.store(true);
                                        code.store(static_cast<uint32_t>(record.code));
                                    });
            // A 4 KiB-aligned stream rejects a request whose size is not a multiple of
            // 4 KiB (the odd byte count also proves the engine does not round).  The
            // Vulkan and DirectX engines report it through the stream's error handler;
            // the CUDA encoder treats it as a fatal contract error instead, which this
            // test cannot observe without aborting, so the row covers the staged
            // backends whose encoder reports it.
            auto aligned_path = temp_path("lc_dstorage_download_aligned.bin");
            auto aligned_file = ext->create_dstorage_file(aligned_path.string(), 4096u);
            expect(static_cast<bool>(aligned_file))
                << "a page_aligned_io output file is creatable";
              if (aligned_file &&
                  (requested_backend == "vk" || requested_backend == "dx")) {
                // 1000 texels are 4000 bytes: a valid request, but not 4 KiB aligned.
                DStorageDeviceView source{buffer.view(0u, 1000u)};
                auto command = source.copy_to(aligned_file.view().subview(0u, 4000u));
                aligned_stream << std::move(command) << synchronize();
                expect(reported.load(std::memory_order_acquire))
                    << "an unaligned request on a page_aligned_io stream is reported";
                expect(code.load(std::memory_order_acquire) ==
                       static_cast<uint32_t>(DStorageErrorCode::OutOfRange))
                    << "an unaligned page_aligned_io request is an OutOfRange error";
            }
            if (requested_backend == "dx") {
                // The reserved append offset is known only after reservation. Its
                // rejection must fail the receipt and poison the growth sequence,
                // not leave a Reserved entry blocking the commit prefix forever.
                auto growth_path = temp_path("lc_dstorage_download_aligned_growth.bin");
                auto growth_file = ext->create_dstorage_file(growth_path.string(), 4092u);
                expect(static_cast<bool>(growth_file))
                    << "an unaligned growing output file is creatable";
                if (growth_file) {
                    DStorageDeviceView source{buffer.view(0u, 1u)};
                    auto first = growth_file.append_from(source);
                    auto first_receipt = first.receipt;
                    aligned_stream << std::move(first.command) << synchronize();
                    expect(first_receipt->failed())
                        << "a rejected unaligned append receipt is terminal";
                    auto first_info = ext->query_dstorage_file_info(growth_file);
                    expect(first_info.growth_failed)
                        << "a rejected growing append poisons later growth";
                    expect(first_info.committed_logical_size == 4092u)
                        << "a rejected growing append commits no hole";

                    expect(aligned_stream.query_queue_status().pending_requests == 0u)
                        << "a rejected growing append leaks no queue accounting";
                }
            }
            // The aligned case still works.
            reported.store(false);
            {
                auto aligned_file = ext->create_dstorage_file(aligned_path.string(), 4096u);
                if (aligned_file) {
                    DStorageDeviceView source{buffer.view(0u, 1024u)};
                    auto command = source.copy_to(aligned_file.view());
                    aligned_stream << std::move(command) << synchronize();
                }
            }
            expect(!reported.load(std::memory_order_acquire))
                << "an aligned request on a page_aligned_io stream is accepted";
            expect(aligned_stream.query_queue_status().pending_requests == 0u)
                << "a rejected aligned request leaks no backlog counter";
            aligned_stream.set_error_callback(nullptr);
        }
    }

// ---- 8m. injected publication failure: terminal, reported, non-poisoning ---
    // A *fixed* write that fails must reach the error handler and must not poison the
    // handle's growth (only a stage that owns a growth commitment may do that), and a
    // failed publication must be terminal rather than leaving the receipt/backlog
    // behind.  `LUISA_VK_DSTORAGE_FAULT_STAGE` makes the n-th host stage of a stream
    // fail exactly like a failing OS write.
    if (requested_backend == "vk") {
        auto set_env = [](const char *name, const char *value) noexcept {
#if defined(_WIN32)
            _putenv_s(name, value);
#else
            ::setenv(name, value, 1);
#endif
        };
        auto clear_env = [](const char *name) noexcept {
#if defined(_WIN32)
            _putenv_s(name, "");
#else
            ::unsetenv(name);
#endif
        };
        auto fault_path = temp_path("lc_dstorage_download_fault.bin");
        auto fault_file = ext->create_dstorage_file(fault_path.string(), 4096u);
        expect(static_cast<bool>(fault_file)) << "a fault-test file is creatable";
        set_env("LUISA_VK_DSTORAGE_FAULT_STAGE", "1");
        auto fault_stream = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download});
        clear_env("LUISA_VK_DSTORAGE_FAULT_STAGE");
        expect(static_cast<bool>(fault_stream))
            << "a fault-injecting download stream is creatable";
        if (fault_stream && fault_file) {
            std::atomic_bool fault_reported{false};
            std::atomic<uint32_t> fault_code{0xffffffffu};
            fault_stream.set_error_callback([&](const DStorageErrorRecord &record) noexcept {
                                        fault_reported.store(true, std::memory_order_release);
                                        fault_code.store(static_cast<uint32_t>(record.code),
                                                         std::memory_order_release);
                                    });
            // 1. the injected failure of the *fixed* write
            {
                DStorageDeviceView source{buffer.view(0u, 1024u)};
                auto command = source.copy_to(fault_file.view());
                fault_stream << std::move(command) << synchronize();
            }
            expect(fault_reported.load(std::memory_order_acquire))
                << "a publication failure must reach the installed handler";
            expect(fault_code.load(std::memory_order_acquire) ==
                   static_cast<uint32_t>(DStorageErrorCode::IoError))
                << "a failed host stage is an IoError";
            auto last_error = fault_stream.poll_last_error();
            expect(last_error.code == DStorageErrorCode::IoError)
                << "poll_last_error reports the publication failure";
            expect(!ext->query_dstorage_file_info(fault_file).growth_failed)
                << "a failed fixed write must not poison the handle's growth";
            expect(fault_stream.query_queue_status().pending_requests == 0u)
                << "a failed stage still retires its backlog";
            // 2. a later append on the same handle still succeeds
            auto request = fault_file.append_from(append_source);
            auto receipt = request.receipt;
            fault_stream << std::move(request.command) << synchronize();
            expect(receipt->complete())
                << "an append after a failed fixed write must still complete";
            expect(receipt->offset_bytes() == 4096u)
                << "the append lands at the committed frontier";
            expect(!ext->query_dstorage_file_info(fault_file).growth_failed)
                << "the handle is still growable";
            fault_stream.set_error_callback(nullptr);
        }
        auto fault_bytes = read_host_file(fault_path);
        expect(fault_bytes.size() == 4096u + kAppendSize)
            << "the failed write leaves the reserved range and the append grows it";
        if (fault_bytes.size() == 4096u + kAppendSize) {
            auto failed_write_is_zero = true;
            for (auto i = size_t{0u}; i < 4096u; ++i) {
                if (fault_bytes[i] != 0u) {
                    failed_write_is_zero = false;
                    break;
                }
            }
            expect(failed_write_is_zero)
                << "a failed fixed write must not publish the readback slot";
            expect(std::memcmp(fault_bytes.data() + 4096u, append_bytes.data(),
                               kAppendSize) == 0)
                << "the append after the failure writes its exact bytes";
        }
    }

    // The rows below pin down Vulkan-specific engine contracts (the deferred
    // publication worker, its event hand-off, the per-stream growth coordinator and
    // the readback-ring clamps), so they only run on the backend they describe.
    if (requested_backend == "vk") {
    // ---- 8n. re-entrant synchronize() from a publication callback ----------
    // The callback runs on the stream's own publication worker, so a
    // `synchronize()` from there must not wait for the queue it is draining and must
    // not zero the live backlog counters (a later stage retirement would underflow
    // them to ~4e9).
    {
        auto reentrant_path = temp_path("lc_dstorage_download_reentrant.bin");
        auto reentrant_file = ext->create_dstorage_file(reentrant_path.string(), kRawSize);
        expect(static_cast<bool>(reentrant_file))
            << "a re-entrancy output file is creatable";
        if (reentrant_file) {
            auto reentrant_stream = ext->create_dstorage_stream(DStorageStreamOption{
                .type = DStorageStreamType::Download});
            expect(static_cast<bool>(reentrant_stream))
                << "a re-entrancy download stream is creatable";
            if (reentrant_stream) {
                std::atomic_bool callback_ran{false};
                DStorageDeviceView source{buffer};
                auto command = source.copy_to(reentrant_file.view());
                DStorageCommandList list;
                list << std::move(command);
                auto self = reentrant_stream;
                list.add_callback([&callback_ran, self]() mutable {
                    self.synchronize();
                    callback_ran.store(true, std::memory_order_release);
                });
                reentrant_stream << list.commit() << synchronize();
                expect(callback_ran.load(std::memory_order_acquire))
                    << "a re-entrant synchronize() must return";
                expect(reentrant_stream.query_queue_status().pending_requests == 0u)
                    << "a re-entrant synchronize() must not corrupt the backlog counters";
                auto reentrant_bytes = read_host_file(reentrant_path);
                expect(bytes_equal(reentrant_bytes, pattern))
                    << "a re-entrant synchronize() must not lose the published bytes";
            }
        }
    }

    // ---- 8o. an event destroyed right after a deferred signal -------------
    // The publication of that download is still queued when the `Event` wrapper goes
    // out of scope, so the deferred signal must not keep a raw pointer to it (the
    // backend resolves the event through its wait token under the token's lock).
    {
        auto event_path_destroyed = temp_path("lc_dstorage_download_event_uaf.bin");
        auto event_file = ext->create_dstorage_file(event_path_destroyed.string(), kRawSize);
        expect(static_cast<bool>(event_file))
            << "an event-lifetime output file is creatable";
        if (event_file) {
            {
                auto event = device.create_event();
                DStorageDeviceView source{buffer};
                auto command = source.copy_to(event_file.view());
                stream << std::move(command) << event.signal();
                // `event` is destroyed here while the deferred signal is still queued.
            }
            stream << synchronize();
            auto event_bytes = read_host_file(event_path_destroyed);
            expect(bytes_equal(event_bytes, pattern))
                << "destroying the event wrapper must not drop the publication";
        }
    }

// ---- 8p. two streams growing one file, inverted publication order -----
    // Stream A reserves `[0, 64 KiB)` before stream B reserves `[64 KiB, 128 KiB)`,
    // but A's host stage only runs after a 64 MiB download it queued in front of the
    // append, so B publishes first and the file is already 128 KiB when A's metadata
    // step runs.  `prepare_capacity(64 KiB)` then targets an *already addressable*
    // frontier: that is a success, not a shrink attempt (the old code failed it and
    // poisoned the handle for growth).
    {
        auto cross_path = temp_path("lc_dstorage_download_cross_stream.bin");
        auto cross_file = ext->create_dstorage_file(cross_path.string(), 0u);
        expect(static_cast<bool>(cross_file))
            << "a cross-stream growth file is creatable";
        constexpr auto kCrossChunk = size_t{64u} * 1024u;
        auto cross_first = make_pattern(kCrossChunk, 0x13579bdfu);
        auto cross_second = make_pattern(kCrossChunk, 0x2468ace0u);
        Buffer<float> cross_first_buffer = device.create_buffer<float>(
            kCrossChunk / sizeof(float));
        Buffer<float> cross_second_buffer = device.create_buffer<float>(
            kCrossChunk / sizeof(float));
        staging_stream << cross_first_buffer.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(cross_first.data()),
                              kCrossChunk / sizeof(float)})
                       << cross_second_buffer.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(cross_second.data()),
                              kCrossChunk / sizeof(float)})
                       << synchronize();
        if (cross_file) {
            // A large ring keeps the ring from serialising the filler, so the only
            // thing that delays A's append is the GPU/host work already queued.
            auto stream_a = ext->create_dstorage_stream(DStorageStreamOption{
                .type = DStorageStreamType::Download,
                .download_staging_buffer_size = 64u * 1024u * 1024u,
                .download_chunk_size = 4u * 1024u * 1024u,
                .download_ring_slots = 16u});
            auto stream_b = ext->create_dstorage_stream(DStorageStreamOption{
                .type = DStorageStreamType::Download});
            expect(static_cast<bool>(stream_a) && static_cast<bool>(stream_b))
                << "two download streams on one file are creatable";
            constexpr auto kSlowChunks = 64u;
            auto slow_path = temp_path("lc_dstorage_download_cross_slow.bin");
            auto slow_file = ext->create_dstorage_file(slow_path.string(),
                                              kRawSize * kSlowChunks);
            expect(static_cast<bool>(slow_file))
                << "a slow filler file is creatable";
            if (stream_a && stream_b && slow_file) {
                auto slow_view = slow_file.view();
                DStorageDeviceView slow_source{buffer};
                // 64 x 1 MiB of independent filler downloads in front of the append.
                for (auto i = 0u; i < kSlowChunks; ++i) {
                    stream_a << slow_source.copy_to(
                        slow_view.subview(i * kRawSize, kRawSize));
                }
                DStorageDeviceView first_source{cross_first_buffer};
                auto request_a = cross_file.append_from(first_source);
                auto receipt_a = request_a.receipt;
                DStorageDeviceView second_source{cross_second_buffer};
                auto request_b = cross_file.append_from(second_source);
                auto receipt_b = request_b.receipt;
                // A reserves [0, 64 KiB) and queues the append behind the filler.
                stream_a << std::move(request_a.command);
                // B reserves [64 KiB, 128 KiB) and publishes it.
                stream_b << std::move(request_b.command) << synchronize();
                expect(receipt_b->reserved() && !receipt_b->failed())
                    << "the later reservation is taken";
                expect(receipt_b->offset_bytes() == kCrossChunk)
                    << "the second stream appends after the first reservation";
                // The *reservation* frontier is already 128 KiB, but the committed
                // watermark (and therefore the append receipt) may only advance over
                // the contiguous completed prefix, and A's reservation is older.
                expect(ext->query_dstorage_file_info(cross_file).reserved_size ==
                       2u * kCrossChunk)
                    << "the physical/metadata frontier is already past A's frontier";
                expect(!receipt_a->complete() && !receipt_a->failed())
                    << "the earlier reservation is still in flight, i.e. publication "
                       "order is really inverted";
                expect(stream_a.query_queue_status().pending_requests != 0u)
                    << "the earlier stream is still draining while the later one "
                       "published";
                stream_a << synchronize();
                expect(receipt_a->complete())
                    << "an earlier smaller frontier prepared after a later larger "
                       "physical size must succeed";
                expect(receipt_a->offset_bytes() == 0u);
                expect(receipt_a->committed_size() == kCrossChunk)
                    << "the receipt publishes its own reservation";
                expect(cross_file.size_bytes() == 2u * kCrossChunk)
                    << "committed EOF never shrinks";
                expect(!ext->query_dstorage_file_info(cross_file).growth_failed)
                    << "the cross-stream growth is not poisoned";
            }
        }
        auto cross_bytes = read_host_file(cross_path);
        expect(cross_bytes.size() == 2u * kCrossChunk);
        if (cross_bytes.size() == 2u * kCrossChunk) {
            expect(std::memcmp(cross_bytes.data(), cross_first.data(), kCrossChunk) == 0)
                << "the earlier reservation wrote its range";
            expect(std::memcmp(cross_bytes.data() + kCrossChunk, cross_second.data(),
                               kCrossChunk) == 0)
                << "the later reservation wrote its range";
        }
    }

    // ---- 8q. hostile ring geometry is clamped, never crashed -------------
    // A sub-page budget is clamped *up* to one page (and reported as such), and a
    // `SIZE_MAX` geometry resolves to the documented clamps instead of an `align_up`
    // overflow, a `clamp(lo > hi)` or a division by zero.
    {
        auto page_path = temp_path("lc_dstorage_download_1k_ring.bin");
        auto page_file = ext->create_dstorage_file(page_path.string(), 4096u);
        auto page_stream = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .download_staging_buffer_size = 1024u,
            .download_chunk_size = 1024u,
            .download_ring_slots = 1u});
        expect(static_cast<bool>(page_stream))
            << "a 1 KiB download ring must still create a bounded stream";
        if (page_stream) {
            auto page_info = page_stream.query_info();
            expect(page_info.effective_download_chunk_size == 4096u)
                << "a sub-page chunk is clamped up to one page";
            expect(page_info.effective_download_ring_slots == 1u);
            expect(page_info.effective_download_staging_buffer_size == 4096u)
                << "the reported budget is the allocated one, not the request";
            if (page_file) {
                DStorageDeviceView source{buffer.view(0u, 1024u)};
                auto command = source.copy_to(page_file.view());
                page_stream << std::move(command) << synchronize();
                auto page_bytes = read_host_file(page_path);
                expect(page_bytes.size() == 4096u &&
                       std::memcmp(page_bytes.data(), pattern.data(), 4096u) == 0)
                    << "a 1 KiB ring still downloads correctly";
            }
        }
        auto huge_stream = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .download_staging_buffer_size = std::numeric_limits<size_t>::max(),
            .download_chunk_size = std::numeric_limits<size_t>::max(),
            .download_ring_slots = 1u});
        expect(static_cast<bool>(huge_stream))
            << "a SIZE_MAX ring geometry must resolve to a bounded stream";
        if (huge_stream) {
            auto huge_info = huge_stream.query_info();
            expect(huge_info.effective_download_chunk_size >= 4096u);
            expect(huge_info.effective_download_chunk_size == 64u * 1024u * 1024u)
                << "a SIZE_MAX chunk is clamped to the documented maximum";
            expect(huge_info.effective_download_staging_buffer_size ==
                   size_t{huge_info.effective_download_ring_slots} *
                       huge_info.effective_download_chunk_size)
                << "the reported budget is exactly slot_count * chunk";
            expect(huge_info.effective_download_staging_buffer_size <=
                   (size_t{1u} << 30u))
                << "the ring stays inside the documented budget clamp";
        }
        // The same hostile values on the *upload* side must not break either.
        auto huge_upload = ext->create_dstorage_stream(DStorageStreamOption{
            .staging_buffer_size = std::numeric_limits<size_t>::max()});
        expect(static_cast<bool>(huge_upload))
            << "a SIZE_MAX staging budget must resolve to a bounded upload ring";
        if (huge_upload && requested_backend == "vk") {
            auto upload_geometry = huge_upload.query_info();
            expect(upload_geometry.effective_staging_buffer_size != 0u);
        }
    }

    // ---- 8r. a download stream reports no upload staging ring -------------
    if (requested_backend == "vk") {
        expect(info.effective_staging_buffer_size == 0u)
            << "a download stream allocates no upload staging ring";
        expect(upload_info.effective_staging_buffer_size != 0u)
            << "an upload stream reports the ring it allocated";
    }

    // ---- 8s. a D2H copy sees an earlier same-queue submission -------------
    // The readback copy *reads* the source in the transfer stage, so the barrier's
    // destination scope must contain `TRANSFER_READ` (the previous pass only listed
    // `TRANSFER_WRITE`, which does not make the producer's writes visible to those
    // reads).  The upload below is recorded on the COPY stream, which submits to the
    // same `VkQueue` as the download engine, so the only thing that can break this is
    // the missing memory dependency.
    {
        constexpr auto kOrderSize = size_t{1u} << 20u;
        auto order_pattern = make_pattern(kOrderSize, 0x5150a5a5u);
        Buffer<float> order_buffer = device.create_buffer<float>(
            kOrderSize / sizeof(float));
        // Deliberately no `synchronize()` between the upload and the download.
        staging_stream << order_buffer.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(order_pattern.data()),
                              kOrderSize / sizeof(float)});
        luisa::vector<uint8_t> order_destination(kOrderSize, kPoison);
        {
            DStorageDeviceView source{order_buffer};
            auto command = source.copy_to(order_destination.data(),
                                          order_destination.size());
            stream << std::move(command) << synchronize();
        }
        expect(bytes_equal(order_destination, order_pattern))
            << "a D2H copy must observe the writes of an earlier same-queue "
               "submission";
    }

        }

    // ---- 8t. one readback slot: many windows, no stale piece range --------
    // With a single ring slot the encoder blocks for the slot *after* it recorded the
    // window's pieces, and the publication worker runs the previous stage inside that
    // wait.  The piece list must therefore never be released from the publication
    // path: the previous implementation cleared it there, which made the next window's
    // already-recorded range either stale (a texture read out of range) or absent
    // (a sparse box failing its residency proof, deterministically, because the range
    // check bounds it against the list size).
    if (requested_backend == "vk") {
        constexpr auto kOneSlotWidth = 64u;
        constexpr auto kOneSlotHeight = 64u;
        luisa::vector<float> one_slot_texels(size_t{kOneSlotWidth} * kOneSlotHeight);
        for (auto i = 0u; i < one_slot_texels.size(); ++i) {
            one_slot_texels[i] = static_cast<float>(i) * 0.25f - 3.0f;
        }
        Image<float> one_slot_image = device.create_image<float>(
            PixelStorage::FLOAT1, kOneSlotWidth, kOneSlotHeight);
        staging_stream << one_slot_image.copy_from(luisa::span<const float>{one_slot_texels})
                       << synchronize();
        // 4 KiB windows of a 16 KiB plane: four windows, one slot.
        auto one_slot_stream = ext->create_dstorage_stream(DStorageStreamOption{
            .type = DStorageStreamType::Download,
            .download_staging_buffer_size = 4096u,
            .download_chunk_size = 4096u,
            .download_ring_slots = 1u});
        expect(static_cast<bool>(one_slot_stream))
            << "a one-slot download ring is creatable";
        if (one_slot_stream) {
            expect(one_slot_stream.query_info()
                       .effective_download_ring_slots == 1u)
                << "the ring really has a single slot";
            auto expected = expected_float_texture_bytes(
                luisa::span<const float>{one_slot_texels},
                kOneSlotWidth, kOneSlotHeight, DStorageTextureLayout::Tight);
            luisa::vector<uint8_t> one_slot_output(expected.size(), kPoison);
            {
                DStorageDeviceView source{one_slot_image};
                auto command = source.copy_to(one_slot_output.data(),
                                              one_slot_output.size());
                one_slot_stream << std::move(command) << synchronize();
            }
            expect(bytes_equal(one_slot_output, expected))
                << "a multi-window texture download with one ring slot is exact";
            expect(one_slot_stream.query_queue_status().pending_requests == 0u)
                << "a multi-window one-slot texture download retires its backlog";
        }
        // The sparse equivalent: one tile per window (chunk == native tile stride), so
        // a 2x2 tile box is four windows with one slot, i.e. the same "record pieces,
        // then block for the slot" interleaving - and a stale range is a hard
        // `Unsupported` failure here, not a silent pass.
        if (caps.supports_sparse_download) {
            auto one_slot_sparse = device.create_sparse_image<float>(
                PixelStorage::FLOAT1, 512u, 512u, 1u);
            expect(static_cast<bool>(one_slot_sparse))
                << "a sparse image for the one-slot test is creatable";
            if (one_slot_sparse) {
                auto tile = one_slot_sparse.tile_size();
                auto stride = one_slot_sparse.tile_size_bytes();
                auto grid = uint2{(512u + tile.x - 1u) / tile.x,
                                  (512u + tile.y - 1u) / tile.y};
                auto tiles = size_t{grid.x} * grid.y;
                // The point of this row is a *multi-window* sparse download, so the box
                // must span more than one tile whatever the driver's tile shape is.
                expect(tiles >= 4u) << "the sparse box spans several tile windows";
                auto heap = device.allocate_sparse_texture_heap(stride * tiles);
                expect(static_cast<bool>(heap))
                    << "a sparse heap for the one-slot test is allocatable";
                if (heap) {
                    submit_sparse_update(
                        staging_stream,
                        one_slot_sparse.map_tile(uint2{0u, 0u}, grid, 0u, heap));
                    luisa::vector<float> sparse_texels(size_t{512u} * 512u);
                    for (auto i = 0u; i < sparse_texels.size(); ++i) {
                        sparse_texels[i] = static_cast<float>(i) * -0.125f + 1.5f;
                    }
                    staging_stream << one_slot_sparse.copy_from(
                                          uint2{0u, 0u}, grid, 0u, sparse_texels.data())
                                   << synchronize();
                    auto view = DStorageDeviceView::tiles(
                        one_slot_sparse, uint2{0u, 0u}, grid, 0u);
                    auto const &layout = view.sparse_layout();
                    auto packed_size = view.required_destination_size_bytes();
                    luisa::vector<uint8_t> packed(packed_size, kPoison);
                    auto const chunk = std::max<size_t>(stride, 4096u);
                    auto sparse_one_slot = ext->create_dstorage_stream(DStorageStreamOption{
                        .type = DStorageStreamType::Download,
                        .download_staging_buffer_size = chunk,
                        .download_chunk_size = chunk,
                        .download_ring_slots = 1u});
                    expect(static_cast<bool>(sparse_one_slot))
                        << "a one-slot sparse download stream is creatable";
                    if (sparse_one_slot) {
                        if (chunk == stride) {
                            expect(sparse_one_slot.query_info()
                                       .effective_download_ring_slots == 1u);
                        }
                        auto command = view.copy_to(packed.data(), packed.size());
                        sparse_one_slot << std::move(command) << synchronize();
                        expect(sparse_one_slot.query_queue_status().pending_requests == 0u)
                            << "a multi-window one-slot sparse download retires its "
                               "backlog";
                    }
                    luisa::vector<uint8_t> sparse_reference(
                        size_t{512u} * 512u * sizeof(float));
                    staging_stream << one_slot_sparse.copy_to(
                                          uint2{0u, 0u}, grid, 0u,
                                          reinterpret_cast<float *>(
                                              sparse_reference.data()))
                                   << synchronize();
                    // Decode from the layout record only (native tile pitch).
                    auto const unit = sizeof(float);
                    auto const native_row = size_t{layout.tile_shape.x} * unit;
                    auto const tight_row = dstorage_texture_tight_row_pitch(
                        PixelStorage::FLOAT1, 512u);
                    auto tiles_ok = true;
                    auto padding_ok = true;
                    for (auto ty = 0u; ty < grid.y; ++ty) {
                        for (auto tx = 0u; tx < grid.x; ++tx) {
                            auto ordinal = size_t{ty} * grid.x + tx;
                            auto ox = tx * tile.x;
                            auto oy = ty * tile.y;
                            auto w = std::min(tile.x, 512u - ox);
                            auto h = std::min(tile.y, 512u - oy);
                            auto *out = packed.data() + ordinal * layout.tile_size_bytes;
                            for (auto row = 0u; row < h; ++row) {
                                auto *want = sparse_reference.data() +
                                             ((size_t{oy + row} * tight_row +
                                               size_t{ox} * unit));
                                if (std::memcmp(out + size_t{row} * native_row, want,
                                                size_t{w} * unit) != 0) {
                                    tiles_ok = false;
                                }
                            }
                            for (auto row = 0u; row < layout.tile_shape.y; ++row) {
                                auto const filled = row < h ? size_t{w} * unit : size_t{0u};
                                auto const *row_bytes = out + size_t{row} * native_row;
                                for (auto i = filled; i < native_row; ++i) {
                                    if (row_bytes[i] != 0u) {
                                        padding_ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    expect(tiles_ok)
                        << "a one-slot sparse download packs the native tile pitch";
                    expect(padding_ok)
                        << "a one-slot sparse download zeroes everything outside the "
                           "clipped extent";
                    submit_sparse_update(
                        staging_stream,
                        one_slot_sparse.unmap_tile(uint2{0u, 0u}, grid, 0u));
                }
            }
        }
    }

    // ---- 8u. a middle-chunk failure of a multi-chunk append poisons growth ---
    // Every chunk of a growing request owns the growth commitment, so a failure in the
    // *middle* of the request has to stop the committed watermark and fail the receipt;
    // the previous code only marked the first/last chunk, so the last chunk committed
    // the reservation (and the OS extended the file over the hole) after a middle chunk
    // had failed.
    if (requested_backend == "vk") {
        auto set_env = [](const char *name, const char *value) noexcept {
#if defined(_WIN32)
            _putenv_s(name, value);
#else
            ::setenv(name, value, 1);
#endif
        };
        auto clear_env = [](const char *name) noexcept {
#if defined(_WIN32)
            _putenv_s(name, "");
#else
            ::unsetenv(name);
#endif
        };
        auto multi_path = temp_path("lc_dstorage_download_multi_fault.bin");
        auto multi_file = ext->create_dstorage_file(multi_path.string(), 0u);
        expect(static_cast<bool>(multi_file)) << "a multi-chunk fault file is creatable";
        constexpr auto kMultiChunk = size_t{4096u};
        constexpr auto kMultiSize = size_t{16u} * 1024u;// four chunks
        auto multi_bytes = make_pattern(kMultiSize, 0x5a5aa5a5u);
        Buffer<float> multi_buffer = device.create_buffer<float>(kMultiSize / sizeof(float));
        staging_stream << multi_buffer.copy_from(luisa::span<const float>{
                              reinterpret_cast<const float *>(multi_bytes.data()),
                              kMultiSize / sizeof(float)})
                       << synchronize();
        if (multi_file) {
            // The fault hits the *second* host stage of this fresh stream, i.e. chunk 2
            // of 4 - neither the first nor the last chunk.
            set_env("LUISA_VK_DSTORAGE_FAULT_STAGE", "2");
            auto multi_stream = ext->create_dstorage_stream(DStorageStreamOption{
                .type = DStorageStreamType::Download,
                .download_staging_buffer_size = kMultiChunk,
                .download_chunk_size = kMultiChunk,
                .download_ring_slots = 1u});
            clear_env("LUISA_VK_DSTORAGE_FAULT_STAGE");
            expect(static_cast<bool>(multi_stream))
                << "a multi-chunk fault stream is creatable";
            if (multi_stream) {
                std::atomic_bool multi_reported{false};
                multi_stream.set_error_callback([&](const DStorageErrorRecord &) noexcept {
                                            multi_reported.store(true,
                                                                 std::memory_order_release);
                                        });
                DStorageDeviceView multi_source{multi_buffer};
                auto request = multi_file.append_from(multi_source);
                auto receipt = request.receipt;
                multi_stream << std::move(request.command) << synchronize();
                expect(receipt->failed())
                    << "a middle-chunk failure fails the append receipt";
                expect(!receipt->complete());
                expect(multi_reported.load(std::memory_order_acquire))
                    << "a middle-chunk failure reaches the installed handler";
                auto multi_info = ext->query_dstorage_file_info(multi_file);
                expect(multi_info.growth_failed)
                    << "a middle chunk of a growing request poisons growth";
                expect(multi_info.committed_logical_size == 0u)
                    << "the committed watermark never advances over a hole";
                expect(multi_stream.query_queue_status().pending_requests == 0u)
                    << "a failed multi-chunk request still retires its backlog";
                multi_stream.set_error_callback(nullptr);
            }
            // The reservation made the whole range *addressable* (`prepare_capacity`), so
            // the file may already be `kMultiSize` bytes; what matters is that no later
            // chunk published its payload: everything after the failed chunk is still the
            // zero the OS produced, and only the chunks before the failure carry data.
            auto multi_out = read_host_file(multi_path);
            expect(multi_out.size() == kMultiSize)
                << "the reservation sizes the addressable range, never the committed one";
            if (multi_out.size() == kMultiSize) {
                expect(bytes_equal(luisa::span<const uint8_t>{multi_out.data(), kMultiChunk},
                                   luisa::span<const uint8_t>{multi_bytes.data(), kMultiChunk}))
                    << "the chunk that published before the failure is exact";
                auto later_chunks_are_zero = true;
                for (auto i = kMultiChunk; i < kMultiSize; ++i) {
                    if (multi_out[i] != 0u) {
                        later_chunks_are_zero = false;
                        break;
                    }
                }
                expect(later_chunks_are_zero)
                    << "no chunk after the failed one publishes its bytes";
            }
        }
    }

    // ---- 8v. an event destroyed immediately after signal(), in a loop -----
    // The publication worker defers the signal, the retirement entries carry the
    // event's wait token, and `~Event` takes that token's lock around its final
    // signaled-value wait *and* the timeline destruction.  Looping it under
    // LUISA_VULKAN_VALIDATION makes the ordering observable: a signal issued after the
    // snapshot used to destroy a semaphore a submitted batch still signalled.
    if (requested_backend == "vk") {
        auto stress_path = temp_path("lc_dstorage_download_event_stress.bin");
        auto stress_file = ext->create_dstorage_file(stress_path.string(), 4096u);
        expect(static_cast<bool>(stress_file)) << "an event-stress file is creatable";
        if (stress_file) {
            constexpr auto kStressIterations = 128u;
            for (auto i = 0u; i < kStressIterations; ++i) {
                auto event = device.create_event();
                // `view()` takes element counts, so 1024 floats are the 4096 bytes of
                // the fixed destination.
                auto command = DStorageDeviceView{buffer.view(0u, 1024u)}
                                   .copy_to(stress_file.view());
                stream << std::move(command) << event.signal();
                // `event` dies here, while its deferred signal is still queued.
            }
            stream << synchronize();
            auto stress_bytes = read_host_file(stress_path);
            expect(stress_bytes.size() == 4096u &&
                   std::memcmp(stress_bytes.data(), pattern.data(), 4096u) == 0)
                << "every immediate-destruction iteration still published its bytes";
        }
    }

    // ---- 8w. a queued unmap cannot release tiles a submitted copy reads ---
    // The sparse download keeps its read-only residency transaction (and therefore the
    // device-wide sparse registry lock) until the copy's fence completed, exactly like
    // the sparse-binding path.  An unmap queued right after the encode therefore cannot
    // commit while the GPU is still reading the tiles: this row must neither deadlock
    // nor lose a byte.
    if (requested_backend == "vk" && caps.supports_sparse_download) {
        auto race_image = device.create_sparse_image<float>(
            PixelStorage::FLOAT1, 512u, 512u, 1u);
        expect(static_cast<bool>(race_image)) << "a sparse race image is creatable";
        if (race_image) {
            auto tile = race_image.tile_size();
            auto stride = race_image.tile_size_bytes();
            auto grid = uint2{(512u + tile.x - 1u) / tile.x,
                              (512u + tile.y - 1u) / tile.y};
            auto tiles = size_t{grid.x} * grid.y;
            expect(tiles >= 4u) << "the raced box spans several tile windows";
            auto heap = device.allocate_sparse_texture_heap(stride * tiles);
            expect(static_cast<bool>(heap)) << "a sparse race heap is allocatable";
            if (heap) {
                submit_sparse_update(
                    staging_stream,
                    race_image.map_tile(uint2{0u, 0u}, grid, 0u, heap));
                luisa::vector<float> race_texels(size_t{512u} * 512u);
                for (auto i = 0u; i < race_texels.size(); ++i) {
                    race_texels[i] = static_cast<float>(i) * 0.5f - 7.0f;
                }
                staging_stream << race_image.copy_from(uint2{0u, 0u}, grid, 0u,
                                                       race_texels.data())
                               << synchronize();
                auto view = DStorageDeviceView::tiles(race_image, uint2{0u, 0u}, grid, 0u);
                luisa::vector<uint8_t> race_packed(
                    view.required_destination_size_bytes(), kPoison);
                auto const chunk = std::max<size_t>(stride, 4096u);
                auto race_stream = ext->create_dstorage_stream(DStorageStreamOption{
                    .type = DStorageStreamType::Download,
                    .download_staging_buffer_size = chunk,
                    .download_chunk_size = chunk,
                    .download_ring_slots = 1u});
                expect(static_cast<bool>(race_stream))
                    << "a sparse race stream is creatable";
                if (race_stream) {
                    // Encoded (and submitted) but not synchronized: the unmap below is
                    // queued while the copy may still be reading the tiles.
                    auto command = view.copy_to(race_packed.data(), race_packed.size());
                    race_stream << std::move(command);
                    submit_sparse_update(
                        staging_stream,
                        race_image.unmap_tile(uint2{0u, 0u}, grid, 0u));
                    race_stream << synchronize();
                    auto const unit = sizeof(float);
                    auto const native_row = size_t{tile.x} * unit;
                    auto const tight_row = dstorage_texture_tight_row_pitch(
                        PixelStorage::FLOAT1, 512u);
                    auto const *loaded = reinterpret_cast<const uint8_t *>(race_texels.data());
                    auto race_ok = true;
                    for (auto ty = 0u; ty < grid.y; ++ty) {
                        for (auto tx = 0u; tx < grid.x; ++tx) {
                            auto ordinal = size_t{ty} * grid.x + tx;
                            auto ox = tx * tile.x;
                            auto oy = ty * tile.y;
                            auto w = std::min(tile.x, 512u - ox);
                            auto h = std::min(tile.y, 512u - oy);
                            auto const *out = race_packed.data() +
                                              ordinal * view.sparse_layout().tile_size_bytes;
                            for (auto row = 0u; row < h; ++row) {
                                auto const *want = loaded +
                                                   (size_t{oy + row} * tight_row +
                                                    size_t{ox} * unit);
                                if (std::memcmp(out + size_t{row} * native_row, want,
                                                size_t{w} * unit) != 0) {
                                    race_ok = false;
                                }
                            }
                        }
                    }
                    expect(race_ok)
                        << "a copy whose residency was proven through its fence is exact "
                           "even with an unmap queued right behind it";
                }
            }
        }
    }


    // ---- 9. negative capability checks ------------------------------------
    // Creating a stream with an unsupported option is a fatal contract error in
    // `Device::create_dstorage_stream()`, so the documented rejection is observed
    // through the same generic guard the frontend runs (and through the reported
    // capabilities), not by aborting this process.
    expect(!dstorage_stream_option_error(DStorageStreamOption{
                                             .type = DStorageStreamType::Download,
                                             .download_file_io_mode = DStorageFileIOMode::Native},
                                         caps)
                .empty())
        << "a forced Native download stream must fail closed";
    expect(!dstorage_stream_option_error(DStorageStreamOption{
                                             .type = DStorageStreamType::Download,
                                             .require_hardware_direct_io = true},
                                         caps)
                .empty())
        << "require_hardware_direct_io must fail without a native engine";
    // A forced upload `HostStaged` request is legal exactly on a backend that
    // advertises the staged upload ring (Vulkan does, CUDA does not).
    expect(dstorage_stream_option_error(
               DStorageStreamOption{
                   .type = DStorageStreamType::Upload,
                   .upload_file_io_mode = DStorageUploadFileIOMode::HostStaged},
               caps)
               .empty() == caps.supports_upload_host_staged_io)
        << "a forced upload HostStaged request follows the advertised capability";
    expect(dstorage_stream_option_error(DStorageStreamOption{
                                            .type = DStorageStreamType::Download},
                                        caps)
               .empty())
        << "the staged Auto/HostStaged download options stay legal";
    expect(caps.supports_download)
        << "the backend reports Download as supported";
    // Sparse download is claimed exactly where a real route exists (the rows above
    // prove the route on Vulkan); a backend that does not claim it must reject a
    // sparse-tile request instead of producing bytes.
    if (requested_backend != "vk" && requested_backend != "dx") {
        expect(!caps.supports_sparse_download);
    }

    // Legacy read-only opening is untouched: an empty file is still invalid.
    auto empty_path = temp_path("lc_dstorage_download_empty.bin");
    write_host_file(empty_path, luisa::span<const uint8_t>{});
    auto empty_file = ext->open_dstorage_file(empty_path.string());
    expect(!empty_file) << "open_file(path) still rejects an empty file";

    // A writable open of an existing file keeps its bytes readable through the
    // positional route and is never mapped as a whole file.
    auto readwrite = ext->open_dstorage_file(
        fixed_path.string(),
        DStorageFileOpenOption{.allow_full_mmap = true,
                               .access = DStorageFileAccess::ReadWrite});
    expect(static_cast<bool>(readwrite)) << "a ReadWrite open is granted";
    if (readwrite) {
        expect(readwrite.access() == DStorageFileAccess::ReadWrite);
        auto file_info = ext->query_dstorage_file_info(readwrite);
        expect(!file_info.hardware_direct_upload);
        expect(!file_info.route_limited_by_mapping_coherence);
    }

      // ---- 10. phase05 corrections -----------------------------------------
      // Every row below covers a defect the independent reviews found in the
      // first candidate; they are grouped so the DirectX-only routes do not
      // change the shared matrix.
      if (requested_backend == "dx") {
          // (a) A backend-owned `Download` range is produced by the GPU only.
          // The readback mapping is CPU-read-only, so the direct 256-aligned
          // texture route *and* the tight/block-compressed staged routes (a
          // CPU-writable bounce plus a GPU fix-up copy) have to publish the
          // exact external layout without a single CPU write into that mapping.
          {
              constexpr auto width = 64u;// FLOAT4: a 1024 byte tight row
              constexpr auto height = 8u;
              luisa::vector<float> texels(size_t{width} * height * 4u);
              for (auto i = 0u; i < texels.size(); ++i) {
                  texels[i] = static_cast<float>(i) * 0.25f - 7.0f;
              }
              auto image = device.create_image<float>(
                  PixelStorage::FLOAT4, width, height);
              staging_stream << image.copy_from(luisa::span<const float>{
                                    texels.data(), texels.size()})
                             << synchronize();
              auto expected = expected_texture_bytes(
                  luisa::span<const uint8_t>{
                      reinterpret_cast<const uint8_t *>(texels.data()),
                      texels.size() * sizeof(float)},
                  PixelStorage::FLOAT4, width, height,
                  DStorageTextureLayout::RowPitchAligned256);
              auto owned = ext->allocate_dstorage_host_memory(
                  expected.size(),
                  DStorageHostMemoryOption{
                      .usage = DStorageHostMemoryUsage::Download});
              expect(static_cast<bool>(owned))
                  << "a texture-sized Download range is allocatable";
              if (owned) {
                  DStorageDeviceView source{image,
                                            DStorageTextureLayout::RowPitchAligned256,
                                            0u, 0u};
                  auto command = source.copy_to(owned);
                  stream << std::move(command) << synchronize();
                  auto *got = static_cast<const uint8_t *>(owned.native_handle());
                  expect(got != nullptr &&
                         std::memcmp(got, expected.data(), expected.size()) == 0)
                      << "a 256-aligned texture must reach an owned readback "
                         "range through the GPU (direct route)";
              }
          }
          // Tight FLOAT1 rows (240 bytes) cannot be described by a placed
          // footprint, so this is the staged re-pitch route into an owned range.
          {
              constexpr auto width = 60u;
              constexpr auto height = 33u;
              luisa::vector<float> texels(size_t{width} * height);
              for (auto i = 0u; i < texels.size(); ++i) {
                  texels[i] = static_cast<float>(i) * 0.75f - 3.0f;
              }
              auto image = device.create_image<float>(
                  PixelStorage::FLOAT1, width, height);
              staging_stream << image.copy_from(luisa::span<const float>{
                                    texels.data(), texels.size()})
                             << synchronize();
              auto expected = expected_texture_bytes(
                  luisa::span<const uint8_t>{
                      reinterpret_cast<const uint8_t *>(texels.data()),
                      texels.size() * sizeof(float)},
                  PixelStorage::FLOAT1, width, height,
                  DStorageTextureLayout::Tight);
              auto owned = ext->allocate_dstorage_host_memory(
                  expected.size(),
                  DStorageHostMemoryOption{
                      .usage = DStorageHostMemoryUsage::Download});
              expect(static_cast<bool>(owned))
                  << "a tight-layout Download range is allocatable";
              if (owned) {
                  DStorageDeviceView source{image, DStorageTextureLayout::Tight,
                                            0u, 0u};
                  auto command = source.copy_to(owned);
                  stream << std::move(command) << synchronize();
                  auto *got = static_cast<const uint8_t *>(owned.native_handle());
                  expect(got != nullptr &&
                         std::memcmp(got, expected.data(), expected.size()) == 0)
                      << "a tight texture row must be re-pitched into an owned "
                         "range through the bounce + GPU fix-up (padding zeros "
                         "included)";
              }
          }
          // A BC7 plane whose height is not a multiple of the block height has an
          // external tail that the native copy does not establish: it must be
          // zeroed by the GPU (owned destinations never take a CPU zero-fill).
          {
              constexpr auto width = 100u;
              constexpr auto height = 62u;
              auto tight_row = dstorage_texture_tight_row_pitch(
                  PixelStorage::BC7, width);
              auto rows = dstorage_texture_row_count(PixelStorage::BC7, height);
              luisa::vector<uint8_t> blocks(tight_row * rows);
              for (auto i = 0u; i < blocks.size(); ++i) {
                  blocks[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xffu);
              }
              auto image = device.create_image<float>(
                  PixelStorage::BC7, width, height);
              staging_stream << image.copy_from(luisa::span<const uint8_t>{
                                    blocks.data(), blocks.size()})
                             << synchronize();
              auto expected = expected_texture_bytes(
                  luisa::span<const uint8_t>{blocks.data(), blocks.size()},
                  PixelStorage::BC7, width, height,
                  DStorageTextureLayout::Tight);
              // The final block row covers texel rows 60..63 while the image is
              // only 62 texels high: the native copy cannot describe a partial
              // block row, so the external layout must leave that whole row zero.
              auto const block_row_bytes = dstorage_texture_tight_row_pitch(
                  PixelStorage::BC7, width);
              std::fill(expected.begin() + static_cast<std::ptrdiff_t>(
                                                (rows - 1u) * block_row_bytes),
                        expected.end(), 0u);
              auto owned = ext->allocate_dstorage_host_memory(
                  expected.size(),
                  DStorageHostMemoryOption{
                      .usage = DStorageHostMemoryUsage::Download});
              expect(static_cast<bool>(owned))
                  << "a block-compressed Download range is allocatable";
              if (owned) {
                  DStorageDeviceView source{image, DStorageTextureLayout::Tight,
                                            0u, 0u};
                  auto command = source.copy_to(owned);
                  stream << std::move(command) << synchronize();
                  auto *got = static_cast<const uint8_t *>(owned.native_handle());
                  expect(got != nullptr &&
                         std::memcmp(got, expected.data(), expected.size()) == 0)
                      << "a block-compressed edge download into an owned range "
                         "must zero the block-row tail on the GPU";
              }
          }
          // (b) An owned destination destroyed right after submission stays alive
          // through the engine's own retain: the host stage must never write into
          // a block the caller already freed (a same-size allocation is likely to
          // reuse it, so its poison pattern would be corrupted).
          {
              constexpr auto size = size_t{128u} * 1024u;
              auto early_pattern = make_pattern(size, 0x147u);
              Buffer<float> early_buffer =
                  device.create_buffer<float>(size / sizeof(float));
              staging_stream << early_buffer.copy_from(luisa::span<const float>{
                                    reinterpret_cast<const float *>(
                                        early_pattern.data()),
                                    size / sizeof(float)})
                             << synchronize();
              auto doomed = ext->allocate_dstorage_host_memory(
                  size, DStorageHostMemoryOption{
                            .usage = DStorageHostMemoryUsage::Bidirectional});
              expect(static_cast<bool>(doomed))
                  << "a bidirectional owned range is allocatable";
              if (doomed) {
                  {
                      DStorageDeviceView source{early_buffer};
                      auto command = source.copy_to(doomed);
                      stream << std::move(command);
                  }
                  // Drop the caller's reference to the destination block: the
                  // engine's own retain is now the only thing that keeps it alive
                  // until the host stage retired.
                  doomed = ext->allocate_dstorage_host_memory(
                      size, DStorageHostMemoryOption{
                                .usage = DStorageHostMemoryUsage::Bidirectional});
                  auto reused = ext->allocate_dstorage_host_memory(
                      size, DStorageHostMemoryOption{
                                .usage = DStorageHostMemoryUsage::Bidirectional});
                  expect(static_cast<bool>(reused))
                      << "a same-size range is allocatable after the drop";
                  if (reused) {
                      std::memset(reused.native_handle(), kPoison, size);
                  }
                  stream << synchronize();
                  auto intact = true;
                  if (reused) {
                      auto *p = static_cast<const uint8_t *>(reused.native_handle());
                      for (auto i = 0u; i < size; ++i) {
                          if (p[i] != kPoison) {
                              intact = false;
                              break;
                          }
                      }
                  }
                  expect(intact)
                      << "the early-destroyed destination must be retained by the "
                         "engine until its host stage retired (the reused block "
                         "kept its poison)";
              }
          }
  }
      if (requested_backend == "dx") {
          // (e) Block-compressed sparse resources are creatable: the planner
          // converts its per-block table to the texel shape GetResourceTiling
          // reports, and the volume check stays block based.
          auto bc1 = device.create_sparse_image<float>(
              PixelStorage::BC1, 1024u, 1024u, 1u);
          expect(static_cast<bool>(bc1))
              << "a BC1 sparse image is creatable (block/texel units)";
          if (bc1) {
              expect(bc1.tile_size_bytes() != 0u);
              expect(bc1.tile_size().x != 0u && bc1.tile_size().y != 0u)
                  << "the BC1 tile shape is a texel shape";
          }
          auto bc7 = device.create_sparse_image<float>(
              PixelStorage::BC7, 1024u, 1024u, 1u);
          expect(static_cast<bool>(bc7))
              << "a BC7 sparse image is creatable (block/texel units)";
          if (bc7) {
              expect(bc7.tile_size_bytes() != 0u);
              expect(bc7.tile_size().x != 0u && bc7.tile_size().y != 0u)
                  << "the BC7 tile shape is a texel shape";
          }
      }
#if defined(_WIN32)
      // ---- 11. DirectX event/publication ordering --------------------------
      // The rows below pin the two-producer `LCEvent` contract (GPU public fence vs
      // host-only publication fence) down; they need the DirectX backend, so they
      // never alter the shared CUDA/Vulkan matrix.
      if (requested_backend == "dx") {
          // Plan 05 second corrective pass (review findings): record-retirement
          // races, multi-band texture rows, host-only dispatches, re-entrant
          // submits, wait-before-signal and the sparse tile-shape planner.
          test_dx_phase05_corrections(device, ext, staging_stream);
          test_dx_event_publication(device, ext, staging_stream);
          test_dx_growth_and_sparse(device, ext, staging_stream, stream);
          // Plan 05 section 6: the asynchronous (IOCP) file-output pipeline, its
          // host-stage fault injection and its delayed-write progress contract.
          test_dx_async_file_io(device, ext, staging_stream);
      }
#endif
    // ---- 12. phase07 performance diagnostics ------------------------------
    // These rows only read the public by-value report plus the two creation-scoped
    // backend controls; they never change a row above and run on every backend that
    // implements the staged download engine.
    test_download_stream_counters(device, ext, requested_backend, staging_stream);
    if (requested_backend == "cuda") {
        test_cuda_multwindow_pinned_texture(device, ext, staging_stream);
    }
    if (dstorage_diag_env_supported(requested_backend)) {
        test_download_serial_schedule(device, ext, requested_backend, staging_stream);
        test_download_delay_injection(device, ext, requested_backend, staging_stream);
    } else {
        LUISA_INFO("Skipping the diagnostic schedule/delay rows: backend '{}' does not "
                   "implement LUISA_<BACKEND>_DSTORAGE_SCHEDULE / _DELAY_US.",
                   requested_backend);
    }
#if defined(_WIN32)
    // DirectX same-stream independence of an injected file stage (the raw publica-
    // tion of a later request must not wait for a delayed file write of the same
    // stream, while the ordered publication of that stream still does).
    if (requested_backend == "dx") {
        test_dx_download_delay_independence(device, ext, staging_stream);
    }
#endif
    LUISA_INFO("Direct-storage download test finished on '{}'.", device.backend_name());
}

}// namespace

#if defined(_WIN32)
  /// Download-only run of the DirectStorage-absent proof
  /// (`LUISA_DX_DSTORAGE_DOWNLOAD_ONLY_NO_DLL=1`): a `Download` stream and a
  /// download-created file must work without `dstorage.dll`/`dstoragecore.dll`
  /// being loaded at all.  It is an explicit mode instead of a weakened upload
  /// assertion in the normal run.
  void run_download_only_no_dll(Device &device) noexcept {
      auto *ext = &device;
      expect(ext != nullptr) << "the device exposes direct storage";
      if (ext == nullptr) { return; }
      auto caps = ext->query_dstorage_capabilities();
      expect(caps.supports_download) << "download stays supported without the runtime";
      if (auto *module = ::GetModuleHandleW(L"dstorage.dll")) {
          (void)module;
          expect(false) << "dstorage.dll must not be loaded by a download-only run";
      }
      if (auto *module = ::GetModuleHandleW(L"dstoragecore.dll")) {
          (void)module;
          expect(false) << "dstoragecore.dll must not be loaded by a download-only run";
      }
      auto path = temp_path("lc_dstorage_download_no_dll.bin");
      constexpr auto size = size_t{256u} * 1024u;
      auto pattern = make_pattern(size, 0x33u);
      Buffer<float> buffer = device.create_buffer<float>(size / sizeof(float));
      auto staging = device.create_stream(StreamTag::COPY);
      staging << buffer.copy_from(luisa::span<const float>{
                    reinterpret_cast<const float *>(pattern.data()),
                    size / sizeof(float)})
              << synchronize();
      auto stream = ext->create_dstorage_stream(
          DStorageStreamOption{.type = DStorageStreamType::Download});
      expect(static_cast<bool>(stream))
          << "a download stream is creatable without the runtime";
      if (!stream) { return; }
      auto file = ext->create_dstorage_file(path.string(), size);
      expect(static_cast<bool>(file))
          << "a download-created file needs no DirectStorage runtime";
      if (!file) { return; }
      {
          DStorageDeviceView source{buffer};
          stream << source.copy_to(file.view()) << synchronize();
      }
      expect(bytes_equal(read_host_file(path), pattern))
          << "the download-only route produces the exact bytes";
      expect(::GetModuleHandleW(L"dstorage.dll") == nullptr)
          << "the download route never loaded dstorage.dll";
      expect(::GetModuleHandleW(L"dstoragecore.dll") == nullptr)
          << "the download route never loaded dstoragecore.dll";
  }
#endif

int main(int argc, char *argv[]) {
    // Resolve the executable before anything else: the fail-closed child processes
    // have to be spawned by absolute path (see `negative_case_rejected`).
    g_executable_path = resolve_executable_path(argc > 0 ? argv[0] : nullptr);
    // `--validation` runs everything through the validation-layer device and is
    // *forwarded* to every child process, so the direction guard is verified behind
    // the layer and on the raw backend.  The default is the raw backend; the
    // environment variable is deliberately not used here, because this helper's
    // explicit overload does not read it (see the test skill).
    auto enable_validation = false;
    luisa::string negative_case;
    for (auto i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--validation") == 0) {
            enable_validation = true;
        } else if (std::strcmp(argv[i], kNegativeFlag) == 0 && i + 1 < argc) {
            negative_case = argv[++i];
        }
    }
    auto dc = luisa::test::create_device_from_ut(argc, argv, nullptr, enable_validation);
    if (!dc) { return 0; }
    auto &device = dc->device;
    if (!negative_case.empty()) {
        // Child mode: perform only the operation that must be rejected.
        auto *ext = &device;
        if (ext == nullptr) {
            LUISA_ERROR("negative case '{}': backend '{}' has no direct storage.",
                        negative_case, argc > 1 && argv[1] != nullptr ? argv[1] : "");
        }
        run_download_negative_case(device, *ext, negative_case);
        return 0;
    }
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
#if defined(_WIN32)
    if (auto *mode = std::getenv("LUISA_DX_DSTORAGE_DOWNLOAD_ONLY_NO_DLL");
        mode != nullptr && mode[0] == '1' && mode[1] == '\0' &&
        argc > 1 && argv[1] != nullptr &&
        luisa::string_view{argv[1]} == "dx") {
        run_download_only_no_dll(device);
        return 0;
    }
#endif
    auto requested_backend = argc > 1 && argv[1] != nullptr
                                  ? luisa::string_view{argv[1]}
                                  : luisa::string_view{};
    if (enable_validation) {
        LUISA_INFO("Direct-storage download test running with the validation layer enabled.");
    }
    test_download(device, requested_backend, enable_validation);
    if (auto *ext = &device; ext != nullptr) {
        // Every rejection below is fatal by contract, so it is observed from a child
        // process instead of aborting this (already large) suite.
        test_negative_download_cases(*ext, requested_backend, enable_validation,
                                     ext->query_dstorage_capabilities());
    }
#if defined(_WIN32)
    // The DirectX <-> CUDA timeline-event round trip needs a CUDA device next to the
    // DirectX one, so it runs here where the context is available (and never on the
    // shared CUDA/Vulkan matrix).
    test_dx_cuda_interop_timeline(device, dc->context, requested_backend);
#endif
    return 0;
}
