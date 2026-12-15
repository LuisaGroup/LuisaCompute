// Test for platform utilities.
// Covers: current_executable_path, env_separator, aligned_alloc/free,
//         pagesize, dynamic_module_prefix/extension, dynamic_module_name.

#include "ut/ut.hpp"

#include <atomic>
#include <cassert>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <thread>
#include <vector>
#include <luisa/core/platform.h>
#include <luisa/core/logging.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#ifdef LUISA_DISABLE_WIN_MESSAGE_BOX
#include <crtdbg.h>
#endif
#else
#include <fcntl.h>
#include <unistd.h>
#endif

using namespace boost::ut;
using namespace boost::ut::literals;

// ---- current_executable_path ----

// ---- env_separator ----

// ---- dynamic_module_name ----

// ---- aligned_alloc / aligned_free ----

// ---- pagesize ----

// ---- cpu_name ----

// ---- backtrace ----

void reg_exe_path() {

    "current_executable_path"_test = [] {
        auto path = luisa::current_executable_path();
        expect(!path.empty()) << "executable path should not be empty";
        // path should contain the test executable name
        LUISA_INFO("Executable path: {}", path);
    };
}

void reg_env_separator() {

    "env_separator"_test = [] {
        char sep = luisa::env_separator();
#ifdef _WIN32
        expect(sep == ';') << "env separator on Windows should be ';'";
#else
        expect(sep == ':') << "env separator on POSIX should be ':'";
#endif
    };
}

void reg_process_environment() {

    "process_environment_changes_and_owned_values"_test = [] {
        constexpr auto name = "LUISA_TEST_PLATFORM_PROCESS_ENVIRONMENT";
        auto set_value = [](const char *key, const char *value) noexcept {
#ifdef _WIN32
            return SetEnvironmentVariableA(key, value) != 0 ||
                   (value == nullptr && GetLastError() == ERROR_ENVVAR_NOT_FOUND);
#else
            return value == nullptr ? unsetenv(key) == 0 : setenv(key, value, 1) == 0;
#endif
        };
        struct RestoreEnvironment {
            const char *name;
            decltype(set_value) set;
            luisa::optional<luisa::string> previous;
            ~RestoreEnvironment() noexcept {
                static_cast<void>(set(name, previous ? previous->c_str() : nullptr));
            }
        } restore{name, set_value, luisa::get_environment_variable(name)};

        // These writes deliberately bypass the core DLL's CRT environment.
        expect(set_value(name, nullptr));
        expect(!luisa::get_environment_variable(name));
        expect(set_value(name, ""));
        auto empty = luisa::get_environment_variable(name);
        expect(empty.has_value());
        if (empty) { expect(empty->empty()); }

        expect(set_value(name, "first"));
        auto first = luisa::get_environment_variable(name);
        expect(first.has_value());
        if (first) { expect(static_cast<bool>(*first == "first")); }

        auto long_value = luisa::string(4096u, 'x');
        long_value.back() = 'y';
        expect(set_value(name, long_value.c_str()));
        auto grown = luisa::get_environment_variable(name);
        expect(grown.has_value());
        if (grown) { expect(static_cast<bool>(*grown == long_value)); }
        if (first) { expect(static_cast<bool>(*first == "first")); }

        expect(set_value(name, "short"));
        auto shortened = luisa::get_environment_variable(name);
        expect(shortened.has_value());
        if (shortened) { expect(static_cast<bool>(*shortened == "short")); }
        expect(set_value(name, nullptr));
        expect(!luisa::get_environment_variable(name));
        if (grown) { expect(static_cast<bool>(*grown == long_value)); }
    };
}

void reg_dynamic_module_name() {

    "dynamic_module_name_composition"_test = [] {
        auto name = luisa::dynamic_module_name("test_module");
        expect(!name.empty()) << "dynamic_module_name should return non-empty string";
#ifdef _WIN32
        expect(static_cast<bool>(name == "test_module.dll"))
            << "Windows: expected 'test_module.dll' but got '" << name.c_str() << "'";
#elif defined(__APPLE__)
        expect(static_cast<bool>(name == "libtest_module.so"))
            << "macOS: expected 'libtest_module.so' but got '" << name.c_str() << "'";
#else
        expect(static_cast<bool>(name == "libtest_module.so"))
            << "Linux: expected 'libtest_module.so' but got '" << name.c_str() << "'";
#endif
    };
}

void reg_aligned_alloc_basic() {

    "aligned_alloc_basic"_test = [] {
        void *p = luisa::aligned_alloc(16u, 128u);
        expect(static_cast<bool>(p != nullptr)) << "aligned_alloc should return non-null";
        // verify alignment
        auto addr = reinterpret_cast<uintptr_t>(p);
        expect((addr % 16u) == 0u) << "pointer should be aligned to 16 bytes";

        // write/read to verify usable memory
        std::memset(p, 0xAB, 128u);
        expect(static_cast<unsigned char *>(p)[0] == 0xABu);
        expect(static_cast<unsigned char *>(p)[127] == 0xABu);

        luisa::aligned_free(p);
    };
}

void reg_aligned_alloc_various_alignments() {

    "aligned_alloc_various_alignments"_test = [] {
        for (size_t align : {8u, 16u, 32u, 64u, 128u, 256u}) {
            void *p = luisa::aligned_alloc(align, 256u);
            expect(static_cast<bool>(p != nullptr));
            auto addr = reinterpret_cast<uintptr_t>(p);
            expect((addr % align) == 0u)
                << "pointer should be aligned to " << align << " bytes";
            luisa::aligned_free(p);
        }
    };
}

void reg_aligned_free_null() {

    "aligned_free_null"_test = [] {
        // Freeing null should be safe
        luisa::aligned_free(nullptr);
        expect(true);
    };
}

void reg_pagesize() {

    "pagesize"_test = [] {
        auto ps = luisa::pagesize();
        expect(ps > 0u) << "pagesize must be positive";
        // pagesize should be a power of 2
        expect((ps & (ps - 1u)) == 0u) << "pagesize should be a power of 2";
        // Common page sizes are 4K, 16K, 64K
        expect(ps >= 4096u) << "pagesize should be at least 4096";
        LUISA_INFO("Page size: {} bytes", ps);
    };
}

void reg_cpu_name() {

    "cpu_name"_test = [] {
        auto name = luisa::cpu_name();
        expect(!name.empty()) << "cpu_name should not be empty";
        LUISA_INFO("CPU name: {}", name);
    };
}

void reg_backtrace() {

    "backtrace"_test = [] {
        auto trace = luisa::backtrace();
#if defined(_WIN32) && defined(NDEBUG)
        // Windows release builds deliberately omit stack-trace collection.
        expect(trace.empty()) << "Windows release backtrace should be empty";
#else
        // Should have at least one frame (this function)
        expect(!trace.empty()) << "backtrace should return at least one frame";
#endif
        // Each frame should have a non-zero address
        for (const auto &item : trace) {
            expect(item.address != 0u);
        }
    };
}

#if defined(_WIN32) && defined(LUISA_DISABLE_WIN_MESSAGE_BOX)
namespace {

bool run_fatal_child(const char *flag) noexcept {
    char exe_path[MAX_PATH]{};
    auto n = ::GetModuleFileNameA(nullptr, exe_path, static_cast<DWORD>(sizeof(exe_path)));
    if (n == 0u || n >= sizeof(exe_path)) { return false; }

    auto cmd = luisa::format("\"{}\" {}", exe_path, flag);
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    HANDLE nul = ::CreateFileA(
        "NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
        nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (nul != INVALID_HANDLE_VALUE) {
        ::SetHandleInformation(nul, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
        si.hStdOutput = nul;
        si.hStdError = nul;
        si.hStdInput = ::GetStdHandle(STD_INPUT_HANDLE);
    }

    PROCESS_INFORMATION pi{};
    BOOL created = ::CreateProcessA(
        nullptr, cmd.data(), nullptr, nullptr,
        nul != INVALID_HANDLE_VALUE ? TRUE : FALSE,
        CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    if (nul != INVALID_HANDLE_VALUE) { ::CloseHandle(nul); }
    if (!created) { return false; }

    DWORD wait = ::WaitForSingleObject(pi.hProcess, 15000u);
    DWORD exit_code = 0u;
    bool ok = false;
    if (wait == WAIT_OBJECT_0 && ::GetExitCodeProcess(pi.hProcess, &exit_code)) {
        ok = (exit_code != 0u);
    } else {
        ::TerminateProcess(pi.hProcess, 1u);
    }
    ::CloseHandle(pi.hThread);
    ::CloseHandle(pi.hProcess);
    return ok;
}

}// namespace
#endif

void reg_disable_message_box() {
#if defined(_WIN32) && defined(LUISA_DISABLE_WIN_MESSAGE_BOX)
    "win_disable_message_box_startup_and_hooks"_test = [] {
        // Verify early CRT startup hook (.CRT$XCB) already ran before main().
        auto err_mode = ::GetErrorMode();
        constexpr UINT kExpectedErrMode =
            SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX;
        expect((err_mode & kExpectedErrMode) == kExpectedErrMode);
        expect(_set_error_mode(_REPORT_ERRMODE) == _OUT_TO_STDERR);
        auto abort_flags = _set_abort_behavior(0u, 0u);
        expect((abort_flags & (_WRITE_ABORT_MSG | _CALL_REPORTFAULT)) == 0u);
#ifdef _DEBUG
        expect(_CrtSetReportMode(_CRT_WARN, _CRTDBG_REPORT_MODE) == _CRTDBG_MODE_FILE);
        expect(_CrtSetReportMode(_CRT_ERROR, _CRTDBG_REPORT_MODE) == _CRTDBG_MODE_FILE);
        expect(_CrtSetReportMode(_CRT_ASSERT, _CRTDBG_REPORT_MODE) == _CRTDBG_MODE_FILE);

        // Even if a third-party module resets report mode to WNDW, both narrow
        // and wide report hooks must swallow the dialog without blocking.
        _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_WNDW);
        expect(_CrtDbgReport(_CRT_ASSERT, __FILE__, __LINE__, nullptr,
                             "test_platform narrow crt report") == 0);
        expect(_CrtDbgReportW(_CRT_ASSERT, L"test_platform.cpp", __LINE__, nullptr,
                              L"test_platform wide crt report") == 0);

        // Calling disable_message_box() again must re-assert file report mode
        // without double-installing hooks.
        luisa::platform::disable_message_box();
        expect(_CrtSetReportMode(_CRT_ASSERT, _CRTDBG_REPORT_MODE) == _CRTDBG_MODE_FILE);
#endif
        expect(run_fatal_child("--child-abort"))
            << "std::abort() in child process must exit non-zero without a message box";
        expect(run_fatal_child("--child-invalid-param"))
            << "invalid CRT parameter in child process must exit non-zero without a message box";
#ifndef NDEBUG
        expect(run_fatal_child("--child-assert"))
            << "assert(false) in child process must exit non-zero without a message box";
#endif
    };
#endif
}

namespace {

constexpr size_t kCfrTestFileBytes = 8u * 1024u * 1024u;

uint8_t cfr_expected_byte(uint64_t pos) noexcept {
    auto const word_index = static_cast<uint32_t>(pos / 4u);
    auto const word = word_index * 2654435761u + 0x9e3779b9u;
    return static_cast<uint8_t>((word >> ((pos % 4u) * 8u)) & 0xffu);
}

bool cfr_create_pattern_file(std::filesystem::path const &path, size_t size) noexcept {
    std::ofstream out{path, std::ios::binary | std::ios::trunc};
    if (!out) { return false; }
    std::vector<uint8_t> buffer(1024u * 1024u);
    size_t written = 0u;
    while (written < size) {
        auto const chunk = std::min(buffer.size(), size - written);
        for (size_t i = 0u; i < chunk; ++i) {
            buffer[i] = cfr_expected_byte(static_cast<uint64_t>(written + i));
        }
        out.write(reinterpret_cast<char const *>(buffer.data()), static_cast<std::streamsize>(chunk));
        if (!out) { return false; }
        written += chunk;
    }
    return true;
}

bool cfr_verify_bytes(std::vector<std::byte> const &buffer, uint64_t offset) noexcept {
    for (size_t i = 0u; i < buffer.size(); ++i) {
        if (std::to_integer<uint8_t>(buffer[i]) != cfr_expected_byte(offset + i)) {
            return false;
        }
    }
    return true;
}

struct CfrTempFile {
    std::filesystem::path path;
    explicit CfrTempFile(std::wstring name) {
        auto const dir = std::filesystem::temp_directory_path();
        auto const pid = static_cast<unsigned long>(
#ifdef _WIN32
            ::GetCurrentProcessId()
#else
            ::getpid()
#endif
        );
        std::error_code ec;
        path = dir / std::filesystem::path{name + L"_" + std::to_wstring(pid) + L"_" + std::to_wstring(reinterpret_cast<uintptr_t>(this))};
        std::filesystem::remove(path, ec);
    }
    ~CfrTempFile() noexcept {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

luisa::string_view cfr_utf8_path(std::filesystem::path const &path, std::string &storage) {
    auto u8 = path.u8string();
#if defined(__cpp_char8_t)
    storage.assign(reinterpret_cast<char const *>(u8.data()), u8.size());
#else
    storage.assign(u8.data(), u8.size());
#endif
    return luisa::string_view{storage.data(), storage.size()};
}

void cfr_multithread_reader_test(luisa::platform::ConcurrentFileReader *reader, size_t file_size) {
    expect(static_cast<bool>(reader != nullptr));
    if (reader == nullptr) { return; }
    constexpr size_t kThreads = 8u;
    constexpr size_t kReadsPerThread = 64u;
    const size_t sizes[] = {1u, 37u, 4096u, 512u * 1024u, 1024u * 1024u};
    std::atomic<size_t> failures{0u};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (size_t t = 0u; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            std::mt19937_64 rng{0x9e3779b97f4a7c15ull + t};
            std::vector<std::byte> buffer(1024u * 1024u);
            for (size_t i = 0u; i < kReadsPerThread; ++i) {
                auto const size = sizes[i % (sizeof(sizes) / sizeof(sizes[0]))];
                auto const offset = rng() % (file_size - size + 1u);
                if (!luisa::platform::concurrent_file_reader_read(
                        reader, offset, buffer.data(), size)) {
                    failures.fetch_add(1u, std::memory_order_relaxed);
                    continue;
                }
                std::vector<std::byte> view(buffer.begin(), buffer.begin() + static_cast<ptrdiff_t>(size));
                if (!cfr_verify_bytes(view, offset)) {
                    failures.fetch_add(1u, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto &thread : threads) { thread.join(); }
    expect(failures.load() == 0u) << "concurrent positional reads failed verification";
}

void reg_concurrent_file_reader() {
    "concurrent_file_reader_basic_and_multithread"_test = [] {
        CfrTempFile temp{L"luisa_cfr_basic"};
        expect(cfr_create_pattern_file(temp.path, kCfrTestFileBytes))
            << "failed to create temp test file";
        std::string utf8_storage;
        auto utf8 = cfr_utf8_path(temp.path, utf8_storage);
        uint64_t size = 0u;
        auto *reader = luisa::platform::concurrent_file_reader_open(
            utf8, luisa::platform::ConcurrentFileReadHint::Default, 0u, &size);
        expect(static_cast<bool>(reader != nullptr));
        if (reader == nullptr) { return; }
        expect(size == kCfrTestFileBytes);
        expect(static_cast<bool>(luisa::platform::concurrent_file_reader_native_handle(reader) != nullptr));

        // Zero-size reads succeed without I/O.
        expect(luisa::platform::concurrent_file_reader_read(reader, 0u, nullptr, 0u));
        expect(luisa::platform::concurrent_file_reader_read(reader, kCfrTestFileBytes, nullptr, 0u));
        // Null reader and invalid parameters fail closed.
        uint32_t err = 0u;
        expect(!luisa::platform::concurrent_file_reader_read(nullptr, 0u, nullptr, 0u, &err));
#ifdef _WIN32
        expect(err != 0u);
#endif
        std::byte dummy{};
        err = 0u;
        expect(!luisa::platform::concurrent_file_reader_read(reader, 0u, nullptr, 4u, &err));
#ifdef _WIN32
        expect(err == ERROR_INVALID_PARAMETER);
#endif
        err = 0u;
        expect(!luisa::platform::concurrent_file_reader_read(reader, UINT64_MAX - 4u, &dummy, 16u, &err));
#ifdef _WIN32
        expect(err == ERROR_INVALID_PARAMETER);
#endif
        // Past-EOF read fails closed.
        err = 0u;
        expect(!luisa::platform::concurrent_file_reader_read(
            reader, kCfrTestFileBytes, &dummy, 16u, &err));
#ifdef _WIN32
        expect(err == ERROR_HANDLE_EOF);
#endif

        cfr_multithread_reader_test(reader, kCfrTestFileBytes);
        luisa::platform::concurrent_file_reader_destroy(reader);

        // Oversubscription: more threads than slots must still succeed byte-identically.
        uint64_t size2 = 0u;
        auto *small = luisa::platform::concurrent_file_reader_open(
            utf8, luisa::platform::ConcurrentFileReadHint::Random, 2u, &size2);
        expect(static_cast<bool>(small != nullptr));
        if (small != nullptr) {
            expect(size2 == kCfrTestFileBytes);
            std::atomic<size_t> failures{0u};
            std::atomic<uint32_t> ready{0u};
            std::vector<std::thread> threads;
            for (size_t t = 0u; t < 8u; ++t) {
                threads.emplace_back([&, t] {
                    std::vector<std::byte> buffer(64u * 1024u);
                    ready.fetch_add(1u, std::memory_order_release);
                    while (ready.load(std::memory_order_acquire) < 8u) {}
                    for (size_t i = 0u; i < 32u; ++i) {
                        auto const offset = (t * 131071u + i * 65537u) % (kCfrTestFileBytes - buffer.size());
                        if (!luisa::platform::concurrent_file_reader_read(
                                small, offset, buffer.data(), buffer.size()) ||
                            !cfr_verify_bytes(buffer, offset)) {
                            failures.fetch_add(1u, std::memory_order_relaxed);
                        }
                    }
                });
            }
            for (auto &thread : threads) { thread.join(); }
            expect(failures.load() == 0u) << "oversubscribed concurrent reads failed";
            luisa::platform::concurrent_file_reader_destroy(small);
        }
        // Narrow opener: native-narrow path, size, read, hints, and fail-closed inputs.
        {
            const auto narrow = luisa::platform::path_to_narrow(temp.path);
            const auto narrow_view = luisa::string_view{narrow.data(), narrow.size()};
            expect(!narrow.empty());
            uint64_t narrow_size = 0u;
            auto *narrow_reader = luisa::platform::concurrent_file_reader_open_narrow(
                narrow_view, luisa::platform::ConcurrentFileReadHint::Default, 0u, &narrow_size);
            expect(static_cast<bool>(narrow_reader != nullptr));
            if (narrow_reader != nullptr) {
                expect(narrow_size == kCfrTestFileBytes);
                std::vector<std::byte> buffer(4096u);
                expect(luisa::platform::concurrent_file_reader_read(
                    narrow_reader, 123u, buffer.data(), buffer.size()));
                expect(cfr_verify_bytes(buffer, 123u));
                luisa::platform::concurrent_file_reader_destroy(narrow_reader);
            }
            for (auto hint : {luisa::platform::ConcurrentFileReadHint::Default,
                              luisa::platform::ConcurrentFileReadHint::Sequential,
                              luisa::platform::ConcurrentFileReadHint::Random}) {
                uint64_t hinted_size = 0u;
                auto *hinted = luisa::platform::concurrent_file_reader_open_narrow(
                    narrow_view, hint, 2u, &hinted_size);
                expect(static_cast<bool>(hinted != nullptr));
                if (hinted != nullptr) {
                    expect(hinted_size == kCfrTestFileBytes);
                    std::byte first{};
                    expect(luisa::platform::concurrent_file_reader_read(
                        hinted, 0u, &first, 1u));
                    expect(static_cast<uint8_t>(first) == cfr_expected_byte(0u));
                    luisa::platform::concurrent_file_reader_destroy(hinted);
                }
            }
            expect(luisa::platform::concurrent_file_reader_open_narrow(
                       luisa::string_view{}) == nullptr);
            constexpr char embedded_nul[] = {'a', 'b', '\0', 'c'};
            expect(luisa::platform::concurrent_file_reader_open_narrow(
                       luisa::string_view{embedded_nul, sizeof(embedded_nul)}) == nullptr);
            expect(luisa::platform::concurrent_file_reader_open_narrow(
                       luisa::string_view{"luisa_nonexistent_narrow_xyz_12345.tmp"}) == nullptr);
        }
        // Invalid path / null handle create fail closed.
        expect(luisa::platform::concurrent_file_reader_open(luisa::string_view{}) == nullptr);
        expect(luisa::platform::concurrent_file_reader_open(
                   luisa::string_view{"\xff\xfe", 2u}) == nullptr);
        expect(luisa::platform::concurrent_file_reader_from_native_handle(nullptr) == nullptr);
#ifdef _WIN32
        expect(luisa::platform::concurrent_file_reader_from_native_handle(
                   reinterpret_cast<void *>(INVALID_HANDLE_VALUE)) == nullptr);
        // Unsafe UTF-8 is rejected.
        expect(luisa::platform::concurrent_file_reader_open(
                   luisa::string_view{"\xC3\x28", 2u}) == nullptr);
#endif
    };

#ifdef _WIN32
    "concurrent_file_reader_utf8_and_wide_path"_test = [] {
        CfrTempFile temp{L"luisa_cfr_测试_αβ_读取"};
        expect(cfr_create_pattern_file(temp.path, 64u * 1024u));
        std::string utf8_storage;
        auto utf8 = cfr_utf8_path(temp.path, utf8_storage);
        // Ensure the path really contains non-ASCII UTF-8 bytes on Windows.
        expect(utf8.size() > std::strlen("luisa_cfr_"));
        uint64_t size = 0u;
        auto *reader = luisa::platform::concurrent_file_reader_open(
            utf8, luisa::platform::ConcurrentFileReadHint::Sequential, 4u, &size);
        expect(static_cast<bool>(reader != nullptr));
        if (reader != nullptr) {
            expect(size == 64u * 1024u);
            std::vector<std::byte> buffer(4096u);
            expect(luisa::platform::concurrent_file_reader_read(reader, 123u, buffer.data(), buffer.size()));
            expect(cfr_verify_bytes(buffer, 123u));
            luisa::platform::concurrent_file_reader_destroy(reader);
        }
        uint64_t wide_size = 0u;
        auto *wide_reader = luisa::platform::concurrent_file_reader_open_wide(
            temp.path.c_str(), luisa::platform::ConcurrentFileReadHint::Default, 0u, &wide_size);
        expect(static_cast<bool>(wide_reader != nullptr));
        if (wide_reader != nullptr) {
            expect(wide_size == 64u * 1024u);
            luisa::platform::concurrent_file_reader_destroy(wide_reader);
        }
        expect(luisa::platform::concurrent_file_reader_open_wide(nullptr) == nullptr);
        expect(luisa::platform::concurrent_file_reader_open_wide(L"") == nullptr);
    };
#endif

    "concurrent_file_reader_from_native_handle_and_delete"_test = [] {
        auto const file_size = size_t{2u} * 1024u * 1024u;
        CfrTempFile temp{L"luisa_cfr_native"};
        expect(cfr_create_pattern_file(temp.path, file_size));
#ifdef _WIN32
        HANDLE native = ::CreateFileW(
            temp.path.c_str(), GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        expect(native != INVALID_HANDLE_VALUE);
        if (native == INVALID_HANDLE_VALUE) { return; }
        // Coexistence with an open mapping on the same handle.
        HANDLE mapping = ::CreateFileMappingW(native, nullptr, PAGE_READONLY, 0u, 0u, nullptr);
        expect(mapping != nullptr);
        void *mapped = nullptr;
        if (mapping != nullptr) {
            mapped = ::MapViewOfFile(mapping, FILE_MAP_READ, 0u, 0u, 0u);
            expect(mapped != nullptr);
            if (mapped != nullptr) {
                expect(static_cast<uint8_t *>(mapped)[0] == cfr_expected_byte(0u));
                expect(static_cast<uint8_t *>(mapped)[file_size - 1u] == cfr_expected_byte(file_size - 1u));
            }
        }
        void *native_void = native;
#else
        int native = ::open(temp.path.c_str(), O_RDONLY);
        expect(native >= 0);
        if (native < 0) { return; }
        void *native_void = reinterpret_cast<void *>(static_cast<intptr_t>(native));
#endif
        auto *reader = luisa::platform::concurrent_file_reader_from_native_handle(
            native_void, luisa::platform::ConcurrentFileReadHint::Sequential, 4u);
        expect(static_cast<bool>(reader != nullptr));
        if (reader != nullptr) {
            expect(static_cast<bool>(luisa::platform::concurrent_file_reader_native_handle(reader) == native_void));
            std::atomic<size_t> failures{0u};
            std::atomic<uint32_t> ready{0u};
            std::vector<std::thread> threads;
            for (size_t t = 0u; t < 4u; ++t) {
                threads.emplace_back([&, t] {
                    std::vector<std::byte> buffer(256u * 1024u);
                    ready.fetch_add(1u, std::memory_order_release);
                    while (ready.load(std::memory_order_acquire) < 4u) {}
                    for (size_t i = 0u; i < 32u; ++i) {
                        auto const offset = (t * 65537u + i * 131071u) % (file_size - buffer.size());
                        if (!luisa::platform::concurrent_file_reader_read(
                                reader, offset, buffer.data(), buffer.size()) ||
                            !cfr_verify_bytes(buffer, offset)) {
                            failures.fetch_add(1u, std::memory_order_relaxed);
                        }
                    }
                });
            }
            for (auto &thread : threads) { thread.join(); }
            expect(failures.load() == 0u) << "borrowed-handle concurrent reads failed";
            luisa::platform::concurrent_file_reader_destroy(reader);
        }

        // Borrowed native handle must still be valid after destroying the reader.
#ifdef _WIN32
        BYTE first{};
        DWORD got = 0u;
        OVERLAPPED read_at_zero{};
        expect(::ReadFile(native, &first, 1u, &got, &read_at_zero) != FALSE);
        expect(got == 1u && first == cfr_expected_byte(0u));
        if (mapped != nullptr) { ::UnmapViewOfFile(mapped); }
        if (mapping != nullptr) { ::CloseHandle(mapping); }
        ::CloseHandle(native);
#else
        uint8_t first{};
        expect(::pread(native, &first, 1u, 0) == 1);
        expect(first == cfr_expected_byte(0u));
        ::close(native);
#endif
        // No leaked ReOpenFile handle: file must be immediately deletable.
        std::error_code ec;
        bool removed = std::filesystem::remove(temp.path, ec);
        expect(removed) << "temporary file should be deletable after reader/handle close";
    };

    "prefers_concurrent_positional_read_default"_test = [] {
        auto env = luisa::get_environment_variable("LUISA_WIN_CONCURRENT_FILE_READ");
        bool expected = false;
#ifdef _WIN32
        expected = !(env && env->size() == 1u && (*env)[0] == '0');
#endif
        expect(luisa::platform::prefers_concurrent_positional_read() == expected);
    };
}

}// namespace

int main(int argc, char *argv[]) {
#if defined(_WIN32) && defined(LUISA_DISABLE_WIN_MESSAGE_BOX)
    if (argc >= 2) {
        if (std::strcmp(argv[1], "--child-abort") == 0) {
            std::abort();
        }
        if (std::strcmp(argv[1], "--child-invalid-param") == 0) {
            static_cast<void>(strcpy_s(nullptr, 0u, nullptr));
            return 0;
        }
#ifndef NDEBUG
        if (std::strcmp(argv[1], "--child-assert") == 0) {
            assert(false && "expected child assert without message box");
            return 0;
        }
#endif
    }
#endif

    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
    reg_exe_path();
    reg_env_separator();
    reg_process_environment();
    reg_dynamic_module_name();
    reg_aligned_alloc_basic();
    reg_aligned_alloc_various_alignments();
    reg_aligned_free_null();
    reg_pagesize();
    reg_cpu_name();
    reg_backtrace();
    reg_disable_message_box();
    reg_concurrent_file_reader();
    return 0;
}
