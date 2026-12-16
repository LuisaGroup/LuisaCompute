#include <luisa/core/clock.h>
#include <luisa/core/platform.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/filesystem.h>
#include <algorithm>
#include <atomic>
#include <bit>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <thread>

static_assert(sizeof(void *) == 8 && sizeof(int) == 4 && sizeof(char) == 1,
              "illegal pointer and integer sizes.");

#if defined(LUISA_PLATFORM_WINDOWS)

#ifndef UNICODE
#define UNICODE 1
#endif

#ifndef NOMINMAX
#define NOMINMAX 1
#endif

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN 1
#endif

#ifndef VC_EXTRALEAN
#define VC_EXTRALEAN 1
#endif

#include <windows.h>
#ifndef NDEBUG
#pragma comment(lib, "dbghelp.lib")
#include <DbgHelp.h>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#endif

#ifdef LUISA_DISABLE_WIN_MESSAGE_BOX
#include <crtdbg.h>
#include <cstdio>
#include <cstring>
#include <cwchar>
#endif

namespace luisa {

void *aligned_alloc(size_t alignment, size_t size) noexcept {
    return _aligned_malloc(size, alignment);
}

void aligned_free(void *p) noexcept {
    _aligned_free(p);
}

namespace platform {

namespace {

#ifdef LUISA_DISABLE_WIN_MESSAGE_BOX
volatile LONG g_message_box_hook_installed = 0;

void suppress_wer_ui() noexcept {
    // WER_FAULT_REPORTING_NO_UI (0x00000008): suppress Windows Error Reporting
    // crash/fail-fast UI dialogs. Resolved dynamically from kernel32.dll so we
    // do not depend on <werapi.h> or an extra import library across toolchains.
    constexpr DWORD kWerFaultReportingNoUi = 0x00000008u;
    using WerSetFlagsFn = HRESULT(WINAPI *)(DWORD);
    if (auto kernel32 = ::GetModuleHandleW(L"kernel32.dll")) {
        if (auto wer_set_flags = reinterpret_cast<WerSetFlagsFn>(
                ::GetProcAddress(kernel32, "WerSetFlags"))) {
            static_cast<void>(wer_set_flags(kWerFaultReportingNoUi));
        }
    }
}

#ifdef _DEBUG
// Safety nets for the debug CRT: even if a module resets the report mode to
// _CRTDBG_MODE_WNDW after startup, write the diagnostic to stderr and swallow
// the dialog. Returning 0 through `return_value` avoids DebugBreak()/WER.
int __cdecl crt_report_no_message_box(int /*report_type*/, char *message, int *return_value) noexcept {
    if (return_value != nullptr) {
        *return_value = 0;
    }
    if (message != nullptr) {
        std::fputs(message, stderr);
        auto length = std::strlen(message);
        if (length == 0u || message[length - 1u] != '\n') {
            std::fputc('\n', stderr);
        }
        std::fflush(stderr);
    }
    return TRUE;
}

int __cdecl crt_report_w_no_message_box(int /*report_type*/, wchar_t *message, int *return_value) noexcept {
    if (return_value != nullptr) {
        *return_value = 0;
    }
    if (message != nullptr) {
        auto length = std::wcslen(message);
        std::fwprintf(stderr, L"%ls%ls", message,
                      (length == 0u || message[length - 1u] != L'\n') ? L"\n" : L"");
        std::fflush(stderr);
    }
    return TRUE;
}
#endif

void __cdecl invalid_parameter_no_message_box(
    wchar_t const *expression, wchar_t const *function,
    wchar_t const *file, uint32_t line, uintptr_t /*reserved*/) noexcept {
    if (file != nullptr) {
        std::fwprintf(
            stderr, L"Invalid parameter: %ls in %ls (%ls:%u)\n",
            expression != nullptr ? expression : L"<unknown>",
            function != nullptr ? function : L"<unknown>",
            file, line);
    } else {
        std::fputs("Invalid parameter passed to C runtime function.\n", stderr);
    }
    std::fflush(stderr);
    std::abort();
}

void __cdecl purecall_no_message_box() noexcept {
    std::fputs("Pure virtual function call.\n", stderr);
    std::fflush(stderr);
    std::abort();
}

void __cdecl disable_message_box_on_startup() noexcept {
    disable_message_box();
}
#endif

}// namespace

void disable_message_box() noexcept {
#ifdef LUISA_DISABLE_WIN_MESSAGE_BOX
    ::SetErrorMode(::GetErrorMode() | SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    suppress_wer_ui();
    _set_error_mode(_OUT_TO_STDERR);
    // Suppress both the debug CRT "abort() has been called" dialog and the
    // fault report raised before SIGABRT; OnSigAbort prints the stack trace.
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    _set_invalid_parameter_handler(&invalid_parameter_no_message_box);
    _set_purecall_handler(&purecall_no_message_box);
#ifdef _DEBUG
    _CrtSetReportMode(_CRT_WARN, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_WARN, _CRTDBG_FILE_STDERR);
    _CrtSetReportMode(_CRT_ERROR, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ERROR, _CRTDBG_FILE_STDERR);
    _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
    // Lock-free, CRT-independent guard so report hooks are only installed once
    // even when disable_message_box() is called again to re-assert modes.
    if (InterlockedCompareExchange(&g_message_box_hook_installed, 1, 0) == 0) {
        _CrtSetReportHook2(_CRT_RPTHOOK_INSTALL, &crt_report_no_message_box);
        _CrtSetReportHookW2(_CRT_RPTHOOK_INSTALL, &crt_report_w_no_message_box);
    }
#endif
#endif
}

}// namespace platform

#ifdef LUISA_DISABLE_WIN_MESSAGE_BOX
#if defined(_MSC_VER)
// Emit into .CRT$XCB (between .CRT$XCA and .CRT$XCC/init_seg(compiler)) so
// suppression is active before every C++ static initializer, including
// init_seg(compiler) and .CRT$XCU. External C linkage + __attribute__((used))
// + /INCLUDE prevent Clang and /OPT:REF from dropping the unreferenced pointer.
#pragma section(".CRT$XCB", long, read)
extern "C" {
#if defined(__clang__) || defined(__GNUC__)
__attribute__((used))
#endif
__declspec(allocate(".CRT$XCB")) extern void (__cdecl *const luisa_platform_disable_message_box_startup)(void) =
    &luisa::platform::disable_message_box_on_startup;
}
#pragma comment(linker, "/INCLUDE:luisa_platform_disable_message_box_startup")
#elif defined(__clang__) || defined(__GNUC__)
__attribute__((constructor)) static void luisa_platform_disable_message_box_ctor() noexcept {
    luisa::platform::disable_message_box();
}
#endif
#endif

// Exported C-linkage anchor referenced via /INCLUDE from luisa-core's public
// link options so Windows binaries that link luisa-core without directly
// calling a luisa-core symbol still load luisa-core and run its early startup
// hook.
extern "C" LUISA_CORE_API void luisa_platform_disable_message_box_anchor() noexcept {
    luisa::platform::disable_message_box();
}

namespace detail {

[[nodiscard]] luisa::string win32_last_error_message() {
    // Retrieve the system error message for the last-error code
    void *buffer = nullptr;
    auto err_code = GetLastError();
    FormatMessage(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr,
        err_code,
        MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
        (LPTSTR)&buffer,
        0, nullptr);
#if UNICODE == 1
    auto value = static_cast<wchar_t *>(buffer);
    luisa::wstring_view err_msg_view{value};
    luisa::string err_msg{reinterpret_cast<char const *>(err_msg_view.data()), err_msg_view.size() * sizeof(wchar_t)};
    LocalFree(buffer);
    return err_msg;
#else
    auto value = static_cast<wchar_t *>(buffer);
    luisa::string err_msg{fmt::format("{} (code = 0x{:x}).", static_cast<char *>(buffer), err_code)};
    LocalFree(buffer);
    return err_msg;
#endif
}

}// namespace detail

size_t pagesize() noexcept {
    static thread_local auto page_size = [] {
        SYSTEM_INFO info;
        GetSystemInfo(&info);
        return info.dwPageSize;
    }();
    return page_size;
}
namespace win_detail {

template<typename PathChar>
void set_dll_directory(const PathChar *path) noexcept {
    if constexpr (sizeof(PathChar) == 1) {
        SetDllDirectoryA(path);
    } else {
        SetDllDirectoryW(path);
    }
}

}// namespace win_detail
void *dynamic_module_load(const luisa::filesystem::path &path) noexcept {
    bool has_parent_path = path.has_parent_path();
    using PathType = luisa::filesystem::path::value_type;
    if (has_parent_path) {
        win_detail::set_dll_directory(path.parent_path().c_str());
    }
    auto path_string = luisa::to_string(path.filename());
    auto module = LoadLibraryA(path_string.c_str());
    if (module == nullptr) [[unlikely]] {
        LUISA_WARNING_WITH_LOCATION(
            "Failed to load dynamic module '{}', reason: {}.",
            path_string, detail::win32_last_error_message());
    }
    if (has_parent_path) {
        win_detail::set_dll_directory<PathType>(nullptr);
    }
    return module;
}

void dynamic_module_destroy(void *handle) noexcept {
    if (handle != nullptr) { FreeLibrary(reinterpret_cast<HMODULE>(handle)); }
}

void *dynamic_module_find_symbol(void *handle, const char *name) noexcept {
    auto symbol = GetProcAddress(reinterpret_cast<HMODULE>(handle), name);
    if (symbol == nullptr) [[unlikely]] {
        LUISA_WARNING("Failed to load symbol '{}', reason: {}.",
                      name, detail::win32_last_error_message());
    }
    return reinterpret_cast<void *>(symbol);
}

luisa::string dynamic_module_name(luisa::string_view name) noexcept {
    luisa::string s{name};
    s.append(".dll");
    return s;
}

#ifndef NDEBUG
luisa::string demangle(const char *name) noexcept {
    char buffer[256u];
    auto length = UnDecorateSymbolName(name, buffer, 256, 0);
    return {buffer, length};
}

luisa::vector<TraceItem> backtrace() noexcept {
    void *stack[100];
    auto process = GetCurrentProcess();
    static bool sym_initialized = false;
    if (!sym_initialized) {
        SymSetOptions(SYMOPT_LOAD_LINES | SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS);
        sym_initialized = SymInitialize(process, nullptr, TRUE);
    }
    auto frame_count = CaptureStackBackTrace(0, 100, stack, nullptr);

    struct Symbol : SYMBOL_INFO {
        char name_storage[1023];
    } symbol{};
    symbol.MaxNameLen = 1024;
    symbol.SizeOfStruct = sizeof(SYMBOL_INFO);
    IMAGEHLP_MODULE64 module{};
    module.SizeOfStruct = sizeof(IMAGEHLP_MODULE64);
    luisa::vector<TraceItem> trace;
    trace.reserve(frame_count - 1u);
    for (auto i = 1u; i < frame_count; i++) {
        auto address = reinterpret_cast<uint64_t>(stack[i]);
        auto displacement = 0ull;
        if (SymFromAddr(process, address, &displacement, &symbol)) {
            TraceItem item{};
            if (SymGetModuleInfo64(process, symbol.ModBase, &module)) {
                item.module = module.ModuleName;
            } else {
                item.module = "???";
            }
            item.symbol = symbol.Name;
            item.address = address;
            item.offset = displacement;
            trace.emplace_back(std::move(item));
        } else {
            LUISA_VERBOSE_WITH_LOCATION(
                "Failed to get stacktrace at 0x{:012}: {}",
                address, detail::win32_last_error_message());
        }
    }
    return trace;
}

namespace platform_detail {

void print_stack_trace() {
    auto trace = luisa::backtrace();
    std::cerr << "----- Stack Trace (" << trace.size() << " frames) -----\n";
    for (size_t i = 0; i < trace.size(); ++i) {
        std::cerr << "  [" << std::setw(2) << i << "] ";
        if (!trace[i].symbol.empty()) {
            std::cerr << trace[i].symbol;
        } else {
            std::cerr << "0x" << std::hex << trace[i].address << std::dec;
        }
        if (!trace[i].module.empty() && trace[i].module != "???") {
            std::cerr << "  at " << trace[i].module << "+0x" << std::hex << trace[i].offset << std::dec;
        }
        std::cerr << "\n";
    }
    std::cerr << "----- End Stack Trace -----\n";
}

LONG WINAPI UnhandledExceptionFilter(EXCEPTION_POINTERS * /*exc*/) {
    std::cerr << "!!! Unhandled structured exception !!!\n";
    print_stack_trace();
    ExitProcess(1);
    return EXCEPTION_EXECUTE_HANDLER;
}

void OnTerminate() {
    std::cerr << "!!! std::terminate called (uncaught exception) !!!\n";
    print_stack_trace();
    ExitProcess(1);
}

void OnSigAbort(int) {
    std::cerr << "!!! SIGABRT / std::abort() called !!!\n";
    print_stack_trace();
    _exit(3);
}

struct StackTracerInit {
    StackTracerInit() noexcept {
        luisa::platform::disable_message_box();
        SetUnhandledExceptionFilter(UnhandledExceptionFilter);
        std::set_terminate(OnTerminate);
        std::signal(SIGABRT, OnSigAbort);
    }
} stack_tracer_init;

}// namespace platform_detail

#else
luisa::vector<TraceItem> backtrace() noexcept { return {}; }
#endif

luisa::string cpu_name() noexcept {
    int32_t brand[12];
    __cpuid(&brand[0], static_cast<int>(0x80000002u));
    __cpuid(&brand[4], static_cast<int>(0x80000003u));
    __cpuid(&brand[8], static_cast<int>(0x80000004u));
    return reinterpret_cast<const char *>(brand);
}

luisa::string current_executable_path() noexcept {
    constexpr auto max_path_length = std::max<size_t>(MAX_PATH, 4096);
    luisa::filesystem::path::value_type path[max_path_length] = {};
    auto nchar = GetModuleFileNameW(nullptr, path, max_path_length);
    if (nchar == 0 ||
        (nchar == MAX_PATH &&
         ((GetLastError() == ERROR_INSUFFICIENT_BUFFER) ||
          (path[MAX_PATH - 1] != 0)))) {
        LUISA_ERROR_WITH_LOCATION("Failed to get current executable path.");
    }
    return luisa::to_string(luisa::filesystem::canonical(path));
}
char env_separator() noexcept {
    return ';';
}
}// namespace luisa

#elif defined(LUISA_PLATFORM_UNIX)

#include <unistd.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <cxxabi.h>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>

#ifdef LUISA_PLATFORM_APPLE
#ifdef LUISA_PLATFORM_IOS
#include <mach-o/dyld.h>
#else
#include <libproc.h>// to get current executable path
#endif
#include <sstream>
#endif

#ifdef LUISA_ARCH_ARM64
#include <sys/types.h>
#ifdef LUISA_PLATFORM_APPLE
#include <sys/sysctl.h>
#endif
#else
#include <cpuid.h>
#endif

namespace luisa {

void *aligned_alloc(size_t alignment, size_t size) noexcept { return ::aligned_alloc(alignment, size); }
void aligned_free(void *p) noexcept { free(p); }

size_t pagesize() noexcept {
    static thread_local auto page_size = sysconf(_SC_PAGESIZE);
    return page_size;
}

void *dynamic_module_load(const luisa::filesystem::path &path) noexcept {
    auto p = path;
    for (auto ext :
#ifdef LUISA_PLATFORM_APPLE
         {".so", ".dylib"}
#else
         {".so"}
#endif
    ) {
        p.replace_extension(ext);
        if (auto module = dlopen(p.c_str(), RTLD_LAZY); module != nullptr) {
            return module;
        }
        LUISA_WARNING_WITH_LOCATION(
            "Failed to load dynamic module '{}', reason: {}.",
            luisa::to_string(p), dlerror());
    }

    return nullptr;
}

void dynamic_module_destroy(void *handle) noexcept {
    if (handle != nullptr) { dlclose(handle); }
}

void *dynamic_module_find_symbol(void *handle, const char *name) noexcept {
    Clock clock;
    auto symbol = dlsym(handle, name);
    if (symbol == nullptr) [[unlikely]] {
        LUISA_WARNING("Failed to load symbol '{}', reason: {}.",
                      name, dlerror());
    }
    LUISA_VERBOSE_WITH_LOCATION(
        "Loading dynamic symbol '{}' in {} ms.",
        name, clock.toc());
    return symbol;
}

luisa::string dynamic_module_name(luisa::string_view name) noexcept {
    luisa::string s{"lib"};
    s.append(name).append(".so");
    return s;
}

luisa::string demangle(const char *name) noexcept {
    auto status = 0;
    auto buffer = abi::__cxa_demangle(name, nullptr, nullptr, &status);
    luisa::string demangled{buffer == nullptr ? name : buffer};
    free(buffer);
    return demangled;
}

luisa::vector<TraceItem> backtrace() noexcept {
    void *trace[100u];
    auto count = ::backtrace(trace, 100);
    auto info = ::backtrace_symbols(trace, count);
    luisa::vector<TraceItem> trace_info;
    trace_info.reserve(count - 1u);
    for (auto i = 1 /* skip current frame */; i < count; i++) {
        TraceItem item{};
#ifdef LUISA_PLATFORM_APPLE
        std::istringstream iss{info[i]};
        auto index = 0;
        char plus = '+';
        iss >> index >> item.module >> std::hex >> item.address >> item.symbol >> plus >> std::dec >> item.offset;
        item.symbol = demangle(item.symbol.c_str());
#else
        if (luisa::string_view raw_item{info[i]}; !raw_item.empty()) {
            // the returned string is in the format of "binary_name(function_name+offset) [address]"
            // parse address
            auto right_bracket = raw_item.rfind(']');
            auto left_bracket = raw_item.rfind("[0x");
            if (right_bracket == std::string::npos ||
                left_bracket == std::string::npos ||
                right_bracket < left_bracket + 3) {
                continue;
            }
            left_bracket += 3;
            auto address = raw_item.substr(left_bracket, right_bracket - left_bracket);
            // parse function name and offset
            raw_item = raw_item.substr(0, left_bracket - 3);
            auto right_parenthesis = raw_item.rfind(')');
            auto left_parenthesis = raw_item.rfind('(');
            if (right_parenthesis == std::string::npos ||
                left_parenthesis == std::string::npos ||
                right_parenthesis < left_parenthesis) {
                continue;
            }
            auto function_and_offset = raw_item.substr(left_parenthesis + 1, right_parenthesis - left_parenthesis - 1);
            auto plus = function_and_offset.rfind("+0x");
            if (plus == std::string::npos) {
                continue;
            }
            plus += 3;
            auto offset = function_and_offset.substr(plus);
            auto function = function_and_offset.substr(0, plus - 3);
            // the remaining string is the binary name
            auto binary_name = raw_item.substr(0, left_parenthesis);
            // construct the trace item
            item.module = binary_name;
            item.address = std::strtoull(address.data(), nullptr, 16);
            item.symbol = function.empty() ? "unknown" : demangle(luisa::string{function}.c_str());
            item.offset = std::strtoull(offset.data(), nullptr, 16);
        }
#endif
        trace_info.emplace_back(std::move(item));
    }
    free(info);
    return trace_info;
}

#ifdef LUISA_ARCH_ARM64
luisa::string cpu_name() noexcept {
#ifdef LUISA_PLATFORM_APPLE
    constexpr auto buffer_size = static_cast<size_t>(256u);
    char brand[buffer_size];
    auto size = buffer_size;
#ifdef LUISA_PLATFORM_IOS
    constexpr auto brand_name = "hw.machine";
#else
    constexpr auto brand_name = "machdep.cpu.brand_string";
#endif
    if (sysctlbyname(brand_name, brand, &size, nullptr, 0) != 0) {
        return "Unknown ARM64";
    }
    return brand;
#else
    // Linux exposes the CPU model name through /proc/cpuinfo; there is no
    // architecturally-defined CPUID equivalent on AArch64.
    if (auto file = std::fopen("/proc/cpuinfo", "r"); file != nullptr) {
        char line[256];
        while (std::fgets(line, sizeof(line), file) != nullptr) {
            if (std::strncmp(line, "Model name", 10) != 0 &&
                std::strncmp(line, "Hardware", 8) != 0) {
                continue;
            }
            auto *colon = std::strchr(line, ':');
            if (colon == nullptr) { continue; }
            ++colon;
            while (*colon == ' ' || *colon == '\t') { ++colon; }
            luisa::string name{colon};
            while (!name.empty() &&
                   (name.back() == '\n' || name.back() == '\r' ||
                    name.back() == ' ' || name.back() == '\t')) {
                name.pop_back();
            }
            if (!name.empty()) {
                std::fclose(file);
                return name;
            }
        }
        std::fclose(file);
    }
    return "Unknown ARM64";
#endif
}
#else
luisa::string cpu_name() noexcept {
    uint32_t brand[12];
    if (!__get_cpuid_max(0x80000004u, nullptr)) { return "Unknown x86_64"; }
    __get_cpuid(0x80000002u, brand + 0x0u, brand + 0x1u, brand + 0x2u, brand + 0x3u);
    __get_cpuid(0x80000003u, brand + 0x4u, brand + 0x5u, brand + 0x6u, brand + 0x7u);
    __get_cpuid(0x80000004u, brand + 0x8u, brand + 0x9u, brand + 0xau, brand + 0xbu);
    return reinterpret_cast<const char *>(brand);
}
#endif

#ifdef LUISA_PLATFORM_APPLE
luisa::string current_executable_path() noexcept {
#ifdef LUISA_PLATFORM_IOS
    auto size = static_cast<uint32_t>(0u);
    static_cast<void>(_NSGetExecutablePath(nullptr, &size));
    luisa::vector<char> pathbuf(size);
    if (_NSGetExecutablePath(pathbuf.data(), &size) == 0) {
        return luisa::to_string(
            luisa::filesystem::canonical(pathbuf.data()));
    }
    LUISA_ERROR_WITH_LOCATION(
        "Failed to get current executable path on iOS.");
#else
    char pathbuf[PROC_PIDPATHINFO_MAXSIZE] = {};
    auto pid = getpid();
    if (auto size = proc_pidpath(pid, pathbuf, sizeof(pathbuf)); size > 0) {
        luisa::string_view path{pathbuf, static_cast<size_t>(size)};
        return luisa::to_string(luisa::filesystem::canonical(path));
    }
    LUISA_ERROR_WITH_LOCATION(
        "Failed to get current executable path (PID = {}): {}.",
        pid, strerror(errno));
#endif
}
#else
luisa::string current_executable_path() noexcept {
    char pathbuf[PATH_MAX] = {};
    for (auto p : {"/proc/self/exe", "/proc/curproc/file", "/proc/self/path/a.out"}) {
        if (auto size = readlink(p, pathbuf, sizeof(pathbuf)); size > 0) {
            luisa::string_view path{pathbuf, static_cast<size_t>(size)};
            return luisa::to_string(luisa::filesystem::canonical(path));
        }
    }
    LUISA_ERROR_WITH_LOCATION(
        "Failed to get current executable path.");
}
#endif
char env_separator() noexcept {
    return ':';
}
}// namespace luisa

#endif

// common functions
namespace luisa {
luisa::optional<luisa::string> get_environment_variable(const char *name) noexcept {
#if defined(LUISA_PLATFORM_WINDOWS)
    // Statically linked CRTs keep separate environment tables in each DLL.
    // Read the process environment directly and retry if its value grows.
    luisa::string value(128u, '\0');
    for (;;) {
        SetLastError(ERROR_SUCCESS);
        auto length = GetEnvironmentVariableA(name, value.data(), static_cast<DWORD>(value.size()));
        if (length == 0u) {
            if (GetLastError() == ERROR_SUCCESS) { return luisa::string{}; }
            return luisa::nullopt;
        }
        if (length < value.size()) {
            value.resize(length);
            return value;
        }
        value.resize(length);
    }
#else
    if (auto *value = std::getenv(name)) { return luisa::string{value}; }
    return luisa::nullopt;
#endif
}

luisa::string to_string(const TraceItem &item) noexcept {
    using namespace std::string_view_literals;
    return luisa::format("{}", item);
}
namespace platform {

#if !defined(LUISA_PLATFORM_WINDOWS)
void disable_message_box() noexcept {}
#endif

#if defined(LUISA_PLATFORM_WINDOWS)

struct ConcurrentFileReader {
    static constexpr uint32_t kMaxSlots = 64u;
    static constexpr size_t kMaxSingleReadBytes = size_t{1u} << 30u; // 1 GiB (DWORD-safe)

    // Slot 0 is always the primary handle (owned iff `owned_primary == true`).
    // Slots 1..slot_count-1 are lazily cloned via ReOpenFile on first concurrent
    // checkout and are always owned by this reader.
    HANDLE slots[kMaxSlots];
    bool reopen_failed[kMaxSlots];
    uint32_t slot_count{1u};
    uint64_t valid_mask{1ull};
    DWORD reopen_flags{0u}; // ONLY FILE_FLAG_* bits (NEVER FILE_ATTRIBUTE_*!)
    bool owned_primary{false};

    // Bit i == 1 means slot i is currently leased exclusively by one thread.
    // Because slot i is owned exclusively while bit i is set, lazy ReOpenFile
    // initialization of `slots[i]` / `reopen_failed[i]` requires NO mutex!
    std::atomic<uint64_t> busy_mask{0u};
};

namespace concurrent_file_reader_detail {

[[nodiscard]] DWORD hint_flag(ConcurrentFileReadHint hint) noexcept {
    switch (hint) {
        case ConcurrentFileReadHint::Sequential:
            return FILE_FLAG_SEQUENTIAL_SCAN;
        case ConcurrentFileReadHint::Random:
            return FILE_FLAG_RANDOM_ACCESS;
        case ConcurrentFileReadHint::Default:
        default:
            return 0u;
    }
}

[[nodiscard]] uint32_t resolve_slot_count(uint32_t max_concurrency) noexcept {
    if (max_concurrency != 0u) {
        return std::clamp<uint32_t>(max_concurrency, 1u, ConcurrentFileReader::kMaxSlots);
    }
    auto hw = std::thread::hardware_concurrency();
    if (hw == 0u) { hw = 8u; }
    return std::clamp<uint32_t>(hw, 4u, 16u);
}

[[nodiscard]] ConcurrentFileReader *allocate_reader(
    HANDLE primary, bool owned, DWORD reopen_flags, uint32_t max_concurrency) noexcept {
    auto *r = new (std::nothrow) ConcurrentFileReader{};
    if (r == nullptr) { return nullptr; }
    for (uint32_t i = 0u; i < ConcurrentFileReader::kMaxSlots; ++i) {
        r->slots[i] = INVALID_HANDLE_VALUE;
        r->reopen_failed[i] = false;
    }
    r->slots[0] = primary;
    r->owned_primary = owned;
    r->reopen_flags = reopen_flags;
    r->slot_count = resolve_slot_count(max_concurrency);
    r->valid_mask = (r->slot_count >= 64u)
                        ? ~uint64_t{0u}
                        : ((uint64_t{1u} << r->slot_count) - 1ull);
    r->busy_mask.store(0u, std::memory_order_relaxed);
    return r;
}

[[nodiscard]] uint32_t acquire_slot(ConcurrentFileReader &r) noexcept {
    uint64_t mask = r.busy_mask.load(std::memory_order_relaxed);
    for (;;) {
        const uint64_t free_bits = (~mask) & r.valid_mask;
        if (free_bits == 0u) {
            return ConcurrentFileReader::kMaxSlots; // all slots busy -> fallback to slot 0
        }
        const uint32_t bit = static_cast<uint32_t>(std::countr_zero(free_bits));
        const uint64_t desired = mask | (uint64_t{1u} << bit);
        if (r.busy_mask.compare_exchange_weak(
                mask, desired,
                std::memory_order_acquire, std::memory_order_relaxed)) {
            return bit;
        }
    }
}

struct SlotRelease {
    ConcurrentFileReader *reader;
    uint32_t slot_idx;
    ~SlotRelease() noexcept {
        if (reader != nullptr && slot_idx < ConcurrentFileReader::kMaxSlots) {
            reader->busy_mask.fetch_and(
                ~(uint64_t{1u} << slot_idx), std::memory_order_release);
        }
    }
};

}// namespace concurrent_file_reader_detail

bool prefers_concurrent_positional_read() noexcept {
    static const bool preferred = []() noexcept {
        auto value = luisa::get_environment_variable("LUISA_WIN_CONCURRENT_FILE_READ");
        if (!value || value->empty()) { return true; }
        return !(value->size() == 1u && (*value)[0] == '0');
    }();
    return preferred;
}

bool concurrent_file_reader_read(
    ConcurrentFileReader *reader,
    uint64_t offset,
    void *dst,
    size_t size,
    uint32_t *out_native_error) noexcept {
    if (reader == nullptr) {
        if (out_native_error != nullptr) {
            *out_native_error = static_cast<uint32_t>(ERROR_INVALID_HANDLE);
        }
        return false;
    }
    if (size == 0u) { return true; }
    if (dst == nullptr || offset > UINT64_MAX - size) {
        if (out_native_error != nullptr) {
            *out_native_error = static_cast<uint32_t>(ERROR_INVALID_PARAMETER);
        }
        return false;
    }

    const uint32_t slot_idx = concurrent_file_reader_detail::acquire_slot(*reader);
    concurrent_file_reader_detail::SlotRelease release{reader, slot_idx};

    HANDLE h = reader->slots[0];
    if (slot_idx < ConcurrentFileReader::kMaxSlots) {
        if (slot_idx > 0u &&
            reader->slots[slot_idx] == INVALID_HANDLE_VALUE &&
            !reader->reopen_failed[slot_idx]) {
            HANDLE cloned = ::ReOpenFile(
                reader->slots[0], GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                reader->reopen_flags);
            if (cloned == INVALID_HANDLE_VALUE &&
                ::GetLastError() == ERROR_SHARING_VIOLATION) {
                // Borrowed handle may have been opened with FILE_SHARE_READ only.
                cloned = ::ReOpenFile(
                    reader->slots[0], GENERIC_READ, FILE_SHARE_READ, reader->reopen_flags);
            }
            if (cloned != INVALID_HANDLE_VALUE) {
                reader->slots[slot_idx] = cloned;
            } else {
                reader->reopen_failed[slot_idx] = true;
            }
        }
        if (reader->slots[slot_idx] != INVALID_HANDLE_VALUE) {
            h = reader->slots[slot_idx];
        }
    }

    auto *cursor = static_cast<std::byte *>(dst);
    size_t consumed = 0u;
    while (consumed < size) {
        const uint64_t pos = offset + consumed;
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(pos & 0xffffffffull);
        ov.OffsetHigh = static_cast<DWORD>(pos >> 32u);
        const auto chunk = static_cast<DWORD>(
            std::min<size_t>(size - consumed, ConcurrentFileReader::kMaxSingleReadBytes));
        DWORD got = 0u;
        if (::ReadFile(h, cursor + consumed, chunk, &got, &ov) == FALSE) {
            if (out_native_error != nullptr) {
                *out_native_error = static_cast<uint32_t>(::GetLastError());
            }
            return false;
        }
        if (got == 0u) {
            if (out_native_error != nullptr) {
                *out_native_error = static_cast<uint32_t>(ERROR_HANDLE_EOF);
            }
            return false;
        }
        consumed += static_cast<size_t>(got);
    }
    return true;
}

ConcurrentFileReader *concurrent_file_reader_open_wide(
    const wchar_t *path_wide,
    ConcurrentFileReadHint hint,
    uint32_t max_concurrency,
    uint64_t *out_size_bytes) noexcept {
    using namespace concurrent_file_reader_detail;
    if (path_wide == nullptr || path_wide[0] == L'\0') { return nullptr; }
    const DWORD flags = FILE_ATTRIBUTE_NORMAL | hint_flag(hint);
    HANDLE handle = ::CreateFileW(
        path_wide, GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, flags, nullptr);
    if (handle == INVALID_HANDLE_VALUE) { return nullptr; }
    LARGE_INTEGER size{};
    if (::GetFileSizeEx(handle, &size) == FALSE || size.QuadPart < 0) {
        ::CloseHandle(handle);
        return nullptr;
    }
    // ReOpenFile accepts ONLY FILE_FLAG_* bits (never FILE_ATTRIBUTE_*).
    auto *reader = allocate_reader(handle, true, hint_flag(hint), max_concurrency);
    if (reader == nullptr) {
        ::CloseHandle(handle);
        return nullptr;
    }
    if (out_size_bytes != nullptr) {
        *out_size_bytes = static_cast<uint64_t>(size.QuadPart);
    }
    return reader;
}

ConcurrentFileReader *concurrent_file_reader_open(
    luisa::string_view path_utf8,
    ConcurrentFileReadHint hint,
    uint32_t max_concurrency,
    uint64_t *out_size_bytes) noexcept {
    if (path_utf8.empty() || path_utf8.size() > static_cast<size_t>(INT_MAX)) {
        return nullptr;
    }
    if (std::memchr(path_utf8.data(), '\0', path_utf8.size()) != nullptr) {
        return nullptr;
    }
    const int len = static_cast<int>(path_utf8.size());
    const int needed = ::MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, path_utf8.data(), len, nullptr, 0);
    if (needed <= 0) { return nullptr; }
    wchar_t stack_buffer[512];
    wchar_t *wide = stack_buffer;
    constexpr int stack_capacity = static_cast<int>(sizeof(stack_buffer) / sizeof(stack_buffer[0]));
    const bool heap_allocated = needed >= stack_capacity;
    if (heap_allocated) {
        wide = new (std::nothrow) wchar_t[static_cast<size_t>(needed) + 1u];
        if (wide == nullptr) { return nullptr; }
    }
    const int written = ::MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, path_utf8.data(), len, wide, needed);
    if (written <= 0) {
        if (heap_allocated) { delete[] wide; }
        return nullptr;
    }
    wide[written] = L'\0';
    auto *reader = concurrent_file_reader_open_wide(wide, hint, max_concurrency, out_size_bytes);
    if (heap_allocated) { delete[] wide; }
    return reader;
}

ConcurrentFileReader *concurrent_file_reader_open_narrow(
    luisa::string_view path_narrow,
    ConcurrentFileReadHint hint,
    uint32_t max_concurrency,
    uint64_t *out_size_bytes) noexcept {
    if (path_narrow.empty()) { return nullptr; }
    if (std::memchr(path_narrow.data(), '\0', path_narrow.size()) != nullptr) {
        return nullptr;
    }
    // Preserve fopen()'s ANSI code page (CP_ACP) path semantics without
    // allocating across module boundaries: measure with the exported primitive,
    // fill a stack buffer or a local (std::nothrow) heap buffer, then open wide.
    const auto needed = narrow_to_wide_acp(path_narrow, nullptr, 0u);
    if (needed == 0u) { return nullptr; }
    constexpr size_t stack_capacity = 512u;
    wchar_t stack_buffer[stack_capacity];
    const bool heap_allocated = needed >= stack_capacity;
    wchar_t *wide = stack_buffer;
    if (heap_allocated) {
        if (needed > static_cast<size_t>(INT_MAX) - 1u) { return nullptr; }
        wide = new (std::nothrow) wchar_t[needed + 1u];
        if (wide == nullptr) { return nullptr; }
    }
    const auto written = narrow_to_wide_acp(path_narrow, wide, heap_allocated ? needed + 1u : stack_capacity);
    if (written == 0u) {
        if (heap_allocated) { delete[] wide; }
        return nullptr;
    }
    // narrow_to_wide_acp()'s returned count may or may not include the
    // terminator depending on the Windows build; the buffer always has room
    // for `needed` wchar_t (plus one when heap allocated), so terminate safely.
    const auto capacity = heap_allocated ? needed + 1u : stack_capacity;
    const auto terminator = std::min<size_t>(written, capacity - 1u);
    wide[terminator] = L'\0';
    auto *reader = concurrent_file_reader_open_wide(wide, hint, max_concurrency, out_size_bytes);
    if (heap_allocated) { delete[] wide; }
    return reader;
}

ConcurrentFileReader *concurrent_file_reader_from_native_handle(
    void *native_handle,
    ConcurrentFileReadHint hint,
    uint32_t max_concurrency) noexcept {
    using namespace concurrent_file_reader_detail;
    if (native_handle == nullptr ||
        reinterpret_cast<HANDLE>(native_handle) == INVALID_HANDLE_VALUE) {
        return nullptr;
    }
    return allocate_reader(
        reinterpret_cast<HANDLE>(native_handle), false, hint_flag(hint), max_concurrency);
}

void concurrent_file_reader_destroy(ConcurrentFileReader *reader) noexcept {
    if (reader == nullptr) { return; }
    for (uint32_t i = 1u; i < reader->slot_count && i < ConcurrentFileReader::kMaxSlots; ++i) {
        if (reader->slots[i] != INVALID_HANDLE_VALUE) {
            ::CloseHandle(reader->slots[i]);
        }
    }
    if (reader->owned_primary && reader->slots[0] != INVALID_HANDLE_VALUE) {
        ::CloseHandle(reader->slots[0]);
    }
    delete reader;
}

void *concurrent_file_reader_native_handle(const ConcurrentFileReader *reader) noexcept {
    if (reader == nullptr) { return nullptr; }
    return reader->slots[0];
}

#elif defined(LUISA_PLATFORM_UNIX)

struct ConcurrentFileReader {
    int fd{-1};
    bool owned{false};
    static constexpr size_t kMaxSingleReadBytes = size_t{1u} << 30u;
};

namespace concurrent_file_reader_posix_detail {

[[nodiscard]] int open_read_flags() noexcept {
    int flags = O_RDONLY;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    return flags;
}

void apply_fadvise_hint(int fd, ConcurrentFileReadHint hint) noexcept {
#if defined(__linux__)
    int advice = POSIX_FADV_NORMAL;
    switch (hint) {
        case ConcurrentFileReadHint::Sequential: advice = POSIX_FADV_SEQUENTIAL; break;
        case ConcurrentFileReadHint::Random: advice = POSIX_FADV_RANDOM; break;
        case ConcurrentFileReadHint::Default:
        default: break;
    }
    static_cast<void>(::posix_fadvise(fd, 0, 0, advice));
#else
    static_cast<void>(fd);
    static_cast<void>(hint);
#endif
}

}// namespace concurrent_file_reader_posix_detail

bool prefers_concurrent_positional_read() noexcept {
    return false;
}

bool concurrent_file_reader_read(
    ConcurrentFileReader *reader,
    uint64_t offset,
    void *dst,
    size_t size,
    uint32_t *out_native_error) noexcept {
    if (reader == nullptr || reader->fd < 0) {
        if (out_native_error != nullptr) {
            *out_native_error = static_cast<uint32_t>(EBADF);
        }
        return false;
    }
    if (size == 0u) { return true; }
    if (dst == nullptr ||
        offset > UINT64_MAX - size ||
        offset + size > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
        if (out_native_error != nullptr) {
            *out_native_error = static_cast<uint32_t>(EINVAL);
        }
        return false;
    }
    auto *cursor = static_cast<std::byte *>(dst);
    size_t consumed = 0u;
    while (consumed < size) {
        const auto chunk = std::min<size_t>(
            size - consumed, ConcurrentFileReader::kMaxSingleReadBytes);
        const auto n = ::pread(
            reader->fd, cursor + consumed, chunk,
            static_cast<off_t>(offset + consumed));
        if (n < 0) {
            if (errno == EINTR) { continue; }
            if (out_native_error != nullptr) {
                *out_native_error = static_cast<uint32_t>(errno);
            }
            return false;
        }
        if (n == 0) {
            if (out_native_error != nullptr) { *out_native_error = 0u; }
            return false;
        }
        consumed += static_cast<size_t>(n);
    }
    return true;
}

ConcurrentFileReader *concurrent_file_reader_open(
    luisa::string_view path_utf8,
    ConcurrentFileReadHint hint,
    uint32_t max_concurrency,
    uint64_t *out_size_bytes) noexcept {
    if (path_utf8.empty()) { return nullptr; }
    luisa::string path{path_utf8};
    const int fd = ::open(
        path.c_str(), concurrent_file_reader_posix_detail::open_read_flags());
    if (fd < 0) { return nullptr; }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        ::close(fd);
        return nullptr;
    }
    static_cast<void>(max_concurrency);
    concurrent_file_reader_posix_detail::apply_fadvise_hint(fd, hint);
    auto *reader = new (std::nothrow) ConcurrentFileReader{};
    if (reader == nullptr) {
        ::close(fd);
        return nullptr;
    }
    reader->fd = fd;
    reader->owned = true;
    if (out_size_bytes != nullptr) {
        *out_size_bytes = static_cast<uint64_t>(st.st_size);
    }
    return reader;
}

ConcurrentFileReader *concurrent_file_reader_open_narrow(
    luisa::string_view path_narrow,
    ConcurrentFileReadHint hint,
    uint32_t max_concurrency,
    uint64_t *out_size_bytes) noexcept {
    // POSIX paths are plain byte strings. Reject embedded NULs here instead of
    // letting open(path.c_str()) silently open a truncated prefix.
    if (path_narrow.empty() ||
        std::memchr(path_narrow.data(), '\0', path_narrow.size()) != nullptr) {
        return nullptr;
    }
    return concurrent_file_reader_open(
        path_narrow, hint, max_concurrency, out_size_bytes);
}

ConcurrentFileReader *concurrent_file_reader_from_native_handle(
    void *native_handle,
    ConcurrentFileReadHint hint,
    uint32_t max_concurrency) noexcept {
    static_cast<void>(max_concurrency);
    if (native_handle == nullptr) { return nullptr; }
    const int fd = static_cast<int>(reinterpret_cast<intptr_t>(native_handle));
    if (fd < 0) { return nullptr; }
    concurrent_file_reader_posix_detail::apply_fadvise_hint(fd, hint);
    auto *reader = new (std::nothrow) ConcurrentFileReader{};
    if (reader == nullptr) { return nullptr; }
    reader->fd = fd;
    reader->owned = false;
    return reader;
}

void concurrent_file_reader_destroy(ConcurrentFileReader *reader) noexcept {
    if (reader == nullptr) { return; }
    if (reader->owned && reader->fd >= 0) { ::close(reader->fd); }
    delete reader;
}

void *concurrent_file_reader_native_handle(const ConcurrentFileReader *reader) noexcept {
    if (reader == nullptr || reader->fd < 0) { return nullptr; }
    return reinterpret_cast<void *>(static_cast<intptr_t>(reader->fd));
}

#else

struct ConcurrentFileReader {};

bool prefers_concurrent_positional_read() noexcept { return false; }
bool concurrent_file_reader_read(ConcurrentFileReader *, uint64_t, void *, size_t, uint32_t *) noexcept { return false; }
ConcurrentFileReader *concurrent_file_reader_open(luisa::string_view, ConcurrentFileReadHint, uint32_t, uint64_t *) noexcept { return nullptr; }
ConcurrentFileReader *concurrent_file_reader_open_narrow(luisa::string_view, ConcurrentFileReadHint, uint32_t, uint64_t *) noexcept { return nullptr; }
ConcurrentFileReader *concurrent_file_reader_from_native_handle(void *, ConcurrentFileReadHint, uint32_t) noexcept { return nullptr; }
void concurrent_file_reader_destroy(ConcurrentFileReader *) noexcept {}
void *concurrent_file_reader_native_handle(const ConcurrentFileReader *) noexcept { return nullptr; }

#endif

// ANSI code page (CP_ACP) conversion primitives. See the contract documented
// in include/luisa/core/platform.h. These never allocate: the caller owns the
// buffers, which is what makes them safe to export across module boundaries
// even where modules link different allocator overrides.
#if defined(LUISA_PLATFORM_WINDOWS) || defined(_WIN32) || defined(_WIN64)
size_t narrow_to_wide_acp(luisa::string_view text, wchar_t *dst, size_t capacity) noexcept {
    if (text.size() > static_cast<size_t>(INT_MAX) || capacity > static_cast<size_t>(INT_MAX)) {
        return 0u;
    }
    const int len = static_cast<int>(text.size());
    // Query (dst == nullptr): returns the required wchar_t count INCLUDING
    // the null terminator, 0 for empty input or bytes the ANSI code page
    // cannot represent (MB_ERR_INVALID_CHARS). Fill: writes up to `capacity`
    // wchar_t; the returned count may or may not include the written null
    // terminator depending on the Windows build, so callers size the buffer
    // with the query result and strip trailing nulls instead of trusting it.
    return static_cast<size_t>(::MultiByteToWideChar(
        CP_ACP, MB_ERR_INVALID_CHARS, text.data(), len, dst, static_cast<int>(capacity)));
}

size_t wide_to_narrow_acp(luisa::wstring_view text, char *dst, size_t capacity, bool strict) noexcept {
    if (text.size() > static_cast<size_t>(INT_MAX) || capacity > static_cast<size_t>(INT_MAX)) {
        return 0u;
    }
    const DWORD flags = strict ? (WC_ERR_INVALID_CHARS | WC_NO_BEST_FIT_CHARS) : 0u;
    return static_cast<size_t>(::WideCharToMultiByte(
        CP_ACP, flags, text.data(), static_cast<int>(text.size()),
        dst, static_cast<int>(capacity), nullptr, nullptr));
}
#endif

}// namespace platform
}// namespace luisa

// Unity-build hygiene: the macros defined above before <windows.h>, plus the
// classic windows.h polluters, must not leak into the other translation units
// merged into the same unity-build blob.
#if defined(LUISA_PLATFORM_WINDOWS)
#undef UNICODE
#undef NOMINMAX
#undef WIN32_LEAN_AND_MEAN
#undef VC_EXTRALEAN
#ifdef near
#undef near
#endif
#ifdef far
#undef far
#endif
#ifdef pascal
#undef pascal
#endif
#endif
