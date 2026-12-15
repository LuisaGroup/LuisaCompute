#pragma once

#include <luisa/core/dll_export.h>
#include <luisa/core/intrin.h>

#ifdef __cplusplus

#include <luisa/core/stl/vector.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/optional.h>

namespace luisa {

[[nodiscard]] LUISA_CORE_API void *aligned_alloc(size_t alignment, size_t size) noexcept;
LUISA_CORE_API void aligned_free(void *p) noexcept;
[[nodiscard]] LUISA_CORE_API size_t pagesize() noexcept;

[[nodiscard]] LUISA_CORE_API luisa::string_view dynamic_module_prefix() noexcept;
[[nodiscard]] LUISA_CORE_API luisa::string_view dynamic_module_extension() noexcept;
[[nodiscard]] LUISA_CORE_API void *dynamic_module_load(const luisa::filesystem::path &path) noexcept;
LUISA_CORE_API void dynamic_module_destroy(void *handle) noexcept;
[[nodiscard]] LUISA_CORE_API void *dynamic_module_find_symbol(void *handle, const char *name) noexcept;
[[nodiscard]] LUISA_CORE_API luisa::string dynamic_module_name(luisa::string_view name) noexcept;
// [[nodiscard]] LUISA_CORE_API luisa::string demangle(const char *name) noexcept;

struct TraceItem {
    luisa::string module;
    uint64_t address;
    luisa::string symbol;
    size_t offset;
};

[[nodiscard]] LUISA_CORE_API luisa::string to_string(const TraceItem &item) noexcept;
[[nodiscard]] LUISA_CORE_API LUISA_NEVER_INLINE luisa::vector<TraceItem> backtrace() noexcept;
[[nodiscard]] LUISA_CORE_API luisa::string cpu_name() noexcept;

[[nodiscard]] LUISA_CORE_API luisa::string current_executable_path() noexcept;
[[nodiscard]] LUISA_CORE_API char env_separator() noexcept;
// Reads the current process environment, including changes made after a DLL
// was loaded. The owned result distinguishes an unset variable from an empty one.
[[nodiscard]] LUISA_CORE_API luisa::optional<luisa::string> get_environment_variable(const char *name) noexcept;

namespace platform {

// Suppresses Windows CRT debug assertion/abort dialogs, invalid-parameter and
// pure-call popups, and Windows Error Reporting message boxes, routing
// diagnostics to stderr instead. Idempotent and safe to call during early
// static initialization. Automatically invoked before ordinary C++ static
// initializers when LUISA_DISABLE_WIN_MESSAGE_BOX is defined; no-op on
// non-Windows platforms.
LUISA_CORE_API void disable_message_box() noexcept;

// ---------------------------------------------------------------------------
// Narrow <-> wide string conversion primitives over the ANSI code page
// (CP_ACP). Windows-only; POSIX builds keep paths as plain byte strings and
// the owning helpers below never call these.
//
// These primitives NEVER allocate: they only measure or fill caller-provided
// buffers, which makes them safe to export from luisa-core even for modules
// that link a different allocator override (see the note on the owning
// helpers below).
//
// narrow_to_wide_acp:
//   Query:  dst == nullptr -> returns the required wchar_t capacity INCLUDING
//           the null terminator, or 0 when `text` is empty or is not
//           representable in the ANSI code page (MB_ERR_INVALID_CHARS).
//   Fill:   writes up to `capacity` wchar_t (including the null terminator
//           when it fits) and returns the number of wchar_t written. Note:
//           whether that count includes the null terminator differs between
//           Windows builds (documented as excluded; observed as included), so
//           callers should size the buffer with the query result and strip
//           trailing nulls from the string instead of trusting the count.
// wide_to_narrow_acp:
//   Same contract over bytes. `strict` adds WC_ERR_INVALID_CHARS |
//   WC_NO_BEST_FIT_CHARS so an unrepresentable character fails (0 for
//   non-empty input) instead of becoming the default replacement character.
// ---------------------------------------------------------------------------
#if defined(LUISA_PLATFORM_WINDOWS) || defined(_WIN32) || defined(_WIN64)
[[nodiscard]] LUISA_CORE_API size_t narrow_to_wide_acp(luisa::string_view text, wchar_t *dst, size_t capacity) noexcept;
[[nodiscard]] LUISA_CORE_API size_t wide_to_narrow_acp(luisa::wstring_view text, char *dst, size_t capacity, bool strict) noexcept;
#endif

// Owning path <-> narrow-string conversions with the same semantics as
// luisa::path_from_narrow() and luisa::to_string(const filesystem::path&):
// the ANSI code page, never throwing (empty or undecodable input becomes an
// empty result), and path_to_narrow() degrades lossily (replacement
// characters) when the strict conversion fails.
//
// THESE HELPERS ARE INLINE ON PURPOSE. Every module in this project links its
// own allocator override - luisa-core uses mimalloc, luisa-backend-cuda uses
// the rpmalloc bundled in LLVMSupport.lib, other modules use the plain CRT -
// so an owning std::filesystem::path / luisa::string must be allocated AND
// freed inside the same module. A core-exported factory handing such an
// object to another module transfers a block across allocators and crashes at
// destruction (observed: access violation inside rpmalloc's free on the CUDA
// backend's first shader-cache lookup). Being inline gives every caller
// module its own copy; the allocation-free primitives above do the heavy
// lifting and are the only part that crosses the module boundary.
[[nodiscard]] inline luisa::filesystem::path path_from_narrow(luisa::string_view text) noexcept {
    luisa::filesystem::path result;
#if defined(LUISA_PLATFORM_WINDOWS) || defined(_WIN32) || defined(_WIN64)
    if (const size_t needed = narrow_to_wide_acp(text, nullptr, 0u); needed > 1u) {
        luisa::wstring wide(needed, L'\0');
        if (narrow_to_wide_acp(text, &wide[0], needed) != 0u) {
            while (!wide.empty() && wide.back() == L'\0') { wide.pop_back(); }
            result = luisa::filesystem::path{wide};
        }
    }
#else
    // POSIX paths are plain byte strings; construction cannot fail.
    result = luisa::filesystem::path{text};
#endif
    return result;
}

[[nodiscard]] inline luisa::string path_to_narrow(const luisa::filesystem::path &path) noexcept {
#if defined(LUISA_PLATFORM_WINDOWS) || defined(_WIN32) || defined(_WIN64)
    const std::wstring_view wide{path.native()};
    if (wide.empty()) { return {}; }
    // Strict CP_ACP first (byte-identical to path.string<char>() for every
    // representable path); lossy CP_ACP second, mirroring how the rest of
    // Windows resolves unrepresentable names.
    for (const bool strict : {true, false}) {
        if (const size_t needed = wide_to_narrow_acp(wide, nullptr, 0u, strict); needed > 1u) {
            luisa::string out(needed, '\0');
            if (wide_to_narrow_acp(wide, &out[0], needed, strict) != 0u) {
                while (!out.empty() && out.back() == '\0') { out.pop_back(); }
                return out;
            }
        }
    }
    return {};
#else
    return luisa::string{path.native()};
#endif
}

// ---------------------------------------------------------------------------
// Lock-free concurrent positional read-only file reader.
//
// On Windows, reading large files concurrently through `MapViewOfFile` incurs
// per-4 KiB working-set soft page faults contending on the process Working Set
// Lock, while sharing a single synchronous Win32 `HANDLE` serializes threads
// on `FILE_OBJECT::Lock` inside ntoskrnl. This primitive maintains a lock-free
// pool of independent kernel `FILE_OBJECT` handles lazily cloned via
// `ReOpenFile`, allowing concurrent NTFS `FastIoRead` (`FsRtlCopyRead`) calls
// with zero process working-set faults and zero RSS bloat.
//
// On POSIX, `pread()` is already positional and lock-free concurrent on a
// single file descriptor; this type wraps the fd with identical semantics.
//
// Allocator safety: always created and destroyed inside `luisa-core` via the
// exported functions below (never `delete`d by callers).
// ---------------------------------------------------------------------------
struct ConcurrentFileReader;

enum class ConcurrentFileReadHint : uint32_t {
    Default = 0u,    // Balanced OS caching (best for random/chunked MoE reads)
    Sequential = 1u, // Sequential read-ahead hint (FILE_FLAG_SEQUENTIAL_SCAN / POSIX_FADV_SEQUENTIAL)
    Random = 2u,     // Random-access hint (FILE_FLAG_RANDOM_ACCESS / POSIX_FADV_RANDOM)
};

// Returns true on platforms where multi-handle positional reads outperform
// first-touch / working-set-constrained whole-file mmap copies for multi-page
// reads (true on Windows unless `LUISA_WIN_CONCURRENT_FILE_READ=0`; false on
// POSIX). Callers with an existing mmap path (such as GGUF readers) can gate
// positional routing on this query for clean cross-platform behavior and easy
// single-binary A/B testing.
//
// NOTE: this is only a routing hint for callers that ALSO have an mmap path.
// It is NOT a capability query for ConcurrentFileReader: positional reads via
// ReadFile-with-OVERLAPPED / pread are usable on every supported platform, and
// direct callers (such as BinaryFileStream) must not gate on this function.
[[nodiscard]] LUISA_CORE_API bool prefers_concurrent_positional_read() noexcept;

// Opens a read-only file for concurrent positional reads.
// - `path_utf8`: UTF-8 path (converted strictly with CP_UTF8 on Windows).
// - `hint`: OS cache-manager access pattern hint.
// - `max_concurrency`: max pooled OS handles (0 = auto, clamped to [1, 64]).
// - `out_size_bytes`: optional; receives file byte length on success.
// Returns nullptr on failure.
[[nodiscard]] LUISA_CORE_API ConcurrentFileReader *concurrent_file_reader_open(
    luisa::string_view path_utf8,
    ConcurrentFileReadHint hint = ConcurrentFileReadHint::Default,
    uint32_t max_concurrency = 0u,
    uint64_t *out_size_bytes = nullptr) noexcept;

// Opens a read-only file from a native-narrow path without reinterpreting it
// as UTF-8:
// - Windows: ANSI code page (CP_ACP) bytes, matching std::fopen / BinaryFileStream.
//   Conversion happens inside luisa-core with no allocation crossing module boundaries.
// - POSIX: raw path bytes, delegated directly to concurrent_file_reader_open().
// Empty paths and paths containing embedded NUL bytes fail closed on all platforms.
// Returns nullptr on failure.
[[nodiscard]] LUISA_CORE_API ConcurrentFileReader *concurrent_file_reader_open_narrow(
    luisa::string_view path_narrow,
    ConcurrentFileReadHint hint = ConcurrentFileReadHint::Default,
    uint32_t max_concurrency = 0u,
    uint64_t *out_size_bytes = nullptr) noexcept;

#if defined(LUISA_PLATFORM_WINDOWS) || defined(_WIN32) || defined(_WIN64)
// UTF-16 overload on Windows for callers that already hold a wide path
// (e.g. `std::filesystem::path::c_str()`).
[[nodiscard]] LUISA_CORE_API ConcurrentFileReader *concurrent_file_reader_open_wide(
    const wchar_t *path_wide,
    ConcurrentFileReadHint hint = ConcurrentFileReadHint::Default,
    uint32_t max_concurrency = 0u,
    uint64_t *out_size_bytes = nullptr) noexcept;
#endif

// Wraps an ALREADY-OPENED read-only OS file handle WITHOUT taking ownership:
// the caller MUST destroy this reader BEFORE closing `native_handle`.
// - Windows: `native_handle` is a synchronous read-only Win32 `HANDLE`
//   (opened WITHOUT `FILE_FLAG_OVERLAPPED`).
// - POSIX: `native_handle` is `(void *)(intptr_t)fd` (fd >= 0).
// Returns nullptr if `native_handle` is null / INVALID_HANDLE_VALUE / fd < 0.
[[nodiscard]] LUISA_CORE_API ConcurrentFileReader *concurrent_file_reader_from_native_handle(
    void *native_handle,
    ConcurrentFileReadHint hint = ConcurrentFileReadHint::Default,
    uint32_t max_concurrency = 0u) noexcept;

// Closes all reader-owned handles (never closing a borrowed `native_handle`)
// and frees the reader inside `luisa-core`. Safe on nullptr.
LUISA_CORE_API void concurrent_file_reader_destroy(ConcurrentFileReader *reader) noexcept;

// Returns the primary OS handle (`HANDLE` on Windows, `(void *)(intptr_t)fd`
// on POSIX), or nullptr when `reader == nullptr`. Does not transfer ownership.
[[nodiscard]] LUISA_CORE_API void *concurrent_file_reader_native_handle(
    const ConcurrentFileReader *reader) noexcept;

// Thread-safe, lock-free positional exact read of `size` bytes at `offset`
// into `dst`. Returns true iff all `size` bytes were read.
// - `size == 0` succeeds immediately without I/O (as long as `reader != nullptr`).
// - On failure, stores the native OS error code (`GetLastError()` / `errno`, or
//   `ERROR_HANDLE_EOF` on Windows / `0` on POSIX for premature EOF) into
//   `*out_native_error` when non-null.
[[nodiscard]] LUISA_CORE_API bool concurrent_file_reader_read(
    ConcurrentFileReader *reader,
    uint64_t offset,
    void *dst,
    size_t size,
    uint32_t *out_native_error = nullptr) noexcept;

}// namespace platform
}// namespace luisa

#endif
