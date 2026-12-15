#include <cuda.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <luisa/core/clock.h>
#include <luisa/core/magic_enum.h>
#include <luisa/core/platform.h>
#include <luisa/runtime/dstorage.h>
#include "cuda_dstorage.h"
#include "cuda_cufile.h"

#ifdef LUISA_PLATFORM_WINDOWS
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

#undef None

namespace luisa::compute::cuda {

namespace {
/// Default download ring budget, shared by `query_capabilities()` and the
/// engine's own default so both report the same number.
constexpr size_t kDefaultDownloadBudget = 16u * 1024u * 1024u;
}// namespace

namespace cuda_dstorage_detail {
[[nodiscard]] static bool check_cuda_property_supported(CUdevice device, CUdevice_attribute prop) noexcept {
    auto good = 0;
    LUISA_CHECK_CUDA(cuDeviceGetAttribute(&good, prop, device));
    return good != 0;
}

[[nodiscard]] static int cuda_host_mem_register_flags(CUdevice device,
                                                      bool allow_read_only) noexcept {
    int flags = CU_MEMHOSTREGISTER_DEVICEMAP;
    if (!allow_read_only) {
        // `CU_MEMHOSTREGISTER_READ_ONLY` promises the device only reads the
        // range.  It is a hard mapping property of the driver, so a range that a
        // download (or a bidirectional transfer) will write must never ask for
        // it - the write would either fault or silently bypass the mapping.
        return flags;
    }
    if (check_cuda_property_supported(device, CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED)) {
        flags |= CU_MEMHOSTREGISTER_READ_ONLY;
    } else {
        LUISA_WARNING_WITH_LOCATION("CUDA device {} does not support read-only host memory registration.", device);
    }
    return flags;
}

/// True when this process runs on a WSL2 host, whose GPU driver is the
/// paravirtualized `dxgkrnl` path rather than the native kernel module.
///
/// `/dev/dxg` is the WSL GPU device and is present in every WSL2 distribution
/// that can see the host GPU; the kernel release string ("...-microsoft-standard-WSL2")
/// is the fallback for containers that do not mount it.
[[nodiscard]] inline bool running_under_wsl() noexcept {
#if defined(LUISA_PLATFORM_WINDOWS)
    return false;
#else
    static auto const is_wsl = []() noexcept {
        if (::access("/dev/dxg", F_OK) == 0) { return true; }
        auto *file = std::fopen("/proc/sys/kernel/osrelease", "rb");
        if (file == nullptr) { return false; }
        char buffer[256]{};
        auto length = std::fread(buffer, 1u, sizeof(buffer) - 1u, file);
        std::fclose(file);
        auto const release = luisa::string_view{buffer, length};
        constexpr char needle[] = "microsoft";
        constexpr auto needle_size = sizeof(needle) - 1u;
        auto lower = [](char c) noexcept {
            return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
        };
        for (auto i = size_t{0u}; i + needle_size <= release.size(); ++i) {
            auto match = true;
            for (auto k = size_t{0u}; k < needle_size; ++k) {
                if (lower(release[i + k]) != needle[k]) {
                    match = false;
                    break;
                }
            }
            if (match) { return true; }
        }
        return false;
    }();
    return is_wsl;
#endif
}

/// `LUISA_CUDA_DSTORAGE_FILE_REGISTER` (unset / `auto` / `1` / `0`): whether a
/// mapped file is handed to `cuMemHostRegister` for zero-copy device reads.
///
/// `auto` (the default) enables it everywhere except under WSL.  There the
/// paravirtualized driver spins forever *inside* `cuMemHostRegister` when the
/// mapped file's page-cache pages are large folios - which is exactly what a
/// single large sequential write leaves behind, so it is the common case and not
/// something a caller can avoid.  The spin never returns, so a return-code check
/// cannot recover from it; the only safe option is to not register the mapping
/// and let reads go through `cuMemcpyHtoDAsync` (same bytes, one extra DMA
/// through the driver's staging buffer).  Set the variable to `1` to force
/// registration on a host where the driver handles it.
[[nodiscard]] inline bool file_registration_enabled() noexcept {
    static auto const enabled = []() noexcept {
        if (auto *env = std::getenv("LUISA_CUDA_DSTORAGE_FILE_REGISTER")) {
            if (env[0] == '0') { return false; }
            if (env[0] == '1') { return true; }
        }
        return !running_under_wsl();
    }();
    return enabled;
}

#if defined(LUISA_PLATFORM_WINDOWS)
/// UTF-8 -> UTF-16 for the `W` Win32 file APIs.  `CreateFileA` would decode the
/// bytes in the ANSI code page, so a non-ASCII name (e.g. 测试_αβ.bin) either
/// fails to open or silently opens a *different* file.  Small paths are
/// converted into a stack buffer; only a name longer than 512 characters
/// allocates.  An empty path or bytes that are not valid UTF-8
/// (`MB_ERR_INVALID_CHARS`) yield an empty string, which the open below reports
/// exactly like any other missing file.
[[nodiscard]] static luisa::wstring cuda_utf8_to_wide_path(luisa::string_view path) noexcept {
    if (path.empty() ||
        path.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return {};
    }
    auto length = static_cast<int>(path.size());
    auto needed = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                        path.data(), length, nullptr, 0);
    if (needed <= 0) { return {}; }
    wchar_t stack_buffer[512u];
    luisa::wstring wide;
    auto *buffer = stack_buffer;
    if (static_cast<size_t>(needed) >= std::size(stack_buffer)) {
        wide.resize(static_cast<size_t>(needed) + 1u, L'\0');
        buffer = wide.data();
    }
    if (::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.data(),
                              length, buffer, needed) != needed) {
        return {};
    }
    buffer[needed] = L'\0';
    return luisa::wstring{buffer, static_cast<size_t>(needed)};
}
#endif

#if defined(LUISA_PLATFORM_WINDOWS)
/// Flags of a *writable/created* handle.
///
/// `bypass_os_cache` cannot be honoured here: the only writer this build has is
/// the *staged* positional writer (`WriteFile` from a pinned ring slot), whose
/// offsets, sizes and buffer addresses are arbitrary, while unbuffered Windows
/// I/O requires all three to be sector aligned - requesting it would simply make
/// every write fail with `ERROR_INVALID_PARAMETER`.  The public option documents
/// `bypass_os_cache` as a hint, so the flag is ignored *loudly* and the handle is
/// opened for buffered positional I/O instead of pretending to bypass the cache.
[[nodiscard]] static DWORD writable_file_flags(bool bypass_os_cache,
                                               luisa::string_view path) noexcept {
    if (bypass_os_cache) {
        LUISA_WARNING_WITH_LOCATION(
            "open_file/create_file('{}'): bypass_os_cache is ignored for a writable "
            "direct-storage handle - its staged positional writes are not sector "
            "aligned, so FILE_FLAG_NO_BUFFERING cannot be honoured; the file is "
            "opened with buffered positional I/O.",
            path);
    }
    return FILE_ATTRIBUTE_NORMAL;
}
#endif

}// namespace cuda_dstorage_detail
CUDAPinnedMemory::CUDAPinnedMemory(CUdevice device, void *p, size_t size,
                                   DStorageHostMemoryUsage usage) noexcept
    : _host_pointer{p}, _device_address{}, _size_bytes{size}, _usage{usage} {
    // Only an upload-only range is a legal read-only registration; a download or
    // bidirectional destination must stay writable from the device.
    auto read_only = !dstorage_host_memory_is_cpu_readable(usage);
    if (auto ret = cuMemHostRegister(p, size, cuda_dstorage_detail::cuda_host_mem_register_flags(device, read_only));
        ret != CUDA_SUCCESS) {
        const char *error_string = nullptr;
        cuGetErrorString(ret, &error_string);
        // The *bytes* stay usable for an upload (the read path serves a range
        // without a device address from the host), but a download destination
        // without a device alias must not be written by a "direct" async D2H, so
        // the encoder routes it through the bounded ring instead (see
        // `_encode_dstorage_write`).
        LUISA_WARNING_WITH_LOCATION(
            "Failed to register host memory ({} usage, {} byte(s)): {}; a download "
            "into this range is served by the bounded readback ring.",
            dstorage_host_memory_usage_name(usage), size,
            error_string == nullptr ? "unknown error" : error_string);
        return;
    }
    LUISA_CHECK_CUDA(cuMemHostGetDevicePointer(&_device_address, p, 0));
    LUISA_VERBOSE("Registered host memory at 0x{:016x} with {} "
                  "byte(s) into device address space at 0x{:016x} "
                  "(read_only = {}).",
                  reinterpret_cast<uint64_t>(p), size, _device_address,
                  read_only);
}

CUDAPinnedMemory::CUDAPinnedMemory(
    CUdevice device, size_t size,
    const DStorageHostMemoryOption &option) noexcept
    : _host_pointer{}, _device_address{}, _size_bytes{size}, _owned{true} {
    // A backend-owned range: `cuMemHostAlloc` pins it *and* gives it a device
    // address, so a stream can DMA straight out of it - no `cuMemHostRegister`,
    // no registration budget and no staging copy.
    (void)device;
    _usage = option.usage;
    // A CPU-readable download destination must never be write-combined (reads
    // from WC memory are pathologically slow); the runtime frontend already downgrades
    // a conflicting request, this is the backend's own guarantee.
    auto write_combined = option.write_combined &&
                          !dstorage_host_memory_is_cpu_readable(option.usage);
    auto flags = CU_MEMHOSTALLOC_DEVICEMAP |
                 (write_combined ? CU_MEMHOSTALLOC_WRITECOMBINED : 0u);
    if (auto ret = cuMemHostAlloc(&_host_pointer, size, flags); ret != CUDA_SUCCESS) {
        const char *error_string = nullptr;
        cuGetErrorString(ret, &error_string);
        LUISA_WARNING_WITH_LOCATION("Failed to allocate {} byte(s) of pinned host "
                                    "memory: {}.",
                                    size, error_string);
        _host_pointer = nullptr;
        _owned = false;
        return;
    }
    LUISA_CHECK_CUDA(cuMemHostGetDevicePointer(&_device_address, _host_pointer, 0u));
    LUISA_VERBOSE("Allocated {} byte(s) of pinned host memory at 0x{:016x} "
                  "(device 0x{:016x}, write_combined = {}).",
                  size, reinterpret_cast<uint64_t>(_host_pointer),
                  _device_address, option.write_combined);
}

CUDAPinnedMemory::~CUDAPinnedMemory() noexcept {
    if (_owned) {
        if (_host_pointer != nullptr) {
            LUISA_CHECK_CUDA(cuMemFreeHost(_host_pointer));
        }
        return;
    }
    if (_device_address) {
        LUISA_CHECK_CUDA(cuMemHostUnregister(_host_pointer));
    }
}

CUDAMappedFile::CUDAMappedFile(CUdevice device, luisa::string_view path) noexcept
    : CUDAMappedFile{device, path, DStorageFileOpenOption{}} {}

CUDAMappedFile::~CUDAMappedFile() noexcept {
    if (_concurrent_reader != nullptr) {
        luisa::platform::concurrent_file_reader_destroy(_concurrent_reader);
        _concurrent_reader = nullptr;
    }
    if (_device_address) {
        LUISA_CHECK_CUDA(cuMemHostUnregister(_mapped_pointer));
    }
#ifdef LUISA_PLATFORM_WINDOWS
    if (_mapped_pointer != nullptr) {
        UnmapViewOfFile(_mapped_pointer);
    }
    if (_file_mapping != nullptr) {
        CloseHandle(_file_mapping);
    }
    // A streaming file has a handle but no mapping at all, so the two are
    // released independently (closing the handle is what lets a caller delete
    // the file right after `close_file_handle`).
    if (_file_handle != nullptr) {
        CloseHandle(_file_handle);
    }
#else
    if (_mapped_pointer != nullptr) {
        munmap(_mapped_pointer, _size_bytes);
    }
    if (_file_handle != nullptr) {
        auto fd = static_cast<int>(reinterpret_cast<uint64_t>(_file_handle));
        close(fd);
    }
#endif
}

bool CUDAMappedFile::read(uint64_t offset, size_t size, void *dst) noexcept {
    if (_file_handle == nullptr) { return false; }
    if (offset > _size_bytes || size > _size_bytes - offset) { return false; }
    if (size == 0u) { return true; }
    if (dst == nullptr) { return false; }
    if (_mapped_pointer != nullptr) {
        // A mapping always serves the bytes (registered or not): the copy is a
        // plain host read, and the encoder decides whether the device side of
        // the transfer is a `cuMemcpyHtoDAsync` or a device-to-device copy.
        std::memcpy(dst, static_cast<const std::byte *>(_mapped_pointer) + offset, size);
        return true;
    }
    if (_concurrent_reader != nullptr) {
        return luisa::platform::concurrent_file_reader_read(
            _concurrent_reader, offset, dst, size);
    }
#ifdef LUISA_PLATFORM_WINDOWS
    // Positional read: the handle is synchronous (no FILE_FLAG_OVERLAPPED), so an
    // OVERLAPPED with an explicit offset reads at that offset without moving the
    // file pointer, and `OffsetHigh` covers offsets above 4 GiB.
    auto handle = static_cast<HANDLE>(_file_handle);
    auto *bytes = static_cast<std::byte *>(dst);
    size_t done = 0u;
    while (done < size) {
        auto position = offset + done;
        OVERLAPPED overlapped{};
        overlapped.Offset = static_cast<DWORD>(position & 0xffffffffull);
        overlapped.OffsetHigh = static_cast<DWORD>(position >> 32u);
        // `nNumberOfBytesToRead` is 32-bit, so long reads are issued in slices.
        auto slice = static_cast<DWORD>(std::min<size_t>(size - done, 0x40000000ull));
        DWORD transferred = 0u;
        if (ReadFile(handle, bytes + done, slice, &transferred, &overlapped) == FALSE) {
            return false;
        }
        if (transferred == 0u) { return false; }
        done += static_cast<size_t>(transferred);
    }
    return true;
#else
    auto fd = static_cast<int>(reinterpret_cast<uint64_t>(_file_handle));
    auto *bytes = static_cast<std::byte *>(dst);
    size_t done = 0u;
    while (done < size) {
        auto read_size = ::pread(fd, bytes + done, size - done,
                                 static_cast<off_t>(offset + done));
        if (read_size <= 0) { return false; }
        done += static_cast<size_t>(read_size);
    }
    return true;
#endif
}

namespace cuda_dstorage_detail {

#if defined(LUISA_PLATFORM_WINDOWS)
/// Positional, synchronous `WriteFile` (the handle is opened without
/// `FILE_FLAG_OVERLAPPED`, so an `OVERLAPPED` with an explicit offset writes at
/// that offset without moving the file pointer).  `nNumberOfBytesToWrite` is
/// 32-bit, so long writes are issued in slices.  `stats` (optional) receives the
/// actual syscall/byte accounting, including the calls a failure already issued.
[[nodiscard]] static bool write_at(HANDLE handle, uint64_t offset,
                                   const void *src, size_t size,
                                   CUDAMappedFile::IOStats *stats) noexcept {
    auto *bytes = static_cast<const std::byte *>(src);
    size_t done = 0u;
    while (done < size) {
        auto position = offset + done;
        OVERLAPPED overlapped{};
        overlapped.Offset = static_cast<DWORD>(position & 0xffffffffull);
        overlapped.OffsetHigh = static_cast<DWORD>(position >> 32u);
        auto slice = static_cast<DWORD>(std::min<size_t>(size - done, 0x40000000ull));
        DWORD transferred = 0u;
        if (stats != nullptr) { stats->calls++; }
        if (::WriteFile(handle, bytes + done, slice, &transferred, &overlapped) == FALSE) {
            return false;
        }
        if (transferred == 0u) { return false; }
        if (stats != nullptr) {
            stats->completed++;
            stats->bytes += static_cast<uint64_t>(transferred);
        }
        done += static_cast<size_t>(transferred);
    }
    return true;
}

[[nodiscard]] static bool set_file_size(HANDLE handle, size_t size) noexcept {
    LARGE_INTEGER distance{};
    distance.QuadPart = static_cast<LONGLONG>(size);
    if (::SetFilePointerEx(handle, distance, nullptr, FILE_BEGIN) == FALSE) {
        return false;
    }
    return ::SetEndOfFile(handle) != FALSE;
}
#else
[[nodiscard]] static bool write_at(int fd, uint64_t offset,
                                   const void *src, size_t size,
                                   CUDAMappedFile::IOStats *stats) noexcept {
    auto *bytes = static_cast<const std::byte *>(src);
    size_t done = 0u;
    while (done < size) {
        if (stats != nullptr) { stats->calls++; }
        auto written = ::pwrite(fd, bytes + done, size - done,
                                static_cast<off_t>(offset + done));
        if (written <= 0) { return false; }
        if (stats != nullptr) {
            stats->completed++;
            stats->bytes += static_cast<uint64_t>(written);
        }
        done += static_cast<size_t>(written);
    }
    return true;
}

[[nodiscard]] static bool set_file_size(int fd, size_t size) noexcept {
    return ::ftruncate(fd, static_cast<off_t>(size)) == 0;
}
#endif

/// One shared zero page: the growth gap of a reservation is written from here,
/// so zeroing a multi-megabyte gap costs no allocation.
[[nodiscard]] static const std::byte *zero_page(size_t &size) noexcept {
    constexpr auto kZeroPageSize = 64u * 1024u;
    static const auto page = [] {
        auto *p = new std::byte[kZeroPageSize]{};
        return p;
    }();
    size = kZeroPageSize;
    return page;
}

}// namespace cuda_dstorage_detail

CUDAMappedFile::CUDAMappedFile(CUdevice device, luisa::string_view path,
                               size_t initial_size_bytes,
                               const DStorageFileCreateOption &option) noexcept
    : _file_handle{},
      _file_mapping{},
      _mapped_pointer{},
      _device_address{},
      _size_bytes{},
      _access{DStorageFileAccess::WriteOnly},
      _growth_quantum_bytes{option.growth_quantum_bytes} {

    // A created output is *never* mapped or pinned as a whole file: the very
    // first download has to write into a positional handle, and mapping a file
    // the caller is about to grow would pin a stale snapshot of it.
    (void)device;
    auto file_name = luisa::string{path};
#ifdef LUISA_PLATFORM_WINDOWS
    auto wide_path = cuda_dstorage_detail::cuda_utf8_to_wide_path(path);
    if (wide_path.empty()) {
        LUISA_WARNING_WITH_LOCATION("Failed to create file: {}", file_name);
        return;
    }
    auto flags = cuda_dstorage_detail::writable_file_flags(option.bypass_os_cache, path);
    auto file_handle = ::CreateFileW(wide_path.c_str(), GENERIC_READ | GENERIC_WRITE,
                                     FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                     CREATE_ALWAYS, flags, nullptr);
    if (file_handle == INVALID_HANDLE_VALUE) {
        LUISA_WARNING_WITH_LOCATION("Failed to create file: {}", file_name);
        return;
    }
    if (!cuda_dstorage_detail::set_file_size(file_handle, initial_size_bytes)) {
        LUISA_WARNING_WITH_LOCATION("Failed to size created file '{}' to {} byte(s).",
                                    file_name, initial_size_bytes);
        ::CloseHandle(file_handle);
        return;
    }
    _file_handle = file_handle;
#else
    auto fd = ::open(file_name.c_str(), O_RDWR | O_CREAT | O_TRUNC, S_IRUSR | S_IWUSR);
    if (fd == -1) {
        LUISA_WARNING_WITH_LOCATION("Failed to create file: {}", file_name);
        return;
    }
    if (!cuda_dstorage_detail::set_file_size(fd, initial_size_bytes)) {
        LUISA_WARNING_WITH_LOCATION("Failed to size created file '{}' to {} byte(s).",
                                    file_name, initial_size_bytes);
        ::close(fd);
        return;
    }
    _file_handle = reinterpret_cast<void *>(static_cast<uint64_t>(fd));
#endif
    _size_bytes = initial_size_bytes;
    _prepared_physical_size = initial_size_bytes;
    _committed_frontier = initial_size_bytes;
    _streaming = true;// positional, never mapped
    LUISA_VERBOSE("Created direct-storage file '{}' ({} byte(s), growth quantum {}).",
                  path, initial_size_bytes, _growth_quantum_bytes);
}

CUDAMappedFile::CUDAMappedFile(CUdevice device, luisa::string_view path,
                               const DStorageFileOpenOption &option) noexcept
    : _file_handle{},
      _file_mapping{},
      _mapped_pointer{},
      _device_address{},
      _size_bytes{},
      _access{option.access},
      _growth_quantum_bytes{option.growth_quantum_bytes} {

    // ---- writable open: positional handle, no mapping ----------------------
    if (option.access != DStorageFileAccess::ReadOnly) {
        if (option.allow_full_mmap) {
            LUISA_WARNING_WITH_LOCATION(
                "open_file('{}'): allow_full_mmap is ignored for a {} handle - a "
                "writable file must not keep a whole-file read mapping (it would "
                "pin a stale snapshot of a file that is about to grow).",
                path, dstorage_file_access_name(option.access));
        }
        auto file_name = luisa::string{path};
        auto want_read = dstorage_file_access_readable(option.access);
#ifdef LUISA_PLATFORM_WINDOWS
        auto wide_path = cuda_dstorage_detail::cuda_utf8_to_wide_path(path);
        if (wide_path.empty()) {
            LUISA_WARNING_WITH_LOCATION("Failed to open file: {}", file_name);
            return;
        }
        auto access = GENERIC_WRITE | (want_read ? GENERIC_READ : 0u);
        auto flags = cuda_dstorage_detail::writable_file_flags(option.bypass_os_cache, path);
        auto file_handle = ::CreateFileW(wide_path.c_str(), access,
                                         FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                         OPEN_EXISTING, flags, nullptr);
        if (file_handle == INVALID_HANDLE_VALUE) {
            LUISA_WARNING_WITH_LOCATION("Failed to open file: {}", file_name);
            return;
        }
        LARGE_INTEGER size{};
        if (!::GetFileSizeEx(file_handle, &size)) {
            LUISA_WARNING_WITH_LOCATION("Failed to get file size: {}", file_name);
            ::CloseHandle(file_handle);
            return;
        }
        _file_handle = file_handle;
        _size_bytes = static_cast<size_t>(size.QuadPart);
#else
        auto fd = ::open(file_name.c_str(), want_read ? O_RDWR : O_WRONLY, 0);
        if (fd == -1) {
            LUISA_WARNING_WITH_LOCATION("Failed to open file: {}", file_name);
            return;
        }
        struct stat file_stat{};
        if (::fstat(fd, &file_stat) == -1) {
            LUISA_WARNING_WITH_LOCATION("Failed to get file size: {}", file_name);
            ::close(fd);
            return;
        }
        _file_handle = reinterpret_cast<void *>(static_cast<uint64_t>(fd));
        _size_bytes = static_cast<size_t>(file_stat.st_size);
#endif
        _prepared_physical_size = _size_bytes;
        _committed_frontier = _size_bytes;
        _streaming = true;
        LUISA_VERBOSE("Opened direct-storage file '{}' positionally ({} access, "
                      "{} byte(s), no mapping).",
                      path, dstorage_file_access_name(option.access),
                      _size_bytes.load(std::memory_order_relaxed));
        return;
    }
    // ---- read-only: the legacy mapping/registration path -------------------
    auto wants_streaming = [&option](size_t size_bytes) noexcept {
        return !option.allow_full_mmap &&
               (size_bytes > kMaxFullPinBytes || option.bypass_os_cache);
    };
#ifdef LUISA_PLATFORM_WINDOWS
    auto wide_path = cuda_dstorage_detail::cuda_utf8_to_wide_path(path);
    if (wide_path.empty()) {
        LUISA_WARNING_WITH_LOCATION("Failed to open file: {}", luisa::string{path});
        return;
    }
    DWORD open_flags = FILE_ATTRIBUTE_NORMAL;
    if (option.sequential_access && !option.bypass_os_cache) {
        open_flags |= FILE_FLAG_SEQUENTIAL_SCAN;
    }
    auto file_handle = CreateFileW(
        wide_path.c_str(), GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, open_flags, nullptr);
    if (file_handle == INVALID_HANDLE_VALUE) {
        LUISA_WARNING_WITH_LOCATION("Failed to open file: {}", luisa::string{path});
        return;
    }
    LARGE_INTEGER file_size{};
    if (!GetFileSizeEx(file_handle, &file_size)) {
        LUISA_WARNING_WITH_LOCATION("Failed to get file size: {}", luisa::string{path});
        CloseHandle(file_handle);
        return;
    }
    if (wants_streaming(static_cast<size_t>(file_size.QuadPart))) {
        auto const read_hint = (option.sequential_access && !option.bypass_os_cache)
                                   ? luisa::platform::ConcurrentFileReadHint::Sequential
                                   : luisa::platform::ConcurrentFileReadHint::Default;
        _file_handle = file_handle;
        _size_bytes = static_cast<size_t>(file_size.QuadPart);
        _streaming = true;
        _concurrent_reader = luisa::platform::concurrent_file_reader_from_native_handle(
            file_handle, read_hint, 0u);
        _prepared_physical_size = _size_bytes;
        _committed_frontier = _size_bytes;
        return;
    }
    auto file_mapping = CreateFileMapping(file_handle, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (file_mapping == nullptr) {
        LUISA_WARNING_WITH_LOCATION("Failed to create file mapping: {}", luisa::string{path});
        CloseHandle(file_handle);
        return;
    }
    auto mapped_address = MapViewOfFile(file_mapping, FILE_MAP_READ, 0, 0, 0);
    if (mapped_address == nullptr) {
        LUISA_WARNING_WITH_LOCATION("Failed to map file: {}", luisa::string{path});
        CloseHandle(file_mapping);
        CloseHandle(file_handle);
        return;
    }
    _file_handle = file_handle;
    _file_mapping = file_mapping;
    _mapped_pointer = mapped_address;
    _size_bytes = file_size.QuadPart;
#else
    auto file_handle = open(luisa::string{path}.c_str(), O_RDONLY, S_IRUSR);
    if (file_handle == -1) {
        LUISA_WARNING_WITH_LOCATION("Failed to open file: {}", luisa::string{path});
        return;
    }
    struct stat file_stat{};
    if (fstat(file_handle, &file_stat) == -1) {
        LUISA_WARNING_WITH_LOCATION("Failed to get file size: {}", luisa::string{path});
        close(file_handle);
        return;
    }
    if (option.sequential_access) {
        (void)::posix_fadvise(file_handle, 0, 0, POSIX_FADV_SEQUENTIAL);
    }
    if (wants_streaming(static_cast<size_t>(file_stat.st_size))) {
        auto const read_hint = (option.sequential_access && !option.bypass_os_cache)
                                   ? luisa::platform::ConcurrentFileReadHint::Sequential
                                   : luisa::platform::ConcurrentFileReadHint::Default;
        _file_handle = reinterpret_cast<void *>(static_cast<uint64_t>(file_handle));
        _size_bytes = static_cast<size_t>(file_stat.st_size);
        _streaming = true;
        _concurrent_reader = luisa::platform::concurrent_file_reader_from_native_handle(
            _file_handle, read_hint, 0u);
        _prepared_physical_size = _size_bytes;
        _committed_frontier = _size_bytes;
        return;
    }
    auto mapped_address = mmap(nullptr, file_stat.st_size, PROT_READ, MAP_PRIVATE, file_handle, 0);
    if (mapped_address == MAP_FAILED) {
        LUISA_WARNING_WITH_LOCATION("Failed to map file: {}", luisa::string{path});
        close(file_handle);
        return;
    }
    _file_handle = reinterpret_cast<void *>(static_cast<uint64_t>(file_handle));
    _mapped_pointer = mapped_address;
    _size_bytes = file_stat.st_size;
#endif
    _prepared_physical_size = _size_bytes;
    _committed_frontier = _size_bytes;
    if (!cuda_dstorage_detail::file_registration_enabled()) {
        return;
    }
    // A read-only mapping is only ever read by the device (the mapped upload
    // route), so the read-only registration stays enabled for it exactly as
    // before.
    if (auto ret = cuMemHostRegister(_mapped_pointer, _size_bytes,
                                     cuda_dstorage_detail::cuda_host_mem_register_flags(device, true));
        ret != CUDA_SUCCESS) {
        const char *error_string = nullptr;
        cuGetErrorString(ret, &error_string);
        LUISA_WARNING_WITH_LOCATION("Failed to register host memory for file '{}': {}.",
                                    luisa::string{path}, error_string);
#ifdef LUISA_PLATFORM_WINDOWS
        UnmapViewOfFile(_mapped_pointer);
        CloseHandle(_file_mapping);
#else
        munmap(_mapped_pointer, _size_bytes);
#endif
        _mapped_pointer = nullptr;
        _file_mapping = nullptr;
        _streaming = true;
        auto const read_hint = (option.sequential_access && !option.bypass_os_cache)
                                   ? luisa::platform::ConcurrentFileReadHint::Sequential
                                   : luisa::platform::ConcurrentFileReadHint::Default;
        _concurrent_reader = luisa::platform::concurrent_file_reader_from_native_handle(
            _file_handle, read_hint, 0u);
        return;
    }
    LUISA_CHECK_CUDA(cuMemHostGetDevicePointer(&_device_address, _mapped_pointer, 0));
    LUISA_VERBOSE("Mapped file '{}' to host address "
                  "0x{:016x} and device address 0x{:016x}.",
                  luisa::string{path},
                  reinterpret_cast<uint64_t>(_mapped_pointer),
                  _device_address);
}

bool CUDAMappedFile::write(uint64_t offset, size_t size, const void *src,
                           IOStats *stats) noexcept {
    if (!writable() || _file_handle == nullptr) { return false; }
    if (offset > _size_bytes || size > _size_bytes - offset) { return false; }
    if (size == 0u) { return true; }
    if (src == nullptr) { return false; }
#ifdef LUISA_PLATFORM_WINDOWS
    return cuda_dstorage_detail::write_at(static_cast<HANDLE>(_file_handle),
                                          offset, src, size, stats);
#else
    return cuda_dstorage_detail::write_at(
        static_cast<int>(reinterpret_cast<uint64_t>(_file_handle)), offset, src,
        size, stats);
#endif
}

bool CUDAMappedFile::zero_range(uint64_t offset, size_t size,
                                IOStats *stats) noexcept {
    if (size == 0u) { return true; }
    auto page_size = size_t{0u};
    auto *page = cuda_dstorage_detail::zero_page(page_size);
    auto done = size_t{0u};
    auto total = IOStats{};
    while (done < size) {
        auto chunk = std::min(page_size, size - done);
        // The gap is written from one shared zero page; every slice is its own
        // positional OS write, so the caller sees the real syscall count and the
        // bytes that really reached the file (also when a slice fails).
        if (!write(offset + done, chunk, page, &total)) { break; }
        done += chunk;
    }
    if (stats != nullptr) { *stats = total; }
    return done >= size;
}

bool CUDAMappedFile::set_size(size_t size_bytes) noexcept {
    if (!writable() || _file_handle == nullptr) { return false; }
    if (size_bytes <= _size_bytes) { return true; }
#ifdef LUISA_PLATFORM_WINDOWS
    if (!cuda_dstorage_detail::set_file_size(static_cast<HANDLE>(_file_handle), size_bytes)) {
        return false;
    }
#else
    if (!cuda_dstorage_detail::set_file_size(
            static_cast<int>(reinterpret_cast<uint64_t>(_file_handle)), size_bytes)) {
        return false;
    }
#endif
    _size_bytes = size_bytes;
    return true;
}

bool CUDAMappedFile::flush() noexcept {
    if (_file_handle == nullptr) { return false; }
#ifdef LUISA_PLATFORM_WINDOWS
    return ::FlushFileBuffers(static_cast<HANDLE>(_file_handle)) != FALSE;
#else
    auto fd = static_cast<int>(reinterpret_cast<uint64_t>(_file_handle));
    return ::fsync(fd) == 0;
#endif
}

bool CUDAMappedFile::prepare_capacity(size_t frontier_bytes,
                                      CapacityStats *stats) noexcept {
    std::scoped_lock lock{_growth_mutex};
    if (stats != nullptr) { *stats = CapacityStats{}; }
    if (frontier_bytes <= _prepared_physical_size) { return true; }
    // The plan allows a `growth_quantum_bytes` lookahead, but extending the OS
    // file past the requested frontier would also extend its on-disk EOF (which
    // `SetEndOfFile`/`ftruncate` *do* change immediately).  Uncommitted bytes must
    // not become readable, so this build prepares exactly the requested frontier
    // and keeps the quantum as a reported hint only.
    //
    // This is the only place that issues the size metadata call, so it is also the
    // only place that can report the real metadata operation count: a preparation
    // that is a no-op (another reservation of the same handle already grew the
    // file) does *not* count, which is what makes the counter scale with growth
    // quanta instead of with the append count.
    if (stats != nullptr) { stats->resized = true; }
    if (!set_size(frontier_bytes)) {
        LUISA_WARNING_WITH_LOCATION(
            "Failed to prepare {} byte(s) of direct-storage file capacity.",
            frontier_bytes);
        return false;
    }
    if (stats != nullptr) { stats->grew = true; }
    _prepared_physical_size = frontier_bytes;
    return true;
}

uint64_t CUDAMappedFile::begin_growth(
    size_t frontier_bytes, luisa::shared_ptr<DStorageFileControl> control,
    luisa::shared_ptr<DStorageAppendReceipt> receipt) noexcept {
    std::scoped_lock lock{_growth_mutex};
    _reserved_frontier = std::max(_reserved_frontier, frontier_bytes);
    if (_growth_failed) {
        // A poisoned coordinator can never commit this reservation, so recording
        // it would leave an entry (and its `Reserved` receipt) behind forever.
        // Fail closed: the caller fails its own receipt/control instead.
        return invalid_growth_sequence;
    }
    auto sequence = _next_growth_sequence++;
    _pending_growth.emplace_back(GrowthEntry{
        sequence, frontier_bytes, /*done=*/false, std::move(control),
        std::move(receipt)});
    return sequence;
}

void CUDAMappedFile::complete_growth(uint64_t sequence) noexcept {
    std::scoped_lock lock{_growth_mutex};
    // A later sequence may finish before an earlier one, so completion is
    // recorded per sequence and only the *contiguous* prefix is published: the
    // committed watermark never exposes EOF past an unfinished predecessor, and an
    // append receipt never reaches `Complete` ahead of one either.
    auto index = _pending_growth.size();
    for (auto i = size_t{0u}; i < _pending_growth.size(); ++i) {
        if (_pending_growth[i].sequence == sequence) {
            index = i;
            break;
        }
    }
    if (_growth_failed) {
        // Never publish anything for a poisoned handle, but do not leave the
        // receipt of this sequence `Reserved` either.
        if (index < _pending_growth.size()) {
            auto &entry = _pending_growth[index];
            if (entry.control != nullptr) { entry.control->report_growth_failure(); }
            if (entry.receipt != nullptr) { entry.receipt->set_failed(); }
            _pending_growth.erase(_pending_growth.begin() + static_cast<ptrdiff_t>(index));
        }
        return;
    }
    if (index >= _pending_growth.size()) {
        // The sequence is unknown (already committed, or never recorded): this is
        // a bookkeeping bug, and silently returning would hide a lost commit.
        LUISA_WARNING_WITH_LOCATION(
            "DStorage growth commit of an unknown sequence {} (next commit "
            "sequence {}, {} pending) was ignored.",
            sequence, _next_commit_sequence, _pending_growth.size());
        return;
    }
    _pending_growth[index].done = true;
    while (!_pending_growth.empty() &&
           _pending_growth.front().sequence == _next_commit_sequence &&
           _pending_growth.front().done) {
        auto entry = std::move(_pending_growth.front());
        _pending_growth.erase(_pending_growth.begin());
        _next_commit_sequence++;
        _committed_frontier = std::max(_committed_frontier, entry.frontier);
        if (entry.control != nullptr) {
            entry.control->commit(_committed_frontier);
        }
        if (entry.receipt != nullptr) {
            entry.receipt->set_completed(
                entry.control != nullptr ? entry.control->committed_size() : _committed_frontier);
        }
    }
}

void CUDAMappedFile::growth_snapshot(size_t &committed_size_bytes,
                                     size_t &reserved_size_bytes,
                                     bool &failed) noexcept {
    std::scoped_lock lock{_growth_mutex};
    committed_size_bytes = _committed_frontier;
    reserved_size_bytes = std::max(_reserved_frontier, _committed_frontier);
    failed = _growth_failed;
}

bool CUDAMappedFile::growth_failed() const noexcept {
    std::scoped_lock lock{_growth_mutex};
    return _growth_failed;
}

void CUDAMappedFile::report_growth_failure() noexcept {
    std::scoped_lock lock{_growth_mutex};
    _growth_failed = true;
    // No reservation of this handle may publish a watermark or a `Complete`
    // receipt any more: fail the ones that are still queued (their operation
    // already reported the failure) and poison their frontend control block, so a
    // caller never observes a receipt that stays `Reserved` forever.
    for (auto &entry : _pending_growth) {
        if (entry.control != nullptr) { entry.control->report_growth_failure(); }
        if (entry.receipt != nullptr) { entry.receipt->set_failed(); }
    }
    _pending_growth.clear();
}

namespace detail {

#ifdef LUISA_COMPUTE_ENABLE_NVCOMP
namespace cuda_dstorage_detail_2 {
static void cuda_compress_cpu(nvcomp::PimplManager &manager,
                              const std::byte *data, size_t size,
                              DStorageCompressionQuality quality,
                              vector<std::byte> &result) noexcept {
    LUISA_ASSERT(data != nullptr || size == 0,
                 "Input data must not be null when size is non-zero.");
    auto config = manager.configure_compression(size);
    auto max_output_size = luisa::align(config.max_compressed_buffer_size, 16u);
    auto temp_buffer = static_cast<CUdeviceptr>(0u);
    auto temp_buffer_size = max_output_size + size;
    LUISA_CHECK_CUDA(cuMemAllocAsync(&temp_buffer, temp_buffer_size, nullptr));
    auto output_buffer = temp_buffer;
    auto input_buffer = temp_buffer + max_output_size;
    LUISA_CHECK_CUDA(cuMemcpyHtoDAsync(input_buffer, data, size, nullptr));
    manager.compress(reinterpret_cast<const uint8_t *>(input_buffer),
                     reinterpret_cast<uint8_t *>(output_buffer), config);
    luisa::vector_resize(result, max_output_size);
    LUISA_CHECK_CUDA(cuMemcpyDtoHAsync(result.data(), output_buffer, max_output_size, nullptr));
    LUISA_CHECK_CUDA(cuMemFreeAsync(temp_buffer, nullptr));
    LUISA_CHECK_CUDA(cuStreamSynchronize(nullptr));
    auto compressed_size = manager.get_compressed_output_size(reinterpret_cast<uint8_t *>(result.data()));
    luisa::vector_resize(result, compressed_size);
}
}// namespace cuda_dstorage_detail_2
#endif

}// namespace detail

void CUDADStorageState::compress(const void *data, size_t size_bytes,
                               DStorageCompression algorithm,
                               DStorageCompressionQuality quality,
                               vector<std::byte> &result) noexcept {
    Clock clk;
    switch (algorithm) {
        case DStorageCompression::None: {
            LUISA_WARNING_WITH_LOCATION(
                "Compression algorithm is set to None. The data "
                "will be simply copied without compression.");
            luisa::vector_resize(result, size_bytes);
            if (size_bytes != 0u) {
                std::memcpy(result.data(), data, size_bytes);
            }
            break;
        }
#ifdef LUISA_COMPUTE_ENABLE_NVCOMP
        case DStorageCompression::GDeflate: {
            _device->with_handle([&] {
                // FIXME: nvCOMP does not support compression quality other than default
                auto algo = quality == DStorageCompressionQuality::Best ? 1 : 0;
                nvcomp::GdeflateManager manager{nvcompGdeflateCompressionMaxAllowedChunkSize,
                                                nvcompBatchedGdeflateOpts_t{algo}};
                detail::cuda_dstorage_detail_2::cuda_compress_cpu(
                    manager,
                    static_cast<const std::byte *>(data),
                    size_bytes, quality, result);
            });
            break;
        }
        case DStorageCompression::Cascaded: {
            _device->with_handle([&] {
                nvcomp::CascadedManager manager{nvcompCascadedCompressionMaxAllowedChunkSize,
                                                nvcompBatchedCascadedDefaultOpts};
                detail::cuda_dstorage_detail_2::cuda_compress_cpu(
                    manager,
                    static_cast<const std::byte *>(data),
                    size_bytes, quality, result);
            });
            break;
        }
        case DStorageCompression::LZ4: {
            _device->with_handle([&] {
                nvcomp::LZ4Manager manager{nvcompLZ4CompressionMaxAllowedChunkSize,
                                           nvcompBatchedLZ4DefaultOpts};
                detail::cuda_dstorage_detail_2::cuda_compress_cpu(
                    manager,
                    static_cast<const std::byte *>(data),
                    size_bytes, quality, result);
            });
            break;
        }
        case DStorageCompression::Snappy: {
            _device->with_handle([&] {
                nvcomp::SnappyManager manager{nvcompSnappyCompressionMaxAllowedChunkSize,
                                              nvcompBatchedSnappyDefaultOpts};
                detail::cuda_dstorage_detail_2::cuda_compress_cpu(
                    manager,
                    static_cast<const std::byte *>(data),
                    size_bytes, quality, result);
            });
            break;
        }
        case DStorageCompression::Bitcomp: {
            _device->with_handle([&] {
                nvcomp::BitcompManager manager{nvcompBitcompCompressionMaxAllowedChunkSize,
                                               nvcompBatchedBitcompDefaultOpts};
                detail::cuda_dstorage_detail_2::cuda_compress_cpu(
                    manager,
                    static_cast<const std::byte *>(data),
                    size_bytes, quality, result);
            });
            break;
        }
        case DStorageCompression::ANS: {
            _device->with_handle([&] {
                nvcomp::ANSManager manager{nvcompANSCompressionMaxAllowedChunkSize,
                                           nvcompBatchedANSDefaultOpts};
                detail::cuda_dstorage_detail_2::cuda_compress_cpu(
                    manager,
                    static_cast<const std::byte *>(data),
                    size_bytes, quality, result);
            });
            break;
        }
#endif
        default:
            LUISA_ERROR_WITH_LOCATION(
                "Unsupported compression algorithm: {}",
                luisa::to_string(algorithm));
    }

    auto ratio = static_cast<double>(result.size()) / static_cast<double>(size_bytes);
    LUISA_VERBOSE("Compressed {}B to {}B (ratio = {}) with {} in {} ms.",
                  size_bytes, result.size(), ratio, luisa::to_string(algorithm), clk.toc());
}

ResourceCreationInfo CUDADStorageState::create_stream_handle(const DStorageStreamOption &option) noexcept {
    // ---- direction and mode guard ----------------------------------------
    // `Device::create_dstorage_stream()` already runs the generic
    // capability-aware check; the backend repeats it because callers can reach
    // DeviceInterface directly and validation is optional.
    if (!dstorage_is_known_stream_type(option.type)) {
        LUISA_WARNING_WITH_LOCATION(
            "CUDA DirectStorage rejects an unknown stream direction ({}).",
            static_cast<uint32_t>(option.type));
        return ResourceCreationInfo::make_invalid();
    }
    if (auto error = dstorage_stream_option_error(option, query_capabilities());
        !error.empty()) {
        LUISA_WARNING_WITH_LOCATION(
            "CUDA DirectStorage rejects this stream option: {}.", error);
        return ResourceCreationInfo::make_invalid();
    }
    if (option.type == DStorageStreamType::Download) {
        // This build has no cuFile engine: `Native` would have to fail rather
        // than stage, and `require_hardware_direct_io` can never be proven, so
        // both are rejected here with an explicit reason instead of being
        // silently served by the staged route.
        if (option.download_file_io_mode == DStorageFileIOMode::Native) {
            LUISA_WARNING_WITH_LOCATION(
                "CUDA DirectStorage cannot create a download stream with "
                "Native file I/O: {}",
                cufile::unavailable_reason());
            return ResourceCreationInfo::make_invalid();
        }
        if (option.require_hardware_direct_io) {
            LUISA_WARNING_WITH_LOCATION(
                "CUDA DirectStorage cannot prove hardware-direct download I/O: {}",
                cufile::unavailable_reason());
            return ResourceCreationInfo::make_invalid();
        }
        // Upload-only options are ignored by documented rule; only the download
        // geometry is read by the engine below.
    } else if (option.upload_file_io_mode == DStorageUploadFileIOMode::Native) {
        // This build has no cuFile engine, so a forced native upload has to fail
        // rather than read the file another way.  The generic capability guard
        // above already rejects it (`supports_native_file_upload` is false); the
        // check is repeated here because validation is optional.
        LUISA_WARNING_WITH_LOCATION(
            "CUDA DirectStorage cannot create an upload stream with Native file "
            "I/O: {}",
            cufile::unavailable_reason());
        return ResourceCreationInfo::make_invalid();
    }
    // Forced upload `HostStaged` is accepted: every uncompressed file request of
    // such a stream is served by the bounded positional-reader/H2D ring (see
    // `CUDADStorageUploadEngine`), which is exactly the documented host-staged
    // route.  Requests the ring cannot serve correctly (nvCOMP input, sparse
    // tiles) are rejected at dispatch instead of being silently served by the
    // backend-selected mmap route.
    // The CUDA upload path maps files into host memory and registers pinned host
    // memory, so a single stream handles both source types transparently: the
    // `source` option is honored by accepting every value (there is no native
    // per-source queue to split, unlike DirectStorage).
    LUISA_INFO("CUDA DStorage {} stream created with source = {}.",
               dstorage_stream_type_name(option.type),
               luisa::to_string(option.source));
    auto p = _device->with_handle([this, &option, io_threads = _io_threads] {
        // `CUDADStorageStream` is a plain `CUDAStream` (nvCOMP-capable when the
        // backend is built with it) with the Phase-3 error/backlog state on top.
        // `CUDADevice::destroy_stream` deletes it through the virtual
        // `~CUDAStream`, so nothing else has to change.
        return luisa::new_with_allocator<CUDADStorageStream>(_device, option, io_threads);
    });
    if (p->is_download() &&
        (p->download_engine() == nullptr || !p->download_engine()->valid())) {
        LUISA_WARNING_WITH_LOCATION(
            "CUDA DirectStorage could not create the download staging ring.");
        _device->with_handle([p] { luisa::delete_with_allocator(p); });
        return ResourceCreationInfo::make_invalid();
    }
    if (auto *engine = p->is_download() ? nullptr : p->upload_engine()) {
        // An upload stream whose ring geometry cannot be honoured is only usable on
        // the mapped route: a mapped-file read never allocates the ring, so the
        // stream stays as cheap as before, but a positional (streaming) read of that
        // stream has to fail at dispatch instead of pinning more than the caller
        // allowed.  Only a *forced* `HostStaged` stream has to be rejectable here,
        // because it promises the ring for every file request.
        if (!engine->geometry_valid()) {
            if (p->upload_host_staged()) {
                LUISA_WARNING_WITH_LOCATION(
                    "CUDA DirectStorage cannot create an upload stream that forces "
                    "DStorageUploadFileIOMode::HostStaged: {}.",
                    engine->geometry_error());
                _device->with_handle([p] { luisa::delete_with_allocator(p); });
                return ResourceCreationInfo::make_invalid();
            }
        } else if (p->upload_host_staged()) {
            // Forced `HostStaged`: the ring is the stream's only upload route, so a
            // failure to create it now is a stream-creation failure (and the pinned
            // arena is created where the caller expects it, not on first use).
            if (!_device->with_handle([engine] { return engine->ensure_ring(); })) {
                LUISA_WARNING_WITH_LOCATION(
                    "CUDA DirectStorage could not create the upload staging ring of "
                    "a forced HostStaged stream: {}.",
                    engine->ring_error());
                _device->with_handle([p] { luisa::delete_with_allocator(p); });
                return ResourceCreationInfo::make_invalid();
            }
        }
    } else if (!p->is_download()) {
        LUISA_WARNING_WITH_LOCATION(
            "CUDA DirectStorage could not create an upload stream: the upload "
            "engine is missing.");
        _device->with_handle([p] { luisa::delete_with_allocator(p); });
        return ResourceCreationInfo::make_invalid();
    }
    ResourceCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(p);
    info.native_handle = p->handle();
    return info;
}

DStorageFileCreationInfo CUDADStorageState::open_file_handle(luisa::string_view path) noexcept {
    auto file = _device->with_handle([=, device = _device->handle().device()] {
        return luisa::new_with_allocator<CUDAMappedFile>(device, path);
    });
    // A file that is mapped but not device-registered is still usable: reads are
    // served from the mapping with `cuMemcpyHtoDAsync` (see
    // `cuda_dstorage_detail::file_registration_enabled()`).  A *streaming* file
    // has no mapping at all and is served by positional reads, so only a handle
    // without an OS file (open/mapping failed) invalidates the handle.
    if (!file->is_valid()) {
        LUISA_WARNING_WITH_LOCATION("Failed to map file: {}", path);
        luisa::delete_with_allocator(file);
        return DStorageFileCreationInfo::make_invalid();
    }
    DStorageFileCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(file);
    info.native_handle = file->mapped_pointer();
    info.size_bytes = file->size_bytes();
    // The legacy overload is read-only whatever a backend leaves in the record.
    info.access = DStorageFileAccess::ReadOnly;
    return info;
}

DStorageFileCreationInfo CUDADStorageState::open_file_handle(
    luisa::string_view path, const DStorageFileOpenOption &option) noexcept {
    // Read-only keeps the mapped/registration route byte-for-byte; a
    // writable open is a positional handle that never maps the file (a
    // `ReadWrite` file must not keep a stale whole-file read view).
    auto file = _device->with_handle([=, device = _device->handle().device()] {
        return luisa::new_with_allocator<CUDAMappedFile>(device, path, option);
    });
    if (!file->is_valid()) {
        LUISA_WARNING_WITH_LOCATION("Failed to open file ({} access): {}",
                                    dstorage_file_access_name(option.access), path);
        luisa::delete_with_allocator(file);
        return DStorageFileCreationInfo::make_invalid();
    }
    if (auto granted = file->access();
        !dstorage_file_access_covers(granted, option.access)) {
        LUISA_WARNING_WITH_LOCATION(
            "CUDA DirectStorage granted {} access for '{}', which does not cover "
            "the requested {}; the handle is closed instead of being mislabeled.",
            dstorage_file_access_name(granted), path,
            dstorage_file_access_name(option.access));
        _device->with_handle([file] { file->release(); });
        return DStorageFileCreationInfo::make_invalid();
    }
    if (file->is_streaming()) {
        LUISA_VERBOSE("CUDA DStorage: '{}' opened positionally ({} access, "
                      "{} byte(s), no whole-file mapping/registration).",
                      path, dstorage_file_access_name(file->access()),
                      file->size_bytes());
    }
    DStorageFileCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(file);
    info.native_handle = file->mapped_pointer();
    info.size_bytes = file->size_bytes();
    info.access = file->access();
    return info;
}

DStorageFileCreationInfo CUDADStorageState::create_file_handle(
    luisa::string_view path, size_t initial_size_bytes,
    const DStorageFileCreateOption &option) noexcept {
    auto file = _device->with_handle([=, device = _device->handle().device()] {
        return luisa::new_with_allocator<CUDAMappedFile>(
            device, path, initial_size_bytes, option);
    });
    if (!file->is_valid() || !file->writable()) {
        LUISA_WARNING_WITH_LOCATION(
            "CUDA DirectStorage could not create '{}' ({} byte(s)).",
            path, initial_size_bytes);
        luisa::delete_with_allocator(file);
        return DStorageFileCreationInfo::make_invalid();
    }
    if (file->size_bytes() != initial_size_bytes) {
        LUISA_WARNING_WITH_LOCATION(
            "Created '{}' reports {} byte(s) instead of the requested {}.",
            path, file->size_bytes(), initial_size_bytes);
        _device->with_handle([file] { file->release(); });
        return DStorageFileCreationInfo::make_invalid();
    }
    // `preallocate` is honoured by the exact-size creation above; a physical
    // preallocation that does not extend the file's logical EOF is not
    // implemented (`physical_preallocation_completed` stays false).
    DStorageFileCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(file);
    info.native_handle = nullptr;// a created output is never mapped
    info.size_bytes = file->size_bytes();
    info.access = file->access();
    return info;
}

bool CUDADStorageState::configure(const DStorageConfig &config) noexcept {
    // The CUDA path has no process-global native configuration, so a
    // re-configuration is accepted and only affects what is created afterwards.
    _configured = true;
    _staging_buffer_size = config.staging_buffer_size;
    _io_threads = config.io_threads;
    _disable_gpu_decompression = config.disable_gpu_decompression;
    _native_io = config.native_io;
    if (config.disable_gpu_decompression) {
        LUISA_VERBOSE("CUDA DStorage: gpu_decompression disabled by configuration.");
    }
    // The native engine is optional and absent from this build: record the
    // request and report precisely why it cannot be applied instead of silently
    // dropping it (and never claim a native capability afterwards).
    cufile::NativeConfig native_config{};
    native_config.max_direct_io_size_kb = config.native_io.max_direct_io_size_kb;
    native_config.max_pinned_memory_size_kb = config.native_io.max_pinned_memory_size_kb;
    native_config.poll_mode = config.native_io.poll_mode;
    native_config.poll_threshold_size_kb = config.native_io.poll_threshold_size_kb;
    luisa::string native_error;
    if (!cufile::apply_config(native_config, native_error)) {
        LUISA_INFO("CUDA DStorage native I/O configuration: {}", native_error);
    }
    return true;
}

DStorageCapabilities CUDADStorageState::query_capabilities() const noexcept {
    DStorageCapabilities caps{};
    // Ask the backend itself, so the mask always agrees with
    // `supports_compression()` (nvCOMP may be compiled out).
    uint32_t mask = 0u;
    constexpr DStorageCompression all[] = {
        DStorageCompression::None,
        DStorageCompression::GDeflate,
        DStorageCompression::Cascaded,
        DStorageCompression::LZ4,
        DStorageCompression::Snappy,
        DStorageCompression::Bitcomp,
        DStorageCompression::ANS,
        DStorageCompression::LZFSE,
        DStorageCompression::LZMA,
        DStorageCompression::LZBitmap,
    };
    for (auto i = 0u; i < static_cast<uint32_t>(sizeof(all) / sizeof(all[0])); i++) {
        if (supports_compression(all[i])) { mask |= 1u << i; }
    }
    caps.supported_compressions = mask;
    caps.effective_staging_buffer_size =
        _configured ? _staging_buffer_size : DStorageStreamOption::default_staging_buffer_size;
    // Decompression runs on the GPU and is only bounded by memory.
    caps.max_compressed_request_bytes = 0u;
    caps.max_queue_capacity = 0u;
    caps.file_offset_alignment = 1u;
    caps.host_memory_alignment = 4096u;
    caps.preferred_texture_row_pitch = 1u;
    // No GPUDirect Storage driver in this build (the portable
    // mmap/registration path is used instead), so no direction can claim
    // hardware-direct I/O.
    caps.hardware_direct_io = false;
#ifdef LUISA_COMPUTE_ENABLE_NVCOMP
    caps.gpu_decompression = !_disable_gpu_decompression &&
                             supports_compression(DStorageCompression::GDeflate);
#else
    caps.gpu_decompression = false;
#endif
    caps.supports_sparse_texture = false;
    // A mip chain becomes one `cuMemcpy3DAsync` per level on the same stream.
    caps.supports_multi_subresource = true;
    // `allocate_host_memory()` is backed by `cuMemHostAlloc`.
    caps.supports_host_allocation = true;
    // ---- download phase ---------------------------------------------------
    // The staged download engine (D2H into a bounded pinned ring plus
    // positional OS writes) exists, so `Download` streams are real.  Everything
    // that would need a native/GPUDirect route stays false.
    // The upload direction is reported explicitly; the capability mask above is
    // the only compression source.
    caps.supports_upload = true;
    caps.supports_download = true;
    caps.supports_sparse_download = false;// CUDA has no sparse resources here
    caps.supports_zero_copy_host_download = true;
    caps.supports_external_host_download = true;
    caps.supports_multi_subresource_download = true;
    caps.supports_host_image_copy = false;
    caps.supports_native_file_upload = false;
    caps.supports_native_file_download = false;
    caps.upload_hardware_direct_io = false;
    caps.download_hardware_direct_io = false;
    caps.supports_device_registration = false;
    caps.download_staging_buffer_size = kDefaultDownloadBudget;
    // The staged writer accepts arbitrary byte offsets and sizes.
    caps.upload_file_offset_alignment = 1u;
    caps.download_file_offset_alignment = 1u;
    caps.download_file_size_alignment = 1u;
    caps.download_device_offset_alignment = 1u;
    // The bounded positional-reader/H2D ring
    // (`CUDADStorageUploadEngine`) is what serves a forced upload `HostStaged`, and
    // it also replaces the old pageable/synchronizing streaming fallback, so the
    // capability is real.  It never claims native (cuFile) reads or hardware-direct
    // I/O: `supports_native_file_upload` and `upload_hardware_direct_io` stay false.
    //
    // The ring is created lazily for `Auto` streams (a mapped read
    // never allocates it) and eagerly for the forced `HostStaged` stream that this
    // capability advertises, so reporting it costs an `Auto` stream nothing.
    caps.supports_upload_host_staged_io = true;
    return caps;
}

DStorageHostMemoryInfo CUDADStorageState::allocate_host_memory_handle(
    size_t size_bytes, const DStorageHostMemoryOption &option) noexcept {
    if (size_bytes == 0u) [[unlikely]] {
        LUISA_WARNING("Cannot allocate an empty host memory range.");
        return HostMemoryInfo::make_invalid();
    }
    auto *pinned = _device->with_handle([=, device = _device->handle().device()] {
        return luisa::new_with_allocator<CUDAPinnedMemory>(device, size_bytes, option);
    });
    if (pinned == nullptr || pinned->host_pointer() == nullptr ||
        pinned->device_address() == 0u) [[unlikely]] {
        LUISA_WARNING("CUDA DStorage cannot allocate {} byte(s) of pinned host memory.",
                      size_bytes);
        luisa::delete_with_allocator(pinned);
        return HostMemoryInfo::make_invalid();
    }
    HostMemoryInfo info{};
    // The handle is the `CUDAPinnedMemory` itself, exactly like a
    // `pin_host_memory()` range, so a request resolves it with one dereference.
    info.handle = reinterpret_cast<uint64_t>(pinned);
    info.native_handle = pinned->host_pointer();
    info.host_ptr = pinned->host_pointer();
    info.size_bytes = size_bytes;
    return info;
}

void CUDADStorageState::free_host_memory_handle(uint64_t handle) noexcept {
    // Give back the *frontend* reference only: every in-flight copy holds one of
    // its own until its stream event fired (see `CUDADStorageSourceRecycler`), so
    // a `DStorageHostMemory` may be destroyed right after the dispatch.  The
    // destructor calls `cuMemFreeHost`, hence the context.
    auto *pinned = reinterpret_cast<CUDAPinnedMemory *>(handle);
    if (pinned != nullptr) {
        _device->with_handle([pinned] { pinned->release(); });
    }
}

void CUDADStorageState::close_file_handle(uint64_t handle) noexcept {
    // Same deferred contract: the mapping / registration / OS handle are released
    // with the last reference (`cuMemHostUnregister` + `munmap` need the context).
    auto *file = reinterpret_cast<CUDAMappedFile *>(handle);
    if (file != nullptr) {
        _device->with_handle([file] { file->release(); });
    }
}

DStoragePinnedMemoryInfo CUDADStorageState::pin_host_memory(void *ptr, size_t size_bytes) noexcept {
    auto p = _device->with_handle([=, device = _device->handle().device()] {
        return luisa::new_with_allocator<CUDAPinnedMemory>(device, ptr, size_bytes);
    });
    // As for files: a range whose `cuMemHostRegister` was refused keeps working
    // through the host path, so registration is not part of the validity test.
    if (p->host_pointer() == nullptr) {
        LUISA_WARNING_WITH_LOCATION("Failed to pin host memory.");
        luisa::delete_with_allocator(p);
        return DStoragePinnedMemoryInfo::make_invalid();
    }
    DStoragePinnedMemoryInfo info{};
    info.handle = reinterpret_cast<uint64_t>(p);
    info.native_handle = p->host_pointer();
    info.size_bytes = size_bytes;
    return info;
}

DStoragePinnedMemoryInfo CUDADStorageState::pin_host_memory(
    void *ptr, size_t size_bytes, DStorageHostMemoryUsage usage) noexcept {
    auto p = _device->with_handle([=, device = _device->handle().device()] {
        return luisa::new_with_allocator<CUDAPinnedMemory>(device, ptr, size_bytes, usage);
    });
    if (p->host_pointer() == nullptr) {
        LUISA_WARNING_WITH_LOCATION("Failed to pin host memory ({} usage).",
                                    dstorage_host_memory_usage_name(usage));
        luisa::delete_with_allocator(p);
        return DStoragePinnedMemoryInfo::make_invalid();
    }
    DStoragePinnedMemoryInfo info{};
    info.handle = reinterpret_cast<uint64_t>(p);
    info.native_handle = p->host_pointer();
    info.size_bytes = size_bytes;
    return info;
}

void CUDADStorageState::unpin_host_memory(uint64_t handle) noexcept {
    // The driver unregistration is deferred to the last in-flight copy.  The
    // caller still owns the *bytes* of a `pin_memory()` range (see the lifetime
    // note on the runtime direct-storage API), so it must keep them alive until the transfers
    // complete - or use `allocate_host_memory()` for a fire-and-forget lifetime.
    auto *pinned = reinterpret_cast<CUDAPinnedMemory *>(handle);
    if (pinned != nullptr) {
        _device->with_handle([pinned] { pinned->release(); });
    }
}

void CUDADStorageDownloadOperation::poison() noexcept {
    if (!_poisons_growth) { return; }
    // Only a *growing* request may poison growth: a failed fixed write or flush
    // leaves the file's append state alone.
    if (_control != nullptr) { _control->report_growth_failure(); }
    if (_receipt != nullptr) { _receipt->set_failed(); }
}

namespace {

/// Report a failing download stage: recoverable (callback) when the stream has a
/// handler, fail-loud otherwise - the documented direct-storage error contract.
void dstorage_download_failure(CUDADStorageStream *stream, DStorageErrorCode code,
                               int64_t native_code, luisa::string message) noexcept {
    if (stream->has_error_handler()) {
        stream->report_error(code, native_code, 0u, std::move(message));
        return;
    }
    LUISA_ERROR_WITH_LOCATION("{}", message);
}

/// Pageable/raw host destination: the bytes have to be copied out of the pinned
/// ring slot on the host, after the GPU copy of that slot completed.
class CUDADStorageRawStage final : public CUDADStorageDownloadStage {

private:
    CUDADStorageDownloadEngine *_engine;
    luisa::shared_ptr<CUDADStorageDownloadOperation> _operation;
    std::byte *_destination;
    size_t _size;

public:
    CUDADStorageRawStage(CUDADStorageDownloadEngine *engine,
                         luisa::shared_ptr<CUDADStorageDownloadOperation> operation,
                         void *destination, size_t size) noexcept
        : _engine{engine}, _operation{std::move(operation)},
          _destination{static_cast<std::byte *>(destination)}, _size{size} {}

    void run(const std::byte *data, size_t bytes) noexcept override {
        // A request that already failed must not publish more of its bytes into
        // the caller's memory (a later chunk cannot repair an earlier failure).
        if (_operation != nullptr && _operation->failed()) { return; }
        auto size = std::min(bytes, _size);
        if (size == 0u || data == nullptr) { return; }
        // Diagnostic fault injection at the real host-memory consumer (worker only).
        if (_engine != nullptr) { _engine->inject_delay(CUDADStorageDownloadDelay::host); }
        std::memcpy(_destination, data, size);
        if (_engine != nullptr) {
            _engine->counters().host_memcpy_bytes.fetch_add(size, std::memory_order_relaxed);
        }
    }
    /// The bytes only reached the caller's memory when no chunk of this request had
    /// already failed (a later chunk cannot repair an earlier failure).
    [[nodiscard]] bool host_consumer_succeeded() const noexcept override {
        return _operation == nullptr || !_operation->failed();
    }
};

/// File destination: positional write of the slot bytes plus, for a growing or
/// append request, the ordered capacity/zero-fill/commit protocol.
class CUDADStorageFileStage final : public CUDADStorageDownloadStage {

private:
    CUDADStorageDownloadEngine *_engine;
    CUDADStorageStream *_stream;
    CUDAMappedFile *_file;///< one retained reference, released by this stage
    luisa::shared_ptr<CUDADStorageDownloadOperation> _operation;
    size_t _offset;
    size_t _size;
    bool _flush;
    bool _prepare_capacity;
    bool _finalize;
    bool _has_growth;
    size_t _frontier;
    size_t _zero_fill_offset;
    size_t _zero_fill_size;
    uint64_t _growth_sequence;

private:
    /// Publish one failure of this request.  Only the first failing chunk reports
    /// it; a growing request additionally poisons its file/control block and
    /// fails its append receipt, while a fixed write only reports the error (a
    /// failed fixed write or flush must not disable later appends).
    void fail(luisa::string_view what, DStorageErrorCode code,
              int64_t native_code) noexcept {
        if (_operation != nullptr && !_operation->mark_failed()) { return; }
        if (_operation != nullptr && _operation->poisons_growth()) {
            _file->report_growth_failure();
            _operation->poison();
        }
        dstorage_download_failure(
            _stream, code, native_code,
            luisa::format("DStorage download {} failed for file range "
                          "[{}, {}) of a {} byte(s) request.",
                          what, _offset, _offset + _size, _size));
    }

public:
    CUDADStorageFileStage(CUDADStorageDownloadEngine *engine,
                          CUDADStorageStream *stream, CUDAMappedFile *file,
                          luisa::shared_ptr<CUDADStorageDownloadOperation> operation,
                          size_t offset, size_t size, bool flush,
                          bool prepare_capacity, bool finalize, bool has_growth,
                          size_t frontier, size_t zero_fill_offset,
                          size_t zero_fill_size,
                          uint64_t growth_sequence) noexcept
        : _engine{engine}, _stream{stream}, _file{file}, _operation{std::move(operation)},
          _offset{offset}, _size{size}, _flush{flush},
          _prepare_capacity{prepare_capacity}, _finalize{finalize},
          _has_growth{has_growth}, _frontier{frontier},
          _zero_fill_offset{zero_fill_offset},
          _zero_fill_size{zero_fill_size},
          _growth_sequence{growth_sequence} {
        // The stage owns the reference the encoder took for it.
        _file->retain();
    }
    ~CUDADStorageFileStage() noexcept override {
        _file->release();
    }
    /// The GPU copy failed: report it like a write failure so the handle is
    /// poisoned and the receipt is failed instead of completed with stale bytes.
    void cancel() noexcept override {
        fail("copy", DStorageErrorCode::DeviceError, 0);
    }
    /// Whether this chunk's bytes really reached the file / receipt: false when the
    /// shared operation already failed (this chunk's own write, capacity preparation,
    /// flush or receipt publication, or an earlier chunk of the same request), so a
    /// successful GPU fence never makes a failed host consumer look published.
    [[nodiscard]] bool host_consumer_succeeded() const noexcept override {
        return _operation == nullptr || !_operation->failed();
    }
    void run(const std::byte *data, size_t bytes) noexcept override {
        // An earlier chunk of the same request failed: never write or finalise
        // behind it (a partial request must not publish an EOF or a receipt).
        if (_operation != nullptr && _operation->failed()) { return; }
        if (_operation != nullptr && _operation->poisons_growth() &&
            _file->growth_failed()) {
            // Another growing operation poisoned this handle after this request
            // was queued. Its receipt/control were failed by the coordinator;
            // do not write data or commit an already-erased growth sequence.
            if (_operation->mark_failed()) { _operation->poison(); }
            return;
        }
        // ---- ordered capacity preparation --------------------------------
        // Every counter/delay below runs on the download worker, at the real
        // host I/O / metadata / commit wait (never on the submitting thread).
        if (_prepare_capacity) {
            if (_engine != nullptr) { _engine->inject_delay(CUDADStorageDownloadDelay::prepare); }
            // The counters come from what the handle *actually did*: a preparation
            // that is a no-op for this handle (already grown by an earlier
            // reservation) issues no metadata syscall and is not counted, so
            // `metadata_operations` scales with growth quanta instead of the append
            // count.  A call that was issued but failed is still one operation, and
            // only a call that really grew the OS file is a preallocation.
            auto capacity = CUDAMappedFile::CapacityStats{};
            auto prepared = _file->prepare_capacity(_frontier, &capacity);
            if (_engine != nullptr) {
                if (capacity.resized) {
                    _engine->counters().metadata_operations.fetch_add(1u, std::memory_order_relaxed);
                }
                if (capacity.grew) {
                    _engine->counters().preallocation_operations.fetch_add(1u, std::memory_order_relaxed);
                }
            }
            if (!prepared) {
                fail("capacity preparation", DStorageErrorCode::IoError, 0);
                return;
            }
        }
        // ---- positional data write ---------------------------------------
        if (bytes != 0u) {
            if (_engine != nullptr) {
                // Diagnostic fault injection at the real OS write.
                _engine->inject_delay(CUDADStorageDownloadDelay::write);
            }
            // `write_at` loops until the range is complete and reports the syscalls
            // it really issued, so the counters describe the OS calls instead of
            // one "request": a failed write is not counted as a success, and only
            // the slices that completed contribute bytes.
            auto io = CUDAMappedFile::IOStats{};
            auto written = data != nullptr && _file->write(_offset, bytes, data, &io);
            if (_engine != nullptr) {
                _engine->counters().io_submissions.fetch_add(io.calls, std::memory_order_relaxed);
                _engine->counters().io_writes.fetch_add(io.completed, std::memory_order_relaxed);
                _engine->counters().bytes_written.fetch_add(io.bytes, std::memory_order_relaxed);
            }
            if (!written) {
                fail("write", DStorageErrorCode::IoError, 0);
                return;
            }
        }
        if (!_finalize) { return; }
        // The zero-fill gap of this reservation never overlaps its own data, and
        // it lies above every earlier reservation, so writing it last cannot
        // erase data an earlier operation owns.
        if (_zero_fill_size != 0u) {
            if (_engine != nullptr) { _engine->inject_delay(CUDADStorageDownloadDelay::zero); }
            // One 64 KiB zero page per OS write, so a N byte gap is
            // `ceil(N / 64 KiB)` real syscalls; the counters publish exactly that
            // (and only the slices that completed, so a failed zero fill cannot
            // inflate the zero-fill byte count).
            auto io = CUDAMappedFile::IOStats{};
            auto zeroed = _file->zero_range(_zero_fill_offset, _zero_fill_size, &io);
            if (_engine != nullptr) {
                _engine->counters().io_submissions.fetch_add(io.calls, std::memory_order_relaxed);
                _engine->counters().io_writes.fetch_add(io.completed, std::memory_order_relaxed);
                _engine->note_zero_fill(io.bytes);
            }
            if (!zeroed) {
                fail("zero-fill", DStorageErrorCode::IoError, 0);
                return;
            }
        }
        if (_flush) {
            if (_engine != nullptr) { _engine->inject_delay(CUDADStorageDownloadDelay::flush); }
            auto flush_begin = std::chrono::steady_clock::now();
            auto flushed = _file->flush();
            if (_engine != nullptr) {
                _engine->counters().flush_operations.fetch_add(1u, std::memory_order_relaxed);
                _engine->counters().flush_microseconds.fetch_add(
                    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                              std::chrono::steady_clock::now() - flush_begin)
                                              .count()),
                    std::memory_order_relaxed);
            }
            if (!flushed) {
                fail("flush", DStorageErrorCode::IoError, 0);
                return;
            }
        }
        if (_has_growth) {
            // Only the *contiguous* growth prefix may be published: the file
            // coordinator commits the watermark and completes the append receipts
            // in reservation order, so this call is safe even when a later
            // operation already finished.
            if (_engine != nullptr) { _engine->inject_delay(CUDADStorageDownloadDelay::commit); }
            _file->complete_growth(_growth_sequence);
        }
    }
};

}// namespace

luisa::unique_ptr<CUDADStorageDownloadStage>
cuda_dstorage_make_raw_stage(CUDADStorageDownloadEngine *engine,
                             luisa::shared_ptr<CUDADStorageDownloadOperation> operation,
                             void *dst, size_t size) noexcept {
    return luisa::make_unique<CUDADStorageRawStage>(engine, std::move(operation), dst, size);
}

luisa::unique_ptr<CUDADStorageDownloadStage>
cuda_dstorage_make_file_stage(CUDADStorageDownloadEngine *engine,
                              CUDADStorageStream *stream, CUDAMappedFile *file,
                              luisa::shared_ptr<CUDADStorageDownloadOperation> operation,
                              size_t offset, size_t size, bool flush,
                              bool prepare_capacity, bool finalize, bool has_growth,
                              size_t frontier, size_t zero_fill_offset,
                              size_t zero_fill_size,
                              uint64_t growth_sequence) noexcept {
    return luisa::make_unique<CUDADStorageFileStage>(
        engine, stream, file, std::move(operation), offset, size, flush,
        prepare_capacity, finalize, has_growth, frontier, zero_fill_offset,
        zero_fill_size, growth_sequence);
}

namespace {

/// Case-insensitive ASCII comparison of two diagnostic control values.
[[nodiscard]] inline bool ascii_iequals(luisa::string_view a, luisa::string_view b) noexcept {
    if (a.size() != b.size()) { return false; }
    auto lower = [](char c) noexcept {
        return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    };
    for (auto i = size_t{0u}; i < a.size(); ++i) {
        if (lower(a[i]) != lower(b[i])) { return false; }
    }
    return true;
}

/// Strip the whitespace a shell-quoted list may leave around a token.
[[nodiscard]] inline luisa::string_view trim_ascii(luisa::string_view value) noexcept {
    constexpr auto is_space = [](char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    while (!value.empty() && is_space(value.front())) { value.remove_prefix(1u); }
    while (!value.empty() && is_space(value.back())) { value.remove_suffix(1u); }
    return value;
}

/// Upper bound of the injected delay (60 s): a diagnostic hook must not be able
/// to turn into an unbounded stall or overflow the microsecond count.
constexpr auto kMaxInjectedDelayMicroseconds = uint32_t{60u * 1000u * 1000u};

/// `LUISA_CUDA_DSTORAGE_SCHEDULE` (`pipelined` - the default - or `serial`),
/// sampled **once** at stream creation.
///
/// `serial` is the measured serial baseline the performance plan asks for: every
/// stage is fully retired by the worker before the next one is accepted, so the
/// pipeline produces exactly the same bytes in strict sequence.  It is a
/// diagnostic control, never a production fallback and never an `Auto` policy,
/// and it is reported as `DStorageStreamSchedule::Serial` by
/// `query_stream_info()` so a CSV row cannot silently claim the pipelined mode.
[[nodiscard]] DStorageStreamSchedule sample_download_schedule() noexcept {
    auto *env = std::getenv("LUISA_CUDA_DSTORAGE_SCHEDULE");
    if (env == nullptr) { return DStorageStreamSchedule::Pipelined; }
    auto value = trim_ascii(luisa::string_view{env});
    if (value.empty() || ascii_iequals(value, "pipelined")) {
        return DStorageStreamSchedule::Pipelined;
    }
    if (ascii_iequals(value, "serial")) {
        LUISA_WARNING_WITH_LOCATION(
            "LUISA_CUDA_DSTORAGE_SCHEDULE=serial: the download stream retires every "
            "stage before the next submission.  This is a measured serial diagnostic "
            "baseline, not a production mode.");
        return DStorageStreamSchedule::Serial;
    }
    LUISA_WARNING_WITH_LOCATION(
        "LUISA_CUDA_DSTORAGE_SCHEDULE='{}' is neither 'pipelined' nor 'serial'; the "
        "stream keeps the default pipelined schedule.",
        value);
    return DStorageStreamSchedule::Pipelined;
}

/// `LUISA_CUDA_DSTORAGE_DELAY_US` + optional `LUISA_CUDA_DSTORAGE_DELAY_STAGE`,
/// sampled **once** at stream creation.
///
/// A malformed value is reported loudly and disables the hook instead of being
/// silently rounded to "no delay", because a fault-injection run that did not
/// arm would otherwise look like a successful experiment.
[[nodiscard]] CUDADStorageDownloadDelay sample_download_delay() noexcept {
    CUDADStorageDownloadDelay delay{};
    auto *env = std::getenv("LUISA_CUDA_DSTORAGE_DELAY_US");
    if (env == nullptr) { return delay; }
    auto value = trim_ascii(luisa::string_view{env});
    uint64_t microseconds = 0u;
    auto digits_only = !value.empty();
    for (auto c : value) {
        if (c < '0' || c > '9') {
            digits_only = false;
            break;
        }
        microseconds = microseconds * 10u + static_cast<uint64_t>(c - '0');
        if (microseconds > kMaxInjectedDelayMicroseconds) { break; }
    }
    if (!digits_only) {
        LUISA_WARNING_WITH_LOCATION(
            "LUISA_CUDA_DSTORAGE_DELAY_US='{}' is not a non-negative integer; the "
            "download delay injection stays disabled.",
            value);
        return delay;
    }
    if (microseconds == 0u) {
        // An explicit 0 is the documented way to disable an inherited setting.
        return delay;
    }
    if (microseconds > kMaxInjectedDelayMicroseconds) {
        LUISA_WARNING_WITH_LOCATION(
            "LUISA_CUDA_DSTORAGE_DELAY_US={} is above the {} us bound and is clamped.",
            microseconds, kMaxInjectedDelayMicroseconds);
        microseconds = kMaxInjectedDelayMicroseconds;
    }
    delay.microseconds = static_cast<uint32_t>(microseconds);
    // Default: every host stage of the pipeline is delayed, so
    // `DELAY_US` alone produces a real "slow backend" trace.
    delay.stages = CUDADStorageDownloadDelay::all;
    if (auto *stage_env = std::getenv("LUISA_CUDA_DSTORAGE_DELAY_STAGE")) {
        auto remaining = trim_ascii(luisa::string_view{stage_env});
        auto stages = uint32_t{CUDADStorageDownloadDelay::none};
        auto saw_token = false;
        while (!remaining.empty()) {
            auto separator = remaining.find_first_of(",|;+ \t");
            auto token = trim_ascii(remaining.substr(0u, separator));
            remaining = separator == luisa::string_view::npos
                            ? luisa::string_view{}
                            : trim_ascii(remaining.substr(separator + 1u));
            if (token.empty()) { continue; }
            saw_token = true;
            using Delay = CUDADStorageDownloadDelay;
            if (ascii_iequals(token, "all")) {
                stages |= Delay::all;
            } else if (ascii_iequals(token, "none")) {
                stages = Delay::none;
            } else if (ascii_iequals(token, "write")) {
                stages |= Delay::write;
            } else if (ascii_iequals(token, "prepare")) {
                stages |= Delay::prepare;
            } else if (ascii_iequals(token, "commit")) {
                stages |= Delay::commit;
            } else if (ascii_iequals(token, "flush")) {
                stages |= Delay::flush;
            } else if (ascii_iequals(token, "zero")) {
                stages |= Delay::zero;
            } else if (ascii_iequals(token, "host")) {
                stages |= Delay::host;
            } else {
                LUISA_WARNING_WITH_LOCATION(
                    "LUISA_CUDA_DSTORAGE_DELAY_STAGE token '{}' is not one of "
                    "write|prepare|commit|flush|zero|host|all|none; it is ignored.",
                    token);
            }
        }
        if (!saw_token) {
            LUISA_WARNING_WITH_LOCATION(
                "LUISA_CUDA_DSTORAGE_DELAY_STAGE='{}' names no stage; every host "
                "stage is delayed instead.",
                luisa::string_view{stage_env});
        }
        delay.stages = stages;
    }
    if (delay.stages != CUDADStorageDownloadDelay::none) {
        LUISA_INFO("CUDA DStorage download stream: diagnostic delay injection armed "
                   "with {} us per selected host stage (stage mask {:#x}).",
                   delay.microseconds, delay.stages);
    }
    return delay;
}

/// Microseconds elapsed since `begin` (host steady clock).
[[nodiscard]] inline uint64_t elapsed_microseconds(
    std::chrono::steady_clock::time_point begin) noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - begin)
            .count());
}

}// namespace

void CUDADStorageDownloadCounters::snapshot(DStorageStreamCounters &out) const noexcept {
    auto read = [](const std::atomic<uint64_t> &value) noexcept {
        return value.load(std::memory_order_relaxed);
    };
    // ---- tracked: encode side -------------------------------------------
    out.commands = read(commands);
    out.descriptors = read(descriptors);
    out.copy_submissions = read(copy_submissions);
    out.events = read(events);
    out.slot_acquires = read(slot_acquires);
    out.slot_waits = read(slot_waits);
    out.slot_wait_microseconds = read(slot_wait_microseconds);
    out.slot_reuses = read(slot_reuses);
    out.staged_fallbacks = read(staged_fallbacks);
    out.append_reservations = read(append_reservations);
    out.zero_fill_bytes = read(zero_fill_bytes);
    out.peak_readback_bytes = read(peak_readback_bytes);
    out.peak_pinned_bytes = read(peak_pinned_bytes);
    out.peak_operation_depth = read(peak_operation_depth);
    out.peak_worker_queue_depth = read(peak_worker_queue_depth);
    out.allocation_operations = read(allocation_operations);
    // ---- tracked: download worker ---------------------------------------
    out.fences = read(fences);
    out.gpu_ready_requests = read(gpu_ready_requests);
    out.gpu_ready_bytes = read(gpu_ready_bytes);
    out.d2h_copies = read(d2h_copies);
    out.d2h_bytes = read(d2h_bytes);
    out.host_retired_requests = read(host_retired_requests);
    out.host_retired_bytes = read(host_retired_bytes);
    out.io_submissions = read(io_submissions);
    out.io_writes = read(io_writes);
    out.bytes_written = read(bytes_written);
    out.host_memcpy_bytes = read(host_memcpy_bytes);
    out.metadata_operations = read(metadata_operations);
    out.preallocation_operations = read(preallocation_operations);
    out.flush_operations = read(flush_operations);
    out.flush_microseconds = read(flush_microseconds);
    out.delay_injections = read(delay_injections);
    out.injected_delay_microseconds = read(injected_delay_microseconds);
    out.block_operations = read(block_operations);
    // ---- deliberately untracked on this route (honest zeros) -------------
    // No descriptor lists / command buffers exist for a CUDA staged copy, no native
    // (cuFile) or registered file I/O is performed, nothing is read from a file on
    // the download direction, and the staged writer has no re-pitch, sparse-tile,
    // texture-staging, preallocation-quantum or commit-stall path.  The engine never
    // spins or polls, and it does not time its own short critical sections, so those
    // counters stay zero rather than being estimated - and
    // `CUDADStorageDownloadEngine::counter_validity_mask()` deliberately leaves
    // their bits clear, so a gate cannot read these zeros as measurements.
    out.coalesced_copies = 0u;
    out.command_buffers = 0u;
    out.callbacks = 0u;
    out.registration_operations = 0u;
    out.direct_io_failures = 0u;
    out.repitch_bytes = 0u;
    out.bytes_read = 0u;
    out.short_writes = 0u;
    out.texture_staging_allocations = 0u;
    out.sparse_tile_copies = 0u;
    out.commit_stalls = 0u;
    out.peak_device_staging_bytes = 0u;
    out.lock_wait_microseconds = 0u;
    out.lock_hold_microseconds = 0u;
    out.poll_operations = 0u;
    out.spin_operations = 0u;
}

CUDADStorageDownloadEngine::CUDADStorageDownloadEngine(
    CUDADStorageStream *stream, const DStorageStreamOption &option,
    uint32_t io_threads) noexcept
    : _stream{stream} {
    // Diagnostic controls are sampled exactly once, here, so a stream's schedule
    // and fault injection cannot change underneath a running pipeline.
    _schedule = sample_download_schedule();
    _delay = sample_download_delay();

    constexpr auto kDefaultBudget = size_t{16u} * 1024u * 1024u;
    constexpr auto kDefaultChunk = size_t{4u} * 1024u * 1024u;
    constexpr auto kDefaultQueueCapacity = 32u;
    /// Hard bounds of the ring geometry.  The option values are caller input, so
    /// every derived value is checked: a hostile (or merely nonsensical) request
    /// must not turn into a huge `_slots` table, a wrapped multiplication or an
    /// allocation above the configured budget.
    constexpr auto kGranularity = size_t{4096u};
    constexpr auto kMinChunk = kGranularity;
    constexpr auto kMaxBudget = size_t{1u} << 30u;///< 1 GiB of pinned staging
    constexpr auto kMaxSlots = uint32_t{64u};
    constexpr auto kMaxQueueCapacity = uint32_t{4096u};

    auto clamp_budget = [](size_t value) noexcept {
        // Aligning *down* keeps the allocation inside the requested budget and
        // cannot overflow; a value below one page is raised to one page.
        auto bounded = std::min(std::max(value, size_t{4096u}), size_t{1u} << 30u);
        return bounded - bounded % size_t{4096u};
    };
    auto requested_budget = option.download_staging_buffer_size != 0u ? option.download_staging_buffer_size : kDefaultBudget;
    auto budget = clamp_budget(requested_budget);
    if (budget != requested_budget) {
        LUISA_INFO("CUDA DStorage download ring budget {} byte(s) clamped to {} "
                   "byte(s) (allowed range [{}, {}]).",
                   requested_budget, budget, kMinChunk, kMaxBudget);
    }
    auto requested_chunk = option.download_chunk_size != 0u ? option.download_chunk_size : kDefaultChunk;
    auto chunk = std::min(std::max(requested_chunk, kMinChunk), budget);
    chunk -= chunk % kGranularity;
    // A slot table is bounded independently of the budget: `download_ring_slots`
    // is a caller value and never sizes an allocation on its own.
    auto max_slots = static_cast<uint32_t>(std::max<size_t>(budget / kGranularity, 1u));
    max_slots = std::min(max_slots, kMaxSlots);
    auto requested_slots = option.download_ring_slots != 0u ? option.download_ring_slots : 0u;
    auto slots = requested_slots;
    if (slots == 0u) {
        slots = static_cast<uint32_t>(std::clamp<size_t>(budget / chunk, 2u, 16u));
    }
    slots = std::clamp(slots, 1u, max_slots);
    // The geometry must stay inside the configured memory budget: a chunk larger
    // than `budget / slots` would allocate more than the caller allowed.
    auto max_chunk = (budget / slots) - (budget / slots) % kGranularity;
    if (max_chunk < kMinChunk) {
        max_chunk = kMinChunk;
        slots = std::max(1u, static_cast<uint32_t>(budget / kMinChunk));
    }
    if (chunk > max_chunk) { chunk = max_chunk; }
    if (chunk != requested_chunk || slots != requested_slots) {
        LUISA_INFO("CUDA DStorage download ring uses {} slot(s) x {} byte(s) "
                   "(requested {} x {}, budget {}).",
                   slots, chunk, requested_slots, requested_chunk, budget);
    }
    auto requested_queue_capacity = option.download_queue_capacity != 0u ? option.download_queue_capacity : kDefaultQueueCapacity;
    auto queue_capacity = std::min(requested_queue_capacity, kMaxQueueCapacity);
    if (queue_capacity != requested_queue_capacity) {
        LUISA_INFO("CUDA DStorage download queue capacity {} clamped to {}.",
                   requested_queue_capacity, queue_capacity);
    }
    _budget = budget;
    _chunk = chunk;
    _slot_count = slots;
    _queue_capacity = queue_capacity;
    // Both factors are bounded above, so the product cannot wrap.
    _arena_size = chunk * slots;

    if (auto result = cuMemHostAlloc(&_arena_host, _arena_size, CU_MEMHOSTALLOC_DEVICEMAP);
        result != CUDA_SUCCESS) {
        const char *error_name = nullptr;
        cuGetErrorName(result, &error_name);
        LUISA_WARNING_WITH_LOCATION(
            "Failed to allocate {} byte(s) of pinned download staging memory: {}.",
            _arena_size, error_name == nullptr ? "unknown error" : error_name);
        _arena_host = nullptr;
        return;
    }
    _slots.resize(_slot_count);
    for (auto i = 0u; i < _slot_count; ++i) {
        auto &slot = _slots[i];
        slot.host = static_cast<std::byte *>(_arena_host) + i * _chunk;
        if (auto result = cuMemHostGetDevicePointer(&slot.device, slot.host, 0u);
            result != CUDA_SUCCESS) {
            LUISA_WARNING_WITH_LOCATION(
                "Failed to map download staging slot {} into the device address "
                "space.",
                i);
            return;
        }
        if (auto result = cuEventCreate(&slot.event, CU_EVENT_DISABLE_TIMING);
            result != CUDA_SUCCESS) {
            const char *error_name = nullptr;
            cuGetErrorName(result, &error_name);
            LUISA_WARNING_WITH_LOCATION("Failed to create a download slot event: {}.",
                                        error_name == nullptr ? "unknown error" : error_name);
            return;
        }
    }
    if (auto result = cuEventCreate(&_retire_event, CU_EVENT_DISABLE_TIMING);
        result != CUDA_SUCCESS) {
        LUISA_WARNING_WITH_LOCATION("Failed to create the download retirement event.");
        return;
    }
    _free_credits.store(_slot_count, std::memory_order_relaxed);
    // Diagnostics: the ring allocation is the only steady-state allocation of
    // this stream, and the arena size is the pinned watermark it occupies.
    _counters.allocation_operations.store(1u, std::memory_order_relaxed);
    update_peak(_counters.peak_pinned_bytes, _arena_size);
    // Exactly one worker per download stream drains the ring.  The process-wide
    // `DStorageConfig::io_threads` budget is an upper bound the engine must never
    // exceed, so a budget of any size still maps to a single worker here.  This is
    // a documented limitation of the download direction, not a pass of the plan's
    // worker-count gate: see the class comment (`io_threads` is honoured by the
    // upload ring only, and a strict FIFO with one worker makes a delayed file stage
    // head-of-line blocking for the whole stream).  The number that is actually
    // running is what `query_stream_info()` reports.
    (void)io_threads;
    // Publish the worker count *before* the thread exists: `io_threads()` is a
    // plain read from any thread, so it must never observe the unstarted zero.
    _io_threads = 1u;
    _worker = std::thread{[this] { worker_loop(); }};
    _valid = true;
    LUISA_VERBOSE("CUDA DStorage download ring: {} slot(s) x {} byte(s) "
                  "({} byte(s) of pinned memory), queue capacity {}, {} worker(s), "
                  "schedule {}.",
                  _slot_count, _chunk, _arena_size, _queue_capacity, _io_threads,
                  _schedule == DStorageStreamSchedule::Serial ? "serial" : "pipelined");
}

CUDADStorageDownloadEngine::~CUDADStorageDownloadEngine() noexcept {
    // Nothing may outlive the stream: the worker retires whatever is still queued
    // (file writes, growth commits and receipts of already submitted commands)
    // before it is joined, so the arena and the events can be released safely.
    {
        std::scoped_lock lock{_mutex};
        _stopping = true;
    }
    _work_cv.notify_all();
    if (_worker.joinable()) { _worker.join(); }
    // Post-join invariants.  The worker retires the whole queue before it observes
    // `_stopping`, so a stage can no longer hold a slot, a lease or a file
    // reference here: `has_pending()` must have collapsed, no lease may be
    // outstanding (the encoder is single-threaded and joined its own work), the
    // queue must be drained and every credit must be home.  A violation means a
    // credit was leaked, which would free the arena and the events while a stage
    // still uses them.
    LUISA_ASSERT(!has_pending(),
                 "A staged download stream still has an unretired host stage at "
                 "teardown.");
    {
        std::scoped_lock lock{_mutex};
        LUISA_ASSERT(_leased_not_enqueued == 0u,
                     "A staged download stream still owns {} leased ring slot(s) at "
                     "teardown.",
                     _leased_not_enqueued);
        LUISA_ASSERT(_pending_head >= _pending.size(),
                     "A staged download stream still has a queued host stage at "
                     "teardown.");
        LUISA_ASSERT(!_valid || _free_credits.load(std::memory_order_relaxed) == _slot_count,
                     "A staged download stream lost a ring credit ({} of {} free).",
                     _free_credits.load(std::memory_order_relaxed), _slot_count);
    }
    // The worker retires the whole queue before it observes `_stopping`, so no
    // host stage can still hold a slot, a stage object or a file reference here.
    for (auto &slot : _slots) {
        if (slot.event != nullptr) { cuEventDestroy(slot.event); }
    }
    _slots.clear();
    if (_retire_event != nullptr) { cuEventDestroy(_retire_event); }
    if (_arena_host != nullptr) { cuMemFreeHost(_arena_host); }
}

void CUDADStorageDownloadEngine::update_peak(std::atomic<uint64_t> &peak,
                                             uint64_t value) noexcept {
    auto current = peak.load(std::memory_order_relaxed);
    while (current < value) {
        if (peak.compare_exchange_weak(current, value, std::memory_order_relaxed,
                                       std::memory_order_relaxed)) {
            return;
        }
    }
}

size_t CUDADStorageDownloadEngine::find_free_slot_locked() noexcept {
    for (auto i = 0u; i < _slots.size(); ++i) {
        if (!_slots[i].busy) { return static_cast<size_t>(i); }
    }
    return std::numeric_limits<size_t>::max();
}

void CUDADStorageDownloadEngine::worker_loop() noexcept {
    // Bind this device context for the whole lifetime of the worker: every CUDA
    // call below (the slot event wait) needs it, and `ContextGuard` keeps it
    // bound for a thread that had none, so back-to-back waits do not switch
    // contexts.  The worker never takes the stream's dispatch lock, so a
    // submitting thread waiting for it can never deadlock.
    _stream->device()->with_handle([this] {
        for (;;) {
            PendingStage entry;
            {
                std::unique_lock lock{_mutex};
                while (_pending_head >= _pending.size() && !_stopping) {
                    _counters.block_operations.fetch_add(1u, std::memory_order_relaxed);
                    _work_cv.wait(lock, [this] noexcept {
                        return _stopping || _pending_head < _pending.size();
                    });
                }
                if (_pending_head >= _pending.size()) {
                    // `_stopping` and nothing left: the queue was fully retired.
                    return;
                }
                entry = std::move(_pending[_pending_head]);
                ++_pending_head;
                // Sample the queue depth here as well: a submitter blocked in
                // `acquire()` cannot enqueue anything, so an enqueue-time sample
                // alone never sees the depth that pressure actually reached.
                update_peak(_counters.peak_worker_queue_depth,
                            static_cast<uint64_t>(_pending.size() - _pending_head));
                // Compact the consumed prefix *after* the entry was moved out, so
                // no reference into the vector survives the move and the backlog
                // stays `O(ring depth)` instead of growing with the request count.
                if (_pending_head == _pending.size()) {
                    _pending.clear();
                    _pending_head = 0u;
                } else if (_pending_head >= _slot_count + 1u) {
                    _pending.erase(_pending.begin(),
                                   _pending.begin() + static_cast<ptrdiff_t>(_pending_head));
                    _pending_head = 0u;
                }
            }
            // Execute outside the lock: the stage performs the file I/O, the
            // growth commit and the receipt publication, none of which may block
            // the submitting thread's `acquire()`/`enqueue()` short sections.
            run_entry(entry);
            {
                std::scoped_lock lock{_mutex};
                _retired_sequence.store(entry.sequence, std::memory_order_release);
            }
            // Publish *after* the state update so a waiter that re-checks its
            // predicate under `_mutex` can never miss the wakeup.
            _retire_cv.notify_all();
        }
    });
}

void CUDADStorageDownloadEngine::run_entry(PendingStage &entry) noexcept {
    // ---- two-phase retirement, phase 1: the GPU produced the bytes --------
    auto copy_failed = false;
    if (entry.event != nullptr) {
        _counters.fences.fetch_add(1u, std::memory_order_relaxed);
        if (auto result = cuEventSynchronize(entry.event); result != CUDA_SUCCESS) {
            copy_failed = true;
            const char *error_name = nullptr;
            cuGetErrorName(result, &error_name);
            dstorage_download_failure(
                _stream, DStorageErrorCode::DeviceError, static_cast<int64_t>(result),
                luisa::format("CUDA download copy failed ({}).",
                              error_name == nullptr ? "unknown error" : error_name));
        } else if (entry.copy_bytes != 0u) {
            // Bytes are counted as ready only once the event proved it, and they
            // are counted exactly once (never from an estimate).  The slot-less
            // direct-D2H retirement carries its real byte count too, so a staged
            // download into registered pinned memory can never be mistaken for the
            // native zero-copy route (`native_download_stream_registered` is what
            // proves that, never a zero here).
            _counters.gpu_ready_requests.fetch_add(1u, std::memory_order_relaxed);
            _counters.gpu_ready_bytes.fetch_add(entry.copy_bytes, std::memory_order_relaxed);
            _counters.d2h_copies.fetch_add(entry.copy_count != 0u ? entry.copy_count : 1u,
                                           std::memory_order_relaxed);
            _counters.d2h_bytes.fetch_add(entry.copy_bytes, std::memory_order_relaxed);
        }
    }
    // ---- the host consumer (file write / memcpy / receipt publication) ----
    // Bytes are host-retired only when their host consumer really finished: a
    // successful GPU fence is *not* enough, because a failed write / capacity
    // preparation / flush / receipt publication publishes no bytes.
    auto host_consumed = !copy_failed;
    if (entry.stage != nullptr) {
        if (copy_failed) {
            // Nothing arrived in the slot: never publish bytes that were never
            // copied (the file/receipt stages poison the handle instead).
            entry.stage->cancel();
        } else {
            auto data = entry.slot < _slots.size()
                            ? static_cast<const std::byte *>(_slots[entry.slot].host)
                            : nullptr;
            entry.stage->run(data, entry.copy_bytes);
            // The consumer's own verdict, not the fence: a stage that failed - or
            // that skipped its consumer behind an earlier failed chunk of the same
            // request - published nothing.
            host_consumed = entry.stage->host_consumer_succeeded();
        }
    }
    // ---- two-phase retirement, phase 2: the credit returns after the ------
    //      *final* consumer of the slot's bytes, never at the GPU fence.
    if (entry.slot < _slots.size()) {
        // The credit is published under the same lock that owns `Slot::busy`, so a
        // concurrent `free_slots()` (a relaxed atomic read behind
        // `query_queue_status()`) can never observe the transient underflow of an
        // increment issued after the unlock - which would look like the
        // `0xffffffff` "unbounded" sentinel.
        std::scoped_lock lock{_mutex};
        auto &slot = _slots[entry.slot];
        slot.busy = false;
        slot.generation++;
        _leased_bytes -= _chunk;
        _free_credits.fetch_add(1u, std::memory_order_release);
    }
    if (entry.retire_requests != 0u || entry.retire_bytes != 0u) {
        // The backlog (`query_queue_status`) drops only after the host consumer,
        // so a caller that sees the request retired also sees its bytes published.
        _stream->account_completed(entry.retire_requests, entry.retire_bytes);
    }
    if (entry.copy_bytes != 0u && host_consumed) {
        // Only bytes whose host consumer finished inflate the watermark: a failed
        // copy never produced them, and a failed or skipped host consumer never
        // published them (a failure row must never read as host-retired bytes).
        _counters.host_retired_requests.fetch_add(1u, std::memory_order_relaxed);
        _counters.host_retired_bytes.fetch_add(entry.copy_bytes, std::memory_order_relaxed);
    }
}

void CUDADStorageDownloadEngine::wait_retired(uint64_t sequence) noexcept {
    std::unique_lock lock{_mutex};
    while (_retired_sequence.load(std::memory_order_acquire) < sequence) {
        _counters.block_operations.fetch_add(1u, std::memory_order_relaxed);
        _retire_cv.wait(lock);
    }
}

void CUDADStorageDownloadEngine::wait_all() noexcept {
    // Everything enqueued before this call has to be retired.  The submitter and
    // the drain are serialized by the stream's dispatch lock, so no newer stage
    // can be added while this waits.
    auto target = _submitted_sequence.load(std::memory_order_acquire);
    std::unique_lock lock{_mutex};
    while (_retired_sequence.load(std::memory_order_acquire) < target) {
        _counters.block_operations.fetch_add(1u, std::memory_order_relaxed);
        _retire_cv.wait(lock);
    }
}

void CUDADStorageDownloadEngine::await_admission(uint32_t capacity) noexcept {
    if (capacity == 0u) { return; }
    std::unique_lock lock{_mutex};
    // The worker decrements the stream's outstanding-request count after each host
    // consumer and notifies this condition variable, so the wait is bounded by the
    // configured capacity and never runs a stage on the submitting thread.  The
    // `has_queued` term makes the loop deadlock-free by construction: with nothing
    // left to retire the backlog can only be this submission's own accounting,
    // which is not yet queued here.
    while (_stream->pending_requests() >= capacity && _pending_head < _pending.size()) {
        _counters.block_operations.fetch_add(1u, std::memory_order_relaxed);
        _retire_cv.wait(lock);
    }
}

CUDADStorageDownloadEngine::Lease CUDADStorageDownloadEngine::acquire(size_t bytes) noexcept {
    // A chunk never exceeds one slot; silently copying `min(bytes, chunk)` would
    // leave the caller free to overrun the slot, so this is a contract assertion.
    LUISA_ASSERT(bytes <= _chunk,
                 "A DStorage download chunk of {} byte(s) does not fit the {} "
                 "byte(s) ring slot.",
                 bytes, _chunk);
    std::unique_lock lock{_mutex};
    // The encoder acquires one slot at a time and enqueues it before it asks for
    // the next one, so a lease left over here would be a caller bug that could
    // only surface as a silent wait for a credit that will never return.
    LUISA_ASSERT(_leased_not_enqueued == 0u,
                 "DStorage download ring acquired a slot that was never queued.");
    auto waited = false;
    auto wait_begin = std::chrono::steady_clock::time_point{};
    for (;;) {
        if (auto index = find_free_slot_locked();
            index != std::numeric_limits<size_t>::max()) {
            auto &slot = _slots[index];
            slot.busy = true;
            if (slot.generation != 0u) {
                _counters.slot_reuses.fetch_add(1u, std::memory_order_relaxed);
            }
            _leased_not_enqueued++;
            _leased_bytes += _chunk;
            _free_credits.fetch_sub(1u, std::memory_order_release);
            _counters.slot_acquires.fetch_add(1u, std::memory_order_relaxed);
            if (waited) {
                _counters.slot_waits.fetch_add(1u, std::memory_order_relaxed);
                _counters.slot_wait_microseconds.fetch_add(
                    elapsed_microseconds(wait_begin), std::memory_order_relaxed);
            }
            update_peak(_counters.peak_readback_bytes, _leased_bytes);
            return Lease{index, slot.host, slot.device, _chunk};
        }
        // Ring pressure: every busy slot belongs to a queued or running stage, so
        // the only thing that can free one is the worker.  Wait for its credit -
        // the submitting thread never runs a host stage, which is why a slow file
        // write stalls the pipeline here instead of becoming an inline write.
        if (!waited) {
            waited = true;
            wait_begin = std::chrono::steady_clock::now();
        }
        _counters.block_operations.fetch_add(1u, std::memory_order_relaxed);
        _retire_cv.wait(lock);
    }
}

void CUDADStorageDownloadEngine::enqueue(
    const Lease &lease, luisa::unique_ptr<CUDADStorageDownloadStage> stage,
    size_t copy_bytes, uint32_t retire_requests, uint64_t retire_bytes) noexcept {
    // The event is recorded *before* the entry becomes visible to the worker, and
    // the credit of this slot cannot be handed out again until the worker retired
    // this stage, so re-recording the slot event can never race a pending wait.
    LUISA_ASSERT(lease.index < _slots.size(),
                 "DStorage download stage must be queued on an acquired slot.");
    LUISA_CHECK_CUDA(cuEventRecord(_slots[lease.index].event, _stream->handle()));
    _counters.events.fetch_add(1u, std::memory_order_relaxed);
    uint64_t sequence = 0u;
    {
        std::scoped_lock lock{_mutex};
        LUISA_ASSERT(_leased_not_enqueued != 0u && _slots[lease.index].busy,
                     "DStorage download stage must be queued on an acquired slot.");
        sequence = _submitted_sequence.fetch_add(1u, std::memory_order_acq_rel) + 1u;
        _pending.emplace_back(PendingStage{lease.index, _slots[lease.index].event,
                                           copy_bytes, copy_bytes != 0u ? 1u : 0u,
                                           retire_requests, retire_bytes,
                                           sequence, std::move(stage)});
        _leased_not_enqueued--;
        update_peak(_counters.peak_worker_queue_depth,
                    static_cast<uint64_t>(_pending.size() - _pending_head));
    }
    _work_cv.notify_one();
    if (_schedule == DStorageStreamSchedule::Serial) {
        // Serial diagnostic baseline: this stage is fully retired (bytes written,
        // growth committed, receipt published, credit returned) before the next
        // submission is accepted.  The submitting thread only waits - the worker
        // still executes the stage.
        wait_retired(sequence);
    }
}

void CUDADStorageDownloadEngine::abandon(const Lease &lease) noexcept {
    if (lease.index >= _slots.size()) { return; }// never acquired
    auto released = false;
    {
        std::scoped_lock lock{_mutex};
        // Nothing leased: the caller's lease was already queued (or it never had
        // one), so there is no credit to return and touching the slot would clear
        // one that a queued stage still owns.
        if (_leased_not_enqueued == 0u || !_slots[lease.index].busy) { return; }
        auto &slot = _slots[lease.index];
        slot.busy = false;
        slot.generation++;
        _leased_bytes -= _chunk;
        _leased_not_enqueued--;
        // Same lock as `Slot::busy`, so `free_slots()` can never observe the
        // transient underflow (see `run_entry`).
        _free_credits.fetch_add(1u, std::memory_order_release);
        released = true;
    }
    if (released) { _retire_cv.notify_all(); }
}

void CUDADStorageDownloadEngine::enqueue_without_slot(
    luisa::unique_ptr<CUDADStorageDownloadStage> stage, CUevent event,
    size_t copy_bytes, uint32_t copy_count,
    uint32_t retire_requests, uint64_t retire_bytes) noexcept {
    uint64_t sequence = 0u;
    {
        std::scoped_lock lock{_mutex};
        sequence = _submitted_sequence.fetch_add(1u, std::memory_order_acq_rel) + 1u;
        _pending.emplace_back(PendingStage{std::numeric_limits<size_t>::max(), event,
                                           copy_bytes, copy_count, retire_requests,
                                           retire_bytes, sequence, std::move(stage)});
        update_peak(_counters.peak_worker_queue_depth,
                    static_cast<uint64_t>(_pending.size() - _pending_head));
    }
    _work_cv.notify_one();
    if (_schedule == DStorageStreamSchedule::Serial) {
        wait_retired(sequence);
    }
}

void CUDADStorageDownloadEngine::inject_delay(uint32_t stage) noexcept {
    // One predictable branch when the hook is not armed: no clock read, no
    // syscall, no counter update.
    if (!_delay.armed(stage)) { return; }
    // Worker-only by construction (only host stages reach this), so the sleep is
    // never charged to the submitting thread or to a benchmark harness.
    std::this_thread::sleep_for(std::chrono::microseconds{_delay.microseconds});
    _counters.delay_injections.fetch_add(1u, std::memory_order_relaxed);
    _counters.injected_delay_microseconds.fetch_add(_delay.microseconds,
                                                     std::memory_order_relaxed);
}

CUDADStorageStream::CUDADStorageStream(CUDADevice *device,
                                       const DStorageStreamOption &option,
                                       uint32_t io_threads) noexcept
    : CUDACompressionStream{device}, _type{option.type} {
    _page_aligned_io = option.page_aligned_io;
    if (_type == DStorageStreamType::Download) {
        _download_file_io_mode = option.download_file_io_mode;
        // The download engine allocates the ring, samples its diagnostic schedule
        // and delay hook once and starts its single worker thread; from then on
        // only that worker waits events and executes the host/file stages.
        _download_engine = luisa::make_unique<CUDADStorageDownloadEngine>(this, option, io_threads);
        if (!_download_engine->valid()) {
            LUISA_WARNING_WITH_LOCATION(
                "CUDA DStorage could not create the download staging ring; the "
                "stream will reject its creation.");
        }
        return;
    }
    // An upload stream owns the bounded positional-reader/H2D ring; a download
    // stream never allocates it (upload-only options are ignored by documented
    // rule and must not size an unused engine).
    //
    // The engine only resolves its geometry here.  An `Auto` stream keeps
    // the historical footprint (no pinned arena, no reader thread) until its first
    // positional read needs the ring; only a *forced* `HostStaged` stream creates
    // it eagerly, because such a stream promises that no request takes the
    // mapped/registration route, and the creation is then owned by
    // `create_stream_handle()`, which can still reject the stream.
    _upload_file_io_mode = option.upload_file_io_mode;
    _upload_engine = luisa::make_unique<CUDADStorageUploadEngine>(this, option, io_threads);
}

CUDADStorageStream::~CUDADStorageStream() noexcept {
    // Stop acceptance, then let the download worker retire every queued host stage
    // so an already submitted download still reaches its file/receipt.  The
    // engine's own destructor insists on an empty queue again (idempotent), joins
    // the worker and only then releases the ring.
    drain_download_stages();
}

void CUDADStorageStream::drain_download_stages() noexcept {
    if (_download_engine != nullptr) { _download_engine->wait_all(); }
}

void CUDADStorageStream::await_download_capacity() noexcept {
    if (_download_engine == nullptr) { return; }
    // Backpressure is a bounded wait for the download worker's retirement
    // notifications.  It never runs a host stage on this (submitting) thread, so a
    // slow file write cannot turn a `submit()` into a synchronous write.
    _download_engine->await_admission(std::max(_download_engine->queue_capacity(), 1u));
}

bool CUDADStorageStream::cancelled(uint64_t tag) const noexcept {
    std::lock_guard lck{_error_mtx};
    for (auto const &rule : _cancel_rules) {
        if ((tag & rule.mask) == rule.value) { return true; }
    }
    return false;
}

void CUDADStorageStream::report_error(DStorageErrorCode code, int64_t native_code,
                                      uint64_t tag, luisa::string message) noexcept {
    DStorageErrorRecord record;
    record.code = code;
    record.failure_count = 1u;
    record.native_error_code = native_code;
    record.cancellation_tag = tag;
    record.message = std::move(message);
    // Snapshot the handler *under* `_error_mtx` and invoke it *after* the lock is
    // released.  `DStorageErrorCallback` is move-only, so the snapshot is a
    // `shared_ptr` copy: a concurrent `set_error_callback()` may replace the slot,
    // but the callback object this thread is about to run stays alive.
    luisa::shared_ptr<luisa::compute::DStorageErrorCallback> callback;
    {
        std::lock_guard lck{_error_mtx};
        if (_last_record.code == DStorageErrorCode::Ok) {
            // The first failure is what `poll_last_error()` reports; later ones only
            // accumulate the count.
            _last_record = record;
        } else {
            _last_record.failure_count += 1u;
        }
        callback = _error_callback;
    }
    if (callback != nullptr && *callback) {
        // Never under `_error_mtx`: a handler that calls `poll_last_error()`,
        // `set_error_callback()` or `cancel_requests()` would otherwise deadlock on
        // the non-recursive mutex.  A staged download reports from its *download
        // worker*, so that deadlock would wedge every later retirement of this
        // stream (credits, `await_download_capacity()`, `wait_all()`, teardown).
        // The handler still must not synchronize this stream (public contract) and
        // has to be thread-safe, because the submitting thread and the download
        // worker may both report.
        (*callback)(record);
    }
}

void CUDADStorageState::set_stream_error_callback(
    uint64_t stream_handle, DStorageErrorCallback callback) noexcept {
    auto *stream = reinterpret_cast<CUDADStorageStream *>(stream_handle);
    if (stream != nullptr) { stream->set_error_callback(std::move(callback)); }
}

DStorageErrorRecord CUDADStorageState::poll_stream_last_error(uint64_t stream_handle) noexcept {
    auto *stream = reinterpret_cast<CUDADStorageStream *>(stream_handle);
    return stream == nullptr ? DStorageErrorRecord{} : stream->poll_last_error();
}

void CUDADStorageState::cancel_stream_requests(uint64_t stream_handle,
                                             uint64_t mask, uint64_t value) noexcept {
    auto *stream = reinterpret_cast<CUDADStorageStream *>(stream_handle);
    if (stream != nullptr) { stream->cancel_requests(mask, value); }
}

DStorageQueueStatus CUDADStorageState::query_stream_queue_status(uint64_t stream_handle) const noexcept {
    auto *stream = reinterpret_cast<CUDADStorageStream *>(stream_handle);
    return stream == nullptr ? DStorageQueueStatus{} : stream->query_status();
}

DStorageStreamInfo CUDADStorageState::query_stream_info_handle(uint64_t stream_handle) const noexcept {
    DStorageStreamInfo info{};
    auto *stream = reinterpret_cast<CUDADStorageStream *>(stream_handle);
    if (stream == nullptr) { return info; }
    info.type = stream->type();
    if (auto *engine = stream->download_engine(); engine != nullptr) {
        info.effective_download_staging_buffer_size = engine->budget_bytes();
        info.effective_download_chunk_size = engine->chunk_size();
        info.effective_download_ring_slots = engine->slot_count();
        info.effective_download_queue_capacity = engine->queue_capacity();
        // The worker count this stream actually runs: exactly one staged writer per
        // download stream.  The download direction does **not** honour
        // `DStorageConfig::io_threads` (only the upload ring does), so this is the
        // documented unmet worker-count gate and not a configured value - see the
        // `CUDADStorageDownloadEngine` class comment.
        info.effective_io_threads = engine->io_threads();
        // ---- performance-phase diagnostics -------------------------------
        // This stream maintains real counters, so it says so, and the snapshot is
        // a relaxed read of atomics that neither blocks nor reorders the pipeline.
        info.counters_reported = true;
        info.schedule = engine->schedule();
        // Completion is observed through `CUevent`s recorded on the stream.  Those
        // events are created with `CU_EVENT_DISABLE_TIMING`, so no GPU duration is
        // claimed: the source is `Event` and `timestamp_valid_bits` stays 0.  The
        // engine never reports `GpuTimestamp`.
        info.timestamp_source = DStorageTimestampSource::Event;
        info.timestamp_valid_bits = 0u;
        engine->counters().snapshot(info.counters);
        // `counters_reported` alone cannot separate a measured zero from an
        // unimplemented counter, so the engine publishes the per-field mask of the
        // counters it really maintains (see `counter_validity_mask()`).  A gate
        // must test the bit of every field it interprets.
        info.counter_validity_mask = CUDADStorageDownloadEngine::counter_validity_mask();
    }
    if (auto *engine = stream->upload_engine(); engine != nullptr) {
        // The upload ring reports its own geometry through the *upload* fields:
        // `effective_staging_buffer_size` is the bytes of pinned staging this
        // stream actually allocated, and the worker count is the reader pool.  The
        // download fields above are never repurposed for it.
        //
        // The ring is created lazily for `Auto`, so a stream that has not
        // served a positional read yet reports `0` bytes and `0` readers (the
        // documented "nothing allocated" value) instead of a geometry it does not
        // occupy; a forced `HostStaged` stream always has it and reports the actual
        // values.  `arena_bytes()`/`reader_count()` answer exactly that way.
        info.effective_staging_buffer_size = engine->arena_bytes();
        info.effective_io_threads = engine->reader_count();
    }
    // An *upload* stream keeps `counters_reported == false` and
    // `schedule == NotReported`: this phase instruments the download pipeline only,
    // and a set of zeros would look like measurement instead of "not reported".
    // Its `timestamp_source` therefore also stays `NotReported` - it has no
    // download completion event to observe.
    //
    // No native (cuFile) stream registration exists in this build, and the two
    // directions are reported independently instead of being inferred from one
    // another.  This is also the *only* proof of a native route: the staged engine
    // publishes the real D2H byte count for every route it serves (including the
    // slot-less direct copy into registered pinned memory), so a CSV or gate must
    // never read `d2h_bytes == 0` (or `host_memcpy_bytes == 0`) as "native" - it
    // must test `native_download_stream_registered` and the capability flags.
    info.native_upload_stream_registered = false;
    info.native_download_stream_registered = false;
    return info;
}

DStorageFileInfo CUDADStorageState::query_file_info_handle(uint64_t file_handle) const noexcept {
    DStorageFileInfo info{};
    auto *file = reinterpret_cast<CUDAMappedFile *>(file_handle);
    if (file == nullptr) { return info; }
    info.access = file->access();
    // A mapped read-only file is served by the backend-selected (mmap/registration)
    // upload route, i.e. `Auto`; a positional handle (streaming read, or any
    // writable open) is served by the bounded positional-reader/H2D ring, i.e. the
    // host-staged route.  This is the route of the *file object*: a stream that
    // forces `DStorageUploadFileIOMode::HostStaged` moves even a mapped file onto
    // the ring, and that is reported on the stream (`query_stream_info()`), not by
    // relabeling the shared file handle for every other stream that still uses its
    // mapping.  `Auto` is the public "the backend selected its own route" mode and
    // deliberately does not claim a concrete native/mmap implementation.
    info.selected_upload_mode = file->has_mapping() ? DStorageUploadFileIOMode::Auto : DStorageUploadFileIOMode::HostStaged;
    // Downloads always go through the staged D2H + positional OS writer here.
    // A read-only handle cannot be a write destination at all, but it also never
    // claims a native/direct download route.
    info.selected_download_mode = file->writable()
                                      ? DStorageFileIOMode::HostStaged
                                      : DStorageFileIOMode::Auto;
    // Growth state of the shared file control block: reporting 0 here (the struct
    // default) would tell a caller that a grown output is empty.
    file->growth_snapshot(info.committed_logical_size, info.reserved_size,
                          info.growth_failed);
    info.hardware_direct_upload = false;
    info.hardware_direct_download = false;
    // Exact-size creation resizes the file; it does not prove a physical
    // preallocation (allocation-info/zero-fill), so this stays false.
    info.physical_preallocation_completed = false;
    // Without a native direct writer there is no mapping/direct-writer
    // coherence conflict to avoid.
    info.route_limited_by_mapping_coherence = false;
    info.upload_file_offset_alignment = 1u;
    info.download_file_offset_alignment = 1u;
    info.download_file_size_alignment = 1u;
    return info;
}

// ---------------------------------------------------------------------------
// Bounded positional-reader / pinned-H2D upload ring (§8 of plan 03)
// ---------------------------------------------------------------------------
// The engine is declared in `cuda_dstorage_upload_engine.h` and implemented
// here instead of in its own translation unit: adding one file to this target
// changes the unity-build grouping, which exposes a pre-existing
// `luisa::compute::cuda::detail` collision between cuda_texture.cpp and
// native_shader_ext.cpp (unrelated to this engine, reported for follow-up).
// The same reason folded the native `cuFile` surface into this file.

namespace {

/// Geometry bounds of the upload ring.  `DStorageStreamOption::staging_buffer_size`
/// and `DStorageConfig::io_threads` are caller input, so every derived value is
/// bounded before it sizes an allocation or a thread: a hostile (or merely
/// nonsensical) request must not wrap a multiplication, allocate more than the
/// budget or spawn an unbounded worker pool.
constexpr auto kUploadRingDefaultBudget = DStorageStreamOption::default_staging_buffer_size;
constexpr auto kUploadRingGranularity = size_t{4096u};
constexpr auto kUploadRingMaxBudget = size_t{1u} << 30u;///< 1 GiB of pinned staging
constexpr auto kUploadRingMaxChunk = size_t{16u} * 1024u * 1024u;
constexpr auto kUploadRingMaxSlots = uint32_t{8u};
constexpr auto kUploadRingMaxReaders = uint32_t{4u};

/// Align `value` down to the ring granularity (never up: the caller's budget is an
/// upper bound).
[[nodiscard]] constexpr size_t align_down_to_ring_granularity(size_t value) noexcept {
    return value - value % kUploadRingGranularity;
}

/// Compact the consumed head prefix of a bounded FIFO queue.
///
/// Both upload-ring queues are FIFO backlogs whose *live* length is bounded by the
/// ring (`<= slot_count` entries: one queued read / one in-flight copy per slot),
/// but the vectors used to be compacted only when the head caught up with the end,
/// i.e. only when the queue emptied completely.  A producer that stays one entry
/// ahead - exactly what the prefetch pipeline does - therefore grew the vector
/// forever while the live set stayed constant.  Compacting at `head >= bound` keeps
/// the vector at `O(bound)` and costs one bounded move per `bound` pops.
///
/// It is only ever called with the engine mutex held, and it moves entries, so no
/// caller may keep a reference or an iterator into `queue` across it; every caller
/// pops the value it needs *before* compacting.
template<typename T>
void compact_consumed_prefix(luisa::vector<T> &queue, size_t &head, size_t bound) noexcept {
    if (head >= queue.size()) {
        // Empty: drop the tail too, so a burst cannot keep a large vector alive.
        queue.clear();
        head = 0u;
    } else if (head != 0u && head >= bound) {
        queue.erase(queue.begin(), queue.begin() + head);
        head = 0u;
    }
}

}// namespace

CUDADStorageUploadEngine::CUDADStorageUploadEngine(
    CUDADStorageStream *stream, const DStorageStreamOption &option,
    uint32_t io_threads) noexcept
    : _stream{stream} {

    // Geometry only: nothing is pinned and no thread starts here, so an `Auto`
    // stream that never serves a positional (streaming) read keeps its
    // historical footprint.  `ensure_ring()` allocates on first use.
    //
    // `staging_buffer_size == 0` means "the backend default".  An explicit value is
    // an upper bound: a request below one page cannot be split into page-aligned
    // ring slots, so it is rejected here instead of being rounded up to a ring that
    // pins (and reports) more than the caller asked for.
    auto requested_budget = option.staging_buffer_size;
    if (requested_budget != 0u && requested_budget < kUploadRingGranularity) {
        _geometry_error = luisa::format(
            "the requested staging_buffer_size ({} byte(s)) is below the {} byte(s) "
            "upload ring granularity; pass 0 for the backend default or at least one "
            "page",
            requested_budget, kUploadRingGranularity);
        LUISA_WARNING_WITH_LOCATION(
            "CUDA DStorage cannot configure an upload staging ring: {}.",
            _geometry_error);
        return;
    }
    if (requested_budget == 0u) { requested_budget = kUploadRingDefaultBudget; }
    auto budget = align_down_to_ring_granularity(
        std::min(requested_budget, kUploadRingMaxBudget));
    if (budget != requested_budget) {
        LUISA_INFO("CUDA DStorage upload ring budget {} byte(s) clamped to {} "
                   "byte(s) (allowed range [{}, {}]).",
                   requested_budget, budget, kUploadRingGranularity, kUploadRingMaxBudget);
    }
    // One eighth of the budget per chunk keeps a useful number of slots while the
    // chunk stays large enough that the per-copy overhead does not dominate; both
    // factors stay inside the budget so the pinned footprint can never exceed what
    // the caller configured.
    auto chunk = align_down_to_ring_granularity(
        std::min(std::max(budget / 8u, kUploadRingGranularity), kUploadRingMaxChunk));
    auto slots = static_cast<uint32_t>(
        std::min<size_t>(std::max<size_t>(budget / chunk, 1u), kUploadRingMaxSlots));
    // The final chunk is `budget / slots` so that `chunk * slots <= budget`, and it
    // is clamped to the maximum chunk size *again*: `budget / slots` alone can
    // exceed it (a 1 GiB budget with eight slots would copy 128 MiB per H2D).
    chunk = std::min(align_down_to_ring_granularity(budget / slots), kUploadRingMaxChunk);
    if (chunk < kUploadRingGranularity) {
        // Defensive: a budget that cannot be split into page-sized slots becomes
        // one slot of the whole budget.  It is still a bounded ring (never a
        // pageable fallback), only without prefetch.
        chunk = budget;
        slots = 1u;
    }
    // A single-slot ring cannot prefetch, but it is still correct: `acquire()`
    // retires the in-flight copy before handing the slot out again.
    auto max_readers = std::min(kUploadRingMaxReaders, std::max(slots - 1u, 1u));
    uint32_t default_readers = 1u;
    if (slots > 1u && max_readers >= 2u) {
        auto hw = std::thread::hardware_concurrency();
        if (hw == 0u) { hw = 4u; }
        default_readers = std::clamp<uint32_t>(hw / 2u, 2u, max_readers);
    }
    auto readers = io_threads != 0u ? io_threads : default_readers;
    readers = std::clamp(readers, 1u, max_readers);
    _budget = budget;
    _chunk = chunk;
    _slot_count = slots;
    _reader_count = readers;
    _prefetch_depth = slots > 1u ? std::min(slots - 1u, readers) : 0u;
    // Both factors are bounded above, so the product cannot wrap, and the final
    // chunk is bounded by `budget / slots`, so it can never exceed the budget.
    _arena_size = chunk * slots;
    LUISA_VERBOSE("CUDA DStorage upload ring configured: {} slot(s) x {} byte(s) "
                  "({} byte(s) of pinned memory, budget {}), {} reader(s), "
                  "prefetch depth {}; the ring itself is created on first use.",
                  _slot_count, _chunk, _arena_size, _budget, _reader_count,
                  _prefetch_depth);
}

CUDADStorageUploadEngine::~CUDADStorageUploadEngine() noexcept {
    // Serialize against a lazy creation: the encoder is single-threaded, so this
    // only closes the teardown race.
    std::scoped_lock init_lock{_init_mutex};
    // 1. Stop the readers.  A worker inside a positional read finishes that read
    //    before it exits, so no thread can still write into the arena afterwards.
    {
        std::scoped_lock lock{_mutex};
        _stopping = true;
    }
    _job_cv.notify_all();
    for (auto &reader : _readers) {
        if (reader.joinable()) { reader.join(); }
    }
    _readers.clear();
    // 2. The arena may only be released once no device copy still reads it.
    drain();
    // 3. Release the ring.  Abandoned reads (there can be none in normal
    //    operation) leave their slot `queued`; the whole ring is destroyed here.
    release_partial_ring();
    _has_ring.store(false, std::memory_order_release);
}

void CUDADStorageUploadEngine::release_partial_ring() noexcept {
    for (auto &slot : _slots) {
        if (slot.event != nullptr) {
            cuEventDestroy(slot.event);
            slot.event = nullptr;
        }
    }
    _slots.clear();
    if (_arena_host != nullptr) {
        cuMemFreeHost(_arena_host);
        _arena_host = nullptr;
    }
    _jobs.clear();
    _jobs_head = 0u;
    _in_flight.clear();
    _in_flight_head = 0u;
    _free_credits.store(0u, std::memory_order_relaxed);
}

bool CUDADStorageUploadEngine::fail_ring(luisa::string_view what) noexcept {
    _ring_error = luisa::string{what};
    release_partial_ring();
    LUISA_WARNING_WITH_LOCATION("CUDA DirectStorage could not create the upload "
                                "staging ring: {}.",
                                _ring_error);
    return false;
}

bool CUDADStorageUploadEngine::fail_ring(luisa::string_view what,
                                         CUresult result) noexcept {
    const char *error_name = nullptr;
    cuGetErrorName(result, &error_name);
    return fail_ring(luisa::format("{} ({})", what,
                                   error_name == nullptr ? "unknown error" : error_name));
}

bool CUDADStorageUploadEngine::ensure_ring() noexcept {
    if (_has_ring.load(std::memory_order_acquire)) { return true; }
    std::scoped_lock init_lock{_init_mutex};
    if (_has_ring.load(std::memory_order_relaxed)) { return true; }
    if (!geometry_valid() || !_ring_error.empty()) {
        // Nothing to attempt: the geometry was rejected at construction (already
        // logged) or a previous attempt failed, and its reason is what every later
        // request has to report.
        return false;
    }
    // The pinned arena is the only upload allocation of this stream, and it is
    // bounded by the configured budget (`chunk * slot_count <= budget`).
    if (auto result = cuMemHostAlloc(&_arena_host, _arena_size, CU_MEMHOSTALLOC_DEVICEMAP);
        result != CUDA_SUCCESS) {
        _arena_host = nullptr;
        return fail_ring(luisa::format("cuMemHostAlloc of {} byte(s) of pinned staging "
                                       "memory failed",
                                       _arena_size),
                         result);
    }
    _slots.resize(_slot_count);
    for (auto i = 0u; i < _slot_count; ++i) {
        auto &slot = _slots[i];
        slot.host = static_cast<std::byte *>(_arena_host) + i * _chunk;
        if (auto result = cuMemHostGetDevicePointer(&slot.device, slot.host, 0u);
            result != CUDA_SUCCESS) {
            return fail_ring(luisa::format("slot {} could not be mapped into the "
                                           "device address space",
                                           i),
                             result);
        }
        if (auto result = cuEventCreate(&slot.event, CU_EVENT_DISABLE_TIMING);
            result != CUDA_SUCCESS) {
            return fail_ring("a slot event could not be created", result);
        }
    }
    // Both lists hold at most one live entry per slot and their consumed prefixes
    // are compacted, so `2 * slot_count` bounds their size: the reserved capacity is
    // never outgrown.
    _jobs.reserve(static_cast<size_t>(_slot_count) * 2u);
    _in_flight.reserve(static_cast<size_t>(_slot_count) * 2u);
    _free_credits.store(_slot_count, std::memory_order_relaxed);
    _readers.reserve(_reader_count);
    for (auto i = 0u; i < _reader_count; ++i) {
        // The backend is built without exceptions, so a thread that cannot be
        // started terminates exactly like every other allocation failure here.
        _readers.emplace_back([this] { reader_loop(); });
    }
    // Publish last: every slot and every reader is ready, so a reader can never
    // observe a half-built ring and a request can never see a partial arena.
    _has_ring.store(true, std::memory_order_release);
    LUISA_VERBOSE("CUDA DStorage upload ring created: {} slot(s) x {} byte(s) "
                  "({} byte(s) of pinned memory, budget {}), {} reader(s), "
                  "prefetch depth {}.",
                  _slot_count, _chunk, _arena_size, _budget, _reader_count,
                  _prefetch_depth);
    return true;
}

void CUDADStorageUploadEngine::reader_loop() noexcept {
    std::unique_lock lock{_mutex};
    for (;;) {
        _job_cv.wait(lock, [this] noexcept {
            return _stopping || _jobs_head < _jobs.size();
        });
        if (_jobs_head >= _jobs.size()) {
            if (_stopping) { return; }
            continue;
        }
        auto index = _jobs[_jobs_head++];
        // Consumed entries are dropped in bounded batches (and the whole tail once
        // the queue is empty), so the job list stays `O(slot_count)` even when a
        // producer keeps it permanently non-empty.
        compact_consumed_prefix(_jobs, _jobs_head, _slot_count);
        auto &slot = _slots[index];
        slot.state = Slot::State::reading;
        auto *file = slot.file;
        auto offset = slot.offset;
        auto bytes = slot.bytes;
        lock.unlock();
        // Positional read: no CUDA API here, so a worker never needs the context.
        auto ok = file != nullptr && file->read(offset, bytes, slot.host);
        lock.lock();
        slot.io_ok = ok;
        slot.state = Slot::State::ready;
        _slot_cv.notify_all();
    }
}

void CUDADStorageUploadEngine::retire(size_t index) noexcept {
    LUISA_ASSERT(index < _slots.size(),
                 "DStorage upload ring retire of an out-of-range slot.");
    if (auto result = cuEventSynchronize(_slots[index].event); result != CUDA_SUCCESS) {
        report_device_failure(result, "copy");
    }
    {
        std::scoped_lock lock{_mutex};
        auto &slot = _slots[index];
        slot.state = Slot::State::free;
        slot.file = nullptr;
        slot.io_ok = false;
        _free_credits.fetch_add(1u, std::memory_order_release);
    }
    _slot_cv.notify_all();
}

void CUDADStorageUploadEngine::report_read_failure(
    uint64_t offset, size_t bytes, uint64_t cancellation_tag) noexcept {
    auto message = luisa::format(
        "Failed to read {} byte(s) at offset {} from a direct-storage file source.",
        bytes, offset);
    if (_stream != nullptr && _stream->has_error_handler()) {
        _stream->report_error(DStorageErrorCode::IoError, 0, cancellation_tag,
                              std::move(message));
        return;
    }
    LUISA_ERROR_WITH_LOCATION("{}", message);
}

void CUDADStorageUploadEngine::report_device_failure(
    CUresult result, luisa::string_view what) noexcept {
    const char *error_name = nullptr;
    cuGetErrorName(result, &error_name);
    auto message = luisa::format("CUDA upload ring {} failed ({}).", what,
                                 error_name == nullptr ? "unknown error" : error_name);
    if (_stream != nullptr && _stream->has_error_handler()) {
        _stream->report_error(DStorageErrorCode::DeviceError,
                              static_cast<int64_t>(result), 0u, std::move(message));
        return;
    }
    LUISA_ERROR_WITH_LOCATION("{}", message);
}

CUDADStorageUploadEngine::Lease CUDADStorageUploadEngine::acquire() noexcept {
    for (;;) {
        auto retire_index = std::numeric_limits<size_t>::max();
        {
            std::scoped_lock lock{_mutex};
            for (auto i = 0u; i < _slots.size(); ++i) {
                auto &slot = _slots[i];
                if (slot.state != Slot::State::free) { continue; }
                slot.state = Slot::State::leased;
                slot.file = nullptr;
                slot.io_ok = false;
                _free_credits.fetch_sub(1u, std::memory_order_release);
                return Lease{i, slot.host, slot.device, _chunk};
            }
            if (_in_flight_head < _in_flight.size()) {
                // Close the oldest copy outside the lock: it is the weakest wait
                // that can free a slot, and it never synchronizes the stream.
                retire_index = _in_flight[_in_flight_head++];
                compact_consumed_prefix(_in_flight, _in_flight_head, _slot_count);
            }
        }
        if (retire_index == std::numeric_limits<size_t>::max()) {
            LUISA_ERROR_WITH_LOCATION(
                "DStorage upload ring has no free slot and no in-flight copy: the "
                "encoder holds all {} slot(s).",
                _slot_count);
            return {};
        }
        retire(retire_index);
    }
}

void CUDADStorageUploadEngine::post_read(
    const Lease &lease, CUDAMappedFile *file, uint64_t offset, size_t bytes) noexcept {
    LUISA_ASSERT(lease.index < _slots.size() && bytes <= _chunk,
                 "A DStorage upload read of {} byte(s) does not fit the {} byte(s) "
                 "ring slot.",
                 bytes, _chunk);
    {
        std::scoped_lock lock{_mutex};
        auto &slot = _slots[lease.index];
        LUISA_ASSERT(slot.state == Slot::State::leased,
                     "DStorage upload read must be posted on an acquired slot.");
        slot.file = file;
        slot.offset = offset;
        slot.bytes = bytes;
        slot.io_ok = false;
        slot.state = Slot::State::queued;
        _jobs.emplace_back(lease.index);
    }
    _job_cv.notify_one();
}

bool CUDADStorageUploadEngine::wait_ready(const Lease &lease) noexcept {
    if (lease.index >= _slots.size()) { return false; }
    std::unique_lock lock{_mutex};
    _slot_cv.wait(lock, [this, &lease] noexcept {
        auto state = _slots[lease.index].state;
        return state == Slot::State::ready || state == Slot::State::free;
    });
    auto &slot = _slots[lease.index];
    if (slot.state != Slot::State::ready) { return false; }
    if (!slot.io_ok) {
        // A failed read publishes nothing: return the slot to the ring so the
        // remaining chunks of the request are not blocked by it.
        slot.state = Slot::State::free;
        slot.file = nullptr;
        _free_credits.fetch_add(1u, std::memory_order_release);
        lock.unlock();
        _slot_cv.notify_all();
        return false;
    }
    return true;
}

void CUDADStorageUploadEngine::cancel(const Lease &lease) noexcept {
    if (lease.index >= _slots.size()) { return; }
    std::unique_lock lock{_mutex};
    auto &slot = _slots[lease.index];
    switch (slot.state) {
        case Slot::State::free:
        case Slot::State::in_flight:
            // Owned by the ring (or already returned): nothing to do.
            return;
        case Slot::State::queued:
        case Slot::State::reading:
            // A worker is writing into the slot: wait for it before the slot can
            // serve another read, but never wait for the device here.
            _slot_cv.wait(lock, [&slot] noexcept {
                return slot.state == Slot::State::ready;
            });
            break;
        case Slot::State::leased:
        case Slot::State::ready:
            break;
    }
    slot.state = Slot::State::free;
    slot.file = nullptr;
    slot.io_ok = false;
    _free_credits.fetch_add(1u, std::memory_order_release);
    lock.unlock();
    _slot_cv.notify_all();
}

void CUDADStorageUploadEngine::enqueue_copy(
    const Lease &lease, CUdeviceptr dst, size_t bytes, CUstream stream) noexcept {
    LUISA_ASSERT(lease.index < _slots.size() && bytes <= _chunk,
                 "A DStorage upload copy of {} byte(s) does not fit the {} byte(s) "
                 "ring slot.",
                 bytes, _chunk);
    auto &slot = _slots[lease.index];
    LUISA_ASSERT(slot.state == Slot::State::ready,
                 "DStorage upload copy must run on a slot whose read completed.");
    LUISA_CHECK_CUDA(cuMemcpyHtoDAsync(dst, slot.host, bytes, stream));
    // The event is recorded after the copy, so it is the two-stage retirement:
    // host read done (state changed to `ready` before this call) *and* device read
    // done (event completion) before the slot may be written again.
    LUISA_CHECK_CUDA(cuEventRecord(slot.event, stream));
    {
        std::scoped_lock lock{_mutex};
        slot.state = Slot::State::in_flight;
        _in_flight.emplace_back(lease.index);
    }
}

bool CUDADStorageUploadEngine::read_into_device(
    CUDAMappedFile *file, uint64_t offset, size_t bytes, CUdeviceptr dst,
    CUstream stream, uint64_t cancellation_tag) noexcept {
    if (bytes == 0u) { return true; }
    LUISA_ASSERT(file != nullptr && dst != 0u && _chunk != 0u && has_ring(),
                 "A DStorage upload read needs a file source, a device "
                 "destination and a created chunk-sized ring.");
    constexpr auto kMaxWindow = static_cast<size_t>(kUploadRingMaxSlots);
    Lease window[kMaxWindow];
    auto window_head = size_t{0u};
    auto window_size = size_t{0u};
    auto chunk_count = (bytes + _chunk - 1u) / _chunk;
    // At most one chunk per ring slot is ever held here, so `kMaxWindow` is a hard
    // bound (never an overflow) and the container never grows.
    auto window_limit = std::min(chunk_count,
                                 static_cast<size_t>(_prefetch_depth) + 1u);
    LUISA_ASSERT(window_limit <= kMaxWindow,
                 "DStorage upload ring window of {} chunk(s) exceeds its {} slots.",
                 window_limit, kMaxWindow);
    auto post = [&](size_t index) noexcept {
        auto begin = index * _chunk;
        auto size = std::min(_chunk, bytes - begin);
        auto lease = acquire();
        if (!lease.valid()) { return false; }
        post_read(lease, file, offset + begin, size);
        window[(window_head + window_size) % kMaxWindow] = lease;
        ++window_size;
        return true;
    };
    auto ok = true;
    auto posted = size_t{0u};
    auto consumed = size_t{0u};
    while (posted < window_limit) {
        if (!post(posted)) {
            ok = false;
            break;
        }
        ++posted;
    }
    while (ok && consumed < chunk_count) {
        // Prefetch before waiting: the positional read of chunk N + 1 runs on a
        // reader worker while the H2D copy of chunk N is being encoded, which is
        // the whole point of the ring.  The window is a hard bound: with a
        // single-slot ring (`window_limit == 1`) the refill therefore happens after
        // the copy of the previous chunk was enqueued, and `acquire()` retires that
        // in-flight copy before it hands the slot out again.
        if (posted < chunk_count && window_size < window_limit) {
            if (!post(posted)) {
                ok = false;
                break;
            }
            ++posted;
        }
        auto lease = window[window_head];
        window_head = (window_head + 1u) % kMaxWindow;
        --window_size;
        auto begin = consumed * _chunk;
        auto size = std::min(_chunk, bytes - begin);
        if (!wait_ready(lease)) {
            report_read_failure(offset + begin, size, cancellation_tag);
            ok = false;
            break;
        }
        enqueue_copy(lease, dst + begin, size, stream);
        ++consumed;
    }
    // Release whatever was prefetched but never copied, so the ring is not left
    // with slots that nobody owns.
    while (window_size != 0u) {
        auto lease = window[window_head];
        window_head = (window_head + 1u) % kMaxWindow;
        --window_size;
        cancel(lease);
    }
    return ok;
}

void CUDADStorageUploadEngine::drain() noexcept {
    for (;;) {
        auto index = std::numeric_limits<size_t>::max();
        {
            std::scoped_lock lock{_mutex};
            if (_in_flight_head >= _in_flight.size()) {
                _in_flight.clear();
                _in_flight_head = 0u;
                return;
            }
            index = _in_flight[_in_flight_head++];
            compact_consumed_prefix(_in_flight, _in_flight_head, _slot_count);
        }
        retire(index);
    }
}

namespace cufile {

// ---------------------------------------------------------------------------
// No native engine in this build.
// ---------------------------------------------------------------------------
//
// The Windows CUDA toolkit installed for this tree does not ship `cufile.h`
// (checked: `<CUDA>/include/cufile.h`, and no `cufile{64,}.dll` in
// `System32`), and the plan forbids inventing the ABI from the (explicitly
// inconsistent) documentation: `cuFileReadAsync` is displayed with pointer
// offsets while the neighbouring `cuFileWriteAsync` declaration omits the `*`
// although its parameter descriptions call them pointers.  Writing either
// signature by hand would be a guessed ABI.
//
// So the whole native surface below is a fail-closed stub: it answers
// `available() == false` with a stable reason, and every entry point that would
// touch the driver reports that it could not do so.  The consequences are the
// documented ones:
//
//   * `DStorageCapabilities::supports_native_file_upload` and
//     `supports_native_file_download` stay false, so the generic
//     `dstorage_stream_option_error(option, capabilities)` guard rejects a
//     forced `Native` mode before backend work.
//   * `Auto` selects the staged engine (D2H readback + positional OS writes for
//     downloads, the existing mmap/positional reads for uploads).
//   * No code path claims hardware-direct I/O, a registered native stream or a
//     native buffer registration.
//
// What remains for a machine with the SDK header and a GDS-capable driver is
// listed in `dstorage_download_plan/03_cuda_backend.md`: load the library and
// the read/write/stream/batch symbols, apply `DStorageNativeIOConfig` before
// `cuFileDriverOpen`, negotiate `CU_FILE_STREAMS_SUPPORTED` /
// filesystem / compatibility / direct-I/O per direction, register the stream and
// the file handle, and drive `cuFileReadAsync`/`cuFileWriteAsync` from the
// stable `NativeParamBlock` above with a per-operation result check.

namespace {

[[nodiscard]] luisa::string_view unavailable_reason_impl() noexcept {
#if LUISA_CUDA_DSTORAGE_HAS_CUFILE
    return "native cuFile I/O is not implemented in this build: the SDK header "
           "is present, but the stream/parameter-block execution path of plan 03 "
           "is not landed, so no native route is claimed.";
#else
    return "the cuFile SDK header (<cufile.h>) is not available to this build, so "
           "the native (GPUDirect Storage) route is compiled out; downloads use "
           "the staged D2H + OS-I/O ring, and uploads use the file mapping for a "
           "mapped file and the bounded positional-reader/H2D ring otherwise.";
#endif
}

}// namespace

bool available() noexcept {
    return false;
}

luisa::string_view unavailable_reason() noexcept {
    return unavailable_reason_impl();
}

bool apply_config(const NativeConfig &config, luisa::string &error) noexcept {
    auto requested = config.max_direct_io_size_kb != 0u ||
                     config.max_pinned_memory_size_kb != 0u ||
                     config.poll_mode != DStorageNativePollMode::Default ||
                     config.poll_threshold_size_kb != 0u;
    error = unavailable_reason();
    if (requested) {
        error = luisa::format("DStorageNativeIOConfig was supplied but cannot be "
                              "applied: {}",
                              error);
    } else {
        error = luisa::format("no native DStorage engine: {}", error);
    }
    return false;
}

NativeCapabilities negotiate(luisa::string_view path,
                             bool for_read, bool for_write) noexcept {
    (void)path;
    (void)for_read;
    (void)for_write;
    // Every field keeps its conservative "nothing is proven" value.
    return NativeCapabilities{};
}

bool register_stream(void *cu_stream, luisa::string &error) noexcept {
    (void)cu_stream;
    error = unavailable_reason();
    return false;
}

void unregister_stream(void *cu_stream) noexcept {
    (void)cu_stream;
}

bool register_buffer(void *device_ptr, size_t size_bytes, luisa::string &error) noexcept {
    (void)device_ptr;
    (void)size_bytes;
    error = unavailable_reason();
    return false;
}

void unregister_buffer(void *device_ptr) noexcept {
    (void)device_ptr;
}

}// namespace cufile

}// namespace luisa::compute::cuda

namespace luisa::compute::cuda {

// ---------------------------------------------------------------------------
// Device entry points
//
// The native state lives in one device-owned object (created on first use and
// destroyed with the device, before the CUDA context); these methods are pure
// forwarding, so the encoder/stream code above is unchanged by the migration.
// ---------------------------------------------------------------------------

CUDADStorageState *CUDADevice::dstorage_state() noexcept {
    std::scoped_lock lock{_ext_mutex};
    if (!_dstorage) {
        _dstorage = luisa::make_unique<CUDADStorageState>(this);
    }
    return _dstorage.get();
}

DStorageCapabilities CUDADevice::query_dstorage_capabilities() const noexcept {
    return const_cast<CUDADevice *>(this)->dstorage_state()->query_capabilities();
}

bool CUDADevice::configure_dstorage(const DStorageConfig &config) noexcept {
    return dstorage_state()->configure(config);
}

ResourceCreationInfo CUDADevice::create_dstorage_stream(const DStorageStreamOption &option) noexcept {
    return dstorage_state()->create_stream_handle(option);
}

void CUDADevice::destroy_dstorage_stream(uint64_t stream_handle) noexcept {
    destroy_stream(stream_handle);
}

void CUDADevice::synchronize_dstorage_stream(uint64_t stream_handle) noexcept {
    synchronize_stream(stream_handle);
}

void CUDADevice::dispatch_dstorage(uint64_t stream_handle, DStorageCommandList &&list) noexcept {
    // Direct dispatch still executes CUDA driver calls. Keep the same context guard
    // as ordinary dispatch, including on a dedicated or foreign-context thread.
    with_handle([&] {
        auto *stream = static_cast<CUDAStream *>(
            reinterpret_cast<void *>(stream_handle));
        LUISA_ASSERT(stream != nullptr && stream->is_dstorage_stream(),
                     "dispatch_dstorage(0x{:x}): not a CUDA direct-storage stream.",
                     stream_handle);
        static_cast<CUDADStorageStream *>(stream)->dispatch_dstorage(std::move(list));
    });
}

void CUDADevice::set_dstorage_stream_log_callback(
    uint64_t stream_handle, const StreamLogCallback &callback) noexcept {
    set_stream_log_callback(stream_handle, callback);
}

DStorageFileCreationInfo CUDADevice::open_dstorage_file(
    luisa::string_view path, const DStorageFileOpenOption &option) noexcept {
    return dstorage_state()->open_file_handle(path, option);
}

DStorageFileCreationInfo CUDADevice::create_dstorage_file(
    luisa::string_view path, size_t initial_size_bytes,
    const DStorageFileCreateOption &option) noexcept {
    return dstorage_state()->create_file_handle(path, initial_size_bytes, option);
}

void CUDADevice::close_dstorage_file(uint64_t file_handle) noexcept {
    dstorage_state()->close_file_handle(file_handle);
}

DStorageFileInfo CUDADevice::query_dstorage_file_info(uint64_t file_handle) const noexcept {
    return const_cast<CUDADevice *>(this)->dstorage_state()->query_file_info_handle(file_handle);
}

DStoragePinnedMemoryInfo CUDADevice::pin_dstorage_memory(
    void *ptr, size_t size_bytes, DStorageHostMemoryUsage usage) noexcept {
    return dstorage_state()->pin_host_memory(ptr, size_bytes, usage);
}

void CUDADevice::unpin_dstorage_memory(uint64_t handle) noexcept {
    dstorage_state()->unpin_host_memory(handle);
}

DStorageHostMemoryInfo CUDADevice::allocate_dstorage_host_memory(
    size_t size_bytes, const DStorageHostMemoryOption &option) noexcept {
    return dstorage_state()->allocate_host_memory_handle(size_bytes, option);
}

void CUDADevice::free_dstorage_host_memory(uint64_t handle) noexcept {
    dstorage_state()->free_host_memory_handle(handle);
}

void CUDADevice::set_dstorage_stream_error_callback(
    uint64_t stream_handle, DStorageErrorCallback callback) noexcept {
    dstorage_state()->set_stream_error_callback(stream_handle, std::move(callback));
}

DStorageErrorRecord CUDADevice::poll_dstorage_stream_last_error(uint64_t stream_handle) noexcept {
    return dstorage_state()->poll_stream_last_error(stream_handle);
}

void CUDADevice::cancel_dstorage_stream_requests(
    uint64_t stream_handle, uint64_t mask, uint64_t value) noexcept {
    dstorage_state()->cancel_stream_requests(stream_handle, mask, value);
}

DStorageQueueStatus CUDADevice::query_dstorage_stream_queue_status(uint64_t stream_handle) const noexcept {
    return const_cast<CUDADevice *>(this)->dstorage_state()->query_stream_queue_status(stream_handle);
}

DStorageStreamInfo CUDADevice::query_dstorage_stream_info(uint64_t stream_handle) const noexcept {
    return const_cast<CUDADevice *>(this)->dstorage_state()->query_stream_info_handle(stream_handle);
}

void CUDADevice::dstorage_compress(const void *data, size_t size_bytes,
                                   DStorageCompression algorithm,
                                   DStorageCompressionQuality quality,
                                   luisa::vector<std::byte> &result) noexcept {
    dstorage_state()->compress(data, size_bytes, algorithm, quality, result);
}

luisa::unique_ptr<DStorageCompressor> CUDADevice::create_dstorage_compressor(
    DStorageCompression algorithm, DStorageCompressionQuality quality,
    uint32_t threads) noexcept {
    return dstorage_state()->create_compressor(algorithm, quality, threads);
}

ResourceCreationInfo CUDADevice::register_dstorage_buffer(
    uint64_t buffer_handle, size_t size_bytes, DStorageStreamType type) noexcept {
    // This backend has no native (cuFile) buffer registration; the frontend gate
    // (`supports_device_registration == false`) keeps callers away, and a direct
    // call fails closed instead of pretending a registration exists.
    (void)buffer_handle;
    (void)size_bytes;
    (void)type;
    LUISA_NOT_IMPLEMENTED("CUDADevice::register_dstorage_buffer");
    return ResourceCreationInfo::make_invalid();
}

void CUDADevice::unregister_dstorage_buffer(uint64_t registration_handle) noexcept {
    (void)registration_handle;
    LUISA_NOT_IMPLEMENTED("CUDADevice::unregister_dstorage_buffer");
}

}// namespace luisa::compute::cuda
