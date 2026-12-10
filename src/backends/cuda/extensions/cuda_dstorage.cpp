#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <luisa/core/clock.h>
#include <luisa/core/magic_enum.h>
#include <luisa/backends/ext/dstorage_ext.hpp>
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
    // from WC memory are pathologically slow); `DStorageExt` already downgrades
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
/// 32-bit, so long writes are issued in slices.
[[nodiscard]] static bool write_at(HANDLE handle, uint64_t offset,
                                   const void *src, size_t size) noexcept {
    auto *bytes = static_cast<const std::byte *>(src);
    size_t done = 0u;
    while (done < size) {
        auto position = offset + done;
        OVERLAPPED overlapped{};
        overlapped.Offset = static_cast<DWORD>(position & 0xffffffffull);
        overlapped.OffsetHigh = static_cast<DWORD>(position >> 32u);
        auto slice = static_cast<DWORD>(std::min<size_t>(size - done, 0x40000000ull));
        DWORD transferred = 0u;
        if (::WriteFile(handle, bytes + done, slice, &transferred, &overlapped) == FALSE) {
            return false;
        }
        if (transferred == 0u) { return false; }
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
                                   const void *src, size_t size) noexcept {
    auto *bytes = static_cast<const std::byte *>(src);
    size_t done = 0u;
    while (done < size) {
        auto written = ::pwrite(fd, bytes + done, size - done,
                                static_cast<off_t>(offset + done));
        if (written <= 0) { return false; }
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
    auto file_handle = CreateFileW(wide_path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                                   nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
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
        _file_handle = file_handle;
        _size_bytes = static_cast<size_t>(file_size.QuadPart);
        _streaming = true;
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
        _file_handle = reinterpret_cast<void *>(static_cast<uint64_t>(file_handle));
        _size_bytes = static_cast<size_t>(file_stat.st_size);
        _streaming = true;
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
    // A read-only mapping is only ever read by the device (the legacy upload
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
        return;
    }
    LUISA_CHECK_CUDA(cuMemHostGetDevicePointer(&_device_address, _mapped_pointer, 0));
    LUISA_VERBOSE("Mapped file '{}' to host address "
                  "0x{:016x} and device address 0x{:016x}.",
                  luisa::string{path},
                  reinterpret_cast<uint64_t>(_mapped_pointer),
                  _device_address);
}

bool CUDAMappedFile::write(uint64_t offset, size_t size, const void *src) noexcept {
    if (!writable() || _file_handle == nullptr) { return false; }
    if (offset > _size_bytes || size > _size_bytes - offset) { return false; }
    if (size == 0u) { return true; }
    if (src == nullptr) { return false; }
#ifdef LUISA_PLATFORM_WINDOWS
    return cuda_dstorage_detail::write_at(static_cast<HANDLE>(_file_handle),
                                          offset, src, size);
#else
    return cuda_dstorage_detail::write_at(
        static_cast<int>(reinterpret_cast<uint64_t>(_file_handle)), offset, src, size);
#endif
}

bool CUDAMappedFile::zero_range(uint64_t offset, size_t size) noexcept {
    if (size == 0u) { return true; }
    auto page_size = size_t{0u};
    auto *page = cuda_dstorage_detail::zero_page(page_size);
    auto done = size_t{0u};
    while (done < size) {
        auto chunk = std::min(page_size, size - done);
        if (!write(offset + done, chunk, page)) { return false; }
        done += chunk;
    }
    return true;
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

bool CUDAMappedFile::prepare_capacity(size_t frontier_bytes) noexcept {
    std::scoped_lock lock{_growth_mutex};
    if (frontier_bytes <= _prepared_physical_size) { return true; }
    // The plan allows a `growth_quantum_bytes` lookahead, but extending the OS
    // file past the requested frontier would also extend its on-disk EOF (which
    // `SetEndOfFile`/`ftruncate` *do* change immediately).  Uncommitted bytes must
    // not become readable, so this build prepares exactly the requested frontier
    // and keeps the quantum as a reported hint only.
    if (!set_size(frontier_bytes)) {
        LUISA_WARNING_WITH_LOCATION(
            "Failed to prepare {} byte(s) of direct-storage file capacity.",
            frontier_bytes);
        return false;
    }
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

void CUDADStorageExt::compress(const void *data, size_t size_bytes,
                               DStorageExt::Compression algorithm,
                               DStorageExt::CompressionQuality quality,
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
                to_string(algorithm));
    }

    auto ratio = static_cast<double>(result.size()) / static_cast<double>(size_bytes);
    LUISA_VERBOSE("Compressed {}B to {}B (ratio = {}) with {} in {} ms.",
                  size_bytes, result.size(), ratio, to_string(algorithm), clk.toc());
}

ResourceCreationInfo CUDADStorageExt::create_stream_handle(const DStorageStreamOption &option) noexcept {
    // ---- direction and mode guard ----------------------------------------
    // `DStorageExt::create_stream()` already runs the generic
    // capability-aware check; the backend repeats it because validation is
    // optional and a custom command UUID is rejected only at dispatch.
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
    } else if (option.upload_file_io_mode == DStorageUploadFileIOMode::HostStaged) {
        // Forced upload `HostStaged` means "bounded positional-read ring feeding
        // the upload path", which this pass does not implement.  The existing
        // streaming-file fallback is a positional-read route, but it does not
        // honour this stream option's ring geometry/credits, so claiming it here
        // would be a fallback masquerading as the requested mode.
        LUISA_WARNING_WITH_LOCATION(
            "CUDA DirectStorage has no upload HostStaged implementation yet (the "
            "bounded positional-read ring is not landed); the request is "
            "rejected instead of being served by the mmap/streaming route.");
        return ResourceCreationInfo::make_invalid();
    }
    // The CUDA upload path maps files into host memory and registers pinned host
    // memory, so a single stream handles both source types transparently: the
    // `source` option is honored by accepting every value (there is no native
    // per-source queue to split, unlike DirectStorage).
    LUISA_INFO("CUDA DStorage {} stream created with source = {}.",
               dstorage_stream_type_name(option.type),
               to_string(option.source));
    auto p = _device->with_handle([this, &option] {
        // `CUDADStorageStream` is a plain `CUDAStream` (nvCOMP-capable when the
        // backend is built with it) with the Phase-3 error/backlog state on top.
        // `CUDADevice::destroy_stream` deletes it through the virtual
        // `~CUDAStream`, so nothing else has to change.
        return luisa::new_with_allocator<CUDADStorageStream>(_device, option);
    });
    if (p->is_download() &&
        (p->download_engine() == nullptr || !p->download_engine()->valid())) {
        LUISA_WARNING_WITH_LOCATION(
            "CUDA DirectStorage could not create the download staging ring.");
        _device->with_handle([p] { luisa::delete_with_allocator(p); });
        return ResourceCreationInfo::make_invalid();
    }
    ResourceCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(p);
    info.native_handle = p->handle();
    return info;
}

DStorageExt::FileCreationInfo CUDADStorageExt::open_file_handle(luisa::string_view path) noexcept {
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
        return DStorageExt::FileCreationInfo::make_invalid();
    }
    DStorageExt::FileCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(file);
    info.native_handle = file->mapped_pointer();
    info.size_bytes = file->size_bytes();
    // The legacy overload is read-only whatever a backend leaves in the record.
    info.access = DStorageFileAccess::ReadOnly;
    return info;
}

DStorageExt::FileCreationInfo CUDADStorageExt::open_file_handle(
    luisa::string_view path, const DStorageFileOpenOption &option) noexcept {
    // Read-only keeps the legacy mapping/registration route byte-for-byte; a
    // writable open is a positional handle that never maps the file (a
    // `ReadWrite` file must not keep a stale whole-file read view).
    auto file = _device->with_handle([=, device = _device->handle().device()] {
        return luisa::new_with_allocator<CUDAMappedFile>(device, path, option);
    });
    if (!file->is_valid()) {
        LUISA_WARNING_WITH_LOCATION("Failed to open file ({} access): {}",
                                    dstorage_file_access_name(option.access), path);
        luisa::delete_with_allocator(file);
        return DStorageExt::FileCreationInfo::make_invalid();
    }
    if (auto granted = file->access();
        !dstorage_file_access_covers(granted, option.access)) {
        LUISA_WARNING_WITH_LOCATION(
            "CUDA DirectStorage granted {} access for '{}', which does not cover "
            "the requested {}; the handle is closed instead of being mislabeled.",
            dstorage_file_access_name(granted), path,
            dstorage_file_access_name(option.access));
        _device->with_handle([file] { file->release(); });
        return DStorageExt::FileCreationInfo::make_invalid();
    }
    if (file->is_streaming()) {
        LUISA_VERBOSE("CUDA DStorage: '{}' opened positionally ({} access, "
                      "{} byte(s), no whole-file mapping/registration).",
                      path, dstorage_file_access_name(file->access()),
                      file->size_bytes());
    }
    DStorageExt::FileCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(file);
    info.native_handle = file->mapped_pointer();
    info.size_bytes = file->size_bytes();
    info.access = file->access();
    return info;
}

DStorageExt::FileCreationInfo CUDADStorageExt::create_file_handle(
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
        return DStorageExt::FileCreationInfo::make_invalid();
    }
    if (file->size_bytes() != initial_size_bytes) {
        LUISA_WARNING_WITH_LOCATION(
            "Created '{}' reports {} byte(s) instead of the requested {}.",
            path, file->size_bytes(), initial_size_bytes);
        _device->with_handle([file] { file->release(); });
        return DStorageExt::FileCreationInfo::make_invalid();
    }
    // `preallocate` is honoured by the exact-size creation above; a physical
    // preallocation that does not extend the file's logical EOF is not
    // implemented (`physical_preallocation_completed` stays false).
    DStorageExt::FileCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(file);
    info.native_handle = nullptr;// a created output is never mapped
    info.size_bytes = file->size_bytes();
    info.access = file->access();
    return info;
}

bool CUDADStorageExt::configure(const DStorageConfig &config) noexcept {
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

DStorageCapabilities CUDADStorageExt::query_capabilities() const noexcept {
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
    // The bounded positional-read upload ring is not implemented in this pass.
    caps.supports_upload_host_staged_io = false;
    return caps;
}

DStorageExt::HostMemoryInfo CUDADStorageExt::allocate_host_memory_handle(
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

void CUDADStorageExt::free_host_memory_handle(uint64_t handle) noexcept {
    // Give back the *frontend* reference only: every in-flight copy holds one of
    // its own until its stream event fired (see `CUDADStorageSourceRecycler`), so
    // a `DStorageHostMemory` may be destroyed right after the dispatch.  The
    // destructor calls `cuMemFreeHost`, hence the context.
    auto *pinned = reinterpret_cast<CUDAPinnedMemory *>(handle);
    if (pinned != nullptr) {
        _device->with_handle([pinned] { pinned->release(); });
    }
}

void CUDADStorageExt::close_file_handle(uint64_t handle) noexcept {
    // Same deferred contract: the mapping / registration / OS handle are released
    // with the last reference (`cuMemHostUnregister` + `munmap` need the context).
    auto *file = reinterpret_cast<CUDAMappedFile *>(handle);
    if (file != nullptr) {
        _device->with_handle([file] { file->release(); });
    }
}

DStorageExt::PinnedMemoryInfo CUDADStorageExt::pin_host_memory(void *ptr, size_t size_bytes) noexcept {
    auto p = _device->with_handle([=, device = _device->handle().device()] {
        return luisa::new_with_allocator<CUDAPinnedMemory>(device, ptr, size_bytes);
    });
    // As for files: a range whose `cuMemHostRegister` was refused keeps working
    // through the host path, so registration is not part of the validity test.
    if (p->host_pointer() == nullptr) {
        LUISA_WARNING_WITH_LOCATION("Failed to pin host memory.");
        luisa::delete_with_allocator(p);
        return DStorageExt::PinnedMemoryInfo::make_invalid();
    }
    DStorageExt::PinnedMemoryInfo info{};
    info.handle = reinterpret_cast<uint64_t>(p);
    info.native_handle = p->host_pointer();
    info.size_bytes = size_bytes;
    return info;
}

DStorageExt::PinnedMemoryInfo CUDADStorageExt::pin_host_memory(
    void *ptr, size_t size_bytes, DStorageHostMemoryUsage usage) noexcept {
    auto p = _device->with_handle([=, device = _device->handle().device()] {
        return luisa::new_with_allocator<CUDAPinnedMemory>(device, ptr, size_bytes, usage);
    });
    if (p->host_pointer() == nullptr) {
        LUISA_WARNING_WITH_LOCATION("Failed to pin host memory ({} usage).",
                                    dstorage_host_memory_usage_name(usage));
        luisa::delete_with_allocator(p);
        return DStorageExt::PinnedMemoryInfo::make_invalid();
    }
    DStorageExt::PinnedMemoryInfo info{};
    info.handle = reinterpret_cast<uint64_t>(p);
    info.native_handle = p->host_pointer();
    info.size_bytes = size_bytes;
    return info;
}

void CUDADStorageExt::unpin_host_memory(uint64_t handle) noexcept {
    // The driver unregistration is deferred to the last in-flight copy.  The
    // caller still owns the *bytes* of a `pin_memory()` range (see the lifetime
    // note on `DStorageExt`), so it must keep them alive until the transfers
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
    luisa::shared_ptr<CUDADStorageDownloadOperation> _operation;
    std::byte *_destination;
    size_t _size;

public:
    CUDADStorageRawStage(luisa::shared_ptr<CUDADStorageDownloadOperation> operation,
                         void *destination, size_t size) noexcept
        : _operation{std::move(operation)},
          _destination{static_cast<std::byte *>(destination)}, _size{size} {}

    void run(const std::byte *data, size_t bytes) noexcept override {
        // A request that already failed must not publish more of its bytes into
        // the caller's memory (a later chunk cannot repair an earlier failure).
        if (_operation != nullptr && _operation->failed()) { return; }
        auto size = std::min(bytes, _size);
        if (size != 0u && data != nullptr) { std::memcpy(_destination, data, size); }
    }
};

/// File destination: positional write of the slot bytes plus, for a growing or
/// append request, the ordered capacity/zero-fill/commit protocol.
class CUDADStorageFileStage final : public CUDADStorageDownloadStage {

private:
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
    CUDADStorageFileStage(CUDADStorageStream *stream, CUDAMappedFile *file,
                          luisa::shared_ptr<CUDADStorageDownloadOperation> operation,
                          size_t offset, size_t size, bool flush,
                          bool prepare_capacity, bool finalize, bool has_growth,
                          size_t frontier, size_t zero_fill_offset,
                          size_t zero_fill_size,
                          uint64_t growth_sequence) noexcept
        : _stream{stream}, _file{file}, _operation{std::move(operation)},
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
        if (_prepare_capacity && !_file->prepare_capacity(_frontier)) {
            fail("capacity preparation", DStorageErrorCode::IoError, 0);
            return;
        }
        if (bytes != 0u && (data == nullptr || !_file->write(_offset, bytes, data))) {
            fail("write", DStorageErrorCode::IoError, 0);
            return;
        }
        if (!_finalize) { return; }
        // The zero-fill gap of this reservation never overlaps its own data, and
        // it lies above every earlier reservation, so writing it last cannot
        // erase data an earlier operation owns.
        if (_zero_fill_size != 0u && !_file->zero_range(_zero_fill_offset, _zero_fill_size)) {
            fail("zero-fill", DStorageErrorCode::IoError, 0);
            return;
        }
        if (_flush && !_file->flush()) {
            fail("flush", DStorageErrorCode::IoError, 0);
            return;
        }
        if (_has_growth) {
            // Only the *contiguous* growth prefix may be published: the file
            // coordinator commits the watermark and completes the append receipts
            // in reservation order, so this call is safe even when a later
            // operation already finished.
            _file->complete_growth(_growth_sequence);
        }
    }
};

}// namespace

luisa::unique_ptr<CUDADStorageDownloadStage>
cuda_dstorage_make_raw_stage(luisa::shared_ptr<CUDADStorageDownloadOperation> operation,
                             void *dst, size_t size) noexcept {
    return luisa::make_unique<CUDADStorageRawStage>(std::move(operation), dst, size);
}

luisa::unique_ptr<CUDADStorageDownloadStage>
cuda_dstorage_make_file_stage(CUDADStorageStream *stream, CUDAMappedFile *file,
                              luisa::shared_ptr<CUDADStorageDownloadOperation> operation,
                              size_t offset, size_t size, bool flush,
                              bool prepare_capacity, bool finalize, bool has_growth,
                              size_t frontier, size_t zero_fill_offset,
                              size_t zero_fill_size,
                              uint64_t growth_sequence) noexcept {
    return luisa::make_unique<CUDADStorageFileStage>(
        stream, file, std::move(operation), offset, size, flush,
        prepare_capacity, finalize, has_growth, frontier, zero_fill_offset,
        zero_fill_size, growth_sequence);
}

CUDADStorageDownloadEngine::CUDADStorageDownloadEngine(
    CUDADStorageStream *stream, const DStorageStreamOption &option) noexcept
    : _stream{stream} {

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
    _valid = true;
    LUISA_VERBOSE("CUDA DStorage download ring: {} slot(s) x {} byte(s) "
                  "({} byte(s) of pinned memory), queue capacity {}.",
                  _slot_count, _chunk, _arena_size, _queue_capacity);
}

CUDADStorageDownloadEngine::~CUDADStorageDownloadEngine() noexcept {
    // Nothing may outlive the stream: run whatever is queued so the file writes,
    // receipts and growth commits of already submitted commands complete.
    drain(true);
    for (auto &slot : _slots) {
        if (slot.event != nullptr) { cuEventDestroy(slot.event); }
    }
    _slots.clear();
    if (_retire_event != nullptr) { cuEventDestroy(_retire_event); }
    if (_arena_host != nullptr) { cuMemFreeHost(_arena_host); }
}

void CUDADStorageDownloadEngine::run_front() noexcept {
    if (_pending_head >= _pending.size()) { return; }
    auto &entry = _pending[_pending_head];
    auto copy_failed = false;
    if (entry.event != nullptr) {
        if (auto result = cuEventSynchronize(entry.event); result != CUDA_SUCCESS) {
            copy_failed = true;
            const char *error_name = nullptr;
            cuGetErrorName(result, &error_name);
            dstorage_download_failure(
                _stream, DStorageErrorCode::DeviceError, static_cast<int64_t>(result),
                luisa::format("CUDA download copy failed ({}).",
                              error_name == nullptr ? "unknown error" : error_name));
        }
    }
    if (entry.stage != nullptr) {
        if (copy_failed) {
            // Nothing arrived in the slot: never publish bytes that were never
            // copied (the file/receipt stages poison the handle instead).
            entry.stage->cancel();
        } else {
            auto data = entry.slot < _slots.size() ? static_cast<const std::byte *>(_slots[entry.slot].host) : nullptr;
            entry.stage->run(data, entry.copy_bytes);
        }
    }
    if (entry.slot < _slots.size()) {
        _slots[entry.slot].busy = false;
        _free_credits.fetch_add(1u, std::memory_order_release);
    }
    _stream->account_completed(entry.retire_requests, entry.retire_bytes);
    ++_pending_head;
    if (_pending_head == _pending.size()) {
        // Every queued stage ran: drop the consumed entries instead of letting
        // the backpressure path (`acquire`) grow the vector without bound.
        _pending.clear();
        _pending_head = 0u;
    }
}

void CUDADStorageDownloadEngine::drain(bool) noexcept {
    while (_pending_head < _pending.size()) { run_front(); }
    _pending.clear();
    _pending_head = 0u;
}

CUDADStorageDownloadEngine::Lease CUDADStorageDownloadEngine::acquire(size_t bytes) noexcept {
    // A chunk never exceeds one slot; silently copying `min(bytes, chunk)` would
    // leave the caller free to overrun the slot, so this is a contract assertion.
    LUISA_ASSERT(bytes <= _chunk,
                 "A DStorage download chunk of {} byte(s) does not fit the {} "
                 "byte(s) ring slot.",
                 bytes, _chunk);
    for (;;) {
        for (auto i = 0u; i < _slots.size(); ++i) {
            if (!_slots[i].busy) {
                _slots[i].busy = true;
                _free_credits.fetch_sub(1u, std::memory_order_release);
                return Lease{i, _slots[i].host, _slots[i].device, _chunk};
            }
        }
        if (_pending_head >= _pending.size()) {
            // Not reachable: a busy slot always has a queued stage (a slot is
            // only marked busy by `acquire`, and the caller that acquired it
            // enqueues its stage before anything else can drain the ring).
            LUISA_ERROR_WITH_LOCATION(
                "DStorage download ring has no free slot and no pending stage.");
        }
        run_front();
    }
    return {};
}

void CUDADStorageDownloadEngine::enqueue(
    const Lease &lease, luisa::unique_ptr<CUDADStorageDownloadStage> stage,
    size_t copy_bytes, uint32_t retire_requests, uint64_t retire_bytes) noexcept {
    LUISA_ASSERT(lease.index < _slots.size() && _slots[lease.index].busy,
                 "DStorage download stage must be queued on an acquired slot.");
    auto &slot = _slots[lease.index];
    LUISA_CHECK_CUDA(cuEventRecord(slot.event, _stream->handle()));
    _pending.emplace_back(PendingStage{lease.index, slot.event, copy_bytes,
                                       retire_requests, retire_bytes,
                                       std::move(stage)});
}

void CUDADStorageDownloadEngine::enqueue_without_slot(
    luisa::unique_ptr<CUDADStorageDownloadStage> stage, CUevent event,
    uint32_t retire_requests, uint64_t retire_bytes) noexcept {
    _pending.emplace_back(PendingStage{std::numeric_limits<size_t>::max(), event, 0u,
                                       retire_requests, retire_bytes,
                                       std::move(stage)});
}

CUDADStorageStream::CUDADStorageStream(CUDADevice *device,
                                       const DStorageStreamOption &option) noexcept
    : CUDACompressionStream{device}, _type{option.type} {
    _page_aligned_io = option.page_aligned_io;
    if (_type == DStorageStreamType::Download) {
        _download_file_io_mode = option.download_file_io_mode;
        _download_engine = luisa::make_unique<CUDADStorageDownloadEngine>(this, option);
        if (!_download_engine->valid()) {
            LUISA_WARNING_WITH_LOCATION(
                "CUDA DStorage could not create the download staging ring; the "
                "stream will reject its creation.");
        }
    }
}

CUDADStorageStream::~CUDADStorageStream() noexcept {
    // Stop acceptance, then run every queued host stage so an already submitted
    // download still reaches its file/receipt.  The engine's own destructor
    // drains again (idempotent) and releases the ring.
    drain_download_stages();
}

void CUDADStorageStream::drain_download_stages() noexcept {
    if (_download_engine != nullptr) { _download_engine->drain(true); }
}

void CUDADStorageStream::await_download_capacity() noexcept {
    if (_download_engine == nullptr) { return; }
    auto capacity = std::max(_download_engine->queue_capacity(), 1u);
    // Retire queued operations until this submission fits the configured bound.
    // `drain` runs the host stages in submission order, so an operation that was
    // admitted here is never overtaken by a later one.
    while (_pending_requests.load(std::memory_order_acquire) >= capacity &&
           _download_engine->has_pending()) {
        _download_engine->drain(true);
    }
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
    std::lock_guard lck{_error_mtx};
    if (_last_record.code == DStorageErrorCode::Ok) {
        // The first failure is what `poll_last_error()` reports; later ones only
        // accumulate the count.
        _last_record = record;
    } else {
        _last_record.failure_count += 1u;
    }
    if (_has_error_handler.load(std::memory_order_acquire) && _error_callback) {
        // Invoked with `_error_mtx` held (never under a stream lock): the handler
        // must be thread-safe and must not call back into this stream's error API.
        _error_callback(record);
    }
}

void CUDADStorageExt::set_stream_error_callback(
    uint64_t stream_handle, DStorageErrorCallback callback) noexcept {
    auto *stream = reinterpret_cast<CUDADStorageStream *>(stream_handle);
    if (stream != nullptr) { stream->set_error_callback(std::move(callback)); }
}

DStorageErrorRecord CUDADStorageExt::poll_stream_last_error(uint64_t stream_handle) noexcept {
    auto *stream = reinterpret_cast<CUDADStorageStream *>(stream_handle);
    return stream == nullptr ? DStorageErrorRecord{} : stream->poll_last_error();
}

void CUDADStorageExt::cancel_stream_requests(uint64_t stream_handle,
                                             uint64_t mask, uint64_t value) noexcept {
    auto *stream = reinterpret_cast<CUDADStorageStream *>(stream_handle);
    if (stream != nullptr) { stream->cancel_requests(mask, value); }
}

DStorageQueueStatus CUDADStorageExt::query_stream_queue_status(uint64_t stream_handle) const noexcept {
    auto *stream = reinterpret_cast<CUDADStorageStream *>(stream_handle);
    return stream == nullptr ? DStorageQueueStatus{} : stream->query_status();
}

DStorageStreamInfo CUDADStorageExt::query_stream_info_handle(uint64_t stream_handle) const noexcept {
    DStorageStreamInfo info{};
    auto *stream = reinterpret_cast<CUDADStorageStream *>(stream_handle);
    if (stream == nullptr) { return info; }
    info.type = stream->type();
    if (auto *engine = stream->download_engine(); engine != nullptr) {
        info.effective_download_staging_buffer_size = engine->budget_bytes();
        info.effective_download_chunk_size = engine->chunk_size();
        info.effective_download_ring_slots = engine->slot_count();
        info.effective_download_queue_capacity = engine->queue_capacity();
        info.effective_io_threads = engine->io_threads();
    }
    // No native (cuFile) stream registration exists in this build, and the two
    // directions are reported independently instead of being inferred from one
    // another.
    info.native_upload_stream_registered = false;
    info.native_download_stream_registered = false;
    return info;
}

DStorageFileInfo CUDADStorageExt::query_file_info_handle(uint64_t file_handle) const noexcept {
    DStorageFileInfo info{};
    auto *file = reinterpret_cast<CUDAMappedFile *>(file_handle);
    if (file == nullptr) { return info; }
    info.access = file->access();
    // A mapped read-only file uses the legacy upload route; a positional handle
    // (streaming read, or any writable open) reads positionally.
    info.selected_upload_mode = file->has_mapping() ? DStorageUploadFileIOMode::Legacy : DStorageUploadFileIOMode::HostStaged;
    // Downloads always go through the staged D2H + positional OS writer here.
    // A read-only handle cannot be a write destination at all, but it also never
    // claims a native/direct download route.
    info.selected_download_mode = DStorageFileIOMode::Auto;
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
           "the staged D2H + OS-I/O engine and uploads keep the legacy "
           "mmap/positional route.";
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
