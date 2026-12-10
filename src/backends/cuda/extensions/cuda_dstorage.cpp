#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <luisa/core/clock.h>
#include <luisa/core/magic_enum.h>
#include "cuda_dstorage.h"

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

namespace cuda_dstorage_detail {
[[nodiscard]] static bool check_cuda_property_supported(CUdevice device, CUdevice_attribute prop) noexcept {
    auto good = 0;
    LUISA_CHECK_CUDA(cuDeviceGetAttribute(&good, prop, device));
    return good != 0;
}

[[nodiscard]] static int cuda_host_mem_register_flags(CUdevice device) noexcept {
    int flags = CU_MEMHOSTREGISTER_DEVICEMAP;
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

}// namespace cuda_dstorage_detail
CUDAPinnedMemory::CUDAPinnedMemory(CUdevice device, void *p, size_t size) noexcept
    : _host_pointer{p}, _device_address{}, _size_bytes{size} {
    if (auto ret = cuMemHostRegister(p, size, cuda_dstorage_detail::cuda_host_mem_register_flags(device));
        ret != CUDA_SUCCESS) {
        const char *error_string = nullptr;
        cuGetErrorString(ret, &error_string);
        LUISA_WARNING_WITH_LOCATION("Failed to register host memory: {}.", error_string);
        return;
    }
    LUISA_CHECK_CUDA(cuMemHostGetDevicePointer(&_device_address, p, 0));
    LUISA_VERBOSE("Registered host memory at 0x{:016x} with {} "
                  "byte(s) into device address space at 0x{:016x}.",
                  reinterpret_cast<uint64_t>(p), size, _device_address);
}

CUDAPinnedMemory::CUDAPinnedMemory(
    CUdevice device, size_t size,
    const DStorageHostMemoryOption &option) noexcept
    : _host_pointer{}, _device_address{}, _size_bytes{size}, _owned{true} {
    // A backend-owned range: `cuMemHostAlloc` pins it *and* gives it a device
    // address, so a stream can DMA straight out of it - no `cuMemHostRegister`,
    // no registration budget and no staging copy.
    (void)device;
    auto flags = CU_MEMHOSTALLOC_DEVICEMAP |
                 (option.write_combined ? CU_MEMHOSTALLOC_WRITECOMBINED : 0u);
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

CUDAMappedFile::CUDAMappedFile(CUdevice device, luisa::string_view path,
                               const DStorageFileOpenOption &option) noexcept
    : _file_handle{},
      _file_mapping{},
      _mapped_pointer{},
      _device_address{},
      _size_bytes{} {

    auto file_name = luisa::string{path};
    // A whole-file mapping plus `cuMemHostRegister` is what makes a large file
    // expensive (it exhausts the driver's host-registration budget and pins the
    // whole file); above this threshold - or whenever the caller asked for
    // uncached I/O - the file is served by positional reads instead.
    auto wants_streaming = [&option](size_t size_bytes) noexcept {
        return !option.allow_full_mmap &&
               (size_bytes > kMaxFullPinBytes || option.bypass_os_cache);
    };

#ifdef LUISA_PLATFORM_WINDOWS
    auto wide_path = cuda_dstorage_detail::cuda_utf8_to_wide_path(path);
    if (wide_path.empty()) {
        LUISA_WARNING_WITH_LOCATION("Failed to open file: {}", file_name);
        return;
    }
    auto file_handle = CreateFileW(wide_path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                                   nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file_handle == INVALID_HANDLE_VALUE) {
        LUISA_WARNING_WITH_LOCATION("Failed to open file: {}", file_name);
        return;
    }
    LARGE_INTEGER file_size{};
    if (!GetFileSizeEx(file_handle, &file_size)) {
        LUISA_WARNING_WITH_LOCATION("Failed to get file size: {}", file_name);
        CloseHandle(file_handle);
        return;
    }
    if (wants_streaming(static_cast<size_t>(file_size.QuadPart))) {
        // Streaming mode: the OS handle alone keeps the file open, nothing is
        // mapped and nothing has to be registered with CUDA.
        _file_handle = file_handle;
        _size_bytes = static_cast<size_t>(file_size.QuadPart);
        _streaming = true;
        return;
    }
    auto file_mapping = CreateFileMapping(file_handle, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (file_mapping == nullptr) {
        LUISA_WARNING_WITH_LOCATION("Failed to create file mapping: {}", file_name);
        CloseHandle(file_handle);
        return;
    }
    auto mapped_address = MapViewOfFile(file_mapping, FILE_MAP_READ, 0, 0, 0);
    if (mapped_address == nullptr) {
        LUISA_WARNING_WITH_LOCATION("Failed to map file: {}", file_name);
        CloseHandle(file_mapping);
        CloseHandle(file_handle);
        return;
    }
    _file_handle = file_handle;
    _file_mapping = file_mapping;
    _mapped_pointer = mapped_address;
    _size_bytes = file_size.QuadPart;
#else
    auto file_handle = open(file_name.c_str(), O_RDONLY, S_IRUSR);
    if (file_handle == -1) {
        LUISA_WARNING_WITH_LOCATION("Failed to open file: {}", file_name);
        return;
    }
    struct stat file_stat{};
    if (fstat(file_handle, &file_stat) == -1) {
        LUISA_WARNING_WITH_LOCATION("Failed to get file size: {}", file_name);
        close(file_handle);
        return;
    }
    if (option.sequential_access) {
        // Advisory only (and unavailable on some filesystems): ignore the result.
        (void)::posix_fadvise(file_handle, 0, 0, POSIX_FADV_SEQUENTIAL);
    }
    if (wants_streaming(static_cast<size_t>(file_stat.st_size))) {
        _file_handle = reinterpret_cast<void *>(static_cast<uint64_t>(file_handle));
        _size_bytes = static_cast<size_t>(file_stat.st_size);
        _streaming = true;
        return;
    }
    auto mapped_address = mmap(nullptr, file_stat.st_size, PROT_READ, MAP_PRIVATE, file_handle, 0);
    if (mapped_address == MAP_FAILED) {
        LUISA_WARNING_WITH_LOCATION("Failed to map file: {}", file_name);
        close(file_handle);
        return;
    }
    _file_handle = reinterpret_cast<void *>(static_cast<uint64_t>(file_handle));
    _mapped_pointer = mapped_address;
    _size_bytes = file_stat.st_size;
#endif
    if (!cuda_dstorage_detail::file_registration_enabled()) {
        // See `file_registration_enabled()`: the mapping stays usable and
        // `read()`/the encoder serve every request from it with
        // `cuMemcpyHtoDAsync`, but there is no device-addressable view, so
        // `device_address()` stays zero.
        return;
    }
    if (auto ret = cuMemHostRegister(_mapped_pointer, _size_bytes, cuda_dstorage_detail::cuda_host_mem_register_flags(device));
        ret != CUDA_SUCCESS) {
        const char *error_string = nullptr;
        cuGetErrorString(ret, &error_string);
        LUISA_WARNING_WITH_LOCATION("Failed to register host memory for file '{}': {}.", path, error_string);
        // A refused registration turns this file into a streaming one: the
        // mapping is dropped (it is exactly what the driver refused to pin) and
        // every request is served by a positional read into staging memory.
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
                  path,
                  reinterpret_cast<uint64_t>(_mapped_pointer),
                  _device_address);
}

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
}  // namespace cuda_dstorage_detail_2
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
    // Forced upload `HostStaged` means "bounded positional-read ring feeding the
    // upload path", which plan 03 has not implemented yet.  The existing
    // streaming-file fallback is a positional-read route, but it does not honour
    // this stream option's ring geometry/credits, so claiming it here would be a
    // fallback masquerading as the requested mode.  Reject the option until the
    // real ring lands; the generic capability guard already fails closed and this
    // is the backend's own repeat.
    if (option.type == DStorageStreamType::Upload &&
        option.upload_file_io_mode == DStorageUploadFileIOMode::HostStaged) {
        LUISA_WARNING_WITH_LOCATION(
            "CUDA DirectStorage has no upload HostStaged implementation yet (the "
            "bounded positional-read ring arrives with plan 03); the request is "
            "rejected instead of being served by the mmap/streaming route.");
        return ResourceCreationInfo::make_invalid();
    }
    // The CUDA path maps files into host memory and registers pinned host
    // memory, so a single stream handles both source types transparently: the
    // `source` option is honored by accepting every value (there is no native
    // per-source queue to split, unlike DirectStorage).
    LUISA_INFO("CUDA DStorage stream created with source = {}.",
               to_string(option.source));
    auto p = _device->with_handle([this] {
        // `CUDADStorageStream` is a plain `CUDAStream` (nvCOMP-capable when the
        // backend is built with it) with the Phase-3 error/backlog state on top.
        // `CUDADevice::destroy_stream` deletes it through the virtual
        // `~CUDAStream`, so nothing else has to change.
        return luisa::new_with_allocator<CUDADStorageStream>(_device);
    });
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
    // has no mapping at all and is served by positional reads, so only a mapped
    // file without a mapping view invalidates the handle.
    if (!file->is_streaming() && file->mapped_pointer() == nullptr) {
        LUISA_WARNING_WITH_LOCATION("Failed to map file: {}", path);
        luisa::delete_with_allocator(file);
        return DStorageExt::FileCreationInfo::make_invalid();
    }
    DStorageExt::FileCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(file);
    info.native_handle = file->mapped_pointer();
    info.size_bytes = file->size_bytes();
    return info;
}

DStorageExt::FileCreationInfo CUDADStorageExt::open_file_handle(
    luisa::string_view path, const DStorageFileOpenOption &option) noexcept {
    // The CUDA upload route maps the file read-only (or opens it for positional
    // reads), so a writable open cannot be honoured here yet: reject it instead of
    // handing back a read-only mapping that looks writable.
    if (option.access != DStorageFileAccess::ReadOnly) {
        LUISA_WARNING_WITH_LOCATION(
            "CUDA DirectStorage cannot open '{}' with {} access; the open is "
            "rejected instead of being downgraded.",
            path, dstorage_file_access_name(option.access));
        return DStorageExt::FileCreationInfo::make_invalid();
    }
    auto file = _device->with_handle([=, device = _device->handle().device()] {
        return luisa::new_with_allocator<CUDAMappedFile>(device, path, option);
    });
    if (!file->is_streaming() && file->mapped_pointer() == nullptr) {
        LUISA_WARNING_WITH_LOCATION("Failed to map file: {}", path);
        luisa::delete_with_allocator(file);
        return DStorageExt::FileCreationInfo::make_invalid();
    }
    if (file->is_streaming()) {
        LUISA_VERBOSE("CUDA DStorage: '{}' opened in streaming mode ({} byte(s), "
                      "no whole-file mapping/registration).",
                      path, file->size_bytes());
    }
    DStorageExt::FileCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(file);
    info.native_handle = file->mapped_pointer();
    info.size_bytes = file->size_bytes();
    return info;
}

bool CUDADStorageExt::configure(const DStorageConfig &config) noexcept {
    // The CUDA path has no process-global native configuration, so a
    // re-configuration is accepted and only affects what is created afterwards.
    _configured = true;
    _staging_buffer_size = config.staging_buffer_size;
    _io_threads = config.io_threads;
    _disable_gpu_decompression = config.disable_gpu_decompression;
    if (config.disable_gpu_decompression) {
        LUISA_VERBOSE("CUDA DStorage: gpu_decompression disabled by configuration.");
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
        _configured ? _staging_buffer_size
                    : DStorageStreamOption::default_staging_buffer_size;
    // Decompression runs on the GPU and is only bounded by memory.
    caps.max_compressed_request_bytes = 0u;
    caps.max_queue_capacity = 0u;
    caps.file_offset_alignment = 1u;
    caps.host_memory_alignment = 4096u;
    caps.preferred_texture_row_pitch = 1u;
    // No GPUDirect Storage driver in this backend (the portable
    // mmap/registration path is used instead).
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

}// namespace luisa::compute::cuda
