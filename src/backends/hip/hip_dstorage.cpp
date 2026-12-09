#include "hip_dstorage.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <tuple>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <malloc.h>
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <luisa/core/intrin.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/format.h>

#include "../common/dstorage_gdeflate_cpu.h"
#include "hip_buffer.h"
#include "hip_check.h"
#include "hip_device.h"
#include "hip_event.h"
#include "hip_texture.h"

namespace luisa::compute::hip {

namespace hip_dstorage_detail {

namespace {

class ScopedHipContext {
    hipCtx_t _ctx{nullptr};

public:
    explicit ScopedHipContext(hipCtx_t ctx) noexcept : _ctx{ctx} {
        if (_ctx != nullptr) {
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
            LUISA_CHECK_HIP(hipCtxPushCurrent(_ctx));
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
        }
    }
    ~ScopedHipContext() noexcept {
        if (_ctx != nullptr) {
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
            hipCtx_t popped{nullptr};
            LUISA_CHECK_HIP(hipCtxPopCurrent(&popped));
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
        }
    }
    ScopedHipContext(const ScopedHipContext &) = delete;
    ScopedHipContext &operator=(const ScopedHipContext &) = delete;
};

[[nodiscard]] size_t align_up(size_t value, size_t align) noexcept {
    if (align <= 1u) { return value; }
    return ((value + align - 1u) / align) * align;
}

[[nodiscard]] bool parse_env_flag(const char *name, bool default_val) noexcept {
    const char *raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') { return default_val; }
    const luisa::string_view v{raw};
    if (v == "1" || v == "true" || v == "TRUE" || v == "on" || v == "ON" || v == "yes") {
        return true;
    }
    if (v == "0" || v == "false" || v == "FALSE" || v == "off" || v == "OFF" || v == "no") {
        return false;
    }
    return default_val;
}

[[nodiscard]] size_t parse_env_size(const char *name, size_t default_val) noexcept {
    const char *raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') { return default_val; }
    char *end = nullptr;
    auto val = std::strtoull(raw, &end, 10);
    if (end == raw || *end != '\0') { return default_val; }
    return static_cast<size_t>(val);
}

[[nodiscard]] uint32_t default_copy_threads() noexcept {
    auto hw = std::thread::hardware_concurrency();
    if (hw == 0u) { hw = 4u; }
    auto n = std::clamp<uint32_t>(hw, 1u, kMaxCopyThreads);
    auto override_val = parse_env_size("LUISA_HIP_DSTORAGE_COPY_THREADS", 0u);
    if (override_val > 0u) {
        n = std::clamp<uint32_t>(static_cast<uint32_t>(override_val), 1u, kMaxCopyThreads);
    }
    return n;
}

[[nodiscard]] bool staging_write_combined_from_env(uint32_t copy_threads) noexcept {
    const char *raw = std::getenv("LUISA_HIP_DSTORAGE_STAGING_MEM");
    if (raw == nullptr || raw[0] == '\0' || luisa::string_view{raw} == "auto") {
        // Cached mapped memory gives parallel L3 fill bandwidth when fanned out.
        return copy_threads < 2u;
    }
    const luisa::string_view v{raw};
    if (v == "wc" || v == "WC") { return true; }
    if (v == "cached" || v == "CACHED") { return false; }
    return copy_threads < 2u;
}

[[nodiscard]] bool copy_mode_dtod_from_env() noexcept {
    const char *raw = std::getenv("LUISA_HIP_DSTORAGE_COPY_MODE");
    if (raw == nullptr || raw[0] == '\0' || luisa::string_view{raw} == "auto") {
        return false;// Default to hipMemcpyHtoDAsync unless tuned otherwise in benchmarks.
    }
    const luisa::string_view v{raw};
    if (v == "dtod" || v == "DTOD") { return true; }
    return false;
}

struct HostFuncMarkerUpdate {
    std::atomic<int64_t> *target{nullptr};
    int64_t seq{0};
};

void dstorage_hostfunc_marker_cb(void *user_data) noexcept {
    auto *upd = static_cast<HostFuncMarkerUpdate *>(user_data);
    if (upd != nullptr && upd->target != nullptr) {
        int64_t cur = upd->target->load(std::memory_order_relaxed);
        while (cur < upd->seq &&
               !upd->target->compare_exchange_weak(
                   cur, upd->seq, std::memory_order_release, std::memory_order_relaxed)) {}
    }
    delete upd;
}

#ifdef _WIN32
struct ThreadOverlappedEvent {
    HANDLE ev{nullptr};
    ThreadOverlappedEvent() noexcept = default;
    ~ThreadOverlappedEvent() noexcept {
        if (ev != nullptr) {
            CloseHandle(ev);
            ev = nullptr;
        }
    }
    [[nodiscard]] HANDLE get() noexcept {
        if (ev == nullptr) {
            ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        } else {
            ResetEvent(ev);
        }
        return ev;
    }
};

[[nodiscard]] std::wstring utf8_to_wide(luisa::string_view s) noexcept {
    if (s.empty()) { return {}; }
    int needed = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (needed <= 0) {
        std::wstring fallback;
        fallback.reserve(s.size());
        for (unsigned char ch : s) {
            fallback.push_back(static_cast<wchar_t>(ch));
        }
        return fallback;
    }
    std::wstring out(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), needed);
    return out;
}

[[nodiscard]] bool read_overlapped_chunk(HANDLE h, uint64_t offset, DWORD size, void *dst, DWORD &out_read) noexcept {
    thread_local ThreadOverlappedEvent tls_ev;
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(offset & 0xffffffffull);
    ov.OffsetHigh = static_cast<DWORD>((offset >> 32u) & 0xffffffffull);
    ov.hEvent = tls_ev.get();
    DWORD bytes_read = 0u;
    if (!ReadFile(h, dst, size, &bytes_read, &ov)) {
        DWORD err = GetLastError();
        if (err != ERROR_IO_PENDING) {
            if (err == ERROR_HANDLE_EOF) {
                out_read = bytes_read;
                return bytes_read > 0u;
            }
            return false;
        }
        if (!GetOverlappedResult(h, &ov, &bytes_read, TRUE)) {
            if (GetLastError() == ERROR_HANDLE_EOF) {
                out_read = bytes_read;
                return true;
            }
            return false;
        }
    }
    out_read = bytes_read;
    return true;
}
#endif

[[nodiscard]] bool execute_single_copy_task(
    std::byte *base,
    const StagingCopyTask &task,
    size_t byte_begin,
    size_t byte_end) noexcept {
    if (byte_begin >= byte_end || byte_end > task.size) { return true; }
    const size_t len = byte_end - byte_begin;
    std::byte *dst = base + task.dst_offset + byte_begin;

    if (!task.row_repack) {
        if (task.src != nullptr) {
            std::memcpy(dst, task.src + byte_begin, len);
            return true;
        }
        if (task.file != nullptr) {
            return task.file->read(task.file_offset + byte_begin, len, dst);
        }
        return false;
    }

    // Row-repack path: un-split across workers (always full task 0..task.size).
    const size_t rows_per_slice = static_cast<size_t>(task.row_count);
    const size_t tight_row = task.tight_row_bytes;
    const size_t slice_bytes = rows_per_slice * tight_row;

    if (task.src != nullptr) {
        for (uint32_t z = 0u; z < task.depth; ++z) {
            const std::byte *slice_src = task.src + static_cast<size_t>(z) * task.src_slice_pitch;
            std::byte *slice_dst = dst + static_cast<size_t>(z) * slice_bytes;
            for (size_t r = 0u; r < rows_per_slice; ++r) {
                std::memcpy(slice_dst + r * tight_row,
                            slice_src + r * task.src_row_pitch,
                            tight_row);
            }
        }
        return true;
    }

    if (task.file != nullptr) {
        if (const std::byte *mapped = task.file->mapped_data(); mapped != nullptr) {
            const std::byte *base_src = mapped + task.file_offset;
            for (uint32_t z = 0u; z < task.depth; ++z) {
                const std::byte *slice_src = base_src + static_cast<size_t>(z) * task.src_slice_pitch;
                std::byte *slice_dst = dst + static_cast<size_t>(z) * slice_bytes;
                for (size_t r = 0u; r < rows_per_slice; ++r) {
                    std::memcpy(slice_dst + r * tight_row,
                                slice_src + r * task.src_row_pitch,
                                tight_row);
                }
            }
            return true;
        }

        // Read the slice once to minimize ReadFile syscalls on non-mapped files.
        const size_t one_slice_src_span =
            rows_per_slice == 0u ? 0u : ((rows_per_slice - 1u) * task.src_row_pitch + tight_row);
        luisa::vector<std::byte> bounce(one_slice_src_span);
        for (uint32_t z = 0u; z < task.depth; ++z) {
            if (one_slice_src_span > 0u) {
                const uint64_t slice_off = task.file_offset + static_cast<uint64_t>(z) * task.src_slice_pitch;
                if (!task.file->read(slice_off, one_slice_src_span, bounce.data())) {
                    return false;
                }
                std::byte *slice_dst = dst + static_cast<size_t>(z) * slice_bytes;
                for (size_t r = 0u; r < rows_per_slice; ++r) {
                    std::memcpy(slice_dst + r * tight_row,
                                bounce.data() + r * task.src_row_pitch,
                                tight_row);
                }
            }
        }
        return true;
    }
    return false;
}

void copy_slice(std::byte *base, const StagingCopyTask *tasks,
                const WorkerSlice &slice, std::atomic<bool> *had_io_error) noexcept {
    for (size_t i = 0u; i < slice.task_count; ++i) {
        const auto &task = tasks[slice.first_task + i];
        const size_t b0 = (i == 0u) ? slice.first_byte_in_first : 0u;
        const size_t b1 = (i + 1u == slice.task_count) ? slice.last_byte_in_last : task.size;
        if (!execute_single_copy_task(base, task, b0, b1)) {
            if (had_io_error != nullptr) {
                had_io_error->store(true, std::memory_order_release);
            }
        }
    }
}

}// namespace

CopyWorkerPool::CopyWorkerPool(uint32_t thread_count) noexcept
    : _thread_count{std::clamp(thread_count, 1u, kMaxCopyThreads)} {}

CopyWorkerPool::~CopyWorkerPool() noexcept {
    if (!_threads.empty()) {
        _stop.store(true, std::memory_order_seq_cst);
        {
            std::lock_guard lck{_mtx};
            _generation.fetch_add(1u, std::memory_order_seq_cst);
        }
        _cv.notify_all();
        for (auto &t : _threads) {
            if (t.joinable()) { t.join(); }
        }
        _threads.clear();
    }
}

void CopyWorkerPool::_ensure_workers() noexcept {
    const uint32_t want = _thread_count - 1u;
    if (_started.load(std::memory_order_acquire) == want) { return; }
    _threads.reserve(want);
    for (uint32_t i = 0u; i < want; ++i) {
        _threads.emplace_back([this, i] { _worker_main(i + 1u); });
    }
    while (_started.load(std::memory_order_acquire) != want) {
        LUISA_INTRIN_PAUSE();
    }
}

void CopyWorkerPool::_worker_main(uint32_t index) noexcept {
    auto seen = _generation.load(std::memory_order_seq_cst);
    _started.fetch_add(1u, std::memory_order_release);
    while (true) {
        bool have_job = false;
        const auto deadline = std::chrono::steady_clock::now() + kWorkerIdleSpinMs;
        for (uint32_t poll = 0u;; ++poll) {
            if (_stop.load(std::memory_order_seq_cst)) { return; }
            const auto gen = _generation.load(std::memory_order_seq_cst);
            if (gen != seen) {
                seen = gen;
                have_job = true;
                break;
            }
            for (uint32_t k = 0u; k < kPollPauses; ++k) { LUISA_INTRIN_PAUSE(); }
            if (poll % kPollsPerClockCheck == kPollsPerClockCheck - 1u &&
                std::chrono::steady_clock::now() >= deadline) {
                break;
            }
        }
        if (!have_job) {
            std::unique_lock lck{_mtx};
            _sleeping.fetch_add(1u, std::memory_order_seq_cst);
            _cv.wait(lck, [this, seen]() noexcept {
                return _stop.load(std::memory_order_relaxed) ||
                       _generation.load(std::memory_order_seq_cst) != seen;
            });
            _sleeping.fetch_sub(1u, std::memory_order_seq_cst);
            if (_stop.load(std::memory_order_relaxed)) { return; }
            seen = _generation.load(std::memory_order_seq_cst);
        }
        if (_stop.load(std::memory_order_seq_cst)) { return; }
        if (_index_mode) {
            const uint32_t n = _index_count;
            const auto &body = *_index_body;
            for (;;) {
                const uint32_t idx = _next_index.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= n) { break; }
                body(idx);
            }
        } else if (index < _thread_count) {
            copy_slice(_job_base, _job_tasks, _job_slices[index], _job_had_io_error);
        }
        _remaining.fetch_sub(1u, std::memory_order_release);
    }
}

void CopyWorkerPool::run(std::byte *base, const StagingCopyTask *tasks,
                         const WorkerSlice *slices, std::atomic<bool> *had_io_error) noexcept {
    if (_thread_count <= 1u) {
        copy_slice(base, tasks, slices[0], had_io_error);
        return;
    }
    _ensure_workers();
    _index_mode = false;
    _job_base = base;
    _job_tasks = tasks;
    _job_slices = slices;
    _job_had_io_error = had_io_error;
    _remaining.store(_thread_count - 1u, std::memory_order_release);
    _generation.fetch_add(1u, std::memory_order_seq_cst);
    if (_sleeping.load(std::memory_order_seq_cst) > 0u) {
        std::lock_guard lck{_mtx};
        _cv.notify_all();
    }
    copy_slice(base, tasks, slices[0], had_io_error);
    while (_remaining.load(std::memory_order_acquire) != 0u) {
        LUISA_INTRIN_PAUSE();
    }
}

void CopyWorkerPool::parallel_for_indices(
    uint32_t count, const std::function<void(uint32_t)> &body) noexcept {
    if (count == 0u) { return; }
    if (_thread_count <= 1u || count == 1u) {
        for (uint32_t i = 0u; i < count; ++i) { body(i); }
        return;
    }
    _ensure_workers();
    _index_mode = true;
    _index_body = &body;
    _index_count = count;
    _next_index.store(0u, std::memory_order_relaxed);
    _remaining.store(_thread_count - 1u, std::memory_order_release);
    _generation.fetch_add(1u, std::memory_order_seq_cst);
    if (_sleeping.load(std::memory_order_seq_cst) > 0u) {
        std::lock_guard lck{_mtx};
        _cv.notify_all();
    }
    for (;;) {
        const uint32_t idx = _next_index.fetch_add(1u, std::memory_order_relaxed);
        if (idx >= count) { break; }
        body(idx);
    }
    while (_remaining.load(std::memory_order_acquire) != 0u) {
        LUISA_INTRIN_PAUSE();
    }
}

}// namespace hip_dstorage_detail

// ---------------------------------------------------------------------------
// HIPDStoragePinnedMemory
// ---------------------------------------------------------------------------

HIPDStoragePinnedMemory::HIPDStoragePinnedMemory(
    const void *ptr, size_t size_bytes, bool allow_register) noexcept
    : _host_ptr{static_cast<const std::byte *>(ptr)},
      _size_bytes{size_bytes} {
    if (allow_register && ptr != nullptr && size_bytes >= 4096u) {
        auto err = hipHostRegister(const_cast<void *>(ptr), size_bytes, hipHostRegisterMapped);
        if (err == hipSuccess) {
            hipDeviceptr_t dev_ptr{};
            auto gerr = hipHostGetDevicePointer(&dev_ptr, const_cast<void *>(ptr), 0u);
            if (gerr == hipSuccess && dev_ptr != nullptr) {
                _registered = true;
                _device_ptr = dev_ptr;
            } else {
                static_cast<void>(hipGetLastError());
                static_cast<void>(hipHostUnregister(const_cast<void *>(ptr)));
            }
        } else {
            static_cast<void>(hipGetLastError());
        }
    }
}

HIPDStoragePinnedMemory::HIPDStoragePinnedMemory(
    size_t size_bytes, const DStorageHostMemoryOption &option, bool &out_ok) noexcept
    : _size_bytes{size_bytes},
      _write_combined{option.write_combined} {
    out_ok = false;
    const size_t alloc_size = std::max<size_t>(size_bytes, 1u);
    const unsigned int flags = hipHostMallocMapped |
                               (option.write_combined ? hipHostMallocWriteCombined : 0u);
    void *raw_ptr = nullptr;
    if (hipHostMalloc(&raw_ptr, alloc_size, flags) != hipSuccess || raw_ptr == nullptr) {
        static_cast<void>(hipGetLastError());
        return;
    }
    hipDeviceptr_t dev_ptr{};
    if (hipHostGetDevicePointer(&dev_ptr, raw_ptr, 0u) != hipSuccess) {
        static_cast<void>(hipGetLastError());
        static_cast<void>(hipHostFree(raw_ptr));
        return;
    }
    _host_ptr = static_cast<const std::byte *>(raw_ptr);
    _device_ptr = dev_ptr;
    _owned_host = true;
    out_ok = true;
}

HIPDStoragePinnedMemory::~HIPDStoragePinnedMemory() noexcept {
    if (_owned_host && _host_ptr != nullptr) {
        static_cast<void>(hipHostFree(const_cast<std::byte *>(_host_ptr)));
        _host_ptr = nullptr;
    } else if (_registered && _host_ptr != nullptr) {
        static_cast<void>(hipHostUnregister(const_cast<std::byte *>(_host_ptr)));
        _registered = false;
    }
}

// ---------------------------------------------------------------------------
// HIPDStorageFile
// ---------------------------------------------------------------------------

HIPDStorageFile::HIPDStorageFile(
    luisa::string_view path, const DStorageFileOpenOption &option,
    bool try_register_mmap, bool &out_ok) noexcept
    : _path{path},
      _bypass_os_cache{option.bypass_os_cache} {
    out_ok = false;
    if (path.empty()) { return; }

#ifdef _WIN32
    const auto wpath = hip_dstorage_detail::utf8_to_wide(path);
    DWORD flags = FILE_FLAG_OVERLAPPED;
    if (option.bypass_os_cache) {
        flags |= FILE_FLAG_NO_BUFFERING;
    } else if (option.sequential_access) {
        flags |= FILE_FLAG_SEQUENTIAL_SCAN;
    }
    HANDLE h = CreateFileW(
        wpath.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        flags,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return;
    }
    LARGE_INTEGER file_size{};
    if (!GetFileSizeEx(h, &file_size) || file_size.QuadPart < 0) {
        CloseHandle(h);
        return;
    }
    DWORD file_attrs = GetFileAttributesW(wpath.c_str());
    if (file_attrs != INVALID_FILE_ATTRIBUTES &&
        (file_attrs & FILE_ATTRIBUTE_DIRECTORY) != 0u) {
        CloseHandle(h);
        return;
    }
    _file_handle = static_cast<void *>(h);
    _size_bytes = static_cast<size_t>(file_size.QuadPart);

    if (option.bypass_os_cache) {
        FILE_STORAGE_INFO storage_info{};
        if (GetFileInformationByHandleEx(h, FileStorageInfo, &storage_info, sizeof(storage_info)) &&
            storage_info.PhysicalBytesPerSectorForAtomicity > 0u) {
            _sector_size = static_cast<size_t>(storage_info.PhysicalBytesPerSectorForAtomicity);
        }
        if (_sector_size < 512u || (_sector_size & (_sector_size - 1u)) != 0u) {
            _sector_size = 4096u;
        }
    }

    const bool want_mmap =
        !option.bypass_os_cache &&
        _size_bytes > 0u &&
        (option.allow_full_mmap || _size_bytes <= hip_dstorage_detail::kMaxFullMmapBytes);
    if (want_mmap) {
        HANDLE mapping = CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (mapping != nullptr) {
            void *view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
            if (view != nullptr) {
                _file_mapping = static_cast<void *>(mapping);
                _mapped_data = static_cast<const std::byte *>(view);
            } else {
                CloseHandle(mapping);
            }
        }
    }
#else
    luisa::string path_z{path};
    int fd = ::open(path_z.c_str(), O_RDONLY);
    if (fd < 0) { return; }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || S_ISDIR(st.st_mode) || st.st_size < 0) {
        ::close(fd);
        return;
    }
    _file_handle = reinterpret_cast<void *>(static_cast<intptr_t>(fd));
    _size_bytes = static_cast<size_t>(st.st_size);
    const bool want_mmap =
        !option.bypass_os_cache &&
        _size_bytes > 0u &&
        (option.allow_full_mmap || _size_bytes <= hip_dstorage_detail::kMaxFullMmapBytes);
    if (want_mmap) {
        void *view = ::mmap(nullptr, _size_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        if (view != MAP_FAILED) {
            _mapped_data = static_cast<const std::byte *>(view);
        }
    }
#endif

    if (try_register_mmap && _mapped_data != nullptr && _size_bytes >= 4096u) {
        if (hipHostRegister(const_cast<std::byte *>(_mapped_data), _size_bytes, hipHostRegisterMapped) == hipSuccess) {
            hipDeviceptr_t dev_ptr{};
            if (hipHostGetDevicePointer(&dev_ptr, const_cast<std::byte *>(_mapped_data), 0u) == hipSuccess &&
                dev_ptr != nullptr) {
                _registered = true;
                _device_ptr = dev_ptr;
            } else {
                static_cast<void>(hipGetLastError());
                static_cast<void>(hipHostUnregister(const_cast<std::byte *>(_mapped_data)));
            }
        } else {
            static_cast<void>(hipGetLastError());
        }
    }
    out_ok = true;
}

HIPDStorageFile::~HIPDStorageFile() noexcept {
    if (_registered && _mapped_data != nullptr) {
        static_cast<void>(hipHostUnregister(const_cast<std::byte *>(_mapped_data)));
        _registered = false;
    }
#ifdef _WIN32
    if (_mapped_data != nullptr) {
        UnmapViewOfFile(_mapped_data);
        _mapped_data = nullptr;
    }
    if (_file_mapping != nullptr) {
        CloseHandle(static_cast<HANDLE>(_file_mapping));
        _file_mapping = nullptr;
    }
    if (_file_handle != nullptr) {
        CloseHandle(static_cast<HANDLE>(_file_handle));
        _file_handle = nullptr;
    }
#else
    if (_mapped_data != nullptr) {
        ::munmap(const_cast<std::byte *>(_mapped_data), _size_bytes);
        _mapped_data = nullptr;
    }
    if (_file_handle != nullptr) {
        ::close(static_cast<int>(reinterpret_cast<intptr_t>(_file_handle)));
        _file_handle = nullptr;
    }
#endif
}

bool HIPDStorageFile::read(uint64_t offset, size_t size, void *dst) const noexcept {
    if (size == 0u) { return true; }
    if (dst == nullptr || offset > _size_bytes || size > _size_bytes - offset) {
        return false;
    }
    if (_mapped_data != nullptr) {
        std::memcpy(dst, _mapped_data + offset, size);
        return true;
    }
#ifdef _WIN32
    HANDLE h = static_cast<HANDLE>(_file_handle);
    if (h == nullptr || h == INVALID_HANDLE_VALUE) { return false; }

    constexpr size_t kMaxChunk = 64ull * 1024ull * 1024ull;
    if (!_bypass_os_cache) {
        size_t done = 0u;
        while (done < size) {
            const DWORD want = static_cast<DWORD>(std::min(size - done, kMaxChunk));
            DWORD got = 0u;
            if (!hip_dstorage_detail::read_overlapped_chunk(
                    h, offset + done, want, static_cast<std::byte *>(dst) + done, got)) {
                return false;
            }
            if (got == 0u) { return false; }
            done += got;
        }
        return true;
    }

    const size_t sector = std::max<size_t>(_sector_size, 512u);
    const bool direct_aligned =
        ((offset & (sector - 1u)) == 0u) &&
        ((size & (sector - 1u)) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst) & (sector - 1u)) == 0u);
    if (direct_aligned) {
        size_t done = 0u;
        while (done < size) {
            const DWORD want = static_cast<DWORD>(std::min(size - done, kMaxChunk));
            DWORD got = 0u;
            if (!hip_dstorage_detail::read_overlapped_chunk(
                    h, offset + done, want, static_cast<std::byte *>(dst) + done, got) ||
                got != want) {
                return false;
            }
            done += got;
        }
        return true;
    }

    // Bounce through a sector-aligned temporary buffer in 16 MiB chunks.
    constexpr size_t kBounceMax = 16ull * 1024ull * 1024ull;
    size_t done = 0u;
    std::byte *bounce = static_cast<std::byte *>(_aligned_malloc(kBounceMax, sector));
    if (bounce == nullptr) { return false; }
    while (done < size) {
        const uint64_t cur_off = offset + done;
        const uint64_t aligned_off = cur_off & ~static_cast<uint64_t>(sector - 1u);
        const size_t head_skip = static_cast<size_t>(cur_off - aligned_off);
        const size_t max_payload = kBounceMax - head_skip;
        const size_t take = std::min(size - done, max_payload);
        const size_t aligned_want = hip_dstorage_detail::align_up(head_skip + take, sector);
        DWORD got = 0u;
        if (!hip_dstorage_detail::read_overlapped_chunk(
                h, aligned_off, static_cast<DWORD>(aligned_want), bounce, got) ||
            got < head_skip + take) {
            _aligned_free(bounce);
            return false;
        }
        std::memcpy(static_cast<std::byte *>(dst) + done, bounce + head_skip, take);
        done += take;
    }
    _aligned_free(bounce);
    return true;
#else
    int fd = static_cast<int>(reinterpret_cast<intptr_t>(_file_handle));
    if (fd < 0) { return false; }
    size_t done = 0u;
    while (done < size) {
        const ssize_t n = ::pread(
            fd, static_cast<std::byte *>(dst) + done,
            size - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) { continue; }
            return false;
        }
        if (n == 0) { return false; }
        done += static_cast<size_t>(n);
    }
    return true;
#endif
}

// ---------------------------------------------------------------------------
// HIPDStorageStream
// ---------------------------------------------------------------------------

HIPDStorageStream::HIPDStorageStream(
    HIPDevice *device, HIPDStorageExt *ext,
    const DStorageStreamOption &option,
    std::shared_ptr<hip_dstorage_detail::CopyWorkerPool> copy_pool) noexcept
    : HIPStream{device, false, true},
      _ext{ext},
      _copy_pool{std::move(copy_pool)},
      _direct_min_bytes{hip_dstorage_detail::parse_env_size("LUISA_HIP_DSTORAGE_DIRECT_MIN_KB", 0u) * 1024u},
      _copy_threads{_copy_pool ? _copy_pool->thread_count() : 1u},
      _write_combined_staging{hip_dstorage_detail::staging_write_combined_from_env(_copy_threads)},
      _flush_per_slot{hip_dstorage_detail::parse_env_flag("LUISA_HIP_DSTORAGE_FLUSH_PER_SLOT", true)},
      _copy_mode{hip_dstorage_detail::copy_mode_dtod_from_env() ? CopyMode::DtoD : CopyMode::HtoD} {
    _hw_queue_limit = std::max<uint32_t>(
        1u,
        static_cast<uint32_t>(hip_dstorage_detail::parse_env_size("GPU_MAX_HW_QUEUES", 4u)));
    if (const char *raw = std::getenv("LUISA_HIP_DSTORAGE_SYNC_ON_EVENT_SIGNAL");
        raw != nullptr && raw[0] != '\0') {
        const luisa::string_view v{raw};
        if (v == "auto" || v == "AUTO") {
            _event_signal_sync_mode = EventSignalSyncMode::Auto;
        } else if (v == "1" || v == "true" || v == "TRUE" ||
                   v == "on" || v == "ON" || v == "always" || v == "ALWAYS") {
            _event_signal_sync_mode = EventSignalSyncMode::Always;
        } else if (v == "0" || v == "false" || v == "FALSE" ||
                   v == "off" || v == "OFF" || v == "never" || v == "NEVER") {
            _event_signal_sync_mode = EventSignalSyncMode::Never;
        } else {
            _event_signal_sync_mode = EventSignalSyncMode::Auto;
        }
    }
    _spin_us = static_cast<uint32_t>(
        hip_dstorage_detail::parse_env_size("LUISA_HIP_DSTORAGE_SPIN_US", 500u));
    if (const char *raw = std::getenv("LUISA_HIP_DSTORAGE_HOST_MARKER");
        raw != nullptr && raw[0] != '\0') {
        const luisa::string_view v{raw};
        if (v == "event" || v == "EVENT" || v == "0") {
            _marker_mode = MarkerMode::Event;
        } else if (v == "hostfunc" || v == "HOSTFUNC" || v == "2") {
            _marker_mode = MarkerMode::HostFunc;
        } else {
            _marker_mode = MarkerMode::Write64;
        }
    }
    if (const char *raw = std::getenv("LUISA_HIP_DSTORAGE_SLOT_ALLOC");
        raw != nullptr && raw[0] != '\0') {
        const luisa::string_view v{raw};
        if (v == "valloc" || v == "VALLOC" || v == "virtualalloc") {
            _slot_alloc_mode = SlotAllocMode::VirtualAllocRegister;
        } else {
            _slot_alloc_mode = SlotAllocMode::HipHostMalloc;
        }
    }
    if (_marker_mode == MarkerMode::Write64) {
        int can_wait_val = 0;
        if (hipDeviceGetAttribute(&can_wait_val,
                                  hipDeviceAttributeCanUseStreamWaitValue,
                                  device->device_id()) == hipSuccess &&
            can_wait_val != 0 &&
            hipExtMallocWithFlags(&_marker_device_ptr, sizeof(uint64_t), hipMallocSignalMemory) == hipSuccess &&
            _marker_device_ptr != nullptr) {
            _marker_host_ptr = static_cast<int64_t *>(_marker_device_ptr);
            std::atomic_ref<int64_t>{*_marker_host_ptr}.store(0, std::memory_order_release);
        } else {
            static_cast<void>(hipGetLastError());
            _marker_device_ptr = nullptr;
            _marker_host_ptr = nullptr;
            _marker_mode = MarkerMode::Event;
        }
    }
    const size_t req_bytes = option.staging_buffer_size == 0u
                                 ? DStorageStreamOption::default_staging_buffer_size
                                 : option.staging_buffer_size;
    _init_ring(req_bytes);
    if (_ext != nullptr) {
        _ext->register_stream(this);
    }
}

HIPDStorageStream::~HIPDStorageStream() noexcept {
    if (_ext_alive && _ext != nullptr) {
        _ext->unregister_stream(this);
    }
    synchronize();
    {
        std::lock_guard lck{_mtx};
        _release_all_retired_locked();
        for (auto &slot : _slots) {
            if (slot.done_event != nullptr) {
                static_cast<void>(hipEventDestroy(slot.done_event));
                slot.done_event = nullptr;
            }
            if (slot.host_ptr != nullptr) {
#ifdef _WIN32
                if (slot.virtual_alloc) {
                    static_cast<void>(hipHostUnregister(slot.host_ptr));
                    VirtualFree(slot.host_ptr, 0u, MEM_RELEASE);
                } else {
                    static_cast<void>(hipHostFree(slot.host_ptr));
                }
#else
                static_cast<void>(hipHostFree(slot.host_ptr));
#endif
                slot.host_ptr = nullptr;
                slot.virtual_alloc = false;
            }
        }
        _slots.clear();
        for (hipEvent_t evt : _event_pool) {
            if (evt != nullptr) {
                static_cast<void>(hipEventDestroy(evt));
            }
        }
        _event_pool.clear();
        if (_marker_device_ptr != nullptr) {
            static_cast<void>(hipFree(_marker_device_ptr));
            _marker_device_ptr = nullptr;
            _marker_host_ptr = nullptr;
        }
    }
}

void HIPDStorageStream::detach_ext() noexcept {
    std::lock_guard lck{_mtx};
    _ext_alive = false;
    _ext = nullptr;
}

void HIPDStorageStream::_init_ring(size_t requested_staging_bytes) noexcept {
    size_t ring_slots = std::clamp<size_t>(
        hip_dstorage_detail::parse_env_size("LUISA_HIP_DSTORAGE_RING_SLOTS", 2u),
        2u, 8u);
    size_t slot_kb = hip_dstorage_detail::parse_env_size("LUISA_HIP_DSTORAGE_SLOT_KB", 0u);
    if (slot_kb > 0u) {
        _slot_size = std::max<size_t>(slot_kb * 1024u, 65536u);
    } else if (requested_staging_bytes >= 32ull * 1024ull * 1024ull) {
        // Default 2 x 16 MiB = 32 MiB balances large sequential burst DMA and compact ring overhead.
        _slot_size = 16ull * 1024ull * 1024ull;
    } else if (requested_staging_bytes >= 16ull * 1024ull * 1024ull) {
        _slot_size = 8ull * 1024ull * 1024ull;
    } else {
        const size_t min_ring = 65536u * ring_slots;
        const size_t total = std::max(requested_staging_bytes, min_ring);
        _slot_size = hip_dstorage_detail::align_up(total / ring_slots, 4096u);
        _slot_size = std::max<size_t>(_slot_size, 65536u);
    }
    _ring_slot_count = ring_slots;

    const unsigned int flags =
        hipHostMallocMapped | (_write_combined_staging ? hipHostMallocWriteCombined : 0u);
    _slots.resize(_ring_slot_count);
    for (auto &slot : _slots) {
        void *ptr = nullptr;
        hipDeviceptr_t dev_ptr{};
#ifdef _WIN32
        if (_slot_alloc_mode == SlotAllocMode::VirtualAllocRegister) {
            ptr = VirtualAlloc(nullptr, _slot_size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if (ptr != nullptr) {
                if (hipHostRegister(ptr, _slot_size, hipHostRegisterMapped) == hipSuccess &&
                    hipHostGetDevicePointer(&dev_ptr, ptr, 0u) == hipSuccess) {
                    slot.virtual_alloc = true;
                } else {
                    static_cast<void>(hipGetLastError());
                    static_cast<void>(hipHostUnregister(ptr));
                    VirtualFree(ptr, 0u, MEM_RELEASE);
                    ptr = nullptr;
                    dev_ptr = nullptr;
                }
            }
        }
#endif
        if (ptr == nullptr) {
            LUISA_CHECK_HIP(hipHostMalloc(&ptr, _slot_size, flags));
            LUISA_CHECK_HIP(hipHostGetDevicePointer(&dev_ptr, ptr, 0u));
            slot.virtual_alloc = false;
        }
        slot.host_ptr = static_cast<std::byte *>(ptr);
        slot.device_ptr = dev_ptr;
        if (_marker_mode == MarkerMode::Event) {
            LUISA_CHECK_HIP(hipEventCreateWithFlags(&slot.done_event, hipEventDisableTiming));
        }
    }
    const char *marker_name =
        _marker_mode == MarkerMode::Write64
            ? "write64"
            : (_marker_mode == MarkerMode::HostFunc ? "hostfunc" : "event");
    LUISA_INFO(
        "HIP DirectStorage stream created: ring = {} x {} byte(s), "
        "staging_mem = {}, slot_alloc = {}, copy_mode = {}, copy_threads = {}, "
        "marker = {}, direct_min_kb = {}.",
        _ring_slot_count, _slot_size,
        _write_combined_staging ? "wc" : "cached",
        (_slots.empty() || !_slots.front().virtual_alloc) ? "malloc" : "valloc",
        _copy_mode == CopyMode::DtoD ? "dtod" : "htod",
        _copy_threads,
        marker_name,
        _direct_min_bytes / 1024u);
}

hipEvent_t HIPDStorageStream::_acquire_event_locked() noexcept {
    if (!_event_pool.empty()) {
        hipEvent_t evt = _event_pool.back();
        _event_pool.pop_back();
        return evt;
    }
    hipEvent_t evt{};
    LUISA_CHECK_HIP(hipEventCreateWithFlags(&evt, hipEventDisableTiming));
    return evt;
}

void HIPDStorageStream::_release_event_locked(hipEvent_t evt) noexcept {
    if (evt == nullptr) { return; }
    if (_event_pool.size() < 64u) {
        _event_pool.push_back(evt);
    } else {
        static_cast<void>(hipEventDestroy(evt));
    }
}

void HIPDStorageStream::_emit_marker_locked(
    hipStream_t s, uint64_t &out_seq, hipEvent_t &out_evt) noexcept {
    if (_marker_mode == MarkerMode::Write64 && _marker_device_ptr != nullptr) {
        out_seq = ++_submitted_seq;
        out_evt = nullptr;
        LUISA_CHECK_HIP(hipStreamWriteValue64(s, _marker_device_ptr, out_seq, 0u));
        return;
    }
    if (_marker_mode == MarkerMode::HostFunc) {
        out_seq = ++_submitted_seq;
        out_evt = nullptr;
        auto *upd = new hip_dstorage_detail::HostFuncMarkerUpdate{
            &_hostfunc_seq, static_cast<int64_t>(out_seq)};
        auto err = hipLaunchHostFunc(s, hip_dstorage_detail::dstorage_hostfunc_marker_cb, upd);
        if (err != hipSuccess) {
            delete upd;
            LUISA_CHECK_HIP(err);
        }
        return;
    }
    out_seq = 0u;
    out_evt = _acquire_event_locked();
    LUISA_CHECK_HIP(hipEventRecord(out_evt, s));
}

bool HIPDStorageStream::_has_marker_completed(uint64_t seq, hipEvent_t evt) const noexcept {
    if (seq > 0u) {
        if (_marker_mode == MarkerMode::Write64 && _marker_host_ptr != nullptr) {
            const int64_t cur =
                std::atomic_ref<int64_t>{*_marker_host_ptr}.load(std::memory_order_acquire);
            return cur >= static_cast<int64_t>(seq);
        }
        if (_marker_mode == MarkerMode::HostFunc) {
            return _hostfunc_seq.load(std::memory_order_acquire) >= static_cast<int64_t>(seq);
        }
    }
    if (evt != nullptr) {
        return hipEventQuery(evt) == hipSuccess;
    }
    return true;
}

void HIPDStorageStream::_wait_marker(uint64_t seq, hipEvent_t evt) const noexcept {
    if (_has_marker_completed(seq, evt)) { return; }
    static_cast<void>(hipStreamQuery(handle()));
    if (_has_marker_completed(seq, evt)) { return; }
    if (seq > 0u &&
        ((_marker_mode == MarkerMode::Write64 && _marker_host_ptr != nullptr) ||
         _marker_mode == MarkerMode::HostFunc)) {
        if (_spin_us > 0u) {
            const auto deadline = std::chrono::steady_clock::now() +
                                  std::chrono::microseconds{_spin_us};
            for (;;) {
                for (uint32_t k = 0u; k < 32u; ++k) { LUISA_INTRIN_PAUSE(); }
                if (_has_marker_completed(seq, evt)) { return; }
                if (std::chrono::steady_clock::now() >= deadline) { break; }
            }
        }
        uint32_t yields = 0u;
        while (!_has_marker_completed(seq, evt)) {
            if ((++yields & 0xffu) == 0u) {
                static_cast<void>(hipStreamQuery(handle()));
            }
            std::this_thread::yield();
        }
        return;
    }
    if (evt != nullptr) {
        _wait_hip_event(evt);
    }
}

void HIPDStorageStream::_wait_hip_event(hipEvent_t evt) const noexcept {
    if (evt == nullptr) { return; }
    if (hipEventQuery(evt) == hipSuccess) { return; }
    static_cast<void>(hipStreamQuery(handle()));
    if (hipEventQuery(evt) == hipSuccess) { return; }
    if (_spin_us > 0u) {
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::microseconds{_spin_us};
        for (;;) {
            for (uint32_t k = 0u; k < 32u; ++k) { LUISA_INTRIN_PAUSE(); }
            if (hipEventQuery(evt) == hipSuccess) { return; }
            if (std::chrono::steady_clock::now() >= deadline) { break; }
        }
    }
    LUISA_CHECK_HIP(hipEventSynchronize(evt));
}

void HIPDStorageStream::_reap_completed_locked() noexcept {
    for (size_t i = 0u; i < _retired_batches.size();) {
        auto &rb = _retired_batches[i];
        if (_has_marker_completed(rb.done_seq, rb.event)) {
            _release_event_locked(rb.event);
            for (const auto *p : rb.pinned) {
                if (p != nullptr) { p->release(); }
            }
            for (const auto *f : rb.files) {
                if (f != nullptr) { f->release(); }
            }
            for (std::byte *h : rb.hip_host_allocs) {
                if (h != nullptr) { static_cast<void>(hipHostFree(h)); }
            }
            _retired_batches[i] = std::move(_retired_batches.back());
            _retired_batches.pop_back();
        } else {
            ++i;
        }
    }
    for (size_t i = 0u; i < _backlog.size();) {
        if (_has_marker_completed(_backlog[i].done_seq, _backlog[i].event)) {
            _release_event_locked(_backlog[i].event);
            _backlog[i] = _backlog.back();
            _backlog.pop_back();
        } else {
            ++i;
        }
    }
}

void HIPDStorageStream::_release_all_retired_locked() noexcept {
    for (auto &rb : _retired_batches) {
        _release_event_locked(rb.event);
        for (const auto *p : rb.pinned) {
            if (p != nullptr) { p->release(); }
        }
        for (const auto *f : rb.files) {
            if (f != nullptr) { f->release(); }
        }
        for (std::byte *h : rb.hip_host_allocs) {
            if (h != nullptr) { static_cast<void>(hipHostFree(h)); }
        }
    }
    _retired_batches.clear();
    for (auto &b : _backlog) {
        _release_event_locked(b.event);
    }
    _backlog.clear();
    for (auto &slot : _slots) {
        slot.submitted = false;
        slot.done_seq = 0u;
        slot.cursor = 0u;
        slot.copy_tasks.clear();
        slot.gpu_ops.clear();
        for (std::byte *p : slot.adhoc_frees) {
            static_cast<void>(hipHostFree(p));
        }
        slot.adhoc_frees.clear();
    }
    for (const auto *p : _pending_retire_pinned) {
        if (p != nullptr) { p->release(); }
    }
    _pending_retire_pinned.clear();
    for (const auto *f : _pending_retire_files) {
        if (f != nullptr) { f->release(); }
    }
    _pending_retire_files.clear();
    for (std::byte *h : _pending_retire_host_allocs) {
        if (h != nullptr) { static_cast<void>(hipHostFree(h)); }
    }
    _pending_retire_host_allocs.clear();
}

HIPDStorageStream::StagingSlot &HIPDStorageStream::_ensure_active_slot_locked() noexcept {
    StagingSlot &slot = _slots[_current_slot];
    if (slot.submitted) {
        _acquire_slot_locked(slot);
    }
    return slot;
}

void HIPDStorageStream::_acquire_slot_locked(StagingSlot &slot) noexcept {
    if (slot.submitted) {
        _wait_marker(slot.done_seq, slot.done_event);
        slot.submitted = false;
        slot.done_seq = 0u;
        slot.cursor = 0u;
        slot.copy_tasks.clear();
        slot.gpu_ops.clear();
        for (std::byte *p : slot.adhoc_frees) {
            static_cast<void>(hipHostFree(p));
        }
        slot.adhoc_frees.clear();
        _reap_completed_locked();
    }
}

void HIPDStorageStream::_materialize_slot_copies_locked(
    StagingSlot &slot, uint64_t cancellation_tag) noexcept {
    if (slot.copy_tasks.empty()) { return; }

    // Sort slot.copy_tasks by source location for sequential file/memory access;
    // safe because every task writes to a disjoint [dst_offset, dst_offset + size) slice.
    if (slot.copy_tasks.size() > 1u) {
        std::sort(slot.copy_tasks.begin(), slot.copy_tasks.end(),
                  [](const hip_dstorage_detail::StagingCopyTask &a,
                     const hip_dstorage_detail::StagingCopyTask &b) noexcept {
                      const bool a_file = (a.file != nullptr);
                      const bool b_file = (b.file != nullptr);
                      if (a_file != b_file) { return a_file > b_file; }
                      if (a_file) {
                          if (a.file != b.file) { return a.file < b.file; }
                          if (a.file_offset != b.file_offset) { return a.file_offset < b.file_offset; }
                      } else if (a.src != b.src) {
                          return a.src < b.src;
                      }
                      return a.dst_offset < b.dst_offset;
                  });
    }

    // Coalesce contiguous file-read / host-copy StagingCopyTasks first!
    luisa::vector<hip_dstorage_detail::StagingCopyTask> merged;
    merged.reserve(slot.copy_tasks.size());
    for (const auto &t : slot.copy_tasks) {
        if (!merged.empty() && !t.row_repack && !merged.back().row_repack) {
            auto &prev = merged.back();
            const bool contiguous_dst = (prev.dst_offset + prev.size == t.dst_offset);
            const bool contiguous_src =
                (prev.src != nullptr && t.src != nullptr && prev.src + prev.size == t.src);
            const bool contiguous_file =
                (prev.file != nullptr && prev.file == t.file &&
                 prev.file_offset + prev.size == t.file_offset);
            if (contiguous_dst && (contiguous_src || contiguous_file)) {
                prev.size += t.size;
                continue;
            }
        }
        merged.push_back(t);
    }

    size_t total_bytes = 0u;
    bool any_row_repack = false;
    for (const auto &t : merged) {
        total_bytes += t.size;
        any_row_repack |= t.row_repack;
    }

    std::atomic<bool> had_io_error{false};
    if (total_bytes < _parallel_threshold || _copy_threads <= 1u || _copy_pool == nullptr || any_row_repack) {
        for (const auto &t : merged) {
            if (!hip_dstorage_detail::execute_single_copy_task(
                    slot.host_ptr, t, 0u, t.size)) {
                had_io_error.store(true, std::memory_order_release);
            }
        }
    } else {
        // Byte-exact partition across workers.
        const uint32_t nw = _copy_pool->thread_count();
        hip_dstorage_detail::WorkerSlice slices[hip_dstorage_detail::kMaxCopyThreads]{};
        size_t task_idx = 0u;
        size_t off_in_task = 0u;
        for (uint32_t w = 0u; w < nw; ++w) {
            const size_t want_start = (total_bytes * w) / nw;
            const size_t want_end = (total_bytes * (w + 1u)) / nw;
            size_t rem = want_end - want_start;
            if (rem == 0u || task_idx >= merged.size()) { continue; }
            slices[w].first_task = task_idx;
            slices[w].first_byte_in_first = off_in_task;
            size_t taken_tasks = 0u;
            size_t last_end = off_in_task;
            while (rem > 0u && task_idx < merged.size()) {
                const size_t avail = merged[task_idx].size - off_in_task;
                const size_t take = std::min(rem, avail);
                last_end = off_in_task + take;
                rem -= take;
                ++taken_tasks;
                if (take == avail) {
                    ++task_idx;
                    off_in_task = 0u;
                } else {
                    off_in_task += take;
                    break;
                }
            }
            slices[w].task_count = taken_tasks;
            slices[w].last_byte_in_last = last_end;
        }
        _copy_pool->run(slot.host_ptr, merged.data(), slices, &had_io_error);
    }

    slot.copy_tasks.clear();
    if (had_io_error.load(std::memory_order_acquire)) {
        _report_error_locked(DStorageErrorCode::IoError, 0, cancellation_tag,
                             "HIP DirectStorage host read failed while populating staging slot.",
                             true);
    }
}

void HIPDStorageStream::_flush_slot_locked(uint64_t cancellation_tag) noexcept {
    StagingSlot &slot = _slots[_current_slot];
    if (slot.copy_tasks.empty() && slot.gpu_ops.empty() && slot.adhoc_frees.empty()) {
        slot.cursor = 0u;
        return;
    }

    _materialize_slot_copies_locked(slot, cancellation_tag);
    _sync_pending_host_waits_locked();

    uint64_t batch_bytes = 0u;
    const uint32_t batch_reqs = static_cast<uint32_t>(slot.gpu_ops.size());
    hipStream_t s = handle();

    // Emit GPU copies, coalescing contiguous Buffer ops!
    for (size_t i = 0u; i < slot.gpu_ops.size();) {
        const auto &op = slot.gpu_ops[i];
        if (op.kind == StagingSlot::GpuCopyOp::Kind::Buffer) {
            size_t run_bytes = op.bytes;
            size_t j = i + 1u;
            while (j < slot.gpu_ops.size() &&
                   slot.gpu_ops[j].kind == StagingSlot::GpuCopyOp::Kind::Buffer) {
                const auto &next = slot.gpu_ops[j];
                const bool same_buf = (op.dst_buffer_handle == next.dst_buffer_handle);
                const bool contig_src = (op.slot_offset + run_bytes == next.slot_offset);
                const bool contig_dst =
                    (reinterpret_cast<uint64_t>(op.dst_buffer_ptr) + run_bytes ==
                     reinterpret_cast<uint64_t>(next.dst_buffer_ptr));
                if (!same_buf || !contig_src || !contig_dst) { break; }
                run_bytes += next.bytes;
                ++j;
            }
            if (run_bytes > 0u) {
                if (_copy_mode == CopyMode::DtoD && slot.device_ptr != nullptr) {
                    auto src_dev = reinterpret_cast<hipDeviceptr_t>(
                        static_cast<std::byte *>(slot.device_ptr) + op.slot_offset);
                    LUISA_CHECK_HIP(hipMemcpyDtoDAsync(op.dst_buffer_ptr, src_dev, run_bytes, s));
                } else {
                    auto err_htod = hipMemcpyHtoDAsync(
                        op.dst_buffer_ptr, slot.host_ptr + op.slot_offset, run_bytes, s);
                    if (err_htod != hipSuccess) {
                        LUISA_WARNING(
                            "hipMemcpyHtoDAsync failed: dst={}, src={}, bytes={}, stream={} ({}: {}).",
                            static_cast<void *>(op.dst_buffer_ptr),
                            static_cast<void *>(slot.host_ptr + op.slot_offset),
                            run_bytes, static_cast<void *>(s),
                            hipGetErrorName(err_htod), hipGetErrorString(err_htod));
                    }
                    LUISA_CHECK_HIP(err_htod);
                }
                batch_bytes += run_bytes;
            }
            i = j;
        } else {
            HIP_MEMCPY3D copy{};
            if (_copy_mode == CopyMode::DtoD && slot.device_ptr != nullptr) {
                copy.srcMemoryType = hipMemoryTypeDevice;
                copy.srcDevice = reinterpret_cast<hipDeviceptr_t>(
                    static_cast<std::byte *>(slot.device_ptr) + op.slot_offset);
            } else {
                copy.srcMemoryType = hipMemoryTypeHost;
                copy.srcHost = slot.host_ptr + op.slot_offset;
            }
            copy.srcPitch = op.dst_pitch;
            copy.srcHeight = op.dst_height;
            copy.dstMemoryType = hipMemoryTypeArray;
            copy.dstArray = op.dst_array;
            copy.dstXInBytes = op.dst_offset.x;
            copy.dstY = op.dst_offset.y;
            copy.dstZ = op.dst_offset.z;
            copy.WidthInBytes = op.dst_pitch;
            copy.Height = op.dst_extent.y;
            copy.Depth = op.dst_extent.z;
            LUISA_CHECK_HIP(hipDrvMemcpy3DAsync(&copy, s));
            batch_bytes += op.bytes;
            ++i;
        }
    }

    slot.gpu_ops.clear();
    uint64_t slot_seq = 0u;
    hipEvent_t backlog_evt = nullptr;
    if (_marker_mode == MarkerMode::Event) {
        LUISA_CHECK_HIP(hipEventRecord(slot.done_event, s));
        slot.done_seq = 0u;
        if (batch_reqs > 0u) {
            backlog_evt = _acquire_event_locked();
            LUISA_CHECK_HIP(hipEventRecord(backlog_evt, s));
        }
    } else {
        hipEvent_t unused_evt = nullptr;
        _emit_marker_locked(s, slot_seq, unused_evt);
        slot.done_seq = slot_seq;
    }
    slot.submitted = true;
    slot.cursor = 0u;

    if (batch_reqs > 0u) {
        _backlog.push_back(BacklogBatch{slot_seq, backlog_evt, batch_bytes, batch_reqs});
    }
    if (_flush_per_slot) {
        static_cast<void>(hipStreamQuery(s));
    }

    _current_slot = (_current_slot + 1u) % _ring_slot_count;
}

void HIPDStorageStream::_flush_direct_ops_locked() noexcept {
    if (_pending_direct_ops.empty() &&
        _pending_retire_pinned.empty() &&
        _pending_retire_files.empty() &&
        _pending_retire_host_allocs.empty()) {
        return;
    }

    _sync_pending_host_waits_locked();

    hipStream_t s = handle();
    uint64_t batch_bytes = 0u;
    const uint32_t batch_reqs = static_cast<uint32_t>(_pending_direct_ops.size());

    for (size_t i = 0u; i < _pending_direct_ops.size();) {
        const auto &op = _pending_direct_ops[i];
        if (op.kind == DirectCopyOp::Kind::Buffer) {
            size_t run_bytes = op.bytes;
            size_t j = i + 1u;
            while (j < _pending_direct_ops.size() &&
                   _pending_direct_ops[j].kind == DirectCopyOp::Kind::Buffer) {
                const auto &next = _pending_direct_ops[j];
                const bool same_buf = (op.dst_buffer_handle == next.dst_buffer_handle);
                const bool contig_src = (op.src_host_ptr + run_bytes == next.src_host_ptr);
                const bool contig_dst =
                    (reinterpret_cast<uint64_t>(op.dst_buffer_ptr) + run_bytes ==
                     reinterpret_cast<uint64_t>(next.dst_buffer_ptr));
                if (!same_buf || !contig_src || !contig_dst) { break; }
                run_bytes += next.bytes;
                ++j;
            }
            if (run_bytes > 0u) {
                if (_copy_mode == CopyMode::DtoD && op.src_device_ptr != nullptr) {
                    LUISA_CHECK_HIP(hipMemcpyDtoDAsync(
                        op.dst_buffer_ptr, op.src_device_ptr, run_bytes, s));
                } else {
                    LUISA_CHECK_HIP(hipMemcpyHtoDAsync(
                        op.dst_buffer_ptr, const_cast<std::byte *>(op.src_host_ptr), run_bytes, s));
                }
                batch_bytes += run_bytes;
            }
            i = j;
        } else {
            HIP_MEMCPY3D copy{};
            if (_copy_mode == CopyMode::DtoD && op.src_device_ptr != nullptr) {
                copy.srcMemoryType = hipMemoryTypeDevice;
                copy.srcDevice = op.src_device_ptr;
            } else {
                copy.srcMemoryType = hipMemoryTypeHost;
                copy.srcHost = const_cast<std::byte *>(op.src_host_ptr);
            }
            copy.srcPitch = op.dst_pitch;
            copy.srcHeight = op.dst_height;
            copy.dstMemoryType = hipMemoryTypeArray;
            copy.dstArray = op.dst_array;
            copy.dstXInBytes = op.dst_offset.x;
            copy.dstY = op.dst_offset.y;
            copy.dstZ = op.dst_offset.z;
            copy.WidthInBytes = op.dst_pitch;
            copy.Height = op.dst_extent.y;
            copy.Depth = op.dst_extent.z;
            LUISA_CHECK_HIP(hipDrvMemcpy3DAsync(&copy, s));
            batch_bytes += op.bytes;
            ++i;
        }
    }
    _pending_direct_ops.clear();

    const bool has_retire =
        !_pending_retire_pinned.empty() ||
        !_pending_retire_files.empty() ||
        !_pending_retire_host_allocs.empty();
    if (has_retire || batch_reqs > 0u) {
        uint64_t seq = 0u;
        hipEvent_t shared_evt = nullptr;
        _emit_marker_locked(s, seq, shared_evt);
        if (has_retire) {
            RetireBatch rb{};
            rb.done_seq = seq;
            if (shared_evt != nullptr) {
                rb.event = shared_evt;
                shared_evt = nullptr;
            }
            rb.pinned = std::move(_pending_retire_pinned);
            rb.files = std::move(_pending_retire_files);
            rb.hip_host_allocs = std::move(_pending_retire_host_allocs);
            _pending_retire_pinned.clear();
            _pending_retire_files.clear();
            _pending_retire_host_allocs.clear();
            _retired_batches.push_back(std::move(rb));
        }
        if (batch_reqs > 0u) {
            hipEvent_t backlog_evt = nullptr;
            if (_marker_mode == MarkerMode::Event) {
                if (shared_evt != nullptr) {
                    backlog_evt = shared_evt;
                    shared_evt = nullptr;
                } else {
                    backlog_evt = _acquire_event_locked();
                    LUISA_CHECK_HIP(hipEventRecord(backlog_evt, s));
                }
            }
            _backlog.push_back(BacklogBatch{seq, backlog_evt, batch_bytes, batch_reqs});
        }
        if (shared_evt != nullptr) {
            _release_event_locked(shared_evt);
        }
        if (_flush_per_slot) {
            static_cast<void>(hipStreamQuery(s));
        }
    }
}

void HIPDStorageStream::_sync_pending_host_waits_locked() noexcept {
    for (const auto &w : _pending_host_waits) {
        if (w.event != nullptr) {
            w.event->synchronize(w.value);
        }
    }
    _pending_host_waits.clear();
}

bool HIPDStorageStream::_is_cancelled_locked(uint64_t tag) const noexcept {
    for (const auto &rule : _cancel_rules) {
        if ((tag & rule.mask) == rule.value) { return true; }
    }
    return false;
}

void HIPDStorageStream::_report_error_locked(
    DStorageErrorCode code, int64_t native_code,
    uint64_t tag, luisa::string message, bool fatal_without_callback) noexcept {
    if (_error_callback) {
        DStorageErrorRecord rec{
            .code = code,
            .failure_count = 1u,
            .native_error_code = native_code,
            .cancellation_tag = tag,
            .message = message};
        _last_error = rec;
        _error_callback(rec);
        return;
    }
    _last_error = DStorageErrorRecord{
        .code = code,
        .failure_count = 1u,
        .native_error_code = native_code,
        .cancellation_tag = tag,
        .message = message};
    if (fatal_without_callback) {
        LUISA_ERROR_WITH_LOCATION("HIP DirectStorage error: {}", message);
    }
}

void HIPDStorageStream::_execute_read_locked(
    const DStorageReadCommand::Source &source,
    const DStorageReadCommand::Request &request,
    DStorageCompression compression,
    uint64_t cancellation_tag,
    bool can_direct,
    bool preserve_fifo) noexcept {
    if (_is_cancelled_locked(cancellation_tag)) {
        _report_error_locked(
            DStorageErrorCode::Cancelled, 0, cancellation_tag,
            "HIP DirectStorage request was cancelled by stream filter.", false);
        return;
    }

    if (compression != DStorageCompression::None &&
        compression != DStorageCompression::GDeflate) {
        _report_error_locked(
            DStorageErrorCode::Unsupported, 0, cancellation_tag,
            luisa::format("HIP DirectStorage cannot decompress unsupported compression algorithm {}.",
                          luisa::to_underlying(compression)),
            true);
        return;
    }

    if (luisa::holds_alternative<DStorageReadCommand::SparseTileRequest>(request)) {
        _report_error_locked(
            DStorageErrorCode::Unsupported, 0, cancellation_tag,
            "HIP DirectStorage does not support sparse texture destinations.", true);
        return;
    }

    // Resolve and bounds-check source.
    const HIPDStorageFile *src_file = nullptr;
    const HIPDStoragePinnedMemory *src_mem = nullptr;
    uint64_t src_offset = 0u;
    size_t src_size = 0u;
    size_t src_capacity = 0u;

    if (luisa::holds_alternative<DStorageReadCommand::FileSource>(source)) {
        const auto &fs = luisa::get<DStorageReadCommand::FileSource>(source);
        if (fs.handle == invalid_resource_handle || fs.handle == 0u) {
            _report_error_locked(DStorageErrorCode::FileNotFound, 0, cancellation_tag,
                                 "Invalid DirectStorage FileSource handle.", true);
            return;
        }
        src_file = reinterpret_cast<const HIPDStorageFile *>(fs.handle);
        src_offset = fs.offset_bytes;
        src_size = fs.size_bytes;
        src_capacity = src_file->size_bytes();
    } else {
        const auto &ms = luisa::get<DStorageReadCommand::MemorySource>(source);
        if (ms.handle == invalid_resource_handle || ms.handle == 0u) {
            _report_error_locked(DStorageErrorCode::OutOfRange, 0, cancellation_tag,
                                 "Invalid DirectStorage MemorySource handle.", true);
            return;
        }
        src_mem = reinterpret_cast<const HIPDStoragePinnedMemory *>(ms.handle);
        src_offset = ms.offset_bytes;
        src_size = ms.size_bytes;
        src_capacity = src_mem->size_bytes();
    }

    if (src_offset > src_capacity || src_size > src_capacity - src_offset) {
        _report_error_locked(
            DStorageErrorCode::OutOfRange, 0, cancellation_tag,
            luisa::format("DirectStorage read range [{}..{}) exceeds source size {}.",
                          src_offset, src_offset + src_size, src_capacity),
            true);
        return;
    }

    // Validate request geometry & compute required destination/source size.
    auto req_src_bytes = [&]() noexcept -> size_t {
        return luisa::visit(
            []<typename T>(const T &r) noexcept -> size_t {
                if constexpr (std::is_same_v<T, DStorageReadCommand::TextureRequest>) {
                    return dstorage_texture_source_size(
                        r.storage, uint3{r.size[0], r.size[1], r.size[2]},
                        r.layout, r.row_pitch_bytes, r.slice_pitch_bytes);
                } else if constexpr (std::is_same_v<T, DStorageReadCommand::MultiSubresourceTextureRequest>) {
                    return dstorage_multi_subresource_source_size(
                        r.storage, uint3{r.base_size[0], r.base_size[1], r.base_size[2]},
                        r.first_level, r.level_count, r.layout);
                } else if constexpr (std::is_same_v<T, DStorageReadCommand::SparseTileRequest>) {
                    return 0u;
                } else {
                    return r.size_bytes;
                }
            },
            request);
    }();

    if (req_src_bytes == 0u || src_size == 0u) { return; }

    // Validate TextureRequest / MultiSubresourceTextureRequest before executing.
    if (luisa::holds_alternative<DStorageReadCommand::TextureRequest>(request)) {
        const auto &tr = luisa::get<DStorageReadCommand::TextureRequest>(request);
        auto *tex = reinterpret_cast<HIPTexture *>(tr.handle);
        if (tr.handle == invalid_resource_handle || tex == nullptr || tr.level >= tex->levels()) {
            _report_error_locked(DStorageErrorCode::OutOfRange, 0, cancellation_tag,
                                 "Invalid DirectStorage TextureRequest handle or mip level.", true);
            return;
        }
        const uint3 tex_size = tex->size();
        const uint3 mip_ext{
            std::max(1u, tr.level >= 32u ? 1u : tex_size.x >> tr.level),
            std::max(1u, tr.level >= 32u ? 1u : tex_size.y >> tr.level),
            tex->dimension() == 2u ? 1u : std::max(1u, tr.level >= 32u ? 1u : tex_size.z >> tr.level)};
        if (tr.offset[0] + tr.size[0] > mip_ext.x ||
            tr.offset[1] + tr.size[1] > mip_ext.y ||
            tr.offset[2] + tr.size[2] > mip_ext.z) {
            _report_error_locked(DStorageErrorCode::OutOfRange, 0, cancellation_tag,
                                 "DirectStorage TextureRequest region out of mip bounds.", true);
            return;
        }
        const uint2 blk = dstorage_texture_block_size(tr.storage);
        if ((blk.x > 1u && (tr.offset[0] % blk.x) != 0u) ||
            (blk.y > 1u && (tr.offset[1] % blk.y) != 0u)) {
            _report_error_locked(DStorageErrorCode::OutOfRange, 0, cancellation_tag,
                                 "DirectStorage block-compressed TextureRequest offset not block-aligned.",
                                 true);
            return;
        }
        const size_t tight_row = dstorage_texture_tight_row_pitch(tr.storage, tr.size[0]);
        const size_t row_cnt = dstorage_texture_row_count(tr.storage, tr.size[1]);
        const size_t eff_row = dstorage_texture_effective_row_pitch(
            tr.storage, tr.size[0], tr.layout, tr.row_pitch_bytes);
        const size_t eff_slice = dstorage_texture_effective_slice_pitch(
            tr.storage, uint2{tr.size[0], tr.size[1]}, tr.layout,
            tr.row_pitch_bytes, tr.slice_pitch_bytes);
        if (eff_row < tight_row || eff_slice < eff_row * row_cnt) {
            _report_error_locked(DStorageErrorCode::OutOfRange, 0, cancellation_tag,
                                 "DirectStorage TextureRequest custom pitch smaller than tight footprint.",
                                 true);
            return;
        }
    } else if (luisa::holds_alternative<DStorageReadCommand::BufferRequest>(request)) {
        const auto &br = luisa::get<DStorageReadCommand::BufferRequest>(request);
        auto *buf = reinterpret_cast<const HIPBuffer *>(br.handle);
        if (br.handle == invalid_resource_handle || buf == nullptr ||
            br.offset_bytes > buf->size_bytes() ||
            br.size_bytes > buf->size_bytes() - br.offset_bytes) {
            _report_error_locked(DStorageErrorCode::OutOfRange, 0, cancellation_tag,
                                 "DirectStorage BufferRequest out of destination buffer bounds.", true);
            return;
        }
    } else if (luisa::holds_alternative<DStorageReadCommand::MultiSubresourceTextureRequest>(request)) {
        const auto &mr = luisa::get<DStorageReadCommand::MultiSubresourceTextureRequest>(request);
        auto *tex = reinterpret_cast<HIPTexture *>(mr.handle);
        if (mr.handle == invalid_resource_handle || tex == nullptr ||
            mr.first_level + mr.level_count > tex->levels()) {
            _report_error_locked(DStorageErrorCode::OutOfRange, 0, cancellation_tag,
                                 "DirectStorage MultiSubresourceTextureRequest level out of range.",
                                 true);
            return;
        }
    }

    // Helper: issue uncompressed memory-pointer -> Request transfers (either via staging ring or ad-hoc pinned host).
    auto enqueue_uncompressed_memory_to_request =
        [&](const std::byte *uncomp_ptr, size_t uncomp_size,
            const HIPDStoragePinnedMemory *opt_pinned,
            const HIPDStorageFile *opt_file,
            std::byte *adhoc_hip_host_alloc) noexcept {
            const size_t xfer = std::min(uncomp_size, req_src_bytes);
            if (xfer == 0u) {
                if (adhoc_hip_host_alloc != nullptr) {
                    static_cast<void>(hipHostFree(adhoc_hip_host_alloc));
                }
                return;
            }

            if (luisa::holds_alternative<DStorageReadCommand::MemoryRequest>(request)) {
                const auto &mr = luisa::get<DStorageReadCommand::MemoryRequest>(request);
                _sync_pending_host_waits_locked();
                if (!_pending_direct_ops.empty()) {
                    _flush_direct_ops_locked();
                }
                _flush_slot_locked(cancellation_tag);
                if (uncomp_ptr != nullptr) {
                    std::memcpy(mr.data, uncomp_ptr, xfer);
                } else if (src_file != nullptr) {
                    if (!src_file->read(src_offset, xfer, mr.data)) {
                        _report_error_locked(DStorageErrorCode::IoError, 0, cancellation_tag,
                                             "HIP DirectStorage file->memory read failed.", true);
                    }
                }
                if (adhoc_hip_host_alloc != nullptr) {
                    static_cast<void>(hipHostFree(adhoc_hip_host_alloc));
                }
                return;
            }

            // Can we submit zero-copy direct without staging?
            const bool is_mem_or_file_direct =
                can_direct &&
                ((opt_pinned != nullptr && opt_pinned->can_direct_copy()) ||
                 (opt_file != nullptr && opt_file->can_direct_copy()) ||
                 (adhoc_hip_host_alloc != nullptr)) &&
                uncomp_ptr != nullptr;

            auto make_dev_ptr = [&](const std::byte *host_p) noexcept -> hipDeviceptr_t {
                if (adhoc_hip_host_alloc != nullptr) {
                    hipDeviceptr_t d{};
                    if (hipHostGetDevicePointer(&d, const_cast<std::byte *>(host_p), 0u) == hipSuccess) {
                        return d;
                    }
                    return nullptr;
                }
                if (opt_pinned != nullptr && opt_pinned->can_direct_copy()) {
                    const size_t delta = static_cast<size_t>(host_p - opt_pinned->host_ptr());
                    return reinterpret_cast<hipDeviceptr_t>(
                        static_cast<std::byte *>(opt_pinned->device_ptr()) + delta);
                }
                if (opt_file != nullptr && opt_file->can_direct_copy()) {
                    const size_t delta = static_cast<size_t>(host_p - opt_file->mapped_data());
                    return reinterpret_cast<hipDeviceptr_t>(
                        static_cast<std::byte *>(opt_file->device_ptr()) + delta);
                }
                return nullptr;
            };

            bool adhoc_retained = false;
            auto retain_source_for_direct = [&]() noexcept {
                if (opt_pinned != nullptr) {
                    if (std::find(_pending_retire_pinned.begin(),
                                  _pending_retire_pinned.end(),
                                  opt_pinned) == _pending_retire_pinned.end()) {
                        opt_pinned->retain();
                        _pending_retire_pinned.push_back(opt_pinned);
                    }
                } else if (opt_file != nullptr) {
                    if (std::find(_pending_retire_files.begin(),
                                  _pending_retire_files.end(),
                                  opt_file) == _pending_retire_files.end()) {
                        opt_file->retain();
                        _pending_retire_files.push_back(opt_file);
                    }
                } else if (adhoc_hip_host_alloc != nullptr) {
                    if (std::find(_pending_retire_host_allocs.begin(),
                                  _pending_retire_host_allocs.end(),
                                  adhoc_hip_host_alloc) == _pending_retire_host_allocs.end()) {
                        _pending_retire_host_allocs.push_back(adhoc_hip_host_alloc);
                    }
                    adhoc_retained = true;
                }
            };

            if (luisa::holds_alternative<DStorageReadCommand::BufferRequest>(request)) {
                const auto &br = luisa::get<DStorageReadCommand::BufferRequest>(request);
                auto *buf = reinterpret_cast<const HIPBuffer *>(br.handle);
                auto dst_binding = buf->binding(br.offset_bytes, xfer);

                const bool use_direct = is_mem_or_file_direct && (xfer >= _direct_min_bytes);
                if (use_direct) {
                    if (preserve_fifo) { _flush_slot_locked(cancellation_tag); }
                    retain_source_for_direct();
                    _pending_direct_ops.push_back(DirectCopyOp{
                        .kind = DirectCopyOp::Kind::Buffer,
                        .src_host_ptr = uncomp_ptr,
                        .src_device_ptr = make_dev_ptr(uncomp_ptr),
                        .bytes = xfer,
                        .dst_buffer_handle = br.handle,
                        .dst_buffer_ptr = dst_binding.ptr});
                    return;
                }
                if (preserve_fifo && !_pending_direct_ops.empty()) {
                    _flush_direct_ops_locked();
                }

                // Stream chunk-by-chunk into staging ring slots.
                size_t done = 0u;
                while (done < xfer) {
                    StagingSlot &slot = _ensure_active_slot_locked();
                    if (slot.cursor == _slot_size) {
                        _flush_slot_locked(cancellation_tag);
                        continue;
                    }
                    const size_t take = std::min(xfer - done, _slot_size - slot.cursor);
                    slot.copy_tasks.push_back(hip_dstorage_detail::StagingCopyTask{
                        .src = uncomp_ptr ? (uncomp_ptr + done) : nullptr,
                        .file = uncomp_ptr ? nullptr : const_cast<HIPDStorageFile *>(src_file),
                        .file_offset = uncomp_ptr ? 0u : (src_offset + done),
                        .dst_offset = slot.cursor,
                        .size = take});
                    slot.gpu_ops.push_back(StagingSlot::GpuCopyOp{
                        .kind = StagingSlot::GpuCopyOp::Kind::Buffer,
                        .slot_offset = slot.cursor,
                        .bytes = take,
                        .dst_buffer_handle = br.handle,
                        .dst_buffer_ptr = reinterpret_cast<hipDeviceptr_t>(
                            static_cast<std::byte *>(dst_binding.ptr) + done)});
                    slot.cursor += take;
                    done += take;
                }
                if (adhoc_hip_host_alloc != nullptr) {
                    static_cast<void>(hipHostFree(adhoc_hip_host_alloc));
                }
                return;
            }

            // Enqueue one Texture sub-level copy from [local_off .. +level_src_bytes).
            auto emit_texture_region =
                [&](HIPTexture *tex, uint32_t level, PixelStorage storage,
                    uint3 offset, uint3 size, DStorageTextureLayout layout,
                    uint32_t custom_row_pitch, uint32_t custom_slice_pitch,
                    uint64_t rel_src_off, size_t max_avail_bytes) noexcept {
                    if (size.x == 0u || size.y == 0u || size.z == 0u) { return; }
                    hipArray_t dst_arr = tex->level(level);
                    const uint2 blk = dstorage_texture_block_size(storage);
                    const size_t blk_bytes = dstorage_texture_tight_row_pitch(storage, blk.x);
                    const size_t tight_row = dstorage_texture_tight_row_pitch(storage, size.x);
                    const size_t row_count = dstorage_texture_row_count(storage, size.y);
                    const size_t eff_row = dstorage_texture_effective_row_pitch(
                        storage, size.x, layout, custom_row_pitch);
                    const size_t eff_slice = dstorage_texture_effective_slice_pitch(
                        storage, uint2{size.x, size.y}, layout,
                        custom_row_pitch, custom_slice_pitch);
                    const size_t needed_src = eff_slice * static_cast<size_t>(size.z);
                    const size_t bounded_src = std::min(needed_src, max_avail_bytes);
                    const bool is_tight = (eff_row == tight_row) &&
                                          (eff_slice == tight_row * row_count);

                    // Direct fast path when tight, source is pinned/adhoc-host, and >= _direct_min_bytes!
                    const bool use_direct =
                        is_mem_or_file_direct && is_tight &&
                        (bounded_src == tight_row * row_count * size.z) &&
                        (bounded_src >= _direct_min_bytes);
                    if (use_direct) {
                        if (preserve_fifo) { _flush_slot_locked(cancellation_tag); }
                        retain_source_for_direct();
                        const std::byte *ptr = uncomp_ptr + rel_src_off;
                        _pending_direct_ops.push_back(DirectCopyOp{
                            .kind = DirectCopyOp::Kind::Texture,
                            .src_host_ptr = ptr,
                            .src_device_ptr = make_dev_ptr(ptr),
                            .bytes = bounded_src,
                            .dst_array = dst_arr,
                            .dst_pitch = tight_row,
                            .dst_height = row_count,
                            .dst_offset = uint3{(offset.x / blk.x) * static_cast<uint32_t>(blk_bytes),
                                                offset.y / blk.y,
                                                offset.z},
                            .dst_extent = uint3{static_cast<uint32_t>(tight_row),
                                                static_cast<uint32_t>(row_count),
                                                size.z}});
                        return;
                    }
                    if (preserve_fifo && !_pending_direct_ops.empty()) {
                        _flush_direct_ops_locked();
                    }

                    // Split into row/plane chunks fitting _slot_size.
                    const size_t slot_cap = _slot_size;
                    const size_t max_rows = std::max<size_t>(1u, slot_cap / std::max<size_t>(1u, tight_row));
                    size_t y_blk = 0u;
                    for (uint32_t z = 0u; z < size.z;) {
                        size_t chunk_z = 1u;
                        size_t chunk_rows = row_count - y_blk;
                        if (row_count <= max_rows && is_tight) {
                            const size_t planes = std::max<size_t>(1u, max_rows / std::max<size_t>(1u, row_count));
                            chunk_z = std::min<size_t>(planes, static_cast<size_t>(size.z - z));
                            chunk_rows = row_count;
                        } else {
                            chunk_z = 1u;
                            chunk_rows = std::min<size_t>(max_rows, row_count - y_blk);
                        }

                        const size_t dst_bytes = tight_row * chunk_rows * chunk_z;
                        if (dst_bytes > slot_cap) {
                            // Extremely wide single row (> slot_cap): flush slot to preserve stream order, then direct ad-hoc host copy.
                            _flush_slot_locked(cancellation_tag);
                            void *wide_raw = nullptr;
                            LUISA_CHECK_HIP(hipHostMalloc(&wide_raw, dst_bytes, hipHostMallocMapped));
                            auto *wide_ptr = static_cast<std::byte *>(wide_raw);
                            const uint64_t chunk_src_off =
                                rel_src_off + static_cast<uint64_t>(z) * eff_slice +
                                static_cast<uint64_t>(y_blk) * eff_row;
                            hip_dstorage_detail::StagingCopyTask wide_task{
                                .src = uncomp_ptr ? (uncomp_ptr + chunk_src_off) : nullptr,
                                .file = uncomp_ptr ? nullptr : const_cast<HIPDStorageFile *>(src_file),
                                .file_offset = uncomp_ptr ? 0u : (src_offset + chunk_src_off),
                                .dst_offset = 0u,
                                .size = dst_bytes,
                                .row_count = chunk_rows,
                                .tight_row_bytes = tight_row,
                                .src_row_pitch = eff_row,
                                .src_slice_pitch = eff_slice,
                                .depth = static_cast<uint32_t>(chunk_z),
                                .row_repack = !is_tight};
                            if (!hip_dstorage_detail::execute_single_copy_task(
                                    wide_ptr, wide_task, 0u, dst_bytes)) {
                                _report_error_locked(DStorageErrorCode::IoError, 0, cancellation_tag,
                                                     "HIP DirectStorage wide texture row read failed.", true);
                            }
                            HIP_MEMCPY3D copy{};
                            copy.srcMemoryType = hipMemoryTypeHost;
                            copy.srcHost = wide_ptr;
                            copy.srcPitch = tight_row;
                            copy.srcHeight = chunk_rows;
                            copy.dstMemoryType = hipMemoryTypeArray;
                            copy.dstArray = dst_arr;
                            copy.dstXInBytes = (offset.x / blk.x) * blk_bytes;
                            copy.dstY = (offset.y / blk.y) + y_blk;
                            copy.dstZ = offset.z + z;
                            copy.WidthInBytes = tight_row;
                            copy.Height = chunk_rows;
                            copy.Depth = static_cast<unsigned int>(chunk_z);
                            _sync_pending_host_waits_locked();
                            LUISA_CHECK_HIP(hipDrvMemcpy3DAsync(&copy, handle()));
                            uint64_t wide_seq = 0u;
                            hipEvent_t wide_evt = nullptr;
                            _emit_marker_locked(handle(), wide_seq, wide_evt);
                            RetireBatch wide_rb{};
                            wide_rb.done_seq = wide_seq;
                            wide_rb.event = wide_evt;
                            wide_rb.hip_host_allocs.push_back(wide_ptr);
                            _retired_batches.push_back(std::move(wide_rb));
                        } else {
                            for (;;) {
                                StagingSlot &slot = _ensure_active_slot_locked();
                                if (slot.cursor + dst_bytes <= _slot_size) {
                                    const uint64_t chunk_src_off =
                                        rel_src_off + static_cast<uint64_t>(z) * eff_slice +
                                        static_cast<uint64_t>(y_blk) * eff_row;
                                    slot.copy_tasks.push_back(hip_dstorage_detail::StagingCopyTask{
                                        .src = uncomp_ptr ? (uncomp_ptr + chunk_src_off) : nullptr,
                                        .file = uncomp_ptr ? nullptr : const_cast<HIPDStorageFile *>(src_file),
                                        .file_offset = uncomp_ptr ? 0u : (src_offset + chunk_src_off),
                                        .dst_offset = slot.cursor,
                                        .size = dst_bytes,
                                        .row_count = chunk_rows,
                                        .tight_row_bytes = tight_row,
                                        .src_row_pitch = eff_row,
                                        .src_slice_pitch = eff_slice,
                                        .depth = static_cast<uint32_t>(chunk_z),
                                        .row_repack = !is_tight});
                                    slot.gpu_ops.push_back(StagingSlot::GpuCopyOp{
                                        .kind = StagingSlot::GpuCopyOp::Kind::Texture,
                                        .slot_offset = slot.cursor,
                                        .bytes = dst_bytes,
                                        .dst_array = dst_arr,
                                        .dst_pitch = tight_row,
                                        .dst_height = chunk_rows,
                                        .dst_offset = uint3{(offset.x / blk.x) * static_cast<uint32_t>(blk_bytes),
                                                            (offset.y / blk.y) + static_cast<uint32_t>(y_blk),
                                                            offset.z + z},
                                        .dst_extent = uint3{static_cast<uint32_t>(tight_row),
                                                            static_cast<uint32_t>(chunk_rows),
                                                            static_cast<uint32_t>(chunk_z)}});
                                    slot.cursor += dst_bytes;
                                    break;
                                }
                                _flush_slot_locked(cancellation_tag);
                            }
                        }

                        if (chunk_rows == row_count && is_tight) {
                            z += static_cast<uint32_t>(chunk_z);
                            y_blk = 0u;
                        } else {
                            y_blk += chunk_rows;
                            if (y_blk >= row_count) {
                                y_blk = 0u;
                                ++z;
                            }
                        }
                    }
                };

            if (luisa::holds_alternative<DStorageReadCommand::TextureRequest>(request)) {
                const auto &tr = luisa::get<DStorageReadCommand::TextureRequest>(request);
                auto *tex = reinterpret_cast<HIPTexture *>(tr.handle);
                emit_texture_region(
                    tex, tr.level, tr.storage,
                    uint3{tr.offset[0], tr.offset[1], tr.offset[2]},
                    uint3{tr.size[0], tr.size[1], tr.size[2]},
                    tr.layout, tr.row_pitch_bytes, tr.slice_pitch_bytes,
                    0u, xfer);
            } else if (luisa::holds_alternative<DStorageReadCommand::MultiSubresourceTextureRequest>(request)) {
                const auto &mr = luisa::get<DStorageReadCommand::MultiSubresourceTextureRequest>(request);
                auto *tex = reinterpret_cast<HIPTexture *>(mr.handle);
                uint64_t cur_rel = 0u;
                for (uint32_t li = 0u; li < mr.level_count; ++li) {
                    const uint32_t lvl = mr.first_level + li;
                    const uint3 msz{
                        std::max(1u, lvl >= 32u ? 1u : mr.base_size[0] >> lvl),
                        std::max(1u, lvl >= 32u ? 1u : mr.base_size[1] >> lvl),
                        std::max(1u, lvl >= 32u ? 1u : mr.base_size[2] >> lvl)};
                    const size_t level_bytes = dstorage_texture_source_size(
                        mr.storage, msz, mr.layout, 0u, 0u);
                    if (cur_rel >= xfer) { break; }
                    const size_t avail = std::min(level_bytes, xfer - static_cast<size_t>(cur_rel));
                    emit_texture_region(
                        tex, lvl, mr.storage,
                        uint3{0u, 0u, 0u}, msz,
                        mr.layout, 0u, 0u, cur_rel, avail);
                    cur_rel += level_bytes;
                }
            }
            if (!adhoc_retained && adhoc_hip_host_alloc != nullptr) {
                static_cast<void>(hipHostFree(adhoc_hip_host_alloc));
            }
        };

    // Uncompressed path
    if (compression == DStorageCompression::None) {
        if (src_mem != nullptr) {
            enqueue_uncompressed_memory_to_request(
                src_mem->host_ptr() + src_offset, src_size, src_mem, nullptr, nullptr);
        } else if (src_file->mapped_data() != nullptr) {
            enqueue_uncompressed_memory_to_request(
                src_file->mapped_data() + src_offset, src_size, nullptr, src_file, nullptr);
        } else {
            enqueue_uncompressed_memory_to_request(
                nullptr, src_size, nullptr, src_file, nullptr);
        }
        return;
    }

    // Compressed GDeflate path
    luisa::vector<std::byte> comp_bounce;
    const std::byte *comp_ptr = nullptr;
    if (src_mem != nullptr) {
        comp_ptr = src_mem->host_ptr() + src_offset;
    } else if (src_file->mapped_data() != nullptr) {
        comp_ptr = src_file->mapped_data() + src_offset;
    } else {
        comp_bounce.resize(src_size);
        if (!src_file->read(src_offset, src_size, comp_bounce.data())) {
            _report_error_locked(DStorageErrorCode::IoError, 0, cancellation_tag,
                                 "Failed to read compressed GDeflate payload from file.", true);
            return;
        }
        comp_ptr = comp_bounce.data();
    }

    size_t uncomp_size = 0u;
    uint32_t num_tiles = 0u;
    if (!lc::dstorage_gdeflate::gdeflate_inspect(comp_ptr, src_size, uncomp_size, num_tiles)) {
        _report_error_locked(
            DStorageErrorCode::DecompressionError, 0, cancellation_tag,
            luisa::format("Corrupt or truncated GDeflate payload ({} byte(s), {} tile(s)): "
                          "the container header could not be parsed.",
                          src_size, num_tiles),
            true);
        return;
    }
    if (uncomp_size == 0u) { return; }

    lc::dstorage_gdeflate::GDeflateParallelFor par_for =
        [this](uint32_t tc, const std::function<void(uint32_t)> &body) {
            if (_copy_pool != nullptr && tc > 1u && _copy_threads > 1u) {
                _copy_pool->parallel_for_indices(tc, body);
            } else {
                for (uint32_t i = 0u; i < tc; ++i) { body(i); }
            }
        };

    // Fast path: directly decompress GDeflate straight into destination if MemoryRequest,
    // or directly into a fresh staging slot when uncompressed payload <= _slot_size
    // (or allocate a temporary pinned buffer for large multi-megabyte compressed textures/buffers).
    if (luisa::holds_alternative<DStorageReadCommand::MemoryRequest>(request)) {
        const auto &mr = luisa::get<DStorageReadCommand::MemoryRequest>(request);
        _sync_pending_host_waits_locked();
        if (!_pending_direct_ops.empty()) { _flush_direct_ops_locked(); }
        _flush_slot_locked(cancellation_tag);
        size_t out_size = 0u;
        const size_t cap = std::min(mr.size_bytes, uncomp_size);
        if (mr.size_bytes >= uncomp_size) {
            if (!lc::dstorage_gdeflate::gdeflate_decompress(
                    comp_ptr, src_size, mr.data, mr.size_bytes, out_size, &par_for)) {
                _report_error_locked(DStorageErrorCode::DecompressionError, 0, cancellation_tag,
                                     "GDeflate decompression into host MemoryRequest failed.", true);
                return;
            }
        } else {
            luisa::vector<std::byte> tmp(uncomp_size);
            if (!lc::dstorage_gdeflate::gdeflate_decompress(
                    comp_ptr, src_size, tmp.data(), uncomp_size, out_size, &par_for)) {
                _report_error_locked(DStorageErrorCode::DecompressionError, 0, cancellation_tag,
                                     "GDeflate decompression into host MemoryRequest failed.", true);
                return;
            }
            std::memcpy(mr.data, tmp.data(), cap);
        }
        return;
    }

    const bool is_tight_tex = [&]() noexcept {
        if (luisa::holds_alternative<DStorageReadCommand::TextureRequest>(request)) {
            const auto &tr = luisa::get<DStorageReadCommand::TextureRequest>(request);
            const size_t tight_row = dstorage_texture_tight_row_pitch(tr.storage, tr.size[0]);
            const size_t row_cnt = dstorage_texture_row_count(tr.storage, tr.size[1]);
            const size_t eff_row = dstorage_texture_effective_row_pitch(
                tr.storage, tr.size[0], tr.layout, tr.row_pitch_bytes);
            const size_t eff_slice = dstorage_texture_effective_slice_pitch(
                tr.storage, uint2{tr.size[0], tr.size[1]}, tr.layout,
                tr.row_pitch_bytes, tr.slice_pitch_bytes);
            return (eff_row == tight_row) && (eff_slice == tight_row * row_cnt);
        }
        return luisa::holds_alternative<DStorageReadCommand::BufferRequest>(request);
    }();

    // If tight buffer or single tight texture fitting within one staging slot, decode right inside the slot!
    if (preserve_fifo && !_pending_direct_ops.empty()) {
        _flush_direct_ops_locked();
    }
    if (is_tight_tex && uncomp_size <= _slot_size && _pending_direct_ops.empty()) {
        StagingSlot *slot = &_ensure_active_slot_locked();
        if (slot->cursor + uncomp_size > _slot_size) {
            _flush_slot_locked(cancellation_tag);
            slot = &_ensure_active_slot_locked();
        }
        if (slot->copy_tasks.empty() && slot->cursor + uncomp_size <= _slot_size) {
            size_t out_size = 0u;
            std::byte *dst = slot->host_ptr + slot->cursor;
            if (!lc::dstorage_gdeflate::gdeflate_decompress(
                    comp_ptr, src_size, dst, uncomp_size, out_size, &par_for)) {
                _report_error_locked(DStorageErrorCode::DecompressionError, 0, cancellation_tag,
                                     "GDeflate decompression into staging slot failed.", true);
                return;
            }
            const size_t copy_bytes = std::min(out_size, req_src_bytes);
            if (luisa::holds_alternative<DStorageReadCommand::BufferRequest>(request)) {
                const auto &br = luisa::get<DStorageReadCommand::BufferRequest>(request);
                auto *buf = reinterpret_cast<const HIPBuffer *>(br.handle);
                auto dst_binding = buf->binding(br.offset_bytes, copy_bytes);
                slot->gpu_ops.push_back(StagingSlot::GpuCopyOp{
                    .kind = StagingSlot::GpuCopyOp::Kind::Buffer,
                    .slot_offset = slot->cursor,
                    .bytes = copy_bytes,
                    .dst_buffer_handle = br.handle,
                    .dst_buffer_ptr = dst_binding.ptr});
            } else {
                const auto &tr = luisa::get<DStorageReadCommand::TextureRequest>(request);
                auto *tex = reinterpret_cast<HIPTexture *>(tr.handle);
                const uint2 blk = dstorage_texture_block_size(tr.storage);
                const size_t blk_bytes = dstorage_texture_tight_row_pitch(tr.storage, blk.x);
                const size_t tight_row = dstorage_texture_tight_row_pitch(tr.storage, tr.size[0]);
                const size_t row_count = dstorage_texture_row_count(tr.storage, tr.size[1]);
                slot->gpu_ops.push_back(StagingSlot::GpuCopyOp{
                    .kind = StagingSlot::GpuCopyOp::Kind::Texture,
                    .slot_offset = slot->cursor,
                    .bytes = copy_bytes,
                    .dst_array = tex->level(tr.level),
                    .dst_pitch = tight_row,
                    .dst_height = row_count,
                    .dst_offset = uint3{(tr.offset[0] / blk.x) * static_cast<uint32_t>(blk_bytes),
                                        tr.offset[1] / blk.y,
                                        tr.offset[2]},
                    .dst_extent = uint3{static_cast<uint32_t>(tight_row),
                                        static_cast<uint32_t>(row_count),
                                        tr.size[2]}});
            }
            slot->cursor += copy_bytes;
            return;
        }
    }

    // General GDeflate path (large > slot_size or custom-pitch or multi-subresource texture):
    // Decompress into a pinned host allocation (`hipHostMallocMapped`) and submit DMA!
    void *uncomp_raw = nullptr;
    LUISA_CHECK_HIP(hipHostMalloc(&uncomp_raw, uncomp_size, hipHostMallocMapped));
    auto *uncomp_alloc = static_cast<std::byte *>(uncomp_raw);
    size_t out_size = 0u;
    if (!lc::dstorage_gdeflate::gdeflate_decompress(
            comp_ptr, src_size, uncomp_alloc, uncomp_size, out_size, &par_for)) {
        static_cast<void>(hipHostFree(uncomp_alloc));
        _report_error_locked(DStorageErrorCode::DecompressionError, 0, cancellation_tag,
                             "GDeflate decompression failed.", true);
        return;
    }
    enqueue_uncompressed_memory_to_request(
        uncomp_alloc, out_size, nullptr, nullptr, uncomp_alloc);
}

void HIPDStorageStream::dispatch(CommandList &&command_list) noexcept {
    auto commands = command_list.steal_commands();
    auto callbacks = command_list.steal_callbacks();

    if (!commands.empty()) {
        std::lock_guard lck{_mtx};
        _reap_completed_locked();

        for (auto &cmd : commands) {
            if (cmd->tag() != Command::Tag::ECustomCommand) {
                _flush_direct_ops_locked();
                _flush_slot_locked(0u);
                continue;
            }
            auto *custom = static_cast<CustomCommand *>(cmd.get());
            if (custom->custom_cmd_uuid() == to_underlying(CustomCommandUUID::DSTORAGE_READ)) {
                const auto *rc = static_cast<const DStorageReadCommand *>(custom);
                _execute_read_locked(rc->source(), rc->request(), rc->compression(),
                                     rc->cancellation_tag(), true, true);
            } else if (custom->custom_cmd_uuid() == to_underlying(CustomCommandUUID::DSTORAGE_READ_BATCH)) {
                const auto *batch = static_cast<const DStorageReadBatchCommand *>(custom);
                const auto entries = batch->requests();
                const uint64_t tag = batch->cancellation_tag();
                const bool unordered = batch->unordered_destinations();
                if (!unordered || entries.size() <= 1u) {
                    for (const auto &desc : entries) {
                        _execute_read_locked(desc.source, desc.request, desc.compression, tag, true, true);
                    }
                } else {
                    // Unordered batch: sort by destination (kind, handle, dst_offset) so staged
                    // or direct GPU copies become maximally contiguous and coalesce into one DMA,
                    // while _materialize_slot_copies_locked sorts copy_tasks by source for I/O!
                    struct DstKey {
                        uint8_t kind{3u};
                        uint64_t handle{0u};
                        uint64_t k1{0u};
                        uint32_t k2{0u};
                        uint32_t k3{0u};
                    };
                    auto dst_key = [](const DStorageReadDesc &desc) noexcept -> DstKey {
                        if (luisa::holds_alternative<DStorageReadCommand::BufferRequest>(desc.request)) {
                            const auto &br = luisa::get<DStorageReadCommand::BufferRequest>(desc.request);
                            return DstKey{0u, br.handle, br.offset_bytes, 0u, 0u};
                        }
                        if (luisa::holds_alternative<DStorageReadCommand::TextureRequest>(desc.request)) {
                            const auto &tr = luisa::get<DStorageReadCommand::TextureRequest>(desc.request);
                            return DstKey{1u, tr.handle,
                                          (static_cast<uint64_t>(tr.level) << 32u) | tr.offset[2],
                                          tr.offset[1], tr.offset[0]};
                        }
                        if (luisa::holds_alternative<DStorageReadCommand::MultiSubresourceTextureRequest>(desc.request)) {
                            const auto &mr = luisa::get<DStorageReadCommand::MultiSubresourceTextureRequest>(desc.request);
                            return DstKey{2u, mr.handle, mr.first_level, 0u, 0u};
                        }
                        return DstKey{};
                    };
                    luisa::vector<uint32_t> order(entries.size());
                    std::iota(order.begin(), order.end(), 0u);
                    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) noexcept {
                        const DstKey ka = dst_key(entries[a]);
                        const DstKey kb = dst_key(entries[b]);
                        if (ka.kind != kb.kind) { return ka.kind < kb.kind; }
                        if (ka.handle != kb.handle) { return ka.handle < kb.handle; }
                        if (ka.k1 != kb.k1) { return ka.k1 < kb.k1; }
                        if (ka.k2 != kb.k2) { return ka.k2 < kb.k2; }
                        if (ka.k3 != kb.k3) { return ka.k3 < kb.k3; }
                        return a < b;
                    });
                    for (uint32_t idx : order) {
                        const auto &desc = entries[idx];
                        _execute_read_locked(desc.source, desc.request, desc.compression, tag, true, false);
                    }
                }
            }
        }
        _flush_direct_ops_locked();
        _flush_slot_locked(0u);
        static_cast<void>(hipStreamQuery(handle()));
    }

    if (!callbacks.empty()) {
        {
            std::lock_guard lck{_mtx};
            _sync_pending_host_waits_locked();
        }
        struct FunctionCallbackContext final : public HIPCallbackContext {
            CommandList::CallbackContainer cbs;
            explicit FunctionCallbackContext(CommandList::CallbackContainer &&c) noexcept
                : cbs{std::move(c)} {}
            void recycle() noexcept override {
                for (auto &cb : cbs) { cb(); }
                delete this;
            }
        };
        HIPStream::CallbackContainer hip_cbs;
        hip_cbs.push_back(new FunctionCallbackContext{std::move(callbacks)});
        HIPStream::callback(std::move(hip_cbs));
    }
}

void HIPDStorageStream::synchronize() noexcept {
    {
        std::lock_guard lck{_mtx};
        _flush_direct_ops_locked();
        _flush_slot_locked(0u);
        _sync_pending_host_waits_locked();
    }
    HIPStream::synchronize();
    {
        std::lock_guard lck{_mtx};
        _pending_host_waits.clear();
        _cancel_rules.clear();
        _reap_completed_locked();
        for (auto &slot : _slots) {
            slot.submitted = false;
            slot.cursor = 0u;
            for (std::byte *p : slot.adhoc_frees) {
                static_cast<void>(hipHostFree(p));
            }
            slot.adhoc_frees.clear();
        }
        _release_all_retired_locked();
    }
}

void HIPDStorageStream::signal(HIPEvent *event, uint64_t value) noexcept {
    if (event == nullptr) { return; }
    bool sync_host = false;
    {
        std::lock_guard lck{_mtx};
        _flush_direct_ops_locked();
        _flush_slot_locked(0u);
        _sync_pending_host_waits_locked();
        if (_event_signal_sync_mode == EventSignalSyncMode::Always) {
            sync_host = true;
        } else if (_event_signal_sync_mode == EventSignalSyncMode::Never) {
            sync_host = false;
        } else {
            sync_host = (HIPStream::device()->live_stream_count() >= _hw_queue_limit);
        }
    }
    if (sync_host) {
        // Synchronize this DStorage stream before publishing the fence so downstream
        // HIP compute streams waiting via __amd_rocclr_streamOpsWait never spin on
        // an aliased PAL hardware queue while DMA/host callbacks remain in flight.
        HIPStream::synchronize();
        {
            std::lock_guard lck{_mtx};
            _reap_completed_locked();
            _release_all_retired_locked();
        }
        event->signal_host(value);
        return;
    }
    HIPStream::signal(event, value);
}

void HIPDStorageStream::wait(HIPEvent *event, uint64_t value) noexcept {
    if (event == nullptr) { return; }
    std::lock_guard lck{_mtx};
    _flush_direct_ops_locked();
    _flush_slot_locked(0u);
    auto it = std::find_if(_pending_host_waits.begin(), _pending_host_waits.end(),
                           [event](const PendingWait &w) noexcept { return w.event == event; });
    if (it != _pending_host_waits.end()) {
        it->value = std::max(it->value, value);
    } else {
        _pending_host_waits.push_back(PendingWait{event, value});
    }
}

void HIPDStorageStream::set_error_callback(DStorageErrorCallback callback) noexcept {
    std::lock_guard lck{_mtx};
    _error_callback = std::move(callback);
}

DStorageErrorRecord HIPDStorageStream::poll_last_error() noexcept {
    std::lock_guard lck{_mtx};
    auto out = std::move(_last_error);
    _last_error = DStorageErrorRecord{};
    return out;
}

void HIPDStorageStream::cancel_requests(uint64_t mask, uint64_t value) noexcept {
    std::lock_guard lck{_mtx};
    _cancel_rules.push_back(CancelRule{mask, value});
}

DStorageQueueStatus HIPDStorageStream::query_status() const noexcept {
    std::lock_guard lck{_mtx};
    const_cast<HIPDStorageStream *>(this)->_reap_completed_locked();
    DStorageQueueStatus status{};
    status.available_slots = 0xffffffffu;
    for (const auto &b : _backlog) {
        status.pending_bytes += b.bytes;
        status.pending_requests += b.requests;
    }
    return status;
}

// ---------------------------------------------------------------------------
// HIPDStorageExt
// ---------------------------------------------------------------------------

HIPDStorageExt::HIPDStorageExt(HIPDevice *device) noexcept
    : _device{device} {}

HIPDStorageExt::~HIPDStorageExt() noexcept {
    std::lock_guard lck{_streams_mtx};
    for (HIPDStorageStream *s : _streams) {
        if (s != nullptr) { s->detach_ext(); }
    }
    _streams.clear();
}

DeviceInterface *HIPDStorageExt::device() const noexcept {
    return _device;
}

void HIPDStorageExt::register_stream(HIPDStorageStream *stream) noexcept {
    if (stream == nullptr) { return; }
    std::lock_guard lck{_streams_mtx};
    _streams.push_back(stream);
}

void HIPDStorageExt::unregister_stream(HIPDStorageStream *stream) noexcept {
    std::lock_guard lck{_streams_mtx};
    auto it = std::find(_streams.begin(), _streams.end(), stream);
    if (it != _streams.end()) {
        *it = _streams.back();
        _streams.pop_back();
    }
}

std::shared_ptr<hip_dstorage_detail::CopyWorkerPool>
HIPDStorageExt::ensure_copy_pool() noexcept {
    std::scoped_lock lck{_pool_mtx};
    if (!_copy_pool) {
        uint32_t n = hip_dstorage_detail::default_copy_threads();
        if (_config.io_threads > 0u) {
            n = std::clamp(_config.io_threads, 1u, hip_dstorage_detail::kMaxCopyThreads);
        }
        _copy_pool = std::make_shared<hip_dstorage_detail::CopyWorkerPool>(n);
    }
    return _copy_pool;
}

ResourceCreationInfo HIPDStorageExt::create_stream_handle(
    const DStorageStreamOption &option) noexcept {
    DStorageStreamOption eff = option;
    {
        std::scoped_lock lck{_pool_mtx};
        _latched = true;
        if (eff.staging_buffer_size == 0u && _config.staging_buffer_size > 0u) {
            eff.staging_buffer_size = _config.staging_buffer_size;
        }
    }
    auto pool = ensure_copy_pool();
    HIPDStorageStream *stream = nullptr;
    {
        hip_dstorage_detail::ScopedHipContext ctx_guard{_device->hip_context()};
        stream = luisa::new_with_allocator<HIPDStorageStream>(_device, this, eff, std::move(pool));
    }
    return ResourceCreationInfo{
        .handle = reinterpret_cast<uint64_t>(stream),
        .native_handle = stream->handle()};
}

DStorageExt::FileCreationInfo HIPDStorageExt::open_file_handle(luisa::string_view path) noexcept {
    return open_file_handle(path, DStorageFileOpenOption{});
}

DStorageExt::FileCreationInfo HIPDStorageExt::open_file_handle(
    luisa::string_view path, const DStorageFileOpenOption &option) noexcept {
    const bool try_reg = hip_dstorage_detail::parse_env_flag("LUISA_HIP_DSTORAGE_FILE_REGISTER", false);
    bool ok = false;
    HIPDStorageFile *f = nullptr;
    {
        hip_dstorage_detail::ScopedHipContext ctx_guard{_device->hip_context()};
        f = new HIPDStorageFile{path, option, try_reg, ok};
    }
    if (!ok || f == nullptr) {
        if (f != nullptr) { f->release(); }
        return FileCreationInfo::make_invalid();
    }
    FileCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(f);
    info.native_handle = f->native_handle();
    info.size_bytes = f->size_bytes();
    return info;
}

void HIPDStorageExt::close_file_handle(uint64_t handle) noexcept {
    if (handle == invalid_resource_handle || handle == 0u) { return; }
    hip_dstorage_detail::ScopedHipContext ctx_guard{_device->hip_context()};
    reinterpret_cast<HIPDStorageFile *>(handle)->release();
}

DStorageExt::PinnedMemoryInfo HIPDStorageExt::pin_host_memory(
    void *ptr, size_t size_bytes) noexcept {
    if (ptr == nullptr && size_bytes > 0u) {
        return PinnedMemoryInfo::make_invalid();
    }
    const bool allow_reg = hip_dstorage_detail::parse_env_flag("LUISA_HIP_DSTORAGE_HOST_IMPORT", true);
    HIPDStoragePinnedMemory *mem = nullptr;
    {
        hip_dstorage_detail::ScopedHipContext ctx_guard{_device->hip_context()};
        mem = new HIPDStoragePinnedMemory{ptr, size_bytes, allow_reg};
    }
    PinnedMemoryInfo info{};
    info.handle = reinterpret_cast<uint64_t>(mem);
    info.native_handle = mem->native_handle();
    info.size_bytes = mem->size_bytes();
    return info;
}

void HIPDStorageExt::unpin_host_memory(uint64_t handle) noexcept {
    if (handle == invalid_resource_handle || handle == 0u) { return; }
    hip_dstorage_detail::ScopedHipContext ctx_guard{_device->hip_context()};
    reinterpret_cast<HIPDStoragePinnedMemory *>(handle)->release();
}

DStorageExt::HostMemoryInfo HIPDStorageExt::allocate_host_memory_handle(
    size_t size_bytes, const DStorageHostMemoryOption &option) noexcept {
    bool ok = false;
    HIPDStoragePinnedMemory *mem = nullptr;
    {
        hip_dstorage_detail::ScopedHipContext ctx_guard{_device->hip_context()};
        mem = new HIPDStoragePinnedMemory{size_bytes, option, ok};
    }
    if (!ok || mem == nullptr) {
        if (mem != nullptr) { mem->release(); }
        return HostMemoryInfo::make_invalid();
    }
    HostMemoryInfo info{};
    info.handle = reinterpret_cast<uint64_t>(mem);
    info.native_handle = mem->native_handle();
    info.host_ptr = const_cast<std::byte *>(mem->host_ptr());
    info.size_bytes = mem->size_bytes();
    return info;
}

void HIPDStorageExt::free_host_memory_handle(uint64_t handle) noexcept {
    if (handle == invalid_resource_handle || handle == 0u) { return; }
    hip_dstorage_detail::ScopedHipContext ctx_guard{_device->hip_context()};
    reinterpret_cast<HIPDStoragePinnedMemory *>(handle)->release();
}

void HIPDStorageExt::set_stream_error_callback(
    uint64_t stream_handle, DStorageErrorCallback callback) noexcept {
    if (stream_handle == invalid_resource_handle || stream_handle == 0u) { return; }
    reinterpret_cast<HIPDStorageStream *>(stream_handle)->set_error_callback(std::move(callback));
}

DStorageErrorRecord HIPDStorageExt::poll_stream_last_error(uint64_t stream_handle) noexcept {
    if (stream_handle == invalid_resource_handle || stream_handle == 0u) { return {}; }
    return reinterpret_cast<HIPDStorageStream *>(stream_handle)->poll_last_error();
}

void HIPDStorageExt::cancel_stream_requests(
    uint64_t stream_handle, uint64_t mask, uint64_t value) noexcept {
    if (stream_handle == invalid_resource_handle || stream_handle == 0u) { return; }
    reinterpret_cast<HIPDStorageStream *>(stream_handle)->cancel_requests(mask, value);
}

DStorageQueueStatus HIPDStorageExt::query_stream_queue_status(
    uint64_t stream_handle) const noexcept {
    if (stream_handle == invalid_resource_handle || stream_handle == 0u) { return {}; }
    return reinterpret_cast<const HIPDStorageStream *>(stream_handle)->query_status();
}

bool HIPDStorageExt::configure(const DStorageConfig &config) noexcept {
    std::scoped_lock lck{_pool_mtx};
    if (_latched) {
        const bool same =
            (config.staging_buffer_size == 0u ||
             config.staging_buffer_size == _config.staging_buffer_size) &&
            (config.io_threads == 0u || config.io_threads == _config.io_threads) &&
            config.supports_hdd == _config.supports_hdd &&
            config.disable_gpu_decompression == _config.disable_gpu_decompression;
        return same;
    }
    _config = config;
    if (_config.staging_buffer_size == 0u) {
        _config.staging_buffer_size = DStorageStreamOption::default_staging_buffer_size;
    }
    return true;
}

DStorageCapabilities HIPDStorageExt::query_capabilities() const noexcept {
    DStorageCapabilities caps{};
    caps.supported_compressions =
        (1u << luisa::to_underlying(DStorageCompression::None)) |
        (1u << luisa::to_underlying(DStorageCompression::GDeflate));
    caps.effective_staging_buffer_size =
        _config.staging_buffer_size > 0u
            ? _config.staging_buffer_size
            : DStorageStreamOption::default_staging_buffer_size;
    caps.max_compressed_request_bytes = 0u;
    caps.max_queue_capacity = 0u;
    caps.file_offset_alignment = 1u;
    caps.host_memory_alignment = 4096u;
    caps.preferred_texture_row_pitch = 1u;
    caps.hardware_direct_io = false;
    caps.gpu_decompression = false;
    caps.supports_sparse_texture = false;
    caps.supports_multi_subresource = true;
    caps.supports_host_allocation = true;
    return caps;
}

bool HIPDStorageExt::supports_compression(Compression algorithm) const noexcept {
    return algorithm == Compression::None || algorithm == Compression::GDeflate;
}

void HIPDStorageExt::compress(
    const void *data, size_t size_bytes,
    Compression algorithm, CompressionQuality quality,
    luisa::vector<std::byte> &result) noexcept {
    result.clear();
    if (algorithm == Compression::None) {
        const auto *src = static_cast<const std::byte *>(data);
        result.assign(src, src + size_bytes);
        return;
    }
    if (algorithm != Compression::GDeflate) {
        LUISA_ERROR_WITH_LOCATION(
            "HIP DirectStorage does not support compression algorithm {}.",
            luisa::to_underlying(algorithm));
    }
    const size_t bound = lc::dstorage_gdeflate::gdeflate_compress_bound(size_bytes);
    result.resize(bound);
    size_t out_size = 0u;
    if (!lc::dstorage_gdeflate::gdeflate_compress(
            data, size_bytes, result.data(), bound, out_size, quality)) {
        result.clear();
        LUISA_ERROR_WITH_LOCATION("HIP DirectStorage GDeflate compression failed.");
    }
    result.resize(out_size);
}

namespace {

class HIPGDeflateCompressor final : public DStorageCompressor {
private:
    DStorageCompressionQuality _quality;
    uint32_t _threads;

public:
    HIPGDeflateCompressor(DStorageCompressionQuality quality, uint32_t threads) noexcept
        : _quality{quality}, _threads{threads} {}

    [[nodiscard]] size_t compress_bound(size_t input_size_bytes) const noexcept override {
        return lc::dstorage_gdeflate::gdeflate_compress_bound(input_size_bytes);
    }

    [[nodiscard]] size_t compress(const void *src, size_t src_bytes,
                                  void *dst, size_t dst_capacity) noexcept override {
        size_t out_size = 0u;
        if (!lc::dstorage_gdeflate::gdeflate_compress(
                src, src_bytes, dst, dst_capacity, out_size, _quality, _threads)) {
            return 0u;
        }
        return out_size;
    }
};

class HIPNoneCompressor final : public DStorageCompressor {
public:
    [[nodiscard]] size_t compress_bound(size_t input_size_bytes) const noexcept override {
        return input_size_bytes;
    }

    [[nodiscard]] size_t compress(const void *src, size_t src_bytes,
                                  void *dst, size_t dst_capacity) noexcept override {
        if (dst_capacity < src_bytes || (src_bytes > 0u && (src == nullptr || dst == nullptr))) {
            return 0u;
        }
        if (src_bytes > 0u) {
            std::memcpy(dst, src, src_bytes);
        }
        return src_bytes;
    }
};

}// namespace

luisa::unique_ptr<DStorageCompressor> HIPDStorageExt::create_compressor(
    Compression algorithm, CompressionQuality quality, uint32_t threads) noexcept {
    if (algorithm == Compression::None) {
        return luisa::make_unique<HIPNoneCompressor>();
    }
    if (algorithm == Compression::GDeflate) {
        return luisa::make_unique<HIPGDeflateCompressor>(quality, threads);
    }
    return nullptr;
}

}// namespace luisa::compute::hip
