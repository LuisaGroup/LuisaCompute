#include "DxFileIoService.h"
#include <luisa/core/logging.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace lc::dx {

uint32_t DxFileIoService::resolve_worker_count(uint32_t configured) noexcept {
    if (configured != 0u) {
        return std::min<uint32_t>(configured, 64u);
    }
    auto hardware = std::thread::hardware_concurrency();
    if (hardware == 0u) { hardware = 4u; }
    // Auto: at least two workers, so a blocking metadata op (SetEndOfFile,
    // FlushFileBuffers) of one file never starves the completion of an overlapped
    // write of another.  Capped so a big machine does not spawn a large pool for
    // what is a file-output pipeline.
    return std::clamp<uint32_t>(hardware, 2u, 8u);
}

DxFileIoService::DxFileIoService(uint32_t workers) noexcept
    : _worker_count{resolve_worker_count(workers)} {
    _iocp = ::CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0u, _worker_count);
    if (_iocp == nullptr) {
        LUISA_WARNING("DirectX DirectStorage download: cannot create the file I/O "
                      "completion port (GetLastError = {}).",
                      static_cast<uint32_t>(::GetLastError()));
        return;
    }
    constexpr size_t zero_block_bytes = 1ull << 20u;
    _zero_block = ::_aligned_malloc(zero_block_bytes, 4096u);
    if (_zero_block == nullptr) {
        LUISA_WARNING("DirectX DirectStorage download: cannot allocate the {} byte "
                      "zero-fill block.",
                      zero_block_bytes);
        ::CloseHandle(_iocp);
        _iocp = nullptr;
        return;
    }
    std::memset(_zero_block, 0, zero_block_bytes);
    _zero_block_bytes = zero_block_bytes;
    _workers.reserve(_worker_count);
    for (uint32_t i = 0u; i < _worker_count; ++i) {
        _workers.emplace_back([this] { _worker_loop(); });
    }
    // The reported count is the *actual* pool size (see `worker_count()`).
    _worker_count = static_cast<uint32_t>(_workers.size());
    if (_worker_count == 0u) {
        LUISA_WARNING("DirectX DirectStorage download: the file I/O service has no "
                      "worker thread; asynchronous downloads fail closed.");
        ::CloseHandle(_iocp);
        _iocp = nullptr;
        ::_aligned_free(_zero_block);
        _zero_block = nullptr;
        _zero_block_bytes = 0u;
    }
}

DxFileIoService::~DxFileIoService() noexcept {
    if (_iocp == nullptr) { return; }
    _stopping.store(true, std::memory_order_release);
    // Every record has to be drained *before* the owner destroys the jobs that
    // embed them; a still-outstanding record here is a teardown bug, not an
    // expected state (each engine drains on `Complete()`/destruction).
    auto idle = wait_idle(std::chrono::milliseconds{5000});
    if (!idle) {
        LUISA_WARNING("DirectX DirectStorage download: {} file I/O record(s) are "
                      "still outstanding while tearing the I/O service down.",
                      _outstanding.load(std::memory_order_acquire));
    }
    for (uint32_t i = 0u; i < _workers.size(); ++i) {
        if (::PostQueuedCompletionStatus(_iocp, 0u, key_stop, nullptr) == FALSE) {
            LUISA_WARNING("DirectX DirectStorage download: cannot post a shutdown "
                          "packet to the file I/O completion port.");
        }
    }
    for (auto &worker : _workers) {
        if (worker.joinable()) { worker.join(); }
    }
    _workers.clear();
    ::CloseHandle(_iocp);
    _iocp = nullptr;
    if (_zero_block != nullptr) {
        ::_aligned_free(_zero_block);
        _zero_block = nullptr;
        _zero_block_bytes = 0u;
    }
}

bool DxFileIoService::associate(HANDLE handle) noexcept {
    if (handle == INVALID_HANDLE_VALUE || _iocp == nullptr ||
        _stopping.load(std::memory_order_acquire)) {
        return false;
    }
    auto key = reinterpret_cast<uint64_t>(handle);
    std::lock_guard lck{_handle_mtx};
    // The OS association is *always* (re-)issued instead of trusting the table:
    // a closed handle's value can be reused by the OS for an unrelated file, and
    // such a handle is not associated with this port even though the table still
    // remembers the old value (which would make every overlapped completion of
    // the new file disappear).  The table below only counts references.
    if (::CreateIoCompletionPort(handle, _iocp, 0u, 0u) == nullptr) {
        return false;
    }
    for (auto &&entry : _associated) {
        if (entry.first == key) {
            entry.second += 1u;
            return true;
        }
    }
    _associated.emplace_back(key, 1u);
    return true;
}

void DxFileIoService::dissociate(HANDLE handle) noexcept {
    if (handle == INVALID_HANDLE_VALUE) { return; }
    auto key = reinterpret_cast<uint64_t>(handle);
    std::lock_guard lck{_handle_mtx};
    for (auto iter = _associated.begin(); iter != _associated.end(); ++iter) {
        if (iter->first == key) {
            if (iter->second > 1u) {
                iter->second -= 1u;
            } else {
                _associated.erase(iter);
            }
            return;
        }
    }
}

uint32_t DxFileIoService::associated_handles() noexcept {
    std::lock_guard lck{_handle_mtx};
    return static_cast<uint32_t>(_associated.size());
}

bool DxFileIoService::issue_write(HANDLE handle, DxFileIoRecord *record,
                                  const void *src, size_t size, size_t offset) noexcept {
    return issue_transfer(handle, record, true, nullptr, src, size, offset);
}

bool DxFileIoService::issue_transfer(HANDLE handle, DxFileIoRecord *record,
                                     bool write, void *dst, const void *src,
                                     size_t size, size_t offset) noexcept {
    if (_iocp == nullptr || handle == INVALID_HANDLE_VALUE || record == nullptr ||
        size == 0u || size > max_io_bytes ||
        (write ? src == nullptr : dst == nullptr) ||
        _stopping.load(std::memory_order_acquire)) {
        return false;
    }
    auto value = static_cast<uint64_t>(offset);
    record->overlapped = OVERLAPPED{};
    record->overlapped.Offset = static_cast<DWORD>(value & 0xffffffffull);
    record->overlapped.OffsetHigh = static_cast<DWORD>(value >> 32u);
    // Counted *before* the OS call: an immediately completing overlapped write
    // still queues its packet, so a worker may finish the record before
    // `WriteFile` returns.
    _outstanding.fetch_add(1u, std::memory_order_acq_rel);
    DWORD transferred = 0u;
    auto started = write
                       ? ::WriteFile(handle, src, static_cast<DWORD>(size),
                                     &transferred, &record->overlapped)
                       : ::ReadFile(handle, dst, static_cast<DWORD>(size),
                                    &transferred, &record->overlapped);
    if (started != FALSE) { return true; }
    auto error = static_cast<uint32_t>(::GetLastError());
    if (error == ERROR_IO_PENDING) { return true; }
    _outstanding.fetch_sub(1u, std::memory_order_acq_rel);
    return false;
}

bool DxFileIoService::post_work(DxFileIoRecord *record) noexcept {
    if (_iocp == nullptr || record == nullptr ||
        _stopping.load(std::memory_order_acquire)) {
        return false;
    }
    _outstanding.fetch_add(1u, std::memory_order_acq_rel);
    if (::PostQueuedCompletionStatus(_iocp, 0u, key_work,
                                     &record->overlapped) == FALSE) {
        _outstanding.fetch_sub(1u, std::memory_order_acq_rel);
        return false;
    }
    return true;
}

bool DxFileIoService::wait_idle(std::chrono::milliseconds timeout) noexcept {
    std::unique_lock lck{_idle_mtx};
    return _idle_cv.wait_for(lck, timeout, [this] {
        return _outstanding.load(std::memory_order_acquire) == 0u;
    });
}

void DxFileIoService::_finish(DxFileIoRecord *record, bool ok, size_t bytes,
                              uint32_t error) noexcept {
    // The completion callback runs *before* the record stops being counted: a
    // chained job may be posted from inside it (a multi-chunk zero fill, the next
    // stage of an operation, a file job queued by a publication callback), and a
    // teardown `wait_idle()` must never observe "idle" while that chain is still
    // alive.  `_outstanding` is incremented by the chained issue before this
    // decrement runs, so the count never touches zero in between.
    if (record->complete != nullptr) {
        record->complete(record, ok, bytes, error);
    }
    // `record` must not be touched after this point: the owner is allowed to
    // release it as soon as `complete` returned.
    _outstanding.fetch_sub(1u, std::memory_order_acq_rel);
    {
        std::lock_guard lck{_idle_mtx};
    }
    _idle_cv.notify_all();
}

void DxFileIoService::_worker_loop() noexcept {
    for (;;) {
        DWORD bytes = 0u;
        ULONG_PTR key = 0u;
        OVERLAPPED *overlapped = nullptr;
        auto ok = ::GetQueuedCompletionStatus(_iocp, &bytes, &key, &overlapped,
                                              INFINITE);
        if (overlapped == nullptr) {
            // A shutdown packet, or the port was closed: leave the pool.
            if (key == key_stop || ok == FALSE) { return; }
            continue;
        }
        auto *record = reinterpret_cast<DxFileIoRecord *>(overlapped);
        if (key == key_work) {
            if (record->work != nullptr) { record->work(record); }
            _finish(record, true, 0u, 0u);
            continue;
        }
        if (key == key_stop) { return; }
        if (ok != FALSE) {
            // A short write (or a partial transfer) is reported through `bytes`
            // instead of being treated as a success here: the owner compares the
            // count against what it asked for.
            _finish(record, true, static_cast<size_t>(bytes), 0u);
        } else {
            auto error = static_cast<uint32_t>(::GetLastError());
            _finish(record, false, static_cast<size_t>(bytes), error);
        }
    }
}

}// namespace lc::dx