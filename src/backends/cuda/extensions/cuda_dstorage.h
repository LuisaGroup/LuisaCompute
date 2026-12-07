#pragma once

// X11's X.h defines `None` as a macro; this header names the
// DStorageCompression::None enumerator below, so follow the same guard as
// dstorage_ext_interface.h.
#ifdef None
#undef None
#endif

#include <luisa/backends/ext/dstorage_ext_interface.h>
#include "../cuda_device.h"

#ifdef LUISA_COMPUTE_ENABLE_NVCOMP

#include <nvcomp/gdeflate.hpp>
#include <nvcomp/lz4.hpp>
#include <nvcomp/snappy.hpp>
#include <nvcomp/cascaded.hpp>
#include <nvcomp/bitcomp.hpp>
#include <nvcomp/ans.hpp>

namespace luisa::compute::cuda::detail {

[[nodiscard]] inline auto to_string(nvcompStatus_t status) noexcept {
    using namespace std::string_view_literals;
    switch (status) {
        case nvcompSuccess: return "Success"sv;
        case nvcompErrorInvalidValue: return "ErrorInvalidValue"sv;
        case nvcompErrorNotSupported: return "ErrorNotSupported"sv;
        case nvcompErrorCannotDecompress: return "ErrorCannotDecompress"sv;
        case nvcompErrorBadChecksum: return "ErrorBadChecksum"sv;
        case nvcompErrorCannotVerifyChecksums: return "ErrorCannotVerifyChecksums"sv;
        case nvcompErrorOutputBufferTooSmall: return "ErrorOutputBufferTooSmall"sv;
        case nvcompErrorWrongHeaderLength: return "ErrorWrongHeaderLength"sv;
        case nvcompErrorAlignment: return "ErrorAlignment"sv;
        case nvcompErrorChunkSizeTooLarge: return "ErrorChunkSizeTooLarge"sv;
        case nvcompErrorCudaError: return "CudaError"sv;
        case nvcompErrorInternal: return "ErrorInternal"sv;
        default: break;
    }
    return "Unknown"sv;
}

}// namespace luisa::compute::cuda::detail

#define LUISA_CHECK_NVCOMP(...)                                 \
    do {                                                        \
        if (auto ec = __VA_ARGS__; ec != nvcompSuccess) {       \
            LUISA_ERROR_WITH_LOCATION(                          \
                "nvCOMP error: {}",                             \
                ::luisa::compute::cuda::detail::to_string(ec)); \
        }                                                       \
    } while (false)

#endif

namespace luisa::compute::cuda {

#ifdef LUISA_COMPUTE_ENABLE_NVCOMP

class CUDACompressionStream : public CUDAStream {

private:
    spin_mutex _mutex;
    luisa::unique_ptr<nvcomp::GdeflateManager> _gdeflate;
    luisa::unique_ptr<nvcomp::CascadedManager> _cascaded;
    luisa::unique_ptr<nvcomp::LZ4Manager> _lz4;
    luisa::unique_ptr<nvcomp::SnappyManager> _snappy;
    luisa::unique_ptr<nvcomp::BitcompManager> _bitcomp;
    luisa::unique_ptr<nvcomp::ANSManager> _ans;

public:
    explicit CUDACompressionStream(CUDADevice *device) noexcept
        : CUDAStream{device} {}
    [[nodiscard]] auto gdeflate() noexcept {
        std::scoped_lock lock{_mutex};
        if (!_gdeflate) {
            _gdeflate = luisa::make_unique<nvcomp::GdeflateManager>(
                nvcompGdeflateCompressionMaxAllowedChunkSize,
                nvcompBatchedGdeflateDefaultOpts,
                handle(), static_cast<int>(device()->handle().index()));
        }
        return _gdeflate.get();
    }
    [[nodiscard]] auto cascaded() noexcept {
        std::scoped_lock lock{_mutex};
        if (!_cascaded) {
            _cascaded = luisa::make_unique<nvcomp::CascadedManager>(
                nvcompCascadedCompressionMaxAllowedChunkSize,
                nvcompBatchedCascadedDefaultOpts,
                handle(), static_cast<int>(device()->handle().index()));
        }
        return _cascaded.get();
    }
    [[nodiscard]] auto lz4() noexcept {
        std::scoped_lock lock{_mutex};
        if (!_lz4) {
            _lz4 = luisa::make_unique<nvcomp::LZ4Manager>(
                nvcompLZ4CompressionMaxAllowedChunkSize,
                nvcompBatchedLZ4DefaultOpts,
                handle(), static_cast<int>(device()->handle().index()));
        }
        return _lz4.get();
    }
    [[nodiscard]] auto snappy() noexcept {
        std::scoped_lock lock{_mutex};
        if (!_snappy) {
            _snappy = luisa::make_unique<nvcomp::SnappyManager>(
                nvcompSnappyCompressionMaxAllowedChunkSize,
                nvcompBatchedSnappyDefaultOpts,
                handle(), static_cast<int>(device()->handle().index()));
        }
        return _snappy.get();
    }
    [[nodiscard]] auto bitcomp() noexcept {
        std::scoped_lock lock{_mutex};
        if (!_bitcomp) {
            _bitcomp = luisa::make_unique<nvcomp::BitcompManager>(
                nvcompBitcompCompressionMaxAllowedChunkSize,
                nvcompBatchedBitcompDefaultOpts,
                handle(), static_cast<int>(device()->handle().index()));
        }
        return _bitcomp.get();
    }
    [[nodiscard]] auto ans() noexcept {
        std::scoped_lock lock{_mutex};
        if (!_ans) {
            _ans = luisa::make_unique<nvcomp::ANSManager>(
                nvcompANSCompressionMaxAllowedChunkSize,
                nvcompBatchedANSDefaultOpts,
                handle(), static_cast<int>(device()->handle().index()));
        }
        return _ans.get();
    }
    [[nodiscard]] nvcomp::PimplManager *compressor(DStorageCompression algorithm) noexcept {
        switch (algorithm) {
            case DStorageCompression::GDeflate: return gdeflate();
            case DStorageCompression::Cascaded: return cascaded();
            case DStorageCompression::LZ4: return lz4();
            case DStorageCompression::Snappy: return snappy();
            case DStorageCompression::Bitcomp: return bitcomp();
            case DStorageCompression::ANS: return ans();
            default: break;
        }
        return nullptr;
    }
};
#else
using CUDACompressionStream = CUDAStream;
#endif

/// The stream a `CUDADStorageExt` hands out: a normal `CUDAStream` (an
/// `nvCOMP`-capable `CUDACompressionStream` when nvCOMP is enabled) plus the
/// per-stream asynchronous-error and backlog state Phase 3 needs.
///
/// `CUDADevice::destroy_stream` deletes it through the virtual `~CUDAStream`, so
/// no extra bookkeeping is required in the device.
class CUDADStorageStream final : public CUDACompressionStream {

public:
    /// One active cancellation filter (`cancel_requests()`).
    struct CancelRule {
        uint64_t mask{0u};
        uint64_t value{0u};
    };

private:
    /// Guards `_error_callback` / `_last_record` / `_cancel_rules`.
    mutable std::mutex _error_mtx;
    luisa::compute::DStorageErrorCallback _error_callback;
    /// Atomic so the encode path can ask "may this failure be reported instead of
    /// aborting?" without taking `_error_mtx`.
    std::atomic_bool _has_error_handler{false};
    luisa::compute::DStorageErrorRecord _last_record;
    /// Requests whose cancellation tag matched an active filter; kept until the
    /// next `cancel_requests()` so a caller can observe what was dropped.
    std::atomic_uint32_t _cancelled_requests{0u};
    luisa::vector<CancelRule> _cancel_rules;
    /// Backlog (`query_queue_status`): added on encode, subtracted by the recycler
    /// that the stream event of the same submission runs.
    std::atomic_uint32_t _pending_requests{0u};
    std::atomic_uint64_t _pending_bytes{0u};

public:
    explicit CUDADStorageStream(CUDADevice *device) noexcept
        : CUDACompressionStream{device} {}

    [[nodiscard]] bool has_error_handler() const noexcept {
        return _has_error_handler.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool cancelled(uint64_t tag) const noexcept;
    /// Store one error and hand it to the installed callback (if any).
    void report_error(luisa::compute::DStorageErrorCode code, int64_t native_code,
                      uint64_t tag, luisa::string message) noexcept;
    void set_error_callback(luisa::compute::DStorageErrorCallback callback) noexcept {
        std::lock_guard lck{_error_mtx};
        _has_error_handler.store(static_cast<bool>(callback), std::memory_order_release);
        _error_callback = std::move(callback);
    }
    [[nodiscard]] luisa::compute::DStorageErrorRecord poll_last_error() noexcept {
        std::lock_guard lck{_error_mtx};
        auto record = std::move(_last_record);
        _last_record = luisa::compute::DStorageErrorRecord{};
        return record;
    }
    void cancel_requests(uint64_t mask, uint64_t value) noexcept {
        std::lock_guard lck{_error_mtx};
        _cancel_rules.emplace_back(CancelRule{mask, value});
        _cancelled_requests.store(0u, std::memory_order_relaxed);
    }
    /// Encode-side bookkeeping.
    void account_submitted(uint64_t bytes) noexcept {
        _pending_requests.fetch_add(1u, std::memory_order_relaxed);
        _pending_bytes.fetch_add(bytes, std::memory_order_relaxed);
    }
    /// Completion-side bookkeeping (run by the recycler of the submission).
    void account_completed(uint32_t requests, uint64_t bytes) noexcept {
        if (requests != 0u) { _pending_requests.fetch_sub(requests, std::memory_order_relaxed); }
        if (bytes != 0u) { _pending_bytes.fetch_sub(bytes, std::memory_order_relaxed); }
    }
    void note_cancelled() noexcept {
        _cancelled_requests.fetch_add(1u, std::memory_order_relaxed);
    }
    [[nodiscard]] luisa::compute::DStorageQueueStatus query_status() const noexcept {
        luisa::compute::DStorageQueueStatus status{};
        status.pending_requests = _pending_requests.load(std::memory_order_relaxed);
        status.pending_bytes = _pending_bytes.load(std::memory_order_relaxed);
        // No native queue on this backend: nothing ever rejects a request.
        status.available_slots = 0xffffffffu;
        return status;
    }
};

class CUDAMappedFile {

private:
    void *_file_handle;
    void *_file_mapping;
    void *_mapped_pointer;
    CUdeviceptr _device_address;
    size_t _size_bytes;
    /// True when the file was opened in *streaming* mode: nothing is mapped and
    /// nothing is registered with CUDA, every request is served by a positional
    /// read into pinned scratch plus a `cuMemcpyHtoDAsync`.  A whole-file
    /// `cuMemHostRegister` of a multi-gigabyte mapping is what used to exhaust
    /// the driver's host-registration budget, so the streaming mode kicks in
    /// above `kMaxFullPinBytes` (or as soon as `cuMemHostRegister` fails).
    bool _streaming{false};
    /// `kMaxFullPinBytes`: files larger than this are streamed unless the caller
    /// explicitly allowed a whole-file mapping.
    static constexpr size_t kMaxFullPinBytes = 256ull * 1024ull * 1024ull;
    /// Intrusive reference count.  The frontend `DStorageFile` owns one reference
    /// (given up by `CUDADStorageExt::close_file_handle`), and every submission
    /// that reads the mapping retains one more until the stream event that retires
    /// its copies has fired (see `CUDADStorageSourceRecycler`).  The mapping and
    /// the `cuMemHostRegister` registration are released with the last reference,
    /// so closing a file is non-blocking *and* never races an in-flight copy.
    mutable std::atomic<uint32_t> _ref_count{1u};

public:
    CUDAMappedFile(CUdevice device, luisa::string_view path) noexcept;
    CUDAMappedFile(CUdevice device, luisa::string_view path,
                   const DStorageFileOpenOption &option) noexcept;
    ~CUDAMappedFile() noexcept;
    CUDAMappedFile(CUDAMappedFile &&) noexcept = delete;
    CUDAMappedFile(const CUDAMappedFile &) noexcept = delete;
    CUDAMappedFile &operator=(CUDAMappedFile &&) noexcept = delete;
    CUDAMappedFile &operator=(const CUDAMappedFile &) noexcept = delete;
    [[nodiscard]] auto mapped_pointer() const noexcept { return _mapped_pointer; }
    [[nodiscard]] auto device_address() const noexcept { return _device_address; }
    [[nodiscard]] auto size_bytes() const noexcept { return _size_bytes; }
    /// True when the file is served by positional reads into scratch memory
    /// instead of a registered mapping (see `_streaming`).
    [[nodiscard]] bool is_streaming() const noexcept { return _streaming; }
    /// Positional read of `size` bytes at `offset` into `dst`.  Returns false
    /// without touching `dst` when the range is out of bounds or the read fails.
    [[nodiscard]] bool read(uint64_t offset, size_t size, void *dst) noexcept;
    /// Take one more reference (a submitted copy now reads the mapping).
    void retain() const noexcept { _ref_count.fetch_add(1u, std::memory_order_relaxed); }
    /// Give one reference back; the last one unmaps the file, unregisters it and
    /// closes its OS handle (the caller must hold the CUDA context).
    void release() const noexcept {
        if (_ref_count.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            luisa::delete_with_allocator(const_cast<CUDAMappedFile *>(this));
        }
    }
    [[nodiscard]] auto references() const noexcept {
        return _ref_count.load(std::memory_order_relaxed);
    }
};

class CUDAPinnedMemory {

private:
    void *_host_pointer;
    CUdeviceptr _device_address;
    size_t _size_bytes;
    /// True when the range was allocated by this object
    /// (`allocate_host_memory()`), i.e. destruction has to `cuMemFreeHost` it
    /// instead of `cuMemHostUnregister`ing a caller-owned pointer.
    bool _owned{false};
    /// Intrusive reference count, same contract as `CUDAMappedFile`: the frontend
    /// handle owns one reference, every in-flight copy one more.  Unpinning (or
    /// freeing a backend allocation) therefore never has to wait for the GPU.
    mutable std::atomic<uint32_t> _ref_count{1u};

public:
    /// Register a caller-owned host range (`pin_host_memory`).
    CUDAPinnedMemory(CUdevice device, void *p, size_t size) noexcept;
    /// Allocate a backend-owned range (`allocate_host_memory`).
    CUDAPinnedMemory(CUdevice device, size_t size,
                     const DStorageHostMemoryOption &option) noexcept;
    ~CUDAPinnedMemory() noexcept;
    CUDAPinnedMemory(CUDAPinnedMemory &&) noexcept = delete;
    CUDAPinnedMemory(const CUDAPinnedMemory &) noexcept = delete;
    CUDAPinnedMemory &operator=(CUDAPinnedMemory &&) noexcept = delete;
    CUDAPinnedMemory &operator=(const CUDAPinnedMemory &) noexcept = delete;
    [[nodiscard]] auto host_pointer() const noexcept { return _host_pointer; }
    [[nodiscard]] auto device_address() const noexcept { return _device_address; }
    [[nodiscard]] auto size_bytes() const noexcept { return _size_bytes; }
    /// Take one more reference (a submitted copy now reads this range).
    void retain() const noexcept { _ref_count.fetch_add(1u, std::memory_order_relaxed); }
    /// Give one reference back; the last one unregisters (or frees) the range.
    void release() const noexcept {
        if (_ref_count.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            luisa::delete_with_allocator(const_cast<CUDAPinnedMemory *>(this));
        }
    }
    [[nodiscard]] auto references() const noexcept {
        return _ref_count.load(std::memory_order_relaxed);
    }
};

/// `DStorageCompression::None`: a plain copy.  Always available, so
/// `create_compressor(None)` never returns null.
class CUDACopyDStorageCompressor final : public DStorageCompressor {
public:
    [[nodiscard]] size_t compress_bound(size_t input_size_bytes) const noexcept override {
        return input_size_bytes;
    }
    [[nodiscard]] size_t compress(const void *src, size_t src_bytes,
                                  void *dst, size_t dst_capacity) noexcept override {
        if (dst == nullptr || (src == nullptr && src_bytes != 0u) ||
            src_bytes > dst_capacity) {
            return 0u;
        }
        if (src_bytes != 0u) { std::memmove(dst, src, src_bytes); }
        return src_bytes;
    }
};

class CUDADStorageExt final : public DStorageExt {

private:
    CUDADevice *_device;
    /// Values latched by `configure()` (see `DStorageConfig`).  The CUDA path has
    /// no process-global native configuration, so a re-configuration simply
    /// updates them and only affects what is created afterwards.
    bool _configured{false};
    size_t _staging_buffer_size{DStorageStreamOption::default_staging_buffer_size};
    uint32_t _io_threads{0u};
    bool _disable_gpu_decompression{false};

public:
    explicit CUDADStorageExt(CUDADevice *device) noexcept
        : _device{device} {}

public:
    void compress(const void *data,
                  size_t size_bytes,
                  Compression algorithm,
                  CompressionQuality quality,
                  vector<std::byte> &result) noexcept override;
    [[nodiscard]] bool supports_compression(Compression algorithm) const noexcept override {
        if (algorithm == Compression::None) { return true; }
#ifdef LUISA_COMPUTE_ENABLE_NVCOMP
        switch (algorithm) {
            case Compression::GDeflate:
            case Compression::Cascaded:
            case Compression::LZ4:
            case Compression::Snappy:
            case Compression::Bitcomp:
            case Compression::ANS: return true;
            default: break;
        }
#endif
        return false;
    }

protected:
    [[nodiscard]] DeviceInterface *device() const noexcept override { return _device; }
    [[nodiscard]] bool configure(const DStorageConfig &config) noexcept override;
    [[nodiscard]] DStorageCapabilities query_capabilities() const noexcept override;
    [[nodiscard]] ResourceCreationInfo create_stream_handle(const DStorageStreamOption &option) noexcept override;
    [[nodiscard]] FileCreationInfo open_file_handle(luisa::string_view path) noexcept override;
    [[nodiscard]] FileCreationInfo open_file_handle(luisa::string_view path,
                                                   const DStorageFileOpenOption &option) noexcept override;
    void close_file_handle(uint64_t handle) noexcept override;
    [[nodiscard]] PinnedMemoryInfo pin_host_memory(void *ptr, size_t size_bytes) noexcept override;
    void unpin_host_memory(uint64_t handle) noexcept override;
[[nodiscard]] HostMemoryInfo allocate_host_memory_handle(size_t size_bytes,
                                                                 const DStorageHostMemoryOption &option) noexcept override;
        void free_host_memory_handle(uint64_t handle) noexcept override;
        // ---- Phase 3: error reporting & flow control -----------------------
        // The handle of a DStorage stream is its `CUDADStorageStream` (see
        // `create_stream_handle`), so every one of these is one cast plus a
        // forward.
        void set_stream_error_callback(uint64_t stream_handle,
                                       DStorageErrorCallback callback) noexcept override;
        [[nodiscard]] DStorageErrorRecord poll_stream_last_error(
            uint64_t stream_handle) noexcept override;
        void cancel_stream_requests(uint64_t stream_handle,
                                    uint64_t mask, uint64_t value) noexcept override;
        [[nodiscard]] DStorageQueueStatus query_stream_queue_status(
            uint64_t stream_handle) const noexcept override;

    public:
        /// `None` gets a zero-allocation copy compressor.  Every other format is an
        /// nvCOMP codec whose manager needs a live CUDA context and a per-instance
        /// working set; `compress()` remains the single implementation for those
        /// (it is the nvCOMP stream path), so they fall back to the forwarding
        /// compressor instead of duplicating it here.
        [[nodiscard]] luisa::unique_ptr<DStorageCompressor> create_compressor(
            Compression algorithm,
            CompressionQuality quality = CompressionQuality::Default,
            uint32_t threads = 0u) noexcept override {
            if (algorithm == Compression::None) {
                return luisa::make_unique<CUDACopyDStorageCompressor>();
            }
            return DStorageExt::create_compressor(algorithm, quality, threads);
        }
        };

}// namespace luisa::compute::cuda

