#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>

#include <hip/hip_runtime.h>

#include <luisa/backends/ext/dstorage_cmd.h>
#include <luisa/backends/ext/dstorage_ext_interface.h>
#include <luisa/core/spin_mutex.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include "hip_stream.h"

namespace luisa::compute::hip {

class HIPDevice;
class HIPDStorageExt;
class HIPDStorageFile;

namespace hip_dstorage_detail {

inline constexpr uint32_t kMaxCopyThreads = 8u;
inline constexpr uint32_t kPollPauses = 16u;
inline constexpr uint32_t kPollsPerClockCheck = 64u;
inline constexpr auto kWorkerIdleSpinMs = std::chrono::milliseconds{2};
inline constexpr size_t kMinParallelCopyBytes = 1024u * 1024u;
inline constexpr size_t kMaxFullMmapBytes = 256ull * 1024ull * 1024ull;

struct FileHandleKey {
    class HIPDStorageFile *file{nullptr};
};

struct StagingCopyTask {
    const std::byte *src{nullptr};
    ::luisa::compute::hip::HIPDStorageFile *file{nullptr};
    uint64_t file_offset{0u};
    size_t dst_offset{0u};
    size_t size{0u};
    uint64_t row_count{0u};
    size_t tight_row_bytes{0u};
    size_t src_row_pitch{0u};
    size_t src_slice_pitch{0u};
    uint32_t depth{1u};
    bool row_repack{false};
};

struct WorkerSlice {
    size_t first_task{0u};
    size_t task_count{0u};
    size_t first_byte_in_first{0u};
    size_t last_byte_in_last{0u};
};

class CopyWorkerPool final {
private:
    uint32_t _thread_count{1u};
    std::vector<std::thread> _threads;
    std::atomic<uint32_t> _started{0u};
    std::atomic<bool> _stop{false};
    std::atomic<uint64_t> _generation{0u};
    std::atomic<uint32_t> _remaining{0u};
    std::atomic<uint32_t> _sleeping{0u};
    std::mutex _mtx;
    std::condition_variable _cv;

    std::byte *_job_base{nullptr};
    const StagingCopyTask *_job_tasks{nullptr};
    const WorkerSlice *_job_slices{nullptr};
    std::atomic<bool> *_job_had_io_error{nullptr};

    // Optional generic index fan-out (used for parallel GDeflate decoding).
    std::function<void(uint32_t)> const *_index_body{nullptr};
    uint32_t _index_count{0u};
    std::atomic<uint32_t> _next_index{0u};
    bool _index_mode{false};

    void _ensure_workers() noexcept;
    void _worker_main(uint32_t index) noexcept;

public:
    explicit CopyWorkerPool(uint32_t thread_count) noexcept;
    ~CopyWorkerPool() noexcept;
    CopyWorkerPool(const CopyWorkerPool &) = delete;
    CopyWorkerPool(CopyWorkerPool &&) = delete;
    CopyWorkerPool &operator=(const CopyWorkerPool &) = delete;
    CopyWorkerPool &operator=(CopyWorkerPool &&) = delete;

    [[nodiscard]] uint32_t thread_count() const noexcept { return _thread_count; }

    void run(std::byte *base, const StagingCopyTask *tasks,
             const WorkerSlice *slices, std::atomic<bool> *had_io_error) noexcept;

    void parallel_for_indices(uint32_t count, const std::function<void(uint32_t)> &body) noexcept;
};

}// namespace hip_dstorage_detail

class HIPDStoragePinnedMemory final {
private:
    const std::byte *_host_ptr{nullptr};
    hipDeviceptr_t _device_ptr{nullptr};
    size_t _size_bytes{0u};
    bool _owned_host{false};
    bool _write_combined{false};
    bool _registered{false};
    mutable std::atomic<uint32_t> _ref_count{1u};

    ~HIPDStoragePinnedMemory() noexcept;

public:
    HIPDStoragePinnedMemory(const void *ptr, size_t size_bytes, bool allow_register) noexcept;
    HIPDStoragePinnedMemory(size_t size_bytes, const DStorageHostMemoryOption &option, bool &out_ok) noexcept;
    HIPDStoragePinnedMemory(const HIPDStoragePinnedMemory &) = delete;
    HIPDStoragePinnedMemory &operator=(const HIPDStoragePinnedMemory &) = delete;

    void retain() const noexcept { _ref_count.fetch_add(1u, std::memory_order_relaxed); }
    void release() const noexcept {
        if (_ref_count.fetch_sub(1u, std::memory_order_acq_rel) == 1u) { delete this; }
    }
    [[nodiscard]] uint32_t references() const noexcept {
        return _ref_count.load(std::memory_order_relaxed);
    }

    [[nodiscard]] const std::byte *host_ptr() const noexcept { return _host_ptr; }
    [[nodiscard]] hipDeviceptr_t device_ptr() const noexcept { return _device_ptr; }
    [[nodiscard]] size_t size_bytes() const noexcept { return _size_bytes; }
    [[nodiscard]] bool owned() const noexcept { return _owned_host; }
    [[nodiscard]] bool write_combined() const noexcept { return _write_combined; }
    [[nodiscard]] bool can_direct_copy() const noexcept { return _owned_host || _registered; }
    [[nodiscard]] void *native_handle() const noexcept {
        return const_cast<std::byte *>(_host_ptr);
    }
};

class HIPDStorageFile final {
private:
    luisa::string _path;
    size_t _size_bytes{0u};
    void *_file_handle{nullptr};
    void *_file_mapping{nullptr};
    const std::byte *_mapped_data{nullptr};
    hipDeviceptr_t _device_ptr{nullptr};
    bool _bypass_os_cache{false};
    bool _registered{false};
    size_t _sector_size{4096u};
    mutable std::atomic<uint32_t> _ref_count{1u};

    ~HIPDStorageFile() noexcept;

public:
    HIPDStorageFile(luisa::string_view path, const DStorageFileOpenOption &option,
                    bool try_register_mmap, bool &out_ok) noexcept;
    HIPDStorageFile(const HIPDStorageFile &) = delete;
    HIPDStorageFile &operator=(const HIPDStorageFile &) = delete;

    void retain() const noexcept { _ref_count.fetch_add(1u, std::memory_order_relaxed); }
    void release() const noexcept {
        if (_ref_count.fetch_sub(1u, std::memory_order_acq_rel) == 1u) { delete this; }
    }
    [[nodiscard]] uint32_t references() const noexcept {
        return _ref_count.load(std::memory_order_relaxed);
    }

    [[nodiscard]] const luisa::string &path() const noexcept { return _path; }
    [[nodiscard]] size_t size_bytes() const noexcept { return _size_bytes; }
    [[nodiscard]] void *native_handle() const noexcept { return _file_handle; }
    [[nodiscard]] const std::byte *mapped_data() const noexcept { return _mapped_data; }
    [[nodiscard]] hipDeviceptr_t device_ptr() const noexcept { return _device_ptr; }
    [[nodiscard]] bool bypass_os_cache() const noexcept { return _bypass_os_cache; }
    [[nodiscard]] bool can_direct_copy() const noexcept { return _registered && _device_ptr != nullptr; }
    [[nodiscard]] bool read(uint64_t offset, size_t size, void *dst) const noexcept;
};

class HIPDStorageStream final : public HIPStream {
private:
    enum class CopyMode : uint8_t {
        HtoD = 0u,
        DtoD = 1u,
    };

    enum class MarkerMode : uint8_t {
        Event = 0u,
        Write64 = 1u,
        HostFunc = 2u,
    };

    enum class SlotAllocMode : uint8_t {
        HipHostMalloc = 0u,
        VirtualAllocRegister = 1u,
    };

    struct StagingSlot {
        std::byte *host_ptr{nullptr};
        hipDeviceptr_t device_ptr{nullptr};
        uint64_t done_seq{0u};
        hipEvent_t done_event{nullptr};
        bool submitted{false};
        bool virtual_alloc{false};
        size_t cursor{0u};
        luisa::vector<hip_dstorage_detail::StagingCopyTask> copy_tasks;
        luisa::vector<std::byte *> adhoc_frees;

        struct GpuCopyOp {
            enum class Kind : uint8_t { Buffer, Texture };
            Kind kind{Kind::Buffer};
            size_t slot_offset{0u};
            size_t bytes{0u};
            uint64_t dst_buffer_handle{0u};
            hipDeviceptr_t dst_buffer_ptr{nullptr};
            hipArray_t dst_array{nullptr};
            size_t dst_pitch{0u};
            size_t dst_height{0u};
            uint3 dst_offset{};
            uint3 dst_extent{};
        };
        luisa::vector<GpuCopyOp> gpu_ops;
    };

    struct DirectCopyOp {
        enum class Kind : uint8_t { Buffer, Texture };
        Kind kind{Kind::Buffer};
        const std::byte *src_host_ptr{nullptr};
        hipDeviceptr_t src_device_ptr{nullptr};
        size_t bytes{0u};
        uint64_t dst_buffer_handle{0u};
        hipDeviceptr_t dst_buffer_ptr{nullptr};
        hipArray_t dst_array{nullptr};
        size_t dst_pitch{0u};
        size_t dst_height{0u};
        uint3 dst_offset{};
        uint3 dst_extent{};
    };

    struct RetireBatch {
        uint64_t done_seq{0u};
        hipEvent_t event{nullptr};
        luisa::vector<const HIPDStoragePinnedMemory *> pinned;
        luisa::vector<const HIPDStorageFile *> files;
        luisa::vector<std::byte *> hip_host_allocs;
    };

    struct BacklogBatch {
        uint64_t done_seq{0u};
        hipEvent_t event{nullptr};
        uint64_t bytes{0u};
        uint32_t requests{0u};
    };

    struct CancelRule {
        uint64_t mask{0u};
        uint64_t value{0u};
    };

    struct PendingWait {
        class HIPEvent *event{nullptr};
        uint64_t value{0u};
    };

    HIPDStorageExt *_ext{nullptr};
    std::shared_ptr<hip_dstorage_detail::CopyWorkerPool> _copy_pool;
    mutable std::mutex _mtx;

    enum class EventSignalSyncMode : uint8_t { Auto, Always, Never };

    size_t _slot_size{16u * 1024u * 1024u};
    size_t _ring_slot_count{2u};
    size_t _parallel_threshold{hip_dstorage_detail::kMinParallelCopyBytes};
    size_t _direct_min_bytes{0u};
    uint32_t _copy_threads{1u};
    uint32_t _spin_us{500u};
    uint32_t _hw_queue_limit{4u};
    bool _write_combined_staging{false};
    bool _flush_per_slot{true};
    EventSignalSyncMode _event_signal_sync_mode{EventSignalSyncMode::Auto};
    CopyMode _copy_mode{CopyMode::HtoD};
    MarkerMode _marker_mode{MarkerMode::Write64};
#ifdef _WIN32
    SlotAllocMode _slot_alloc_mode{SlotAllocMode::VirtualAllocRegister};
#else
    SlotAllocMode _slot_alloc_mode{SlotAllocMode::HipHostMalloc};
#endif
    void *_marker_device_ptr{nullptr};
    int64_t *_marker_host_ptr{nullptr};
    std::atomic<int64_t> _hostfunc_seq{0};
    uint64_t _submitted_seq{0u};

    luisa::vector<StagingSlot> _slots;
    size_t _current_slot{0u};
    luisa::vector<DirectCopyOp> _pending_direct_ops;
    luisa::vector<const HIPDStoragePinnedMemory *> _pending_retire_pinned;
    luisa::vector<const HIPDStorageFile *> _pending_retire_files;
    luisa::vector<std::byte *> _pending_retire_host_allocs;
    luisa::vector<RetireBatch> _retired_batches;
    luisa::vector<BacklogBatch> _backlog;
    luisa::vector<hipEvent_t> _event_pool;
    luisa::vector<PendingWait> _pending_host_waits;
    luisa::vector<CancelRule> _cancel_rules;

    DStorageErrorCallback _error_callback;
    DStorageErrorRecord _last_error;
    bool _ext_alive{true};

    void _init_ring(size_t requested_staging_bytes) noexcept;
    void _init_marker_locked() noexcept;
    [[nodiscard]] hipEvent_t _acquire_event_locked() noexcept;
    void _release_event_locked(hipEvent_t evt) noexcept;
    void _emit_marker_locked(hipStream_t s, uint64_t &out_seq, hipEvent_t &out_evt) noexcept;
    [[nodiscard]] bool _has_marker_completed(uint64_t seq, hipEvent_t evt) const noexcept;
    void _wait_marker(uint64_t seq, hipEvent_t evt) const noexcept;
    void _wait_hip_event(hipEvent_t evt) const noexcept;
    void _reap_completed_locked() noexcept;
    void _release_all_retired_locked() noexcept;

    [[nodiscard]] StagingSlot &_ensure_active_slot_locked() noexcept;
    void _acquire_slot_locked(StagingSlot &slot) noexcept;
    void _materialize_slot_copies_locked(StagingSlot &slot, uint64_t cancellation_tag) noexcept;
    void _flush_slot_locked(uint64_t cancellation_tag) noexcept;
    void _flush_direct_ops_locked() noexcept;
    void _sync_pending_host_waits_locked() noexcept;

    [[nodiscard]] bool _is_cancelled_locked(uint64_t tag) const noexcept;
    void _report_error_locked(DStorageErrorCode code, int64_t native_code,
                              uint64_t tag, luisa::string message, bool fatal_without_callback) noexcept;

    void _execute_read_locked(const DStorageReadCommand::Source &source,
                              const DStorageReadCommand::Request &request,
                              DStorageCompression compression,
                              uint64_t cancellation_tag,
                              bool can_direct,
                              bool preserve_fifo) noexcept;

public:
    HIPDStorageStream(HIPDevice *device, HIPDStorageExt *ext,
                      const DStorageStreamOption &option,
                      std::shared_ptr<hip_dstorage_detail::CopyWorkerPool> copy_pool) noexcept;
    ~HIPDStorageStream() noexcept override;

    void detach_ext() noexcept;
    void dispatch(CommandList &&command_list) noexcept override;
    void synchronize() noexcept override;
    void signal(class HIPEvent *event, uint64_t value) noexcept override;
    void wait(class HIPEvent *event, uint64_t value) noexcept override;

    void set_error_callback(DStorageErrorCallback callback) noexcept;
    [[nodiscard]] DStorageErrorRecord poll_last_error() noexcept;
    void cancel_requests(uint64_t mask, uint64_t value) noexcept;
    [[nodiscard]] DStorageQueueStatus query_status() const noexcept;
};

class HIPDStorageExt final : public DStorageExt {
private:
    HIPDevice *_device{nullptr};
    luisa::spin_mutex _pool_mtx;
    std::shared_ptr<hip_dstorage_detail::CopyWorkerPool> _copy_pool;

    std::mutex _streams_mtx;
    luisa::vector<HIPDStorageStream *> _streams;

    bool _latched{false};
    DStorageConfig _config{};

public:
    explicit HIPDStorageExt(HIPDevice *device) noexcept;
    ~HIPDStorageExt() noexcept;

    [[nodiscard]] DeviceInterface *device() const noexcept override;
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

    void set_stream_error_callback(uint64_t stream_handle,
                                   DStorageErrorCallback callback) noexcept override;
    [[nodiscard]] DStorageErrorRecord poll_stream_last_error(uint64_t stream_handle) noexcept override;
    void cancel_stream_requests(uint64_t stream_handle,
                                uint64_t mask, uint64_t value) noexcept override;
    [[nodiscard]] DStorageQueueStatus query_stream_queue_status(uint64_t stream_handle) const noexcept override;

    [[nodiscard]] bool configure(const DStorageConfig &config) noexcept override;
    [[nodiscard]] DStorageCapabilities query_capabilities() const noexcept override;

    [[nodiscard]] bool supports_compression(Compression algorithm) const noexcept override;
    void compress(const void *data, size_t size_bytes,
                  Compression algorithm, CompressionQuality quality,
                  luisa::vector<std::byte> &result) noexcept override;
    [[nodiscard]] luisa::unique_ptr<DStorageCompressor> create_compressor(
        Compression algorithm,
        CompressionQuality quality = CompressionQuality::Default,
        uint32_t threads = 0u) noexcept override;

    void register_stream(HIPDStorageStream *stream) noexcept;
    void unregister_stream(HIPDStorageStream *stream) noexcept;
    [[nodiscard]] std::shared_ptr<hip_dstorage_detail::CopyWorkerPool> ensure_copy_pool() noexcept;
};

}// namespace luisa::compute::hip
