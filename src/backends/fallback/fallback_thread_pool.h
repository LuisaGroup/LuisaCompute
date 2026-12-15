#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>

#include <luisa/core/stl/vector.h>
#include <luisa/core/stl/memory.h>

namespace luisa::compute::fallback {

// A device-owned persistent worker pool. Each submission is synchronous, and
// concurrent submitters are serialized so one job cannot overwrite another
// job's pool state.
class FallbackThreadPool {

private:
    using Invoke = void (*)(void *, uint64_t, uint64_t) noexcept;

    struct ParallelFor {
        uint64_t count{0u};
        uint64_t grain_size{1u};
        uint64_t chunk_count{0u};
        uint32_t active_workers{0u};
        void *context{nullptr};
        Invoke invoke{nullptr};
    };

    // Each worker owns one contiguous chunk slice (or strided sequence when
    // configured). Keeping each cursor on its own cache line avoids turning
    // chunk acquisition into a global cache-line ping-pong point. Idle workers
    // check `next < home_end` with a relaxed load before stealing one chunk.
    struct alignas(64) WorkerCursor {
        std::atomic_uint64_t next{0u};
        uint64_t home_begin{0u};
        uint64_t home_end{0u};
        uint64_t busy_ns{0u};
        uint64_t home_chunks{0u};
        uint64_t stolen_chunks{0u};
    };

    enum class ScheduleMode : uint8_t {
        contiguous,
        strided,
        dynamic,
    };

private:
    luisa::vector<std::thread> _workers;
    std::mutex _submit_mutex;
    std::mutex _work_mutex;
    std::condition_variable _work_available;
    std::condition_variable _work_done;
    ParallelFor _work{};
    std::unique_ptr<WorkerCursor[]> _worker_cursors;
    alignas(64) std::atomic_uint64_t _dynamic_cursor{0u};
    uint64_t _generation{0u};
    uint32_t _working_workers{0u};
    uint32_t _worker_count{1u};
    ScheduleMode _schedule_mode{ScheduleMode::strided};
    bool _stopping{false};

private:
    void _worker_loop(uint32_t worker_index) noexcept;
    void _parallel_for(uint64_t count, uint64_t grain_size,
                       void *context, Invoke invoke) noexcept;

public:
    explicit FallbackThreadPool(uint32_t worker_count) noexcept;
    ~FallbackThreadPool() noexcept;
    FallbackThreadPool(const FallbackThreadPool &) = delete;
    FallbackThreadPool(FallbackThreadPool &&) = delete;
    FallbackThreadPool &operator=(const FallbackThreadPool &) = delete;
    FallbackThreadPool &operator=(FallbackThreadPool &&) = delete;

    [[nodiscard]] uint32_t worker_count() const noexcept {
        return _worker_count;
    }

    template<typename F>
    void parallel_for(uint64_t count, uint64_t grain_size,
                      F &&function) noexcept {
        using Task = std::remove_reference_t<F>;
        static_assert(
            std::is_nothrow_invocable_v<Task &, uint64_t, uint64_t>,
            "Fallback parallel tasks must be noexcept.");
        _parallel_for(
            count, grain_size,
            const_cast<void *>(static_cast<const void *>(
                std::addressof(function))),
            [](void *context, uint64_t begin, uint64_t end) noexcept {
                (*static_cast<Task *>(context))(begin, end);
            });
    }
};

}// namespace luisa::compute::fallback
