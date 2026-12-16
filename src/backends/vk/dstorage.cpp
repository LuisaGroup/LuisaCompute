// Load Xlib before masking its macros: Volk can defer Xlib.h until VMA
// includes vulkan.h. Keep the frontend enums usable in unity builds too:
// these macros stay undefined for the rest of the translation unit because a
// unity batch includes other backend sources after this file, and restoring
// Xlib's `None`/`Status` poisons their enum names (for example
// `CullMode::None` in native_raster_shader.cpp).
#if defined(VK_USE_PLATFORM_XLIB_KHR)
#include <X11/Xlib.h>
#endif

#undef Status
#undef None

#include "dstorage.h"
#include "device.h"
// The frontend control block (`DStorageFileControl`) and the append receipt are only
// forward declared in the backend header, so the growth coordinator needs the
// complete types here.
#include <luisa/runtime/dstorage.h>
        // The shared Microsoft-compatible GDeflate 1.0 codec: the fallback decodes
        // (and produces) exactly the wire format `dstorage.dll` uses.
        #include "../common/dstorage_gdeflate_cpu.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <thread>
#include <vector>
#include <luisa/core/intrin.h>
#include <luisa/core/magic_enum.h>
#include <luisa/core/platform.h>
#include <luisa/runtime/rhi/pixel.h>
// `StreamSignalEventCommand` signals the staging ring's timeline event in the very
// same native submission as the copy batch it retires.
#include <luisa/backends/ext/batch_copy_cmd.h>
// `CommandList::steal_presents()` returns a `luisa::vector<SwapchainPresent>` by
// value, so the type must be complete here (with the system STL this is an error
// rather than a deferred instantiation).
#include <luisa/runtime/swapchain.h>
#include "event.h"
// The direct transfer engine submits and waits itself: one native submission per
// staging slot through the backend's single submission funnel, and one timeline
// wait per reused slot/command buffer.
#include "queue_submit_plan.h"
#include "timeline_semaphore_plan.h"
#include "log.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace lc::vk {

// File-unique namespace: the backend is built with unity (jumbo) batches, so a
// free name at namespace scope in this file can collide with a sibling's.
namespace vk_dstorage_detail {

        /// Run `body(i)` for every `i` in `[0, count)` on up to `threads` OS threads
        /// (the calling thread participates).  `CopyWorkerPool` only moves
        /// `StagingCopyTask` bytes, so the per-tile GDeflate decode - pure CPU work
        /// with no shared state - gets its own fan-out instead.
        void dstorage_parallel_for(uint32_t count, uint32_t threads,
                                   luisa::function<void(uint32_t)> const &body) noexcept {
            if (count <= 1u || threads <= 1u) {
                for (auto i = 0u; i < count; i++) { body(i); }
                return;
            }
            auto workers = std::min<uint32_t>(threads, count) - 1u;
            std::atomic<uint32_t> next{0u};
            auto run = [&]() noexcept {
                for (;;) {
                    auto i = next.fetch_add(1u, std::memory_order_relaxed);
                    if (i >= count) { return; }
                    body(i);
                }
            };
            std::vector<std::thread> pool;
            pool.reserve(workers);
            for (auto i = 0u; i < workers; i++) { pool.emplace_back(run); }
            run();
            for (auto &thread : pool) { thread.join(); }
        }

        /// Copy `region` rows of `storage` from a source with `eff_row` / `eff_slice`
        /// pitches into tightly packed rows (`tight_row` bytes each).
        void dstorage_repack_tight_rows(std::byte const *src, std::byte *dst,
                                        luisa::compute::PixelStorage storage,
                                        luisa::uint3 region, size_t tight_row,
                                        size_t eff_row, size_t eff_slice) noexcept {
            auto block_rows = luisa::compute::dstorage_texture_row_count(storage, region.y);
            for (auto z = 0u; z < region.z; z++) {
                auto *src_slice = src + static_cast<size_t>(z) * eff_slice;
                auto *dst_slice = dst + static_cast<size_t>(z) * tight_row * block_rows;
                for (auto y = size_t{0u}; y < block_rows; y++) {
                    std::memcpy(dst_slice + y * tight_row,
                                src_slice + y * eff_row,
                                tight_row);
                }
            }
        }

        // Ring slot bounds: a slot is never smaller than 256 KiB (so a small staging
// request still produces few, large copies) and never larger than 16 MiB (so a
// single slot stays comfortably inside one PCIe transfer).
constexpr size_t kMinSlotSize = 256ull << 10;
constexpr size_t kMaxSlotSize = 16ull << 20;
// Preferred slot size when the caller does not override it.  4 MiB keeps one slot
// submission a real DMA burst while a 64 MiB budget still runs the full 16-slot ring,
// which is what overlaps the host fill of slot N+1 with the GPU copy of slot N.  It is
// also the sweet spot for the `cached` ring's L3 footprint: a 20-case sweep over
// 512 KiB ... 16 MiB gave 3.06 ms here against 3.25 ms at 2 MiB and 4.51 ms at
// 512 KiB, and four 4 MiB slots beat four 2 MiB slots (2.90 vs 3.06 ms) because the
// narrower slots put only 8 MiB of DMA in flight.
constexpr size_t kDefaultSlotSize = 4ull << 20;
constexpr size_t kSlotAlignment = 4096u;
// Staging budget when the caller passes `staging_buffer_size == 0`.
constexpr size_t kDefaultStagingBudget = 32ull << 20;
// Download readback ring: an independent budget (a device-to-host staging ring is
// filled by the GPU and drained by the OS I/O, so it is sized - and bounded - on its
// own), a 4 MiB chunk (one chunk is one queue submission, i.e. one DMA burst that
// still pipelines with the host stage of the previous chunk) and four slots by
// default, which is enough to overlap the copy of chunk N+1 with the file write of
// chunk N without turning the ring into a memory hog.
constexpr size_t kDefaultDownloadBudget = 32ull << 20;
constexpr size_t kDefaultDownloadChunk = 4ull << 20;
constexpr size_t kMinDownloadChunk = 4096u;
constexpr size_t kDefaultDownloadSlots = 4u;
// Documented clamps of the download ring geometry.  A caller-supplied
// `download_staging_buffer_size` / `download_chunk_size` is a *request*: the ring
// never allocates outside the value reported back through
// `DStorageStreamInfo`, and a hostile geometry (`SIZE_MAX`, or a chunk larger than
// the budget) resolves to these bounds instead of overflowing the slot count.
constexpr size_t kMaxDownloadChunk = 64ull << 20;
constexpr size_t kMaxDownloadBudget = 1ull << 30;
constexpr uint32_t kMaxDownloadQueueCapacity = 4096u;
// Busy-poll window of `VkDStorageStream::_wait_timeline_sem` /
// `_wait_marker_or_timeline`, in microseconds.  A
// timeline query costs ~1 us, a block/wakeup pair on Windows costs ~20-50 us, and
// the overwhelmingly common case is "the GPU finished while the host filled the
// next slot", so polling briefly is a strict win.  On the reference machine the two
// strictly-ordered cases ran in 11.5/12.0 ms with 0 us, 8.7/9.0 ms with 200 us and
// 7.6/8.3 ms with 500 us (saturating above that), which is why 500 is the default:
// it captures the whole win and never burns a core for longer than one slot
// submission.
constexpr uint32_t kDefaultSpinUs = 500u;
// Documented clamp of `LUISA_VK_DSTORAGE_SLOT_KB`.
constexpr size_t kSlotKbMin = 256u;
constexpr size_t kSlotKbMax = 16384u;
// Bytes a `cached` ring may occupy when the caller does not override the slot count:
// the ring has to stay inside the CPU's last-level cache to be worth anything, and the
// crossover is sharp - 4 x 4 MiB = 16 MiB runs a 256 MiB case in 10.4 ms, while the
// same slots repeated 16 times (64 MiB) thrash L3 and land back at 14.1 ms, i.e.
// exactly the write-combined number the mode exists to beat.  The cap is applied on top
// of `kCachedRingSlots`, so a user-chosen huge `SLOT_KB` cannot silently blow the
// footprint up either (2 slots are always kept: a ring shallower than that could not
// overlap host fill with DMA at all).
constexpr size_t kMaxCachedRingBytes = 16ull << 20;

/// Round `value` up to a multiple of `alignment` (a power of two), saturating at
    /// the largest representable multiple instead of wrapping.  A hostile geometry
    /// (`SIZE_MAX` bytes / chunk) must never turn into a division by zero or an
    /// allocation outside the documented clamps.
    [[nodiscard]] constexpr size_t align_up(size_t value, size_t alignment) noexcept {
        auto const room = std::numeric_limits<size_t>::max() - (alignment - 1u);
        return value > room
                   ? (std::numeric_limits<size_t>::max() & ~(alignment - 1u))
                   : (value + (alignment - 1u)) & ~(alignment - 1u);
    }

// Escape hatch of the direct transfer engine, in the style of the backend's other
// `LUISA_VK_*` knobs: `LUISA_VK_DSTORAGE_DIRECT=0` keeps the historical
// COPY-stream engine on a device that would otherwise submit straight to the
// transfer queue, so the two can be A/B'd with one binary.  Default: enabled.
[[nodiscard]] inline bool direct_engine_enabled() noexcept {
    auto const *env = std::getenv("LUISA_VK_DSTORAGE_DIRECT");
    return env == nullptr || !(env[0] == '0' && env[1] == '\0');
}

// `LUISA_VK_DSTORAGE_HOST_MARKER=0` keeps every direct submission's completion
// on `_timeline_sem` alone: the GPU host-coherent completion marker (a 4-byte
// `vkCmdFillBuffer` tail in every direct command buffer, observed with one
// atomic load instead of a `vkGetSemaphoreCounterValue` that pays the ~19 us
// WDDM KMD fence propagation after e.g. a ~6.4 us 64 KiB DMA) stays disabled.
// Default: enabled.
[[nodiscard]] inline bool host_marker_enabled_from_env() noexcept {
    auto const *env = std::getenv("LUISA_VK_DSTORAGE_HOST_MARKER");
    return env == nullptr || !(env[0] == '0' && env[1] == '\0');
}

// Strict non-empty ASCII decimal parse into a `size_t`.  Returns `fallback` for a
// missing/malformed value and reports it once, so a typo can never silently turn
// into a different tuning than the one that was asked for.
[[nodiscard]] size_t parse_env_size(char const *name, size_t fallback,
                                    size_t min_value, size_t max_value) noexcept {
    auto const *env = std::getenv(name);
    if (env == nullptr || env[0] == '\0') { return fallback; }
    auto const *begin = env;
    char *end = nullptr;
    auto const value = std::strtoull(begin, &end, 10);
    if (end == begin || *end != '\0') {
        LUISA_WARNING("Ignoring {}=\"{}\" (not a number); keeping {}.",
                      name, luisa::string_view{begin}, fallback);
        return fallback;
    }
    return std::clamp(static_cast<size_t>(value), min_value, max_value);
}

// `LUISA_VK_DSTORAGE_SYNC_SPIN_US` (microseconds, 0 = block immediately).
[[nodiscard]] uint32_t sync_spin_us_from_env() noexcept {
    return static_cast<uint32_t>(parse_env_size(
        "LUISA_VK_DSTORAGE_SYNC_SPIN_US", kDefaultSpinUs, 0u, 100'000u));
}

/// Wall clock used only by the *diagnostics* (counters and the injected delay): a
/// monotonic microsecond stamp that cannot be confused with the DStorage timeline.
[[nodiscard]] inline uint64_t steady_us() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

/// `LUISA_VK_DSTORAGE_SCHEDULE=pipelined|serial` - a *diagnostic* schedule selector,
/// parsed once per stream.
///
/// `serial` forces the measured forced-serial baseline the plan asks for: one stage is
/// submitted, its GPU readback completes and its host stage publishes before the next
/// submission is issued.  It never changes the produced bytes and it is never selected
/// by `Auto`; `pipelined` (the default) is the production schedule and an unparsable
/// value is reported loudly and keeps `pipelined`.
[[nodiscard]] bool serial_schedule_from_env() noexcept {
    auto const *env = std::getenv("LUISA_VK_DSTORAGE_SCHEDULE");
    if (env == nullptr || env[0] == '\0') { return false; }
    if (std::strcmp(env, "pipelined") == 0) { return false; }
    if (std::strcmp(env, "serial") == 0) {
        LUISA_INFO("Vulkan DirectStorage download schedule: serial (diagnostic "
                   "forced-serial baseline; LUISA_VK_DSTORAGE_SCHEDULE=serial).");
        return true;
    }
    LUISA_WARNING("Ignoring LUISA_VK_DSTORAGE_SCHEDULE=\"{}\" (expected "
                  "\"pipelined\" or \"serial\"); keeping the pipelined schedule.",
                  luisa::string_view{env});
    return false;
}

/// Decoded `LUISA_VK_DSTORAGE_DELAY_US`.
struct InjectedDelay {
    /// Microseconds to sleep at a selected wait point (0 = hook disabled).
    uint64_t microseconds{0u};
    /// Bitmask of `VkDStorageStream::DownloadDelayPoint`.
    uint32_t mask{0u};
};

/// `LUISA_VK_DSTORAGE_DELAY_US=<us>[:write|metadata|flush|all]` - a frontend to a
/// *real* delay at the publication worker's file write / metadata / flush point,
/// which is the only place the plan allows one (a sleep in the submitter or the
/// coordinator, or in the benchmark harness, is explicitly not evidence).  Only
/// actually injected delays are counted, and the default (unset / `0`) leaves the
/// engine byte-for-byte unchanged.
[[nodiscard]] InjectedDelay delay_from_env() noexcept {
    InjectedDelay delay{};
    auto const *env = std::getenv("LUISA_VK_DSTORAGE_DELAY_US");
    if (env == nullptr || env[0] == '\0') { return delay; }
    auto const *colon = std::strchr(env, ':');
    auto const digits_end = colon != nullptr ? colon : env + std::strlen(env);
    auto value = uint64_t{0u};
    if (digits_end == env || env[0] < '0' || env[0] > '9') {
        // Rejects ``/"-"/"+" and whitespace as well: `strtoull` would otherwise accept
        // them (a leading '-' even wraps around).
        LUISA_WARNING("Ignoring LUISA_VK_DSTORAGE_DELAY_US=\"{}\" (not a number); "
                      "the diagnostic delay stays disabled.",
                      luisa::string_view{env});
        return delay;
    }
    {
        auto const text = std::string{env, static_cast<size_t>(digits_end - env)};
        char *end = nullptr;
        value = std::strtoull(text.c_str(), &end, 10);
        if (end == nullptr || *end != '\0') {
            LUISA_WARNING("Ignoring LUISA_VK_DSTORAGE_DELAY_US=\"{}\" (not a number); "
                          "the diagnostic delay stays disabled.",
                          luisa::string_view{env});
            return delay;
        }
    }
    auto mask = uint32_t{0u};
    if (colon == nullptr) {
        // No selector: every real wait point of the worker.
        mask = 0x7u;
    } else {
        auto const *stage = colon + 1;
        if (std::strcmp(stage, "write") == 0) {
            mask = 0x2u;
        } else if (std::strcmp(stage, "metadata") == 0) {
            mask = 0x1u;
        } else if (std::strcmp(stage, "flush") == 0) {
            mask = 0x4u;
        } else if (std::strcmp(stage, "all") == 0) {
            mask = 0x7u;
        } else {
            LUISA_WARNING("Ignoring LUISA_VK_DSTORAGE_DELAY_US stage \"{}\" (expected "
                          "\"write\", \"metadata\", \"flush\" or \"all\"); the "
                          "diagnostic delay stays disabled.",
                          luisa::string_view{stage});
            return delay;
        }
    }
    if (value == 0u) { return delay; }
    // Bounded so a typo cannot turn a diagnostic run into a hang.
    constexpr auto kMaxDelayUs = uint64_t{10'000'000u};
    delay.microseconds = std::min(value, kMaxDelayUs);
    delay.mask = mask;
    LUISA_WARNING("Vulkan DirectStorage download delay injection: {} us at the "
                  "worker's {} point (LUISA_VK_DSTORAGE_DELAY_US).",
                  delay.microseconds,
                  mask == 0x1u ? "metadata" :
                  mask == 0x2u ? "file-write" :
                  mask == 0x4u ? "flush" :
                                 "metadata/file-write/flush");
    return delay;
}

// `LUISA_VK_DSTORAGE_SLOT_KB` (KiB, 0 = "no override", i.e. keep kDefaultSlotSize).
// A non-zero value is clamped to the documented [kSlotKbMin, kSlotKbMax] window
// rather than rejected, so 1 means 256 KiB and 65536 means 16 MiB.
[[nodiscard]] size_t slot_kb_from_env() noexcept {
    auto const kb = parse_env_size(
        "LUISA_VK_DSTORAGE_SLOT_KB", 0u, 0u, kSlotKbMax);
    return kb == 0u ? 0u : std::clamp(kb, kSlotKbMin, kSlotKbMax);
}

/// `LUISA_VK_DSTORAGE_RING_SLOTS` (0 = auto, i.e. let the staging mode and the
/// budget decide).  A non-zero value is clamped to `2..16` - two slots are the
/// minimum that can overlap a host fill with a GPU copy - and additionally capped by
/// the budget in the constructor, so it can sweep the cached ring's L3 footprint
/// (2/3/4/6/8 slots) without ever allocating more staging memory than the caller
/// asked for.
[[nodiscard]] size_t ring_slots_from_env() noexcept {
    auto const slots = parse_env_size("LUISA_VK_DSTORAGE_RING_SLOTS", 0u, 0u, 16u);
    return slots == 0u ? 0u : std::clamp(slots, size_t{2u}, size_t{16u});
}

/// Staging memory mode of the ring's slots.
///
/// * `cached` (`auto` default) - HOST_VISIBLE | HOST_COHERENT |
///   HOST_CACHED system memory.  A write-combined slot costs *three* DRAM
///   round-trips per staged byte (CPU read of the source, CPU write of the slot,
///   GPU DMA read of the slot); with a compact ring that stays resident in the
///   CPU's last-level cache the last two collapse: the host fill only dirties L3
///   lines (no DRAM write) and the GPU's PCIe read snoops those lines (no DRAM
///   read), so a 256 MiB read moves 256 MiB of DRAM traffic instead of 768 MiB.
///   On the reference machine (DDR5-4800, ~57 GB/s sustained) that is
///   14.3 ms -> 10.4 ms, i.e. 19 GB/s -> 26 GB/s, matching zero-copy CUDA
///   (10.0 ms).  Two conditions make it work, and both are enforced: the ring must
///   stay small (see `kCachedRingSlots`: 16 x 4 MiB = 64 MiB thrashes L3 and lands
///   right back at 14.1 ms) and the fill must be fanned out over several cores,
///   because HOST_CACHED stores are read-for-ownership stores - one thread sustains
///   only ~14.8 ms on that same 256 MiB case while four to six threads reach
///   10.4 ms.
/// * `wc` (fallback of `auto`) - `VMA_MEMORY_USAGE_AUTO_PREFER_HOST` plus
///   HOST_ACCESS_SEQUENTIAL_WRITE, i.e. write-combined host memory.  The fill is a
///   series of short bursts (one per request) rather than one long streaming pass,
///   and for that shape plain write-combined DRAM beats posted writes through the
///   BAR: with the deferred/fanned-out fill the 20-case geomean was 2.92 ms here
///   against 2.95 ms for `upload`, and the gap was concentrated exactly in the
///   fragment patterns (`frag 64k ordered` 3.03 vs 3.68 ms, `multifile 64k ordered`
///   0.85 vs 1.00 ms).  It also needs no BAR-size guard, because it never claims
///   device-local memory.
/// * `upload` - `VMA_MEMORY_USAGE_CPU_TO_GPU`, i.e. HOST_VISIBLE with DEVICE_LOCAL
///   preferred.  On a Resizable-BAR board this lands in DEVICE_LOCAL |
///   HOST_VISIBLE (the BAR window), so the copy reads its source out of VRAM
///   instead of pulling it over PCIe, which is still the best shape for one huge
///   streaming transfer (the 256 MiB cases ran 13.6 ms here against 13.9 ms for
///   `wc`).  The mode is guarded at runtime: it is only used when the ring's whole
///   footprint is a small fraction of the host-visible device-local heap (see
///   `bar_can_hold_ring`), because on a non-ReBAR board that window can be as small
///   as 256 MiB.
enum class StagingMem : uint8_t {
    WriteCombined,
    Cached,
    Upload,
};

[[nodiscard]] AccessType staging_access(StagingMem mem) noexcept {
    switch (mem) {
        case StagingMem::Cached: return AccessType::kHostCachedUpload;
        case StagingMem::Upload: return AccessType::kUpload;
        case StagingMem::WriteCombined: break;
    }
    return AccessType::kHostSequentialUpload;
}

[[nodiscard]] const char *staging_mem_name(StagingMem mem) noexcept {
    switch (mem) {
        case StagingMem::Cached: return "cached";
        case StagingMem::Upload: return "upload";
        case StagingMem::WriteCombined: break;
    }
    return "wc";
}

/// True iff the device exposes at least one memory type that is simultaneously
/// HOST_VISIBLE, HOST_COHERENT and HOST_CACHED - the only shape the L3-resident
/// ring can use.  Reported separately from the request itself because VMA only
/// *prefers* HOST_CACHED: a device without such a type would silently hand out an
/// uncached slot, where the coherent cached ring's whole win disappears (and its
/// read-for-ownership stores become a loss), so `auto` must not pick it there.
[[nodiscard]] bool has_coherent_cached_memory(
    VkPhysicalDeviceMemoryProperties const &properties) noexcept {
    constexpr auto kRequired = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                               VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    for (auto i = uint32_t{0u}; i < properties.memoryTypeCount; ++i) {
        if ((properties.memoryTypes[i].propertyFlags & kRequired) == kRequired) {
            return true;
        }
    }
    return false;
}

/// Threads from which `auto` switches to the coherent cached ring.  The cached fill
/// needs a fan-out (HOST_CACHED stores are read-for-ownership stores, so one core
/// stalls on every cache line it is about to overwrite), so a deliberately
/// single-threaded stream - `LUISA_VK_DSTORAGE_COPY_THREADS=1`, or a machine with a
/// single core - keeps write-combined memory, where one core already saturates the
/// memory fabric.
constexpr uint32_t kCachedMinCopyThreads = 2u;

/// `LUISA_VK_DSTORAGE_STAGING_MEM` = `upload` | `wc` | `cached`; and `auto` (the
/// default when unset/empty), which picks the coherent cached ring when the fill can
/// be fanned out and the device exposes coherent cached host memory, and
/// write-combined memory otherwise.
[[nodiscard]] StagingMem staging_mem_from_env(
    VkPhysicalDeviceMemoryProperties const &properties,
    uint32_t copy_threads) noexcept {
    auto const *env = std::getenv("LUISA_VK_DSTORAGE_STAGING_MEM");
    if (env == nullptr || env[0] == '\0') {
        return copy_threads >= kCachedMinCopyThreads &&
                       has_coherent_cached_memory(properties) ?
                   StagingMem::Cached :
                   StagingMem::WriteCombined;
    }
    luisa::string_view const value{env};
    if (value == "wc") { return StagingMem::WriteCombined; }
    if (value == "cached") { return StagingMem::Cached; }
    if (value == "upload") { return StagingMem::Upload; }
    if (value == "auto") {
        // `auto` re-applies the selection above, so the automatic mode itself can be
        // A/B'd against an explicit one with one binary.
        return copy_threads >= kCachedMinCopyThreads &&
                       has_coherent_cached_memory(properties) ?
                   StagingMem::Cached :
                   StagingMem::WriteCombined;
    }
    LUISA_WARNING(
        "Ignoring LUISA_VK_DSTORAGE_STAGING_MEM=\"{}\" (expected \"wc\", "
        "\"upload\", \"cached\" or \"auto\"); using \"auto\".",
        value);
    return copy_threads >= kCachedMinCopyThreads &&
                   has_coherent_cached_memory(properties) ?
               StagingMem::Cached :
               StagingMem::WriteCombined;
}

/// True when the host-visible device-local memory (the BAR window) can hold
/// `ring_bytes` many times over.
///
/// `VMA_MEMORY_USAGE_CPU_TO_GPU` only *prefers* DEVICE_LOCAL, so an insufficient
/// BAR never fails the allocation - it silently degrades to ordinary host memory
/// while still having consumed the window for as long as the slot lives.  On a
/// non-ReBAR board that window is often 256 MiB, where a 64 MiB ring would take a
/// quarter of it away from real resources; the ring therefore only claims it when
/// the ring is at most 1/8 of the reported heap.
[[nodiscard]] bool bar_can_hold_ring(
    VkPhysicalDeviceMemoryProperties const &properties,
    size_t ring_bytes) noexcept {
    auto bar_bytes = VkDeviceSize{0u};
    for (auto i = uint32_t{0u}; i < properties.memoryTypeCount; ++i) {
        auto const &type = properties.memoryTypes[i];
        if ((type.propertyFlags & (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) ==
            (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
            bar_bytes = std::max(
                bar_bytes, properties.memoryHeaps[type.heapIndex].size);
        }
    }
    return bar_bytes >= 8u * static_cast<VkDeviceSize>(ring_bytes);
}

// ---------------------------------------------------------------------------
// VK_EXT_external_memory_host zero-copy import
// ---------------------------------------------------------------------------

/// `LUISA_VK_DSTORAGE_HOST_IMPORT` (1 = attempt zero-copy import of pinned host
/// ranges and mapped files when the device negotiated the extension, 0 = keep
/// every source on the staging ring).  Default: enabled.
[[nodiscard]] inline bool host_import_enabled_from_env() noexcept {
    return parse_env_size("LUISA_VK_DSTORAGE_HOST_IMPORT", 1u, 0u, 1u) != 0u;
}

/// Cached OS page size (4096 when the query fails), used to bound the
/// page-rounding of an imported host pointer.
[[nodiscard]] size_t os_page_size() noexcept {
    static auto const page_size = []() noexcept -> size_t {
#if defined(_WIN32)
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        return info.dwPageSize != 0u ? static_cast<size_t>(info.dwPageSize) :
                                       size_t{4096u};
#else
        auto const value = ::sysconf(_SC_PAGESIZE);
        return value > 0 ? static_cast<size_t>(value) : size_t{4096u};
#endif
    }();
    return page_size;
}

/// True when every page of `[aligned_addr, aligned_addr + aligned_size)` is
/// committed, private, writable host memory (`MEM_PRIVATE` + `PAGE_READWRITE`)
/// that can safely be imported via `VK_EXT_external_memory_host`.
///
/// NOTE: On NVIDIA drivers (610.x–621.x), attempting `vkAllocateMemory` with
/// `VK_EXT_external_memory_host` on read-only (`PAGE_READONLY`) or file-backed
/// (`MEM_MAPPED`) pages fails with `VK_ERROR_OUT_OF_DEVICE_MEMORY` and can poison
/// subsequent `vkAllocateMemory` calls on the same `VkInstance`.  Pre-filtering
/// via `VirtualQuery` ensures we only hand safe writable private allocations to
/// `vkAllocateMemory`.
[[nodiscard]] bool verify_host_pages_importable(
    uintptr_t aligned_addr, size_t aligned_size) noexcept {
#if defined(_WIN32)
    auto const end = aligned_addr + aligned_size;
    auto addr = aligned_addr;
    while (addr < end) {
        MEMORY_BASIC_INFORMATION mbi{};
        if (::VirtualQuery(reinterpret_cast<LPCVOID>(addr), &mbi, sizeof(mbi)) == 0u) {
            return false;
        }
        auto const base_protect = mbi.Protect & 0xffu;
        bool const writable = base_protect == PAGE_READWRITE ||
                              base_protect == PAGE_EXECUTE_READWRITE;
        if (mbi.State != MEM_COMMIT ||
            mbi.Type != MEM_PRIVATE ||
            !writable ||
            (mbi.Protect & PAGE_GUARD) != 0u) {
            return false;
        }
        auto const region_end =
            reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
        if (region_end <= addr) { return false; }// no-progress / overflow guard
        addr = region_end;
    }
    return true;
#else
    // On POSIX, callers only import anonymous writable host allocations (never
    // read-only file mappings), and `align <= os_page_size()` keeps page rounding
    // inside pages already touched by `[ptr, ptr + size_bytes)`.
    return true;
#endif
}

VkImportedHostBuffer::VkImportedHostBuffer(VkImportedHostBuffer &&other) noexcept
    : _vk_device{other._vk_device}, _buffer{other._buffer}, _memory{other._memory},
      _base_offset{other._base_offset}, _imported_size{other._imported_size} {
    other._vk_device = VK_NULL_HANDLE;
    other._buffer = VK_NULL_HANDLE;
    other._memory = VK_NULL_HANDLE;
    other._base_offset = 0u;
    other._imported_size = 0u;
}

VkImportedHostBuffer &VkImportedHostBuffer::operator=(
    VkImportedHostBuffer &&other) noexcept {
    if (this != &other) {
        reset();
        _vk_device = other._vk_device;
        _buffer = other._buffer;
        _memory = other._memory;
        _base_offset = other._base_offset;
        _imported_size = other._imported_size;
        other._vk_device = VK_NULL_HANDLE;
        other._buffer = VK_NULL_HANDLE;
        other._memory = VK_NULL_HANDLE;
        other._base_offset = 0u;
        other._imported_size = 0u;
    }
    return *this;
}

void VkImportedHostBuffer::reset() noexcept {
    if (_vk_device != VK_NULL_HANDLE) {
        if (_buffer != VK_NULL_HANDLE) {
            vkDestroyBuffer(_vk_device, _buffer, Device::alloc_callbacks());
        }
        if (_memory != VK_NULL_HANDLE) {
            vkFreeMemory(_vk_device, _memory, Device::alloc_callbacks());
        }
    }
    _vk_device = VK_NULL_HANDLE;
    _buffer = VK_NULL_HANDLE;
    _memory = VK_NULL_HANDLE;
    _base_offset = 0u;
    _imported_size = 0u;
}

bool VkImportedHostBuffer::try_import(Device *device, const void *ptr, size_t size_bytes,
                                      bool is_file_mapping, bool writable) noexcept {
    reset();
    if (!host_import_enabled_from_env() || device == nullptr ||
        !device->external_memory_host_enabled() || ptr == nullptr || size_bytes == 0u ||
        vkGetMemoryHostPointerPropertiesEXT == nullptr) {
        return false;
    }
    // Read-only file mappings (`MapViewOfFile` / `mmap(PROT_READ)`) are rejected
    // by NVIDIA's `VK_EXT_external_memory_host` (and a failed import can poison
    // the VkInstance allocator state on 610.x-621.x drivers), so keep file sources
    // on the pipelined staging ring and only import writable private host ranges.
    if (is_file_mapping) { return false; }
    auto const align = static_cast<size_t>(device->min_imported_host_pointer_alignment());
    // Skip tiny sub-page allocations: they stay on the staging ring without
    // pinning shared heap pages.
    if (align == 0u || size_bytes < align) { return false; }
    // Round the range out to the import alignment.  Whenever the rounded window
    // covers more than the caller's bytes it must stay inside pages the OS has
    // already committed for this mapping, otherwise the driver would pin
    // unrelated (or inaccessible) memory.
    auto const addr = reinterpret_cast<uintptr_t>(ptr);
    auto const aligned_addr = addr & ~(static_cast<uintptr_t>(align) - 1u);
    auto const base_offset = static_cast<size_t>(addr - aligned_addr);
    auto const aligned_size = align_up(base_offset + size_bytes, align);
    if (aligned_size < size_bytes) { return false; }// overflow guard
    if ((base_offset != 0u || aligned_size != size_bytes) && align > os_page_size()) {
        return false;
    }
    if (!verify_host_pages_importable(aligned_addr, aligned_size)) { return false; }
    auto *aligned_ptr = reinterpret_cast<void *>(aligned_addr);
    auto const vk_device = device->logic_device();
    auto const handle_type = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    auto const &memory_properties = device->allocator().memory_properties();
    VkMemoryHostPointerPropertiesEXT host_props{
        .sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT,
        .pNext = nullptr,
        .memoryTypeBits = 0u};
    if (vkGetMemoryHostPointerPropertiesEXT(
            vk_device, handle_type, aligned_ptr, &host_props) != VK_SUCCESS ||
        host_props.memoryTypeBits == 0u) {
        return false;
    }
    VkExternalMemoryBufferCreateInfo external_info{
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .handleTypes = static_cast<VkExternalMemoryHandleTypeFlags>(handle_type)};
    VkBufferCreateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.pNext = &external_info;
    buffer_info.size = static_cast<VkDeviceSize>(aligned_size);
    // A `Download`/`Bidirectional` range is a legal `vkCmdCopyBuffer` *destination*
    // only when the imported buffer was created with TRANSFER_DST
    // (VUID-vkCmdCopyBuffer-dstBuffer-00032); an upload source keeps the exact
    // previous mask.
    buffer_info.usage = static_cast<VkBufferUsageFlags>(
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        (writable ? VK_BUFFER_USAGE_TRANSFER_DST_BIT : 0u));
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf = VK_NULL_HANDLE;
    if (vkCreateBuffer(vk_device, &buffer_info, Device::alloc_callbacks(), &buf) != VK_SUCCESS) {
        return false;
    }
    VkMemoryRequirements mem_reqs{};
    vkGetBufferMemoryRequirements(vk_device, buf, &mem_reqs);
    if (mem_reqs.size > static_cast<VkDeviceSize>(aligned_size) ||
        (mem_reqs.alignment != 0u &&
         (aligned_addr % static_cast<uintptr_t>(mem_reqs.alignment)) != 0u)) {
        vkDestroyBuffer(vk_device, buf, Device::alloc_callbacks());
        return false;
    }
    auto const valid_bits = mem_reqs.memoryTypeBits & host_props.memoryTypeBits;
    constexpr auto kRequired = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    auto mem_type_idx = std::numeric_limits<uint32_t>::max();
    VkMemoryPropertyFlags chosen_flags = 0u;
    for (auto m = 0u; m < memory_properties.memoryTypeCount; ++m) {
        if ((valid_bits & (1u << m)) == 0u) { continue; }
        auto const flags = memory_properties.memoryTypes[m].propertyFlags;
        if ((flags & kRequired) != kRequired) { continue; }
        if ((flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0u) {
            mem_type_idx = m;
            chosen_flags = flags;
            break;
        }
        if (mem_type_idx == std::numeric_limits<uint32_t>::max()) {
            mem_type_idx = m;
            chosen_flags = flags;
        }
    }
    if (mem_type_idx == std::numeric_limits<uint32_t>::max()) {
        vkDestroyBuffer(vk_device, buf, Device::alloc_callbacks());
        return false;
    }
    VkImportMemoryHostPointerInfoEXT import_info{
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
        .pNext = nullptr,
        .handleType = handle_type,
        .pHostPointer = aligned_ptr};
    VkMemoryAllocateInfo alloc_info{
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &import_info,
        .allocationSize = static_cast<VkDeviceSize>(aligned_size),
        .memoryTypeIndex = mem_type_idx};
    VkDeviceMemory mem = VK_NULL_HANDLE;
    auto const alloc_res = vkAllocateMemory(vk_device, &alloc_info, Device::alloc_callbacks(), &mem);
    if (alloc_res != VK_SUCCESS) {
        static std::atomic<bool> reported_refused{false};
        if (!reported_refused.exchange(true, std::memory_order_relaxed)) {
            LUISA_INFO(
                "Vulkan DirectStorage zero-copy host import refused "
                "(vkAllocateMemory={}, memType={}, alignedSize={}); using staging ring.",
                static_cast<int32_t>(alloc_res), mem_type_idx, aligned_size);
        }
        vkDestroyBuffer(vk_device, buf, Device::alloc_callbacks());
        return false;
    }
    if (vkBindBufferMemory(vk_device, buf, mem, 0u) != VK_SUCCESS) {
        vkFreeMemory(vk_device, mem, Device::alloc_callbacks());
        vkDestroyBuffer(vk_device, buf, Device::alloc_callbacks());
        return false;
    }
    _vk_device = vk_device;
    _buffer = buf;
    _memory = mem;
    _base_offset = base_offset;
    _imported_size = aligned_size;
    static std::atomic<bool> reported_host{false};
    if (!reported_host.exchange(true, std::memory_order_relaxed)) {
        LUISA_INFO(
            "Vulkan DirectStorage zero-copy host import active: handleType={:#x}, "
            "memType={} (flags={:#x}), imported_size={} byte(s), "
            "base_offset={} byte(s).",
            static_cast<uint32_t>(handle_type), mem_type_idx,
            static_cast<uint32_t>(chosen_flags), aligned_size, base_offset);
    }
    return true;
}

// ---------------------------------------------------------------------------
// shared low-latency staging copy pool
// ---------------------------------------------------------------------------
//
// Filling a staging slot is a pure host `memcpy` loop, and it is the critical path
// of every streaming case: the GPU DMA of slot N overlaps with the host fill of slot
// N+1, so the throughput of a 256 MiB request is `max(fill, DMA)` and the measured
// `_wait_timeline` time of those cases is only ~0.2 ms.
//
// Into *write-combined* memory that fill is limited by the memory fabric rather than
// by the core issuing the stores: one core sustains ~17.5 GB/s, a second thread moves
// that by 0%, and the DX backend's native staging path lands on the same ~19 GB/s.  So
// with a write-combined ring the fan-out is only insurance for a host whose
// single-core store bandwidth is below the fabric limit.
//
// Into coherent *cached* staging memory - the `cached` ring this backend ships by
// default when the fill can be fanned out (see `StagingMem`) - the fill is made of
// read-for-ownership stores instead: one core stalls on every cache line it is about
// to overwrite (14.8 ms on a 256 MiB case, i.e. no better than write-combined) while 8
// threads reach 10.4 ms (26 GB/s, the same as zero-copy CUDA).  There the fan-out below
// is *the* critical piece of the design rather than a neutral extra, and the 20-case
// geomean follows it: 3.25 ms with 2 threads, 3.23 ms with 4, 3.16 ms with 6 and
// 3.04 ms with 8.
//
// The pool below splits one slot's copy job over `copy_threads` threads - the
// calling thread plus `copy_threads - 1` background workers - with sub-microsecond
// dispatch latency, which matters because a slot is only a few hundred
// microseconds of work in the fast cases:
//
//   * the caller publishes the job (base pointer + task array + per-worker slices),
//     sets `remaining` to the number of background workers and bumps `generation`;
//   * only *then* does it run slice 0 itself, i.e. genuinely in parallel with the
//     workers, and finally spin-waits on `remaining`;
//   * a worker that is already spinning sees the new generation within ~8 PAUSE slots
//     (tens of nanoseconds); only a *sleeping* worker costs a mutex + `notify_all`
//     (~50 us, the reason a batch smaller than two slots is copied inline), and the
//     caller only pays that when `sleeping_count` is non-zero;
//   * after finishing a slice a worker keeps spinning for `kWorkerIdleSpinMs`, so
//     the 16 consecutive slots of one burst never wake a thread at all.
//
// Publication and wake-up use a Dekker handshake (`generation` store against
// `sleeping_count` load) whose both sides are `seq_cst`: see the comments in `run()`
// and `_worker_main()` for why release/acquire would be a lost-wakeup bug there.
//
// Threads are started lazily by the first job that actually needs them, so a stream
// that only ever copies a few KiB spawns nothing.
//
// This pool is the *only* executor, also when a marl fiber scheduler
// (`luisa::fiber`) is bound on the calling thread: one `fiber::schedule` per flushed
// slot pays a scheduler hop for every slot of a burst, and 8 fibers measured 14.5 ms
// on the 256 MiB disk case against 10.4 ms for eight dedicated threads.  Over 40
// alternating runs per arm the fiber executor put 12 of its runs into the >11.2 ms
// mode of that case, this pool none (an earlier 50-pair sweep measured 25 against 6).

/// Upper bound of `LUISA_VK_DSTORAGE_COPY_THREADS`.
constexpr uint32_t kMaxCopyThreads = 16u;
/// Threads used when `LUISA_VK_DSTORAGE_COPY_THREADS` is not set (capped by the
/// machine, see `default_copy_threads()`).
///
/// Eight, because the default ring is coherent *cached* memory and its fill is made of
/// read-for-ownership stores: one core stalls on every line it is about to overwrite
/// (14.8 ms on a 256 MiB case, i.e. no better than write-combined) while 8 threads
/// reach 10.4 ms.  The 20-case geomean tracks it on the cached `4 x 4 MiB` ring
/// (3.25 / 3.23 / 3.16 / 3.04 ms for 2 / 4 / 6 / 8 threads), with 8 threads ~2.5%
/// ahead of 4 and 6 in *every* case group (large 10.4 vs 10.5 ms, `frag 64k` 2.84 vs
/// 3.03 ms, `multifile` 0.80 vs 0.85 ms).  Past eight the fill saturates the memory
/// fabric again (12 threads measure equal to 8 within noise).
constexpr uint32_t kDefaultCopyThreads = 8u;
/// Staged bytes of a whole `dispatch()` below which the batch is copied inline by the
/// calling thread, and `LUISA_VK_DSTORAGE_PARALLEL_KB`'s default.
///
/// The deferred path pays a fixed cost - one task record per staged chunk, one extra
/// pass over them, and (when the workers are asleep) a ~50 us condvar wake-up - so the
/// threshold has to be a whole-batch one: a write-combined ring best matched a *high*
/// one (8 MiB = two `wc` slots), where only batches that also pipelined paid off.  The
/// cached ring inverted that, because its fill *needs* the fan-out, so the threshold
/// now has to be low enough to defer the 4 MiB fragment batches, which are exactly one
/// slot.  256/512/1024/4096/8192 KiB measured 2.64 / 2.65 / 2.63 / 2.64 / 2.74 ms,
/// i.e. everything up to one slot is equivalent and 8192 KiB is 4% worse because it
/// leaves those 4 MiB batches inline (0.747 ms against 0.573 ms).  1 MiB is the pick:
/// it defers every batch that is at least a quarter of a slot while a single 64 KiB
/// request (0.4% of a slot) still stays inline.  0 disables the deferred path
/// entirely.
constexpr size_t kDefaultParallelKb = 1024u;
/// Smallest adaptive flush unit of a `dispatch()`, i.e. the lower clamp of the
/// per-dispatch submission granularity (see the gate in `dispatch()`).
///
/// A batch whose buffer destinations are spread over the ring submits partially filled
/// slots, so the DMA of one unit overlaps the host fill of the next one instead of the
/// batch being "fill a slot, then DMA it".  The unit has to stay a real DMA burst (one
/// submission is only ~1 us, and a shorter unit also shortens the DMA that is in
/// flight), and 256 KiB is the smallest ring slot a stream can be configured with, so
/// the unit never drops below the smallest legal slot geometry.
constexpr size_t kMinAdaptiveFlushBytes = 256ull << 10;
/// How long a worker keeps spinning for the next generation before it blocks. Two
/// milliseconds covers the gap between two slots of a 16-slot burst many times
/// over, and costs nothing once the burst ends (the worker then sleeps on the
/// condition variable and burns no CPU at all).
constexpr auto kWorkerIdleSpinMs = std::chrono::milliseconds{2};
/// PAUSE slots between two generation polls of a spinning worker.  The poll itself is
/// one atomic load, so a batch of a handful of PAUSE instructions keeps the wake-up
/// latency at a few tens of nanoseconds instead of the microseconds a 256-PAUSE batch
/// costs - which matters because a slot can be only ~200 us of work.
constexpr uint32_t kPollPauses = 8u;
/// Polls between two `steady_clock::now()` calls (a `QueryPerformanceCounter` on
/// Windows).  Only the idle deadline needs a clock, so reading it once per 64 polls
/// removes the QPC overhead from the hot poll loop entirely.
constexpr uint32_t kPollsPerClockCheck = 64u;

/// Default of `LUISA_VK_DSTORAGE_COPY_THREADS`, capped by the machine: the calling
/// thread already does one share of every job, so the default is half the hardware
/// threads (the copy is bandwidth-bound, and leaving the other half to the driver,
/// the validation layer and the OS keeps the fill from being descheduled) clamped to
/// `kDefaultCopyThreads` - and a single-core host must not spawn a worker at all
/// (that would only steal cycles from the one core doing the copies).
[[nodiscard]] uint32_t default_copy_threads() noexcept {
    auto const hw = std::thread::hardware_concurrency();
    if (hw == 0u) { return 1u; }
    return std::clamp(hw / 2u, 1u, kDefaultCopyThreads);
}

/// `LUISA_VK_DSTORAGE_COPY_THREADS` (1 = purely inline, no worker threads).
[[nodiscard]] uint32_t copy_threads_from_env() noexcept {
    return static_cast<uint32_t>(parse_env_size(
        "LUISA_VK_DSTORAGE_COPY_THREADS", default_copy_threads(),
        1u, kMaxCopyThreads));
}

/// `LUISA_VK_DSTORAGE_PARALLEL_KB`: minimum staged bytes of a *whole dispatch* before
/// its host copies are deferred to `_materialize_slot_copies` and possibly fanned out
/// (0 disables the pool entirely, i.e. every request is copied inline).
[[nodiscard]] size_t parallel_kb_from_env() noexcept {
    return parse_env_size(
        "LUISA_VK_DSTORAGE_PARALLEL_KB", kDefaultParallelKb, 0u, 1u << 20u);
}

/// `[begin, end)` index range of the task array one thread copies.
struct WorkerSlice {
    size_t begin{0u};
    size_t end{0u};
};

/// Lightweight atomic failure capture of one `CopyWorkerPool` run.
struct CopyErrorState {
    std::atomic<bool> failed{false};
    std::atomic<size_t> first_task{std::numeric_limits<size_t>::max()};
};

/// Copies every task in `slice`.  The single definition of "how a slice is copied",
/// so the inline caller and the background workers cannot diverge.
inline void copy_slice(std::byte *base, StagingCopyTask const *tasks,
                       WorkerSlice slice, CopyErrorState *error_state = nullptr) noexcept {
    for (auto i = slice.begin; i < slice.end; ++i) {
        if (error_state != nullptr &&
            error_state->failed.load(std::memory_order_relaxed)) {
            return;
        }
        auto const &task = tasks[i];
        if (task.src != nullptr) {
            std::memcpy(base + task.dst_off, task.src, task.size);
        } else if (task.file == nullptr ||
                   !task.file->read(task.file_offset, task.size, base + task.dst_off)) {
            if (error_state != nullptr) {
                bool expected = false;
                if (error_state->failed.compare_exchange_strong(
                        expected, true, std::memory_order_acq_rel)) {
                    error_state->first_task.store(i, std::memory_order_release);
                }
            }
            return;
        }
    }
}

class CopyWorkerPool {

private:
    /// Threads of one job, including the caller.
    uint32_t _thread_count{1u};
    /// The background workers (`_thread_count - 1` of them, started on demand).
    std::vector<std::thread> _threads;
    std::atomic<uint32_t> _started{0u};

    /// Serialises whole jobs.  Streams submit one slot at a time and never contend
    /// in practice, so a plain mutex keeps the publication protocol simple and
    /// trivially race-free instead of giving every stream its own job slot.
    std::mutex _run_mtx;

    // ---- published job, valid between the generation bump and `remaining == 0` --
    std::byte *_job_base{nullptr};
    StagingCopyTask const *_job_tasks{nullptr};
    CopyErrorState *_job_error{nullptr};
    WorkerSlice _job_slices[kMaxCopyThreads]{};

    // ---- wake-up protocol ------------------------------------------------------
    std::mutex _mtx;
    std::condition_variable _cv;
    /// Bumped once per job; a worker that observed `g` waits for anything but `g`.
    std::atomic<uint64_t> _generation{0u};
    /// Background workers that have not finished the current job yet.
    std::atomic<uint32_t> _remaining{0u};
    /// Workers currently blocked on `_cv` (0 while a burst is running).
    std::atomic<uint32_t> _sleeping{0u};
    std::atomic<bool> _stop{false};

    void _ensure_workers() noexcept;
    void _worker_main(uint32_t index) noexcept;

public:
    explicit CopyWorkerPool(uint32_t thread_count) noexcept
        : _thread_count{std::clamp(thread_count, 1u, kMaxCopyThreads)} {}
    ~CopyWorkerPool() noexcept;
    CopyWorkerPool(CopyWorkerPool const &) noexcept = delete;
    CopyWorkerPool(CopyWorkerPool &&) noexcept = delete;
    CopyWorkerPool &operator=(CopyWorkerPool const &) noexcept = delete;
    CopyWorkerPool &operator=(CopyWorkerPool &&) noexcept = delete;

    [[nodiscard]] uint32_t thread_count() const noexcept { return _thread_count; }

    /// Runs `slices[0]` on the calling thread and the rest on the workers, and
    /// returns once every slice has been copied.  `slices` must hold exactly
    /// `thread_count()` entries.
    void run(std::byte *base, StagingCopyTask const *tasks,
             WorkerSlice const *slices, CopyErrorState *error_state = nullptr) noexcept;
};

void CopyWorkerPool::_ensure_workers() noexcept {
    auto const want = _thread_count - 1u;
    if (_started.load(std::memory_order_acquire) == want) { return; }
    _threads.reserve(want);
    for (auto i = uint32_t{0u}; i < want; ++i) {
        _threads.emplace_back([this, i] { _worker_main(i + 1u); });
    }
    // Every worker publishes itself only after it latched the current generation,
    // so by the time this returns no worker can miss the very first job.
    while (_started.load(std::memory_order_acquire) != want) { LUISA_INTRIN_PAUSE(); }
}

void CopyWorkerPool::_worker_main(uint32_t index) noexcept {
    auto seen = _generation.load(std::memory_order_seq_cst);
    _started.fetch_add(1u, std::memory_order_release);
    while (true) {
        bool have_job = false;
        {
            // Fast path: the next slot of the burst usually arrives while we are
            // still inside this window, which is what makes a 16-slot burst cost
            // one wake-up instead of sixteen.  The inner loop re-reads the generation
            // every `kPollPauses` PAUSE slots and only touches the clock once per
            // `kPollsPerClockCheck` polls, so a warm worker notices a new job within
            // a few tens of nanoseconds and the loop burns no QPC throughput.
            auto const deadline = std::chrono::steady_clock::now() + kWorkerIdleSpinMs;
            for (auto poll = uint32_t{0u};; ++poll) {
                // `seq_cst` pairs with the destructor's `seq_cst` store *before* its
                // generation bump: a worker that observes the new generation can then
                // never go on to copy a job published by an already-dead pool.
                if (_stop.load(std::memory_order_seq_cst)) { return; }
                auto const generation = _generation.load(std::memory_order_seq_cst);
                if (generation != seen) {
                    seen = generation;
                    have_job = true;
                    break;
                }
                for (auto k = uint32_t{0u}; k < kPollPauses; ++k) { LUISA_INTRIN_PAUSE(); }
                if (poll % kPollsPerClockCheck == kPollsPerClockCheck - 1u &&
                    std::chrono::steady_clock::now() >= deadline) {
                    break;
                }
            }
            if (!have_job) {
                std::unique_lock lck{_mtx};
                // `seq_cst` here is the Dekker counterpart of `run()`'s
                // `seq_cst` generation bump followed by its `seq_cst` `_sleeping`
                // load: without it, x86-64 store-load (and weaker ARM ordering) could
                // let both sides miss each other and the worker would sleep forever.
                _sleeping.fetch_add(1u, std::memory_order_seq_cst);
                _cv.wait(lck, [this, seen] noexcept {
                    return _stop.load(std::memory_order_relaxed) ||
                           _generation.load(std::memory_order_seq_cst) != seen;
                });
                _sleeping.fetch_sub(1u, std::memory_order_seq_cst);
                if (_stop.load(std::memory_order_relaxed)) { return; }
                seen = _generation.load(std::memory_order_seq_cst);
            }
        }
        // The destructor bumps the generation too (only to wake the sleepers); it never
        // runs concurrently with a job, so a stop observed here means this thread is
        // free to leave without touching the published job.
        if (_stop.load(std::memory_order_seq_cst)) { return; }
        // `_job_slices` and the job pointers were published before the generation
        // bump this thread just observed (seq_cst), so they are visible.
        if (index < kMaxCopyThreads) {
            copy_slice(_job_base, _job_tasks, _job_slices[index], _job_error);
        }
        _remaining.fetch_sub(1u, std::memory_order_release);
    }
}

void CopyWorkerPool::run(std::byte *base, StagingCopyTask const *tasks,
                         WorkerSlice const *slices, CopyErrorState *error_state) noexcept {
    // Single-threaded pool: the whole job is this thread's slice, and there is nothing
    // to publish (no worker can ever be woken).
    if (_thread_count <= 1u) {
        copy_slice(base, tasks, slices[0], error_state);
        return;
    }
    std::lock_guard run_lock{_run_mtx};
    _job_base = base;
    _job_tasks = tasks;
    _job_error = error_state;
    for (auto i = uint32_t{0u}; i < _thread_count; ++i) { _job_slices[i] = slices[i]; }
    _remaining.store(_thread_count - 1u, std::memory_order_relaxed);
    _ensure_workers();
    // `seq_cst` on this bump *and* on the `_sleeping` load below closes the Dekker
    // store-load window: with release/acquire, x86-64 could reorder the store of
    // `generation + 1` after the load of `_sleeping` while a worker reorders its store
    // of `_sleeping = 1` before its load of the generation, and both sides would then
    // believe the other one saw the update - the caller would skip `notify_all()` and
    // the worker would block forever.  On x86-64 `fetch_add` is already a `LOCK XADD`
    // (a full barrier), so the stronger order costs nothing.
    _generation.fetch_add(1u, std::memory_order_seq_cst);
    if (_sleeping.load(std::memory_order_seq_cst) != 0u) {
        {
            // Taking the lock guarantees the notification cannot fall between a
            // worker's predicate re-check and its actually blocking on `_cv`.
            std::lock_guard wake_lock{_mtx};
        }
        _cv.notify_all();
    }
    // Slice 0 runs on *this* thread only after the job is published, i.e. genuinely in
    // parallel with workers 1..N-1.  Running it first (as an earlier revision did) made
    // the fan-out purely sequential: the caller copied 1/N of the slot while every
    // worker was still asleep, and the workers only started once it had finished.
    copy_slice(base, tasks, slices[0], error_state);
    while (_remaining.load(std::memory_order_acquire) != 0u) { LUISA_INTRIN_PAUSE(); }
    _job_error = nullptr;
}

CopyWorkerPool::~CopyWorkerPool() noexcept {
    if (_threads.empty()) { return; }
    // Both operations are `seq_cst`: the stop store has to be ordered *before* the
    // generation bump so a worker woken by the bump cannot mistake it for a job (see
    // `_worker_main`).
    _stop.store(true, std::memory_order_seq_cst);
    _generation.fetch_add(1u, std::memory_order_seq_cst);
    {
        std::lock_guard wake_lock{_mtx};
    }
    _cv.notify_all();
    for (auto &thread : _threads) {
        if (thread.joinable()) { thread.join(); }
    }
    _threads.clear();
}

}// namespace vk_dstorage_detail

// ---------------------------------------------------------------------------
// VkDStoragePinnedMemory: registered host range with an optional zero-copy import
// ---------------------------------------------------------------------------

VkDStoragePinnedMemory::VkDStoragePinnedMemory(
    Device *device, const void *ptr, size_t size_bytes,
    DStorageHostMemoryUsage usage) noexcept
    : _host_ptr{static_cast<const std::byte *>(ptr)}, _size_bytes{size_bytes},
      _usage{usage} {
    // The role decides the import's usage mask: only a `Download`/`Bidirectional`
    // range is imported with `TRANSFER_DST`, so a write destination always has a
    // legally writable `VkBuffer` behind it (a caller that pins a `const` range for
    // upload can never import it for writing).
    (void)_imported.try_import(device, ptr, size_bytes, /*is_file_mapping=*/false,
                               dstorage_host_memory_is_cpu_readable(usage));
}

VkDStoragePinnedMemory::VkDStoragePinnedMemory(
    Device *device, size_t size_bytes,
    const DStorageHostMemoryOption &option) noexcept
    : _size_bytes{size_bytes}, _usage{option.usage} {
    // A backend-owned host range is a host-visible `VkBuffer`, so it is natively
    // DMA-ready on the transfer queue: no `VK_EXT_external_memory_host` import
    // and no CPU staging copy are involved at all.
    //
    // `write_combined` asks for memory the CPU only ever writes, which is what
    // the VMA `kUpload` (write-combined / uncached) type is for; the default is
    // plain cached host memory (`kHostCachedUpload`), which the CPU can also
    // read back cheaply.  A `Download`/`Bidirectional` range additionally carries
    // `VK_BUFFER_USAGE_TRANSFER_DST_BIT`, because that is the role it will be used
    // in; an `Upload` range keeps its exact previous usage mask.
    auto access = option.write_combined ? AccessType::kUpload
                                        : AccessType::kHostCachedUpload;
    auto const download_destination = dstorage_host_memory_is_cpu_readable(option.usage);
    auto upload = vstd::make_unique<UploadBuffer>(device, size_bytes, access,
                                                 download_destination);
    if (upload == nullptr || upload->mapped_ptr() == nullptr ||
        upload->vk_buffer() == VK_NULL_HANDLE) [[unlikely]] {
        LUISA_WARNING("Vulkan DirectStorage fallback could not allocate {} byte(s) of "
                      "host-visible memory (write_combined = {}).",
                      size_bytes, option.write_combined);
        return;
    }
    _host_ptr = static_cast<const std::byte *>(upload->mapped_ptr());
    _owned_upload = std::move(upload);
}

VkBuffer VkDStoragePinnedMemory::native_vk_buffer() const noexcept {
    if (_owned_upload != nullptr) {
        return _owned_upload->vk_buffer();
    }
    return _imported.valid() ? _imported.vk_buffer() : VK_NULL_HANDLE;
}
VmaAllocation VkDStoragePinnedMemory::native_vma_allocation() const noexcept {
    return _owned_upload != nullptr ? _owned_upload->allocation() : VK_NULL_HANDLE;
}

size_t VkDStoragePinnedMemory::native_vk_offset() const noexcept {
    // An owned buffer starts at offset 0 of its own `VkBuffer`; an imported one
    // keeps whatever alignment offset the import had to use.
    return _owned_upload != nullptr ? 0u : _imported.base_offset();
}

bool VkDStoragePinnedMemory::needs_host_flush() const noexcept {
    return _owned_upload != nullptr && !_owned_upload->is_host_coherent();
}

void VkDStoragePinnedMemory::flush_host_range(size_t offset, size_t size) const noexcept {
    if (_owned_upload == nullptr || size == 0u) { return; }
    // `flush_range` takes a half-open [begin, end) byte range.
    _owned_upload->flush_range(offset, offset + size);
}

// ---------------------------------------------------------------------------
// VkDStorageFile: read-only mapping with a positional-read fallback
// ---------------------------------------------------------------------------

namespace {

#if defined(_WIN32)
/// UTF-8 -> UTF-16 for the `W` Win32 file APIs.  `CreateFileA` would decode the
/// bytes in the ANSI code page, so a non-ASCII name (e.g. 测试_αβ.bin) either
/// fails to open or silently opens a *different* file.  Small paths are
/// converted into a stack buffer; only a name longer than 512 characters
/// allocates.  An empty path or bytes that are not valid UTF-8
/// (`MB_ERR_INVALID_CHARS`) yield an empty string, which the open below reports
/// exactly like any other missing file.
[[nodiscard]] luisa::wstring vk_utf8_to_wide_path(luisa::string_view path) noexcept {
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

}// namespace

VkDStorageFile::VkDStorageFile(Device *device, luisa::string_view path,
                               const DStorageFileOpenOption &option) noexcept {
    _path = luisa::string{path};
    // Above this size (or whenever the caller asked for uncached I/O) the file
    // is *not* mapped as a whole: every request is served by a positional read
    // straight into the staging ring, so a multi-gigabyte file never exhausts
    // the address space and never fills the OS page cache.
    constexpr size_t kMaxFullMmapBytes = 256ull * 1024ull * 1024ull;
    _access = option.access;
    _growth_quantum_bytes = option.growth_quantum_bytes;
    // A writable handle is opened positionally and is *never* mapped: a `ReadWrite`
    // file must not carry a stale whole-file read view (the plan's §7), and a mapped
    // *writable* view would be exactly the driver-fragile import the plan defers.
    auto const map_readable = option.access == DStorageFileAccess::ReadOnly;
    auto const read_hint = (option.sequential_access && !option.bypass_os_cache)
                               ? luisa::platform::ConcurrentFileReadHint::Sequential
                               : luisa::platform::ConcurrentFileReadHint::Default;
    auto attach_concurrent_reader = [&]() noexcept {
        if (map_readable && _mapped_data == nullptr && _file_handle != nullptr) {
            _concurrent_reader = luisa::platform::concurrent_file_reader_from_native_handle(
                _file_handle, read_hint, 0u);
        }
    };
#if defined(_WIN32)
    auto wide_path = vk_utf8_to_wide_path(path);
    if (wide_path.empty()) { return; }
    // `FILE_FLAG_SEQUENTIAL_SCAN` tells the cache manager to read ahead and to
    // retire pages behind the cursor, which is exactly a direct-storage read
    // pattern.  It is dropped together with `bypass_os_cache`, where the point
    // is *not* to populate the cache at all.
    auto flags = FILE_ATTRIBUTE_NORMAL;
    if (option.sequential_access && !option.bypass_os_cache) {
        flags |= FILE_FLAG_SEQUENTIAL_SCAN;
    }
    // `FILE_SHARE_WRITE` is required for a writable handle: the download engine
    // writes through this very handle while a second handle of the same OS file may
    // legitimately exist (the test suite checks exactly that).
    auto const desired_access = map_readable ? GENERIC_READ : (GENERIC_READ | GENERIC_WRITE);
    auto const share_mode = map_readable
                                ? (FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
                                : (FILE_SHARE_READ | FILE_SHARE_WRITE);
    auto handle = CreateFileW(wide_path.c_str(), desired_access,
                              share_mode,
                              nullptr, OPEN_EXISTING, flags, nullptr);
    if (handle == INVALID_HANDLE_VALUE) { return; }
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(handle, &size) || size.QuadPart < 0) {
        CloseHandle(handle);
        return;
    }
    _file_handle = handle;
    _size_bytes.store(static_cast<size_t>(size.QuadPart), std::memory_order_relaxed);
    _committed_frontier.store(_size_bytes.load(std::memory_order_relaxed),
                              std::memory_order_relaxed);
    _reserved_frontier = _committed_frontier.load(std::memory_order_relaxed);
    _prepared_physical_size = _reserved_frontier;
    if (!map_readable) {
        // Writable: positional reads/writes only, no mapping at all.
        _streaming = true;
        return;
    }
    if (_size_bytes.load(std::memory_order_relaxed) == 0u) {
        // Nothing to map: the handle alone keeps the (empty) file open, which is
        // what `open_file_handle` reports as an unusable file.
        attach_concurrent_reader();
        return;
    }
    if (!option.allow_full_mmap &&
        (_size_bytes.load(std::memory_order_relaxed) > kMaxFullMmapBytes || option.bypass_os_cache)) {
        _streaming = true;
        attach_concurrent_reader();
        return;
    }
    auto mapping = CreateFileMappingW(handle, nullptr, PAGE_READONLY, 0u, 0u, nullptr);
    if (mapping == nullptr) {
        // Keep the handle: every read falls back to positional `ReadFile`.
        attach_concurrent_reader();
        return;
    }
    auto view = MapViewOfFile(mapping, FILE_MAP_READ, 0u, 0u, 0u);
    if (view == nullptr) {
        CloseHandle(mapping);
        attach_concurrent_reader();
        return;
    }
    _file_mapping = mapping;
    _mapped_data = static_cast<const std::byte *>(view);
#else
    auto fd = ::open(_path.c_str(), map_readable ? O_RDONLY : O_RDWR);
    if (fd < 0) { return; }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        ::close(fd);
        return;
    }
    _file_handle = reinterpret_cast<void *>(static_cast<std::intptr_t>(fd));
    _size_bytes.store(static_cast<size_t>(st.st_size), std::memory_order_relaxed);
    _committed_frontier.store(_size_bytes.load(std::memory_order_relaxed),
                              std::memory_order_relaxed);
    _reserved_frontier = _committed_frontier.load(std::memory_order_relaxed);
    _prepared_physical_size = _reserved_frontier;
    if (option.sequential_access) {
        // Advisory only (and unavailable on some filesystems): ignore the result.
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    }
    if (!map_readable) {
        _streaming = true;
        return;
    }
    if (_size_bytes.load(std::memory_order_relaxed) == 0u) {
        attach_concurrent_reader();
        return;
    }
    if (!option.allow_full_mmap &&
        (_size_bytes.load(std::memory_order_relaxed) > kMaxFullMmapBytes || option.bypass_os_cache)) {
        // Streaming mode: keep the descriptor, map nothing.
        _streaming = true;
        attach_concurrent_reader();
        return;
    }
    auto mapping = ::mmap(nullptr, _size_bytes.load(std::memory_order_relaxed),
                          PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapping == MAP_FAILED) {
        // Keep the descriptor: every read falls back to positional `pread`.
        attach_concurrent_reader();
        return;
    }
    _mapped_data = static_cast<const std::byte *>(mapping);
    if (_mapped_data != nullptr) {
        // Zero-copy import of the read-only mapping; a refusal just keeps the
        // staging ring path, so the result is deliberately ignored.
        (void)_imported.try_import(device, _mapped_data,
                                   _size_bytes.load(std::memory_order_relaxed),
                                   /*is_file_mapping=*/true, /*writable=*/false);
    }
#endif
}

VkDStorageFile::VkDStorageFile(Device *, luisa::string_view path,
                               size_t initial_size_bytes,
                               const DStorageFileCreateOption &option) noexcept {
    _path = luisa::string{path};
    _access = DStorageFileAccess::WriteOnly;
    _growth_quantum_bytes = option.growth_quantum_bytes;
    // A created output is never mapped and never imported: every byte reaches it
    // through a positional write, so nothing has to be invalidated or flushed on the
    // host side.
    _streaming = true;
#if defined(_WIN32)
    auto wide_path = vk_utf8_to_wide_path(path);
    if (wide_path.empty()) { return; }
    auto const flags = FILE_ATTRIBUTE_NORMAL;
    auto handle = CreateFileW(wide_path.c_str(),
                              GENERIC_READ | GENERIC_WRITE,
                              FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                              CREATE_ALWAYS, flags, nullptr);
    if (handle == INVALID_HANDLE_VALUE) { return; }
    _file_handle = handle;
    _size_bytes.store(0u, std::memory_order_relaxed);
    if (!set_size(initial_size_bytes)) {
        CloseHandle(handle);
        _file_handle = nullptr;
        return;
    }
    // Creation *is* a commit of the initial size: the file's contents are the
    // caller-visible logical size from the very first byte.
    _committed_frontier.store(initial_size_bytes, std::memory_order_release);
    if (option.preallocate && initial_size_bytes != 0u) {
        // Physical reservation *without* the privileged `SetFileValidData`: growing
        // the allocation is enough to keep the metadata work off the write path.
        FILE_ALLOCATION_INFO info{};
        info.AllocationSize.QuadPart = static_cast<LONGLONG>(initial_size_bytes);
        if (SetFileInformationByHandle(handle, FileAllocationInfo, &info,
                                       sizeof(info))) {
            _physical_preallocation_done.store(true, std::memory_order_release);
        }
        _prepared_physical_size = initial_size_bytes;
    }
#else
    auto fd = ::open(_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { return; }
    _file_handle = reinterpret_cast<void *>(static_cast<std::intptr_t>(fd));
    _size_bytes.store(0u, std::memory_order_relaxed);
    if (!set_size(initial_size_bytes)) {
        ::close(fd);
        _file_handle = nullptr;
        return;
    }
    _committed_frontier.store(initial_size_bytes, std::memory_order_release);
    if (option.preallocate && initial_size_bytes != 0u) {
        if (::posix_fallocate(fd, 0, static_cast<off_t>(initial_size_bytes)) == 0) {
            _physical_preallocation_done.store(true, std::memory_order_release);
        }
        _prepared_physical_size = initial_size_bytes;
    }
#endif
}

VkDStorageFile::~VkDStorageFile() noexcept {
    if (_concurrent_reader != nullptr) {
        luisa::platform::concurrent_file_reader_destroy(_concurrent_reader);
        _concurrent_reader = nullptr;
    }
    // Release the imported VkBuffer/VkDeviceMemory BEFORE unmapping the file view:
    // Vulkan requires the imported host pointer to remain valid until vkFreeMemory.
    _imported.reset();
#if defined(_WIN32)
    if (_mapped_data != nullptr) {
        UnmapViewOfFile(_mapped_data);
        _mapped_data = nullptr;
    }
    if (_file_mapping != nullptr) {
        CloseHandle(static_cast<HANDLE>(_file_mapping));
        _file_mapping = nullptr;
    }
    if (_file_handle != nullptr) {
        // Closing the handle is what lets a caller delete the file right after
        // `close_file_handle`.
        CloseHandle(static_cast<HANDLE>(_file_handle));
        _file_handle = nullptr;
    }
#else
    if (_mapped_data != nullptr) {
        ::munmap(const_cast<std::byte *>(_mapped_data),
                   _size_bytes.load(std::memory_order_relaxed));
        _mapped_data = nullptr;
    }
    if (_file_handle != nullptr) {
        ::close(static_cast<int>(reinterpret_cast<std::intptr_t>(_file_handle)));
        _file_handle = nullptr;
    }
#endif
}

bool VkDStorageFile::read(uint64_t offset, size_t size, void *dst) noexcept {
    if (_file_handle == nullptr) { return false; }
    // Only the contiguous *published* prefix is part of the file's visible contents:
    // a reservation that `prepare_capacity()` already made addressable (and that the
    // OS logical size therefore covers) must not be readable before its
    // `complete_growth()` commit.
    auto const committed = _committed_frontier.load(std::memory_order_acquire);
    if (offset > committed || size > committed - offset) { return false; }
    if (size == 0u) { return true; }
    if (dst == nullptr) { return false; }
    if (_mapped_data != nullptr) {
        std::memcpy(dst, _mapped_data + offset, size);
        return true;
    }
    if (_concurrent_reader != nullptr) {
        return luisa::platform::concurrent_file_reader_read(
            _concurrent_reader, offset, dst, size);
    }
#if defined(_WIN32)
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
        auto slice = static_cast<DWORD>(
            std::min<size_t>(size - done, 0x40000000ull));
        DWORD transferred = 0u;
        if (ReadFile(handle, bytes + done, slice, &transferred, &overlapped) == FALSE) {
            return false;
        }
        if (transferred == 0u) { return false; }
        done += static_cast<size_t>(transferred);
    }
    return true;
#else
    auto fd = static_cast<int>(reinterpret_cast<std::intptr_t>(_file_handle));
    auto *bytes = static_cast<std::byte *>(dst);
    size_t done = 0u;
    while (done < size) {
        auto transferred = ::pread(fd, bytes + done, size - done,
                                   static_cast<off_t>(offset + done));
        if (transferred < 0) {
            if (errno == EINTR) { continue; }
            return false;
        }
        if (transferred == 0) { return false; }
        done += static_cast<size_t>(transferred);
    }
    return true;
#endif
}

bool VkDStorageFile::write(uint64_t offset, size_t size, const void *src) noexcept {
    if (_file_handle == nullptr || !writable()) { return false; }
    if (size == 0u) { return true; }
    if (src == nullptr) { return false; }
    {
        std::lock_guard lck{_growth_mtx};
        if (offset > _reserved_frontier || size > _reserved_frontier - offset) {
            // The growth step must have prepared capacity first: a write past the
            // reservation would either fail short or expose uninitialised bytes.
            return false;
        }
    }
#if defined(_WIN32)
    // Positional write through an `OVERLAPPED` offset: the handle is synchronous, so
    // this never moves the file pointer and never resolves a shared OS cursor.
    auto handle = static_cast<HANDLE>(_file_handle);
    auto const *bytes = static_cast<const std::byte *>(src);
    size_t done = 0u;
    while (done < size) {
        auto position = offset + done;
        OVERLAPPED overlapped{};
        overlapped.Offset = static_cast<DWORD>(position & 0xffffffffull);
        overlapped.OffsetHigh = static_cast<DWORD>(position >> 32u);
        auto slice = static_cast<DWORD>(std::min<size_t>(size - done, 0x40000000ull));
        DWORD transferred = 0u;
        if (WriteFile(handle, bytes + done, slice, &transferred, &overlapped) == FALSE) {
            return false;
        }
        if (transferred == 0u) { return false; }
        done += static_cast<size_t>(transferred);
    }
#else
    auto fd = static_cast<int>(reinterpret_cast<std::intptr_t>(_file_handle));
    auto const *bytes = static_cast<const std::byte *>(src);
    size_t done = 0u;
    while (done < size) {
        auto transferred = ::pwrite(fd, bytes + done, size - done,
                                    static_cast<off_t>(offset + done));
        if (transferred < 0) {
            if (errno == EINTR) { continue; }
            return false;
        }
        if (transferred == 0) { return false; }
        done += static_cast<size_t>(transferred);
    }
#endif
    return true;
}

bool VkDStorageFile::zero_range(uint64_t offset, size_t size) noexcept {
    if (size == 0u) { return true; }
    // A bounded scratch buffer: the gap of a reservation is normally small, and a
    // large one simply costs several bounded writes instead of a huge allocation.
    constexpr size_t kScratch = 64u * 1024u;
    auto zeros = luisa::vector<std::byte>(kScratch, std::byte{0u});
    size_t done = 0u;
    while (done < size) {
        auto slice = std::min(kScratch, size - done);
        if (!write(offset + done, slice, zeros.data())) { return false; }
        done += slice;
    }
    return true;
}

bool VkDStorageFile::set_size(size_t size_bytes) noexcept {
    if (_file_handle == nullptr) { return false; }
    // The OS metadata operation is serialised on its own lock (`_os_mtx`), so two
    // streams growing this handle can never interleave a truncate with the other
    // stream's write or reservation.
    std::lock_guard os_lock{_os_mtx};
    auto const current = _size_bytes.load(std::memory_order_acquire);
    if (size_bytes < current) { return false; }// never shrink a download output
#if defined(_WIN32)
    auto handle = static_cast<HANDLE>(_file_handle);
    if (size_bytes != current) {
        LARGE_INTEGER position{};
        position.QuadPart = static_cast<LONGLONG>(size_bytes);
        if (!SetFilePointerEx(handle, position, nullptr, FILE_BEGIN)) { return false; }
        if (!SetEndOfFile(handle)) { return false; }
    }
#else
    auto fd = static_cast<int>(reinterpret_cast<std::intptr_t>(_file_handle));
    if (size_bytes != current &&
        ::ftruncate(fd, static_cast<off_t>(size_bytes)) != 0) {
        return false;
    }
#endif
    _size_bytes.store(size_bytes, std::memory_order_release);
    // NOTE: `_committed_frontier` is deliberately *not* advanced here.  Making the
    // logical size addressable is the metadata half of growth; only
    // `complete_growth()` may publish the committed watermark, and it publishes the
    // contiguous completed prefix.
    std::lock_guard lck{_growth_mtx};
    if (_reserved_frontier < size_bytes) { _reserved_frontier = size_bytes; }
    return true;
}

bool VkDStorageFile::prepare_capacity(size_t frontier_bytes) noexcept {
    if (_file_handle == nullptr) { return false; }
    // Two streams may grow this handle, and publication is per-stream in submission
    // order: stream A's reservation can be *prepared* after stream B already grew the
    // file past it.  The requested frontier is then already addressable, so this is a
    // success - treating it as a shrink attempt is what used to fail a perfectly legal
    // request (and poison the handle).  The committed EOF still only advances through
    // `complete_growth()`'s contiguous prefix, never here.
    if (frontier_bytes <= _size_bytes.load(std::memory_order_acquire)) { return true; }
    // `growth_quantum_bytes` lookahead: round the *physical* preparation up so a
    // stream of small appends does not pay one metadata operation each.
    size_t target = frontier_bytes;
    auto quantum = _growth_quantum_bytes != 0u ? _growth_quantum_bytes : size_t{1u} << 20u;
    auto rounded = frontier_bytes + (quantum - 1u);
    if (rounded >= frontier_bytes) { target = (rounded / quantum) * quantum; }
    if (target < frontier_bytes) { target = frontier_bytes; }
    auto reserve_physical = [&]() noexcept -> bool {
        // Serialised with every other metadata operation of this handle.
        std::lock_guard os_lock{_os_mtx};
        bool granted = false;
#if defined(_WIN32)
        auto handle = static_cast<HANDLE>(_file_handle);
        FILE_ALLOCATION_INFO info{};
        info.AllocationSize.QuadPart = static_cast<LONGLONG>(target);
        granted = SetFileInformationByHandle(
                      handle, FileAllocationInfo, &info, sizeof(info)) != FALSE;
#else
        auto fd = static_cast<int>(reinterpret_cast<std::intptr_t>(_file_handle));
        granted = ::posix_fallocate(fd, 0, static_cast<off_t>(target)) == 0;
#endif
        if (granted) { _physical_preallocation_done.store(true, std::memory_order_release); }
        {
            std::lock_guard lck{_growth_mtx};
            if (_prepared_physical_size < target) { _prepared_physical_size = target; }
        }
        return granted;
    };
    // A filesystem that cannot reserve keeps the old allocation; that is not a
    // failure of the write (the logical growth below still makes the range
    // addressable), but it must not be *reported* as completed.
    (void)reserve_physical();
    // Logical growth last: `[0, frontier)` must be addressable before the first
    // write of the reserved range.
    return set_size(frontier_bytes);
}

bool VkDStorageFile::flush() noexcept {
    if (_file_handle == nullptr) { return false; }
#if defined(_WIN32)
    // `FlushFileBuffers` covers the data *and* the size metadata of the handle,
    // which is what `DStorageWriteFlags::FlushOnCompletion` promises.
    return FlushFileBuffers(static_cast<HANDLE>(_file_handle)) != FALSE;
#else
    auto fd = static_cast<int>(reinterpret_cast<std::intptr_t>(_file_handle));
    if (::fsync(fd) != 0) { return false; }
    // The directory entry carries the size metadata, so a flush that only covered
    // the data would not make a grown file durable.
    auto dir_end = _path.rfind('/');
    auto dir = dir_end == luisa::string::npos ? luisa::string{"."} : _path.substr(0u, dir_end);
    auto dir_fd = ::open(dir.c_str(), O_RDONLY);
    if (dir_fd >= 0) {
        (void)::fsync(dir_fd);
        ::close(dir_fd);
    }
    return true;
#endif
}

uint64_t VkDStorageFile::begin_growth(
    size_t frontier_bytes, luisa::shared_ptr<DStorageFileControl> control,
    luisa::shared_ptr<DStorageAppendReceipt> receipt) noexcept {
    std::lock_guard lck{_growth_mtx};
    if (_growth_failed.load(std::memory_order_acquire)) { return invalid_growth_sequence; }
    auto sequence = _next_growth_sequence++;
    if (frontier_bytes > _reserved_frontier) { _reserved_frontier = frontier_bytes; }
    _pending_growth.emplace_back(GrowthEntry{
        .sequence = sequence,
        .frontier = frontier_bytes,
        .done = false,
        .control = std::move(control),
        .receipt = std::move(receipt)});
    return sequence;
}

void VkDStorageFile::complete_growth(uint64_t sequence) noexcept {
    luisa::vector<GrowthEntry> published;
    {
        std::lock_guard lck{_growth_mtx};
        bool found = false;
        for (auto &entry : _pending_growth) {
            if (entry.sequence == sequence) {
                entry.done = true;
                found = true;
                break;
            }
        }
        if (!found) {
            // An unknown/duplicate sequence is a coordinator bug, not a caller error:
            // report it instead of silently dropping the reservation.
            LUISA_WARNING("Vulkan DirectStorage growth sequence {} is not pending on "
                          "'{}'; the commit is ignored.",
                          sequence, _path);
            return;
        }
        // Publish the contiguous completed prefix only: a later sequence that
        // finished early can never expose EOF (or `Complete`) past an unfinished
        // predecessor.
        while (!_pending_growth.empty()) {
            auto &front = _pending_growth.front();
            if (front.sequence != _next_commit_sequence || !front.done) { break; }
            if (front.frontier > _committed_frontier.load(std::memory_order_relaxed)) {
                _committed_frontier.store(front.frontier, std::memory_order_release);
            }
            published.emplace_back(std::move(front));
            _pending_growth.erase(_pending_growth.begin());
            ++_next_commit_sequence;
        }
    }
    for (auto &entry : published) {
        if (entry.control != nullptr) { entry.control->commit(entry.frontier); }
        if (entry.receipt != nullptr) { (void)entry.receipt->set_completed(entry.frontier); }
    }
}

void VkDStorageFile::report_growth_failure() noexcept {
    luisa::vector<GrowthEntry> failed;
    {
        std::lock_guard lck{_growth_mtx};
        _growth_failed.store(true, std::memory_order_release);
        failed = std::move(_pending_growth);
        _pending_growth.clear();
    }
    // Every reservation still waiting for its commit is failed rather than left
    // `Reserved` forever: a receipt that never publishes would deadlock a caller
    // that waits for it.
    for (auto &entry : failed) {
        if (entry.control != nullptr) { entry.control->report_growth_failure(); }
        if (entry.receipt != nullptr) { (void)entry.receipt->set_failed(); }
    }
}

void VkDStorageFile::growth_snapshot(size_t &committed_size_bytes,
                                     size_t &reserved_size_bytes,
                                     bool &failed) noexcept {
    std::lock_guard lck{_growth_mtx};
    committed_size_bytes = _committed_frontier.load(std::memory_order_acquire);
    reserved_size_bytes = _reserved_frontier;
    failed = _growth_failed.load(std::memory_order_acquire);
}

bool VkDStorageFile::growth_failed() const noexcept {
    return _growth_failed.load(std::memory_order_acquire);
}

// ---------------------------------------------------------------------------
// VkDStorageStream
// ---------------------------------------------------------------------------

VkDStorageStream::VkDStorageStream(
    Device *device, VkDStorageState *ext, size_t staging_buffer_size,
    std::shared_ptr<vk_dstorage_detail::CopyWorkerPool> copy_pool) noexcept
    : _device{device}, _ext{ext}, _copy_pool{std::move(copy_pool)} {
    // How wide one slot's host fill is fanned out.  Both knobs are read once per
    // stream; `_parallel_threshold == 0` (or a single thread) keeps the whole thing on
    // the calling thread.
    _copy_threads = vk_dstorage_detail::copy_threads_from_env();
    _parallel_threshold =
        vk_dstorage_detail::parallel_kb_from_env() << 10u;
    if (_copy_pool && _copy_pool->thread_count() < _copy_threads) {
        // The pool is device-wide and sized by the first stream; never ask it for
        // more slices than it has threads.
        _copy_threads = _copy_pool->thread_count();
    }
    if (_copy_pool == nullptr) { _copy_threads = 1u; }
    // ---- pipelined ring geometry ------------------------------------------
    // The budget is split into as many slots as the slot size allows (capped at
    // kMaxRingSlots), so a big budget turns into *more* overlap rather than into
    // four monolithic copies.  At least four slots always fit: that keeps the
    // historical 4-deep pipeline even for a caller-configured slot size.
    auto const budget = staging_buffer_size == 0u ?
                            vk_dstorage_detail::kDefaultStagingBudget :
                            staging_buffer_size;
    auto const slot_kb = vk_dstorage_detail::slot_kb_from_env();
    auto const preferred_slot = slot_kb != 0u ?
                                    (slot_kb << 10) :
                                    vk_dstorage_detail::kDefaultSlotSize;
    auto const max_slot_for_budget =
        budget >= (1ull << 20) ?
            std::max(vk_dstorage_detail::kMinSlotSize, budget / 4u) :
            vk_dstorage_detail::kMinSlotSize;
    _slot_size = vk_dstorage_detail::align_up(
        std::clamp(std::min(preferred_slot, max_slot_for_budget),
                   vk_dstorage_detail::kMinSlotSize,
                   vk_dstorage_detail::kMaxSlotSize),
        vk_dstorage_detail::kSlotAlignment);
    // Staging memory mode first: it decides the ring depth below (`cached` caps it
    // at the L3-resident footprint) and its BAR guard is expressed in ring bytes.
    // `auto` (the default) picks the coherent cached ring when the fill is fanned out
    // and the device exposes HOST_VISIBLE | HOST_COHERENT | HOST_CACHED memory.
    auto staging_mem = vk_dstorage_detail::staging_mem_from_env(
        device->allocator().memory_properties(), _copy_threads);
    // Ring depth: the budget's natural count, then the caller's
    // `LUISA_VK_DSTORAGE_RING_SLOTS` override, then the mode's own cap.  A `cached`
    // ring must stay small enough to live in the CPU's L3 (16 x 4 MiB = 64 MiB
    // thrashes it and drops the 256 MiB cases from 10.43 back to 14.1 ms), while
    // `wc`/`upload` keep the historical "as many slots as the budget allows".  An
    // explicit override is honoured as-is (only capped by the budget), because that is
    // what sweeping the footprint needs.
    auto const natural_ring_slots = std::clamp<size_t>(
        budget / _slot_size, 2u, kMaxRingSlots);
    auto const ring_override = vk_dstorage_detail::ring_slots_from_env();
    if (ring_override != 0u) {
        _ring_slot_count = std::min(ring_override, natural_ring_slots);
    } else if (staging_mem == vk_dstorage_detail::StagingMem::Cached) {
        auto const cached_cap = std::min<size_t>(
            kCachedRingSlots,
            std::max<size_t>(2u, vk_dstorage_detail::kMaxCachedRingBytes / _slot_size));
        _ring_slot_count = std::clamp(std::min(natural_ring_slots, cached_cap),
                                      size_t{2u}, natural_ring_slots);
    } else {
        _ring_slot_count = natural_ring_slots;
    }
    _spin_us = vk_dstorage_detail::sync_spin_us_from_env();
    if (staging_mem == vk_dstorage_detail::StagingMem::Upload &&
        !vk_dstorage_detail::bar_can_hold_ring(
            device->allocator().memory_properties(),
            _ring_slot_count * _slot_size)) {
        staging_mem = vk_dstorage_detail::StagingMem::WriteCombined;
        LUISA_INFO(
            "Vulkan DirectStorage staging memory: the host-visible device-local "
            "heap cannot hold 8x the {} byte(s) ring, using \"wc\" instead of "
            "\"upload\".",
            _ring_slot_count * _slot_size);
    }
    _staging_access = vk_dstorage_detail::staging_access(staging_mem);
    _staging_mem_name = vk_dstorage_detail::staging_mem_name(staging_mem);
    _copy_queue = device->copy_queue();
    // The direct engine needs the device to own its own queue submissions, i.e. no
    // `VulkanDeviceConfigExt` (that extension records and submits through its own
    // command buffers) and a real transfer queue family.
    auto const can_use_direct =
        vk_dstorage_detail::direct_engine_enabled() &&
        device->config_ext() == nullptr &&
        _copy_queue != VK_NULL_HANDLE &&
        device->copy_queue_index() != VK_QUEUE_FAMILY_IGNORED;
    if (can_use_direct) { _direct_mode = _init_direct_engine(); }
    if (!_direct_mode) {
        // Fallback: a real COPY stream.  `StreamTag::COPY` uses the copy queue
        // family and owns its own timeline event, so `synchronize()`/`signal()`/
        // `wait()` behave exactly like on a user-created COPY stream.  It is
        // created eagerly here because that is the only engine this stream has.
        _copy_queue = VK_NULL_HANDLE;
        // A dedicated timeline event retires each staged batch on the GPU, which is
        // what lets the host refill a slot without waiting for the whole stream.
        auto evt_info = device->create_event();
        if (evt_info.handle != 0u &&
            evt_info.handle != luisa::compute::invalid_resource_handle) {
            _ring_event_handle = evt_info.handle;
            _ring_event = reinterpret_cast<Event *>(evt_info.handle);
        }
        if (_ensure_copy_stream() == nullptr) {
            LUISA_WARNING("Vulkan DirectStorage fallback failed to create its internal COPY stream.");
        }
    }
}

VkDStorageStream::VkDStorageStream(
    Device *device, VkDStorageState *ext, const DStorageStreamOption &option,
    std::shared_ptr<vk_dstorage_detail::CopyWorkerPool> copy_pool) noexcept
    : VkDStorageStream{device, ext, option.staging_buffer_size, std::move(copy_pool)} {
    _type = option.type;
    if (_type != DStorageStreamType::Download) { return; }
    // ---- download direction -------------------------------------------------
    // A download stream never uses the upload staging ring, so it is released right
    // away: the readback ring below is the only memory this stream owns.
    for (auto &slot : _slots) {
        slot.buffer.reset();
        slot.capacity = 0u;
        slot.pending_fence = 0u;
        slot.pending_marker = 0u;
        slot.submitted = 0u;
    }
    _download_file_io_mode = option.download_file_io_mode;
    _page_aligned_io = option.page_aligned_io;
    // ---- image-copy legality of the selected engine -------------------------
    // Every image copy of this stream (texture, mip level, sparse tile) is submitted
    // on the COPY family: the internal COPY stream and the direct engine's
    // `_copy_queue` are both `Device::copy_queue()`, which falls back to the graphics
    // family when the device has no dedicated transfer family.  That family's
    // `minImageTransferGranularity` is the only legal offset/extent grid for those
    // copies, and its `timestampValidBits` is the plan's second recorded property
    // (this path waits on timeline semaphores, so it needs no timestamp - recording it
    // keeps the selected engine's capability known instead of assumed).
    if (_device != nullptr) {
        auto const family = _device->copy_queue_index();
        auto const family_properties = _device->queue_family_properties();
        if (family != VK_QUEUE_FAMILY_IGNORED && family < family_properties.size()) {
            auto const &properties = family_properties[family];
            auto const &granularity = properties.minImageTransferGranularity;
            _image_transfer_granularity =
                uint3{granularity.width, granularity.height, granularity.depth};
            _image_transfer_timestamp_valid_bits = properties.timestampValidBits;
            _image_copy_granularity_proven =
                granularity.width != 0u && granularity.height != 0u && granularity.depth != 0u;
            LUISA_INFO("Vulkan DirectStorage download: COPY queue family {} reports "
                       "minImageTransferGranularity {}x{}x{} and {} timestamp bit(s).",
                       family, granularity.width, granularity.height, granularity.depth,
                       properties.timestampValidBits);
        } else {
            LUISA_WARNING("Vulkan DirectStorage download: the COPY queue family could not "
                          "be resolved (index {:#x}); image downloads fail closed.",
                          static_cast<uint32_t>(family));
        }
    }
    // Test-only fault injection: `LUISA_VK_DSTORAGE_FAULT_STAGE=<n>` makes the n-th
    // host stage of this stream fail exactly like a failing OS write.  It exists so
    // the "a failed fixed write must not poison growth" and "a worker failure reaches
    // the error handler" contracts are testable without a real short write; the
    // default (and only production mode) is 0 = disabled.
    if (auto const *env = std::getenv("LUISA_VK_DSTORAGE_FAULT_STAGE"); env != nullptr) {
        auto value = std::strtoull(env, nullptr, 10);
        if (value > 0u && value <= std::numeric_limits<uint32_t>::max()) {
            _fault_stage = static_cast<uint32_t>(value);
            LUISA_WARNING("Vulkan DirectStorage download stage {} is forced to fail "
                          "(LUISA_VK_DSTORAGE_FAULT_STAGE={}).",
                          _fault_stage, _fault_stage);
        }
    }
    // Diagnostic schedule and delay injection: both are parsed once per stream, are
    // reported through `DStorageStreamInfo`, and are inert by default (pipelined, no
    // delay), so a production stream behaves exactly as before.
    _dl_serial = vk_dstorage_detail::serial_schedule_from_env();
    if (auto const delay = vk_dstorage_detail::delay_from_env();
        delay.microseconds != 0u && delay.mask != 0u) {
        _dl_delay_us = delay.microseconds;
        _dl_delay_mask = delay.mask;
    }
    _download_queue_capacity = std::min(
        option.download_queue_capacity, vk_dstorage_detail::kMaxDownloadQueueCapacity);
    if (_download_file_io_mode == DStorageFileIOMode::Native) {
        // Fail closed: Vulkan has no portable GPU-to-file write, so a forced native
        // download is rejected by `create_stream_handle` before it gets here.  Keeping
        // the guard makes the constructor safe on its own too.
        LUISA_WARNING("Vulkan DirectStorage cannot create a native-file download "
                      "stream; the request is rejected instead of being staged.");
        return;
    }
    // One engine is selected here and never changes: the direct transfer queue when
    // the device lets this backend submit to it, the internal COPY queue otherwise.
    // Buffer chunks follow that choice; image (texture/mip) chunks always use the
    // COPY stream, because only its command list owns the image-layout state and the
    // barrier pass.  Both submit on the *same* `VkQueue`, so their order is the record
    // order.
    if (_copy_stream == nullptr && _ensure_copy_stream() == nullptr) {
        LUISA_WARNING("Vulkan DirectStorage download could not create its internal COPY "
                      "stream.");
        return;
    }
    if (_ring_event == nullptr && _copy_stream_handle != 0u) {
        // The COPY-stream submissions (image chunks, and every chunk of the fallback)
        // are retired through this timeline event; without it a submission could only
        // be retired by draining the whole stream.
        auto evt_info = _device->create_event();
        if (evt_info.handle != 0u &&
            evt_info.handle != luisa::compute::invalid_resource_handle) {
            _ring_event_handle = evt_info.handle;
            _ring_event = reinterpret_cast<Event *>(evt_info.handle);
        }
    }
    if (!_init_download_ring(option.download_staging_buffer_size,
                             option.download_chunk_size,
                             option.download_ring_slots)) {
        LUISA_WARNING("Vulkan DirectStorage could not create its download ring.");
        return;
    }
    _start_download_worker();
    LUISA_INFO("Vulkan DirectStorage download engine: {} buffer engine, {} image "
               "engine, {} readback slot(s), {} publication worker(s).",
               _direct_mode ? "direct transfer-queue" : "internal COPY-stream",
               "internal COPY-stream", _download_slot_count, 1u);
}

bool VkDStorageStream::_init_direct_engine() noexcept {
    auto const device = _device->logic_device();
    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    // RESET_COMMAND_BUFFER: `vkBeginCommandBuffer` may then implicitly reset the
    // buffer, so the hot path does not issue a separate `vkResetCommandBuffer`
    // (one fewer driver call and one fewer place to synchronise per submission).
    // TRANSIENT: the buffers are short-lived and reset frequently, which is
    // exactly what the flag tells the driver.
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT |
                      VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pool_info.queueFamilyIndex = _device->copy_queue_index();
    if (vkCreateCommandPool(device, &pool_info, Device::alloc_callbacks(),
                            &_cmd_pool) != VK_SUCCESS) {
        _cmd_pool = VK_NULL_HANDLE;
        return false;
    }
    VkCommandBufferAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc_info.commandPool = _cmd_pool;
    alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    // Base allocation only: a download stream grows this ring to its readback depth in
    // `_reserve_cmd_capacity_for_download()` (see `kMaxCmdSlots`).
    alloc_info.commandBufferCount = static_cast<uint32_t>(kCmdSlots);
    if (vkAllocateCommandBuffers(device, &alloc_info, _cmd_buffers) != VK_SUCCESS) {
        vkDestroyCommandPool(device, _cmd_pool, Device::alloc_callbacks());
        _cmd_pool = VK_NULL_HANDLE;
        return false;
    }
    _cmd_slot_count = kCmdSlots;
    for (auto &fence : _cmd_fences) { fence = 0u; }
    VkSemaphoreTypeCreateInfo type_info{};
    type_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    type_info.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    type_info.initialValue = 0u;
    VkSemaphoreCreateInfo sem_info{};
    sem_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sem_info.pNext = &type_info;
    if (vkCreateSemaphore(device, &sem_info, Device::alloc_callbacks(),
                          &_timeline_sem) != VK_SUCCESS) {
        _timeline_sem = VK_NULL_HANDLE;
        vkDestroyCommandPool(device, _cmd_pool, Device::alloc_callbacks());
        _cmd_pool = VK_NULL_HANDLE;
        return false;
    }
    // GPU host-coherent completion marker: every direct command buffer ends
    // with a 4-byte `vkCmdFillBuffer` of the next sequence value into this
    // buffer, so `synchronize()` / `_acquire_slot()` observe completion with
    // one atomic load (~the DMA time itself) instead of a
    // `vkGetSemaphoreCounterValue` that pays the ~19 us WDDM KMD fence
    // propagation after e.g. a ~6.4 us 64 KiB DMA.  Skipped while
    // VK_LAYER_KHRONOS_validation is active so the layer never flags the
    // marker's destruction against a semaphore whose retirement it tracks;
    // any failure leaves the stream on the semaphore path (fail open).
    if (vk_dstorage_detail::host_marker_enabled_from_env() &&
        _device->validation_layer_version() == ~0u) {
        VkBufferCreateInfo buf_info{};
        buf_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buf_info.size = 64u;
        buf_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        buf_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo alloc_ci{};
        alloc_ci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
        alloc_ci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                         VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo alloc_info{};
        auto const res = vmaCreateBuffer(
            _device->allocator().allocator(), &buf_info, &alloc_ci,
            &_marker_buffer, &_marker_allocation, &alloc_info);
        VkMemoryPropertyFlags mem_flags = 0u;
        if (res == VK_SUCCESS && alloc_info.pMappedData != nullptr) {
            vmaGetAllocationMemoryProperties(
                _device->allocator().allocator(), _marker_allocation,
                &mem_flags);
        }
        constexpr auto kRequired = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if (res == VK_SUCCESS && alloc_info.pMappedData != nullptr &&
            (mem_flags & kRequired) == kRequired) {
            std::memset(alloc_info.pMappedData, 0, sizeof(uint32_t));
            _marker_ptr = reinterpret_cast<std::atomic<uint32_t> *>(
                alloc_info.pMappedData);
        } else {
            if (_marker_buffer != VK_NULL_HANDLE) {
                vmaDestroyBuffer(_device->allocator().allocator(),
                                 _marker_buffer, _marker_allocation);
            }
            _marker_buffer = VK_NULL_HANDLE;
            _marker_allocation = VK_NULL_HANDLE;
            _marker_ptr = nullptr;
        }
    }
    return true;
}

Stream *VkDStorageStream::_ensure_copy_stream() noexcept {
    if (_copy_stream != nullptr) { return _copy_stream; }
    if (_device == nullptr) { return nullptr; }
    auto info = _device->create_stream(StreamTag::COPY);
    if (info.handle == 0u ||
        info.handle == luisa::compute::invalid_resource_handle) {
        return nullptr;
    }
    _copy_stream_handle = info.handle;
    _copy_stream = reinterpret_cast<Stream *>(info.handle);
    return _copy_stream;
}

void VkDStorageStream::_wait_timeline_sem(uint64_t target, bool allow_spin) noexcept {
    if (target == 0u || _completed_value.load(std::memory_order_acquire) >= target) { return; }
    auto const vk_device = _device->logic_device();
    uint64_t current = 0u;
    VK_CHECK_RESULT(vkGetSemaphoreCounterValue(vk_device, _timeline_sem, &current));
    if (current >= target) {
        _completed_value.store(current, std::memory_order_release);
        return;
    }
    if (allow_spin && _spin_us > 0u) {
        // Bounded spin before blocking: the GPU is usually a few microseconds
        // behind (the host is filling the next slot while this batch runs), and a
        // `vkWaitSemaphores` there would cost a kernel-side block plus a wakeup.
        // 64 pauses between two queries keeps the Vulkan/validation mutex from
        // being hammered while staying far below a microsecond of latency.
        auto const deadline = std::chrono::steady_clock::now() +
                              std::chrono::microseconds{_spin_us};
        while (true) {
            for (uint32_t k = 0u; k < 64u; ++k) { LUISA_INTRIN_PAUSE(); }
            VK_CHECK_RESULT(vkGetSemaphoreCounterValue(
                vk_device, _timeline_sem, &current));
            if (current >= target) {
                _completed_value.store(current, std::memory_order_release);
                return;
            }
            if (std::chrono::steady_clock::now() >= deadline) { break; }
        }
    }
    VkSemaphoreWaitInfo wait_info{};
    wait_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wait_info.semaphoreCount = 1u;
    wait_info.pSemaphores = &_timeline_sem;
    wait_info.pValues = &target;
    VK_CHECK_RESULT(vkWaitSemaphores(
        vk_device, &wait_info,
        std::numeric_limits<uint64_t>::max()));
    auto const previous = _completed_value.load(std::memory_order_relaxed);
    if (target > previous) { _completed_value.store(target, std::memory_order_release); }
}

void VkDStorageStream::_wait_marker_or_timeline(uint64_t target_timeline,
                                                uint32_t target_seq) noexcept {
    if (target_timeline == 0u ||
        _completed_value.load(std::memory_order_acquire) >= target_timeline) { return; }
    if (_marker_ptr != nullptr && target_seq != 0u) {
        // The marker is filled at the tail of the same command buffer, after
        // every copy it carried, so its sequence reaching `target_seq` proves
        // the transfer complete - without the WDDM KMD fence propagation a
        // semaphore counter query pays.  The subtraction is wrap-safe: the
        // sequence never takes the value 0 (see `_submit_direct_cmd`).
        if (static_cast<int32_t>(_marker_ptr->load(std::memory_order_acquire) -
                                 target_seq) >= 0) {
            return;
        }
        if (_spin_us > 0u) {
            // Same bounded-spin budget as `_wait_timeline_sem`, but the poll is
            // one atomic load of host memory instead of a driver call, and the
            // clock is only read once per 64 polls.
            auto const deadline = std::chrono::steady_clock::now() +
                                  std::chrono::microseconds{_spin_us};
            uint32_t polls = 0u;
            while (true) {
                LUISA_INTRIN_PAUSE();
                if (static_cast<int32_t>(
                        _marker_ptr->load(std::memory_order_acquire) -
                        target_seq) >= 0) {
                    return;
                }
                if ((++polls & 63u) == 0u &&
                    std::chrono::steady_clock::now() >= deadline) {
                    break;
                }
            }
        }
        // The marker spin above already burned the whole `_spin_us` budget, so
        // the semaphore fallback must block straight away.
        _wait_timeline_sem(target_timeline, /*allow_spin=*/false);
        return;
    }
    _wait_timeline_sem(target_timeline, /*allow_spin=*/true);
}

VkDStorageStream::CmdSlot VkDStorageStream::_acquire_cmd() noexcept {
    // A command buffer is about to be reused: everything the ring retired on the
    // way here is either done or will be waited for right below, so this is the
    // natural place to hand retired sources back (no extra query: the watermark
    // is polled once and reused).
    _reap_retired_sources_locked();
    auto const index = _next_cmd;
    auto const cmd = _cmd_buffers[index];
    if (_cmd_fences[index] != 0u) {
        // The buffer is only reusable once the submission that recorded into it
        // retired, which the stream's own timeline reports.  This must be the
        // strict semaphore retirement - never the host marker, whose observation
        // does not prove the command buffer itself retired.
        _wait_timeline_sem(_cmd_fences[index]);
        _cmd_fences[index] = 0u;
    }
    // Upload-only helper: its command ring never grows past the original 16
    // entries (downloads use `_reserve_cmd`).  Preserve the power-of-two codegen
    // instead of emitting a runtime division on every upload submission.
    //
    // That modulo is only sound on the *base* ring: on a ring re-dimensioned by
    // `_reserve_cmd_capacity_for_download()` it would walk `_next_cmd` back into a
    // buffer whose retirement fence `_reserve_cmd()` has just handed to an in-flight
    // submission, i.e. re-record a command buffer that may still be executing.  Today
    // only `dispatch()`'s direction routing keeps a Download stream away from the
    // upload flush paths, so pin the invariant instead of relying on it.
    LUISA_ASSERT(_cmd_slot_count == kCmdSlots,
                 "Vulkan DirectStorage: the command ring was re-dimensioned to {} "
                 "slot(s); a download stream must submit through `_reserve_cmd()`.",
                 _cmd_slot_count);
    _next_cmd = (_next_cmd + 1u) % kCmdSlots;
    return CmdSlot{.cmd = cmd, .index = index};
}

void VkDStorageStream::_drain_pending_waits_on_host() noexcept {
    if (_pending_waits.empty()) { return; }
    for (auto const &w : _pending_waits) {
        if (!w.token) { continue; }
        std::lock_guard token_lock{w.token->mtx};
        if (w.token->evt == nullptr ||
            w.token->evt->gpu_completed(w.value)) {
            continue;
        }
        w.token->evt->_host_wait(w.value);
    }
    _pending_waits.clear();
}

void VkDStorageStream::_refresh_wait_chain() noexcept {
    if (_wait_chain_fence == 0u) { return; }
    auto completed = _completed_value.load(std::memory_order_acquire);
    if (completed < _wait_chain_fence && _timeline_sem != VK_NULL_HANDLE) {
        uint64_t current = 0u;
        VK_CHECK_RESULT(vkGetSemaphoreCounterValue(
            _device->logic_device(), _timeline_sem, &current));
        if (current > completed) {
            _completed_value.store(current, std::memory_order_release);
            completed = current;
        }
    }
    if (completed >= _wait_chain_fence) {
        _wait_chain_fence = 0u;
        _active_ext_waits.clear();
    }
}

void VkDStorageStream::_forward_waits_to_copy_stream(
    Stream *stream, luisa::span<const EventWaitEntry> entries) noexcept {
    if (stream == nullptr || entries.empty()) { return; }
    for (auto const &w : entries) {
        if (!w.token) { continue; }
        std::lock_guard token_lock{w.token->mtx};
        if (w.token->evt == nullptr ||
            w.token->evt->gpu_completed(w.value)) {
            continue;
        }
        stream->wait(w.token->evt, w.value);
    }
}

void VkDStorageStream::_submit_direct_wait_only(EventWaitEntry const &entry) noexcept {
    if (!entry.token) { return; }
    std::unique_lock<std::mutex> wait_token_lock{entry.token->mtx};
    auto *evt = entry.token->evt;
    if (evt == nullptr) { return; }
    std::unique_lock<std::mutex> wait_submission_lock{evt->_submission_mtx};
    auto const tracked_signal = evt->last_signaled_fence();
    auto const current_value = evt->known_completed_gpu_fence();
    auto const max_difference = _device->max_timeline_semaphore_value_difference();
    auto value_plan = detail::plan_timeline_semaphore_wait(
        current_value, tracked_signal, entry.value, max_difference);
    if (!value_plan &&
        value_plan.status == detail::TimelineSemaphoreValueStatus::
                                 TRACKED_SIGNAL_RANGE_EXCEEDED) {
        value_plan = detail::plan_timeline_semaphore_wait(
            evt->current_gpu_value(), tracked_signal,
            entry.value, max_difference);
    }
    LUISA_ASSERT(
        static_cast<bool>(value_plan),
        "Invalid Vulkan timeline-semaphore wait {} (tracked signal "
        "{}, max difference {}): {}.",
        entry.value, tracked_signal, max_difference,
        detail::timeline_semaphore_value_status_name(value_plan.status));
    if (value_plan.already_satisfied) { return; }

    auto const wait_semaphore = evt->semaphore();
    auto const wait_fence = evt->_acquire_wait_fence_locked();
    auto const signal_value = ++_timeline_value;

    VkSemaphore wait_sems[2]{};
    VkPipelineStageFlags wait_stages[2]{};
    uint64_t wait_vals[2]{};
    uint32_t wait_count = 0u;
    if (_wait_chain_fence != 0u) {
        wait_sems[wait_count] = _timeline_sem;
        wait_stages[wait_count] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        wait_vals[wait_count] = _wait_chain_fence;
        ++wait_count;
    }
    wait_sems[wait_count] = wait_semaphore;
    wait_stages[wait_count] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    wait_vals[wait_count] = entry.value;
    ++wait_count;

    VkTimelineSemaphoreSubmitInfo timeline_info{};
    timeline_info.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    timeline_info.waitSemaphoreValueCount = wait_count;
    timeline_info.pWaitSemaphoreValues = wait_vals;
    timeline_info.signalSemaphoreValueCount = 1u;
    timeline_info.pSignalSemaphoreValues = &signal_value;
    detail::QueueSubmitRequest request{};
    request.wait_semaphores = wait_sems;
    request.wait_stage_masks = wait_stages;
    request.wait_count = wait_count;
    request.signal_semaphores = &_timeline_sem;
    request.signal_count = 1u;
    request.fence = wait_fence;
    request.pnext = &timeline_info;
    {
        std::lock_guard queue_lock{_device->copy_queue_mtx()};
        (void)detail::queue_submit(_copy_queue, _device, request);
    }
    // The value is in flight from here on.  `_timeline_value` may be *ahead* of this
    // one (reserved by the same thread for the next submission), which is exactly why
    // a re-entrant reader waits on this boundary instead of on the reservation.
    if (_type == DStorageStreamType::Download) {
        _last_submitted_timeline.store(signal_value, std::memory_order_release);
    }
    if (wait_fence != VK_NULL_HANDLE) {
        evt->_wait_fences.emplace_back(wait_fence);
    }
    _wait_chain_fence = signal_value;
    _active_ext_waits.emplace_back(entry);
}

void VkDStorageStream::_run_callbacks_after_drain(
    luisa::vector<luisa::move_only_function<void()>> &callbacks) noexcept {
    if (callbacks.empty()) { return; }
    // Nothing consults a retirement thread on the direct path, so the stream's own
    // timeline (plus the COPY stream, when it was used) is what completion means.
    _wait_timeline_sem(_timeline_value);
    if (_copy_stream_dirty.load(std::memory_order_acquire) && _copy_stream_handle != 0u) {
        _device->synchronize_stream(_copy_stream_handle);
        _copy_stream_dirty.store(false, std::memory_order_release);
    }
    for (auto &callback : callbacks) { callback(); }
    callbacks.clear();
}

VkDStorageStream::~VkDStorageStream() noexcept {
    // Unregister from the device state first, before touching any of this stream's
    // own state and *without* holding `_mtx`: `drain_all_stream_timelines()`
    // holds `VkDStorageState::_streams_mtx` while locking `_mtx` (through
    // `drain_timeline()`), so the only deadlock-free order is
    // `_streams_mtx` -> `_mtx`.  Blocking here until that lock is released is
    // also what guarantees the stream stays alive for as long as the device state
    // can see it.
    if (auto *ext = _ext.load(std::memory_order_acquire)) {
        ext->unregister_stream(this);
    }
    // Destruction order matters for Vulkan: staged batches read the slot buffers
    // and refer to the timeline semaphore (and, in fallback mode, to the COPY
    // stream's timeline), so the device has to be completely drained before either
    // the slots, the command pool or the semaphores are released
    // (VUID-vkDestroySemaphore-semaphore-05149 / -vkDestroyBuffer).
    // ---- download engine teardown ------------------------------------------
    // Order: submit what was recorded, let the *device* retire it, let the
    // publication worker publish it, stop the worker, and only then release the
    // handles a published stage retained.  Nothing is submitted after the device
    // drained below.
    if (_type == DStorageStreamType::Download) {
        {
            std::unique_lock lk{_dl_mtx};
            // Waits out a submission section another thread still owns before it
            // submits the rest: every recorded stage must be in flight, otherwise the
            // publication worker below could never publish it and the join would never
            // finish.
            _drain_download_submissions_locked(lk);
        }
        if (_device != nullptr) {
            if (_direct_mode && _timeline_sem != VK_NULL_HANDLE) {
                _wait_timeline_sem(_timeline_value);
            }
            if (_copy_stream_dirty.load(std::memory_order_acquire) &&
                _copy_stream_handle != 0u) {
                _device->synchronize_stream(_copy_stream_handle);
                _copy_stream_dirty.store(false, std::memory_order_release);
            }
        }
        // Every GPU copy retired above, so the worker can publish the whole queue and
        // then exit; a stage that was queued but never submitted was submitted by the
        // flush above.
        _stop_download_worker();
        {
            std::lock_guard lk{_dl_mtx};
            _download_pending.clear();
            _download_pending_head = 0u;
            _download_pieces.clear();
            _download_publish_ops.clear();
            // Retained sources registered by the final drain are released here - before
            // the ring buffers and the retained handles go (finding: a dispatch aborted
            // mid-way used to leak the last file/pinned reference).
            _release_all_retired_sources();
        }
        _destroy_download_ring();
    }
    if (_device != nullptr) {
        if (_direct_mode && _type != DStorageStreamType::Download) {
            _wait_timeline_sem(_timeline_value);
        }
        if (_copy_stream_handle != 0u) {
            _device->synchronize_stream(_copy_stream_handle);
        }
        // The device is drained, so every source this stream retained can be
        // released: the last reference to a file unmaps it (and closes its OS
        // handle), the last reference to a pinned range releases its VkBuffer.
        if (_type != DStorageStreamType::Download) {
            _release_all_retired_sources();
        }
        // The timeline wait above retired every submission whose command buffer
        // writes the host completion marker, so its storage is released here -
        // before the command pool and the semaphore, like every other resource
        // those command buffers referenced.
        if (_marker_buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(_device->allocator().allocator(),
                             _marker_buffer, _marker_allocation);
            _marker_buffer = VK_NULL_HANDLE;
            _marker_allocation = VK_NULL_HANDLE;
            _marker_ptr = nullptr;
        }
    }
    _copy_stream_dirty.store(false, std::memory_order_release);
    // Waits no submission ever carried do not refer to anything on the device, so
    // dropping them here is safe (the token stays alive as long as the event).
    _pending_waits.clear();
    _active_ext_waits.clear();
    _wait_chain_fence = 0u;
    _pending_copies.clear();
    _direct_copies.clear();
    _copy_regions.clear();
    for (auto &slot : _slots) {
        slot.buffer.reset();
        slot.capacity = 0u;
        slot.pending_fence = 0u;
        slot.pending_marker = 0u;
    }
    if (_device != nullptr) {
        auto const device = _device->logic_device();
        if (_cmd_pool != VK_NULL_HANDLE) {
            // Frees the ring's command buffers with it; they are idle because of
            // the timeline wait above.
            vkDestroyCommandPool(device, _cmd_pool, Device::alloc_callbacks());
            _cmd_pool = VK_NULL_HANDLE;
        }
        for (auto &cmd : _cmd_buffers) { cmd = VK_NULL_HANDLE; }
        for (auto &fence : _cmd_fences) { fence = 0u; }
        if (_timeline_sem != VK_NULL_HANDLE) {
            vkDestroySemaphore(device, _timeline_sem, Device::alloc_callbacks());
            _timeline_sem = VK_NULL_HANDLE;
        }
    }
    if (_device != nullptr && _ring_event_handle != 0u) {
        _device->destroy_event(_ring_event_handle);
        _ring_event_handle = 0u;
        _ring_event = nullptr;
    }
    if (_device != nullptr && _copy_stream_handle != 0u) {
        _device->destroy_stream(_copy_stream_handle);
        _copy_stream_handle = 0u;
        _copy_stream = nullptr;
    }
}

void VkDStorageStream::synchronize() noexcept {
    if (_type == DStorageStreamType::Download) {
        // `synchronize()` means "the published bytes are final": the deferred host
        // stages (positional writes, growth commits, raw memcpys) and the deferred
        // callbacks/event signals are part of the operation.
        _synchronize_download();
        return;
    }
    std::lock_guard lck{_mtx};
    if (_direct_mode) {
        if (_wait_chain_fence == 0u &&
            _last_marked_timeline == _timeline_value &&
            _last_marked_seq != 0u) {
            // The last submission carried a host completion marker and no
            // external wait chain is outstanding, so one atomic load of the
            // marker proves everything this stream submitted has landed -
            // skipping the WDDM KMD fence propagation of a semaphore query.
            _wait_marker_or_timeline(_timeline_value, _last_marked_seq);
        } else {
            _wait_timeline_sem(_timeline_value);
            _wait_chain_fence = 0u;
            _active_ext_waits.clear();
        }
    }
    if (_copy_stream_dirty.load(std::memory_order_acquire) && _copy_stream_handle != 0u) {
        _device->synchronize_stream(_copy_stream_handle);
        _copy_stream_dirty.store(false, std::memory_order_release);
    }
    // A wait with no following submission is never carried by anything, so it is
    // satisfied here - exactly like `Stream::sync()` does for its dangling waits.
    _drain_pending_waits_on_host();
    // Everything this stream submitted has completed, so every retained source can
    // go (this is also what makes closing a file *and then* deleting it from disk
    // safe on Windows, where the OS handle is only released with the object).
    _release_all_retired_sources();
    {
        // A cancellation filter only applies to work that is still in flight.
        std::lock_guard cancel_lock{_cancel_mtx};
        _cancel_rules.clear();
    }
}

void VkDStorageStream::signal(Event *event, uint64_t fence) noexcept {
    if (_type == DStorageStreamType::Download) {
        // A public event is a *final* completion proof: it is signalled on the internal
        // COPY stream (same `VkQueue`, i.e. strictly after everything this stream
        // submitted), and only once every deferred host stage queued before it
        // published - otherwise a later GPU value could overtake the host publication
        // of an earlier download.  A signal with nothing pending keeps the immediate
        // path so `signal()` never blocks on an unrelated slow write.
        auto *stream = _copy_stream != nullptr ? _copy_stream : _ensure_copy_stream();
        if (stream == nullptr) [[unlikely]] {
            LUISA_WARNING(
                "Vulkan DirectStorage stream cannot signal: its internal COPY "
                "stream could not be created.");
            return;
        }
        {
            std::unique_lock lk{_dl_mtx};
            _flush_download_submission(lk);
            // `_download_ops_running` is part of the condition: a publish op that is
            // *executing* (a callback, or a deferred signal for an earlier `signal()`)
            // has already left the queue, so checking the queue alone would let this
            // later event be signalled first and overtake that earlier op.
            if (_download_pending_head < _download_pending.size() ||
                !_download_publish_ops.empty() || _download_ops_running != 0u) {
                DownloadPublishOp op{};
                op.after_stages = _download_stages_queued;
                // The token (not the pointer) keeps the deferred signal safe: the
                // caller may destroy its event wrapper right after `signal()` returns,
                // and `~Event` clears `token->evt` under the token's own lock.
                op.event_token = event->wait_token();
                op.event_fence = fence;
                _download_publish_ops.emplace_back(std::move(op));
                _dl_cv.notify_all();
                // The publication worker signals the event once the watermark is
                // reached, i.e. after the host stage of every earlier download.
                return;
            }
        }
        if (_type == DStorageStreamType::Download) {
            _counters.events.fetch_add(1u, std::memory_order_relaxed);
        }
        stream->signal(event, fence);
        return;
    }
    std::lock_guard lck{_mtx};
    auto *stream = _ensure_copy_stream();
    if (stream == nullptr) [[unlikely]] {
        LUISA_WARNING(
            "Vulkan DirectStorage stream cannot signal: its internal COPY "
            "stream could not be created.");
        return;
    }
    // Forward any pending waits directly to the COPY stream so `wait() << signal()`
    // chains purely on the GPU (no host sync) via `Stream::signal`'s `_signal_batch`.
    if (!_pending_waits.empty()) {
        _forward_waits_to_copy_stream(stream, _pending_waits);
        _pending_waits.clear();
    }
    // Signalling through the COPY stream is what makes `Event::sync()` and the
    // retirement notification work unchanged: that stream submits on the very same
    // `VkQueue` with an ALL_COMMANDS wait, so every direct transfer submission
    // issued before this point completes first (Vulkan spec §7.4.2, queue
    // submission order).
    _copy_stream_dirty.store(true, std::memory_order_release);
    stream->signal(event, fence);
}

void VkDStorageStream::wait(Event *event, uint64_t fence) noexcept {
    if (event == nullptr) { return; }
    if (_type == DStorageStreamType::Download) {
        std::lock_guard lk{_dl_mtx};
        if (event->gpu_completed(fence)) { return; }
        // Kept here until a direct submission can carry it (its tail wait) or until
        // `synchronize()` satisfies it on the host.
        _pending_waits.emplace_back(EventWaitEntry{event->wait_token(), fence});
        return;
    }
    std::lock_guard lck{_mtx};
    if (!_direct_mode) {
        if (auto *stream = _ensure_copy_stream()) { stream->wait(event, fence); }
        return;
    }
    if (event->gpu_completed(fence)) { return; }
    // Kept here until a direct submission can carry it (its tail wait) or until
    // `synchronize()`/`signal()` satisfy it.
    _pending_waits.emplace_back(EventWaitEntry{event->wait_token(), fence});
}

void VkDStorageStream::set_log_callback(const DeviceInterface::StreamLogCallback &callback) noexcept {
    std::lock_guard lck{_mtx};
    if (auto *stream = _ensure_copy_stream()) { stream->logger = callback; }
}

void VkDStorageStream::drain_timeline() noexcept {
    if (_type == DStorageStreamType::Download) {
        // Draining "the timeline" of a download stream means the *published* bytes are
        // final, so the deferred host stages are part of it.  The backlog counters are
        // only cleared once every one of them published (the old implementation zeroed
        // them here, which made a later stage retirement underflow).
        _synchronize_download();
        return;
    }
    std::lock_guard lck{_mtx};
    if (_direct_mode) { _wait_timeline_sem(_timeline_value); }
    _release_all_retired_sources();
}

void VkDStorageStream::detach_ext() noexcept {
    std::lock_guard lck{_mtx};
    _ext.store(nullptr, std::memory_order_release);
}

VkDStorageStream::StagingSlot &VkDStorageStream::_acquire_slot() noexcept {
    // Reusing a slot waits for the batch that last read it anyway, so retired
    // sources are reaped here without any additional stall.
    _reap_retired_sources_locked();
    auto &slot = _slots[_next_slot];
    _next_slot = (_next_slot + 1u) % _ring_slot_count;
    if (slot.buffer == nullptr) {
        slot.buffer = vstd::make_unique<UploadBuffer>(
            _device, _slot_size, _staging_access);
        slot.capacity = _slot_size;
        slot.pending_fence = 0u;
        // Report the memory type the driver actually handed out, once per stream:
        // the *requested* mode is only a hint, and whether the slot is coherent
        // (no flush needed) or device-local (BAR, i.e. the copy does not read
        // system memory) is what the numbers depend on.
        static std::atomic<bool> reported{false};
        if (!reported.exchange(true, std::memory_order_relaxed)) {
            VkMemoryPropertyFlags mem_flags = 0u;
            vmaGetAllocationMemoryProperties(
                _device->allocator().allocator(),
                slot.buffer->allocation(), &mem_flags);
            LUISA_INFO(
                "Vulkan DirectStorage staging slot memory: requested {}, "
                "allocated VkMemoryPropertyFlags={:#x} (HOST_COHERENT={}, "
                "HOST_CACHED={}, DEVICE_LOCAL={}), slot_size={} byte(s).",
                staging_memory_mode_name(),
                static_cast<uint32_t>(mem_flags),
                (mem_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0u,
                (mem_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0u,
                (mem_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u,
                _slot_size);
        }
    }
    if (slot.pending_fence != 0u) {
        if (_direct_mode) {
            // The host completion marker written at the tail of the slot's last
            // batch proves its DMA landed with one atomic load; the semaphore
            // remains the fallback (and the only retirement proof
            // `_acquire_cmd` accepts).  No event semantics, no notification, no
            // retirement thread involved.
            _wait_marker_or_timeline(slot.pending_fence, slot.pending_marker);
        } else if (_ring_event != nullptr && !_ring_event->gpu_completed(slot.pending_fence)) {
            // Wait directly on the GPU timeline this slot's batch signalled.
            // `StreamSignalEventCommand` signals the event's VkSemaphore inside the
            // copy batch's own submission, so the semaphore value - not a
            // retirement-thread notification - is the ground truth here.
            VkSemaphore semaphore = _ring_event->semaphore();
            uint64_t value = slot.pending_fence;
            VkSemaphoreWaitInfo wait_info{};
            wait_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            wait_info.semaphoreCount = 1u;
            wait_info.pSemaphores = &semaphore;
            wait_info.pValues = &value;
            VK_CHECK_RESULT(vkWaitSemaphores(
                _device->logic_device(), &wait_info,
                std::numeric_limits<uint64_t>::max()));
        }
        slot.pending_fence = 0u;
        slot.pending_marker = 0u;
    }
    // Whatever the previous owner submitted retired above (or never existed), and the
    // next dispatch fills this slot from offset 0 again.
    slot.submitted = 0u;
    return slot;
}

// ---------------------------------------------------------------------------
// Phase 3: deferred retirement, backlog accounting and error reporting
// ---------------------------------------------------------------------------

uint64_t VkDStorageStream::_poll_completed_timeline() noexcept {
    if (_timeline_sem != VK_NULL_HANDLE) {
        uint64_t current = 0u;
        auto const completed = _completed_value.load(std::memory_order_relaxed);
        if (vkGetSemaphoreCounterValue(_device->logic_device(), _timeline_sem,
                                      &current) == VK_SUCCESS &&
            current > completed) {
            _completed_value.store(current, std::memory_order_release);
        }
    }
    return _completed_value.load(std::memory_order_acquire);
}

void VkDStorageStream::_reap_retired_sources_locked() noexcept {
    if (_retired_sources.empty() && _pending_submissions.empty()) { return; }
    auto const completed = _poll_completed_timeline();
    if (completed == 0u) { return; }
    if (!_retired_sources.empty()) {
        auto keep = size_t{0u};
        for (auto i = size_t{0u}; i < _retired_sources.size(); i++) {
            auto entry = _retired_sources[i];
            if (entry.fence_value <= completed) {
                // The submission that read this source retired: the reference the
                // batch took goes back, and the last one destroys the object.
                if (entry.file != nullptr) { entry.file->release(); }
                if (entry.pinned != nullptr) { entry.pinned->release(); }
            } else {
                if (keep != i) { _retired_sources[keep] = entry; }
                keep++;
            }
        }
        _retired_sources.resize(keep);
    }
    if (!_pending_submissions.empty()) {
        auto retired_bytes = uint64_t{0u};
        auto retired_requests = uint32_t{0u};
        auto keep = size_t{0u};
        for (auto i = size_t{0u}; i < _pending_submissions.size(); i++) {
            auto entry = _pending_submissions[i];
            if (entry.fence_value <= completed) {
                retired_bytes += entry.bytes;
                retired_requests += entry.requests;
            } else {
                if (keep != i) { _pending_submissions[keep] = entry; }
                keep++;
            }
        }
        _pending_submissions.resize(keep);
        if (retired_bytes != 0u) {
            _pending_bytes.fetch_sub(retired_bytes, std::memory_order_relaxed);
        }
        if (retired_requests != 0u) {
            _pending_requests.fetch_sub(retired_requests, std::memory_order_relaxed);
        }
    }
}

void VkDStorageStream::_release_all_retired_sources() noexcept {
    // A batch that was retained but never submitted cannot happen (every dispatch
    // path flushes), so this is purely defensive.
    for (auto *file : _batch_direct_files) { file->release(); }
    for (auto *pinned : _batch_direct_pinned) { pinned->release(); }
    _batch_direct_files.clear();
    _batch_direct_pinned.clear();
    for (auto const &entry : _retired_sources) {
        if (entry.file != nullptr) { entry.file->release(); }
        if (entry.pinned != nullptr) { entry.pinned->release(); }
    }
    _retired_sources.clear();
    _pending_submissions.clear();
    _pending_requests.store(0u, std::memory_order_relaxed);
    _pending_bytes.store(0u, std::memory_order_relaxed);
}

void VkDStorageStream::_account_submission_locked(uint64_t fence_value,
                                                 uint64_t bytes,
                                                 uint32_t requests) noexcept {
    if (requests == 0u && bytes == 0u) { return; }
    _pending_submissions.emplace_back(PendingSubmission{
        .fence_value = fence_value, .bytes = bytes, .requests = requests});
    _pending_requests.fetch_add(requests, std::memory_order_relaxed);
    _pending_bytes.fetch_add(bytes, std::memory_order_relaxed);
}

void VkDStorageStream::_report_error_locked(DStorageErrorCode code, int64_t native_code,
                                            uint64_t tag, luisa::string message) noexcept {
    DStorageErrorRecord record;
    record.code = code;
    record.failure_count = 1u;
    record.native_error_code = native_code;
    record.cancellation_tag = tag;
    record.message = message;
    {
        std::lock_guard error_lock{_error_mtx};
        if (_last_error.code == DStorageErrorCode::Ok) {
            // First failure: it is the classification the caller polls for.
            _last_error = record;
        } else {
            // Keep the earliest diagnosis (its code / native code / tag) and only
            // accumulate the count, like `DSTORAGE_ERROR_RECORD::FirstFailure`.
            _last_error.failure_count += 1u;
        }
        _pending_error_records.emplace_back(std::move(record));
    }
}

void VkDStorageStream::_deliver_pending_errors() noexcept {
    // Snapshot both the records and the handler under `_error_mtx`, then run the user
    // code with **no lock held at all**: a handler that polls or replaces this stream's
    // callback (or that triggers a nested delivery) must not revisit the non-recursive
    // `_error_mtx`.  The handler is owned through a `shared_ptr`, so replacing it while
    // it runs only drops a reference - it can never free the functor being executed.
    luisa::vector<DStorageErrorRecord> records;
    std::shared_ptr<DStorageErrorCallback> handler;
    {
        std::lock_guard error_lock{_error_mtx};
        if (_pending_error_records.empty()) { return; }
        records.swap(_pending_error_records);
        if (_has_error_handler.load(std::memory_order_acquire) && _error_callback) {
            handler = _error_callback;
        }
    }
    if (!handler || !*handler) {
        // Without a handler the failure was already reported (or skipped) by the
        // caller, so there is nothing to deliver.
        return;
    }
    for (auto const &record : records) {
        (*handler)(record);
    }
    // `handler` and `records` are destroyed here, with no lock held.
}

void VkDStorageStream::set_error_callback(DStorageErrorCallback callback) noexcept {
    // The functor is boxed first (outside the lock) so a delivery that is already running
    // keeps its handler alive through its own reference: installing a new callback can
    // therefore never free the functor the delivering thread is executing.
    std::shared_ptr<DStorageErrorCallback> installed;
    if (callback) {
        installed = std::make_shared<DStorageErrorCallback>(std::move(callback));
    }
    std::shared_ptr<DStorageErrorCallback> previous;
    {
        std::lock_guard error_lock{_error_mtx};
        _has_error_handler.store(installed != nullptr, std::memory_order_release);
        previous = std::move(_error_callback);
        _error_callback = std::move(installed);
    }
    // `previous` dies here, with no lock held: a handler's deleter may do anything,
    // including calling back into this stream.
}

DStorageErrorRecord VkDStorageStream::poll_last_error() noexcept {
    std::lock_guard error_lock{_error_mtx};
    auto record = std::move(_last_error);
    _last_error = DStorageErrorRecord{};
    return record;
}

void VkDStorageStream::cancel_requests(uint64_t mask, uint64_t value) noexcept {
    std::lock_guard lck{_cancel_mtx};
    // `mask == 0` with `value == 0` would match every request, including the
    // untagged ones; DirectStorage allows it, so it is accepted here as well.
    _cancel_rules.emplace_back(CancelRule{.mask = mask, .value = value});
}

DStorageQueueStatus VkDStorageStream::query_status() const noexcept {
    DStorageQueueStatus status{};
    if (_type == DStorageStreamType::Download) {
        // A download status query never blocks on a running dispatch or on the
        // publication worker: it either takes the engine lock or reports the atomics.
        if (std::unique_lock lk{const_cast<VkDStorageStream *>(this)->_dl_mtx,
                                std::try_to_lock};
            lk.owns_lock()) {
            const_cast<VkDStorageStream *>(this)->_reap_retired_sources_locked();
        }
        status.pending_requests = _pending_requests.load(std::memory_order_relaxed);
        status.pending_bytes = _pending_bytes.load(std::memory_order_relaxed);
        // The free readback credits are the backpressure a caller can observe: exactly
        // the number of further chunks the ring can accept without retiring anything.
        status.available_slots = download_free_credits();
        return status;
    }
    {
        std::lock_guard lck{_mtx};
        const_cast<VkDStorageStream *>(this)->_reap_retired_sources_locked();
    }
    status.pending_requests = _pending_requests.load(std::memory_order_relaxed);
    status.pending_bytes = _pending_bytes.load(std::memory_order_relaxed);
    // No native queue: the host-staged ring never rejects a request, so the
    // depth is unbounded.
    status.available_slots = 0xffffffffu;
    return status;
}

bool VkDStorageStream::_materialize_slot_copies(StagingSlot &slot) noexcept {
    if (_slot_copies.empty()) { return true; }
    auto *base = static_cast<std::byte *>(slot.buffer->mapped_ptr());
    auto const total = _slot_copy_bytes;
    auto const threads = _copy_threads;
    constexpr size_t kMinFileReadSplitBytes = 64ull * 1024ull;
    auto report_failed_task = [&](vk_dstorage_detail::StagingCopyTask const &failed_task) noexcept {
        auto const message = luisa::format(
            "Failed to read {} byte(s) at offset {} from '{}'.",
            failed_task.size, failed_task.file_offset,
            failed_task.file != nullptr ? failed_task.file->path() : luisa::string_view{});
        if (_has_error_handler.load(std::memory_order_acquire)) {
            _report_error_locked(DStorageErrorCode::IoError, 0,
                                 failed_task.cancellation_tag, message);
        } else {
            LUISA_ERROR_WITH_LOCATION("{}", message);
        }
    };
    auto finish_with_error = [&](vk_dstorage_detail::StagingCopyTask const *tasks,
                                 size_t count,
                                 vk_dstorage_detail::CopyErrorState const &error_state) noexcept {
        auto const index = error_state.first_task.load(std::memory_order_acquire);
        if (tasks != nullptr && index < count) {
            report_failed_task(tasks[index]);
        } else {
            luisa::string const message = "Failed to read a deferred file range.";
            if (_has_error_handler.load(std::memory_order_acquire)) {
                _report_error_locked(DStorageErrorCode::IoError, 0, 0u, message);
            } else {
                LUISA_ERROR_WITH_LOCATION("{}", message);
            }
        }
        _slot_copies.clear();
        _split_copies.clear();
        _slot_copy_bytes = 0u;
    };
    auto clear_tasks = [&]() noexcept {
        _slot_copies.clear();
        _split_copies.clear();
        _slot_copy_bytes = 0u;
    };
    auto const serial_slice = vk_dstorage_detail::WorkerSlice{0u, _slot_copies.size()};
    // Whether the batch uses the deferred path at all was decided once in
    // `dispatch()` (from the batch's total staged bytes), so all this has to check is
    // whether the slot *can* be split.  Re-applying the batch threshold here would
    // silently disable the fan-out for every batch whose slots are smaller than the
    // threshold (a 256 MiB batch has 4 MiB slots), i.e. for exactly the batches the
    // threshold just decided to defer.
    vk_dstorage_detail::CopyErrorState error_state{};
    if (threads <= 1u || _copy_pool == nullptr) {
        // Single-threaded pool or a deliberately single-threaded run: no dispatch.
        vk_dstorage_detail::copy_slice(base, _slot_copies.data(), serial_slice, &error_state);
        if (error_state.failed.load(std::memory_order_acquire)) {
            finish_with_error(_slot_copies.data(), _slot_copies.size(), error_state);
            return false;
        }
        clear_tasks();
        return true;
    }
    // ---- one task array whose largest task is ~1/(2N) of the job -------------
    // Splitting only the *large* tasks is what unifies "a single 4 MiB copy" and
    // "1024 x 64 KiB fragments" into the same contiguous-range partition: after the
    // split both have at least ~2N tasks, so a byte-balanced index range per thread
    // is also a byte-balanced amount of work.  File-backed tasks use a 64 KiB
    // (4 KiB aligned) split floor so small fragments stay one syscall each.
    auto const min_tasks = static_cast<size_t>(threads) * 2u;
    auto const chunk = std::max<size_t>(
        64u, vk_dstorage_detail::align_up(
                 (total + min_tasks - 1u) / min_tasks, 64u));
    auto const file_chunk = std::max<size_t>(
        kMinFileReadSplitBytes, vk_dstorage_detail::align_up(chunk, 4096u));
    auto *tasks = _slot_copies.data();
    auto count = _slot_copies.size();
    bool split = false;
    for (auto const &task : _slot_copies) {
        auto const limit = task.src != nullptr ? chunk : file_chunk;
        if (task.size > limit) {
            split = true;
            break;
        }
    }
    if (split) {
        _split_copies.clear();
        _split_copies.reserve(count + min_tasks);
        for (auto const &task : _slot_copies) {
            if (task.src != nullptr) {
                if (task.size <= chunk) {
                    _split_copies.emplace_back(task);
                    continue;
                }
                // Sub-slices are cut on a 64-byte grid relative to the task start, so a
                // split introduces no alignment the original copy did not already have
                // (`chunk` is 64-byte aligned) while still covering every byte exactly
                // once, including a trailing piece that is not a multiple of 64.
                for (auto offset = size_t{0u}; offset < task.size; offset += chunk) {
                    auto const piece = std::min(chunk, task.size - offset);
                    _split_copies.emplace_back(vk_dstorage_detail::StagingCopyTask{
                        task.src + offset, nullptr, 0u, task.cancellation_tag,
                        task.dst_off + offset, piece});
                }
            } else {
                if (task.size <= file_chunk) {
                    _split_copies.emplace_back(task);
                    continue;
                }
                for (auto offset = size_t{0u}; offset < task.size; offset += file_chunk) {
                    auto const piece = std::min(file_chunk, task.size - offset);
                    _split_copies.emplace_back(vk_dstorage_detail::StagingCopyTask{
                        nullptr, task.file, task.file_offset + offset, task.cancellation_tag,
                        task.dst_off + offset, piece});
                }
            }
        }
        tasks = _split_copies.data();
        count = _split_copies.size();
    }
    // ---- one contiguous, byte-balanced index range per thread ----------------
    vk_dstorage_detail::WorkerSlice slices[vk_dstorage_detail::kMaxCopyThreads]{};
    auto const per_thread = (total + threads - 1u) / threads;
    auto worker = size_t{0u};
    auto accum = size_t{0u};
    slices[0].begin = 0u;
    for (auto i = size_t{0u}; i < count; ++i) {
        accum += tasks[i].size;
        auto const workers_left = static_cast<size_t>(threads) - 1u - worker;
        auto const tasks_left = count - 1u - i;
        // Hand the range over once it holds a full share, but never leave a later
        // thread without at least one task.
        if (workers_left != 0u && accum >= per_thread && tasks_left >= workers_left) {
            slices[worker].end = i + 1u;
            ++worker;
            slices[worker].begin = i + 1u;
            accum = 0u;
        }
    }
    slices[worker].end = count;
    for (auto i = worker + 1u; i < threads; ++i) {
        slices[i].begin = count;
        slices[i].end = count;
    }
    if (worker == 0u) {
        // Everything landed in slice 0 (the job is smaller than one full share), so
        // there is nothing to fan out: copy it on this thread and leave the pool alone
        // instead of publishing a job that only one thread would work on.
        vk_dstorage_detail::copy_slice(base, tasks, slices[0], &error_state);
        if (error_state.failed.load(std::memory_order_acquire)) {
            finish_with_error(tasks, count, error_state);
            return false;
        }
        clear_tasks();
        return true;
    }
    _copy_pool->run(base, tasks, slices, &error_state);
    if (error_state.failed.load(std::memory_order_acquire)) {
        finish_with_error(tasks, count, error_state);
        return false;
    }
    clear_tasks();
    return true;
}

void VkDStorageStream::_flush_slot(
    StagingSlot &slot, size_t slot_used,
    luisa::vector<luisa::move_only_function<void()>> *final_callbacks) noexcept {
    bool const has_callbacks = final_callbacks != nullptr && !final_callbacks->empty();
    // The request walk now only *records* what has to be copied into the slot, so the
    // bytes are materialised here - the single choke point every flush path (slot
    // full, alignment overflow, texture request, end of dispatch) goes through, and
    // always before `flush_range` publishes them.
    if (!_materialize_slot_copies(slot)) {
        // A deferred file read failed: drop the poisoned staging copies, never submit
        // them to the GPU, keep `slot.submitted` monotonic across partial flushes,
        // and still retire the callbacks in order.
        _pending_copies.clear();
        if (slot_used > slot.submitted) { slot.submitted = slot_used; }
        if (has_callbacks) {
            auto callbacks = std::move(*final_callbacks);
            final_callbacks->clear();
            if (_direct_mode) {
                _run_callbacks_after_drain(callbacks);
            } else if (auto *stream = _ensure_copy_stream()) {
                luisa::vector<luisa::unique_ptr<Command>> empty_cmds;
                _copy_stream_dirty.store(true, std::memory_order_release);
                stream->dispatch(
                    vstd::span<const luisa::unique_ptr<Command>>{
                        empty_cmds.data(), empty_cmds.size()},
                    std::move(callbacks), {}, /*inqueue_limit=*/false);
            } else {
                for (auto &callback : callbacks) { callback(); }
            }
        }
        return;
    }
    bool const has_copies = !_pending_copies.empty();
    if (!has_copies && !has_callbacks) { return; }
    // `slot_used` is this slot's cumulative watermark, so the bytes carried by *this*
    // submission - what it accounts as backlog and what the host has to publish - start
    // where the slot's previous submission ended (`slot.submitted`, 0 for the first one).
    // Everything below uses that range instead of the whole used prefix.
    auto const flush_begin = slot.submitted;
    auto const flush_bytes = slot_used - flush_begin;
    luisa::vector<luisa::move_only_function<void()>> callbacks;
    if (has_callbacks) {
        callbacks = std::move(*final_callbacks);
        final_callbacks->clear();
    }
    if (_direct_mode) {
        if (!has_copies) {
            // Nothing to submit (the streaming path always stages at least one copy
            // before attaching callbacks, so this is only a safety net).
            _run_callbacks_after_drain(callbacks);
            return;
        }
        // ---- direct transfer-queue submission ----------------------------------
        // Publish the host writes of *this* submission to the device before the copies
        // are submitted (a no-op for HOST_COHERENT staging memory, which is decided once
        // at allocation time).  Only the range added since this slot's previous
        // submission is published - the bytes below it have not changed since their own
        // flush, and a non-coherent VMA flush rounds the range out to the atom size
        // anyway, so at most one shared atom is written back with the values it already
        // holds.
        slot.buffer->flush_range(flush_begin, slot_used);
        auto const acquired = _acquire_cmd();
        auto const cb = acquired.cmd;
        // No explicit `vkResetCommandBuffer`: the pool carries
        // VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, so `vkBeginCommandBuffer`
        // implicitly resets the buffer (and `_acquire_cmd` already waited for the
        // submission that last recorded into it).
        VkCommandBufferBeginInfo begin_info{};
        begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK_RESULT(vkBeginCommandBuffer(cb, &begin_info));
        auto const src_vkbuf = slot.buffer->vk_buffer();
        constexpr auto kNoDst = std::numeric_limits<uint64_t>::max();
        uint64_t run_dst = kNoDst;
        VkBuffer dst_vkbuf = VK_NULL_HANDLE;
        size_t dst_max_end = 0u;
        // Records the regions collected for the current destination buffer.
        auto flush_regions = [&]() noexcept {
            if (_copy_regions.empty()) { return; }
            vkCmdCopyBuffer(cb, src_vkbuf, dst_vkbuf,
                            static_cast<uint32_t>(_copy_regions.size()),
                            _copy_regions.data());
            _copy_regions.clear();
        };
        // Two regions of the same destination buffer may overlap (a request that
        // rewrites bytes of an earlier one). Vulkan leaves the result of
        // overlapping copies within one command undefined, so the earlier batch is
        // completed first through a transfer->transfer memory dependency.
        auto order_overlapping_batch = [&]() noexcept {
            flush_regions();
            VkMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cb,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0u,
                                 1u, &barrier, 0u, nullptr, 0u, nullptr);
        };
        for (auto const &copy : _pending_copies) {
            if (copy.size == 0u) { continue; }
            if (copy.dst_handle != run_dst) {
                // A new destination buffer: its regions cannot overlap the previous
                // one's, so the previous run is simply closed.
                flush_regions();
                run_dst = copy.dst_handle;
                dst_vkbuf = reinterpret_cast<Buffer const *>(run_dst)->vk_buffer();
                dst_max_end = 0u;
            } else if (copy.dst_offset < dst_max_end) {
                // The watermark says "this *may* overlap"; only an actual interval
                // intersection needs the barrier.  The ascending
                // `multifile`/`frag` patterns interleave small gaps, so the
                // watermark alone used to insert a full transfer barrier into
                // almost every region.  Above 64 recorded regions the O(n) scan
                // would cost more than the barrier it might save, so the
                // conservative answer is kept.
                bool overlaps = _copy_regions.size() > 64u;
                if (!overlaps) {
                    auto const new_begin = copy.dst_offset;
                    auto const new_end = copy.dst_offset + copy.size;
                    for (auto const &r : _copy_regions) {
                        if (new_begin < r.dstOffset + r.size && r.dstOffset < new_end) {
                            overlaps = true;
                            break;
                        }
                    }
                }
                if (overlaps) {
                    order_overlapping_batch();
                    dst_max_end = 0u;
                }
            }
            VkBufferCopy region{};
            region.srcOffset = copy.src_offset;
            region.dstOffset = copy.dst_offset;
            region.size = copy.size;
            _copy_regions.emplace_back(region);
            dst_max_end = std::max(dst_max_end, copy.dst_offset + copy.size);
        }
        flush_regions();
        auto const staged_bytes = static_cast<uint64_t>(flush_bytes);
        auto const staged_requests = static_cast<uint32_t>(_pending_copies.size());
        _pending_copies.clear();
        // A staged submission reads only the staging slot, and its bytes were
        // copied on the host *before* the submit, so no source is retained here;
        // only the backlog counters are updated.
        _submit_direct_cmd(cb, acquired.index, &slot, staged_bytes, staged_requests);
        // Recorded, so the next submission of this slot starts where this one ended.
        slot.submitted = slot_used;
        // The stream's timeline now holds that submission's signal value, so this waits
        // for exactly this batch before running the callbacks.
        _run_callbacks_after_drain(callbacks);
        return;
    }
    // ---- fallback: the internal COPY stream records and submits ----------------
    luisa::vector<luisa::unique_ptr<Command>> batch_cmds;
    if (has_copies) {
        // Publish the host writes of this submission to the device (a no-op for
        // HOST_COHERENT staging memory); like the direct path, only the range added since
        // this slot's previous submission.
        slot.buffer->flush_range(flush_begin, slot_used);
        batch_cmds.reserve(_pending_copies.size() + 1u);
        for (auto const &copy : _pending_copies) {
            batch_cmds.emplace_back(luisa::make_unique<BufferCopyCommand>(
                reinterpret_cast<uint64_t>(slot.buffer.get()), copy.dst_handle,
                copy.src_offset, copy.dst_offset, copy.size));
        }
        _pending_copies.clear();
        if (_ring_event_handle != 0u) {
            auto fence = ++_ring_fence;
            batch_cmds.emplace_back(luisa::make_unique<StreamSignalEventCommand>(
                _ring_event_handle, fence));
            slot.pending_fence = fence;
        }
    }
    if (auto *stream = _ensure_copy_stream()) {
        // No `inqueue_limit` here: the ring itself bounds the work in flight, and
        // the device-wide in-flight cap would serialize the slots.
        _copy_stream_dirty.store(true, std::memory_order_release);
        stream->dispatch(
            vstd::span<const luisa::unique_ptr<Command>>{
                batch_cmds.data(), batch_cmds.size()},
            std::move(callbacks), {}, /*inqueue_limit=*/false);
        // Recorded, so the next submission of this slot starts here (unchanged when
        // this flush only carried callbacks and submitted nothing).
        slot.submitted = slot_used;
        if (has_copies && _ring_event_handle == 0u) {
            // Without a timeline value there is no way to tell when this slot is
            // free again, so fall back to waiting for the stream right away.
            _device->synchronize_stream(_copy_stream_handle);
        }
    } else if (!callbacks.empty()) {
        for (auto &callback : callbacks) { callback(); }
        callbacks.clear();
    }
}

void VkDStorageStream::_flush_direct_copies(
    luisa::vector<luisa::move_only_function<void()>> *final_callbacks) noexcept {
    // Reap whatever the timeline already retired before appending a new entry.
    _reap_retired_sources_locked();
    bool const has_copies = !_direct_copies.empty();
    bool const has_callbacks = final_callbacks != nullptr && !final_callbacks->empty();
    if (!has_copies && !has_callbacks) { return; }
    luisa::vector<luisa::move_only_function<void()>> callbacks;
    if (has_callbacks) {
        callbacks = std::move(*final_callbacks);
        final_callbacks->clear();
    }
    if (!has_copies) {
        // Nothing to submit: drain the direct timeline for the callbacks only.
        // A retained source without a copy to carry it can never retire, so it is
        // given back defensively (unreachable: both lists are appended together).
        for (auto *file : _batch_direct_files) { file->release(); }
        for (auto *pinned : _batch_direct_pinned) { pinned->release(); }
        _batch_direct_files.clear();
        _batch_direct_pinned.clear();
        _run_callbacks_after_drain(callbacks);
        return;
    }
    // ---- one direct transfer-queue submission for the whole run ---------------
    auto const acquired = _acquire_cmd();
    auto const cb = acquired.cmd;
    // No explicit `vkResetCommandBuffer`: the pool carries
    // VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, so `vkBeginCommandBuffer`
    // implicitly resets the buffer (and `_acquire_cmd` already waited for the
    // submission that last recorded into it).
    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK_RESULT(vkBeginCommandBuffer(cb, &begin_info));
    constexpr auto kNoDst = std::numeric_limits<uint64_t>::max();
    VkBuffer run_src = VK_NULL_HANDLE;
    uint64_t run_dst = kNoDst;
    VkBuffer dst_vkbuf = VK_NULL_HANDLE;
    size_t dst_max_end = 0u;
    // True once two different imported sources wrote the same destination
    // buffer: from then on every further overlap is treated conservatively.
    bool multi_src_on_dst = false;
    // Bytes / native copies this submission carries (backlog accounting).
    uint64_t batch_bytes = 0u;
    // Bytes of the *current* destination buffer that an ordered (single-read or
    // ordered-batch) copy already wrote, and whether any exists.  A copy of an
    // `UnorderedDestinations` batch skips the conservative overlap barrier, but
    // only below this watermark: a prior ordered copy may still be overwritten.
    size_t ordered_dst_end = 0u;
    bool dst_touched_by_ordered = false;
    // Records the regions collected for the current (source, destination) run.
    auto flush_regions = [&]() noexcept {
        if (_copy_regions.empty()) { return; }
        vkCmdCopyBuffer(cb, run_src, dst_vkbuf,
                        static_cast<uint32_t>(_copy_regions.size()),
                        _copy_regions.data());
        _copy_regions.clear();
    };
    // Two regions of the same destination buffer may overlap (a request that
    // rewrites bytes of an earlier one). Vulkan leaves the result of
    // overlapping copies within one command undefined, so the earlier batch is
    // completed first through a transfer->transfer memory dependency.
    auto order_overlapping_batch = [&]() noexcept {
        flush_regions();
        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0u,
                             1u, &barrier, 0u, nullptr, 0u, nullptr);
    };
    for (auto const &copy : _direct_copies) {
        if (copy.size == 0u) { continue; }
        if (copy.dst_handle != run_dst) {
            // A new destination buffer: its regions cannot overlap the previous
            // one's, so the previous run is simply closed.
            flush_regions();
            run_dst = copy.dst_handle;
            dst_vkbuf = reinterpret_cast<Buffer const *>(run_dst)->vk_buffer();
            run_src = copy.src_buffer;
            dst_max_end = 0u;
            multi_src_on_dst = false;
            ordered_dst_end = 0u;
            dst_touched_by_ordered = false;
        } else if (copy.src_buffer != run_src) {
            // Same destination, different imported source: close the previous
            // source's run, and order it against the new one when their
            // destination ranges may overlap.
            flush_regions();
            run_src = copy.src_buffer;
            if (copy.dst_offset < dst_max_end) {
                // Inside one `UnorderedDestinations` batch the destinations are
                // pairwise disjoint (the validation layer enforces it), so only
                // an unordered copy that reaches into what an *ordered* copy
                // wrote still needs the barrier.
                bool overlaps = true;
                if (copy.unordered) {
                    overlaps = dst_touched_by_ordered &&
                               copy.dst_offset < ordered_dst_end;
                }
                if (overlaps) {
                    order_overlapping_batch();
                    dst_max_end = 0u;
                    multi_src_on_dst = false;
                } else {
                    multi_src_on_dst = true;
                }
            } else {
                multi_src_on_dst = true;
            }
        } else if (copy.dst_offset < dst_max_end) {
            // The watermark says "this *may* overlap"; only an actual interval
            // intersection needs the barrier.  Above 64 recorded regions the
            // O(n) scan would cost more than the barrier it might save, so the
            // conservative answer is kept (as is any multi-source destination).
            bool overlaps = false;
            if (copy.unordered) {
                // Disjoint inside the batch; only an ordered copy below the
                // copy can still be overwritten.  No O(n) scan, no "too many
                // regions" fallback: an unordered batch is *the* case with
                // thousands of regions.
                overlaps = dst_touched_by_ordered && copy.dst_offset < ordered_dst_end;
            } else {
                overlaps = multi_src_on_dst || _copy_regions.size() > 64u;
                if (!overlaps) {
                    auto const new_begin = copy.dst_offset;
                    auto const new_end = copy.dst_offset + copy.size;
                    for (auto const &r : _copy_regions) {
                        if (new_begin < r.dstOffset + r.size && r.dstOffset < new_end) {
                            overlaps = true;
                            break;
                        }
                    }
                }
            }
            if (overlaps) {
                order_overlapping_batch();
                dst_max_end = 0u;
                multi_src_on_dst = false;
            }
        }
        if (!copy.unordered) {
            dst_touched_by_ordered = true;
            ordered_dst_end = std::max(ordered_dst_end, copy.dst_offset + copy.size);
        }
        VkBufferCopy region{};
        region.srcOffset = copy.src_offset;
        region.dstOffset = copy.dst_offset;
        region.size = copy.size;
        _copy_regions.emplace_back(region);
        dst_max_end = std::max(dst_max_end, copy.dst_offset + copy.size);
        batch_bytes += copy.size;
    }
    flush_regions();
    auto const batch_requests = static_cast<uint32_t>(_direct_copies.size());
    _direct_copies.clear();
    auto const signal_value = _submit_direct_cmd(
        cb, acquired.index, nullptr, batch_bytes, batch_requests);
    // Hand the references this batch took over to the graveyard, tagged with the
    // exact timeline value that retires the submission reading them.  The
    // `VkBuffer` / mapping / registration underneath each source therefore stays
    // valid until the transfer queue is done with it, no matter when the caller
    // destroys its `DStorageFile` / `DStorageHostMemory` handle.
    for (auto *file : _batch_direct_files) {
        _retired_sources.emplace_back(RetiredSource{signal_value, file, nullptr});
    }
    for (auto *pinned : _batch_direct_pinned) {
        _retired_sources.emplace_back(RetiredSource{signal_value, nullptr, pinned});
    }
    _batch_direct_files.clear();
    _batch_direct_pinned.clear();
    // The stream's timeline now holds that submission's signal value, so this
    // waits for exactly this batch before running the callbacks.
    _run_callbacks_after_drain(callbacks);
}

VkDStorageStream::CmdSlot VkDStorageStream::_reserve_cmd(uint64_t &cmd_reuse_fence) noexcept {
    // The command buffer is picked (and `_next_cmd` advanced) here, but the wait for
    // its previous submission is *returned*, not performed: the download engine waits
    // for it outside `_dl_mtx`, the upload path keeps waiting inline through
    // `_acquire_cmd()`.  `_cmd_fences[index]` is cleared because ownership of that
    // retirement value has moved into the caller's submission.
    auto const index = _next_cmd;
    _next_cmd = (_next_cmd + 1u) % _cmd_slot_count;
    cmd_reuse_fence = _cmd_fences[index];
    _cmd_fences[index] = 0u;
    return CmdSlot{.cmd = _cmd_buffers[index], .index = index};
}

size_t VkDStorageStream::_reserve_cmd_capacity_for_download(size_t wanted) noexcept {
    // The download ring is deeper than the upload ring (`kMaxDownloadSlots` vs
    // `kMaxRingSlots`), while the command ring used to be sized for the upload
    // geometry only.  With a deep readback ring the submitter would then become the
    // depth limiter: every `_cmd_slot_count` submissions it would block on
    // `_wait_timeline_sem(cmd_reuse_fence)`, so a `--ring-slots 32/64` sweep would
    // measure the command ring, not the pipeline.  Growing the ring here (once, after
    // the direction and the ring depth are known) keeps `download_ring_slots` the real
    // depth bound and costs an upload stream nothing.
    auto const target = std::min(wanted, kMaxCmdSlots);
    if (target <= _cmd_slot_count || _cmd_pool == VK_NULL_HANDLE || _device == nullptr) {
        return _cmd_slot_count;
    }
    VkCommandBufferAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc_info.commandPool = _cmd_pool;
    alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc_info.commandBufferCount = static_cast<uint32_t>(target - _cmd_slot_count);
    auto *const first = _cmd_buffers + _cmd_slot_count;
    if (vkAllocateCommandBuffers(_device->logic_device(), &alloc_info, first) != VK_SUCCESS) {
        // Fail closed on the *ring depth* instead of on the submission: the command
        // capacity that exists is the honest bound, and the caller clamps the readback
        // ring to it.
        LUISA_WARNING("Vulkan DirectStorage download ring: the device refused {} extra "
                      "command buffer(s); the readback ring is limited to {} slot(s).",
                      target - _cmd_slot_count, _cmd_slot_count);
        return _cmd_slot_count;
    }
    for (auto i = _cmd_slot_count; i < target; i++) { _cmd_fences[i] = 0u; }
    _cmd_slot_count = target;
    return _cmd_slot_count;
}

void VkDStorageStream::_begin_direct_submission_locked(DirectSubmission &submission) noexcept {
    // ---- host completion marker tail --------------------------------------
    // The sequence is reserved here so marker values stay ordered with the timeline
    // value even though the fill itself is recorded without the lock.  A 4-byte fill
    // of that sequence, ordered after every copy of the command buffer by a
    // transfer->transfer barrier and made host-visible by a transfer->host barrier,
    // lets the host observe this submission's completion with one atomic load
    // instead of a semaphore counter query (see `_wait_marker_or_timeline`).
    submission.marker_seq = 0u;
    if (_marker_buffer != VK_NULL_HANDLE) {
        auto seq = ++_marker_seq;
        if (seq == 0u) { seq = ++_marker_seq; }// 0 means "no marker"
        submission.marker_seq = seq;
    }
    // ---- waits ------------------------------------------------------------
    // Every wait stays purely on the GPU (no host sync): earlier entries in a
    // multi-wait sequence are chained into `_timeline_sem` via wait-only submits on
    // `_copy_queue`, and the tail wait rides directly on this command buffer's
    // submission alongside `(_timeline_sem, _wait_chain_fence)` when an active wait
    // chain has not yet retired.  The submission carries the waited event's
    // semaphore, so it also carries a lifetime fence for that reference
    // (VUID-vkDestroySemaphore-semaphore-05149) - and both the token lock and the
    // event's submission lock stay held until that fence is recorded, preventing
    // `~Event` from destroying the semaphore in between.  The chaining submissions
    // below are the one driver call this split keeps inside the lock: they only exist
    // for a dispatch that attached two or more waits, and they record no command
    // buffer.
    _refresh_wait_chain();
    if (!_pending_waits.empty()) {
        for (auto i = size_t{0u}; i + 1u < _pending_waits.size(); ++i) {
            _submit_direct_wait_only(_pending_waits[i]);
        }
        auto const &tail = _pending_waits.back();
        if (tail.token) {
            submission.token = tail.token;
            submission.token_lock = std::unique_lock<std::mutex>{submission.token->mtx};
            if (auto *evt = submission.token->evt) {
                submission.submission_lock =
                    std::unique_lock<std::mutex>{evt->_submission_mtx};
                auto const tracked_signal = evt->last_signaled_fence();
                auto const current_value = evt->known_completed_gpu_fence();
                auto const max_difference = _device->max_timeline_semaphore_value_difference();
                auto value_plan = detail::plan_timeline_semaphore_wait(
                    current_value, tracked_signal, tail.value, max_difference);
                if (!value_plan &&
                    value_plan.status == detail::TimelineSemaphoreValueStatus::
                                             TRACKED_SIGNAL_RANGE_EXCEEDED) {
                    value_plan = detail::plan_timeline_semaphore_wait(
                        evt->current_gpu_value(), tracked_signal,
                        tail.value, max_difference);
                }
                LUISA_ASSERT(
                    static_cast<bool>(value_plan),
                    "Invalid Vulkan timeline-semaphore wait {} (tracked signal "
                    "{}, max difference {}): {}.",
                    tail.value, tracked_signal, max_difference,
                    detail::timeline_semaphore_value_status_name(value_plan.status));
                if (!value_plan.already_satisfied) {
                    submission.wait_event = evt;
                    submission.wait_semaphore = evt->semaphore();
                    submission.wait_value = tail.value;
                    submission.wait_fence = evt->_acquire_wait_fence_locked();
                    submission.tail_entry = tail;
                }
            }
        }
        if (submission.wait_event == nullptr) { submission.release_event_locks(); }
        // The wait list is owned by this submission from here on: a `wait()` that runs
        // while the lock is released appends to a *fresh* list for the next one.
        _pending_waits.clear();
    }
    // ---- timeline value and command buffer --------------------------------
    // Reserved under the lock, signalled outside it.  `_dl_submitting` (download
    // engine) / the stream lock (upload path) guarantee that no other submission of
    // this stream can take a value in between, so the values are still signalled in
    // submission order.
    submission.signal_value = ++_timeline_value;
    submission.wait_chain_fence = _wait_chain_fence;
    _cmd_fences[submission.cmd_index] = submission.signal_value;
    if (submission.marker_seq != 0u) {
        _last_marked_timeline = submission.signal_value;
        _last_marked_seq = submission.marker_seq;
    }
    if (submission.wait_semaphore != VK_NULL_HANDLE) {
        _wait_chain_fence = submission.signal_value;
        _active_ext_waits.emplace_back(submission.tail_entry);
    }
}

void VkDStorageStream::_execute_direct_submission(DirectSubmission &submission) noexcept {
    auto const cb = submission.cmd;
    if (submission.marker_seq != 0u) {
        VkMemoryBarrier order_fill{};
        order_fill.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        order_fill.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT |
                                   VK_ACCESS_TRANSFER_WRITE_BIT;
        order_fill.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0u,
                             1u, &order_fill, 0u, nullptr, 0u, nullptr);
        vkCmdFillBuffer(cb, _marker_buffer, 0u, sizeof(uint32_t), submission.marker_seq);
        VkMemoryBarrier make_host_visible{};
        make_host_visible.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        make_host_visible.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        make_host_visible.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cb,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0u,
                             1u, &make_host_visible, 0u, nullptr, 0u, nullptr);
    }
    VK_CHECK_RESULT(vkEndCommandBuffer(cb));
    // ---- submit -----------------------------------------------------------
    auto const signal_value = submission.signal_value;
    VkSemaphore wait_sems[2]{};
    VkPipelineStageFlags wait_stages[2]{};
    uint64_t wait_vals[2]{};
    uint32_t wait_count = 0u;
    if (submission.wait_chain_fence != 0u) {
        wait_sems[wait_count] = _timeline_sem;
        wait_stages[wait_count] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        wait_vals[wait_count] = submission.wait_chain_fence;
        ++wait_count;
    }
    if (submission.wait_semaphore != VK_NULL_HANDLE) {
        wait_sems[wait_count] = submission.wait_semaphore;
        wait_stages[wait_count] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        wait_vals[wait_count] = submission.wait_value;
        ++wait_count;
    }
    VkTimelineSemaphoreSubmitInfo timeline_info{};
    timeline_info.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    timeline_info.waitSemaphoreValueCount = wait_count;
    timeline_info.pWaitSemaphoreValues = wait_count == 0u ? nullptr : wait_vals;
    timeline_info.signalSemaphoreValueCount = 1u;
    timeline_info.pSignalSemaphoreValues = &signal_value;
    detail::QueueSubmitRequest request{};
    request.command_buffers = &cb;
    request.command_buffer_count = 1u;
    request.wait_semaphores = wait_count == 0u ? nullptr : wait_sems;
    request.wait_stage_masks = wait_count == 0u ? nullptr : wait_stages;
    request.wait_count = wait_count;
    request.signal_semaphores = &_timeline_sem;
    request.signal_count = 1u;
    request.fence = submission.wait_fence;
    request.pnext = &timeline_info;
    {
        std::lock_guard queue_lock{_device->copy_queue_mtx()};
        (void)detail::queue_submit(_copy_queue, _device, request);
    }
    // The reserved value is in flight from here on, which is what a reader that must
    // not wait for a *reservation* (the publication worker's re-entrant synchronize)
    // is allowed to observe.  Uploads never use this diagnostic state/counter.
    if (_type == DStorageStreamType::Download) {
        _last_submitted_timeline.store(signal_value, std::memory_order_release);
        _counters.fences.fetch_add(1u, std::memory_order_relaxed);
    }
    if (submission.wait_fence != VK_NULL_HANDLE && submission.wait_event != nullptr) {
        submission.wait_event->_wait_fences.emplace_back(submission.wait_fence);
    }
    // The wait fence is recorded, so the event semaphore can no longer be destroyed
    // under this submission.
    submission.release_event_locks();
}

uint64_t VkDStorageStream::_submit_direct_cmd(VkCommandBuffer cb, size_t cmd_index,
                                               StagingSlot *slot_or_null,
                                               uint64_t bytes, uint32_t requests) noexcept {
    // The upload path keeps its historical shape: every decision *and* the driver work
    // run under the caller's stream lock, through exactly the same two helpers the
    // download engine uses, so nothing is submitted twice and the semantics of the two
    // directions cannot drift.
    DirectSubmission submission{};
    submission.cmd = cb;
    submission.cmd_index = cmd_index;
    _begin_direct_submission_locked(submission);
    _execute_direct_submission(submission);
    if (slot_or_null != nullptr) {
        slot_or_null->pending_fence = submission.signal_value;
        slot_or_null->pending_marker = submission.marker_seq;
    }
    // Backlog bookkeeping (`query_queue_status`): the submission is retired by
    // exactly the timeline value it just signalled.
    _account_submission_locked(submission.signal_value, bytes, requests);
    return submission.signal_value;
}


// ---------------------------------------------------------------------------
// VkDStorageStream: download ring, deferred host publication and encode
// ---------------------------------------------------------------------------
// A download stream owns a bounded readback ring that is *separate* from the upload
// staging ring: the slots are host-visible `VK_BUFFER_USAGE_TRANSFER_DST_BIT` buffers
// (the upload slots are TRANSFER_SRC), they are filled by the GPU and read by the
// host, and a slot only becomes reusable after *both* phases finished - the GPU copy
// (`gpu_fence`) and the host consumption that publishes the bytes (`host_pending`).
//
// Nothing here follows a host stage inline on the submitting thread: one publication
// worker per stream waits for a stage's GPU fence, runs the positional write / raw
// memcpy / invalidation and only then advances the publication watermark.  The
// submitting thread returns with the work pending; it only ever waits for a *ring
// slot* (never for the whole device) when the ring is exhausted, which is exactly the
// backpressure `download_staging_buffer_size` / `download_ring_slots` describe.
//
// Two engines exist, and one of them is selected once at stream creation:
//   * `DownloadGpu::DirectTimeline`: `vkCmdCopyBuffer` recorded into the direct
//     transfer ring and submitted with `_timeline_sem` (plus the host marker).
//   * `DownloadGpu::CopyStreamEvent`: `BufferCopyCommand` /
//     `TextureToBufferCopyCommand` dispatched on the internal COPY stream and
//     retired through its timeline event.
// Image (texture/mip) sources always use the COPY stream, because that is the engine
// whose command list owns the image-layout state and the barrier pass; both engines
// submit on the *same* `VkQueue`, so their submission order is still the record
// order (Vulkan spec §7.4.2).
//
// NOTE: that "same queue" argument - and therefore every ordering claim in this
// section that relies on submission order - assumes the backend routes the batches
// itself.  It holds while `device()->config_ext() == nullptr`; with a command-reorder
// extension installed, `Stream::dispatch` may route COPY work through
// `execute_command_buffer` and the two engines are no longer ordered by the queue
// alone.  The download stream does not require the reorder extension, so a device
// that has one must be created without it (or the download engine falls back to the
// COPY stream for buffers as well, which keeps a single engine).

namespace {
/// True on the thread that runs `VkDStorageStream`'s publication worker.  A user
/// callback that re-enters the stream from there (for instance by calling
/// `synchronize()`) must not wait for the publication queue it is itself draining.
thread_local bool tls_download_publisher = false;
}// namespace

bool VkDStorageStream::_init_download_ring(size_t budget, size_t chunk,
                                           size_t slots) noexcept {
    if (_device == nullptr) { return false; }
    // ---- checked, documented geometry -------------------------------------
    // The budget is clamped into [one page, kMaxDownloadBudget] *first*, so the
    // later `std::clamp(chunk, kMinDownloadChunk, budget)` can never be called with
    // `lo > hi` (undefined behaviour) and a `SIZE_MAX` request cannot turn into a
    // gigantic allocation.  The chunk is then clamped into
    // [one page, min(budget, kMaxDownloadChunk)] and rounded up to a page, staying
    // inside the (page-rounded) budget, so a hostile geometry always resolves to a
    // *reported* geometry instead of overflowing the slot count or dividing by
    // zero.  `align_up` saturates, so no arithmetic here can wrap.
    auto const budget_bytes = std::clamp(
        budget == 0u ? vk_dstorage_detail::kDefaultDownloadBudget : budget,
        vk_dstorage_detail::kMinDownloadChunk,
        vk_dstorage_detail::kMaxDownloadBudget);
    auto const chunk_limit = std::min(budget_bytes, vk_dstorage_detail::kMaxDownloadChunk);
    auto const chunk_bytes = std::max(
        vk_dstorage_detail::kMinDownloadChunk,
        std::min(vk_dstorage_detail::align_up(
                     std::clamp(chunk == 0u ? vk_dstorage_detail::kDefaultDownloadChunk : chunk,
                                vk_dstorage_detail::kMinDownloadChunk, chunk_limit),
                     vk_dstorage_detail::kMinDownloadChunk),
                 budget_bytes & ~(vk_dstorage_detail::kMinDownloadChunk - 1u)));
    auto const max_slots = std::max<size_t>(1u, budget_bytes / chunk_bytes);
    auto requested_slots = std::clamp<size_t>(
        slots == 0u ? std::min<size_t>(vk_dstorage_detail::kDefaultDownloadSlots, max_slots) : slots,
        1u, std::min<size_t>(kMaxDownloadSlots, max_slots));
    // The direct engine records one command buffer per submission, so the depth the
    // readback ring advertises is only real if the command ring can retire as many
    // submissions as the ring holds slots.  Grow the command ring first and clamp the
    // *reported* ring depth to it when the device refuses: `download_ring_slots` must
    // never claim a depth the submitter cannot reach.
    if (_direct_mode) {
        auto const cmd_capacity = _reserve_cmd_capacity_for_download(requested_slots);
        if (cmd_capacity < requested_slots) {
            LUISA_WARNING("Vulkan DirectStorage download ring clamped from {} to {} "
                          "slot(s): the command-buffer ring can only retire that many "
                          "submissions.",
                          requested_slots, cmd_capacity);
            requested_slots = std::max<size_t>(1u, cmd_capacity);
        }
    }
    auto const slot_count = requested_slots;
    for (auto i = size_t{0u}; i < slot_count; i++) {
        auto &slot = _download_slots[i];
        // `download_destination`: TRANSFER_SRC | TRANSFER_DST | UBO/SSBO, i.e. both a
        // legal `vkCmdCopyBuffer`/`vkCmdCopyImageToBuffer` target and a handle the
        // COPY-stream fallback can address as a plain buffer.  `kReadBack` asks the
        // allocator for host-cached, host-visible memory.
        slot.buffer = vstd::make_unique<UploadBuffer>(
            _device, chunk_bytes, AccessType::kReadBack,
            /*download_destination=*/true);
        if (slot.buffer == nullptr || slot.buffer->vk_buffer() == VK_NULL_HANDLE ||
            slot.buffer->mapped_ptr() == nullptr) [[unlikely]] {
            LUISA_WARNING("Vulkan DirectStorage download ring: the device refused a {} "
                          "byte(s) readback buffer.",
                          chunk_bytes);
            // Partial initialisation: give the already-created slots back instead of
            // leaking them until the (never created) stream is destroyed.
            _destroy_download_ring();
            return false;
        }
        slot.mapped = slot.buffer->mapped_ptr();
        // A HOST_CACHED readback allocation is normally also coherent; a write-combined
        // one is not, and then every published range has to be invalidated first.
        slot.coherent = slot.buffer->is_host_coherent();
        slot.capacity = chunk_bytes;
        slot.host_pending = false;
    }
    _download_budget = chunk_bytes * slot_count;
    _download_chunk = chunk_bytes;
    _download_slot_count = slot_count;
    _download_free_credits.store(static_cast<uint32_t>(slot_count),
                                 std::memory_order_relaxed);
    // `download_queue_capacity` bounds the number of *requests* in flight; a value of
    // zero keeps the historical unbounded behaviour.
    _download_request_credits = _download_queue_capacity;
    // Diagnostic peaks: the readback footprint of this stream is exactly the ring
    // (bounded by construction), and this engine allocates no device staging at all.
    _counters.allocation_operations.fetch_add(slot_count, std::memory_order_relaxed);
    _counters.peak_readback_bytes.store(_download_budget, std::memory_order_relaxed);
    _counters.peak_device_staging_bytes.store(0u, std::memory_order_relaxed);
    LUISA_INFO("Vulkan DirectStorage download ring created: {} x {} byte(s) "
               "(budget {} byte(s)), queue_capacity = {}, {}.",
               slot_count, chunk_bytes, _download_budget,
               _download_queue_capacity,
               _download_slots[0].coherent ? "coherent" : "needs invalidation");
    return true;
}

void VkDStorageStream::_destroy_download_ring() noexcept {
    for (auto i = size_t{0u}; i < kMaxDownloadSlots; i++) {
        auto &slot = _download_slots[i];
        slot.mapped = nullptr;
        slot.buffer.reset();
        slot.capacity = 0u;
        slot.host_pending = false;
    }
    _download_free_credits.store(0u, std::memory_order_relaxed);
}

void VkDStorageStream::_start_download_worker() noexcept {
    if (_dl_worker_running) { return; }
    _dl_stop = false;
    _dl_worker = std::thread{[this] { _run_download_worker(); }};
    _dl_worker_running = true;
}

void VkDStorageStream::_stop_download_worker() noexcept {
    if (!_dl_worker_running) { return; }
    {
        std::lock_guard lk{_dl_mtx};
        _dl_stop = true;
    }
    _dl_cv.notify_all();
    if (_dl_worker.joinable()) { _dl_worker.join(); }
    _dl_worker_running = false;
    _dl_stop = false;
}

bool VkDStorageStream::_has_unsubmitted_stage_locked() const noexcept {
    for (auto i = _download_pending_head; i < _download_pending.size(); i++) {
        if (_download_pending[i].gpu == DownloadGpu::Pending) { return true; }
    }
    return false;
}

bool VkDStorageStream::_stage_ready_locked(DownloadStage const &stage) const noexcept {
    // A stage that was never submitted cannot run yet, and a stage the submission
    // section has *claimed* (`Submitting`) is not in flight either: its copy is being
    // recorded and submitted right now with `_dl_mtx` released.  Every other engine
    // state is either "no GPU copy" or "wait for this fence", and the wait happens
    // outside the lock.
    return stage.gpu != DownloadGpu::Pending && stage.gpu != DownloadGpu::Submitting;
}

VkDStorageStream::DownloadSlot *VkDStorageStream::_acquire_download_slot(
    std::unique_lock<std::mutex> &lk) noexcept {
    for (;;) {
        for (auto i = size_t{0u}; i < _download_slot_count; i++) {
            auto const index = (_next_download_slot + i) % _download_slot_count;
            auto &slot = _download_slots[index];
            if (!slot.host_pending) {
                // The slot is owned by the stage that is about to be queued: it stays
                // out of the free list until that stage published its bytes.
                slot.host_pending = true;
                _next_download_slot = (index + 1u) % _download_slot_count;
                _download_free_credits.fetch_sub(1u, std::memory_order_relaxed);
                _counters.slot_acquires.fetch_add(1u, std::memory_order_relaxed);
                // A slot handed out again reuses an allocation that already carried a
                // previous stage (it was released by a publication, not freed).
                if (slot.buffer != nullptr) {
                    _counters.slot_reuses.fetch_add(1u, std::memory_order_relaxed);
                }
                return &slot;
            }
        }
        // The ring is exhausted: publish what is queued (through the worker, which is
        // exactly the backpressure the credits advertise) instead of allocating
        // without limit.  Everything recorded so far has to be submitted first,
        // because its slots only become publishable once they are in flight.
        _flush_download_submission(lk);
        if (_download_pending_head >= _download_pending.size() ||
            !_stage_ready_locked(_download_pending[_download_pending_head])) {
            if (_download_pending_head >= _download_pending.size()) {
                // No stage owns a slot: this cannot happen unless a copy was recorded
                // without queueing its stage.  Fail closed instead of silently
                // dropping bytes.
                LUISA_WARNING("Vulkan DirectStorage download ring made no progress "
                              "({} slot(s), {} pending stage(s)).",
                              _download_slot_count, _download_pending.size());
                return nullptr;
            }
        }
        _counters.slot_waits.fetch_add(1u, std::memory_order_relaxed);
        auto const wait_begin = vk_dstorage_detail::steady_us();
        _dl_cv.wait(lk);
        _counters.slot_wait_microseconds.fetch_add(
            vk_dstorage_detail::steady_us() - wait_begin, std::memory_order_relaxed);
    }
}

bool VkDStorageStream::_await_download_request_credit(
    std::unique_lock<std::mutex> &lk) noexcept {
    if (_download_queue_capacity == 0u) { return true; }
    for (;;) {
        if (_download_request_credits != 0u) {
            --_download_request_credits;
            return true;
        }
        // No credit: publish older work (never the whole stream) until one returns.
        _flush_download_submission(lk);
        if (_download_pending_head >= _download_pending.size() &&
            !_has_unsubmitted_stage_locked()) {
            // Nothing in flight that could ever return a credit: fail closed rather
            // than blocking forever.
            LUISA_WARNING("Vulkan DirectStorage download queue capacity ({} request(s)) "
                          "is exhausted with no work in flight.",
                          _download_queue_capacity);
            return false;
        }
        _dl_cv.wait(lk);
    }
}

void VkDStorageStream::_flush_download_submission(std::unique_lock<std::mutex> &lk) noexcept {
    if (_dl_submitting) {
        // Another thread owns the submission section.  It re-scans
        // `_download_pending` before it releases the token, so a stage queued here is
        // picked up there; refusing to submit is what keeps "exactly one submission in
        // flight" true (no double submission, no timeline value signalled out of
        // order).  Every waiter (the ring-slot acquire, `synchronize()`, a deferred
        // signal) is woken by the owner's `_dl_cv.notify_all()`.
        return;
    }
    auto held_since = vk_dstorage_detail::steady_us();
    auto accumulate_hold = [&]() noexcept {
        auto const now = vk_dstorage_detail::steady_us();
        _counters.lock_hold_microseconds.fetch_add(now - held_since,
                                                   std::memory_order_relaxed);
        held_since = now;
    };
    for (;;) {
        // ---- decide the next run (stream state, so still under the lock) -----
        auto index = _download_pending_head;
        while (index < _download_pending.size() &&
               _download_pending[index].gpu != DownloadGpu::Pending) {
            ++index;
        }
        if (index >= _download_pending.size()) { break; }
        auto const use_copy_stream =
            _download_pending[index].is_texture || !_direct_mode;
        auto end = index;
        while (end < _download_pending.size() &&
               _download_pending[end].gpu == DownloadGpu::Pending &&
               (_download_pending[end].is_texture || !_direct_mode) == use_copy_stream &&
               // The diagnostic serial schedule issues one stage per submission, so
               // "serial" really means stage-by-stage completion.
               (!_dl_serial || end == index)) {
            ++end;
        }
        // Claim the run before the lock is released.  `Submitting` is "not runnable":
        // the publication worker cannot publish a copy that is not in flight yet and a
        // concurrent flusher cannot submit the same stage twice, and because
        // publication stops at the first non-runnable stage the run can never be
        // compacted out of `_download_pending` under the owner either.
        for (auto k = index; k < end; k++) {
            _download_pending[k].gpu = DownloadGpu::Submitting;
        }
        _dl_submitting = true;
        // Who owns the section: the token is not a bare bool, because a re-entrant
        // drain can run on the *owner's own* thread (a completion callback that calls
        // `synchronize()`/`dispatch()` while the COPY stream is dispatched above) and
        // must return instead of waiting for itself.
        _dl_submit_owner = std::this_thread::get_id();
        // Publication watermark of the run's last stage, so the serial schedule can
        // wait for the host side without holding the lock.
        auto const serial_target_published =
            _download_stages_published + (end - _download_pending_head);
        auto submitted = false;
        if (use_copy_stream) {
            // --- one COPY-stream submission for the consecutive run [index, end) ---
            // Prove sparse residency *before* constructing the command batch: a rejected
            // stage must not leave an image copy in the submission.  Leases are retained
            // by the COPY stream's GPU-completion callback below, so their release never
            // needs `_dl_mtx`.  A concurrent registry commit may therefore drain them
            // even while this encoder holds `_dl_mtx` and waits for the registry mutex.
            luisa::vector<std::shared_ptr<detail::SparseResidencyReadLease>> residency_leases;
            for (auto k = index; k < end; k++) {
                auto &stage = _download_pending[k];
                if (!stage.sparse || stage.texture == nullptr || stage.failed) { continue; }
                auto box = detail::SparseImageResidencyBox{};
                if (auto lease =
                        _download_stage_residency_box(stage, box)
                            ? _device->sparse_residency_registry().acquire_image_read_lease(
                                  reinterpret_cast<uint64_t>(stage.texture), box)
                            : nullptr) {
                    residency_leases.emplace_back(std::move(lease));
                    continue;
                }
                stage.gpu = DownloadGpu::None;
                stage.failed = true;
                if (stage.operation != nullptr) {
                    (void)stage.operation->failed.exchange(true, std::memory_order_acq_rel);
                }
                LUISA_WARNING("Vulkan DirectStorage sparse download: the requested tile box "
                              "is not provably mapped; the stage fails closed.");
                _report_error_locked(
                    DStorageErrorCode::Unsupported, 0, stage.cancellation_tag,
                    luisa::string{"DirectStorage sparse download tile box is not provably "
                                  "resident for the copy (unmapped, unknown or changed "
                                  "since the request was encoded)."});
            }
            luisa::vector<luisa::unique_ptr<Command>> batch;
            batch.reserve(end - index + 1u);
            // Device-to-host bytes that really made it into the batch: a stage the
            // residency pass rejected, or one whose destination could not be addressed,
            // records no copy and therefore moves nothing.
            auto submitted_bytes = uint64_t{0u};
            for (auto k = index; k < end; k++) {
                auto &stage = _download_pending[k];
                // A stage the residency pass rejected records no copy.
                if (stage.failed) { continue; }
                auto const slot_handle =
                    stage.slot == DownloadStage::kNoSlot
                        ? 0u
                        : reinterpret_cast<uint64_t>(_download_slots[stage.slot].buffer.get());
                if (stage.is_texture) {
                    if (slot_handle == 0u || stage.texture == nullptr) { continue; }
                    for (auto p = stage.piece_begin; p < stage.piece_end; p++) {
                        auto const &piece = _download_pieces[p];
                        batch.emplace_back(luisa::make_unique<TextureToBufferCopyCommand>(
                            slot_handle, piece.slot_offset,
                            reinterpret_cast<uint64_t>(stage.texture), piece.storage,
                            piece.level, piece.tex_size, piece.tex_offset,
                            piece.buffer_row_pitch, piece.buffer_image_height));
                    }
                    if (stage.piece_end > stage.piece_begin) {
                        submitted_bytes += stage.copy_bytes;
                    }
                } else if (slot_handle != 0u && stage.copy_bytes != 0u) {
                    batch.emplace_back(luisa::make_unique<BufferCopyCommand>(
                        stage.src_handle, slot_handle, stage.src_offset, 0u,
                        stage.copy_bytes));
                    submitted_bytes += stage.copy_bytes;
                }
            }
            auto *stream = _copy_stream;
            if (stream == nullptr) {
                // The COPY stream is the only engine for image copies and the fallback
                // engine for buffer copies.  Without it these stages cannot be
                // submitted, so they are failed *closed*: publishing the slot as
                // "complete" would hand uninitialised readback bytes to the caller.
                // The receipt/growth state is failed by the worker through the same
                // terminal path every other stage failure uses.
                LUISA_WARNING("Vulkan DirectStorage download: the internal COPY stream is "
                              "unavailable; {} queued stage(s) fail closed.",
                              end - index);
                _report_error_locked(
                    DStorageErrorCode::IoError, 0, 0,
                    luisa::string{"DirectStorage download stage could not be submitted: "
                                  "the internal COPY stream is unavailable."});
                for (auto k = index; k < end; k++) {
                    auto &stage = _download_pending[k];
                    stage.gpu = DownloadGpu::None;
                    stage.failed = true;
                }
            } else {
                // An empty *copy* list is legal (a window that covers only padding of a
                // `Custom` layout records no region at all; its bytes are published as
                // zeros).  Only a run whose every stage was already failed is skipped:
                // such a run has nothing to submit and the worker publishes the stages
                // as failures, which is also what resolves their growth commitments.
                auto any_live_stage = false;
                for (auto k = index; k < end; k++) {
                    if (!_download_pending[k].failed) {
                        any_live_stage = true;
                        break;
                    }
                }
                if (!any_live_stage) {
                    // Nothing in this run can ever retire on the GPU: every stage of it is
                    // already failed.  They must not keep the `Submitting` claim the section
                    // took above - the publication worker stops at the first non-runnable
                    // stage, so a stranded head would deadlock `synchronize()` instead of
                    // failing closed.  Hand them back as "no GPU copy", exactly like the
                    // rejected-stage paths do; the worker publishes them as failures and
                    // resolves their growth commitments there.
                    for (auto k = index; k < end; k++) {
                        _download_pending[k].gpu = DownloadGpu::None;
                    }
                } else {
                    uint64_t fence = 0u;
                    if (_ring_event_handle != 0u) {
                        fence = ++_ring_fence;
                        batch.emplace_back(luisa::make_unique<StreamSignalEventCommand>(
                            _ring_event_handle, fence));
                        _counters.events.fetch_add(1u, std::memory_order_relaxed);
                    }
                    _copy_stream_dirty.store(true, std::memory_order_release);
                    // No `inqueue_limit`: the ring itself bounds the work in flight, and
                    // the device-wide in-flight cap would serialize the slots.
                    luisa::vector<luisa::move_only_function<void()>> completion_callbacks;
                    if (!residency_leases.empty()) {
                        // Stream callbacks run only after their GPU work completes.
                        // Capturing the leases here keeps every proven mapping alive
                        // through GPU consumption and releases it on the COPY stream's
                        // completion thread without `_dl_mtx`.
                        completion_callbacks.emplace_back(
                            [leases = std::move(residency_leases)]() mutable noexcept {
                                leases.clear();
                            });
                    }
                    auto const copy_command_count = batch.size() - (fence != 0u ? 1u : 0u);
                    _counters.copy_submissions.fetch_add(1u, std::memory_order_relaxed);
                    _counters.commands.fetch_add(copy_command_count, std::memory_order_relaxed);
                    _counters.d2h_copies.fetch_add(copy_command_count, std::memory_order_relaxed);
                    // Only the bytes of the copies that are actually in this batch: a
                    // failed stage (and a window that recorded no region at all) moves
                    // nothing, so it must not inflate the D2H total.
                    _counters.d2h_bytes.fetch_add(submitted_bytes, std::memory_order_relaxed);
                    // ---- driver work: no `_dl_mtx`, no stream state ---------------
                    accumulate_hold();
                    lk.unlock();
                    if (_tracing()) {
                        _trace_marker(luisa::format(
                            "dstorage.dl.submit.copy_stream stages={} commands={} fence={}",
                            end - index, copy_command_count, fence));
                    }
                    stream->dispatch(
                        vstd::span<const luisa::unique_ptr<Command>>{
                            batch.data(), batch.size()},
                        std::move(completion_callbacks), {}, /*inqueue_limit=*/false);
                    // `fence == 0` means there is no timeline value to observe: the only
                    // sound completion proof is a full drain of that stream.  Degenerate
                    // and documented; it is a host drain, so it also stays outside the
                    // lock.
                    if (fence == 0u) { _device->synchronize_stream(_copy_stream_handle); }
                    lk.lock();
                    held_since = vk_dstorage_detail::steady_us();
                    if (fence == 0u) {
                        // The COPY stream was drained on the host above, so every stage of
                        // the run (a rejected one included) is publishable now.
                        for (auto k = index; k < end; k++) {
                            _download_pending[k].gpu = DownloadGpu::None;
                        }
                    } else {
                        for (auto k = index; k < end; k++) {
                            auto &stage = _download_pending[k];
                            // A stage the residency pass rejected recorded no copy: it is
                            // publishable at once (the worker fails it closed) and must never
                            // stay `Submitting`, which would block the publication head.
                            stage.gpu = stage.failed ? DownloadGpu::None
                                                     : DownloadGpu::CopyStreamEvent;
                            if (stage.failed) { continue; }
                            stage.gpu_fence = fence;
                            stage.gpu_marker = 0u;
                        }
                    }
                    submitted = true;
                }
            }
        } else {
            // --- one direct transfer-queue submission for [index, end) -------------
            // The copy list is built under the lock out of plain values only: nothing
            // here may point into `_download_pending` or `_download_pieces`, because
            // both may still grow while the lock is released (the encoder that owns
            // this thread may not, but a concurrent dispatch on this stream may).
            _download_copy_runs.clear();
            _download_copy_regions.clear();
            auto const append_region = [&](VkBuffer src, VkBuffer dst,
                                           size_t src_offset, size_t dst_offset,
                                           size_t bytes) noexcept {
                if (_download_copy_runs.empty() ||
                    _download_copy_runs.back().src != src ||
                    _download_copy_runs.back().dst != dst) {
                    _download_copy_runs.emplace_back(DownloadCopyRun{
                        src, dst, _download_copy_regions.size(), 0u});
                }
                _download_copy_regions.emplace_back(
                    VkBufferCopy{src_offset, dst_offset, bytes});
                _download_copy_runs.back().region_end = _download_copy_regions.size();
            };
            for (auto k = index; k < end; k++) {
                auto const &stage = _download_pending[k];
                // A stage the residency pass rejected never recorded a copy, so it must
                // not contribute a region either (its "bytes" are not in flight).
                if (stage.failed || stage.copy_bytes == 0u) { continue; }
                auto const src = reinterpret_cast<Buffer const *>(stage.src_handle)->vk_buffer();
                VkBuffer dst = VK_NULL_HANDLE;
                size_t dst_offset = 0u;
                if (stage.native_buffer != VK_NULL_HANDLE) {
                    dst = stage.native_buffer;
                    dst_offset = stage.native_offset;
                } else if (stage.slot != DownloadStage::kNoSlot) {
                    dst = _download_slots[stage.slot].buffer->vk_buffer();
                    dst_offset = 0u;
                }
                if (dst == VK_NULL_HANDLE) { continue; }
                append_region(src, dst, stage.src_offset, dst_offset, stage.copy_bytes);
            }
            DirectSubmission submission{};
            auto cmd_reuse_fence = uint64_t{0u};
            auto const acquired = _reserve_cmd(cmd_reuse_fence);
            submission.cmd = acquired.cmd;
            submission.cmd_index = acquired.index;
            submission.cmd_reuse_fence = cmd_reuse_fence;
            // The command buffer may only be recorded into again once the submission
            // that last used it retired.  That is a *pipeline-depth* wait (it can last
            // a whole ring revolution), so it runs with the lock released, before any
            // stream state is resolved, and never while a producer's event submission
            // locks are held: `_begin_direct_submission_locked` is what takes
            // `token->mtx` / `evt->_submission_mtx`, and holding those across a
            // seconds-long wait would stall a concurrent `Event::signal` or `~Event`.
            // Reserve-then-wait-then-begin is safe because `_dl_submitting` keeps every
            // other submission of this stream out: the timeline value is reserved in
            // `_begin_direct_submission_locked` *after* the wait, so signal order is
            // still submission order.
            if (cmd_reuse_fence != 0u) {
                auto const already_retired =
                    _completed_value.load(std::memory_order_acquire) >= cmd_reuse_fence;
                _counters.poll_operations.fetch_add(1u, std::memory_order_relaxed);
                if (!already_retired) {
                    // This wait is not the "GPU is a few microseconds behind" case the
                    // bounded spin is for, so it blocks straight away instead of burning
                    // the spin budget on every ring revolution.  Reported through
                    // poll/block because the public counter block has no dedicated
                    // submitter field, and named explicitly in the trace below: `poll` is
                    // one readiness observation of this encoder, `block` means the cached
                    // watermark said "not retired" so the host has to ask the semaphore at
                    // least once (a query that then reports completion is not a sleep).
                    _counters.block_operations.fetch_add(1u, std::memory_order_relaxed);
                    if (_tracing()) {
                        _trace_marker(luisa::format("dstorage.dl.cmd_reuse_wait cmd={} "
                                                    "fence={}",
                                                    acquired.index, cmd_reuse_fence));
                    }
                    accumulate_hold();
                    lk.unlock();
                    // Strict semaphore retirement - never the host marker, whose
                    // observation does not prove the command buffer itself retired.
                    _wait_timeline_sem(cmd_reuse_fence, /*allow_spin=*/false);
                    lk.lock();
                    held_since = vk_dstorage_detail::steady_us();
                }
            }
            // Everything that decides *what* the submission is happens here, under the
            // lock; only the driver calls below happen without it.
            _begin_direct_submission_locked(submission);
            auto const region_count = _download_copy_regions.size();
            _counters.copy_submissions.fetch_add(1u, std::memory_order_relaxed);
            _counters.command_buffers.fetch_add(1u, std::memory_order_relaxed);
            _counters.commands.fetch_add(region_count, std::memory_order_relaxed);
            _counters.coalesced_copies.fetch_add(_download_copy_runs.size(),
                                                 std::memory_order_relaxed);
            _counters.d2h_copies.fetch_add(region_count, std::memory_order_relaxed);
            for (auto k = index; k < end; k++) {
                auto const &stage = _download_pending[k];
                // Only bytes that really went through a recorded copy: a failed stage
                // moves nothing, so it must not inflate the D2H total.
                if (stage.failed || stage.copy_bytes == 0u) { continue; }
                _counters.d2h_bytes.fetch_add(stage.copy_bytes,
                                              std::memory_order_relaxed);
            }
            // ---- driver work: no `_dl_mtx`, no stream state -----------------------
            accumulate_hold();
            lk.unlock();
            VkCommandBufferBeginInfo begin_info{};
            begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VK_CHECK_RESULT(vkBeginCommandBuffer(submission.cmd, &begin_info));
            // Make every write earlier submissions/graphics work made available to this
            // queue visible to the transfer *reads* below, and make the transfer's own
            // writes visible to the later transfer stages.  This is an
            // execution+memory dependency, not a queue-family ownership transfer: the
            // backend creates its buffers CONCURRENT across the graphics/compute/
            // transfer families whenever those differ
            // (`VkAllocator::apply_queue_sharing`).
            //
            // The destination scope must contain `TRANSFER_READ`: a device-to-host
            // copy *reads* the source buffer in the transfer stage, so without it the
            // producer's writes are not made visible to those reads and the copy may
            // observe stale bytes (Vulkan spec §7.1: the dst access mask is the set of
            // accesses the barrier makes the prior writes available *to*).
            {
                VkMemoryBarrier barrier{};
                barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
                barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                vkCmdPipelineBarrier(submission.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0u, 1u, &barrier,
                                     0u, nullptr, 0u, nullptr);
            }
            // Consecutive regions of the same source/destination pair were coalesced
            // into one native call when the list was built.
            for (auto const &run : _download_copy_runs) {
                vkCmdCopyBuffer(submission.cmd, run.src, run.dst,
                                static_cast<uint32_t>(run.region_end - run.region_begin),
                                _download_copy_regions.data() + run.region_begin);
            }
            if (_tracing()) {
                _trace_marker(luisa::format("dstorage.dl.submit.direct stages={} "
                                            "regions={} runs={} fence={}",
                                            end - index, region_count,
                                            _download_copy_runs.size(),
                                            submission.signal_value));
            }
            // One submission per run, through the same single funnel the upload path
            // uses (marker tail, tail waits, timeline signal, command-buffer
            // retirement); the backlog is retired by the *host publication* of the
            // stages, not here.
            _execute_direct_submission(submission);
            lk.lock();
            held_since = vk_dstorage_detail::steady_us();
            auto const marker = submission.marker_seq;
            for (auto k = index; k < end; k++) {
                auto &stage = _download_pending[k];
                stage.gpu = DownloadGpu::DirectTimeline;
                stage.gpu_fence = submission.signal_value;
                stage.gpu_marker = marker;
            }
            submitted = true;
        }
        if (_dl_serial && submitted && !tls_download_publisher) {
            // The worker may have gone back to sleep while this run was in the
            // `Submitting` state.  Its state became runnable only above, so publish
            // that transition *before* waiting or both threads sleep forever.
            _dl_cv.notify_all();
            // The measured forced-serial baseline: this submission's GPU readback and
            // its host stage both complete before the next submission is issued.  The
            // publication worker is the only thread that can finish the host side, so
            // the lock has to be released while waiting for it; `_dl_submitting` stays
            // set so no other thread can issue the next submission meanwhile.
            while (_download_stages_published < serial_target_published &&
                   !_dl_stop) {
                _counters.block_operations.fetch_add(1u, std::memory_order_relaxed);
                accumulate_hold();
                _dl_cv.wait(lk);
                held_since = vk_dstorage_detail::steady_us();
            }
        }
        _dl_submitting = false;
        _dl_submit_owner = std::thread::id{};
        accumulate_hold();
        // Newly submitted stages may be runnable now, and a flusher that was refused
        // the token above has to re-check.
        _dl_cv.notify_all();
    }
}

void VkDStorageStream::_wait_download_stage_gpu(DownloadStage const &stage) noexcept {
    // Readiness observations of the publication worker: one poll per waited stage, plus
    // a spin/block classification from the observation itself (the marker load is the
    // non-blocking proof, `_completed_value`/the ring event the fence proof).  Strictly
    // diagnostics - the wait below stays exactly as it was.
    switch (stage.gpu) {
        case DownloadGpu::DirectTimeline:
            _counters.poll_operations.fetch_add(1u, std::memory_order_relaxed);
            if (stage.gpu_marker == 0u ||
                (_marker_ptr != nullptr &&
                 _marker_ptr->load(std::memory_order_acquire) != stage.gpu_marker)) {
                if (_completed_value.load(std::memory_order_acquire) < stage.gpu_fence) {
                    _counters.spin_operations.fetch_add(1u, std::memory_order_relaxed);
                    _counters.block_operations.fetch_add(1u, std::memory_order_relaxed);
                }
            }
            // Only this stream's own timeline value: the marker (when the submission
            // carried one) proves the copies landed, and the semaphore wait is the
            // fallback.  Never a device-wide wait.
            _wait_marker_or_timeline(stage.gpu_fence, stage.gpu_marker);
            break;
        case DownloadGpu::CopyStreamEvent:
            if (_ring_event == nullptr) { break; }
            _counters.poll_operations.fetch_add(1u, std::memory_order_relaxed);
            if (stage.gpu_fence != 0u && !_ring_event->gpu_completed(stage.gpu_fence)) {
                _counters.block_operations.fetch_add(1u, std::memory_order_relaxed);
                VkSemaphore semaphore = _ring_event->semaphore();
                uint64_t value = stage.gpu_fence;
                VkSemaphoreWaitInfo wait_info{};
                wait_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
                wait_info.semaphoreCount = 1u;
                wait_info.pSemaphores = &semaphore;
                wait_info.pValues = &value;
                VK_CHECK_RESULT(vkWaitSemaphores(
                    _device->logic_device(), &wait_info,
                    std::numeric_limits<uint64_t>::max()));
            }
            break;
        case DownloadGpu::None:
        case DownloadGpu::Pending:
        case DownloadGpu::Submitting:
        default:
            break;
    }
}

void VkDStorageStream::_bump_peak(std::atomic<uint64_t> &peak, uint64_t value) noexcept {
    auto current = peak.load(std::memory_order_relaxed);
    while (value > current &&
           !peak.compare_exchange_weak(current, value, std::memory_order_relaxed,
                                       std::memory_order_relaxed)) {
        // `current` was refreshed by the failed exchange; retry until the peak holds
        // at least `value`.
    }
}

void VkDStorageStream::_inject_download_delay(DownloadDelayPoint point) noexcept {
    if (_dl_delay_us == 0u ||
        (_dl_delay_mask & static_cast<uint32_t>(point)) == 0u) {
        return;
    }
    // Runs only on the publication worker, at a real file write / metadata / flush
    // point (never on the submitter or the coordinator, and never in the harness).  The
    // counters below are what turns the sleep into evidence: a delay that did not fire
    // would be indistinguishable from a harness sleep, which the plan forbids.
    auto const begin = vk_dstorage_detail::steady_us();
    std::this_thread::sleep_for(std::chrono::microseconds{_dl_delay_us});
    auto const elapsed = vk_dstorage_detail::steady_us() - begin;
    _counters.delay_injections.fetch_add(1u, std::memory_order_relaxed);
    _counters.injected_delay_microseconds.fetch_add(elapsed, std::memory_order_relaxed);
}

void VkDStorageStream::_trace_marker(luisa::string_view tag) noexcept {
    if (_device == nullptr) { return; }
    // Reuses the backend's single Vulkan tracer instead of inventing a second one: a
    // device created without `LUISA_VK_GPU_TIMELINE_PATH` owns no tracer and this is a
    // no-op.  These are host markers around real stage transitions - ordered evidence,
    // never a GPU timestamp and never proof of GPU/host overlap by themselves.
    if (auto *timeline = _device->gpu_timeline(); timeline != nullptr) {
        timeline->add_marker(tag);
    }
}

void VkDStorageStream::CounterSet::snapshot(DStorageStreamCounters &out) const noexcept {
    // Every field is one relaxed load: individually monotonic, deliberately not one
    // atomic instant (the by-value query contract allows exactly that).
    auto const load = [](std::atomic<uint64_t> const &field) noexcept {
        return field.load(std::memory_order_relaxed);
    };
    out.commands = load(commands);
    out.descriptors = load(descriptors);
    out.coalesced_copies = load(coalesced_copies);
    out.copy_submissions = load(copy_submissions);
    out.io_submissions = load(io_submissions);
    out.io_writes = load(io_writes);
    out.command_buffers = load(command_buffers);
    out.fences = load(fences);
    out.events = load(events);
    out.callbacks = load(callbacks);
    out.slot_acquires = load(slot_acquires);
    out.slot_waits = load(slot_waits);
    out.slot_wait_microseconds = load(slot_wait_microseconds);
    out.slot_reuses = load(slot_reuses);
    out.gpu_ready_requests = load(gpu_ready_requests);
    out.gpu_ready_bytes = load(gpu_ready_bytes);
    out.host_retired_requests = load(host_retired_requests);
    out.host_retired_bytes = load(host_retired_bytes);
    out.allocation_operations = load(allocation_operations);
    out.registration_operations = load(registration_operations);
    out.staged_fallbacks = load(staged_fallbacks);
    out.direct_io_failures = load(direct_io_failures);
    out.d2h_copies = load(d2h_copies);
    out.d2h_bytes = load(d2h_bytes);
    out.host_memcpy_bytes = load(host_memcpy_bytes);
    out.repitch_bytes = load(repitch_bytes);
    out.zero_fill_bytes = load(zero_fill_bytes);
    out.bytes_read = load(bytes_read);
    out.bytes_written = load(bytes_written);
    out.short_writes = load(short_writes);
    out.texture_staging_allocations = load(texture_staging_allocations);
    out.sparse_tile_copies = load(sparse_tile_copies);
    out.metadata_operations = load(metadata_operations);
    out.preallocation_operations = load(preallocation_operations);
    out.append_reservations = load(append_reservations);
    out.commit_stalls = load(commit_stalls);
    out.flush_operations = load(flush_operations);
    out.flush_microseconds = load(flush_microseconds);
    out.delay_injections = load(delay_injections);
    out.injected_delay_microseconds = load(injected_delay_microseconds);
    out.peak_readback_bytes = load(peak_readback_bytes);
    out.peak_pinned_bytes = load(peak_pinned_bytes);
    out.peak_device_staging_bytes = load(peak_device_staging_bytes);
    out.peak_operation_depth = load(peak_operation_depth);
    out.peak_worker_queue_depth = load(peak_worker_queue_depth);
    out.lock_wait_microseconds = load(lock_wait_microseconds);
    out.lock_hold_microseconds = load(lock_hold_microseconds);
    out.poll_operations = load(poll_operations);
    out.spin_operations = load(spin_operations);
    out.block_operations = load(block_operations);
}

void VkDStorageStream::snapshot_counters(DStorageStreamCounters &out) const noexcept {
    out = DStorageStreamCounters{};
    _counters.snapshot(out);
    // Fields that stay 0 here are *structurally* zero for this engine, not unreported
    // and not estimated (and they are exactly the ones `reported_download_counter_mask()`
    // leaves out of `counter_validity_mask`):
    //   * `descriptors` - the download path records raw `vkCmdCopyBuffer` regions and
    //     dispatches backend copy commands; it binds no descriptor set at all.
    //   * `bytes_read` - a download stream writes files, it never reads one.
    //   * `registration_operations`, `direct_io_failures` - Vulkan has no native file
    //     registration and this engine never opens a direct-I/O (unbuffered) handle.
    //   * `texture_staging_allocations`, `peak_device_staging_bytes` - a texture chunk
    //     is read back through the host-visible ring; no device-linear staging pool is
    //     allocated (the peak is *stored* as 0, i.e. a hard zero, not a measurement).
    //   * `commit_stalls` - growth metadata and the commit run on the single
    //     publication worker in reservation order, so there is no separate commit
    //     queue that could stall; the ring/credit waits are `slot_waits` instead.
    //   * `fences`, `command_buffers`, `coalesced_copies` are moved by the *direct*
    //     transfer-queue submission only.  On a stream that runs the internal
    //     COPY-stream route they stay structurally zero, which is why the query-time
    //     mask drops exactly those three bits for that stream.
    //
    // Two fields are *measured* but mean something weaker than their name suggests:
    //   * `staged_fallbacks` counts the host stages that took a readback slot.  On
    //     Vulkan every file/host/raw destination is staged (there is no native
    //     download path at all), so this is structurally nonzero for a normal run and
    //     must be read as "staged stages", never as "a native path was downgraded".
    //     It counts a stage once, at publication, whatever its outcome - that is what
    //     makes it comparable with `host_retired_*`.
    //   * `gpu_ready_*` is stamped by the single publication worker right after it
    //     *observed* a stage's GPU fence, in publication order.  It is therefore a
    //     lower bound of GPU progress that shares the worker's order: it does not
    //     advance while the worker is blocked in a host stage, so it cannot by itself
    //     prove that later D2H copies continued during an injected slow write.
}

void VkDStorageStream::_drain_download_submissions_locked(
    std::unique_lock<std::mutex> &lk) noexcept {
    // ---- callers that must never wait ---------------------------------------
    // `tls_download_publisher`: the publication worker is the only thread that can
    // publish the stages a serial-schedule encoder waits for, so waiting here would
    // deadlock (`_dl_submitting` is deliberately held across that wait).  A stage it
    // leaves `Pending` is not stranded: the flusher that owns - or next takes - the
    // token rescans `_download_pending` before it releases it.
    if (tls_download_publisher) { return; }
    for (;;) {
        if (_dl_submitting) {
            if (_dl_submit_owner == std::this_thread::get_id()) {
                // *This* thread owns the driver section: a re-entrant drain from user
                // code that runs on the submitting thread (a COPY-stream dispatch
                // callback, a deferred signal).  Waiting would wait for itself; the
                // owner's own `_flush_download_submission` loop submits whatever is
                // left as soon as it re-takes the lock.
                return;
            }
            // Another thread owns the driver section: wait for the token, then submit
            // whatever it left behind.  Returning here would leave a recorded stage
            // unsubmitted, which the publication worker could never publish.
            _dl_cv.wait(lk);
            continue;
        }
        _flush_download_submission(lk);
        if (!_dl_submitting && !_has_unsubmitted_stage_locked()) { return; }
    }
}

bool VkDStorageStream::_download_pieces_granularity_legal(
    Texture *texture, size_t begin, size_t end) const noexcept {
    if (begin >= end) { return true; }
    if (texture == nullptr) { return false; }
    if (!_image_copy_granularity_proven) {
        // The selected COPY family could not be resolved, so *no* image copy can be
        // proven legal: reject instead of assuming a 1x1x1 granularity.
        return false;
    }
    for (auto p = begin; p < end; p++) {
        auto const &piece = _download_pieces[p];
        auto const block = dstorage_texture_block_size(piece.storage);
        if (!dstorage_image_transfer_granularity_is_legal(
                _image_transfer_granularity, uint3{block.x, block.y, 1u},
                piece.tex_offset, piece.tex_size, texture->mip_extent(piece.level))) {
            return false;
        }
    }
    return true;
}

bool VkDStorageStream::_download_stage_residency_box(
    DownloadStage const &stage, detail::SparseImageResidencyBox &box) const noexcept {
    if (!stage.sparse || stage.piece_begin >= stage.piece_end ||
        stage.piece_end > _download_pieces.size()) {
        return false;
    }
    uint64_t lo[3]{~uint64_t{0u}, ~uint64_t{0u}, ~uint64_t{0u}};
    uint64_t hi[3]{0u, 0u, 0u};
    for (auto p = stage.piece_begin; p < stage.piece_end; p++) {
        auto const &piece = _download_pieces[p];
        auto const o = std::array<uint64_t, 3u>{piece.tex_offset.x, piece.tex_offset.y,
                                                piece.tex_offset.z};
        auto const e = std::array<uint64_t, 3u>{piece.tex_size.x, piece.tex_size.y,
                                                piece.tex_size.z};
        for (auto axis = 0u; axis < 3u; axis++) {
            lo[axis] = std::min(lo[axis], o[axis]);
            hi[axis] = std::max(hi[axis], o[axis] + e[axis]);
        }
    }
    for (auto axis = 0u; axis < 3u; axis++) {
        if (hi[axis] <= lo[axis]) { return false; }
        box.offset[axis] = lo[axis];
        box.extent[axis] = hi[axis] - lo[axis];
    }
    box.mip_level = stage.piece_begin < stage.piece_end
                        ? _download_pieces[stage.piece_begin].level
                        : 0u;
    return true;
}

void VkDStorageStream::_fail_download_stage(DownloadStage const &stage,
                                            luisa::string_view what) noexcept {
    LUISA_WARNING("Vulkan DirectStorage download stage failed: {}.", what);
    // Failure is *operation*-scoped: the first failing chunk of a request marks the
    // whole request, so every later chunk fails closed instead of publishing (the
    // last chunk of a growing append must never expose the bytes of a request whose
    // middle chunk failed), and the user sees exactly one error per request.
    auto first_failure = true;
    if (stage.operation != nullptr) {
        first_failure = !stage.operation->failed.exchange(true, std::memory_order_acq_rel);
    }
    // Growth is only poisoned when this stage actually owns a growth commitment - for
    // *every* chunk of the request (`growth_owned`/`operation->growth_owned`), not only
    // the first/last one.  A fixed (`FileWriteMode::Fixed`) write, a failed `flush()`
    // or a transient ring/credit failure owns no reservation and must not brick every
    // later append of the handle: that is what `report_growth_failure()` does (it fails
    // *every* pending reservation of the handle and makes the planner reject later
    // growth forever).
    if (first_failure && stage.file != nullptr &&
        (stage.growth_owned ||
         (stage.operation != nullptr && stage.operation->growth_owned))) {
        // Poisoning is idempotent but logs, so it happens on the operation's first
        // failure only.
        stage.file->report_growth_failure();
    }
    if (first_failure) {
        _report_error_locked(DStorageErrorCode::IoError, 0, stage.cancellation_tag,
                             luisa::format("Download stage failed: {}", what));
    }
}

void VkDStorageStream::_execute_download_stage(DownloadStage const &stage) noexcept {
    if (stage.operation != nullptr &&
        stage.operation->failed.load(std::memory_order_acquire)) {
        // An earlier chunk of the same request failed: publish nothing (a partial
        // request must never look like a successful one), and do not write the
        // request's later bytes into the file either - the range beyond the committed
        // watermark would otherwise become addressable by the OS extension alone.
        _fail_download_stage(stage, "an earlier chunk of the same request failed");
        return;
    }
    if (_fault_stage != 0u) {
        auto const executed = _dl_stages_executed.fetch_add(1u, std::memory_order_relaxed) + 1u;
        if (executed == _fault_stage) {
            _fail_download_stage(stage, "injected fault (LUISA_VK_DSTORAGE_FAULT_STAGE)");
            return;
        }
    }
    auto const allocator = _device->allocator().allocator();
    auto *slot = stage.slot != DownloadStage::kNoSlot ? &_download_slots[stage.slot]
                                                     : nullptr;
    auto const slot_bytes = stage.repitch ? stage.repitch_info.slot_offset +
                                                static_cast<size_t>(stage.repitch_info.rows) *
                                                    stage.repitch_info.tight_row
                                          : stage.copy_bytes;
    // `vkInvalidateMappedMemoryRanges` only accepts ranges that are aligned to
    // `VkPhysicalDeviceLimits::nonCoherentAtomSize` - or one range that covers the whole
    // allocation.  Neither the ring range (a multiple of 4 bytes) nor a native
    // destination offset (also only 4-byte aligned) is guaranteed to be atom aligned, so
    // the range is widened and the result checked instead of ignored: a non-coherent
    // allocation the host never really invalidated would hand stale bytes to the caller.
    auto const invalidation_atom = std::max<size_t>(
        1u, static_cast<size_t>(_device->properties().limits.nonCoherentAtomSize));
    auto invalidate_host_range = [&](VmaAllocation allocation, size_t offset,
                                     size_t bytes) noexcept -> bool {
        if (allocation == VK_NULL_HANDLE || bytes == 0u) { return true; }
        VmaAllocationInfo info{};
        vmaGetAllocationInfo(allocator, allocation, &info);
        auto const total = static_cast<size_t>(info.size);
        if (offset > total || bytes > total - offset) { return false; }
        auto const begin = (offset / invalidation_atom) * invalidation_atom;
        auto const end = std::min(
            vk_dstorage_detail::align_up(offset + bytes, invalidation_atom), total);
        if (begin == 0u && end == total) {
            // Whole-allocation coverage is always legal and needs no alignment.
            return vmaInvalidateAllocation(allocator, allocation, 0u, VK_WHOLE_SIZE) == VK_SUCCESS;
        }
        if (end <= begin) { return false; }
        return vmaInvalidateAllocation(allocator, allocation,
                                       static_cast<VkDeviceSize>(begin),
                                       static_cast<VkDeviceSize>(end - begin)) == VK_SUCCESS;
    };
    auto const *bytes = slot != nullptr ? static_cast<const std::byte *>(slot->mapped)
                                        : nullptr;
    auto const fail = [&](luisa::string_view what) noexcept {
        _fail_download_stage(stage, what);
    };
    // Invalidate the range the GPU wrote before the host reads it.  A coherent
    // allocation needs nothing (the driver already made the write host-visible).
    if (slot != nullptr && !slot->coherent && slot_bytes != 0u &&
        !invalidate_host_range(slot->buffer->allocation(), 0u, slot_bytes)) {
        fail("the readback slot could not be invalidated for the host");
        return;
    }
    // The bytes of a `RawCopy`/`FileWrite` stage that may have to be re-pitched.
    // `_reusable_tight_scratch` is only used on the (rare) repitch path, so a normal
    // download keeps its zero-allocation host stage.
    auto published_bytes = [&](luisa::string_view what) noexcept -> const std::byte * {
        if (!stage.repitch) { return bytes; }
        auto const &info = stage.repitch_info;
        if (bytes == nullptr) { return nullptr; }
        auto const src_bytes = static_cast<size_t>(info.rows) * info.tight_row;
        if (info.slot_offset > slot_bytes || src_bytes > slot_bytes - info.slot_offset ||
            info.window_bytes > std::numeric_limits<size_t>::max() / 2u) [[unlikely]] {
            _fail_download_stage(stage, what);
            return nullptr;
        }
        // The window is published as one contiguous run: zero it (row/slice padding
        // and the slice tail stay zero) and scatter the tight rows into the external
        // row grid.
        _reusable_tight_scratch.resize(info.window_bytes);
        auto *out = _reusable_tight_scratch.data();
        std::memset(out, 0, info.window_bytes);
        for (auto row = uint32_t{0u}; row < info.rows; row++) {
            std::memcpy(out + static_cast<size_t>(row) * info.eff_row,
                        bytes + info.slot_offset + static_cast<size_t>(row) * info.tight_row,
                        info.tight_row);
        }
        // Host-side re-pitch work of this window: the tight rows it scattered and the
        // row/slice padding it zeroed (reported separately from the file's own gap
        // fill, which is `zero_fill_bytes` below).
        _counters.repitch_bytes.fetch_add(src_bytes, std::memory_order_relaxed);
        _counters.zero_fill_bytes.fetch_add(
            info.window_bytes - src_bytes, std::memory_order_relaxed);
        return out;
    };
    switch (stage.kind) {
        case DownloadStageKind::RawCopy: {
            if (stage.raw_dst == nullptr) {
                if (stage.copy_bytes != 0u) { fail("a raw destination disappeared"); }
                return;
            }
            if (stage.copy_bytes != 0u) {
                auto const *source = published_bytes("the readback slot is not mapped");
                if (source == nullptr) {
                    // The bytes live in the slot; without a mapping there is nothing to
                    // publish and silently skipping would corrupt the output.
                    fail("the readback slot is not mapped");
                    return;
                }
                std::memcpy(stage.raw_dst, source, stage.copy_bytes);
                _counters.host_memcpy_bytes.fetch_add(stage.copy_bytes,
                                                      std::memory_order_relaxed);
            }
            return;
        }
        case DownloadStageKind::FileWrite: {
            auto *file = stage.file;
            if (file == nullptr) {
                fail("a file destination disappeared");
                return;
            }
            // The metadata preparation and the zero-fill gap of a reservation run in
            // the stage that starts the request, i.e. in reservation order and before
            // the first write of the range.
            if (stage.growth_frontier != 0u) {
                // The one preallocation/metadata attempt this engine makes per growing
                // request, at the real OS metadata call - which is also the only place
                // `LUISA_VK_DSTORAGE_DELAY_US=...:metadata` may inject its delay.
                _counters.metadata_operations.fetch_add(1u, std::memory_order_relaxed);
                _counters.preallocation_operations.fetch_add(1u, std::memory_order_relaxed);
                _counters.io_submissions.fetch_add(1u, std::memory_order_relaxed);
                _inject_download_delay(DownloadDelayPoint::DelayMetadata);
                if (!file->prepare_capacity(stage.growth_frontier)) {
                    fail("the growth metadata preparation failed");
                    return;// every failure is terminal for this stage
                }
            }
            if (stage.zero_fill_size != 0u) {
                _counters.io_submissions.fetch_add(1u, std::memory_order_relaxed);
                _inject_download_delay(DownloadDelayPoint::DelayMetadata);
                if (!file->zero_range(stage.zero_fill_offset, stage.zero_fill_size)) {
                    fail("the reserved gap could not be zero-filled");
                    return;
                }
                _counters.zero_fill_bytes.fetch_add(stage.zero_fill_size,
                                                    std::memory_order_relaxed);
            }
            if (stage.copy_bytes != 0u) {
                auto const *source = published_bytes("the readback slot is not mapped");
                if (source == nullptr) {
                    fail("the readback slot is not mapped");
                    return;
                }
                // The real positional write: the delay injection point of the plan
                // (`LUISA_VK_DSTORAGE_DELAY_US=...:write`) and the only place a
                // delayed-I/O trace may sleep.  Both the attempt and the injected
                // duration are counted, so a trace can prove it really fired.
                _counters.io_writes.fetch_add(1u, std::memory_order_relaxed);
                _counters.io_submissions.fetch_add(1u, std::memory_order_relaxed);
                _inject_download_delay(DownloadDelayPoint::DelayWrite);
                if (!file->write(stage.file_offset, stage.copy_bytes, source)) {
                    _counters.short_writes.fetch_add(1u, std::memory_order_relaxed);
                    fail("the positional write failed");
                    return;
                }
                _counters.bytes_written.fetch_add(stage.copy_bytes,
                                                  std::memory_order_relaxed);
            }
            if (stage.flush) {
                _counters.io_submissions.fetch_add(1u, std::memory_order_relaxed);
                _counters.flush_operations.fetch_add(1u, std::memory_order_relaxed);
                _inject_download_delay(DownloadDelayPoint::DelayFlush);
                auto const flush_begin = vk_dstorage_detail::steady_us();
                auto const flushed = file->flush();
                _counters.flush_microseconds.fetch_add(
                    vk_dstorage_detail::steady_us() - flush_begin,
                    std::memory_order_relaxed);
                if (!flushed) {
                    fail("the requested flush failed");
                    return;
                }
            }
            if (stage.growth_sequence != 0u) {
                // Publish the contiguous completed prefix only; a poisoned handle fails
                // every reservation still waiting for its commit.
                if (file->growth_failed()) {
                    fail("the handle is poisoned for growth");
                    return;
                }
                file->complete_growth(stage.growth_sequence);
            }
            return;
        }
        case DownloadStageKind::NativeDestination: {
            // The bytes went straight into the destination `VkBuffer`; only the
            // non-coherent range has to be made host-visible.  An imported range is
            // always imported into HOST_COHERENT memory (see `try_import`), so this
            // only ever fires for a backend-owned allocation.
            if (stage.native_allocation != VK_NULL_HANDLE && stage.copy_bytes != 0u) {
                VkMemoryPropertyFlags mem_flags = 0u;
                vmaGetAllocationMemoryProperties(allocator, stage.native_allocation, &mem_flags);
                if ((mem_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0u &&
                    !invalidate_host_range(stage.native_allocation, stage.native_offset,
                                           stage.copy_bytes)) {
                    // The bytes are in the destination allocation but the host cannot be
                    // proven to observe them: publishing would hand out stale data.
                    fail("the native host destination could not be invalidated");
                    return;
                }
            }
            if (stage.flush && stage.file != nullptr) {
                _counters.io_submissions.fetch_add(1u, std::memory_order_relaxed);
                _counters.flush_operations.fetch_add(1u, std::memory_order_relaxed);
                _inject_download_delay(DownloadDelayPoint::DelayFlush);
                auto const flush_begin = vk_dstorage_detail::steady_us();
                auto const flushed = stage.file->flush();
                _counters.flush_microseconds.fetch_add(
                    vk_dstorage_detail::steady_us() - flush_begin,
                    std::memory_order_relaxed);
                if (!flushed) {
                    fail("the requested flush failed");
                }
            }
            return;
        }
    }
}

void VkDStorageStream::_trim_download_pieces_locked() noexcept {
    // The encoder records a texture window's pieces *before* it can block for a ring
    // slot (`queue_stage` -> `_acquire_download_slot` -> `_dl_cv.wait`), so "a stage
    // was published" never proves that a piece index is unused.  `_download_pieces_live`
    // is the encoder's own hold on the ranges it has recorded but not yet queued; while
    // it is non-zero nothing is trimmed at all.
    // `_download_pieces_live` is the encoder's own hold on the ranges it has recorded
    // but not yet queued; while it is non-zero nothing is trimmed at all.  The same
    // holds for `_dl_submitting`: the thread that owns the submission section captured
    // absolute `_download_pieces` indices and records its command buffer with `_dl_mtx`
    // released, so compacting the list here would move (or erase) the entries under it.
    // Both holds are temporary, and the next trim after they clear releases the prefix.
    if (_download_pieces_live != 0u || _dl_submitting || _download_pieces.empty()) { return; }
    // Lowest piece index still reachable by a queued stage.  Only texture stages have
    // piece ranges; the others leave `piece_begin` at 0.
    auto lower = _download_pieces.size();
    for (auto i = _download_pending_head; i < _download_pending.size(); i++) {
        auto const &stage = _download_pending[i];
        if (stage.is_texture) { lower = std::min(lower, stage.piece_begin); }
    }
    if (lower == 0u) { return; }
    if (lower >= _download_pieces.size()) {
        // Nothing references the list: a texture request never straddles two
        // dispatch calls (its stages and their pieces are queued together), so this
        // is the common "everything published" case.
        _download_pieces.clear();
        return;
    }
    _download_pieces.erase(_download_pieces.begin(),
                           _download_pieces.begin() +
                               static_cast<std::ptrdiff_t>(lower));
    for (auto i = _download_pending_head; i < _download_pending.size(); i++) {
        auto &stage = _download_pending[i];
        if (!stage.is_texture) { continue; }
        stage.piece_begin -= lower;
        stage.piece_end -= lower;
    }
}

void VkDStorageStream::_publish_download_stage_locked(DownloadStage const &stage) noexcept {
    if (stage.slot != DownloadStage::kNoSlot) {
        auto &slot = _download_slots[stage.slot];
        if (slot.host_pending) {
            slot.host_pending = false;
            _download_free_credits.fetch_add(1u, std::memory_order_relaxed);
        }
    }
    // The references the stage took at encode time go back *here*, not through
    // `_retired_sources`: publication only ever runs after this stage's GPU fence was
    // observed (`_wait_download_stage_gpu`), i.e. the copy really finished with the
    // file / pinned range, and the download engine's fence values are not comparable
    // with `_poll_completed_timeline()` (they belong to `_timeline_sem` or to the COPY
    // stream's `_ring_event`, depending on the engine - and the COPY fallback has no
    // `_timeline_sem` at all, which used to leak every retained range forever).
    if (stage.retained_file != nullptr) { stage.retained_file->release(); }
    if (stage.retained_pinned != nullptr) { stage.retained_pinned->release(); }
    // The backlog retires at the *final* publication of the request, so a caller that
    // observes `pending_requests == 0` also observes the published bytes.
    if (stage.retire_requests != 0u) {
        _pending_requests.fetch_sub(stage.retire_requests, std::memory_order_relaxed);
        if (_download_queue_capacity != 0u) { ++_download_request_credits; }
    }
    if (stage.retire_bytes != 0u) {
        _pending_bytes.fetch_sub(stage.retire_bytes, std::memory_order_relaxed);
    }
    // ---- diagnostics ------------------------------------------------------
    // The monotonic host-side counterpart of `gpu_ready_*`: the last chunk of a
    // request retires exactly once, here, and only after its bytes really published
    // (or were accounted as failed through the same publication path).
    if (stage.retire_requests != 0u) {
        _counters.host_retired_requests.fetch_add(stage.retire_requests,
                                                  std::memory_order_relaxed);
        _counters.host_retired_bytes.fetch_add(stage.retire_bytes,
                                               std::memory_order_relaxed);
    }
    // A stage that had to take a readback slot is a *staged* stage.  On Vulkan that is
    // every stage (there is no native download path to fall back from), so this counter
    // is structurally nonzero and must be read as "staged stages", not as "a zero-copy
    // destination was downgraded"; `snapshot_counters()` says the same where it is
    // exported.  Exactly one increment per published stage, whatever its outcome.
    if (stage.slot != DownloadStage::kNoSlot) {
        _counters.staged_fallbacks.fetch_add(1u, std::memory_order_relaxed);
    }
    if (stage.native_buffer != VK_NULL_HANDLE && stage.copy_bytes != 0u) {
        auto const remaining = _inflight_native_bytes.fetch_sub(
            stage.copy_bytes, std::memory_order_relaxed);
        (void)remaining;
    }
    if (_tracing()) {
        _trace_marker(luisa::format("dstorage.dl.published kind={} bytes={} failed={} "
                                    "gpu={}",
                                    static_cast<uint32_t>(stage.kind), stage.copy_bytes,
                                    stage.failed, static_cast<uint32_t>(stage.gpu)));
    }
    ++_download_pending_head;
    ++_download_stages_published;
    if (_download_pending_head >= _download_pending.size()) {
        _download_pending.clear();
        _download_pending_head = 0u;
    }
    // The piece list is *not* cleared here: the encoder may have recorded (or be
    // blocked on a ring slot while holding) a range it has not queued yet, so a
    // published stage cannot prove anything about it.  `_trim_download_pieces_locked`
    // releases exactly the unreachable prefix, and only when no such range is live.
    _trim_download_pieces_locked();
    _reap_retired_sources_locked();
    _dl_cv.notify_all();
}

void VkDStorageStream::_run_download_publish_ops_locked(
    std::unique_lock<std::mutex> &lk) noexcept {
    while (!_download_publish_ops.empty() &&
           _download_publish_ops.front().after_stages <= _download_stages_published) {
        auto op = std::move(_download_publish_ops.front());
        _download_publish_ops.erase(_download_publish_ops.begin());
        // The op is *running* from here on: a concurrent `synchronize()` must not
        // observe "queue empty" and return while the callback has not finished.
        ++_download_ops_running;
        lk.unlock();
        for (auto &callback : op.callbacks) {
            if (callback) {
                // One invocation of one user callback / deferred completion action.
                _counters.callbacks.fetch_add(1u, std::memory_order_relaxed);
                callback();
            }
        }
        if (op.event_token != nullptr) {
            // A public event is a *final* completion proof: it is signalled on the
            // internal COPY stream (same `VkQueue`), i.e. strictly after everything
            // this stream submitted, and only now that the host stage published.
            //
            // The caller may have destroyed its event wrapper while this op was
            // queued, so the pointer is resolved through the event's wait token and
            // the signal happens under `token->mtx`: `~Event` clears `token->evt`
            // under that same lock before it destroys the timeline semaphore, so this
            // either signals a live event or observes `nullptr` and skips - never a
            // use-after-free and never a destroyed semaphore.
            if (auto *stream = _copy_stream) {
                std::lock_guard token_lock{op.event_token->mtx};
                if (auto *event = op.event_token->evt) {
                    _copy_stream_dirty.store(true, std::memory_order_release);
                    _counters.events.fetch_add(1u, std::memory_order_relaxed);
                    stream->signal(event, op.event_fence);
                }
            }
        }
        _deliver_pending_errors();
        lk.lock();
        --_download_ops_running;
        _dl_cv.notify_all();
    }
}

void VkDStorageStream::_run_download_worker() noexcept {
    tls_download_publisher = true;
    std::unique_lock lk{_dl_mtx};
    for (;;) {
        if (_dl_stop && _download_pending_head >= _download_pending.size()) {
            // Nothing left to publish: the destructor drained the queue.
            break;
        }
        if (_download_pending_head < _download_pending.size() &&
            _stage_ready_locked(_download_pending[_download_pending_head])) {
            // Publication order is submission order: only the oldest stage may
            // publish, so a later reservation can never expose EOF past an unfinished
            // predecessor.
            auto stage = _download_pending[_download_pending_head];
            lk.unlock();
            if (stage.failed) {
                // The engine could not even submit this stage (no usable COPY stream)
                // and already recorded that error exactly once.  Only the terminal
                // growth state is left: a stage that owns a growth commitment - any
                // chunk of a growing request - must not leave its receipt `Reserved`
                // forever.
                auto const first_failure =
                    stage.operation == nullptr ||
                    !stage.operation->failed.exchange(true, std::memory_order_acq_rel);
                if (first_failure && stage.file != nullptr &&
                    (stage.growth_owned ||
                     (stage.operation != nullptr && stage.operation->growth_owned))) {
                    stage.file->report_growth_failure();
                }
            } else {
                _wait_download_stage_gpu(stage);
                // GPU readiness of a whole request is the retirement of its *last*
                // chunk's copy (`retire_requests`/`retire_bytes` travel with exactly
                // that stage).  These two counters are therefore a *lower bound*
                // stamped in publication order on this single strictly-ordered worker,
                // not an independent GPU progress gauge: while the worker is blocked in
                // a host stage (a delayed file write, for instance) they stay flat even
                // though the GPU has already retired later slots.  They must never be
                // used on their own to sign off "later independent D2H continued during
                // an injected write delay" - that gate needs progress observed off this
                // worker, which this engine does not have (see `snapshot_counters`).
                if (stage.retire_requests != 0u) {
                    _counters.gpu_ready_requests.fetch_add(stage.retire_requests,
                                                           std::memory_order_relaxed);
                    _counters.gpu_ready_bytes.fetch_add(stage.retire_bytes,
                                                        std::memory_order_relaxed);
                }
                if (_tracing()) {
                    _trace_marker(luisa::format("dstorage.dl.gpu_ready kind={} bytes={} "
                                                "requests={}",
                                                static_cast<uint32_t>(stage.kind),
                                                stage.copy_bytes,
                                                stage.retire_requests));
                }
                // Sparse residency leases are released independently by the COPY stream's
                // GPU-completion callback; no registry lease needs `_dl_mtx` to drain.
                _execute_download_stage(stage);
            }
            // Worker-side failures must reach the installed handler: a batch without a
            // callback or a deferred event has no other `_deliver_pending_errors()`
            // call, so without this the user callback never fires and the record list
            // grows without bound on repeated failures.
            _deliver_pending_errors();
            lk.lock();
            _publish_download_stage_locked(stage);
            continue;
        }
        if (!_download_publish_ops.empty() &&
            _download_publish_ops.front().after_stages <= _download_stages_published) {
            _run_download_publish_ops_locked(lk);
            continue;
        }
        _dl_cv.wait(lk);
    }
    // Any op whose watermark was reached while the queue emptied.
    if (!_download_publish_ops.empty()) {
        _run_download_publish_ops_locked(lk);
    }
    tls_download_publisher = false;
}

void VkDStorageStream::_synchronize_download() noexcept {
    std::unique_lock lk{_dl_mtx};
    // ---- re-entrancy is decided *before* anything is submitted or waited for -----
    // The publication worker runs user callbacks and the installed error handler
    // (`_run_download_publish_ops_locked`, `_deliver_pending_errors`), so
    // `synchronize()`/`drain_timeline()` from there is a documented entry point.  That
    // thread must never submit (a second engine owner would break the single-submission
    // invariant) and must never wait for `_dl_submitting`: the token is deliberately
    // held across the serial schedule's wait, which only this very worker can resolve.
    //
    // The same holds for the thread that *owns* the submission section: waiting for the
    // publication queue from there would be waiting for its own submission to publish.
    auto const owner_here =
        _dl_submitting && _dl_submit_owner == std::this_thread::get_id();
    if (tls_download_publisher || owner_here) {
        // Only the *GPU* engines are drained here.  The publication accounting must not
        // be touched at all: stages are still queued and their later `fetch_sub` would
        // underflow the backlog counters if they were zeroed here.
        //
        // The direct timeline bound is the last value whose `vkQueueSubmit` already
        // returned (`_last_submitted_timeline`), never `_timeline_value`: the latter may
        // be a value the encoder reserved but has not submitted yet, i.e. waiting for it
        // would wait for work this worker's caller has not issued and (in the serial
        // schedule) cannot issue before this callback returns.
        auto const direct_timeline = _direct_mode && _timeline_sem != VK_NULL_HANDLE;
        auto const submitted_timeline = _last_submitted_timeline.load(std::memory_order_acquire);
        auto const copy_dirty = _copy_stream_dirty.exchange(false, std::memory_order_acq_rel);
        auto const copy_handle = _copy_stream_handle;
        // The wait bookkeeping belongs to the encoder while a submission section is
        // open: `_begin_direct_submission_locked` is about to hand `_pending_waits` to
        // its own submission, and clearing `_wait_chain_fence` would let a *later*
        // submission overtake an external wait that is still in flight.  So the host
        // fallback only applies when no section is open; otherwise the waits stay where
        // they are and the encoder carries them itself.
        auto waits = luisa::vector<EventWaitEntry>{};
        if (!_dl_submitting) {
            waits = std::move(_pending_waits);
            _pending_waits.clear();
            _wait_chain_fence = 0u;
            _active_ext_waits.clear();
        }
        lk.unlock();
        for (auto const &w : waits) {
            if (!w.token) { continue; }
            std::lock_guard token_lock{w.token->mtx};
            if (w.token->evt == nullptr || w.token->evt->gpu_completed(w.value)) { continue; }
            w.token->evt->_host_wait(w.value);
        }
        if (direct_timeline) {
            // `synchronize()` semantics, so no bounded spin: the value may be a whole
            // ring revolution behind.
            _wait_timeline_sem(submitted_timeline, /*allow_spin=*/false);
        }
        if (copy_dirty && copy_handle != 0u) {
            _device->synchronize_stream(copy_handle);
        }
        return;
    }
    _drain_download_submissions_locked(lk);
    // Wait until every queued stage published *and* every deferred completion action
    // ran.
    while (_download_pending_head < _download_pending.size() ||
           !_download_publish_ops.empty() || _download_ops_running != 0u) {
        _dl_cv.wait(lk);
        _drain_download_submissions_locked(lk);
    }
    // Waits with no following submission are satisfied on the host, exactly like
    // `Stream::sync()` does for its dangling waits.
    auto waits = std::move(_pending_waits);
    _pending_waits.clear();
    _wait_chain_fence = 0u;
    _active_ext_waits.clear();
    auto const direct_timeline = _direct_mode && _timeline_sem != VK_NULL_HANDLE;
    auto const timeline_value = _timeline_value;
    auto const copy_dirty = _copy_stream_dirty.exchange(false, std::memory_order_acq_rel);
    auto const copy_handle = _copy_stream_handle;
    lk.unlock();
    for (auto const &w : waits) {
        if (!w.token) { continue; }
        std::lock_guard token_lock{w.token->mtx};
        if (w.token->evt == nullptr || w.token->evt->gpu_completed(w.value)) { continue; }
        w.token->evt->_host_wait(w.value);
    }
    if (direct_timeline) {
        _wait_timeline_sem(timeline_value);
    }
    if (copy_dirty && copy_handle != 0u) {
        _device->synchronize_stream(copy_handle);
    }
    lk.lock();
    // Everything this stream submitted has completed and every host stage published,
    // so every retained source can go (this is also what makes closing a file *and
    // then* deleting it from disk safe on Windows).
    _release_all_retired_sources();
    if (auto cancel_lock = std::unique_lock{_cancel_mtx}; true) {
        _cancel_rules.clear();
    }
}

// ---- destination state and encode -----------------------------------------

namespace {
/// Resolve the frontend/validation state of a write destination.  A file destination
/// is read from the shared `DStorageFileControl` the command carries (the frontend is
/// authoritative); a host range from its recorded usage/size; a raw pointer has no
/// recorded state, which is what `known == false` reports.
[[nodiscard]] luisa::compute::DStorageWriteDestinationState download_destination_state(
    luisa::compute::DStorageWriteCommand::Destination const &destination,
    luisa::compute::DStorageWriteCommand::Source const &) noexcept {
    using namespace luisa::compute;
    DStorageWriteDestinationState state{};
    if (auto file = luisa::get_if<DStorageWriteCommand::FileDestination>(&destination)) {
        if (file->control != nullptr) {
            state.known = true;
            state.handle = file->control->handle();
            state.access = file->control->access();
            state.committed_size_bytes = file->control->committed_size();
            state.reserved_size_bytes = file->control->reserved_size();
            state.growth_failed = file->control->growth_failed();
        }
        return state;
    }
    if (auto append = luisa::get_if<DStorageWriteCommand::AppendFileDestination>(&destination)) {
        if (append->control != nullptr) {
            state.known = true;
            state.handle = append->control->handle();
            state.access = append->control->access();
            state.committed_size_bytes = append->control->committed_size();
            state.reserved_size_bytes = append->control->reserved_size();
            state.growth_failed = append->control->growth_failed();
        }
        return state;
    }
    if (auto memory = luisa::get_if<DStorageWriteCommand::MemoryDestination>(&destination)) {
        auto const *pinned = reinterpret_cast<VkDStoragePinnedMemory const *>(memory->handle);
        if (pinned != nullptr) {
            state.known = true;
            state.handle = memory->handle;
            state.access = dstorage_host_memory_access(pinned->usage());
            state.committed_size_bytes = pinned->size_bytes();
            state.reserved_size_bytes = pinned->size_bytes();
        }
        return state;
    }
    return state;
}
}// namespace

namespace {

/// One mip level (or sub-region) of a texture write source, expressed in the
/// request's *external* byte layout (see `dstorage_texture_source_size`).
struct DownloadTextureRun {
    uint32_t level{0u};
    PixelStorage storage{PixelStorage::BYTE1};
    /// First byte of this run in the request's external layout.
    size_t external_offset{0u};
    size_t external_bytes{0u};
    size_t eff_row{0u};
    size_t tight_row{0u};
    size_t eff_slice{0u};
    /// Native (block) rows of the region and its slice count.
    uint32_t rows{0u};
    uint32_t depth{0u};
    /// Requested region offset/extent in texels.
    uint32_t tex_offset[3]{0u, 0u, 0u};
    uint32_t tex_size[3]{0u, 0u, 0u};
    /// Bytes and texels of one copy unit: a whole block for a compressed
    /// format, one texel otherwise.
    uint32_t unit_bytes{1u};
    uint32_t unit_texels{1u};
    /// Texel height of one "row" (1, or `block.y` for a compressed format).
    uint32_t row_texels{1u};
};

/// Append the runs of one mip level (or region) of a texture to `out`.
///
/// A run is only *rejected* here when its external layout is self-contradictory.  A
/// layout whose row/slice pitch is not a 4-byte multiple is **not** rejected: the
/// caller marks such a request `re-pitch` (`download_runs_need_repitch`) and serves it
/// with one tight GPU copy plus one host re-pitch, which is exactly what the shared
/// planner contract promises for a non-expressible `DStorageTextureLayout::Custom`
/// layout (`dstorage_write_plan.h`).
[[nodiscard]] inline bool append_texture_level_runs(
    luisa::vector<DownloadTextureRun> &out, PixelStorage storage, uint32_t level,
    uint3 region_offset, uint3 region_size, size_t external_base,
    DStorageTextureLayout layout, uint32_t row_pitch,
    uint32_t slice_pitch) noexcept {
    if (region_size.x == 0u || region_size.y == 0u || region_size.z == 0u) { return false; }
    auto const block = dstorage_texture_block_size(storage);
    auto const tight_row = dstorage_texture_tight_row_pitch(storage, region_size.x);
    auto const rows = dstorage_texture_row_count(storage, region_size.y);
    auto const eff_row = dstorage_texture_effective_row_pitch(
        storage, region_size.x, layout, row_pitch);
    auto const eff_slice = dstorage_texture_effective_slice_pitch(
        storage, region_size.xy(), layout, row_pitch, slice_pitch);
    if (tight_row == 0u || eff_row == 0u || eff_slice == 0u) { return false; }
    // The external layout has to be able to hold the tight rows it describes.
    if (eff_row < tight_row || eff_slice < eff_row * rows) { return false; }
    DownloadTextureRun run{};
    run.level = level;
    run.storage = storage;
    run.external_offset = external_base;
    run.external_bytes = eff_slice * static_cast<size_t>(region_size.z);
    run.eff_row = eff_row;
    run.tight_row = tight_row;
    run.eff_slice = eff_slice;
    run.rows = static_cast<uint32_t>(rows);
    run.depth = region_size.z;
    run.tex_offset[0] = region_offset.x;
    run.tex_offset[1] = region_offset.y;
    run.tex_offset[2] = region_offset.z;
    run.tex_size[0] = region_size.x;
    run.tex_size[1] = region_size.y;
    run.tex_size[2] = region_size.z;
    run.unit_bytes = static_cast<uint32_t>(pixel_storage_size(storage, uint3{1u, 1u, 1u}));
    run.unit_texels = block.x;
    run.row_texels = block.y;
    out.emplace_back(run);
    return true;
}

/// True when at least one run's external row/slice start is not a 4-byte multiple,
/// i.e. when `VkBufferImageCopy2::bufferOffset` cannot describe the row grid.  Such a
/// request is served by a tight GPU copy plus one host re-pitch instead of being
/// rejected (the planner contract, `dstorage_write_plan.h`: a non-expressible custom
/// layout is "a tight GPU copy plus one host re-pitch").
[[nodiscard]] inline bool download_runs_need_repitch(
    luisa::span<const DownloadTextureRun> runs) noexcept {
    for (auto const &run : runs) {
        if (run.eff_row % 4u != 0u || run.eff_slice % 4u != 0u) { return true; }
    }
    return false;
}

/// End (in external bytes) of the chunk window that starts at `begin`.
///
/// The window is capped by `chunk_capacity` and its end is snapped down to a data
/// row boundary of the run that contains it, unless a single row is larger than the
/// chunk - then the row itself is split on unit (texel / whole block) granularity.
/// The result is always `> begin` and `<= transfer`, so the window walk always makes
/// progress; a position inside a row or slice *gap* is a legal window end (the gap is
/// pure padding, so any split inside it is harmless).
[[nodiscard]] inline size_t texture_chunk_end(
    luisa::span<const DownloadTextureRun> runs, size_t transfer,
    size_t chunk_capacity, size_t begin) noexcept {
    auto const raw_end = begin + std::min(chunk_capacity, transfer - begin);
    if (raw_end >= transfer) { return raw_end; }
    for (auto const &run : runs) {
        if (run.external_offset > raw_end) { break; }
        auto const run_end = run.external_offset + run.external_bytes;
        if (raw_end >= run_end) { continue; }
        auto const rel = raw_end - run.external_offset;
        auto const slice = rel / run.eff_slice;
        auto const within = rel - slice * run.eff_slice;
        if (within >= static_cast<size_t>(run.rows) * run.eff_row) {
            // The window ends inside the slice tail gap of this run: any split is
            // legal there, so the requested end is kept.
            return raw_end;
        }
        auto const row = within / run.eff_row;
        auto const row_start = run.external_offset + slice * run.eff_slice + row * run.eff_row;
        if (row_start > begin) { return row_start; }
        if (row_start < begin) {
            // `begin` is inside this row already (a caller-supplied split point):
            // keep the requested end instead of walking backwards.
            return raw_end;
        }
        // The window is exactly one row and the row is larger than the chunk: split
        // the row itself on unit granularity (a compressed unit is one whole block).
        auto const room = std::min(chunk_capacity, run.tight_row);
        auto const unit = std::max<size_t>(run.unit_bytes, 4u);
        auto const length = room - room % unit;
        return length == 0u ? begin : begin + length;
    }
    return raw_end;
}

/// Append every image->buffer region of `run` that falls inside the window
/// `[window_begin, window_end)` of the external layout, offset by `window_begin`.
///
/// A window that covers only padding (a slice gap of a `Custom` layout, for example)
/// emits **no** region and returns true: those bytes are zero-filled by the caller,
/// and emitting a copy for them would either read the next slice into the wrong slot
/// offset or underflow `rows - row`.
[[nodiscard]] inline bool emit_texture_run_pieces(
    DownloadTextureRun const &run, size_t window_begin, size_t window_end,
    luisa::vector<VkDStorageStream::DownloadPiece> &out) noexcept {
    auto const run_end = run.external_offset + run.external_bytes;
    auto const begin = std::max(window_begin, run.external_offset);
    auto const end = std::min(window_end, run_end);
    if (begin >= end) { return true; }
    auto const rel = begin - run.external_offset;
    auto slice = rel / run.eff_slice;
    auto within = rel - slice * run.eff_slice;
    auto row = within / run.eff_row;
    auto x = within - row * run.eff_row;
    // The slot offset of a piece is its position in the *external* layout minus the
    // window start: a padded row pitch means the pieces are NOT contiguous, so the
    // offset is recomputed from `(slice, row, x)` instead of accumulated.
    auto position = [&run](size_t row_index, size_t slice_index,
                           size_t x_bytes) noexcept {
        return run.external_offset + slice_index * run.eff_slice +
               row_index * run.eff_row + x_bytes;
    };
    auto emit = [&](uint32_t texel_x, uint32_t row_index, uint32_t slice_index,
                    uint32_t texels, uint32_t rows_here,
                    size_t slot_offset) noexcept -> bool {
        if (slot_offset % 4u != 0u) { return false; }
        VkDStorageStream::DownloadPiece piece{};
        piece.level = run.level;
        piece.storage = run.storage;
        auto const texel_y = static_cast<size_t>(row_index) * run.row_texels;
        if (texel_y > run.tex_size[1]) { return false; }
        // As with x, a compressed block row occupies a full external row even
        // when the mip's bottom edge clips its texel extent.  Clamp the Vulkan
        // image extent to the requested region rather than rounding past it.
        auto const texel_rows = std::min<size_t>(
            static_cast<size_t>(rows_here) * run.row_texels,
            static_cast<size_t>(run.tex_size[1]) - texel_y);
        if (texel_rows == 0u || texel_y > std::numeric_limits<uint32_t>::max() ||
            texel_rows > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        piece.tex_offset = uint3{run.tex_offset[0] + texel_x,
                                 run.tex_offset[1] + static_cast<uint32_t>(texel_y),
                                 run.tex_offset[2] + slice_index};
        piece.tex_size = uint3{texels, static_cast<uint32_t>(texel_rows), 1u};
        piece.slot_offset = slot_offset;
        out.emplace_back(piece);
        return true;
    };
    // Move the cursor forward to the next byte that really belongs to a row: a window
    // can start in the row gap (`eff_row > tight_row`) or in the slice tail gap
    // (`eff_slice > rows * eff_row`) of a `Custom` layout.
    auto advance_to_data = [&]() noexcept {
        for (;;) {
            if (slice >= run.depth) { return false; }
            if (row >= run.rows) {
                ++slice;
                row = 0u;
                x = 0u;
                continue;
            }
            if (x >= run.tight_row) {
                ++row;
                x = 0u;
                continue;
            }
            return true;
        }
    };
    for (;;) {
        if (!advance_to_data()) { break; }
        auto const pos = position(row, slice, x);
        if (pos >= end || pos >= run_end) { break; }
        // Whole *tight* rows are one region; a padded layout needs one region per row
        // so the gaps between the rows stay untouched (and are zeroed by the caller).
        if (x == 0u && run.eff_row == run.tight_row) {
            auto const rows_left = std::min<size_t>(
                run.rows - row, (end - pos) / run.tight_row);
            if (rows_left != 0u) {
                if (!emit(0u, static_cast<uint32_t>(row), static_cast<uint32_t>(slice),
                          run.tex_size[0], static_cast<uint32_t>(rows_left),
                          pos - window_begin)) {
                    return false;
                }
                row += rows_left;
                if (row == run.rows) {
                    row = 0u;
                    ++slice;
                }
                continue;
            }
        }
        auto const piece_bytes = std::min<size_t>(end - pos, run.tight_row - x);
        if (piece_bytes % run.unit_bytes != 0u || x % run.unit_bytes != 0u) { return false; }
        // `x` and `piece_bytes` are in external bytes.  Vulkan image offsets and
        // extents are texels (whole compressed blocks), so scale *both* by the
        // block's texel width.  The final block of an edge-clipped mip still
        // occupies a full block in the tight layout, but its image extent must
        // stop at the actual mip edge rather than being rounded past it.
        auto const texel_x = x / run.unit_bytes * run.unit_texels;
        if (texel_x > run.tex_size[0]) { return false; }
        auto const texels = std::min<size_t>(
            piece_bytes / run.unit_bytes * run.unit_texels,
            static_cast<size_t>(run.tex_size[0]) - texel_x);
        if (texels == 0u || texel_x > std::numeric_limits<uint32_t>::max() ||
            texels > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        if (!emit(static_cast<uint32_t>(texel_x),
                  static_cast<uint32_t>(row), static_cast<uint32_t>(slice),
                  static_cast<uint32_t>(texels), 1u, pos - window_begin)) {
            return false;
        }
        x += piece_bytes;
        if (x == run.tight_row) {
            x = 0u;
            if (++row == run.rows) {
                row = 0u;
                ++slice;
            }
        }
    }
    return true;
}

/// One window of the re-pitch walk: whole rows of one slice of one run, copied
/// tightly into the slot and expanded by the host stage.
struct DownloadRepitchWindow {
    size_t begin{0u};
    size_t bytes{0u};
    size_t tight_row{0u};
    size_t eff_row{0u};
    /// Rows the GPU copy produces (0 for a pure padding window).
    uint32_t rows{0u};
    uint32_t slice{0u};
    uint32_t row{0u};
    /// Index of the run the window belongs to.
    size_t run{0u};
};

/// Plan the next re-pitch window at or after `begin` (an external byte offset).
///
/// Every byte of the external layout belongs to exactly one window, including the
/// row padding inside a slice and the slice tail padding, so the published output
/// never keeps stale destination bytes.  Returns false when the window cannot be
/// represented (a single external row larger than the readback chunk).
[[nodiscard]] inline bool plan_repitch_window(
    luisa::span<const DownloadTextureRun> runs, size_t transfer,
    size_t chunk_capacity, size_t begin, DownloadRepitchWindow &window) noexcept {
    for (auto i = size_t{0u}; i < runs.size(); i++) {
        auto const &run = runs[i];
        if (begin < run.external_offset ||
            begin >= run.external_offset + run.external_bytes) {
            continue;
        }
        auto const rel = begin - run.external_offset;
        auto const slice = rel / run.eff_slice;
        auto const within = rel - slice * run.eff_slice;
        window.run = i;
        window.slice = static_cast<uint32_t>(slice);
        window.begin = begin;
        window.tight_row = run.tight_row;
        window.eff_row = run.eff_row;
        if (within >= static_cast<size_t>(run.rows) * run.eff_row) {
            // The slice tail padding: publish zeros for as much of it as one chunk
            // holds (it can be arbitrarily large for a `Custom` slice pitch).
            window.rows = 0u;
            window.row = 0u;
            window.bytes = std::min({chunk_capacity, run.eff_slice - within,
                                     transfer - begin});
            return window.bytes != 0u;
        }
        auto const row = within / run.eff_row;
        if (run.eff_row > chunk_capacity) {
            // A single external row does not fit one readback chunk: the tight copy
            // would have to be split across slots, which the re-pitch cannot express.
            return false;
        }
        auto const rows_left = run.rows - row;
        auto const rows_fit = std::max<size_t>(1u, chunk_capacity / run.eff_row);
        auto const rows_here = std::min<size_t>(rows_left, rows_fit);
        auto const natural_end = row + rows_here == run.rows
                                     ? run.eff_slice
                                     : (row + rows_here) * run.eff_row;
        window.row = static_cast<uint32_t>(row);
        window.rows = static_cast<uint32_t>(rows_here);
        window.bytes = std::min({natural_end - within, chunk_capacity, transfer - begin});
        return window.bytes != 0u;
    }
    return false;
}

/// Resolved geometry of one packed sparse-tile download.
///
/// The output is the resource's own tile layout: tile `ordinal` (x fastest, then y,
/// then z) occupies `[ordinal * stride, (ordinal + 1) * stride)`, its tight
/// footprint starts at that offset, and every remaining byte up to the stride is
/// zero.
struct DownloadSparsePlan {
    uint32_t level{0u};
    PixelStorage storage{PixelStorage::BYTE1};
    /// Native tile stride in bytes (`Texture::sparse_block_size()`).
    size_t stride{0u};
    /// Tight byte footprint of one full tile.
    size_t tight_tile{0u};
    uint3 tile_shape{uint3::zero()};
    uint3 tile_offset{uint3::zero()};
    uint3 tile_count{uint3::zero()};
    uint3 mip_extent{uint3::zero()};
    size_t tile_total{0u};

    [[nodiscard]] uint3 texel_origin(size_t ordinal) const noexcept {
        auto const xy = static_cast<size_t>(tile_count.x) * tile_count.y;
        auto const z = ordinal / xy;
        auto const rem = ordinal - z * xy;
        auto const y = rem / tile_count.x;
        auto const x = rem - y * tile_count.x;
        return uint3{(tile_offset.x + static_cast<uint32_t>(x)) * tile_shape.x,
                     (tile_offset.y + static_cast<uint32_t>(y)) * tile_shape.y,
                     (tile_offset.z + static_cast<uint32_t>(z)) * tile_shape.z};
    }
    /// Texel extent of tile `ordinal`, clipped at the mip edge.
    [[nodiscard]] uint3 texel_extent(size_t ordinal) const noexcept {
        auto const origin = texel_origin(ordinal);
        auto axis = [](uint32_t shape, uint32_t offset, uint32_t extent) noexcept {
            auto const remaining = offset < extent ? extent - offset : 0u;
            return shape < remaining ? shape : remaining;
        };
        return uint3{axis(tile_shape.x, origin.x, mip_extent.x),
                     axis(tile_shape.y, origin.y, mip_extent.y),
                     axis(tile_shape.z, origin.z, mip_extent.z)};
    }
};

/// Append the pieces of the sparse tiles `[first, first + count)` of one window.
///
/// Each piece is stored at the tile's *native* tile shape pitch while its
/// `imageExtent` stays clipped at the mip edge, i.e. row `r` of slice `s` of the tile
/// lands at `(s * tile_shape.y + r) * tight_row(tile_shape.x)` bytes inside the
/// tile's `stride` slot.  A consumer that only knows `DStorageSparseTileLayout`
/// (`tile_shape` + `tile_size_bytes`) can therefore decode edge tiles as well as
/// interior ones, and every texel outside the clipped extent stays zero.
[[nodiscard]] inline bool append_sparse_tile_pieces(
    DownloadSparsePlan const &plan, size_t first, size_t count,
    size_t window_begin, size_t window_bytes,
    luisa::vector<VkDStorageStream::DownloadPiece> &out) noexcept {
    for (auto i = size_t{0u}; i < count; i++) {
        auto const ordinal = first + i;
        auto const offset = ordinal * plan.stride;
        if (offset < window_begin || offset - window_begin >= window_bytes) { return false; }
        auto const extent = plan.texel_extent(ordinal);
        if (extent.x == 0u || extent.y == 0u || extent.z == 0u) { return false; }
        VkDStorageStream::DownloadPiece piece{};
        piece.level = plan.level;
        piece.storage = plan.storage;
        piece.tex_offset = plan.texel_origin(ordinal);
        piece.tex_size = extent;
        piece.slot_offset = offset - window_begin;
        piece.buffer_row_pitch = plan.tile_shape.x;
        piece.buffer_image_height = plan.tile_shape.y;
        out.emplace_back(piece);
    }
    return true;
}

/// True when a block-compressed copy extent is legal: `region_size` must be a
/// multiple of the block size on every axis **or** reach the edge of the mip level on
/// that axis (VUID-VkBufferImageCopy2-imageExtent-00207 / -00208).
[[nodiscard]] inline bool dstorage_block_extent_is_legal(
    PixelStorage storage, uint3 region_offset, uint3 region_size,
    uint3 mip_size) noexcept {
    auto const block = dstorage_texture_block_size(storage);
    if (block.x == 1u && block.y == 1u) { return true; }
    if (region_size.x % block.x != 0u &&
        static_cast<size_t>(region_offset.x) + region_size.x != mip_size.x) {
        return false;
    }
    if (region_size.y % block.y != 0u &&
        static_cast<size_t>(region_offset.y) + region_size.y != mip_size.y) {
        return false;
    }
    return true;
}

/// Error classification of a shared-planner rejection: a range/growth problem is an
/// `OutOfRange` request error, everything else is `Unsupported`.
[[nodiscard]] inline DStorageErrorCode download_reject_code(
    DStorageWriteReject reject) noexcept {
    switch (reject) {
        case DStorageWriteReject::DestinationTooSmall:
        case DStorageWriteReject::DestinationOffsetOverflow:
        case DStorageWriteReject::FixedBeyondCommitted:
        case DStorageWriteReject::SparseTileOutOfRange:
            return DStorageErrorCode::OutOfRange;
        default:
            return DStorageErrorCode::Unsupported;
    }
}

/// RAII hold on the encoder's absolute indices into
/// `VkDStorageStream::_download_pieces`.
///
/// The encoder appends a texture window's pieces *before* `queue_stage` acquires a
/// ring slot, and acquiring one may sleep on `_dl_cv`.  The publication worker runs
/// in exactly that window, so it must not compact the piece list while the hold is
/// alive: the indices this frame still uses would otherwise be shifted (or the
/// entries dropped outright) under a valid stage.
struct DownloadPieceHold {
    uint32_t &counter;
    explicit DownloadPieceHold(uint32_t &c) noexcept : counter{c} { ++counter; }
    ~DownloadPieceHold() noexcept { --counter; }
    DownloadPieceHold(DownloadPieceHold const &) = delete;
    DownloadPieceHold &operator=(DownloadPieceHold const &) = delete;
    DownloadPieceHold(DownloadPieceHold &&) = delete;
    DownloadPieceHold &operator=(DownloadPieceHold &&) = delete;
};

}// namespace

void VkDStorageStream::_dispatch_download(DStorageCommandList &&list) noexcept {
    auto commands = list.steal_commands();
    auto callbacks = list.steal_callbacks();
    struct Item {
        DStorageWriteCommand::Source const *source;
        DStorageWriteCommand::Destination const *destination;
        DStorageTextureDownloadMode texture_mode;
        bool flush;
        uint64_t cancellation_tag;
        /// `DStorageWriteBatchFlags::UnorderedDestinations` of the command this item
        /// came from, and that command's index (so the disjointness promise is
        /// re-checked per batch instead of being trusted).
        bool unordered{false};
        uint32_t command_index{0u};
    };
    luisa::vector<Item> items;
    items.reserve(commands.size());
    for (auto &command : commands) {
        auto const command_index = static_cast<uint32_t>(items.size());
        luisa::visit(
            [&]<typename T>(T const &cmd) noexcept {
                if constexpr (std::is_same_v<T, DStorageWriteCommand>) {
                    items.emplace_back(Item{&cmd.source(), &cmd.destination(),
                                            cmd.texture_download_mode(),
                                            cmd.flush_on_completion(),
                                            cmd.cancellation_tag(),
                                            /*unordered=*/false, command_index});
                } else if constexpr (std::is_same_v<T, DStorageWriteBatchCommand>) {
                    auto tag = cmd.cancellation_tag();
                    auto batch_flush = cmd.flush_on_completion();
                    auto unordered = cmd.unordered_destinations();
                    // `desc.flush_on_completion()` already folds in the batch mode, so a
                    // per-descriptor `FlushOnCompletion` is honoured exactly like a
                    // batch-wide one instead of being silently dropped.
                    for (auto &&desc : cmd.requests()) {
                        items.emplace_back(Item{&desc.source, &desc.destination,
                                                desc.texture_download_mode,
                                                batch_flush || desc.flush_on_completion(),
                                                tag, unordered, command_index});
                    }
                } else {
                    LUISA_ERROR_WITH_LOCATION(
                        "A read request is an upload command and cannot be submitted to a "
                        "Download stream; create an Upload stream for it.");
                }
            },
            command);
    }
    // The stream lock is released for every driver call of the submission section
    // (see `_flush_download_submission`), so the wait measured here is the queue lock
    // only - not the time an encoder used to spend recording commands under it.
    auto const lock_begin = vk_dstorage_detail::steady_us();
    std::unique_lock lk{_dl_mtx};
    _counters.lock_wait_microseconds.fetch_add(
        vk_dstorage_detail::steady_us() - lock_begin, std::memory_order_relaxed);
    if (!valid()) [[unlikely]] {
        LUISA_ERROR_WITH_LOCATION(
            "Vulkan DirectStorage download stream is invalid (no usable transfer "
            "engine).");
    }
    // A dispatch boundary is the only place piece ranges can be released in bulk:
    // every stage that referenced one has published and no encoder is inside a
    // window (this thread *is* the only encoder, and it holds no range yet).
    _trim_download_pieces_locked();
    // A snapshot of the cancellation filters: the encoder only ever consults them,
    // and `cancel_requests()` may be called from another thread.
    luisa::vector<CancelRule> cancel_rules;
    {
        std::lock_guard cancel_lock{_cancel_mtx};
        cancel_rules = _cancel_rules;
    }
    auto is_cancelled = [&cancel_rules](uint64_t tag) noexcept {
        for (auto const &rule : cancel_rules) {
            if ((tag & rule.mask) == rule.value) { return true; }
        }
        return false;
    };
    auto fail_append_receipt = [](DStorageWriteCommand::Destination const &destination) noexcept {
        if (auto append = luisa::get_if<DStorageWriteCommand::AppendFileDestination>(&destination);
            append != nullptr && append->receipt != nullptr) {
            (void)append->receipt->set_failed();
        }
    };
    // Record-order reservation simulation: two appends of one file plan at disjoint
    // offsets even though nothing is reserved by the planning pass.
    DStorageWriteReservationCursor cursor;
    auto const chunk_capacity = _download_chunk;
    // Re-check of the `UnorderedDestinations` promise: the backend never relies on the
    // optional validation layer for a contract it would otherwise *use*, so an actual
    // overlap inside one unordered batch is rejected here.
    struct ResolvedRange {
        uint64_t handle;
        size_t begin;
        size_t end;
    };
    luisa::vector<ResolvedRange> unordered_ranges;
    uint32_t unordered_command = ~0u;
    for (auto &&item : items) {
        if (!cancel_rules.empty() && is_cancelled(item.cancellation_tag)) {
            // A cancelled request is dropped before any work, but an append receipt
            // still needs a terminal state (a `Pending` receipt would hang a caller
            // that polls it).
            fail_append_receipt(*item.destination);
            _report_error_locked(DStorageErrorCode::Cancelled, 0, item.cancellation_tag,
                                 luisa::format("DirectStorage download request was "
                                               "cancelled (tag {:#x} matched an active "
                                               "filter).",
                                               item.cancellation_tag));
            continue;
        }
        auto state = download_destination_state(*item.destination, *item.source);
        DStorageWritePlan plan;
        auto reject = cursor.plan_write(*item.source, *item.destination, state, plan);
        // A contract violation the planner classifies is a *runtime* error: it is
        // reported through the handler when one is installed (and the request is
        // skipped), exactly like on CUDA/DX.  Returns true when encoding may continue.
        auto reject_request = [&](DStorageErrorCode code, luisa::string message) noexcept -> bool {
            fail_append_receipt(*item.destination);
            if (_has_error_handler.load(std::memory_order_acquire)) {
                _report_error_locked(code, 0, item.cancellation_tag, std::move(message));
                return false;
            }
            LUISA_ERROR_WITH_LOCATION("{}", message);
        };
        if (reject != DStorageWriteReject::None) {
            if (!reject_request(download_reject_code(reject),
                                luisa::format("DirectStorage download request rejected: {}.",
                                              dstorage_write_reject_name(reject)))) {
                continue;
            }
        }
        if (item.texture_mode == DStorageTextureDownloadMode::HostImageCopy) {
            // `VK_EXT_host_image_copy` is not implemented by this backend; a forced
            // host copy fails closed instead of silently using GPU readback.
            if (!reject_request(DStorageErrorCode::Unsupported,
                                luisa::string{"DirectStorage texture download mode "
                                              "HostImageCopy is not available on the Vulkan "
                                              "backend (DStorageCapabilities::"
                                              "supports_host_image_copy is false)."})) {
                continue;
            }
        }
        // ---- destination ----
        auto *file_dest = luisa::get_if<DStorageWriteCommand::FileDestination>(item.destination);
        auto *append_dest = luisa::get_if<DStorageWriteCommand::AppendFileDestination>(item.destination);
        auto *memory_dest = luisa::get_if<DStorageWriteCommand::MemoryDestination>(item.destination);
        auto *raw_dest = luisa::get_if<DStorageWriteCommand::RawMemoryDestination>(item.destination);
        // ---- source ----
        auto const *buffer_source = luisa::get_if<DStorageWriteCommand::BufferSource>(item.source);
        Buffer const *source_buffer = nullptr;
        Texture *source_texture = nullptr;
        bool texture_source = false;
        bool needs_zero = false;
        luisa::vector<DownloadTextureRun> runs;
        /// Resolved sparse-tile box (only meaningful when `sparse_source`).
        bool sparse_source = false;
        DownloadSparsePlan sparse_plan{};
        if (buffer_source != nullptr) {
            auto const handle = buffer_source->handle;
            source_buffer = reinterpret_cast<Buffer const *>(handle);
            if (source_buffer == nullptr || handle == invalid_resource_handle) {
                if (!reject_request(DStorageErrorCode::Unsupported,
                                    luisa::string{"DirectStorage download buffer source handle "
                                                  "is invalid."})) {
                    continue;
                }
            }
            if (buffer_source->offset_bytes > source_buffer->byte_size() ||
                buffer_source->size_bytes > source_buffer->byte_size() - buffer_source->offset_bytes) {
                if (!reject_request(
                        DStorageErrorCode::OutOfRange,
                        luisa::format("DirectStorage download buffer source [{}, {}) is outside "
                                      "the {} byte(s) buffer.",
                                      buffer_source->offset_bytes,
                                      buffer_source->offset_bytes + buffer_source->size_bytes,
                                      source_buffer->byte_size()))) {
                    continue;
                }
            }
            // `vkCmdCopyBuffer` requires 4-byte multiples on both offsets and the
            // size.  A non-conforming request is rejected through the error-handler
            // contract instead of aborting the process.
            if (source_buffer->byte_size() % 4u != 0u ||
                buffer_source->offset_bytes % 4u != 0u ||
                buffer_source->size_bytes % 4u != 0u) {
                if (!reject_request(
                        DStorageErrorCode::Unsupported,
                        luisa::format("Vulkan cannot stage a {} byte(s) download from buffer "
                                      "offset {}: vkCmdCopyBuffer requires 4-byte multiples.",
                                      buffer_source->size_bytes, buffer_source->offset_bytes))) {
                    continue;
                }
            }
        } else if (auto texture = luisa::get_if<DStorageWriteCommand::TextureSource>(item.source)) {
            texture_source = true;
            auto *texture_resource = reinterpret_cast<Texture *>(texture->handle);
            if (texture_resource == nullptr || texture->handle == invalid_resource_handle) {
                if (!reject_request(DStorageErrorCode::Unsupported,
                                    luisa::string{"DirectStorage download texture handle is "
                                                  "invalid."})) {
                    continue;
                }
            }
            source_texture = texture_resource;
            auto const mip_size = luisa::max(texture_resource->size() >> texture->level, 1u);
            auto const region_offset = uint3{texture->offset[0], texture->offset[1], texture->offset[2]};
            auto const region = uint3{texture->size[0], texture->size[1], texture->size[2]};
            if (!luisa::all(region_offset + region <= mip_size)) {
                if (!reject_request(
                        DStorageErrorCode::OutOfRange,
                        luisa::format("DirectStorage download texture region (offset {}, size {}) "
                                      "exceeds mip {} of size {}.",
                                      region_offset, region, texture->level, mip_size))) {
                    continue;
                }
            }
            auto const block = dstorage_texture_block_size(texture->storage);
            if ((block.x != 1u || block.y != 1u) &&
                (region_offset.x % block.x != 0u || region_offset.y % block.y != 0u)) {
                if (!reject_request(
                        DStorageErrorCode::Unsupported,
                        luisa::format("DirectStorage download region offset ({}, {}) of a "
                                      "block-compressed texture must be a multiple of its "
                                      "{}x{} block.",
                                      region_offset.x, region_offset.y, block.x, block.y))) {
                    continue;
                }
            }
            // A `vkCmdCopyImageToBuffer2` extent of a block-compressed image must be a
            // multiple of the block size on every axis *or* reach the mip edge on that
            // axis (VUID-VkBufferImageCopy2-imageExtent-00207 / -00208).  A 5x5 region
            // of a BC7 mip is legal for the frontend and the planner but illegal for
            // the copy, so it is rejected here instead of issuing an invalid command.
            if (!dstorage_block_extent_is_legal(texture->storage, region_offset, region,
                                                mip_size)) {
                if (!reject_request(
                        DStorageErrorCode::Unsupported,
                        luisa::format("DirectStorage download region (offset {}, size {}) of a "
                                      "block-compressed texture is not a multiple of its {}x{} "
                                      "block and does not reach the edge of mip {} ({}).",
                                      region_offset, region, block.x, block.y,
                                      texture->level, mip_size))) {
                    continue;
                }
            }
            if (!append_texture_level_runs(runs, texture->storage, texture->level,
                                           region_offset, region, 0u, texture->layout,
                                           texture->row_pitch_bytes,
                                           texture->slice_pitch_bytes)) {
                if (!reject_request(
                        DStorageErrorCode::Unsupported,
                        luisa::string{"DirectStorage download texture layout is self-"
                                      "contradictory (the effective row pitch is smaller than a "
                                      "tight row, or the slice pitch cannot hold the rows it "
                                      "describes)."})) {
                    continue;
                }
            }
        } else if (auto mips = luisa::get_if<DStorageWriteCommand::MultiSubresourceTextureSource>(item.source)) {
            texture_source = true;
            auto *texture_resource = reinterpret_cast<Texture *>(mips->handle);
            if (texture_resource == nullptr || mips->handle == invalid_resource_handle) {
                if (!reject_request(DStorageErrorCode::Unsupported,
                                    luisa::string{"DirectStorage download texture handle is "
                                                  "invalid."})) {
                    continue;
                }
            }
            source_texture = texture_resource;
            auto const base = uint3{mips->base_size[0], mips->base_size[1], mips->base_size[2]};
            auto consumed = size_t{0u};
            auto const end_level = mips->first_level + mips->level_count;
            auto ok = true;
            for (auto level = mips->first_level; level < end_level && ok; level++) {
                auto const mip = luisa::max(base >> level, 1u);
                ok = append_texture_level_runs(runs, mips->storage, level, uint3::zero(),
                                               mip, consumed, mips->layout, 0u, 0u);
                consumed += dstorage_texture_source_size(mips->storage, mip, mips->layout);
            }
            if (!ok) {
                reject_request(DStorageErrorCode::Unsupported,
                               luisa::string{"DirectStorage download mip chain layout cannot be "
                                             "expressed as image-to-buffer regions."});
                continue;
            }
        } else if (auto sparse = luisa::get_if<DStorageWriteCommand::SparseTileSource>(item.source)) {
            // ---- sparse tile box -------------------------------------------
            // One piece per tile into `ordinal * native_stride`, x fastest then y
            // then z, clipped to the mip extent at the edges, with every byte up to
            // the stride zero-filled.  The route only exists for a resource whose
            // native tile shape/stride the request actually describes and whose
            // every requested tile is provably mapped for the copy, so anything else
            // fails closed instead of reading arbitrary (unmapped) image contents.
            auto *texture_resource = reinterpret_cast<Texture *>(sparse->request.handle);
            if (texture_resource == nullptr || sparse->request.handle == invalid_resource_handle) {
                if (!reject_request(DStorageErrorCode::Unsupported,
                                    luisa::string{"DirectStorage sparse download handle is "
                                                  "invalid."})) {
                    continue;
                }
                continue;
            }
            auto const native_tile = texture_resource->tile_size();
            if (native_tile.x == 0u || native_tile.y == 0u || native_tile.z == 0u) {
                if (!reject_request(DStorageErrorCode::Unsupported,
                                    luisa::string{"DirectStorage sparse download requires a "
                                                  "sparse (tile-resident) resource; this handle "
                                                  "was not created as one."})) {
                    continue;
                }
                continue;
            }
            auto const native_stride = static_cast<size_t>(texture_resource->sparse_block_size());
            auto const request_stride = sparse->tile_size_bytes != 0u
                                            ? sparse->tile_size_bytes
                                            : dstorage_sparse_tile_size;
            auto const requested_tile = uint3{sparse->tile_shape[0], sparse->tile_shape[1],
                                              sparse->tile_shape[2]};
            if (request_stride != native_stride || !luisa::all(requested_tile == native_tile)) {
                if (!reject_request(
                        DStorageErrorCode::Unsupported,
                        luisa::format("DirectStorage sparse download describes a {} texel tile "
                                      "of {} byte(s), but the resource's native sparse block is "
                                      "{} texel(s) of {} byte(s).",
                                      requested_tile, request_stride, native_tile,
                                      native_stride))) {
                    continue;
                }
                continue;
            }
            auto const level = sparse->request.level;
            auto const tile_offset = uint3{sparse->request.tile_offset[0],
                                           sparse->request.tile_offset[1],
                                           sparse->request.tile_offset[2]};
            auto const tile_count = uint3{sparse->request.tile_count[0],
                                          sparse->request.tile_count[1],
                                          sparse->request.tile_count[2]};
            if (dstorage_check_sparse_tile_grid(
                    texture_resource->size(), native_tile, texture_resource->mip(),
                    level, tile_offset, tile_count) != DStorageWriteReject::None) {
                if (!reject_request(
                        DStorageErrorCode::OutOfRange,
                        luisa::format("DirectStorage sparse tile box (offset {}, count {}) is "
                                      "not inside the tile grid of mip {}.",
                                      tile_offset, tile_count, level))) {
                    continue;
                }
                continue;
            }
            // A mip-tail level has no per-tile binding, so its texels cannot be
            // proven resident by the tile API (`Texture::init_as_sparse` already
            // rejects such a resource, and this is the backend's own belt).
            if (texture_resource->sparse_memory_requirements().imageMipTailFirstLod != 0u &&
                level >= texture_resource->sparse_memory_requirements().imageMipTailFirstLod) {
                if (!reject_request(DStorageErrorCode::Unsupported,
                                    luisa::string{"DirectStorage sparse download of a mip-tail "
                                                  "level is not representable by the tile API."})) {
                    continue;
                }
                continue;
            }
            auto const tight_tile = pixel_storage_size(
                sparse->request.storage, requested_tile);
            if (tight_tile == 0u || tight_tile > request_stride) {
                if (!reject_request(
                        DStorageErrorCode::Unsupported,
                        luisa::format("DirectStorage sparse download cannot represent a {} byte "
                                      "tile footprint inside a {} byte stride.",
                                      tight_tile, request_stride))) {
                    continue;
                }
                continue;
            }
            // The readback chunk has to hold at least one whole tile, because a tile
            // is one `vkCmdCopyImageToBuffer2` region with a fixed stride offset.
            if (request_stride > chunk_capacity) {
                if (!reject_request(
                        DStorageErrorCode::Unsupported,
                        luisa::format("DirectStorage sparse download tile stride {} exceeds the "
                                      "{} byte(s) readback chunk.",
                                      request_stride, chunk_capacity))) {
                    continue;
                }
                continue;
            }
            // A block-compressed sparse source needs its own granularity unit/layout
            // proof (the backend's sparse binding treats the driver granularity as
            // texels, not blocks), so it is rejected explicitly instead of packing
            // block units as if they were texels.
            auto const sparse_block = dstorage_texture_block_size(sparse->request.storage);
            if (sparse_block.x != 1u || sparse_block.y != 1u) {
                if (!reject_request(
                        DStorageErrorCode::Unsupported,
                        luisa::format("DirectStorage sparse download of a block-compressed "
                                      "source ({}x{} texel blocks) is not supported: its "
                                      "native granularity unit/layout is not proven.",
                                      sparse_block.x, sparse_block.y))) {
                    continue;
                }
                continue;
            }
            // Every tile of the box has to be expressible under the selected COPY
            // family's transfer granularity.  The box is validated up front - it is
            // pure arithmetic - so a rejection happens before any reservation.
            {
                DownloadSparsePlan check{};
                check.storage = sparse->request.storage;
                check.tile_shape = native_tile;
                check.tile_offset = tile_offset;
                check.tile_count = tile_count;
                check.mip_extent = texture_resource->mip_extent(level);
                check.tile_total = static_cast<size_t>(tile_count.x) *
                                   static_cast<size_t>(tile_count.y) *
                                   static_cast<size_t>(tile_count.z);
                auto granularity_ok = _image_copy_granularity_proven;
                for (auto ordinal = size_t{0u}; granularity_ok && ordinal < check.tile_total;
                     ordinal++) {
                    granularity_ok = dstorage_image_transfer_granularity_is_legal(
                        _image_transfer_granularity,
                        uint3{sparse_block.x, sparse_block.y, 1u},
                        check.texel_origin(ordinal), check.texel_extent(ordinal),
                        check.mip_extent);
                }
                if (!granularity_ok) {
                    if (!reject_request(
                            DStorageErrorCode::Unsupported,
                            luisa::format("DirectStorage sparse download tile box is not "
                                          "expressible under the COPY queue family's "
                                          "minImageTransferGranularity {}x{}x{}.",
                                          _image_transfer_granularity.x,
                                          _image_transfer_granularity.y,
                                          _image_transfer_granularity.z))) {
                        continue;
                    }
                    continue;
                }
            }
            sparse_source = true;
            sparse_plan.level = level;
            sparse_plan.storage = sparse->request.storage;
            sparse_plan.stride = request_stride;
            sparse_plan.tight_tile = tight_tile;
            sparse_plan.tile_shape = native_tile;
            sparse_plan.tile_offset = tile_offset;
            sparse_plan.tile_count = tile_count;
            sparse_plan.mip_extent = texture_resource->mip_extent(level);
            sparse_plan.tile_total = static_cast<size_t>(tile_count.x) *
                                     static_cast<size_t>(tile_count.y) *
                                     static_cast<size_t>(tile_count.z);
            texture_source = true;
            source_texture = texture_resource;
        } else {
            // A source the frontend cannot produce: fail closed instead of staging
            // bytes the caller did not ask for.
            if (!reject_request(DStorageErrorCode::Unsupported,
                                luisa::string{"DirectStorage download source variant is not "
                                              "supported by the Vulkan backend."})) {
                continue;
            }
        }
        auto const size = plan.no_op ? size_t{0u} : plan.data_size_bytes;
        if (sparse_source && size != 0u) {
            // The packed layout is `tile_total * stride`; the planner already sized
            // the request from the same source, so a disagreement means the two
            // descriptions do not match and the copy would land outside the output.
            auto const expected = sparse_plan.tile_total * sparse_plan.stride;
            if (expected != size || sparse_plan.tile_total == 0u) {
                if (!reject_request(
                        DStorageErrorCode::Unsupported,
                        luisa::format("DirectStorage sparse tile layout describes {} byte(s) "
                                      "but the request needs {}.",
                                      expected, size))) {
                    continue;
                }
            }
            // Every tile slot is zeroed before the copy lands in it: the tight
            // footprint is normally smaller than the native stride, and an edge tile
            // is smaller than a full tile, so the padding between them must be zero
            // rather than whatever the ring held.
            needs_zero = true;
        } else if (texture_source && size != 0u) {
            auto total = size_t{0u};
            for (auto const &run : runs) {
                total += run.external_bytes;
                if (run.eff_row != run.tight_row ||
                    run.eff_slice != run.tight_row * run.rows) {
                    // Interior row/slice padding (or a trailing tail) exists, so a
                    // chunk window has to be zeroed before the copies land in it.
                    needs_zero = true;
                }
            }
            if (total != size || runs.empty()) {
                if (!reject_request(
                        DStorageErrorCode::Unsupported,
                        luisa::format("DirectStorage download texture layout describes {} byte(s) "
                                      "but the request needs {}.",
                                      total, size))) {
                    continue;
                }
            }
        }
        if (item.unordered && append_dest == nullptr && size != 0u) {
            if (item.command_index != unordered_command) {
                unordered_command = item.command_index;
                unordered_ranges.clear();
            }
            auto const handle = file_dest != nullptr
                                    ? file_dest->handle
                                    : (memory_dest != nullptr
                                           ? memory_dest->handle
                                           : reinterpret_cast<uint64_t>(raw_dest));
            auto const begin = plan.data_offset_bytes;
            auto const end = begin + size;
            auto overlaps = false;
            for (auto const &range : unordered_ranges) {
                if (range.handle == handle && begin < range.end && range.begin < end) {
                    overlaps = true;
                    break;
                }
            }
            if (overlaps) {
                if (!reject_request(
                        DStorageErrorCode::Unsupported,
                        luisa::format("DStorageWriteBatchFlags::UnorderedDestinations "
                                      "promised pairwise disjoint destinations, but this "
                                      "batch writes [{}, {}) twice.",
                                      begin, end))) {
                    continue;
                }
            }
            unordered_ranges.emplace_back(ResolvedRange{handle, begin, end});
        }
        // `page_aligned_io` is a caller promise; a violation is an error, never a
        // silent unaligned transfer (same contract as CUDA).
        if (_page_aligned_io) {
            constexpr auto kPageAlignment = size_t{4096u};
            auto aligned = [](size_t value) noexcept { return value % kPageAlignment == 0u; };
            auto source_offset = size_t{0u};
            if (buffer_source != nullptr) { source_offset = buffer_source->offset_bytes; }
            auto destination_offset = size_t{0u};
            if (memory_dest != nullptr) {
                destination_offset = memory_dest->offset_bytes;
            } else if (append_dest != nullptr) {
                // The *resolved* plan offset, not the pre-batch frontier snapshot:
                // `DStorageWriteReservationCursor` has already simulated every earlier
                // append of this batch, so an append that follows an unaligned one is
                // checked at the offset it will really land on.
                destination_offset = plan.data_offset_bytes;
            } else if (file_dest != nullptr) {
                destination_offset = file_dest->offset_bytes;
            }
            if (!aligned(size) || !aligned(source_offset) || !aligned(destination_offset)) {
                if (!reject_request(
                        DStorageErrorCode::OutOfRange,
                        luisa::format("DStorageStreamOption::page_aligned_io promised 4 KiB "
                                      "aligned offsets and sizes, but this request uses source "
                                      "offset {}, destination offset {} and {} byte(s).",
                                      source_offset, destination_offset, size))) {
                    continue;
                }
            }
        }
        // ---- reservation ----
        size_t dst_offset = plan.data_offset_bytes;
        size_t growth_frontier = 0u;
        size_t zero_offset = 0u;
        size_t zero_size = 0u;
        uint64_t growth_sequence = 0u;
        VkDStorageFile *file = nullptr;
        if (file_dest != nullptr || append_dest != nullptr) {
            auto const handle = file_dest != nullptr ? file_dest->handle : append_dest->handle;
            file = handle == invalid_resource_handle
                       ? nullptr
                       : reinterpret_cast<VkDStorageFile *>(handle);
            if (file == nullptr || !file->writable()) [[unlikely]] {
                LUISA_ERROR_WITH_LOCATION(
                    "DirectStorage download destination '{}' is not a writable file "
                    "handle.",
                    file != nullptr ? file->path() : luisa::string_view{"<null>"});
            }
            auto control = file_dest != nullptr ? file_dest->control : append_dest->control;
            luisa::shared_ptr<DStorageAppendReceipt> receipt =
                append_dest != nullptr ? append_dest->receipt : nullptr;
            if (plan.grows) {
                // The reservation is what fixes the offset before any I/O reordering;
                // it happens here, in record order, and never at completion time.
                auto reservation = append_dest != nullptr
                                       ? control->reserve_append(size)
                                       : control->reserve_positioned(plan.data_offset_bytes, size);
                if (!reservation.ok()) {
                    file->report_growth_failure();
                    fail_append_receipt(*item.destination);
                    auto message = luisa::format(
                        "DirectStorage download reservation on '{}' failed (status {}).",
                        file->path(), static_cast<uint32_t>(reservation.status));
                    if (_has_error_handler.load(std::memory_order_acquire)) {
                        _report_error_locked(
                            reservation.status == DStorageFileControl::Reservation::Status::Overflow
                                ? DStorageErrorCode::OutOfRange
                                : DStorageErrorCode::Unsupported,
                            0, item.cancellation_tag, std::move(message));
                        continue;
                    }
                    LUISA_ERROR_WITH_LOCATION("{}", message);
                }
                dst_offset = reservation.offset_bytes;
                growth_frontier = reservation.frontier_after;
                if (append_dest != nullptr) { (void)receipt->set_reserved(dst_offset); }
                // The newly exposed gap is `[previous frontier, dst_offset)`; the data
                // range itself is written by this request.
                if (dst_offset > reservation.previous_reserved_size) {
                    zero_offset = reservation.previous_reserved_size;
                    zero_size = std::min(dst_offset, reservation.fill_end_bytes()) - zero_offset;
                }
                growth_sequence = file->begin_growth(growth_frontier, control, receipt);
                if (growth_sequence != VkDStorageFile::invalid_growth_sequence) {
                    _counters.append_reservations.fetch_add(1u, std::memory_order_relaxed);
                }
                if (growth_sequence == VkDStorageFile::invalid_growth_sequence) {
                    file->report_growth_failure();
                    fail_append_receipt(*item.destination);
                    auto message = luisa::format(
                        "DirectStorage growth on '{}' is poisoned; the request is "
                        "rejected.",
                        file->path());
                    if (_has_error_handler.load(std::memory_order_acquire)) {
                        _report_error_locked(DStorageErrorCode::Unsupported, 0,
                                             item.cancellation_tag, std::move(message));
                        continue;
                    }
                    LUISA_ERROR_WITH_LOCATION("{}", message);
                }
            }
        }
        // ---- host destination (native zero-copy vs staged) --------------------
        VkDStoragePinnedMemory *pinned = nullptr;
        VkBuffer native_dst = VK_NULL_HANDLE;
        size_t native_offset = 0u;
        size_t request_offset = 0u;
        std::byte *raw_dst = nullptr;
        if (memory_dest != nullptr) {
            pinned = reinterpret_cast<VkDStoragePinnedMemory *>(memory_dest->handle);
            if (pinned == nullptr || !pinned->writable()) [[unlikely]] {
                LUISA_ERROR_WITH_LOCATION(
                    "DirectStorage download host destination is not writable (its role "
                    "must be Download or Bidirectional).");
            }
            if (memory_dest->offset_bytes > pinned->size_bytes() ||
                size > pinned->size_bytes() - memory_dest->offset_bytes) [[unlikely]] {
                LUISA_ERROR_WITH_LOCATION(
                    "DirectStorage download host range [{}, {}) is outside the {} byte(s) "
                    "destination.",
                    memory_dest->offset_bytes, memory_dest->offset_bytes + size,
                    pinned->size_bytes());
            }
            request_offset = memory_dest->offset_bytes;
            // A native (owned or successfully imported) host `VkBuffer` is written by
            // the copy itself - but only on the direct engine, because the COPY-stream
            // fallback has no command that targets an arbitrary `VkBuffer` handle, and
            // only for buffer sources (a texture chunk is published from the ring so
            // that its padding is zeroed exactly).
            if (_direct_mode && !texture_source) {
                native_dst = pinned->native_vk_buffer();
                native_offset = pinned->native_vk_offset() + request_offset;
                if (native_dst != VK_NULL_HANDLE && native_offset % 4u != 0u) {
                    // A native destination whose base is not 4-byte aligned cannot be
                    // the target of `vkCmdCopyBuffer`; fall back to the ring and say so.
                    native_dst = VK_NULL_HANDLE;
                }
            }
            if (native_dst == VK_NULL_HANDLE) {
                raw_dst = const_cast<std::byte *>(pinned->host_ptr() + request_offset);
            }
        } else if (raw_dest != nullptr) {
            if (raw_dest->data == nullptr || raw_dest->size_bytes < size) [[unlikely]] {
                LUISA_ERROR_WITH_LOCATION("DirectStorage raw download destination is too small.");
            }
            raw_dst = static_cast<std::byte *>(raw_dest->data);
        }
        // The request state every chunk of this request shares: a failure anywhere in it is
        // terminal for the whole request, and only a request that really took a growth
        // reservation may poison the handle's growth (see `DownloadOperation`).  It is
        // created before the first stage (including the zero-byte append stage) so that
        // *every* chunk carries it, not only the first and last.
        auto operation = std::make_shared<DownloadOperation>();
        // A zero-byte request is not a no-op for an append: the receipt still has to be
        // reserved and completed (that is what an empty fragment of an ordered run
        // means), and a growing reservation still commits its frontier.
        if (size == 0u) {
            if (append_dest != nullptr && file != nullptr && !plan.grows) {
                // The pure plan returns `no_op` before resolving the range, so the
                // reservation is taken here - the shared planner deliberately leaves it
                // to the backend.
                auto reservation = append_dest->control->reserve_append(0u);
                if (reservation.ok()) {
                    dst_offset = reservation.offset_bytes;
                    (void)append_dest->receipt->set_reserved(dst_offset);
                    growth_frontier = reservation.frontier_after;
                    growth_sequence = file->begin_growth(
                        growth_frontier, append_dest->control, append_dest->receipt);
                    if (growth_sequence != VkDStorageFile::invalid_growth_sequence) {
                        _counters.append_reservations.fetch_add(1u, std::memory_order_relaxed);
                    }
                    if (growth_sequence == VkDStorageFile::invalid_growth_sequence) {
                        // A poisoned handle must fail the receipt instead of leaving it
                        // `Reserved` forever.
                        growth_sequence = 0u;
                        growth_frontier = 0u;
                        file->report_growth_failure();
                        fail_append_receipt(*item.destination);
                        _report_error_locked(
                            DStorageErrorCode::Unsupported, 0, item.cancellation_tag,
                            luisa::format("DirectStorage empty append on '{}': the handle is "
                                          "poisoned for growth.",
                                          file->path()));
                    }
                } else {
                    file->report_growth_failure();
                    fail_append_receipt(*item.destination);
                    _report_error_locked(
                        DStorageErrorCode::OutOfRange, 0, item.cancellation_tag,
                        luisa::format("DirectStorage empty append on '{}' could not reserve its "
                                      "range (status {}).",
                                      file->path(), static_cast<uint32_t>(reservation.status)));
                }
            }
            if (file != nullptr) {
                if (!_await_download_request_credit(lk)) {
                    fail_append_receipt(*item.destination);
                    if (growth_sequence != 0u) { file->report_growth_failure(); }
                    _report_error_locked(
                        DStorageErrorCode::Unsupported, 0, item.cancellation_tag,
                        luisa::string{"DirectStorage download queue capacity is exhausted "
                                      "and no work is in flight."});
                    continue;
                }
                file->retain();
                DownloadStage stage{};
                stage.kind = DownloadStageKind::FileWrite;
                stage.slot = DownloadStage::kNoSlot;
                stage.file = file;
                stage.copy_bytes = 0u;
                stage.file_offset = dst_offset;
                stage.flush = item.flush;
                stage.growth_sequence = growth_sequence;
                stage.growth_frontier = growth_frontier;
                stage.growth_owned = growth_sequence != 0u;
                stage.operation = operation;
                if (stage.growth_owned) { operation->growth_owned = true; }
                stage.zero_fill_offset = zero_offset;
                stage.zero_fill_size = zero_size;
                stage.retire_requests = 1u;
                stage.cancellation_tag = item.cancellation_tag;
                stage.retained_file = file;
                // No GPU copy to wait for: the worker may run it immediately, still in
                // submission order.
                stage.gpu = DownloadGpu::None;
                _download_pending.emplace_back(stage);
                ++_download_stages_queued;
                _pending_requests.fetch_add(1u, std::memory_order_relaxed);
                _bump_peak(_counters.peak_operation_depth,
                           _pending_requests.load(std::memory_order_relaxed));
                _bump_peak(_counters.peak_worker_queue_depth,
                           _download_pending.size() - _download_pending_head);
                _dl_cv.notify_all();
            }
            continue;
        }
        // `download_queue_capacity` backpressure: bounds the outstanding *requests*,
        // before any ring slot is taken.
        if (!_await_download_request_credit(lk)) {
            fail_append_receipt(*item.destination);
            // A transient credit shortage is not a growth failure: only a request that
            // owns a reservation has to stop the coordinator.
            if (file != nullptr && growth_sequence != 0u) { file->report_growth_failure(); }
            _report_error_locked(DStorageErrorCode::Unsupported, 0, item.cancellation_tag,
                                 luisa::string{"DirectStorage download queue capacity is "
                                               "exhausted and no work is in flight."});
            continue;
        }
        // Accounted before the first stage is queued: a publication inside the loop may
        // retire the last chunk of this request immediately, and the backlog must never
        // go negative.
        _pending_requests.fetch_add(1u, std::memory_order_relaxed);
        _pending_bytes.fetch_add(size, std::memory_order_relaxed);
        // Bounded peaks of the two host-side queue depths: outstanding requests and
        // queued-but-unpublished stages.
        _bump_peak(_counters.peak_operation_depth,
                   _pending_requests.load(std::memory_order_relaxed));
          // The request state every chunk of this request shares: a failure anywhere
          // in it is terminal for the whole request, and only a request that really
          // took a growth reservation may poison the handle's growth (see
          // `DownloadOperation`).  Created before the first stage (including the
          // zero-byte append stage below) so every chunk carries it.
          operation->growth_owned = growth_sequence != 0u;
          bool first_stage = true;
          bool encoded = true;
          // Set when the request was rejected *after* it started encoding (a region
          // that the selected COPY family's transfer granularity cannot express): the
          // chunks already queued must then fail closed instead of publishing, and the
          // error is reported with the right classification.
          auto encoded_reject = DStorageErrorCode::IoError;
          luisa::string encoded_reject_message;
          auto rollback_request = [&]() noexcept {
              // A request that could not be encoded at all must not leak a counter or a
              // receipt: fail it closed.
              _pending_requests.fetch_sub(1u, std::memory_order_relaxed);
              _pending_bytes.fetch_sub(size, std::memory_order_relaxed);
              if (_download_queue_capacity != 0u) { ++_download_request_credits; }
              fail_append_receipt(*item.destination);
              // Only a request that already registered a growth reservation has to stop
              // the handle's growth coordinator: a fixed write (or a request that never
              // reached `begin_growth()`) has no reservation to resolve, and poisoning
              // the handle would make every later append fail with `GrowthFailed`.
              if (file != nullptr && growth_sequence != 0u) { file->report_growth_failure(); }
              _report_error_locked(
                  encoded_reject, 0, item.cancellation_tag,
                  encoded_reject_message.empty()
                        ? luisa::string{"DirectStorage download could not acquire a "
                                        "readback slot."}
                        : std::move(encoded_reject_message));
          };
          // A window whose recorded image regions cannot respect the selected COPY
          // family's transfer granularity is rejected *fail-closed*: recording it would
          // be an invalid `vkCmdCopyImageToBuffer2` with undefined results, and this
          // backend has no whole-mip scratch copy to fall back to.  Every chunk already
          // queued for the request fails closed through the operation flag, so a
          // partially encoded request can never publish half its bytes.
          auto reject_encoded_window = [&](luisa::string message) noexcept {
              encoded_reject = DStorageErrorCode::Unsupported;
              encoded_reject_message = std::move(message);
              operation->failed.store(true, std::memory_order_release);
          };
          auto granularity_reject_message = [&]() noexcept {
              return luisa::format(
                  "DirectStorage download image region is not expressible under the COPY "
                  "queue family's minImageTransferGranularity {}x{}x{}; the request is "
                  "rejected instead of recording an invalid copy.",
                  _image_transfer_granularity.x, _image_transfer_granularity.y,
                  _image_transfer_granularity.z);
          };
          // Queue one chunk stage: the first one prepares the growth metadata and
          // fills the reservation gap, the last one commits the growth.
        auto queue_stage = [&](size_t begin, size_t bytes, bool last,
                               size_t piece_begin, size_t piece_end,
                               DownloadRepitch const *repitch_or_null = nullptr) noexcept -> bool {
            DownloadSlot *slot = nullptr;
            size_t slot_index = DownloadStage::kNoSlot;
            if (native_dst == VK_NULL_HANDLE) {
                slot = _acquire_download_slot(lk);
                if (slot == nullptr) { return false; }
                slot_index = static_cast<size_t>(slot - _download_slots);
                if (needs_zero && slot->mapped != nullptr) {
                    // Zero the whole window first: interior row/slice padding, the
                    // trailing tail of a mapped layout and every byte a copy does not
                    // overwrite then read as zero even over a destination that already
                    // held data (the GPU copies land on top of it).
                    std::memset(slot->mapped, 0, bytes);
                    // Host zeroes must reach the device before the image/buffer copy.
                    // This is a no-op for coherent memory; on a non-coherent ring VMA
                    // flushes the exact dirty allocation range with its atom rounding.
                    slot->buffer->flush_range(0u, bytes);
                }
            }
            DownloadStage stage{};
            stage.kind = native_dst != VK_NULL_HANDLE
                             ? DownloadStageKind::NativeDestination
                             : (raw_dst != nullptr ? DownloadStageKind::RawCopy
                                                   : DownloadStageKind::FileWrite);
            stage.slot = slot_index;
            stage.sparse = sparse_source;
            if (texture_source) {
                stage.is_texture = true;
                stage.texture = source_texture;
                stage.piece_begin = piece_begin;
                stage.piece_end = piece_end;
            } else {
                stage.src_handle = buffer_source->handle;
                stage.src_offset = buffer_source->offset_bytes + begin;
                if (native_dst != VK_NULL_HANDLE) {
                    stage.native_buffer = native_dst;
                    stage.native_allocation = pinned != nullptr
                                                  ? pinned->native_vma_allocation()
                                                  : VK_NULL_HANDLE;
                    stage.native_offset = native_offset + begin;
                }
            }
            stage.raw_dst = raw_dst != nullptr ? raw_dst + begin : nullptr;
            stage.file = file;
            stage.file_offset = dst_offset + begin;
            stage.copy_bytes = bytes;
            stage.flush = item.flush && last;
            stage.growth_sequence = last ? growth_sequence : 0u;
            stage.growth_frontier = first_stage ? growth_frontier : 0u;
            // Every chunk of a growing request carries the ownership, so a middle
            // chunk that fails still stops the watermark and fails the receipt.
            stage.growth_owned = growth_sequence != 0u;
            stage.operation = operation;
            if (stage.growth_owned) { operation->growth_owned = true; }
            stage.zero_fill_offset = first_stage ? zero_offset : 0u;
            stage.zero_fill_size = first_stage ? zero_size : 0u;
            stage.retire_requests = last ? 1u : 0u;
            stage.retire_bytes = last ? size : 0u;
            if (file != nullptr) {
                file->retain();
                stage.retained_file = file;
            }
            if (pinned != nullptr) {
                pinned->retain();
                stage.retained_pinned = pinned;
            }
            if (repitch_or_null != nullptr) {
                stage.repitch = true;
                stage.repitch_info = *repitch_or_null;
            }
            stage.cancellation_tag = item.cancellation_tag;
            stage.gpu = DownloadGpu::Pending;
            _download_pending.emplace_back(stage);
            ++_download_stages_queued;
            first_stage = false;
            // Bounded peaks and per-stage work counters, all relaxed: the stage queue depth
            // the publication worker sees, the tile copies a sparse window expands into, and
            // the native (imported/pinned) destination bytes in flight.
            _bump_peak(_counters.peak_worker_queue_depth,
                       _download_pending.size() - _download_pending_head);
            if (sparse_source) {
                _counters.sparse_tile_copies.fetch_add(piece_end - piece_begin,
                                                       std::memory_order_relaxed);
            }
            if (stage.native_buffer != VK_NULL_HANDLE && stage.copy_bytes != 0u) {
                _bump_peak(_counters.peak_pinned_bytes,
                           _inflight_native_bytes.fetch_add(
                               stage.copy_bytes, std::memory_order_relaxed) +
                               stage.copy_bytes);
            }
            _flush_download_submission(lk);
            return true;
        };
        if (buffer_source != nullptr) {
            auto const chunk_count = (size + chunk_capacity - 1u) / chunk_capacity;
            for (auto i = size_t{0u}; encoded && i < chunk_count; i++) {
                auto const begin = i * chunk_capacity;
                auto const bytes = std::min(chunk_capacity, size - begin);
                encoded = queue_stage(begin, bytes, i + 1u == chunk_count, 0u, 0u);
            }
        } else if (sparse_source) {
            // One window per group of whole tiles: a tile is one region written at
            // `ordinal * stride`, so the window has to be tile aligned.
            auto const per_window = std::max<size_t>(1u, chunk_capacity / sparse_plan.stride);
            auto begin = size_t{0u};
            while (encoded && begin < size) {
                auto const first = begin / sparse_plan.stride;
                auto const count = std::min(per_window, sparse_plan.tile_total - first);
                auto const end = (first + count) * sparse_plan.stride;
                auto const piece_begin = _download_pieces.size();
                DownloadPieceHold piece_hold{_download_pieces_live};
                auto ok = append_sparse_tile_pieces(sparse_plan, first, count, begin,
                                                   end - begin, _download_pieces);
                auto const piece_end = _download_pieces.size();
                if (ok && !_download_pieces_granularity_legal(
                              source_texture, piece_begin, piece_end)) {
                    reject_encoded_window(granularity_reject_message());
                    ok = false;
                }
                if (!ok || piece_end == piece_begin) {
                    _download_pieces.resize(piece_begin);
                    encoded = false;
                    break;
                }
                if (!queue_stage(begin, end - begin, end == size, piece_begin, piece_end)) {
                    _download_pieces.resize(piece_begin);
                    encoded = false;
                    break;
                }
                begin = end;
            }
        } else if (download_runs_need_repitch(runs)) {
            // A row/slice pitch that is not a 4-byte multiple cannot be expressed as
            // a `VkBufferImageCopy2` offset grid, so the request is served by tight
            // GPU copies plus one host re-pitch per window (the planner contract).
            // Every window is whole rows of one slice, and every byte of the external
            // layout - including row and slice padding - belongs to exactly one
            // window.
            auto begin = size_t{0u};
            while (encoded && begin < size) {
                DownloadRepitchWindow window{};
                if (!plan_repitch_window(runs, size, chunk_capacity, begin, window)) {
                    encoded = false;
                    break;
                }
                auto const pieces_from = _download_pieces.size();
                DownloadPieceHold piece_hold{_download_pieces_live};
                if (window.rows != 0u) {
                    auto const &run = runs[window.run];
                    DownloadPiece piece{};
                    piece.level = run.level;
                    piece.storage = run.storage;
                    piece.tex_offset = uint3{run.tex_offset[0],
                                             run.tex_offset[1] + window.row * run.row_texels,
                                             run.tex_offset[2] + window.slice};
                    piece.tex_size = uint3{run.tex_size[0],
                                           window.rows * run.row_texels, 1u};
                    piece.slot_offset = 0u;
                    _download_pieces.emplace_back(piece);
                }
                auto const pieces_to = _download_pieces.size();
                if (!_download_pieces_granularity_legal(
                        source_texture, pieces_from, pieces_to)) {
                    reject_encoded_window(granularity_reject_message());
                    _download_pieces.resize(pieces_from);
                    encoded = false;
                    break;
                }
                DownloadRepitch repitch{};
                repitch.window_offset = begin;
                repitch.window_bytes = window.bytes;
                repitch.slot_offset = 0u;
                repitch.tight_row = window.tight_row;
                repitch.eff_row = window.eff_row;
                repitch.rows = window.rows;
                if (!queue_stage(begin, window.bytes, begin + window.bytes == size,
                                 pieces_from, pieces_to, &repitch)) {
                    _download_pieces.resize(pieces_from);
                    encoded = false;
                    break;
                }
                begin += window.bytes;
            }
        } else {
            auto begin = size_t{0u};
            while (encoded && begin < size) {
                auto end = texture_chunk_end(runs, size, chunk_capacity, begin);
                if (end <= begin) {
                    encoded = false;
                    break;
                }
                // Record this window's regions into the piece list first, then queue
                // the stage that owns them; a window that cannot be expressed is
                // rejected before a slot is taken.
                auto const piece_begin = _download_pieces.size();
                DownloadPieceHold piece_hold{_download_pieces_live};
                auto ok = true;
                for (auto const &run : runs) {
                    if (!ok) { break; }
                    ok = emit_texture_run_pieces(run, begin, end, _download_pieces);
                }
                if (!ok) {
                    _download_pieces.resize(piece_begin);
                    encoded = false;
                    break;
                }
                auto const piece_end = _download_pieces.size();
                if (!_download_pieces_granularity_legal(
                        source_texture, piece_begin, piece_end)) {
                    reject_encoded_window(granularity_reject_message());
                    _download_pieces.resize(piece_begin);
                    encoded = false;
                    break;
                }
                // A window with no region at all is a pure padding window (a slice gap
                // of a `Custom` layout): its bytes are published as zeros, which is
                // exactly what the external layout requires there.
                if (!queue_stage(begin, end - begin, end == size, piece_begin, piece_end)) {
                    _download_pieces.resize(piece_begin);
                    encoded = false;
                    break;
                }
                begin = end;
            }
        }
        if (!encoded) { rollback_request(); }
    }
    // End of the dispatch: every stage recorded above must be in flight before the
    // encoder returns, so this waits out a submission section another thread may
    // still own instead of leaving the stages `Pending` for a later flush.
    _drain_download_submissions_locked(lk);
    if (!callbacks.empty()) {
        // A user callback is a completion observation, so it runs on the publication
        // worker once every stage queued so far published - never inline here and never
        // under the stream lock.
        DownloadPublishOp op{};
        op.after_stages = _download_stages_queued;
        op.callbacks = std::move(callbacks);
        _download_publish_ops.emplace_back(std::move(op));
        _dl_cv.notify_all();
    }
    lk.unlock();
    _deliver_pending_errors();
}

void VkDStorageStream::dispatch(DStorageCommandList &&list) noexcept {
    // A stream carries exactly one direction: a download stream only ever records
    // device-to-host work, and the upload path below never sees a write command.
    if (_type == DStorageStreamType::Download) {
        _dispatch_download(std::move(list));
        return;
    }
    // `unique_lock` (not `lock_guard`): the collected error records are delivered
    // to the user callback only after the stream lock has been released.
    std::unique_lock lck{_mtx};
    // `cancel_requests()` may be called from any thread, so the filters are read as
    // a snapshot instead of through the stream lock.
    luisa::vector<CancelRule> cancel_rules;
    {
        std::lock_guard cancel_lock{_cancel_mtx};
        cancel_rules = _cancel_rules;
    }
    auto is_cancelled = [&cancel_rules](uint64_t tag) noexcept {
        for (auto const &rule : cancel_rules) {
            if ((tag & rule.mask) == rule.value) { return true; }
        }
        return false;
    };
    if (!valid()) [[unlikely]] {
        LUISA_ERROR_WITH_LOCATION(
            "Vulkan DirectStorage fallback stream is invalid "
            "(neither a transfer queue nor an internal COPY stream is usable).");
    }
    // Take ownership of the batch: the incoming list must end up empty
    // (`CommandList::~CommandList` asserts that it was committed or emptied),
    // and the commands must stay alive until they have been recorded - directly on
    // the transfer queue, or by `Stream::dispatch` on the internal COPY stream.
    auto commands = list.steal_commands();
    auto callbacks = list.steal_callbacks();
    // ---- validation only (pass 1) ------------------------------------------
    // Nothing is allocated here: the old fallback sized (and zero-initialised) a
    // per-dispatch scratch vector from this loop, up to 256 MiB of page faults per
    // dispatch even for requests that never touch a staging buffer.
    //
    // This pass also sums the bytes that will actually be staged, because the
    // parallel-staging decision is a property of the *batch* and not of a single
    // request - one integer add per command, and the decision then costs one compare
    // for the whole dispatch instead of one per request.
    size_t total_buffer_bytes = 0u;
    // Flatten the batch into a list of descriptors.  A single
    // `DStorageReadCommand` contributes one entry, a `DStorageReadBatchCommand`
    // one per request, so both forms share the whole pipeline below (and a
    // 4096-fragment batch costs exactly one allocation instead of 4096 command
    // objects).
    struct Item {
        DStorageReadCommand::Source const *source;
        DStorageReadCommand::Request const *request;
        DStorageCompression compression;
        /// True when the descriptor belongs to an `UnorderedDestinations` batch
        /// (the caller promised pairwise disjoint destination ranges).
        bool unordered;
        bool compressed;
        size_t source_size;
        size_t required;
        size_t transfer;
        /// `DStorageReadCommand::cancellation_tag()` /
        /// `DStorageReadBatchCommand::cancellation_tag()` of the descriptor.
        uint64_t cancellation_tag;
        /// True when this descriptor has to be dropped: it is cancelled by an
        /// active `cancel_requests()` filter, or the backend cannot serve it and
        /// an error handler turned the failure into a report.
        bool skip;
    };
    luisa::vector<Item> items;
    for (auto &command : commands) {
        luisa::visit(
            [&]<typename T>(T const &cmd) noexcept {
                if constexpr (std::is_same_v<T, DStorageReadCommand>) {
                    items.emplace_back(Item{
                        .source = &cmd.source(),
                        .request = &cmd.request(),
                        .compression = cmd.compression(),
                        .unordered = false,
                        .compressed = cmd.is_compressed(),
                        .source_size = cmd.source_size_bytes(),
                        .required = cmd.required_source_size_bytes(),
                        .transfer = cmd.effective_transfer_size(),
                        .cancellation_tag = cmd.cancellation_tag(),
                        .skip = false});
                } else if constexpr (std::is_same_v<T, DStorageReadBatchCommand>) {
                    auto unordered = cmd.unordered_destinations();
                    auto cancellation_tag = cmd.cancellation_tag();
                    for (auto &&desc : cmd.requests()) {
                        items.emplace_back(Item{
                            .source = &desc.source,
                            .request = &desc.request,
                            .compression = desc.compression,
                            .unordered = unordered,
                            .compressed = desc.is_compressed(),
                            .source_size = desc.source_size_bytes(),
                            .required = desc.required_source_size_bytes(),
                            .transfer = desc.effective_transfer_size(),
                            .cancellation_tag = cancellation_tag,
                            .skip = false});
                    }
                } else {
                    LUISA_ERROR_WITH_LOCATION(
                        "A write request cannot be submitted to an Upload stream; create a "
                        "Download stream for it.");
                }
            },
            command);
    }
for (auto &&item : items) {
        // Active `cancel_requests()` filters are applied here, before anything is
        // recorded: a cancelled request transfers nothing (DirectStorage leaves it
        // open whether a cancelled request completed, so the destination simply
        // keeps whatever it held).
        if (!cancel_rules.empty() && is_cancelled(item.cancellation_tag)) {
            item.skip = true;
            _report_error_locked(
                DStorageErrorCode::Cancelled, 0, item.cancellation_tag,
                luisa::format("DirectStorage request was cancelled "
                              "(tag {:#x} matched an active filter).",
                              item.cancellation_tag));
            continue;
        }
        if (item.compressed &&
            item.compression != DStorageCompression::GDeflate) [[unlikely]] {
            if (_has_error_handler.load(std::memory_order_acquire)) {
                item.skip = true;
                _report_error_locked(
                    DStorageErrorCode::Unsupported,
                    static_cast<int64_t>(luisa::to_underlying(item.compression)),
                    item.cancellation_tag,
                    luisa::format("The Vulkan DirectStorage fallback cannot decompress "
                                  "(got {}).",
                                  to_string(item.compression)));
                continue;
            }
            LUISA_ERROR_WITH_LOCATION(
                "The Vulkan DirectStorage fallback cannot decompress (got {}). "
                "Use DStorageCompression::None or DStorageCompression::GDeflate, or "
                "decompress on the CPU "
                "(Device::supports_dstorage_compression() reports the capability).",
                to_string(item.compression));
        }
        if (!item.compressed &&
            (luisa::holds_alternative<DStorageReadCommand::TextureRequest>(*item.request) ||
             luisa::holds_alternative<DStorageReadCommand::MultiSubresourceTextureRequest>(*item.request)) &&
            item.source_size < item.required) [[unlikely]] {
            LUISA_ERROR_WITH_LOCATION(
                "DStorage texture source is too small: {} byte(s) available, but the "
                "pitch-aligned layout needs {} byte(s). Lay out texture sources with "
                "dstorage_texture_row_pitch()/dstorage_texture_source_size(), or use a "
                "buffer destination.",
                item.source_size, item.required);
        }
        if (luisa::holds_alternative<DStorageReadCommand::BufferRequest>(*item.request)) {
            total_buffer_bytes += item.transfer;
        }
    }
    // One decision for the whole batch (see `kDefaultParallelKb`): a batch that stages
    // less than the threshold - e.g. the single 64 KiB request of `strict_ordered` -
    // never defers, so it pays nothing at all, while every fragment/multifile/large
    // batch (4 MiB .. 256 MiB of staged bytes) is always fanned out.  Per-request
    // thresholds could never do that: 1024 x 64 KiB in one dispatch is 64 MiB of work
    // and yet no single request was wide enough to reach the old threshold.
    bool const defer_copies =
        _copy_threads > 1u && _parallel_threshold != 0u &&
        total_buffer_bytes >= _parallel_threshold;
    // ---- adaptive submission granularity ----------------------------------
    // A batch that stages much less than one ring slot (e.g. 1024 x 4 KiB = 4 MiB into a
    // 4 MiB slot) used to fill the slot and submit it once, so its host fill and its DMA
    // never overlapped.  Where the split below cannot be observed, `flush_unit` lowers the
    // flush point so a partially filled slot is submitted while the host keeps filling the
    // next unit of the same slot; slot allocation, ring geometry, alignment, deferred-copy
    // materialisation, the flush/record/submit order and the retirement rules are
    // unchanged.
    //
    // The invariant: two copies issued by *different* submissions must never write the same
    // destination byte.  Vulkan orders the submissions of a queue, but overlapping
    // destination ranges across two submissions have no defined result, and
    // `order_overlapping_batch` can only serialise overlaps within one submission.
    //
    // So this conservative gate has to hold for the whole dispatch: every participating
    // request (not skipped/cancelled, non-zero transfer) is an uncompressed
    // `BufferRequest`; all of them address one destination buffer whose ranges are
    // ascending and pairwise disjoint; and (belt and braces) they carry one uniform
    // ordering promise - the disjointness proof already makes those flags unobservable, so
    // that check only keeps the accepted set small and reviewable.  Anything else keeps
    // `flush_unit == _slot_size`, i.e. the historical one-submission-per-slot behaviour
    // byte for byte.  The walk runs at the first slot acquisition (so a dispatch that
    // stages nothing never runs it) and is skipped when the unit would clamp to the slot
    // size; a rejected batch pays one O(items) walk and nothing else.
    size_t flush_unit = _slot_size;
    bool flush_unit_ready = false;
    // The unit is resolved at the first slot acquisition below, so a dispatch that
    // stages nothing (every zero-copy memory source, texture upload, mip chain or host
    // destination) never pays for the walk over the items.
    auto resolve_flush_unit = [&]() noexcept {
        flush_unit_ready = true;
        // Skipped when the computed share cannot be smaller than one slot, i.e. when
        // ceil(total / slots) >= slot size: the clamp would only return the slot size.  The
        // bound is exact (one byte less still rounds up to the slot size), and the product
        // cannot overflow (_ring_slot_count <= 16, _slot_size <= 16 MiB).
        if (total_buffer_bytes > _ring_slot_count * _slot_size - _ring_slot_count) { return; }
        uint64_t dst_handle = 0u;
        size_t dst_end = 0u;
        bool first = true;
        bool any_ordered = false;
        bool any_unordered = false;
        bool safe = total_buffer_bytes != 0u;
        for (auto &&item : items) {
            if (!safe) { break; }
            if (item.skip || item.transfer == 0u) { continue; }
            auto const *dst = luisa::get_if<DStorageReadCommand::BufferRequest>(&*item.request);
            // `effective_transfer_size()` is already clamped by the destination size, so these
            // two guards only reject a malformed request: `transfer <= size_bytes` is the
            // sane-size check, and the second one keeps `dst_end` below from wrapping for an
            // `offset_bytes` near `SIZE_MAX` (a wrapped `dst_end` would make the ascending test
            // accept two overlapping ranges).
            if (dst == nullptr || item.compressed ||
                item.transfer > dst->size_bytes ||
                dst->offset_bytes > std::numeric_limits<size_t>::max() - item.transfer) {
                safe = false;
                break;
            }
            if (first) {
                dst_handle = dst->handle;
                first = false;
            } else if (dst->handle != dst_handle || dst->offset_bytes < dst_end) {
                // A second destination buffer, or a range that starts before the end of
                // the previous one: two submissions could write the same bytes.
                safe = false;
                break;
            }
            dst_end = dst->offset_bytes + item.transfer;
            any_unordered = any_unordered || item.unordered;
            any_ordered = any_ordered || !item.unordered;
        }
        if (any_ordered && any_unordered) { safe = false; }
        if (safe) {
            // The dispatch's buffer bytes (including the ones served zero-copy, which is why
            // this can only be larger than the staged share) spread over the ring, rounded up
            // and 16-byte aligned, then clamped to [kMinAdaptiveFlushBytes, slot capacity].
            // Both roundings can only make the unit larger, i.e. more conservative; a batch
            // that reaches the slot size keeps full-slot submissions.
            auto const share = total_buffer_bytes / _ring_slot_count +
                               (total_buffer_bytes % _ring_slot_count != 0u ? 1u : 0u);
            flush_unit = std::clamp(vk_dstorage_detail::align_up(share, 16u),
                                    vk_dstorage_detail::kMinAdaptiveFlushBytes,
                                    _slot_size);
        }
    };
    // ---- host staging + command emission (pass 2) --------------------------
    // `_pending_copies` / `_copy_regions` are stream members: a batch of 1024
    // fragments must not grow two vectors per staged slot.
StagingSlot *cur_slot = nullptr;
    size_t slot_used = 0u;
    // `_reusable_decomp_scratch` is one buffer for the whole dispatch, so anything
    // staged from it has to be materialised before the next compressed payload
    // overwrites it.
    bool decomp_scratch_in_use = false;
    // Reports one recoverable failure and returns true when an error handler
    // turned it into a `DStorageErrorRecord` (the request is then skipped).  With
    // no handler installed the caller keeps the historical fatal diagnostic, so
    // the `--negative` fail-closed child test observes exactly the same message.
    auto report_or_fail = [&](DStorageErrorCode code, int64_t native_code,
                              uint64_t tag, luisa::string message) noexcept {
        if (!_has_error_handler.load(std::memory_order_acquire)) { return false; }
        _report_error_locked(code, native_code, tag, std::move(message));
        return true;
    };
    // Retain one zero-copy source per batch, collapsing consecutive duplicates so
    // 4096 fragments of one buffer retain it exactly once.  The reference is
    // handed to `_retired_sources` when `_flush_direct_copies` submits.
    auto retain_direct_file = [&](VkDStorageFile *file) noexcept {
        if (!_batch_direct_files.empty() && _batch_direct_files.back() == file) { return; }
        file->retain();
        _batch_direct_files.emplace_back(file);
    };
    auto retain_direct_pinned = [&](VkDStoragePinnedMemory *pinned) noexcept {
        if (!_batch_direct_pinned.empty() && _batch_direct_pinned.back() == pinned) { return; }
        pinned->retain();
        _batch_direct_pinned.emplace_back(pinned);
    };
    for (auto &&item : items) {
        if (item.skip) { continue; }
        if (decomp_scratch_in_use) {
            if (!_direct_copies.empty()) { _flush_direct_copies(nullptr); }
            if (cur_slot != nullptr && !_pending_copies.empty()) {
                _flush_slot(*cur_slot, slot_used, nullptr);
                cur_slot = nullptr;
                slot_used = 0u;
            }
            decomp_scratch_in_use = false;
        }
        auto transfer = item.transfer;
        if (transfer == 0u) { continue; }
        // `defer_copies` was decided once for the whole batch in pass 1 (see above).
        // Resolve the source once per command: a mapped file hands out a pointer
        // straight into the mapping, otherwise the (file, offset) pair is kept so
        // the bytes can be pulled into the slot on demand.
        VkDStorageFile *file = nullptr;
        /// Set for a `MemorySource`; the zero-copy path retains it.
        VkDStoragePinnedMemory *pinned = nullptr;
        size_t src_offset = 0u;
        const std::byte *src_ptr = nullptr;
        // Zero-copy source (an imported host buffer / mapped file), only used in
        // direct mode; `VK_NULL_HANDLE` keeps the request on the staging ring.
        VkBuffer src_vkbuf = VK_NULL_HANDLE;
        size_t src_vkbuf_offset = 0u;
        luisa::visit(
            [&]<typename T>(T const &src) {
                if constexpr (std::is_same_v<T, DStorageReadCommand::FileSource>) {
                    if (src.handle == luisa::compute::invalid_resource_handle) [[unlikely]] {
                        LUISA_ERROR_WITH_LOCATION(
                            "DStorage file source is invalid (the file failed to open).");
                    }
                    file = reinterpret_cast<VkDStorageFile *>(src.handle);
                    src_offset = src.offset_bytes;
                    if (src_offset > file->committed_size_bytes() ||
                        transfer > file->committed_size_bytes() - src_offset) [[unlikely]] {
                        LUISA_ERROR_WITH_LOCATION(
                            "Failed to read {} byte(s) at offset {} from '{}'.",
                            transfer, src_offset, file->path());
                    }
                    src_ptr = file->mapped_data() == nullptr ?
                                  nullptr :
                                  file->mapped_data() + src_offset;
                    if (file->imported_buffer().valid()) {
                        src_vkbuf = file->imported_buffer().vk_buffer();
                        src_vkbuf_offset = file->imported_buffer().base_offset() + src_offset;
                    }
                } else {
                    // The handle is the `VkDStoragePinnedMemory` that
                    // `pin_host_memory` allocated, so resolution is one
                    // dereference - no hash map, no spin lock, in both engines.
                    pinned = reinterpret_cast<VkDStoragePinnedMemory *>(src.handle);
                    if (pinned == nullptr) [[unlikely]] {
                        LUISA_ERROR_WITH_LOCATION(
                            "DStorage memory source is null (the pinned-memory handle "
                            "is invalid).");
                    }
                    if (src.offset_bytes > pinned->size_bytes() ||
                        src.size_bytes > pinned->size_bytes() - src.offset_bytes) [[unlikely]] {
                        LUISA_ERROR_WITH_LOCATION(
                            "DStorage memory source out of range: offset {} + size {} "
                            "exceeds the pinned range {}.",
                            src.offset_bytes, src.size_bytes, pinned->size_bytes());
                    }
                    src_ptr = pinned->host_ptr() + src.offset_bytes;
                    // A backend allocation (`allocate_host_memory()`) is a
                    // host-visible `VkBuffer` and therefore always DMA-ready, so
                    // it never goes through `VK_EXT_external_memory_host` nor the
                    // staging ring; a caller-pinned range only when the import
                    // succeeded.
                    src_vkbuf = pinned->native_vk_buffer();
                    if (src_vkbuf != VK_NULL_HANDLE) {
                        src_vkbuf_offset = pinned->native_vk_offset() + src.offset_bytes;
                        if (pinned->owned()) {
                            // The CPU filled the range through its mapping, so the
                            // writes have to be made device visible before the
                            // copy that reads them is recorded.
                            pinned->flush_host_range(src.offset_bytes, transfer);
                        }
                    }
                }
            },
*item.source);
    // ---- compressed sources ---------------------------------------------
    // The fallback decompresses on the CPU (there is no GPU decompressor): the
    // standard DirectStorage GDeflate stream is decoded once into a reusable
    // scratch and the request then continues exactly like an uncompressed one.
    if (item.compressed) {
        auto const *compressed_ptr = src_ptr;
        if (compressed_ptr == nullptr) {
            if (file == nullptr ||
                src_offset > file->committed_size_bytes() ||
                item.source_size > file->committed_size_bytes() - src_offset) [[unlikely]] {
                LUISA_ERROR_WITH_LOCATION(
                    "DStorage compressed source is out of range: offset {} + size {} "
                    "exceeds the file size.", src_offset, item.source_size);
            }
            _reusable_file_scratch.resize(item.source_size);
            if (!file->read(src_offset, item.source_size,
                            _reusable_file_scratch.data())) [[unlikely]] {
                if (report_or_fail(
                        DStorageErrorCode::IoError, 0, item.cancellation_tag,
                        luisa::format("Failed to read {} byte(s) at offset {} from '{}'.",
                                      item.source_size, src_offset, file->path()))) {
                    // Nothing of this request has been staged yet.
                    continue;
                }
                LUISA_ERROR_WITH_LOCATION(
                    "Failed to read {} byte(s) at offset {} from '{}'.",
                    item.source_size, src_offset, file->path());
            }
            compressed_ptr = _reusable_file_scratch.data();
        }
        size_t uncompressed_size = 0u;
        uint32_t num_tiles = 0u;
        if (!lc::dstorage_gdeflate::gdeflate_inspect(
                compressed_ptr, item.source_size, uncompressed_size, num_tiles)) [[unlikely]] {
            if (report_or_fail(
                    DStorageErrorCode::DecompressionError, 0, item.cancellation_tag,
                    luisa::format("Corrupt or truncated GDeflate payload ({} byte(s), "
                                  "{} tile(s)): the container header could not be parsed.",
                                  item.source_size, num_tiles))) {
                continue;
            }
            LUISA_ERROR_WITH_LOCATION(
                "Corrupt or truncated GDeflate payload ({} byte(s), {} tile(s)): the "
                "container header could not be parsed.", item.source_size, num_tiles);
        }
        bool const exact = luisa::holds_alternative<DStorageReadCommand::TextureRequest>(*item.request) ||
                           luisa::holds_alternative<DStorageReadCommand::MultiSubresourceTextureRequest>(*item.request) ||
                           luisa::holds_alternative<DStorageReadCommand::SparseTileRequest>(*item.request);
        if (exact ? uncompressed_size != item.required
                  : uncompressed_size > item.required) [[unlikely]] {
            if (report_or_fail(
                    DStorageErrorCode::DecompressionError, 0, item.cancellation_tag,
                    luisa::format("GDeflate payload mismatch: the stream holds {} "
                                  "uncompressed byte(s) in {} tile(s), but the request "
                                  "needs {}.",
                                  uncompressed_size, num_tiles, item.required))) {
                continue;
            }
            LUISA_ERROR_WITH_LOCATION(
                "GDeflate payload mismatch: the stream holds {} uncompressed byte(s) in "
                "{} tile(s), but the request needs {}.", uncompressed_size, num_tiles,
                item.required);
        }
        _reusable_decomp_scratch.resize(uncompressed_size);
        lc::dstorage_gdeflate::GDeflateParallelFor parallel_for;
        if (num_tiles > 1u && _copy_threads > 1u) {
            parallel_for = [threads = _copy_threads](
                               uint32_t tile_count,
                               std::function<void(uint32_t)> const &body) {
                vk_dstorage_detail::dstorage_parallel_for(tile_count, threads, body);
            };
        }
        size_t produced = 0u;
        if (!lc::dstorage_gdeflate::gdeflate_decompress(
                compressed_ptr, item.source_size, _reusable_decomp_scratch.data(),
                uncompressed_size, produced,
                parallel_for ? &parallel_for : nullptr)) [[unlikely]] {
            if (report_or_fail(
                    DStorageErrorCode::DecompressionError, 0, item.cancellation_tag,
                    luisa::format("Failed to decompress a GDeflate payload of {} byte(s) "
                                  "({} tile(s), {} byte(s) expected).",
                                  item.source_size, num_tiles, uncompressed_size))) {
                continue;
            }
            LUISA_ERROR_WITH_LOCATION(
                "Failed to decompress a GDeflate payload of {} byte(s) ({} tile(s), "
                "{} byte(s) expected).", item.source_size, num_tiles, uncompressed_size);
        }
        src_ptr = _reusable_decomp_scratch.data();
        file = nullptr;
        src_vkbuf = VK_NULL_HANDLE;
        transfer = uncompressed_size;
        decomp_scratch_in_use = true;
    }
    luisa::visit(
            [&]<typename T>(T const &dst) {
                if constexpr (std::is_same_v<T, DStorageReadCommand::BufferRequest>) {
                    if (_direct_mode && src_vkbuf != VK_NULL_HANDLE) {
                        // Zero-copy: the imported host buffer / mapped file is the
                        // copy source, so the bytes never touch the staging ring.
                        // Anything staged so far is submitted first to keep the
                        // command order of the batch.
                        if (cur_slot != nullptr && !_pending_copies.empty()) {
                            _flush_slot(*cur_slot, slot_used, nullptr);
                            cur_slot = nullptr;
                            slot_used = 0u;
                        }
                        if (!_direct_copies.empty() &&
                            _direct_copies.back().unordered == item.unordered &&
                            _direct_copies.back().src_buffer == src_vkbuf &&
                            _direct_copies.back().dst_handle == dst.handle &&
                            _direct_copies.back().src_offset + _direct_copies.back().size ==
                                src_vkbuf_offset &&
                            _direct_copies.back().dst_offset + _direct_copies.back().size ==
                                dst.offset_bytes) {
                            _direct_copies.back().size += transfer;
                        } else {
                            _direct_copies.emplace_back(DirectCopy{
                                .src_buffer = src_vkbuf,
                                .dst_handle = dst.handle,
                                .src_offset = src_vkbuf_offset,
                                .dst_offset = dst.offset_bytes,
                                .size = transfer,
                                .unordered = item.unordered});
                        }
                        // The GPU reads this source asynchronously: hold one
                        // reference per batch so the caller may destroy its
                        // `DStorageFile` / `DStorageHostMemory` right away.
                        if (file != nullptr) {
                            retain_direct_file(file);
                        } else if (pinned != nullptr) {
                            retain_direct_pinned(pinned);
                        }
                    } else {
                        if (!_direct_copies.empty()) {
                            // Preserve the batch's command order: earlier zero-copy
                            // transfers are submitted before this staged request.
                            _flush_direct_copies(nullptr);
                        }
                        size_t consumed = 0u;
                        while (consumed < transfer) {
                            if (cur_slot == nullptr) {
                                // Resolve the adaptive flush unit before the first slot
                                // of this dispatch is taken: from here on `unit_end` in
                                // this loop may lower the flush point below the slot size.
                                if (!flush_unit_ready) { resolve_flush_unit(); }
                                cur_slot = &_acquire_slot();
                                slot_used = 0u;
                            }
                            // Chunks of the same request stay contiguous in the slot so
                            // they merge into a single native copy; a chunk that starts a
                            // new copy is 16-byte aligned and padded away from the
                            // previous one.
                            bool contiguous =
                                !_pending_copies.empty() &&
                                _pending_copies.back().dst_handle == dst.handle &&
                                _pending_copies.back().dst_offset + _pending_copies.back().size ==
                                    dst.offset_bytes + consumed;
                            size_t write_off = contiguous ?
                                                   slot_used :
                                                   vk_dstorage_detail::align_up(slot_used, 16u);
                            if (write_off >= cur_slot->capacity) {
                                _flush_slot(*cur_slot, slot_used, nullptr);
                                cur_slot = &_acquire_slot();
                                slot_used = 0u;
                                write_off = 0u;
                                contiguous = false;// the flushed copies are gone
                            }
                            // End of the submission unit this write belongs to: the slot capacity
                            // (historical cadence), or the next multiple of `flush_unit` above
                            // `write_off` after the gate accepted the batch.  Units are numbered from the
                            // slot start, so the cadence cannot drift; the last unit is the short one and is
                            // submitted by the full-slot flush below.  `write_off` is below capacity here and
                            // `flush_unit <= capacity`, so the value cannot overflow and is always greater
                            // than `write_off` (a take is never 0, so the loop always progresses).
                            auto const unit_end =
                                flush_unit >= cur_slot->capacity ?
                                    cur_slot->capacity :
                                    std::min(cur_slot->capacity,
                                             (write_off / flush_unit + 1u) * flush_unit);
                            auto space = std::min(cur_slot->capacity - write_off,
                                                  unit_end - write_off);
                            auto take = std::min(transfer - consumed, space);
                            auto *dst_ptr = static_cast<std::byte *>(
                                                cur_slot->buffer->mapped_ptr()) +
                                            write_off;
                            bool const defer_file_read =
                                src_ptr == nullptr && defer_copies && file != nullptr &&
                                file->has_concurrent_reader();
                            if (src_ptr != nullptr && !defer_copies) {
                                std::memcpy(dst_ptr, src_ptr + consumed, take);
                            } else if (src_ptr != nullptr) {
                                // Defer the host copy.  Everything staged into this slot is
                                // copied in one (optionally multi-threaded) pass by
                                // `_materialize_slot_copies`, which is what lets a 4 MiB
                                // slot be filled by several cores at once.
                                auto const *chunk_src = src_ptr + consumed;
                                if (!_slot_copies.empty() &&
                                    _slot_copies.back().src + _slot_copies.back().size == chunk_src &&
                                    _slot_copies.back().dst_off + _slot_copies.back().size == write_off) {
                                    _slot_copies.back().size += take;
                                } else {
                                    _slot_copies.emplace_back(
                                        vk_dstorage_detail::StagingCopyTask{
                                            chunk_src, nullptr, 0u, item.cancellation_tag,
                                            write_off, take});
                                }
                                _slot_copy_bytes += take;
                            } else if (defer_file_read) {
                                // Defer the unmapped file read so the worker pool fans the
                                // staging fill across independent handles.
                                auto const chunk_file_offset =
                                    static_cast<uint64_t>(src_offset + consumed);
                                if (!_slot_copies.empty() &&
                                    _slot_copies.back().file == file &&
                                    _slot_copies.back().cancellation_tag == item.cancellation_tag &&
                                    _slot_copies.back().file_offset + _slot_copies.back().size ==
                                        chunk_file_offset &&
                                    _slot_copies.back().dst_off + _slot_copies.back().size ==
                                        write_off) {
                                    _slot_copies.back().size += take;
                                } else {
                                    _slot_copies.emplace_back(
                                        vk_dstorage_detail::StagingCopyTask{
                                            nullptr, file, chunk_file_offset,
                                            item.cancellation_tag, write_off, take});
                                }
                                _slot_copy_bytes += take;
                            } else if (!file->read(src_offset + consumed, take, dst_ptr)) [[unlikely]] {
                                // Unmapped file: a positional read has to write the bytes itself, and
                                // it runs on this thread, so no worker ever races with it (the slot is
                                // not published before the flush that materialises the deferred copies).
                                if (report_or_fail(
                                        DStorageErrorCode::IoError, 0, item.cancellation_tag,
                                        luisa::format("Failed to read {} byte(s) at offset {} from '{}'.",
                                                      take, src_offset + consumed, file->path()))) {
                                    // The chunks recorded so far stay valid; the failing one and the
                                    // rest of them are dropped.
                                    break;
                                }
                                LUISA_ERROR_WITH_LOCATION(
                                    "Failed to read {} byte(s) at offset {} from '{}'.",
                                    take, src_offset + consumed, file->path());
                            }
                            if (contiguous) {
                                _pending_copies.back().size += take;
                            } else {
                                _pending_copies.emplace_back(CoalescedCopy{
                                    .dst_handle = dst.handle,
                                    .src_offset = write_off,
                                    .dst_offset = dst.offset_bytes + consumed,
                                    .size = take});
                            }
                            slot_used = write_off + take;
                            consumed += take;
                            if (slot_used >= cur_slot->capacity) {
                                // Submit while the host still has to fill the next slot:
                                // this is what turns the fallback into a pipeline.
                                _flush_slot(*cur_slot, slot_used, nullptr);
                                cur_slot = nullptr;
                                slot_used = 0u;
                            } else if (slot_used >= unit_end) {
                                // Adaptive flush of a partially filled slot (only
                                // reachable while `flush_unit < capacity`): submit this
                                // unit and keep the slot, so its DMA overlaps the host
                                // fill of the next unit.  `slot_used` stays monotone and
                                // the next write starts at or after `unit_end`, so the new
                                // bytes never overlap the ones just submitted; the slot is
                                // handed out again only after the last submission that
                                // read it retired (`_acquire_slot`), and the final partial
                                // unit of the dispatch is flushed by the
                                // `cur_slot != nullptr && !_pending_copies.empty()` tail below.
                                _flush_slot(*cur_slot, slot_used, nullptr);
                            }
                        }
                    }
                } else if constexpr (std::is_same_v<T, DStorageReadCommand::TextureRequest>) {
                    // Strict command order: everything staged before this upload is
                    // submitted first (directly on the transfer queue in direct mode),
                    // and the upload then runs on the internal COPY stream, which
                    // submits on that very same `VkQueue`.
                    if (cur_slot != nullptr) {
                        _flush_slot(*cur_slot, slot_used, nullptr);
                        cur_slot = nullptr;
                        slot_used = 0u;
                    }
                    if (!_direct_copies.empty()) {
                        _flush_direct_copies(nullptr);
                    }
                    auto offset = uint3{dst.offset[0], dst.offset[1], dst.offset[2]};
                    auto region = uint3{dst.size[0], dst.size[1], dst.size[2]};
                    LUISA_VERBOSE("VK DStorage texture upload: level={}, offset=({},{},{}), size=({},{},{}), transfer={}.",
                                  dst.level, offset.x, offset.y, offset.z,
                                  region.x, region.y, region.z, transfer);
// Explicit source layout: only the effective row/slice pitches decide
    // whether a repack is needed, so a `Tight` source is uploaded with zero
    // CPU repacking and a `Custom` one honours the caller's pitches.
    auto tight_row = dstorage_texture_tight_row_pitch(dst.storage, region.x);
    auto block_rows = dstorage_texture_row_count(dst.storage, region.y);
    auto eff_row = dstorage_texture_effective_row_pitch(
        dst.storage, region.x, dst.layout, dst.row_pitch_bytes);
    auto eff_slice = dstorage_texture_effective_slice_pitch(
        dst.storage, region.xy(), dst.layout, dst.row_pitch_bytes, dst.slice_pitch_bytes);
    const std::byte *tex_src = src_ptr;
                    if (tex_src == nullptr) {
                        // The upload path reads host memory while recording, so the
                        // bytes are pulled into the reusable scratch first.  The
                        // scratch may be reused right after `Stream::dispatch`
                        // returns because it copies texture data into its own upload
                        // allocation synchronously.
                        _reusable_file_scratch.resize(transfer);
                        if (!file->read(src_offset, transfer,
                                        _reusable_file_scratch.data())) [[unlikely]] {
                            if (report_or_fail(
                                    DStorageErrorCode::IoError, 0, item.cancellation_tag,
                                    luisa::format("Failed to read {} byte(s) at offset {} from '{}'.",
                                                  transfer, src_offset, file->path()))) {
                                // Nothing of this upload has been recorded yet.
                                return;
                            }
                            LUISA_ERROR_WITH_LOCATION(
                                "Failed to read {} byte(s) at offset {} from '{}'.",
                                transfer, src_offset, file->path());
                        }
                        tex_src = _reusable_file_scratch.data();
                        tex_src = _reusable_file_scratch.data();
                    }
const void *data = tex_src;
    if (eff_row != tight_row || eff_slice != tight_row * block_rows) {
        // The VK upload path expects tightly packed rows, so a padded
        // (`RowPitchAligned256`) or strided (`Custom`) source is repacked into a
        // reused (not per-dispatch) scratch.  A block-compressed region has one
        // source row per *block* row, so the walk is in block rows (BC1..BC7 /
        // ASTC_4x4 pack 4 texel rows into one, ASTC up to 12) - iterating texel
        // rows here would read far past the padded source.
        _reusable_tight_scratch.resize(pixel_storage_size(dst.storage, region));
        vk_dstorage_detail::dstorage_repack_tight_rows(
            tex_src, _reusable_tight_scratch.data(), dst.storage, region,
            tight_row, eff_row, eff_slice);
        data = _reusable_tight_scratch.data();
    }

                    auto *upload_stream = _ensure_copy_stream();
                    if (upload_stream == nullptr) [[unlikely]] {
                        LUISA_ERROR_WITH_LOCATION(
                            "Vulkan DirectStorage fallback cannot upload a texture: "
                            "its internal COPY stream could not be created.");
                    }
                    // Forward any active or pending waits to the COPY stream on the
                    // GPU so texture uploads observe prior `wait()` calls without
                    // stalling the host.
                    _refresh_wait_chain();
                    if (!_active_ext_waits.empty()) {
                        _forward_waits_to_copy_stream(upload_stream, _active_ext_waits);
                    }
                    if (!_pending_waits.empty()) {
                        _forward_waits_to_copy_stream(upload_stream, _pending_waits);
                        _pending_waits.clear();
                    }
                    luisa::vector<luisa::unique_ptr<Command>> upload_cmds;
                    upload_cmds.emplace_back(luisa::make_unique<TextureUploadCommand>(
                        dst.handle, dst.storage, dst.level, region, data, offset));
                    // Throttled like any other batch: a texture upload does not own a
                    // staging slot, so only the stream-wide in-flight bound keeps a
                    // long list of uploads from growing without limit.
                    _copy_stream_dirty.store(true, std::memory_order_release);
                    upload_stream->dispatch(
                        vstd::span<const luisa::unique_ptr<Command>>{
                            upload_cmds.data(), upload_cmds.size()},
                        {}, {}, /*inqueue_limit=*/true);
} else if constexpr (std::is_same_v<T, DStorageReadCommand::MultiSubresourceTextureRequest>) {
        // A mip chain is lowered into one upload per level, all recorded into a
        // single COPY-stream submission so the batch keeps one submission and one
        // fence (the source packs the mips back to back, see
        // `dstorage_multi_subresource_source_size`).
        if (cur_slot != nullptr) {
            _flush_slot(*cur_slot, slot_used, nullptr);
            cur_slot = nullptr;
            slot_used = 0u;
        }
        if (!_direct_copies.empty()) {
            _flush_direct_copies(nullptr);
        }
        auto base = uint3{dst.base_size[0], dst.base_size[1], dst.base_size[2]};
        auto levels = luisa::vector<uint3>{};
        auto const end_level = dst.first_level + dst.level_count;
        size_t tight_chain_bytes = 0u;
        for (auto level = dst.first_level; level < end_level; level++) {
            auto shift = level >= 32u ? 31u : level;
            auto mip = uint3{std::max<uint32_t>(base.x >> shift, 1u),
                             std::max<uint32_t>(base.y >> shift, 1u),
                             std::max<uint32_t>(base.z >> shift, 1u)};
            levels.emplace_back(mip);
            tight_chain_bytes += pixel_storage_size(dst.storage, mip);
        }
        auto const *chain_src = src_ptr;
        if (chain_src == nullptr) {
            _reusable_file_scratch.resize(transfer);
            if (!file->read(src_offset, transfer,
                            _reusable_file_scratch.data())) [[unlikely]] {
                if (report_or_fail(
                        DStorageErrorCode::IoError, 0, item.cancellation_tag,
                        luisa::format("Failed to read {} byte(s) at offset {} from '{}'.",
                                      transfer, src_offset, file->path()))) {
                    // Nothing of this chain has been recorded yet.
                    return;
                }
                LUISA_ERROR_WITH_LOCATION(
                    "Failed to read {} byte(s) at offset {} from '{}'.",
                    transfer, src_offset, file->path());
            }
            chain_src = _reusable_file_scratch.data();
        }
        // Check whether every mip level is already tightly packed: if so, upload
        // directly from `chain_src` with zero extra allocation or memcpy.
        bool needs_repack = false;
        for (auto const &mip : levels) {
            auto tight_row = dstorage_texture_tight_row_pitch(dst.storage, mip.x);
            auto mip_block_rows = dstorage_texture_row_count(dst.storage, mip.y);
            auto eff_row = dstorage_texture_effective_row_pitch(
                dst.storage, mip.x, dst.layout);
            auto eff_slice = dstorage_texture_effective_slice_pitch(
                dst.storage, mip.xy(), dst.layout);
            if (eff_row != tight_row || eff_slice != tight_row * mip_block_rows) {
                needs_repack = true;
                break;
            }
        }
        luisa::vector<std::byte> tight_chain;
        if (needs_repack) {
            luisa::vector_resize(tight_chain, tight_chain_bytes);
        }
        size_t chain_offset = 0u;
        size_t consumed = 0u;
        luisa::vector<luisa::unique_ptr<Command>> upload_cmds;
        upload_cmds.reserve(levels.size());
        for (auto i = size_t{0u}; i < levels.size(); i++) {
            auto mip = levels[i];
            auto level = dst.first_level + static_cast<uint32_t>(i);
            auto mip_bytes = pixel_storage_size(dst.storage, mip);
            auto const *mip_src = chain_src + consumed;
            const void *upload_ptr = mip_src;
            if (needs_repack) {
                auto tight_row = dstorage_texture_tight_row_pitch(dst.storage, mip.x);
                auto mip_block_rows = dstorage_texture_row_count(dst.storage, mip.y);
                auto eff_row = dstorage_texture_effective_row_pitch(
                    dst.storage, mip.x, dst.layout);
                auto eff_slice = dstorage_texture_effective_slice_pitch(
                    dst.storage, mip.xy(), dst.layout);
                auto *mip_dst = tight_chain.data() + chain_offset;
                if (eff_row == tight_row && eff_slice == tight_row * mip_block_rows) {
                    std::memcpy(mip_dst, mip_src, mip_bytes);
                } else {
                    vk_dstorage_detail::dstorage_repack_tight_rows(
                        mip_src, mip_dst, dst.storage, mip, tight_row, eff_row, eff_slice);
                }
                upload_ptr = mip_dst;
                chain_offset += mip_bytes;
            }
            upload_cmds.emplace_back(luisa::make_unique<TextureUploadCommand>(
                dst.handle, dst.storage, level, mip, upload_ptr, uint3{0u, 0u, 0u}));
            consumed += dstorage_texture_source_size(dst.storage, mip, dst.layout);
        }
        auto *upload_stream = _ensure_copy_stream();
        if (upload_stream == nullptr) [[unlikely]] {
            LUISA_ERROR_WITH_LOCATION(
                "Vulkan DirectStorage fallback cannot upload a texture: its "
                "internal COPY stream could not be created.");
        }
        _refresh_wait_chain();
        if (!_active_ext_waits.empty()) {
            _forward_waits_to_copy_stream(upload_stream, _active_ext_waits);
        }
        if (!_pending_waits.empty()) {
            _forward_waits_to_copy_stream(upload_stream, _pending_waits);
            _pending_waits.clear();
        }
        _copy_stream_dirty.store(true, std::memory_order_release);
        upload_stream->dispatch(
            vstd::span<const luisa::unique_ptr<Command>>{
                upload_cmds.data(), upload_cmds.size()},
            {}, {}, /*inqueue_limit=*/true);

                } else if constexpr (std::is_same_v<T, DStorageReadCommand::SparseTileRequest>) {
                    LUISA_ERROR_WITH_LOCATION(
                        "The Vulkan DirectStorage fallback does not support SparseTileRequest: "
                        "sparse (64 KiB tiled) resources need VK_EXT_sparse_memory support that "
                        "the fallback does not implement.");
                } else {// MemoryRequest
                    // Host-side destination: CPU writes `dst.data`, so any pending
                    // device wait must complete before overwriting host memory.
                    if (_direct_mode && _wait_chain_fence != 0u) {
                        _wait_timeline_sem(_wait_chain_fence);
                        _wait_chain_fence = 0u;
                        _active_ext_waits.clear();
                    }
                    _drain_pending_waits_on_host();
                    if (src_ptr != nullptr) {
                        std::memcpy(dst.data, src_ptr, transfer);
                    } else if (!file->read(src_offset, transfer, dst.data)) [[unlikely]] {
                        if (report_or_fail(
                                DStorageErrorCode::IoError, 0, item.cancellation_tag,
                                luisa::format("Failed to read {} byte(s) at offset {} from '{}'.",
                                              transfer, src_offset, file->path()))) {
                            return;
                        }
                        LUISA_ERROR_WITH_LOCATION(
                            "Failed to read {} byte(s) at offset {} from '{}'.",
                            transfer, src_offset, file->path());
                    }
                }
            },
            *item.request);
    }
    // The callbacks of this batch ride along with the last staged copies, so they
    // run once every byte of the batch has landed on the device.
    if (!_direct_copies.empty()) {
        _flush_direct_copies(&callbacks);
    }
    if (cur_slot != nullptr && !_pending_copies.empty()) {
        _flush_slot(*cur_slot, slot_used, &callbacks);
    }
    if (!callbacks.empty()) {
        // Either nothing needed staging (host-only requests, zero-length reads) or
        // the last staged batch was already submitted; the callbacks must still run
        // after every byte of this batch has landed on the device.
        if (_direct_mode) {
            // No submission of this batch is left to carry them, so the direct
            // timeline (plus the COPY stream, if it was used before) is drained
            // instead of paying for an empty submission.
            _run_callbacks_after_drain(callbacks);
        } else if (auto *stream = _ensure_copy_stream()) {
            // An empty batch on the same stream still runs the callbacks in strict
            // stream order.
            luisa::vector<luisa::unique_ptr<Command>> empty_cmds;
            _copy_stream_dirty.store(true, std::memory_order_release);
            stream->dispatch(
                vstd::span<const luisa::unique_ptr<Command>>{
                    empty_cmds.data(), empty_cmds.size()},
                std::move(callbacks), {}, /*inqueue_limit=*/false);
        } else {
            for (auto &callback : callbacks) { callback(); }
            callbacks.clear();
        }
    }
    // The stream lock is released before any user code runs: an error handler may
    // call back into the device (poll another stream, queue more work, ...)
    // without deadlocking against the stream that reported the failure.
    lck.unlock();
    _deliver_pending_errors();
}

// ---------------------------------------------------------------------------
// VkDStorageState
// ---------------------------------------------------------------------------

VkDStorageState::~VkDStorageState() noexcept {
    // DStorage streams are normally destroyed by `DStorageStream` (which calls
    // `Device::destroy_dstorage_stream`); ~Device has a safety net for survivors.
    // Detach whatever is still registered, so a later `~VkDStorageStream` never
    // calls back into this dead device state. Holding
    // `_streams_mtx` across `detach_ext()` (which takes the stream's `_mtx`)
    // follows the `_streams_mtx` -> `_mtx` lock order; see `_streams_mtx`.
    std::lock_guard lck{_streams_mtx};
    for (auto *stream : _streams) {
        stream->detach_ext();
    }
    _streams.clear();
}

void VkDStorageState::register_stream(VkDStorageStream *stream) noexcept {
    std::lock_guard lck{_streams_mtx};
    _streams.emplace_back(stream);
}

void VkDStorageState::unregister_stream(VkDStorageStream *stream) noexcept {
    std::lock_guard lck{_streams_mtx};
    for (auto iter = _streams.begin(); iter != _streams.end(); ++iter) {
        if (*iter == stream) {
            _streams.erase(iter);
            return;
        }
    }
}

void VkDStorageState::drain_all_stream_timelines() noexcept {
    // Holding `_streams_mtx` across `drain_timeline()` (which takes the
    // stream's `_mtx`) is the documented `_streams_mtx` -> `_mtx` lock order,
    // and the stream cannot die underneath this loop: `~VkDStorageStream`
    // blocks in `unregister_stream()` - before touching any of its own state -
    // until this lock is released.
    std::lock_guard lck{_streams_mtx};
    for (auto *stream : _streams) {
        stream->drain_timeline();
    }
}

ResourceCreationInfo VkDStorageState::create_stream_handle(const DStorageStreamOption &option) noexcept {
    // One staging copy pool per device, created with the first stream and shared by
    // all of them.  Its worker threads are still started lazily, by the first slot that
    // is actually wide enough to fan out.  `_pool_mtx` makes the lazy creation safe
    // when two DStorage streams are created from two threads at once (otherwise both
    // would build a pool and one of them would leak a worker set).
    std::shared_ptr<vk_dstorage_detail::CopyWorkerPool> pool;
    {
        std::lock_guard pool_lock{_pool_mtx};
        if (_copy_pool == nullptr) {
            // `configure().io_threads` overrides the environment default, but
            // only for the pool created *after* the configuration was applied
            // (the pool is device-wide and outlives every individual stream).
            auto threads = _configured_io_threads > 0u
                               ? _configured_io_threads
                               : vk_dstorage_detail::copy_threads_from_env();
            _copy_pool = std::make_shared<vk_dstorage_detail::CopyWorkerPool>(threads);
        }
        pool = _copy_pool;
    }
    // A stream option that leaves the value at its default follows
    // `configure().staging_buffer_size`; an explicit per-stream value wins.
    auto staging_buffer_size = option.staging_buffer_size;
    if (_configured &&
        option.staging_buffer_size == DStorageStreamOption::default_staging_buffer_size) {
        staging_buffer_size = _configured_staging_buffer_size;
    }
    // The *resolved* value is forwarded: without it a
    // `configure(DStorageConfig{.staging_buffer_size = N})` followed by a stream with
    // the default option silently kept the 64 MiB default ring while reporting N (a
    // regression of the legacy upload geometry).  A `Download` stream ignores it for
    // its own readback ring and only uses the direction/`download_*` fields.
    auto resolved_option = option;
    resolved_option.staging_buffer_size = staging_buffer_size;
    auto *stream = new VkDStorageStream{
        _device, this, resolved_option, std::move(pool)};
    if (stream->is_download()) {
        if (option.download_file_io_mode == DStorageFileIOMode::Native) {
            // Fail closed instead of silently staging a caller who demanded native I/O.
            LUISA_WARNING_WITH_LOCATION(
                "Vulkan DirectStorage has no native GPU-to-file write path, so a "
                "download stream with file_io_mode = Native is rejected.");
            delete stream;
            return ResourceCreationInfo::make_invalid();
        }
        if (option.require_hardware_direct_io) {
            LUISA_WARNING_WITH_LOCATION(
                "Vulkan DirectStorage cannot prove hardware-direct download I/O; "
                "require_hardware_direct_io is rejected.");
            delete stream;
            return ResourceCreationInfo::make_invalid();
        }
    }
    if (!stream->valid()) [[unlikely]] {
        delete stream;
        return ResourceCreationInfo::make_invalid();
    }
    register_stream(stream);
    // The device registers the handle in `Device::create_dstorage_stream()`; the
        // state only keeps the drain list, so a teardown never double-owns a stream.
    // A download stream reports its *readback* geometry: it owns no upload ring, so
    // logging the upload ring geometry would describe memory that does not exist.
    if (stream->is_download()) {
        LUISA_INFO(
            "Vulkan DirectStorage download stream created on {}, download_ring = {} x "
            "{} byte(s) ({} byte(s)), queue_capacity = {}, publication_workers = 1, "
            "host_import = {}, source hint = {}.",
            stream->uses_direct_transfer() ?
                "the device transfer queue (direct buffer path) + the internal COPY "
                "stream (image path)" :
                "the internal COPY stream",
            stream->download_slot_count(), stream->download_chunk_bytes(),
            stream->download_budget_bytes(), stream->download_queue_capacity(),
            _device->external_memory_host_enabled() &&
                    vk_dstorage_detail::host_import_enabled_from_env() ?
                "on" :
                "off",
            to_string(option.source));
    } else {
        LUISA_INFO(
            "Vulkan DirectStorage stream created: host-staged reads on {}, "
            "staging_buffer_size = {} byte(s), ring = {} x {} byte(s), "
            "sync_spin_us = {}, staging_mem = {}, copy_threads = {} (>= {} byte(s)), "
            "host_import = {}, host_marker = {}, source hint = {}.",
            stream->uses_direct_transfer() ?
                "the device transfer queue (direct vkQueueSubmit2 path)" :
                "an internal COPY stream",
            staging_buffer_size,
            stream->ring_slot_count(), stream->slot_size(),
            stream->sync_spin_us(),
            stream->staging_memory_mode_name(),
            stream->copy_threads(), stream->parallel_threshold_bytes(),
            _device->external_memory_host_enabled() &&
                    vk_dstorage_detail::host_import_enabled_from_env() ?
                "on" :
                "off",
            stream->uses_host_marker() ? "on" : "off",
            to_string(option.source));
    }
    ResourceCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(stream);
    info.native_handle = stream->queue();
    return info;
}

bool VkDStorageState::configure(const DStorageConfig &config) noexcept {
    // The host-staged fallback has no process-global state to latch, so a
    // re-configuration is accepted: it only affects the streams (and the copy
    // pool, while it does not exist yet) created afterwards.
    std::lock_guard pool_lock{_pool_mtx};
    _configured = true;
    _configured_staging_buffer_size = config.staging_buffer_size;
    _configured_io_threads = config.io_threads;
    if (config.supports_hdd) {
        LUISA_VERBOSE("Vulkan DirectStorage fallback: supports_hdd is accepted as a "
                      "hint, the host-staged ring already reads sequentially.");
    }
    if (config.disable_gpu_decompression) {
        LUISA_VERBOSE("Vulkan DirectStorage fallback: disable_gpu_decompression is a "
                      "no-op, the backend never decompresses.");
    }
    return true;
}

DStorageCapabilities VkDStorageState::query_capabilities() const noexcept {
    DStorageCapabilities caps{};
// `None` and `GDeflate`: the standard DirectStorage wire format is decoded
        // on the CPU.
        caps.supported_compressions =
            (1u << luisa::to_underlying(DStorageCompression::None)) |
            (1u << luisa::to_underlying(DStorageCompression::GDeflate));
    caps.effective_staging_buffer_size =
        _configured ? _configured_staging_buffer_size
                    : DStorageStreamOption::default_staging_buffer_size;
// A compressed payload is decoded on the CPU, so only the 16-bit tile count of
        // the container bounds it.
        caps.max_compressed_request_bytes =
            lc::dstorage_gdeflate::tile_size * 0xFFFFu;
    // No native queue to size.
    caps.max_queue_capacity = 0u;
    caps.file_offset_alignment = 1u;
    // A caller-pinned range is only imported zero-copy when it honours the
    // device's minimum imported-host-pointer alignment; below that it still
    // works, it just goes through the staging ring.
    caps.host_memory_alignment = std::max<size_t>(
        4096u, static_cast<size_t>(_device->min_imported_host_pointer_alignment()));
    caps.preferred_texture_row_pitch = 1u;
    caps.hardware_direct_io = false;
    caps.gpu_decompression = false;
caps.supports_sparse_texture = false;
        // A mip chain is lowered into one texture upload per level.
        caps.supports_multi_subresource = true;
    // `allocate_host_memory()` is backed by a real host-visible VkBuffer.
    caps.supports_host_allocation = true;
    // The only upload route this backend has *is* the documented host-staged one
    // (staging ring + worker reads/positional reads feeding the transfer queue),
    // so a forced upload `HostStaged` is honest here.  `Native` stays unsupported
    // and is rejected by the capability guard.
    caps.supports_upload_host_staged_io = true;
    // ---- download direction ------------------------------------------------
    // A `Download` stream is the staged readback engine: the GPU copies into a bounded
    // host-visible ring and the completion worker performs the positional file
    // writes / raw memcpys.  Vulkan has no portable GPU-to-file write, so the native
    // and hardware-direct download claims stay false even though the staged route is
    // fully functional.
    // The upload direction is an explicit capability now; the compression mask
    // above is its only codec source.
    caps.supports_upload = true;
    caps.supports_download = true;
    caps.supports_native_file_download = false;
    caps.supports_native_file_upload = false;
    caps.download_hardware_direct_io = false;
    caps.upload_hardware_direct_io = false;
    // A backend-owned (or successfully imported) host range is written by the copy
    // itself (`vkCmdCopyBuffer` into its own `VkBuffer`), which is exactly the
    // zero-copy guarantee; a raw/pageable pointer still goes through the ring.
    // Backend-owned host allocations are always natively DMA-visible; an imported
    // caller range is only usable when `VK_EXT_external_memory_host` accepted it, and
    // the encoder falls back to the ring for the ranges it did not.
    //
    // The route needs the *direct* engine (only it can target an arbitrary
    // `VkBuffer`), so the escape hatch that forces the COPY-stream engine must not
    // leave a zero-copy claim behind: under `LUISA_VK_DSTORAGE_DIRECT=0` every host
    // destination is staged, and the capability says so.
    caps.supports_zero_copy_host_download = vk_dstorage_detail::direct_engine_enabled();
    // A caller-owned range stays an accepted destination either way: when the
    // zero-copy route is unavailable it is published through the readback ring, which
    // is exactly what this flag promises (it never claimed to be zero-copy).
    caps.supports_external_host_download = true;
    // Textures, mip chains and block-compressed layouts are read back through
    // `vkCmdCopyImageToBuffer2` on the internal COPY stream (which owns the image
    // layout state and the barrier pass), one copy per level for a mip chain packed in
    // ascending order.
    caps.supports_multi_subresource_download = true;
    // Sparse-tile downloads are implemented (one `vkCmdCopyImageToBuffer2` per tile at
    // `ordinal * sparse_block_size()`, residency proven through the device's sparse
    // registry), so the flag is truthful: it means *at least one* native tile layout
    // is supported, and a request whose tile shape/stride/layout the backend cannot
    // represent still fails closed (`DStorageWriteReject::InvalidSparseLayout` or a
    // runtime `Unsupported`).
    caps.supports_sparse_download = true;
    // `VK_EXT_host_image_copy` is not negotiated; a forced host copy fails closed.
    caps.supports_host_image_copy = false;
    caps.download_staging_buffer_size = vk_dstorage_detail::kDefaultDownloadBudget;
    caps.download_file_offset_alignment = 1u;
    caps.download_file_size_alignment = 1u;
    // `vkCmdCopyBuffer` requires 4-byte multiples on both offsets and the size, which
    // is the real device-side alignment of a buffer download.  An image copy honours
    // the selected queue family's `minImageTransferGranularity` additionally, which is
    // validated per request (a full-mip copy of a 1x1x1-level format always is).
    caps.download_device_offset_alignment = 4u;
    return caps;
}

namespace {
/// Counter fields this engine really maintains, i.e. the ones whose value in a
/// `DStorageStreamCounters` snapshot is a measurement rather than a hard zero.
///
/// Deliberately *excluded* (see `snapshot_counters`, which documents why each one is
/// structurally zero here): `Descriptors`, `BytesRead`, `RegistrationOperations`,
/// `DirectIoFailures`, `TextureStagingAllocations`, `CommitStalls` and
/// `PeakDeviceStagingBytes`.  A gate that reads one of those must see "not reported"
/// instead of a zero it would interpret as a measurement - which is exactly what
/// `dstorage_counter_is_reported()` exists for.  Nothing is added here optimistically:
/// every listed field has a `fetch_add`/`store` on the path that is meant to move it.
///
/// `direct_engine` is the queried stream's engine (`uses_direct_transfer()`): `Fences`,
/// `CommandBuffers` and `CoalescedCopies` are moved by the direct transfer-queue
/// submission only, so a stream that runs the COPY-stream route
/// (`LUISA_VK_DSTORAGE_DIRECT=0`, no transfer family, `config_ext`) has those three
/// dropped from its mask - they are structurally zero *for that stream*, not idle.
[[nodiscard]] constexpr uint64_t reported_download_counter_mask(bool direct_engine) noexcept {
    using F = DStorageCounterField;
    auto mask = dstorage_counter_bit(F::Commands) |
           dstorage_counter_bit(F::CoalescedCopies) |
           dstorage_counter_bit(F::CopySubmissions) |
           dstorage_counter_bit(F::IoSubmissions) |
           dstorage_counter_bit(F::IoWrites) |
           dstorage_counter_bit(F::CommandBuffers) |
           dstorage_counter_bit(F::Fences) |
           dstorage_counter_bit(F::Events) |
           dstorage_counter_bit(F::Callbacks) |
           dstorage_counter_bit(F::SlotAcquires) |
           dstorage_counter_bit(F::SlotWaits) |
           dstorage_counter_bit(F::SlotWaitMicroseconds) |
           dstorage_counter_bit(F::SlotReuses) |
           dstorage_counter_bit(F::GpuReadyRequests) |
           dstorage_counter_bit(F::GpuReadyBytes) |
           dstorage_counter_bit(F::HostRetiredRequests) |
           dstorage_counter_bit(F::HostRetiredBytes) |
           dstorage_counter_bit(F::AllocationOperations) |
           dstorage_counter_bit(F::StagedFallbacks) |
           dstorage_counter_bit(F::D2hCopies) |
           dstorage_counter_bit(F::D2hBytes) |
           dstorage_counter_bit(F::HostMemcpyBytes) |
           dstorage_counter_bit(F::RepitchBytes) |
           dstorage_counter_bit(F::ZeroFillBytes) |
           dstorage_counter_bit(F::BytesWritten) |
           dstorage_counter_bit(F::ShortWrites) |
           dstorage_counter_bit(F::SparseTileCopies) |
           dstorage_counter_bit(F::MetadataOperations) |
           dstorage_counter_bit(F::PreallocationOperations) |
           dstorage_counter_bit(F::AppendReservations) |
           dstorage_counter_bit(F::FlushOperations) |
           dstorage_counter_bit(F::FlushMicroseconds) |
           dstorage_counter_bit(F::DelayInjections) |
           dstorage_counter_bit(F::InjectedDelayMicroseconds) |
           dstorage_counter_bit(F::PeakReadbackBytes) |
           dstorage_counter_bit(F::PeakPinnedBytes) |
           dstorage_counter_bit(F::PeakOperationDepth) |
           dstorage_counter_bit(F::PeakWorkerQueueDepth) |
           dstorage_counter_bit(F::LockWaitMicroseconds) |
           dstorage_counter_bit(F::LockHoldMicroseconds) |
           dstorage_counter_bit(F::PollOperations) |
           dstorage_counter_bit(F::SpinOperations) |
           dstorage_counter_bit(F::BlockOperations);
    if (!direct_engine) {
        // Never moved by the COPY-stream route, so reporting them as "measured zero"
        // would be the exact dishonesty this mask exists to prevent.
        mask &= ~(dstorage_counter_bit(F::Fences) |
                  dstorage_counter_bit(F::CommandBuffers) |
                  dstorage_counter_bit(F::CoalescedCopies));
    }
    return mask;
}
}// namespace

DStorageStreamInfo VkDStorageState::query_stream_info_handle(uint64_t stream_handle) const noexcept {
    DStorageStreamInfo info{};
    auto const *stream = reinterpret_cast<VkDStorageStream const *>(stream_handle);
    if (stream == nullptr) { return info; }
    info.type = stream->type();
    // This backend has no native file engine at all, so neither direction registers a
    // native stream; reporting it honestly is what tells a caller the staged route is
    // the only one.
    info.native_upload_stream_registered = false;
    info.native_download_stream_registered = false;
    if (!stream->is_download()) {
        // The *allocated* upload ring (`slot size x slot count`), not the requested
        // budget: a caller can compare it with its `staging_buffer_size` request.  It
        // is deliberately 0 on a download stream, which releases the upload slots in
        // its constructor and reports its own readback ring through
        // `effective_download_staging_buffer_size`.
        info.effective_staging_buffer_size = stream->ring_slot_count() * stream->slot_size();
    }
    if (stream->is_download()) {
        info.effective_download_staging_buffer_size = stream->download_budget_bytes();
        info.effective_download_queue_capacity = stream->download_queue_capacity();
        info.effective_download_chunk_size = stream->download_chunk_bytes();
        info.effective_download_ring_slots = static_cast<uint32_t>(stream->download_slot_count());
        // One publication worker per download stream (the submitting thread never
        // runs a host stage inline).  The encoder is the caller's own thread and is
        // *not* an I/O worker, so it is not counted here.
        info.effective_io_threads = 1u;
    }
    // ---- performance-phase diagnostics ------------------------------------
    // Reported without taking any stream lock: `_dl_mtx` may be held by the encoder or
    // by the publication worker, and a status query must never wait for either.
    //
    // `timestamp_source` is the *evidence* this engine actually has: a host-coherent GPU
    // completion marker when one exists, otherwise a fence/timeline observation.  It is
    // never `GpuTimestamp` and `timestamp_valid_bits` therefore stays 0, even though the
    // COPY family may report `timestampValidBits != 0`: a queue that *can* timestamp is
    // not proof that this path measures anything with a timestamp.
    info.timestamp_source = stream->timestamp_source();
    info.timestamp_valid_bits = 0u;
    if (stream->is_download()) {
        info.counters_reported = true;
        info.schedule = stream->serial_schedule()
                            ? DStorageStreamSchedule::Serial
                            : DStorageStreamSchedule::Pipelined;
        stream->snapshot_counters(info.counters);
        // Which of the numbers above are measurements.  The mask is per *field*: a bit
        // is set when this stream's engine maintains the counter, so a reported zero
        // means "no activity yet" and an unset bit means "structurally zero, do not read
        // it as a measurement".  It is also per *engine*: a stream that fell back to the
        // internal COPY stream drops the three counters only the direct transfer engine
        // moves, instead of presenting them as measured zeros.  Gates must test
        // `dstorage_counter_is_reported()` before comparing against zero.
        info.counter_validity_mask =
            reported_download_counter_mask(stream->uses_direct_transfer());
    } else {
        // The upload engine is deliberately *not* instrumented by this phase, so it
        // reports "not reported" instead of a set of zeros that would look measured.
        info.counters_reported = false;
        info.counter_validity_mask = 0u;
        info.schedule = DStorageStreamSchedule::NotReported;
    }
    return info;
}

DStorageFileInfo VkDStorageState::query_file_info_handle(uint64_t file_handle) const noexcept {
    DStorageFileInfo info{};
    auto *file = reinterpret_cast<VkDStorageFile *>(file_handle);
    if (file == nullptr) { return info; }
    info.access = file->access();
    file->growth_snapshot(info.committed_logical_size, info.reserved_size,
                          info.growth_failed);
    if (info.committed_logical_size == 0u && !info.growth_failed) {
        info.committed_logical_size = file->size_bytes();
        if (info.reserved_size < info.committed_logical_size) {
            info.reserved_size = info.committed_logical_size;
        }
    }
    // The upload direction is served by the backend's transfer/staging path, so the
    // *effective* mode it reports is `HostStaged` - the same route a forced
    // `DStorageUploadFileIOMode::HostStaged` request selects.  Vulkan never claims
    // the backend-selected `Auto` mode here because its upload implementation really
    // is host staging; the download direction reports the mode the stream would
    // select.
    info.selected_upload_mode = DStorageUploadFileIOMode::HostStaged;
    // Vulkan has no native GPU-to-storage file API in this backend.  A writable
    // handle therefore has exactly one real download route: readback + positional
    // host I/O.  Read-only handles keep Auto as the neutral "not a destination"
    // value instead of claiming a write route.
    info.selected_download_mode = file->writable()
                                      ? DStorageFileIOMode::HostStaged
                                      : DStorageFileIOMode::Auto;
    info.hardware_direct_upload = false;
    info.hardware_direct_download = false;
    // A *proof*, not the request hint: only a granted OS reservation is reported.
    info.physical_preallocation_completed = file->physical_preallocation_completed();
    info.route_limited_by_mapping_coherence = false;
    info.upload_file_offset_alignment = 1u;
    info.download_file_offset_alignment = 1u;
    info.download_file_size_alignment = 1u;
    return info;
}

DStorageFileCreationInfo VkDStorageState::open_file_handle(
    luisa::string_view path, const DStorageFileOpenOption &option) noexcept {
    // `ReadOnly` keeps the legacy mapping/positional-read handle; a writable handle is
    // opened positionally and is never mapped (so a `ReadWrite` file never carries a
    // stale whole-file read view).  An empty file is only accepted for a writable
    // handle, exactly like `create_file()`: the legacy read-only rule is unchanged.
    auto *file = new (std::nothrow) VkDStorageFile{_device, path, option};
    if (file == nullptr || !file->valid() ||
        (file->size_bytes() == 0u && !file->writable())) {
        LUISA_WARNING("Vulkan DirectStorage fallback could not open file '{}'.", path);
        delete file;
        return FileCreationInfo::make_invalid();
    }
    if (file->is_streaming()) {
        LUISA_VERBOSE("Vulkan DirectStorage fallback: '{}' opened in streaming mode "
                      "({} byte(s), {}); requests are served by positional reads.",
                      path, file->size_bytes(),
                      option.bypass_os_cache ? "bypass_os_cache" : "allow_full_mmap = false");
    }
    FileCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(file);
    info.native_handle = nullptr;
    info.size_bytes = file->size_bytes();
    // The granted access is authoritative for the frontend control block.
    info.access = file->access();
    return info;
}

DStorageFileCreationInfo VkDStorageState::create_file_handle(
    luisa::string_view path, size_t initial_size_bytes,
    const DStorageFileCreateOption &option) noexcept {
    auto *file = new (std::nothrow) VkDStorageFile{_device, path, initial_size_bytes, option};
    if (file == nullptr || !file->valid() || !file->writable()) {
        LUISA_WARNING("Vulkan DirectStorage fallback could not create file '{}' ({} "
                      "byte(s)).",
                      path, initial_size_bytes);
        delete file;
        return FileCreationInfo::make_invalid();
    }
    FileCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(file);
    info.native_handle = nullptr;
    info.size_bytes = file->size_bytes();
    info.access = file->access();
    return info;
}

DStorageFileCreationInfo VkDStorageState::open_file_handle(luisa::string_view path) noexcept {
    auto *file = new (std::nothrow) VkDStorageFile{_device, path};
    if (file == nullptr || !file->valid() || file->size_bytes() == 0u) {
        LUISA_WARNING("Vulkan DirectStorage fallback could not open file '{}'.", path);
        delete file;
        return FileCreationInfo::make_invalid();
    }
    FileCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(file);
    info.native_handle = nullptr;
    info.size_bytes = file->size_bytes();
    return info;
}

void VkDStorageState::close_file_handle(uint64_t handle) noexcept {
    // Give back the *frontend* reference only.  Every in-flight zero-copy transfer
    // holds one of its own (`VkDStorageStream::RetiredSource`), so the mapping and
    // the OS handle are released by whichever reference is the last one - closing
    // a file never stalls this or any other stream, and it is safe to close a file
    // immediately after `stream << file.copy_to(...)`.
    auto *file = reinterpret_cast<VkDStorageFile *>(handle);
    if (file != nullptr) { file->release(); }
}

DStoragePinnedMemoryInfo VkDStorageState::pin_host_memory(void *ptr, size_t size_bytes) noexcept {
    // The handle is the address of the registration object: a request then reaches
    // the host bytes with a single pointer dereference, so `host_multibuf`-style
    // batches do not pay for a locked map lookup per request (and no lock is needed
    // at all).
    if (ptr == nullptr || size_bytes == 0u) [[unlikely]] {
        LUISA_WARNING("Cannot pin a null or empty host range "
                      "(pointer = {}, size = {} byte(s)).",
                      ptr, size_bytes);
        return PinnedMemoryInfo::make_invalid();
    }
    auto *pinned = new (std::nothrow) VkDStoragePinnedMemory{_device, ptr, size_bytes};
    if (pinned == nullptr) [[unlikely]] {
        LUISA_WARNING("Cannot pin the host range {}+{}: out of memory.",
                      ptr, size_bytes);
        return PinnedMemoryInfo::make_invalid();
    }
    PinnedMemoryInfo info{};
    info.handle = reinterpret_cast<uint64_t>(pinned);
    // The raw pointer stays available to callers that map the range themselves.
    info.native_handle = ptr;
    info.size_bytes = size_bytes;
    return info;
}

DStoragePinnedMemoryInfo VkDStorageState::pin_host_memory(
    void *ptr, size_t size_bytes, DStorageHostMemoryUsage usage) noexcept {
    if (ptr == nullptr || size_bytes == 0u) [[unlikely]] {
        LUISA_WARNING("Cannot pin a null or empty host range "
                      "(pointer = {}, size = {} byte(s), usage = {}).",
                      ptr, size_bytes, dstorage_host_memory_usage_name(usage));
        return PinnedMemoryInfo::make_invalid();
    }
    // The role is recorded on the registration object, so the download encoder can
    // check that a write destination really was pinned as one instead of inferring it
    // from the bare address.
    auto *pinned = new (std::nothrow) VkDStoragePinnedMemory{_device, ptr, size_bytes, usage};
    if (pinned == nullptr) [[unlikely]] {
        LUISA_WARNING("Cannot pin the host range {}+{}: out of memory.", ptr, size_bytes);
        return PinnedMemoryInfo::make_invalid();
    }
    PinnedMemoryInfo info{};
    info.handle = reinterpret_cast<uint64_t>(pinned);
    info.native_handle = ptr;
    info.size_bytes = size_bytes;
    return info;
}

void VkDStorageState::unpin_host_memory(uint64_t handle) noexcept {
    // Same deferred contract as `close_file_handle`: the driver unregistration is
    // deferred to the last in-flight transfer that reads the range.  The caller
    // still owns the *bytes* (see the lifetime note on the runtime direct-storage API), so it must
    // keep `external_ptr` alive until the transfers complete.
    auto *pinned = reinterpret_cast<VkDStoragePinnedMemory *>(handle);
    if (pinned != nullptr) { pinned->release(); }
}

DStorageHostMemoryInfo VkDStorageState::allocate_host_memory_handle(
    size_t size_bytes, const DStorageHostMemoryOption &option) noexcept {
    if (size_bytes == 0u) [[unlikely]] {
        LUISA_WARNING("Cannot allocate an empty host memory range.");
        return HostMemoryInfo::make_invalid();
    }
    auto *pinned = new (std::nothrow) VkDStoragePinnedMemory{_device, size_bytes, option};
    if (pinned == nullptr || !pinned->owned()) [[unlikely]] {
        LUISA_WARNING("Vulkan DirectStorage fallback cannot allocate {} byte(s) of "
                      "host-visible memory.",
                      size_bytes);
        delete pinned;
        return HostMemoryInfo::make_invalid();
    }
    HostMemoryInfo info{};
    // The handle is the `VkDStoragePinnedMemory` itself, exactly like a
    // `pin_host_memory()` range, so a request resolves it with one dereference.
    info.handle = reinterpret_cast<uint64_t>(pinned);
    info.native_handle = const_cast<std::byte *>(pinned->host_ptr());
    info.host_ptr = const_cast<std::byte *>(pinned->host_ptr());
    info.size_bytes = pinned->size_bytes();
    return info;
}

void VkDStorageState::free_host_memory_handle(uint64_t handle) noexcept {
    // This is the fire-and-forget path: the backend owns the host allocation *and*
    // the `VkBuffer` that wraps it, so the frontend handle may be dropped right
    // after the dispatch - the transfer keeps the last reference until its fence
    // retires (see `VkDStorageStream::RetiredSource`).
    auto *pinned = reinterpret_cast<VkDStoragePinnedMemory *>(handle);
    if (pinned != nullptr) { pinned->release(); }
}

void VkDStorageState::set_stream_error_callback(uint64_t stream_handle,
                                             DStorageErrorCallback callback) noexcept {
    auto *stream = reinterpret_cast<VkDStorageStream *>(stream_handle);
    if (stream != nullptr) { stream->set_error_callback(std::move(callback)); }
}

DStorageErrorRecord VkDStorageState::poll_stream_last_error(uint64_t stream_handle) noexcept {
    auto *stream = reinterpret_cast<VkDStorageStream *>(stream_handle);
    return stream == nullptr ? DStorageErrorRecord{} : stream->poll_last_error();
}

void VkDStorageState::cancel_stream_requests(uint64_t stream_handle,
                                          uint64_t mask, uint64_t value) noexcept {
    auto *stream = reinterpret_cast<VkDStorageStream *>(stream_handle);
    if (stream != nullptr) { stream->cancel_requests(mask, value); }
}

DStorageQueueStatus VkDStorageState::query_stream_queue_status(uint64_t stream_handle) const noexcept {
    auto *stream = reinterpret_cast<VkDStorageStream *>(stream_handle);
    return stream == nullptr ? DStorageQueueStatus{} : stream->query_status();
}

size_t VkDStorageState::pinned_memory_size(uint64_t handle) noexcept {
    auto const *pinned = reinterpret_cast<VkDStoragePinnedMemory *>(handle);
    return pinned == nullptr ? 0u : pinned->size_bytes();
}

namespace {

        /// `Compression::None`: a plain copy (see `DStorageCompressor`).
        class VkCopyDStorageCompressor final : public DStorageCompressor {
        public:
            [[nodiscard]] size_t compress_bound(size_t input_size_bytes) const noexcept {
                return input_size_bytes;
            }
            [[nodiscard]] size_t compress(const void *src, size_t src_bytes,
                                          void *dst, size_t dst_capacity) noexcept {
                if (dst == nullptr || (src == nullptr && src_bytes != 0u) ||
                    src_bytes > dst_capacity) {
                    return 0u;
                }
                if (src_bytes != 0u) { std::memmove(dst, src, src_bytes); }
                return src_bytes;
            }
        };

        /// `Compression::GDeflate`: the shared CPU codec writes the caller's buffer
        /// directly, so a repeated compression loop performs no allocation and takes
        /// no lock (the codec keeps no cross-call state).
        class VkGDeflateDStorageCompressor final : public DStorageCompressor {
        private:
            DStorageCompressionQuality _quality;
        public:
            explicit VkGDeflateDStorageCompressor(DStorageCompressionQuality quality) noexcept
                : _quality{quality} {}
            [[nodiscard]] size_t compress_bound(size_t input_size_bytes) const noexcept {
                return lc::dstorage_gdeflate::gdeflate_compress_bound(input_size_bytes);
            }
            [[nodiscard]] size_t compress(const void *src, size_t src_bytes,
                                          void *dst, size_t dst_capacity) noexcept {
                if (dst == nullptr || src == nullptr || src_bytes == 0u) { return 0u; }
                size_t written = 0u;
                if (!lc::dstorage_gdeflate::gdeflate_compress(
                        src, src_bytes, dst, dst_capacity, written, _quality)) {
                    return 0u;
                }
                return written;
            }
        };

        }// namespace

        void VkDStorageState::compress(const void *data, size_t size_bytes,
                                     Compression algorithm, CompressionQuality quality,
                                     luisa::vector<std::byte> &result) noexcept {
            if (algorithm == Compression::None) {
                luisa::vector_resize(result, size_bytes);
                if (size_bytes != 0u) {
                    std::memcpy(result.data(), data, size_bytes);
                }
                return;
            }
            if (algorithm == Compression::GDeflate) {
                if (data == nullptr || size_bytes == 0u) [[unlikely]] {
                    result.clear();
                    return;
                }
                luisa::vector_resize(
                    result, lc::dstorage_gdeflate::gdeflate_compress_bound(size_bytes));
                size_t written = 0u;
                if (!lc::dstorage_gdeflate::gdeflate_compress(
                        data, size_bytes, result.data(), result.size(), written, quality)) [[unlikely]] {
                    LUISA_ERROR_WITH_LOCATION(
                        "Failed to GDeflate-compress {} byte(s).", size_bytes);
                }
                luisa::vector_resize(result, written);
                return;
            }
            LUISA_ERROR_WITH_LOCATION(
                "The Vulkan DirectStorage fallback does not provide a {} compressor. "
                "Use DStorageCompression::None (a plain copy), "
                "DStorageCompression::GDeflate, or compress the data offline with a "
                "backend that supports it.",
                to_string(algorithm));
        }

        luisa::unique_ptr<DStorageCompressor> VkDStorageState::create_compressor(
            Compression algorithm, CompressionQuality quality, uint32_t threads) noexcept {
            (void)threads;
            switch (algorithm) {
                case Compression::None:
                    return luisa::make_unique<VkCopyDStorageCompressor>();
                case Compression::GDeflate:
                    return luisa::make_unique<VkGDeflateDStorageCompressor>(quality);
                default:
                    return nullptr;
            }
        }

VkDStorageState *Device::dstorage_state() noexcept {
    if (!_dstorage) {
        _dstorage = luisa::make_unique<VkDStorageState>(this);
    }
    return _dstorage.get();
}

DStorageCapabilities Device::query_dstorage_capabilities() const noexcept {
    return const_cast<Device *>(this)->dstorage_state()->query_capabilities();
}

bool Device::configure_dstorage(const DStorageConfig &config) noexcept {
    return dstorage_state()->configure(config);
}

ResourceCreationInfo Device::create_dstorage_stream(const DStorageStreamOption &option) noexcept {
    auto info = dstorage_state()->create_stream_handle(option);
    if (info.valid()) {
        // The native stream registers itself with the state above; the device keeps
        // the handle -> stream map for event routing and teardown.
        add_dstorage_stream(info.handle,
                            reinterpret_cast<VkDStorageStream *>(info.handle));
    }
    return info;
}

void Device::destroy_dstorage_stream(uint64_t stream_handle) noexcept {
    // Unregister first: the destructor drains its timeline and must not be able to
    // re-enter this path for its own handle.
    if (auto *stream = remove_dstorage_stream(stream_handle)) {
        delete stream;
    }
}

void Device::synchronize_dstorage_stream(uint64_t stream_handle) noexcept {
    auto *stream = find_dstorage_stream(stream_handle);
    LUISA_ASSERT(stream != nullptr,
                 "synchronize_dstorage_stream(0x{:x}): not a direct-storage stream.",
                 stream_handle);
    stream->synchronize();
}

void Device::dispatch_dstorage(uint64_t stream_handle, DStorageCommandList &&list) noexcept {
    auto *stream = find_dstorage_stream(stream_handle);
    LUISA_ASSERT(stream != nullptr,
                 "dispatch_dstorage(0x{:x}): not a direct-storage stream.",
                 stream_handle);
    stream->dispatch(std::move(list));
}

void Device::set_dstorage_stream_log_callback(
    uint64_t stream_handle, const StreamLogCallback &callback) noexcept {
    auto *stream = find_dstorage_stream(stream_handle);
    LUISA_ASSERT(stream != nullptr,
                 "set_dstorage_stream_log_callback(0x{:x}): not a direct-storage stream.",
                 stream_handle);
    stream->set_log_callback(callback);
}

DStorageFileCreationInfo Device::open_dstorage_file(
    luisa::string_view path, const DStorageFileOpenOption &option) noexcept {
    return dstorage_state()->open_file_handle(path, option);
}

DStorageFileCreationInfo Device::create_dstorage_file(
    luisa::string_view path, size_t initial_size_bytes,
    const DStorageFileCreateOption &option) noexcept {
    return dstorage_state()->create_file_handle(path, initial_size_bytes, option);
}

void Device::close_dstorage_file(uint64_t file_handle) noexcept {
    dstorage_state()->close_file_handle(file_handle);
}

DStorageFileInfo Device::query_dstorage_file_info(uint64_t file_handle) const noexcept {
    return const_cast<Device *>(this)->dstorage_state()->query_file_info_handle(file_handle);
}

DStoragePinnedMemoryInfo Device::pin_dstorage_memory(
    void *ptr, size_t size_bytes, DStorageHostMemoryUsage usage) noexcept {
    return dstorage_state()->pin_host_memory(ptr, size_bytes, usage);
}

void Device::unpin_dstorage_memory(uint64_t handle) noexcept {
    dstorage_state()->unpin_host_memory(handle);
}

DStorageHostMemoryInfo Device::allocate_dstorage_host_memory(
    size_t size_bytes, const DStorageHostMemoryOption &option) noexcept {
    return dstorage_state()->allocate_host_memory_handle(size_bytes, option);
}

void Device::free_dstorage_host_memory(uint64_t handle) noexcept {
    dstorage_state()->free_host_memory_handle(handle);
}

void Device::set_dstorage_stream_error_callback(
    uint64_t stream_handle, DStorageErrorCallback callback) noexcept {
    dstorage_state()->set_stream_error_callback(stream_handle, std::move(callback));
}

DStorageErrorRecord Device::poll_dstorage_stream_last_error(uint64_t stream_handle) noexcept {
    return dstorage_state()->poll_stream_last_error(stream_handle);
}

void Device::cancel_dstorage_stream_requests(
    uint64_t stream_handle, uint64_t mask, uint64_t value) noexcept {
    dstorage_state()->cancel_stream_requests(stream_handle, mask, value);
}

DStorageQueueStatus Device::query_dstorage_stream_queue_status(uint64_t stream_handle) const noexcept {
    return const_cast<Device *>(this)->dstorage_state()->query_stream_queue_status(stream_handle);
}

DStorageStreamInfo Device::query_dstorage_stream_info(uint64_t stream_handle) const noexcept {
    return const_cast<Device *>(this)->dstorage_state()->query_stream_info_handle(stream_handle);
}

void Device::dstorage_compress(const void *data, size_t size_bytes,
                               DStorageCompression algorithm,
                               DStorageCompressionQuality quality,
                               luisa::vector<std::byte> &result) noexcept {
    dstorage_state()->compress(data, size_bytes, algorithm, quality, result);
}

luisa::unique_ptr<DStorageCompressor> Device::create_dstorage_compressor(
    DStorageCompression algorithm, DStorageCompressionQuality quality,
    uint32_t threads) noexcept {
    return dstorage_state()->create_compressor(algorithm, quality, threads);
}

ResourceCreationInfo Device::register_dstorage_buffer(
    uint64_t buffer_handle, size_t size_bytes, DStorageStreamType type) noexcept {
    (void)buffer_handle;
    (void)size_bytes;
    (void)type;
    LUISA_NOT_IMPLEMENTED("Vulkan register_dstorage_buffer");
    return ResourceCreationInfo::make_invalid();
}

void Device::unregister_dstorage_buffer(uint64_t registration_handle) noexcept {
    (void)registration_handle;
    LUISA_NOT_IMPLEMENTED("Vulkan unregister_dstorage_buffer");
}

}// namespace lc::vk

// Deliberately do not restore Xlib's `None`/`Status` macros here: see the top
// of this file (a unity batch continues with other backend sources).
