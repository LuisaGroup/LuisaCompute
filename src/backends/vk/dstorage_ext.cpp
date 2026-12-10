#include "dstorage_ext.h"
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

[[nodiscard]] constexpr size_t align_up(size_t value, size_t alignment) noexcept {
    return (value + (alignment - 1u)) & ~(alignment - 1u);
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
                                      bool is_file_mapping) noexcept {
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
    buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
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

/// Copies every task in `slice`.  The single definition of "how a slice is copied",
/// so the inline caller and the background workers cannot diverge.
inline void copy_slice(std::byte *base, StagingCopyTask const *tasks,
                       WorkerSlice slice) noexcept {
    for (auto i = slice.begin; i < slice.end; ++i) {
        auto const &task = tasks[i];
        std::memcpy(base + task.dst_off, task.src, task.size);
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
             WorkerSlice const *slices) noexcept;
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
            copy_slice(_job_base, _job_tasks, _job_slices[index]);
        }
        _remaining.fetch_sub(1u, std::memory_order_release);
    }
}

void CopyWorkerPool::run(std::byte *base, StagingCopyTask const *tasks,
                         WorkerSlice const *slices) noexcept {
    // Single-threaded pool: the whole job is this thread's slice, and there is nothing
    // to publish (no worker can ever be woken).
    if (_thread_count <= 1u) {
        copy_slice(base, tasks, slices[0]);
        return;
    }
    std::lock_guard run_lock{_run_mtx};
    _job_base = base;
    _job_tasks = tasks;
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
    copy_slice(base, tasks, slices[0]);
    while (_remaining.load(std::memory_order_acquire) != 0u) { LUISA_INTRIN_PAUSE(); }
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
    Device *device, const void *ptr, size_t size_bytes) noexcept
    : _host_ptr{static_cast<const std::byte *>(ptr)}, _size_bytes{size_bytes} {
    (void)_imported.try_import(device, ptr, size_bytes, /*is_file_mapping=*/false);
}

VkDStoragePinnedMemory::VkDStoragePinnedMemory(
    Device *device, size_t size_bytes,
    const DStorageHostMemoryOption &option) noexcept
    : _size_bytes{size_bytes} {
    // A backend-owned host range is a host-visible `VkBuffer`, so it is natively
    // DMA-ready on the transfer queue: no `VK_EXT_external_memory_host` import
    // and no CPU staging copy are involved at all.
    //
    // `write_combined` asks for memory the CPU only ever writes, which is what
    // the VMA `kUpload` (write-combined / uncached) type is for; the default is
    // plain cached host memory (`kHostCachedUpload`), which the CPU can also
    // read back cheaply.
    auto access = option.write_combined ? AccessType::kUpload
                                        : AccessType::kHostCachedUpload;
    auto upload = vstd::make_unique<UploadBuffer>(device, size_bytes, access);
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
    auto handle = CreateFileW(wide_path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                              nullptr, OPEN_EXISTING, flags, nullptr);
    if (handle == INVALID_HANDLE_VALUE) { return; }
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(handle, &size) || size.QuadPart < 0) {
        CloseHandle(handle);
        return;
    }
    _file_handle = handle;
    _size_bytes = static_cast<size_t>(size.QuadPart);
    if (_size_bytes == 0u) {
        // Nothing to map: the handle alone keeps the (empty) file open, which is
        // what `open_file_handle` reports as an unusable file.
        return;
    }
    if (!option.allow_full_mmap &&
        (_size_bytes > kMaxFullMmapBytes || option.bypass_os_cache)) {
        _streaming = true;
        return;
    }
    auto mapping = CreateFileMappingA(handle, nullptr, PAGE_READONLY, 0u, 0u, nullptr);
    if (mapping == nullptr) {
        // Keep the handle: every read falls back to positional `ReadFile`.
        return;
    }
    auto view = MapViewOfFile(mapping, FILE_MAP_READ, 0u, 0u, 0u);
    if (view == nullptr) {
        CloseHandle(mapping);
        return;
    }
    _file_mapping = mapping;
    _mapped_data = static_cast<const std::byte *>(view);
#else
    auto fd = ::open(_path.c_str(), O_RDONLY);
    if (fd < 0) { return; }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        ::close(fd);
        return;
    }
    _file_handle = reinterpret_cast<void *>(static_cast<std::intptr_t>(fd));
    _size_bytes = static_cast<size_t>(st.st_size);
    if (option.sequential_access) {
        // Advisory only (and unavailable on some filesystems): ignore the result.
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    }
    if (_size_bytes == 0u) { return; }
    if (!option.allow_full_mmap &&
        (_size_bytes > kMaxFullMmapBytes || option.bypass_os_cache)) {
        // Streaming mode: keep the descriptor, map nothing.
        _streaming = true;
        return;
    }
    auto mapping = ::mmap(nullptr, _size_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapping == MAP_FAILED) {
        // Keep the descriptor: every read falls back to positional `pread`.
        return;
    }
    _mapped_data = static_cast<const std::byte *>(mapping);
#endif
    if (_mapped_data != nullptr) {
        // Zero-copy import of the read-only mapping; a refusal just keeps the
        // staging ring path, so the result is deliberately ignored.
        (void)_imported.try_import(device, _mapped_data, _size_bytes,
                                   /*is_file_mapping=*/true);
    }
}

VkDStorageFile::~VkDStorageFile() noexcept {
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
        ::munmap(const_cast<std::byte *>(_mapped_data), _size_bytes);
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
    if (offset > _size_bytes || size > _size_bytes - offset) { return false; }
    if (size == 0u) { return true; }
    if (dst == nullptr) { return false; }
    if (_mapped_data != nullptr) {
        std::memcpy(dst, _mapped_data + offset, size);
        return true;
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

// ---------------------------------------------------------------------------
// VkDStorageStream
// ---------------------------------------------------------------------------

VkDStorageStream::VkDStorageStream(
    Device *device, VkDStorageExt *ext, size_t staging_buffer_size,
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
    alloc_info.commandBufferCount = static_cast<uint32_t>(kCmdSlots);
    if (vkAllocateCommandBuffers(device, &alloc_info, _cmd_buffers) != VK_SUCCESS) {
        vkDestroyCommandPool(device, _cmd_pool, Device::alloc_callbacks());
        _cmd_pool = VK_NULL_HANDLE;
        return false;
    }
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
    if (target == 0u || _completed_value >= target) { return; }
    auto const vk_device = _device->logic_device();
    uint64_t current = 0u;
    VK_CHECK_RESULT(vkGetSemaphoreCounterValue(vk_device, _timeline_sem, &current));
    if (current >= target) {
        _completed_value = current;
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
                _completed_value = current;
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
    _completed_value = std::max(_completed_value, target);
}

void VkDStorageStream::_wait_marker_or_timeline(uint64_t target_timeline,
                                                uint32_t target_seq) noexcept {
    if (target_timeline == 0u || _completed_value >= target_timeline) { return; }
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
    if (_completed_value < _wait_chain_fence && _timeline_sem != VK_NULL_HANDLE) {
        uint64_t current = 0u;
        VK_CHECK_RESULT(vkGetSemaphoreCounterValue(
            _device->logic_device(), _timeline_sem, &current));
        if (current > _completed_value) { _completed_value = current; }
    }
    if (_completed_value >= _wait_chain_fence) {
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
    if (_copy_stream_dirty && _copy_stream_handle != 0u) {
        _device->synchronize_stream(_copy_stream_handle);
        _copy_stream_dirty = false;
    }
    for (auto &callback : callbacks) { callback(); }
    callbacks.clear();
}

VkDStorageStream::~VkDStorageStream() noexcept {
    // Unregister from the extension first, before touching any of this stream's
    // own state and *without* holding `_mtx`: `drain_all_stream_timelines()`
    // holds `VkDStorageExt::_streams_mtx` while locking `_mtx` (through
    // `drain_timeline()`), so the only deadlock-free order is
    // `_streams_mtx` -> `_mtx`.  Blocking here until that lock is released is
    // also what guarantees the stream stays alive for as long as the extension
    // can see it.
    if (auto *ext = _ext.load(std::memory_order_acquire)) {
        ext->unregister_stream(this);
    }
    // Destruction order matters for Vulkan: staged batches read the slot buffers
    // and refer to the timeline semaphore (and, in fallback mode, to the COPY
    // stream's timeline), so the device has to be completely drained before either
    // the slots, the command pool or the semaphores are released
    // (VUID-vkDestroySemaphore-semaphore-05149 / -vkDestroyBuffer).
    if (_device != nullptr) {
        if (_direct_mode) { _wait_timeline_sem(_timeline_value); }
        if (_copy_stream_handle != 0u) {
            _device->synchronize_stream(_copy_stream_handle);
        }
        // The device is drained, so every source this stream retained can be
        // released: the last reference to a file unmaps it (and closes its OS
        // handle), the last reference to a pinned range releases its VkBuffer.
        _release_all_retired_sources();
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
    _copy_stream_dirty = false;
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
    if (_copy_stream_dirty && _copy_stream_handle != 0u) {
        _device->synchronize_stream(_copy_stream_handle);
        _copy_stream_dirty = false;
    }
    // A wait with no following submission is never carried by anything, so it is
    // satisfied here - exactly like `Stream::sync()` does for its dangling waits.
    _drain_pending_waits_on_host();
    // Everything this stream submitted has completed, so every retained source can
    // go (this is also what makes closing a file *and then* deleting it from disk
    // safe on Windows, where the OS handle is only released with the object).
    _release_all_retired_sources();
    // A cancellation filter only applies to work that is still in flight.
    _cancel_rules.clear();
}

void VkDStorageStream::signal(Event *event, uint64_t fence) noexcept {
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
    _copy_stream_dirty = true;
    stream->signal(event, fence);
}

void VkDStorageStream::wait(Event *event, uint64_t fence) noexcept {
    if (event == nullptr) { return; }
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
        if (vkGetSemaphoreCounterValue(_device->logic_device(), _timeline_sem,
                                      &current) == VK_SUCCESS &&
            current > _completed_value) {
            _completed_value = current;
        }
    }
    return _completed_value;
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
    std::lock_guard error_lock{_error_mtx};
    if (_pending_error_records.empty()) { return; }
    if (!_has_error_handler.load(std::memory_order_acquire) || !_error_callback) {
        // Without a handler the failure was already reported (or skipped) by the
        // caller, so there is nothing to deliver.
        _pending_error_records.clear();
        return;
    }
    for (auto const &record : _pending_error_records) {
        _error_callback(record);
    }
    _pending_error_records.clear();
}

void VkDStorageStream::set_error_callback(DStorageErrorCallback callback) noexcept {
    std::lock_guard error_lock{_error_mtx};
    _has_error_handler.store(static_cast<bool>(callback), std::memory_order_release);
    _error_callback = std::move(callback);
}

DStorageErrorRecord VkDStorageStream::poll_last_error() noexcept {
    std::lock_guard error_lock{_error_mtx};
    auto record = std::move(_last_error);
    _last_error = DStorageErrorRecord{};
    return record;
}

void VkDStorageStream::cancel_requests(uint64_t mask, uint64_t value) noexcept {
    std::lock_guard lck{_mtx};
    // `mask == 0` with `value == 0` would match every request, including the
    // untagged ones; DirectStorage allows it, so it is accepted here as well.
    _cancel_rules.emplace_back(CancelRule{.mask = mask, .value = value});
}

DStorageQueueStatus VkDStorageStream::query_status() const noexcept {
    DStorageQueueStatus status{};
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

void VkDStorageStream::_materialize_slot_copies(StagingSlot &slot) noexcept {
    if (_slot_copies.empty()) { return; }
    auto *base = static_cast<std::byte *>(slot.buffer->mapped_ptr());
    auto const total = _slot_copy_bytes;
    auto const threads = _copy_threads;
    auto const serial_slice = vk_dstorage_detail::WorkerSlice{0u, _slot_copies.size()};
    // Whether the batch uses the deferred path at all was decided once in
    // `dispatch()` (from the batch's total staged bytes), so all this has to check is
    // whether the slot *can* be split.  Re-applying the batch threshold here would
    // silently disable the fan-out for every batch whose slots are smaller than the
    // threshold (a 256 MiB batch has 4 MiB slots), i.e. for exactly the batches the
    // threshold just decided to defer.
    if (threads <= 1u || _copy_pool == nullptr) {
        // Single-threaded pool or a deliberately single-threaded run: no dispatch.
        vk_dstorage_detail::copy_slice(base, _slot_copies.data(), serial_slice);
        _slot_copies.clear();
        _slot_copy_bytes = 0u;
        return;
    }
    // ---- one task array whose largest task is ~1/(2N) of the job -------------
    // Splitting only the *large* tasks is what unifies "a single 4 MiB copy" and
    // "1024 x 64 KiB fragments" into the same contiguous-range partition: after the
    // split both have at least ~2N tasks, so a byte-balanced index range per thread
    // is also a byte-balanced amount of work.
    auto const min_tasks = static_cast<size_t>(threads) * 2u;
    auto const chunk = std::max<size_t>(
        64u, vk_dstorage_detail::align_up(
                 (total + min_tasks - 1u) / min_tasks, 64u));
    auto *tasks = _slot_copies.data();
    auto count = _slot_copies.size();
    bool split = false;
    for (auto const &task : _slot_copies) {
        if (task.size > chunk) {
            split = true;
            break;
        }
    }
    if (split) {
        _split_copies.clear();
        _split_copies.reserve(count + min_tasks);
        for (auto const &task : _slot_copies) {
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
                    task.src + offset, task.dst_off + offset, piece});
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
        vk_dstorage_detail::copy_slice(base, tasks, slices[0]);
        _slot_copies.clear();
        _split_copies.clear();
        _slot_copy_bytes = 0u;
        return;
    }
    _copy_pool->run(base, tasks, slices);
    _slot_copies.clear();
    _split_copies.clear();
    _slot_copy_bytes = 0u;
}

void VkDStorageStream::_flush_slot(
    StagingSlot &slot, size_t slot_used,
    luisa::vector<luisa::move_only_function<void()>> *final_callbacks) noexcept {
    bool const has_copies = !_pending_copies.empty();
    bool const has_callbacks = final_callbacks != nullptr && !final_callbacks->empty();
    // The request walk now only *records* what has to be copied into the slot, so the
    // bytes are materialised here - the single choke point every flush path (slot
    // full, alignment overflow, texture request, end of dispatch) goes through, and
    // always before `flush_range` publishes them.
    _materialize_slot_copies(slot);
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
        _copy_stream_dirty = true;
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

uint64_t VkDStorageStream::_submit_direct_cmd(VkCommandBuffer cb, size_t cmd_index,
                                               StagingSlot *slot_or_null,
                                               uint64_t bytes, uint32_t requests) noexcept {
    // Host completion marker tail: a 4-byte fill of the next sequence into the
    // host-coherent marker buffer, ordered after every copy above it by a
    // transfer->transfer barrier and made host-visible by a transfer->host
    // barrier, so the host observes this submission's completion with one
    // atomic load instead of a semaphore counter query (see
    // `_wait_marker_or_timeline`).
    uint32_t marker_seq = 0u;
    if (_marker_buffer != VK_NULL_HANDLE) {
        marker_seq = ++_marker_seq;
        if (marker_seq == 0u) { marker_seq = ++_marker_seq; }// 0 means "no marker"
        VkMemoryBarrier order_fill{};
        order_fill.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        order_fill.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT |
                                   VK_ACCESS_TRANSFER_WRITE_BIT;
        order_fill.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0u,
                             1u, &order_fill, 0u, nullptr, 0u, nullptr);
        vkCmdFillBuffer(cb, _marker_buffer, 0u, sizeof(uint32_t), marker_seq);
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
    // ---- waits ------------------------------------------------------------
    // Every wait stays purely on the GPU (no host sync): earlier entries in a
    // multi-wait sequence are chained into `_timeline_sem` via wait-only submits
    // on `_copy_queue`, and the tail wait rides directly on this command buffer's
    // submission alongside `(_timeline_sem, _wait_chain_fence)` when an active
    // wait chain has not yet retired.  The submission carries the waited event's
    // semaphore, so it also carries a lifetime fence for that reference
    // (VUID-vkDestroySemaphore-semaphore-05149) - and both the token lock and the
    // event's submission lock stay held until that fence is recorded, preventing
    // `~Event` from destroying the semaphore in between.
    _refresh_wait_chain();
    VkSemaphore wait_semaphore = VK_NULL_HANDLE;
    uint64_t wait_value = 0u;
    VkFence wait_fence = VK_NULL_HANDLE;
    Event *wait_event = nullptr;
    EventWaitEntry tail_entry{};
    std::shared_ptr<EventWaitToken> wait_token;
    std::unique_lock<std::mutex> wait_token_lock;
    std::unique_lock<std::mutex> wait_submission_lock;
    if (!_pending_waits.empty()) {
        for (auto i = size_t{0u}; i + 1u < _pending_waits.size(); ++i) {
            _submit_direct_wait_only(_pending_waits[i]);
        }
        auto const &tail = _pending_waits.back();
        if (tail.token) {
            wait_token = tail.token;
            wait_token_lock = std::unique_lock<std::mutex>{wait_token->mtx};
            if (auto *evt = wait_token->evt) {
                wait_submission_lock = std::unique_lock<std::mutex>{evt->_submission_mtx};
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
                    wait_event = evt;
                    wait_semaphore = evt->semaphore();
                    wait_value = tail.value;
                    wait_fence = evt->_acquire_wait_fence_locked();
                    tail_entry = tail;
                }
            }
        }
        if (wait_event == nullptr) {
            if (wait_submission_lock.owns_lock()) { wait_submission_lock.unlock(); }
            if (wait_token_lock.owns_lock()) { wait_token_lock.unlock(); }
        }
    }
    // ---- submit -----------------------------------------------------------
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
    if (wait_semaphore != VK_NULL_HANDLE) {
        wait_sems[wait_count] = wait_semaphore;
        wait_stages[wait_count] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        wait_vals[wait_count] = wait_value;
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
    request.fence = wait_fence;
    request.pnext = &timeline_info;
    {
        std::lock_guard queue_lock{_device->copy_queue_mtx()};
        (void)detail::queue_submit(_copy_queue, _device, request);
    }
    if (slot_or_null != nullptr) {
        slot_or_null->pending_fence = signal_value;
        slot_or_null->pending_marker = marker_seq;
    }
    if (marker_seq != 0u) {
        _last_marked_timeline = signal_value;
        _last_marked_seq = marker_seq;
    }
    _cmd_fences[cmd_index] = signal_value;
    if (wait_fence != VK_NULL_HANDLE && wait_event != nullptr) {
        wait_event->_wait_fences.emplace_back(wait_fence);
    }
    if (wait_semaphore != VK_NULL_HANDLE) {
        _wait_chain_fence = signal_value;
        _active_ext_waits.emplace_back(std::move(tail_entry));
    }
    if (wait_submission_lock.owns_lock()) { wait_submission_lock.unlock(); }
    if (wait_token_lock.owns_lock()) { wait_token_lock.unlock(); }
    _pending_waits.clear();
    // Backlog bookkeeping (`query_queue_status`): the submission is retired by
    // exactly the timeline value it just signalled.
    _account_submission_locked(signal_value, bytes, requests);
    return signal_value;
}

void VkDStorageStream::dispatch(CommandList &&list) noexcept {
    // `unique_lock` (not `lock_guard`): the collected error records are delivered
    // to the user callback only after the stream lock has been released.
    std::unique_lock lck{_mtx};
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
    auto presents = list.steal_presents();
    if (!presents.empty()) [[unlikely]] {
        LUISA_ERROR_WITH_LOCATION(
            "Present commands are not allowed on a DirectStorage stream.");
    }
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
    for (auto &&command : commands) {
        if (command->tag() != Command::Tag::ECustomCommand) [[unlikely]] {
            LUISA_ERROR_WITH_LOCATION(
                "Only DStorageReadCommand / DStorageReadBatchCommand is allowed on a "
                "DirectStorage stream.");
        }
        auto *custom = static_cast<CustomCommand const *>(command.get());
        auto uuid = custom->custom_cmd_uuid();
        if (uuid != to_underlying(CustomCommandUUID::DSTORAGE_READ) &&
            uuid != to_underlying(CustomCommandUUID::DSTORAGE_READ_BATCH)) [[unlikely]] {
            LUISA_ERROR_WITH_LOCATION(
                "Only DStorageReadCommand / DStorageReadBatchCommand is allowed on a "
                "DirectStorage stream.");
        }
        if (uuid == to_underlying(CustomCommandUUID::DSTORAGE_READ)) {
            auto *cmd = static_cast<DStorageReadCommand const *>(command.get());
            items.emplace_back(Item{
                .source = &cmd->source(),
                .request = &cmd->request(),
                .compression = cmd->compression(),
                .unordered = false,
                .compressed = cmd->is_compressed(),
                .source_size = cmd->source_size_bytes(),
                .required = cmd->required_source_size_bytes(),
                .transfer = cmd->effective_transfer_size(),
                .cancellation_tag = cmd->cancellation_tag(),
                .skip = false});
        } else {
            auto *cmd = static_cast<DStorageReadBatchCommand const *>(command.get());
            auto unordered = cmd->unordered_destinations();
            auto cancellation_tag = cmd->cancellation_tag();
            for (auto &&desc : cmd->requests()) {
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
        }
    }
for (auto &&item : items) {
        // Active `cancel_requests()` filters are applied here, before anything is
        // recorded: a cancelled request transfers nothing (DirectStorage leaves it
        // open whether a cancelled request completed, so the destination simply
        // keeps whatever it held).
        if (!_cancel_rules.empty() && _is_cancelled_locked(item.cancellation_tag)) {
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
                "(DStorageExt::supports_compression() reports the capability).",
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
                    if (src_offset > file->size_bytes() ||
                        transfer > file->size_bytes() - src_offset) [[unlikely]] {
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
                src_offset > file->size_bytes() ||
                item.source_size > file->size_bytes() - src_offset) [[unlikely]] {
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
                                            chunk_src, write_off, take});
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
                    _copy_stream_dirty = true;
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
        _copy_stream_dirty = true;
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
            _copy_stream_dirty = true;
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
    // call back into the extension (poll another stream, queue more work, ...)
    // without deadlocking against the stream that reported the failure.
    lck.unlock();
    _deliver_pending_errors();
}

// ---------------------------------------------------------------------------
// VkDStorageExt
// ---------------------------------------------------------------------------

VkDStorageExt::~VkDStorageExt() noexcept {
    // Custom streams are normally destroyed by the runtime `Stream` destructor
    // (which calls `Device::destroy_stream`); ~Device has a safety net for any
    // that survive.  Detach whatever is still registered, so a later
    // `~VkDStorageStream` never calls back into this dead extension.  Holding
    // `_streams_mtx` across `detach_ext()` (which takes the stream's `_mtx`)
    // follows the `_streams_mtx` -> `_mtx` lock order; see `_streams_mtx`.
    std::lock_guard lck{_streams_mtx};
    for (auto *stream : _streams) {
        stream->detach_ext();
    }
    _streams.clear();
}

void VkDStorageExt::register_stream(VkDStorageStream *stream) noexcept {
    std::lock_guard lck{_streams_mtx};
    _streams.emplace_back(stream);
}

void VkDStorageExt::unregister_stream(VkDStorageStream *stream) noexcept {
    std::lock_guard lck{_streams_mtx};
    for (auto iter = _streams.begin(); iter != _streams.end(); ++iter) {
        if (*iter == stream) {
            _streams.erase(iter);
            return;
        }
    }
}

void VkDStorageExt::drain_all_stream_timelines() noexcept {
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

ResourceCreationInfo VkDStorageExt::create_stream_handle(const DStorageStreamOption &option) noexcept {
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
    auto *stream = new VkDStorageStream{
        _device, this, staging_buffer_size, std::move(pool)};
    if (!stream->valid()) [[unlikely]] {
        delete stream;
        return ResourceCreationInfo::make_invalid();
    }
    register_stream(stream);
    _device->add_custom_stream(reinterpret_cast<uint64_t>(stream), stream);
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
    ResourceCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(stream);
    info.native_handle = stream->queue();
    return info;
}

bool VkDStorageExt::configure(const DStorageConfig &config) noexcept {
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

DStorageCapabilities VkDStorageExt::query_capabilities() const noexcept {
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
    return caps;
}

DStorageExt::FileCreationInfo VkDStorageExt::open_file_handle(
    luisa::string_view path, const DStorageFileOpenOption &option) noexcept {
    // The fallback opens a read-only mapping (or a positional-read handle): there
    // is no writable file path in this backend yet, so anything but `ReadOnly` is
    // rejected instead of being served as a read-only handle.
    if (option.access != DStorageFileAccess::ReadOnly) {
        LUISA_WARNING_WITH_LOCATION(
            "Vulkan DirectStorage fallback cannot open '{}' with {} access; the "
            "open is rejected instead of being downgraded.",
            path, dstorage_file_access_name(option.access));
        return FileCreationInfo::make_invalid();
    }
    auto *file = new (std::nothrow) VkDStorageFile{_device, path, option};
    if (file == nullptr || !file->valid() || file->size_bytes() == 0u) {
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
    return info;
}

DStorageExt::FileCreationInfo VkDStorageExt::open_file_handle(luisa::string_view path) noexcept {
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

void VkDStorageExt::close_file_handle(uint64_t handle) noexcept {
    // Give back the *frontend* reference only.  Every in-flight zero-copy transfer
    // holds one of its own (`VkDStorageStream::RetiredSource`), so the mapping and
    // the OS handle are released by whichever reference is the last one - closing
    // a file never stalls this or any other stream, and it is safe to close a file
    // immediately after `stream << file.copy_to(...)`.
    auto *file = reinterpret_cast<VkDStorageFile *>(handle);
    if (file != nullptr) { file->release(); }
}

DStorageExt::PinnedMemoryInfo VkDStorageExt::pin_host_memory(void *ptr, size_t size_bytes) noexcept {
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

void VkDStorageExt::unpin_host_memory(uint64_t handle) noexcept {
    // Same deferred contract as `close_file_handle`: the driver unregistration is
    // deferred to the last in-flight transfer that reads the range.  The caller
    // still owns the *bytes* (see the lifetime note on `DStorageExt`), so it must
    // keep `external_ptr` alive until the transfers complete.
    auto *pinned = reinterpret_cast<VkDStoragePinnedMemory *>(handle);
    if (pinned != nullptr) { pinned->release(); }
}

DStorageExt::HostMemoryInfo VkDStorageExt::allocate_host_memory_handle(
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

void VkDStorageExt::free_host_memory_handle(uint64_t handle) noexcept {
    // This is the fire-and-forget path: the backend owns the host allocation *and*
    // the `VkBuffer` that wraps it, so the frontend handle may be dropped right
    // after the dispatch - the transfer keeps the last reference until its fence
    // retires (see `VkDStorageStream::RetiredSource`).
    auto *pinned = reinterpret_cast<VkDStoragePinnedMemory *>(handle);
    if (pinned != nullptr) { pinned->release(); }
}

void VkDStorageExt::set_stream_error_callback(uint64_t stream_handle,
                                             DStorageErrorCallback callback) noexcept {
    auto *stream = reinterpret_cast<VkDStorageStream *>(stream_handle);
    if (stream != nullptr) { stream->set_error_callback(std::move(callback)); }
}

DStorageErrorRecord VkDStorageExt::poll_stream_last_error(uint64_t stream_handle) noexcept {
    auto *stream = reinterpret_cast<VkDStorageStream *>(stream_handle);
    return stream == nullptr ? DStorageErrorRecord{} : stream->poll_last_error();
}

void VkDStorageExt::cancel_stream_requests(uint64_t stream_handle,
                                          uint64_t mask, uint64_t value) noexcept {
    auto *stream = reinterpret_cast<VkDStorageStream *>(stream_handle);
    if (stream != nullptr) { stream->cancel_requests(mask, value); }
}

DStorageQueueStatus VkDStorageExt::query_stream_queue_status(uint64_t stream_handle) const noexcept {
    auto *stream = reinterpret_cast<VkDStorageStream *>(stream_handle);
    return stream == nullptr ? DStorageQueueStatus{} : stream->query_status();
}

size_t VkDStorageExt::pinned_memory_size(uint64_t handle) noexcept {
    auto const *pinned = reinterpret_cast<VkDStoragePinnedMemory *>(handle);
    return pinned == nullptr ? 0u : pinned->size_bytes();
}

namespace {

        /// `Compression::None`: a plain copy (see `DStorageCompressor`).
        class VkCopyDStorageCompressor final : public DStorageCompressor {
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

        /// `Compression::GDeflate`: the shared CPU codec writes the caller's buffer
        /// directly, so a repeated compression loop performs no allocation and takes
        /// no lock (the codec keeps no cross-call state).
        class VkGDeflateDStorageCompressor final : public DStorageCompressor {
        private:
            DStorageCompressionQuality _quality;
        public:
            explicit VkGDeflateDStorageCompressor(DStorageCompressionQuality quality) noexcept
                : _quality{quality} {}
            [[nodiscard]] size_t compress_bound(size_t input_size_bytes) const noexcept override {
                return lc::dstorage_gdeflate::gdeflate_compress_bound(input_size_bytes);
            }
            [[nodiscard]] size_t compress(const void *src, size_t src_bytes,
                                          void *dst, size_t dst_capacity) noexcept override {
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

        void VkDStorageExt::compress(const void *data, size_t size_bytes,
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

        luisa::unique_ptr<DStorageCompressor> VkDStorageExt::create_compressor(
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

}// namespace lc::vk