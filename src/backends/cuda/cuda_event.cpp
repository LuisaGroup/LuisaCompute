#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN

#include <volk.h>

#undef None

#if defined(LUISA_PLATFORM_WINDOWS)
#include <windows.h>
#include <VersionHelpers.h>
#include <dxgi1_2.h>
#include <vulkan/vulkan_win32.h>
#endif

#endif

#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <string_view>

#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/core/platform.h>

#include "cuda_error.h"
#include "cuda_event.h"

namespace luisa::compute::cuda {

namespace {

class NativeContextGuard {

private:
    CUcontext _ctx{nullptr};
    CUcontext _previous{nullptr};
    bool _restore_previous{false};

public:
    explicit NativeContextGuard(CUcontext ctx) noexcept : _ctx{ctx} {
        if (_ctx == nullptr) { return; }
        CUcontext current = nullptr;
        LUISA_CHECK_CUDA(cuCtxGetCurrent(&current));
        if (current == _ctx) { return; }
        LUISA_CHECK_CUDA(cuCtxSetCurrent(_ctx));
        _previous = current;
        _restore_previous = current != nullptr;
    }

    ~NativeContextGuard() noexcept {
        if (!_restore_previous) { return; }
        CUcontext current = nullptr;
        LUISA_CHECK_CUDA(cuCtxGetCurrent(&current));
        if (current != _ctx) [[unlikely]] {
            LUISA_ERROR_WITH_LOCATION(
                "Invalid CUDA context {} (expected {}).",
                fmt::ptr(current), fmt::ptr(_ctx));
        }
        LUISA_CHECK_CUDA(cuCtxSetCurrent(_previous));
    }
};

}// namespace

struct CUDAEvent::NativeTimeline {
    struct PendingSignal {
        uint64_t value{};
        CUevent event{nullptr};
        uint32_t waiters{0u};
        bool completed{false};
    };

    CUcontext cu_context{nullptr};
    std::mutex mutex;
    std::condition_variable cv;
    std::atomic<uint64_t> completed_value{0u};
    luisa::vector<PendingSignal> pending;
    luisa::vector<CUevent> event_pool;

    explicit NativeTimeline(CUcontext ctx) noexcept : cu_context{ctx} {}

    void poll_locked() noexcept {
        auto best = completed_value.load(std::memory_order_relaxed);
        size_t write_idx = 0u;
        for (size_t i = 0u; i < pending.size(); ++i) {
            auto &entry = pending[i];
            if (!entry.completed) {
                auto res = cuEventQuery(entry.event);
                if (res == CUDA_SUCCESS) {
                    entry.completed = true;
                } else if (res != CUDA_ERROR_NOT_READY) {
                    LUISA_CHECK_CUDA(res);
                }
            }
            if (entry.completed) {
                if (entry.value > best) { best = entry.value; }
                if (entry.waiters == 0u) {
                    event_pool.emplace_back(entry.event);
                    continue;
                }
            }
            if (write_idx != i) { pending[write_idx] = entry; }
            ++write_idx;
        }
        pending.resize(write_idx);
        auto cur = completed_value.load(std::memory_order_relaxed);
        if (best > cur) {
            completed_value.store(best, std::memory_order_release);
        }
    }
};

#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
CUDAEvent::CUDAEvent(VkDevice device,
                     VkSemaphore vk_semaphore,
                     CUexternalSemaphore cuda_semaphore) noexcept
    : _device{device},
      _vk_semaphore{vk_semaphore},
      _cuda_semaphore{cuda_semaphore} {}
#endif

CUDAEvent::CUDAEvent(CUcontext cu_context) noexcept
    : _native{luisa::make_unique<NativeTimeline>(cu_context)} {}

CUDAEvent::~CUDAEvent() noexcept = default;

void CUDAEvent::_destroy_native() noexcept {
    if (!_native) { return; }
    NativeContextGuard ctx_guard{_native->cu_context};
    std::scoped_lock lock{_native->mutex};
    for (auto &entry : _native->pending) {
        if (entry.event != nullptr) {
            LUISA_CHECK_CUDA(cuEventDestroy(entry.event));
        }
    }
    _native->pending.clear();
    for (auto ev : _native->event_pool) {
        if (ev != nullptr) {
            LUISA_CHECK_CUDA(cuEventDestroy(ev));
        }
    }
    _native->event_pool.clear();
}

void CUDAEvent::signal(CUstream stream, uint64_t value) noexcept {
#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
    if (uses_vulkan()) {
        CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS params{};
        params.params.fence.value = value;
        LUISA_CHECK_CUDA(cuSignalExternalSemaphoresAsync(&_cuda_semaphore, &params, 1, stream));
        _mark_signal_fence(value);
        return;
    }
#endif
    NativeContextGuard ctx_guard{_native->cu_context};
    std::scoped_lock lock{_native->mutex};
    _native->poll_locked();
    CUevent ev = nullptr;
    if (!_native->event_pool.empty()) {
        ev = _native->event_pool.back();
        _native->event_pool.pop_back();
    } else {
        LUISA_CHECK_CUDA(cuEventCreate(&ev, CU_EVENT_DISABLE_TIMING));
    }
    LUISA_CHECK_CUDA(cuEventRecord(ev, stream));
    _native->pending.push_back(NativeTimeline::PendingSignal{
        .value = value,
        .event = ev,
        .waiters = 0u,
        .completed = false});
    _mark_signal_fence(value);
    _native->cv.notify_all();
}

void CUDAEvent::wait(CUstream stream, uint64_t value) noexcept {
    auto evt_value = _signaled_fence.load(std::memory_order_acquire);
    if (evt_value < value)
        LUISA_ERROR("Waiting for fence {} greater than last signaled-fence {}", value, evt_value);
#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
    if (uses_vulkan()) {
        CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS params{};
        params.params.fence.value = value;
        LUISA_CHECK_CUDA(cuWaitExternalSemaphoresAsync(&_cuda_semaphore, &params, 1, stream));
        return;
    }
#endif
    if (_native->completed_value.load(std::memory_order_acquire) >= value) {
        return;
    }
    NativeContextGuard ctx_guard{_native->cu_context};
    std::scoped_lock lock{_native->mutex};
    _native->poll_locked();
    if (_native->completed_value.load(std::memory_order_acquire) >= value) {
        return;
    }
    const NativeTimeline::PendingSignal *chosen = nullptr;
    for (const auto &entry : _native->pending) {
        if (!entry.completed && entry.value >= value) {
            if (chosen == nullptr || entry.value < chosen->value) {
                chosen = &entry;
            }
        }
    }
    if (chosen != nullptr) {
        LUISA_CHECK_CUDA(cuStreamWaitEvent(stream, chosen->event, 0u));
    }
}

void CUDAEvent::notify(uint64_t value) noexcept {
#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
    if (uses_vulkan()) {
        VkSemaphoreSignalInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
        info.pNext = nullptr;
        info.semaphore = _vk_semaphore;
        info.value = value;
        LUISA_CHECK_VULKAN(vkSignalSemaphore(_device, &info));
        _mark_signal_fence(value);
        return;
    }
#endif
    std::scoped_lock lock{_native->mutex};
    auto cur = _native->completed_value.load(std::memory_order_relaxed);
    if (value > cur) {
        _native->completed_value.store(value, std::memory_order_release);
    }
    _mark_signal_fence(value);
    _native->cv.notify_all();
}

void CUDAEvent::synchronize(uint64_t value) noexcept {
#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
    if (uses_vulkan()) {
        VkSemaphoreWaitInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        info.pNext = nullptr;
        info.flags = 0;
        info.semaphoreCount = 1;
        info.pSemaphores = &_vk_semaphore;
        info.pValues = &value;
        constexpr auto uint64_max = std::numeric_limits<uint64_t>::max();
        LUISA_CHECK_VULKAN(vkWaitSemaphores(_device, &info, uint64_max));
        return;
    }
#endif
    if (_native->completed_value.load(std::memory_order_acquire) >= value) {
        return;
    }
    NativeContextGuard ctx_guard{_native->cu_context};
    std::unique_lock lock{_native->mutex};
    for (;;) {
        _native->poll_locked();
        if (_native->completed_value.load(std::memory_order_acquire) >= value) {
            return;
        }
        NativeTimeline::PendingSignal *chosen = nullptr;
        for (auto &entry : _native->pending) {
            if (!entry.completed && entry.value >= value) {
                if (chosen == nullptr || entry.value < chosen->value) {
                    chosen = &entry;
                }
            }
        }
        if (chosen != nullptr) {
            auto ev = chosen->event;
            auto target_val = chosen->value;
            chosen->waiters++;
            lock.unlock();
            LUISA_CHECK_CUDA(cuEventSynchronize(ev));
            lock.lock();
            for (auto &entry : _native->pending) {
                if (entry.event == ev) {
                    entry.waiters--;
                    entry.completed = true;
                    break;
                }
            }
            auto cur = _native->completed_value.load(std::memory_order_relaxed);
            if (target_val > cur) {
                _native->completed_value.store(target_val, std::memory_order_release);
            }
            _native->poll_locked();
            _native->cv.notify_all();
            continue;
        }
        _native->cv.wait(lock);
    }
}

uint64_t CUDAEvent::signaled_value() noexcept {
#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
    if (uses_vulkan()) {
        auto signaled_value = static_cast<uint64_t>(0u);
        LUISA_CHECK_VULKAN(vkGetSemaphoreCounterValue(
            _device, _vk_semaphore, &signaled_value));
        return signaled_value;
    }
#endif
    NativeContextGuard ctx_guard{_native->cu_context};
    std::scoped_lock lock{_native->mutex};
    _native->poll_locked();
    return _native->completed_value.load(std::memory_order_acquire);
}

bool CUDAEvent::is_completed(uint64_t value) noexcept {
#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
    if (uses_vulkan()) {
        return signaled_value() >= value;
    }
#endif
    if (_native->completed_value.load(std::memory_order_acquire) >= value) {
        return true;
    }
    return signaled_value() >= value;
}

#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
CUDAEventManager::CUDAEventManager(const CUuuid &uuid, VkPhysicalDevice physical_device, VkDevice device) noexcept {

#if !defined(LUISA_PLATFORM_WINDOWS)
    if (!physical_device || !device) {
        // On Linux NVIDIA drivers, opening an internal Vulkan VkDevice alongside
        // CUDA solely for standalone timeline events degrades CUDA render
        // throughput by 4-7x (and adds ~110 MiB host RAM / ~35 MiB VRAM). Use
        // native CUevent timeline events unless an external Vulkan device was
        // passed for interop or LUISA_CUDA_USE_VULKAN_EVENT=1 is explicitly set.
        if (auto env = std::getenv("LUISA_CUDA_USE_VULKAN_EVENT");
            env == nullptr || (std::string_view{env} != "1" && std::string_view{env} != "true")) {
            LUISA_VERBOSE("Using native CUDA timeline events (no external Vulkan device provided).");
            return;
        }
    }
#endif

    auto uuid_string = [&uuid]() noexcept {
        char buffer[37u]{};
        auto bytes = reinterpret_cast<const uint8_t *>(&uuid);
        for (auto i = 0u; i < 16u; i++) {
            std::snprintf(buffer + i * 2u, sizeof(buffer) - i * 2u, "%02x", bytes[i]);
        }
        return luisa::string{buffer};
    }();

    auto fallback_to_native = [this, &uuid_string](luisa::string_view reason) noexcept {
        if (!_external_vk_device && _device != nullptr) {
            vkDestroyDevice(_device, nullptr);
        }
        _device = nullptr;
        _physical_device = nullptr;
        _external_vk_device = false;
        _addr_vkGetSemaphoreHandle = 0u;
        _use_vulkan = false;
        _instance.reset();
        LUISA_WARNING_WITH_LOCATION(
            "Vulkan timeline semaphore unavailable for CUDA device {} ({}); "
            "falling back to native CUDA timeline events.",
            uuid_string, reason);
    };

    auto check_uuid = [uuid = luisa::bit_cast<VulkanDeviceUUID>(uuid)](auto dev) noexcept {
        VkPhysicalDeviceIDProperties id_properties{};
        id_properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        VkPhysicalDeviceProperties2 properties2{};
        properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        properties2.pNext = &id_properties;
        vkGetPhysicalDeviceProperties2(dev, &properties2);
        if (properties2.properties.apiVersion < LUISA_REQUIRED_VULKAN_VERSION) { return false; }
        return std::memcmp(id_properties.deviceUUID, uuid.bytes, sizeof(uuid.bytes)) == 0;
    };

    auto find_queue_family = [](auto dev) noexcept -> uint32_t {
        auto queue_family_count = 0u;
        vkGetPhysicalDeviceQueueFamilyProperties(dev, &queue_family_count, nullptr);
        luisa::vector<VkQueueFamilyProperties> queue_families(queue_family_count);
        vkGetPhysicalDeviceQueueFamilyProperties(dev, &queue_family_count, queue_families.data());
        for (auto i = 0u; i < queue_family_count; i++) {
            if (queue_families[i].queueFlags & VK_QUEUE_TRANSFER_BIT) {
                return i;
            }
        }
        return 0u;
    };

    if (!physical_device || !device) {
        _instance = VulkanInstance::try_retain();
        if (!_instance) {
            fallback_to_native("Vulkan instance creation failed");
            return;
        }
        auto device_count = 0u;
        if (vkEnumeratePhysicalDevices(_instance->handle(), &device_count, nullptr) != VK_SUCCESS ||
            device_count == 0u) {
            fallback_to_native("no Vulkan physical devices found");
            return;
        }
        luisa::vector<VkPhysicalDevice> devices(device_count);
        if (vkEnumeratePhysicalDevices(_instance->handle(), &device_count, devices.data()) != VK_SUCCESS) {
            fallback_to_native("vkEnumeratePhysicalDevices failed");
            return;
        }
        for (auto dev : devices) {
            if (check_uuid(dev)) {
                _physical_device = dev;
                break;
            }
        }
        if (_physical_device == nullptr) {
            fallback_to_native("no Vulkan GPU matches CUDA device UUID");
            return;
        }

        VkDeviceQueueCreateInfo queue_create_info{};
        auto queue_priority = 1.f;
        queue_create_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queue_create_info.queueFamilyIndex = find_queue_family(_physical_device);
        queue_create_info.queueCount = 1;
        queue_create_info.pQueuePriorities = &queue_priority;

        VkPhysicalDeviceVulkan12Features features{};
        features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        features.timelineSemaphore = true;

        VkDeviceCreateInfo device_create_info{};
        device_create_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        device_create_info.pNext = &features;
        device_create_info.queueCreateInfoCount = 1;
        device_create_info.pQueueCreateInfos = &queue_create_info;

        static constexpr std::array required_extensions{
            VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME,
            VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME,
#ifdef _WIN64
            VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME,
#else
            VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
#endif
        };
        device_create_info.enabledExtensionCount = static_cast<uint32_t>(required_extensions.size());
        device_create_info.ppEnabledExtensionNames = required_extensions.data();

        constexpr std::array validation_layers{"VK_LAYER_KHRONOS_validation"};
        if (_instance->has_debug_layer()) {
            device_create_info.enabledLayerCount = static_cast<uint32_t>(validation_layers.size());
            device_create_info.ppEnabledLayerNames = validation_layers.data();
        }
        if (vkCreateDevice(_physical_device, &device_create_info, nullptr, &_device) != VK_SUCCESS ||
            _device == nullptr) {
            fallback_to_native("vkCreateDevice failed");
            return;
        }
    } else {
        _instance = VulkanInstance::try_retain();
        _external_vk_device = true;
        _device = device;
        _physical_device = physical_device;
    }

#ifdef LUISA_PLATFORM_WINDOWS
    _addr_vkGetSemaphoreHandle = reinterpret_cast<uint64_t>(
        vkGetDeviceProcAddr(_device, "vkGetSemaphoreWin32HandleKHR"));
    if (_addr_vkGetSemaphoreHandle == 0u) {
        fallback_to_native("vkGetSemaphoreWin32HandleKHR unavailable");
        return;
    }
#else
    _addr_vkGetSemaphoreHandle = reinterpret_cast<uint64_t>(
        vkGetDeviceProcAddr(_device, "vkGetSemaphoreFdKHR"));
    if (_addr_vkGetSemaphoreHandle == 0u) {
        fallback_to_native("vkGetSemaphoreFdKHR unavailable");
        return;
    }
#endif
    _use_vulkan = true;
}
#else
CUDAEventManager::CUDAEventManager(const CUuuid &) noexcept {}
#endif

CUDAEventManager::~CUDAEventManager() noexcept {
    if (auto count = _count.load()) {
        LUISA_WARNING_WITH_LOCATION(
            "CUDAEventManager destroyed with {} events remaining.",
            count);
    }
#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
    if (_use_vulkan && !_external_vk_device && _device != nullptr) {
        vkDestroyDevice(_device, nullptr);
    }
#endif
}

CUDAEvent *CUDAEventManager::create() noexcept {

    Clock clock;

#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
    if (_use_vulkan) {
        // create vulkan semaphore
        VkSemaphoreTypeCreateInfo timeline_info;
        timeline_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        timeline_info.pNext = nullptr;
        timeline_info.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        timeline_info.initialValue = 0;

        VkExportSemaphoreCreateInfoKHR export_info = {};
        export_info.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO_KHR;
        export_info.pNext = &timeline_info;
#ifdef LUISA_PLATFORM_WINDOWS
        export_info.handleTypes = IsWindows8OrGreater() ?
                                      VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT :
                                      VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT;
#else
        export_info.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
#endif

        VkSemaphoreCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        info.pNext = &export_info;
        info.flags = 0;

        VkSemaphore vk_semaphore{};
        LUISA_CHECK_VULKAN(vkCreateSemaphore(_device, &info, nullptr, &vk_semaphore));

        // import vulkan semaphore into cuda
        auto vulkan_semaphore_handle = [this, vk_semaphore](auto type) noexcept {
#ifdef LUISA_PLATFORM_WINDOWS
            auto fp_vkGetSemaphoreWin32HandleKHR =
                reinterpret_cast<PFN_vkGetSemaphoreWin32HandleKHR>(_addr_vkGetSemaphoreHandle);
            HANDLE handle{};
            VkSemaphoreGetWin32HandleInfoKHR handle_info{};
            handle_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR;
            handle_info.pNext = nullptr;
            handle_info.semaphore = vk_semaphore;
            handle_info.handleType = type;
            LUISA_CHECK_VULKAN(fp_vkGetSemaphoreWin32HandleKHR(_device, &handle_info, &handle));
            return handle;
#else
            auto fp_vkGetSemaphoreFdKHR =
                reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(_addr_vkGetSemaphoreHandle);
            auto fd = 0;
            VkSemaphoreGetFdInfoKHR fd_info{};
            fd_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
            fd_info.pNext = nullptr;
            fd_info.semaphore = vk_semaphore;
            fd_info.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT_KHR;
            LUISA_CHECK_VULKAN(fp_vkGetSemaphoreFdKHR(_device, &fd_info, &fd));
            return fd;
#endif
        };

        CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC cuda_ext_semaphore_handle_desc{};
#ifdef _WIN64
        cuda_ext_semaphore_handle_desc.type = CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_WIN32;
        cuda_ext_semaphore_handle_desc.handle.win32.handle = vulkan_semaphore_handle(
            IsWindows8OrGreater() ? VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT :
                                    VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT);
#else
        cuda_ext_semaphore_handle_desc.type = CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD;
        cuda_ext_semaphore_handle_desc.handle.fd = vulkan_semaphore_handle(
            VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT);
#endif

        CUexternalSemaphore cuda_semaphore{};
        LUISA_CHECK_CUDA(cuImportExternalSemaphore(&cuda_semaphore, &cuda_ext_semaphore_handle_desc));

        _count++;
        auto event = luisa::new_with_allocator<CUDAEvent>(_device, vk_semaphore, cuda_semaphore);
        LUISA_VERBOSE("Created CUDA event (Vulkan timeline semaphore) in {} ms.", clock.toc());
        return event;
    }
#endif

    CUcontext cu_ctx = nullptr;
    LUISA_CHECK_CUDA(cuCtxGetCurrent(&cu_ctx));
    _count++;
    auto event = luisa::new_with_allocator<CUDAEvent>(cu_ctx);
    LUISA_VERBOSE("Created CUDA event (native CUevent timeline) in {} ms.", clock.toc());
    return event;
}

void CUDAEventManager::destroy(CUDAEvent *event) noexcept {
    event->synchronize(event->_signaled_fence.load(std::memory_order_relaxed));
    _count--;
#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
    if (event->uses_vulkan()) {
        LUISA_CHECK_CUDA(cuDestroyExternalSemaphore(event->_cuda_semaphore));
        vkDestroySemaphore(_device, event->_vk_semaphore, nullptr);
        luisa::delete_with_allocator(event);
        return;
    }
#endif
    event->_destroy_native();
    luisa::delete_with_allocator(event);
}

}// namespace luisa::compute::cuda
