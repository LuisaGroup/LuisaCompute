#pragma once

#include <atomic>
#include <cuda.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/vector.h>

#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
#include "../common/vulkan_instance.h"
#endif

namespace luisa::compute::cuda {

class CUDAEventManager;

class CUDAEvent {

    friend class CUDAEventManager;

public:
    struct NativeTimeline;

private:
#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
    VkDevice _device{nullptr};
    VkSemaphore _vk_semaphore{VK_NULL_HANDLE};
    CUexternalSemaphore _cuda_semaphore{nullptr};
#endif
    luisa::unique_ptr<NativeTimeline> _native;
    std::atomic_uint64_t _signaled_fence{};

    void _destroy_native() noexcept;

public:
#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
    CUDAEvent(VkDevice device,
              VkSemaphore vk_semaphore,
              CUexternalSemaphore cuda_semaphore) noexcept;
    [[nodiscard]] auto vk_semaphore() const noexcept { return _vk_semaphore; }
    [[nodiscard]] bool uses_vulkan() const noexcept { return _vk_semaphore != VK_NULL_HANDLE; }
#else
    [[nodiscard]] bool uses_vulkan() const noexcept { return false; }
#endif
    explicit CUDAEvent(CUcontext cu_context) noexcept;
    ~CUDAEvent() noexcept;

    [[nodiscard]] auto handle() const noexcept {
#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
        return _cuda_semaphore;
#else
        return static_cast<void *>(nullptr);
#endif
    }
    void notify(uint64_t value) noexcept;
    void signal(CUstream stream, uint64_t value) noexcept;
    void wait(CUstream stream, uint64_t value) noexcept;
    void synchronize(uint64_t value) noexcept;
    [[nodiscard]] uint64_t signaled_value() noexcept;
    [[nodiscard]] bool is_completed(uint64_t value) noexcept;

    // make this public, called by extensions
    void _mark_signal_fence(uint64_t fence) noexcept {
        uint64_t old_val = _signaled_fence.load(std::memory_order_relaxed);
        while (fence > old_val &&
               !_signaled_fence.compare_exchange_weak(
                   old_val, fence,
                   std::memory_order_release,
                   std::memory_order_relaxed)) {
            LUISA_INTRIN_PAUSE();
        }
    }
};

class CUDAEventManager {

private:
#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
    luisa::shared_ptr<VulkanInstance> _instance;
    VkPhysicalDevice _physical_device{nullptr};
    VkDevice _device{nullptr};
    bool _external_vk_device : 1 {false};
    bool _use_vulkan : 1 {false};
    uint64_t _addr_vkGetSemaphoreHandle{0u};
#endif
    std::atomic<size_t> _count{0u};

public:
#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
    explicit CUDAEventManager(const CUuuid &uuid, VkPhysicalDevice physical_device = nullptr, VkDevice device = nullptr) noexcept;
#else
    explicit CUDAEventManager(const CUuuid &uuid) noexcept;
#endif
    ~CUDAEventManager() noexcept;
    CUDAEventManager(CUDAEventManager &&) noexcept = delete;
    CUDAEventManager(const CUDAEventManager &) noexcept = delete;
    CUDAEventManager &operator=(CUDAEventManager &&) noexcept = delete;
    CUDAEventManager &operator=(const CUDAEventManager &) noexcept = delete;
    [[nodiscard]] CUDAEvent *create() noexcept;
    void destroy(CUDAEvent *event) noexcept;
};

}// namespace luisa::compute::cuda
