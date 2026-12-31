#include <luisa/core/stl/vector.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/string.h>

#include "vulkan_instance.h"

#if !defined(NDEBUG) && !defined(LUISA_PLATFORM_APPLE)
#define LUISA_VULKAN_SWAPCHAIN_ENABLE_VALIDATION 1
#endif

namespace luisa::compute {

namespace detail {
#if LUISA_VULKAN_SWAPCHAIN_ENABLE_VALIDATION
static VkBool32 vulkan_validation_callback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                           VkDebugUtilsMessageTypeFlagsEXT types,
                                           const VkDebugUtilsMessengerCallbackDataEXT *data,
                                           void * /* user data */) noexcept {
    auto should_suppress = [&]() noexcept {
        using namespace std::string_view_literals;
        auto name = luisa::string_view{data->pMessageIdName};
        if ((types & VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT) &&
            name == "UNASSIGNED-CoreValidation-DrawState-InvalidImageLayout"sv) {
            return true;
        }
        // False positive when using host-signaled timeline semaphores for
        // cross-API synchronization (e.g., HIP/CUDA → Vulkan present).
        // The validation layer cannot track that the timeline wait in
        // vkQueueSubmit guarantees the image is in the correct layout.
        if (name == "VUID-VkPresentInfoKHR-pImageIndices-01430"sv) {
            return true;
        }
        return false;
    };
    if (should_suppress()) { return VK_FALSE; }
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        LUISA_WARNING("Vulkan Validation Error (ID = {}): {}",
                      data->pMessageIdName, data->pMessage);
    } else {
        LUISA_WARNING("Vulkan Validation Message (ID = {}): {}",
                      data->pMessageIdName, data->pMessage);
    }
    return VK_FALSE;
}
#endif
}// namespace detail

VulkanInstance::VulkanInstance(bool allow_failure) noexcept
    : _volk_initializer{} {
    if (allow_failure) {
        if (!_volk_initializer.try_init()) {
            LUISA_VERBOSE_WITH_LOCATION("Vulkan loader unavailable; skipping VulkanInstance creation.");
            return;
        }
    } else {
        _volk_initializer.init();
    }
    luisa::vector<const char *> extensions;
    extensions.reserve(5u);
    extensions.emplace_back(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
    extensions.emplace_back(VK_KHR_SURFACE_EXTENSION_NAME);
#if defined(LUISA_PLATFORM_WINDOWS)
    extensions.emplace_back(VK_KHR_WIN32_SURFACE_EXTENSION_NAME);
#elif defined(LUISA_PLATFORM_APPLE)
    extensions.emplace_back(VK_MVK_MACOS_SURFACE_EXTENSION_NAME);
#ifndef VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME
#define VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME "VK_KHR_portability_enumeration"
#endif
    extensions.emplace_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
#else
    extensions.emplace_back(VK_KHR_XLIB_SURFACE_EXTENSION_NAME);
#endif

#if LUISA_VULKAN_SWAPCHAIN_ENABLE_VALIDATION
    static constexpr std::array validation_layers{"VK_LAYER_KHRONOS_validation"};
    auto supports_validation = [allow_failure] {
        auto layer_count = 0u;
        auto res = vkEnumerateInstanceLayerProperties(&layer_count, nullptr);
        if (res != VK_SUCCESS) {
            if (allow_failure) { return false; }
            LUISA_CHECK_VULKAN(res);
        }
        luisa::vector<VkLayerProperties> available_layers(layer_count);
        res = vkEnumerateInstanceLayerProperties(&layer_count, available_layers.data());
        if (res != VK_SUCCESS) {
            if (allow_failure) { return false; }
            LUISA_CHECK_VULKAN(res);
        }
        for (auto layer : validation_layers) {
            if (!std::any_of(available_layers.cbegin(), available_layers.cend(),
                             [layer = luisa::string_view{layer}](auto available) noexcept {
                                 return layer == available.layerName;
                             })) {
                return false;
            }
        }
        return true;
    }();
    if (supports_validation) {
        extensions.emplace_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }
#endif

    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "LuisaCompute Vulkan Extension";
    app_info.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app_info.pEngineName = "LuisaCompute";
    app_info.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    app_info.apiVersion = LUISA_REQUIRED_VULKAN_VERSION;

    VkInstanceCreateInfo create_info{};
    create_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    create_info.pApplicationInfo = &app_info;

#ifdef LUISA_PLATFORM_APPLE
#define ENUMERATE_PORTABILITY_BIT (0x01)
    create_info.flags = ENUMERATE_PORTABILITY_BIT;
#endif

#if LUISA_VULKAN_SWAPCHAIN_ENABLE_VALIDATION
    VkDebugUtilsMessengerCreateInfoEXT debug_create_info{};
    if (supports_validation) {
        debug_create_info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        debug_create_info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                            VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        debug_create_info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                                        VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                                        VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        debug_create_info.pfnUserCallback = detail::vulkan_validation_callback;
        create_info.enabledLayerCount = static_cast<uint32_t>(validation_layers.size());
        create_info.ppEnabledLayerNames = validation_layers.data();
        create_info.pNext = &debug_create_info;
    }
#endif

#if LUISA_ENABLE_WAYLAND
    auto supports_wayland = [] {
        auto extension_count = 0u;
        vkEnumerateInstanceExtensionProperties(nullptr, &extension_count, nullptr);
        luisa::vector<VkExtensionProperties> available_extensions(extension_count);
        vkEnumerateInstanceExtensionProperties(nullptr, &extension_count, available_extensions.data());
        return std::any_of(available_extensions.cbegin(), available_extensions.cend(),
                           [](auto available) noexcept {
                               return luisa::string_view{available.extensionName} == VK_KHR_WAYLAND_SURFACE_EXTENSION_NAME;
                           });
    }();
    if (supports_wayland) {
        extensions.emplace_back(VK_KHR_WAYLAND_SURFACE_EXTENSION_NAME);
    }

    create_info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    create_info.ppEnabledExtensionNames = extensions.data();
    if (auto res = vkCreateInstance(&create_info, nullptr, &_instance); res != VK_SUCCESS) {
        LUISA_VERBOSE_WITH_LOCATION("Failed to create vulkan instance with wayland surface.");
        extensions.pop_back();
        create_info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
        create_info.ppEnabledExtensionNames = extensions.data();
        res = vkCreateInstance(&create_info, nullptr, &_instance);
        if (res != VK_SUCCESS) {
            if (allow_failure) {
                _instance = nullptr;
                LUISA_VERBOSE_WITH_LOCATION("Failed to create vulkan instance ({}).", luisa::to_string(res));
                return;
            }
            LUISA_CHECK_VULKAN(res);
        }
    }
#else
    create_info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    create_info.ppEnabledExtensionNames = extensions.data();
    if (auto res = vkCreateInstance(&create_info, nullptr, &_instance); res != VK_SUCCESS) {
        if (allow_failure) {
            _instance = nullptr;
            LUISA_VERBOSE_WITH_LOCATION("Failed to create vulkan instance ({}).", luisa::to_string(res));
            return;
        }
        LUISA_CHECK_VULKAN(res);
    }
#endif

    volkLoadInstance(_instance);

#if LUISA_VULKAN_SWAPCHAIN_ENABLE_VALIDATION
    if (supports_validation) {
        auto func = (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(_instance, "vkCreateDebugUtilsMessengerEXT");
        if (func != nullptr) {
            if (auto res = func(_instance, &debug_create_info, nullptr, &_debug_messenger); res != VK_SUCCESS) {
                if (!allow_failure) { LUISA_CHECK_VULKAN(res); }
                _debug_messenger = nullptr;
            }
        } else if (!allow_failure) {
            LUISA_ASSERT(func != nullptr, "Failed to load vkCreateDebugUtilsMessengerEXT.");
        }
    }
#endif
    LUISA_VERBOSE_WITH_LOCATION("Created vulkan instance.");
}

VulkanInstance::~VulkanInstance() noexcept {
    if (_instance == nullptr) { return; }
#if LUISA_VULKAN_SWAPCHAIN_ENABLE_VALIDATION
    if (_debug_messenger != nullptr) {
        if (auto func = (PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(_instance, "vkDestroyDebugUtilsMessengerEXT")) {
            func(_instance, _debug_messenger, nullptr);
        }
    }
#endif
    vkDestroyInstance(_instance, nullptr);
    LUISA_VERBOSE_WITH_LOCATION("Destroyed vulkan instance.");
}

luisa::shared_ptr<VulkanInstance> VulkanInstance::_retain(bool allow_failure) noexcept {
    static std::mutex mutex;
    static luisa::weak_ptr<VulkanInstance> weak_instance;
    std::scoped_lock lock{mutex};
    if (auto ptr = weak_instance.lock()) { return ptr; }
    luisa::shared_ptr<VulkanInstance> instance{
        new (luisa::allocate_with_allocator<VulkanInstance>()) VulkanInstance{allow_failure},
        [](auto *ptr) noexcept { luisa::delete_with_allocator(ptr); }};
    if (instance->handle() == nullptr) { return {}; }
    weak_instance = instance;
    return instance;
}

luisa::shared_ptr<VulkanInstance> VulkanInstance::retain() noexcept {
    return _retain(false);
}

luisa::shared_ptr<VulkanInstance> VulkanInstance::try_retain() noexcept {
    return _retain(true);
}

}// namespace luisa::compute
