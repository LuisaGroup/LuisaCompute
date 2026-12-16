#pragma once

#include <volk.h>

#include <luisa/core/stl/string.h>

// Thin, header-only wrappers around the VK_EXT_debug_utils recording entry
// points. Factored out of Device so a host test can install recording stubs in
// volk's entry-point globals and assert the exact object names / labels the
// backend produces without a Vulkan device (profiling plan A2).
namespace lc::vk::detail {

inline void record_debug_object_name(VkDevice device,
                                     VkObjectType type,
                                     uint64_t handle,
                                     luisa::string_view name) noexcept {
#if defined(VK_EXT_debug_utils)
    if (device == VK_NULL_HANDLE || handle == 0u || name.empty() ||
        ::vkSetDebugUtilsObjectNameEXT == nullptr) {
        return;
    }
    luisa::string text{name};
    VkDebugUtilsObjectNameInfoEXT info{};
    info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT;
    info.pNext = nullptr;
    info.objectType = type;
    info.objectHandle = handle;
    info.pObjectName = text.c_str();
    static_cast<void>(::vkSetDebugUtilsObjectNameEXT(device, &info));
#else
    static_cast<void>(device);
    static_cast<void>(type);
    static_cast<void>(handle);
    static_cast<void>(name);
#endif
}

inline void record_debug_label_begin(VkCommandBuffer cmd,
                                     luisa::string_view label,
                                     const float color[4] = nullptr) noexcept {
#if defined(VK_EXT_debug_utils)
    if (cmd == VK_NULL_HANDLE || label.empty() ||
        ::vkCmdBeginDebugUtilsLabelEXT == nullptr) {
        return;
    }
    static constexpr float default_color[4]{0.20f, 0.70f, 1.00f, 1.00f};
    luisa::string text{label};
    VkDebugUtilsLabelEXT info{};
    info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT;
    info.pNext = nullptr;
    info.pLabelName = text.c_str();
    auto c = color != nullptr ? color : default_color;
    for (auto i = 0u; i < 4u; ++i) { info.color[i] = c[i]; }
    ::vkCmdBeginDebugUtilsLabelEXT(cmd, &info);
#else
    static_cast<void>(cmd);
    static_cast<void>(label);
    static_cast<void>(color);
#endif
}

inline void record_debug_label_end(VkCommandBuffer cmd) noexcept {
#if defined(VK_EXT_debug_utils)
    if (cmd == VK_NULL_HANDLE || ::vkCmdEndDebugUtilsLabelEXT == nullptr) {
        return;
    }
    ::vkCmdEndDebugUtilsLabelEXT(cmd);
#else
    static_cast<void>(cmd);
#endif
}

inline void record_debug_label_insert(VkCommandBuffer cmd,
                                      luisa::string_view label,
                                      const float color[4] = nullptr) noexcept {
#if defined(VK_EXT_debug_utils)
    if (cmd == VK_NULL_HANDLE || label.empty() ||
        ::vkCmdInsertDebugUtilsLabelEXT == nullptr) {
        return;
    }
    static constexpr float default_color[4]{0.20f, 0.70f, 1.00f, 1.00f};
    luisa::string text{label};
    VkDebugUtilsLabelEXT info{};
    info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT;
    info.pNext = nullptr;
    info.pLabelName = text.c_str();
    auto c = color != nullptr ? color : default_color;
    for (auto i = 0u; i < 4u; ++i) { info.color[i] = c[i]; }
    ::vkCmdInsertDebugUtilsLabelEXT(cmd, &info);
#else
    static_cast<void>(cmd);
    static_cast<void>(label);
    static_cast<void>(color);
#endif
}

}// namespace lc::vk::detail