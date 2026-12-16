// Host-only tests for the Vulkan debug-utils object-name / label recording
// wrappers (src/backends/vk/vk_debug_utils.h, profiling plan A2).
// Recording stubs are installed into volk's entry-point globals, following the
// pattern of test_vk_descriptor_update_template.cpp; no Vulkan device is needed.

#include "ut/ut.hpp"

#include <volk.h>
#include <deque>
#include <string>

#include "vk_debug_utils.h"

using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

struct RecordedObjectName {
    VkObjectType type{};
    uint64_t handle{0u};
    std::string name;
};

std::deque<RecordedObjectName> g_object_names;
std::deque<std::string> g_events;

VKAPI_ATTR VkResult VKAPI_CALL stub_set_object_name(
    VkDevice, const VkDebugUtilsObjectNameInfoEXT *info) {
    if (info == nullptr) { return VK_ERROR_UNKNOWN; }
    g_object_names.push_back({info->objectType, info->objectHandle,
                              info->pObjectName == nullptr ? "" : info->pObjectName});
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL stub_begin_label(
    VkCommandBuffer, const VkDebugUtilsLabelEXT *info) {
    g_events.push_back(std::string{"begin:"} +
                       (info != nullptr && info->pLabelName != nullptr ? info->pLabelName : ""));
}

VKAPI_ATTR void VKAPI_CALL stub_end_label(VkCommandBuffer) {
    g_events.push_back("end");
}

VKAPI_ATTR void VKAPI_CALL stub_insert_label(
    VkCommandBuffer, const VkDebugUtilsLabelEXT *info) {
    g_events.push_back(std::string{"insert:"} +
                       (info != nullptr && info->pLabelName != nullptr ? info->pLabelName : ""));
}

int g_dummy_device = 0;
int g_dummy_buffer = 0;

[[nodiscard]] VkDevice fake_device() noexcept {
    return reinterpret_cast<VkDevice>(&g_dummy_device);
}
[[nodiscard]] VkCommandBuffer fake_cmd() noexcept {
    return reinterpret_cast<VkCommandBuffer>(&g_dummy_buffer);
}

struct StubInstall {
    StubInstall() {
        ::vkSetDebugUtilsObjectNameEXT = stub_set_object_name;
        ::vkCmdBeginDebugUtilsLabelEXT = stub_begin_label;
        ::vkCmdEndDebugUtilsLabelEXT = stub_end_label;
        ::vkCmdInsertDebugUtilsLabelEXT = stub_insert_label;
    }
    ~StubInstall() {
        ::vkSetDebugUtilsObjectNameEXT = nullptr;
        ::vkCmdBeginDebugUtilsLabelEXT = nullptr;
        ::vkCmdEndDebugUtilsLabelEXT = nullptr;
        ::vkCmdInsertDebugUtilsLabelEXT = nullptr;
    }
};

void test_object_names() {
    g_object_names.clear();
    lc::vk::detail::record_debug_object_name(
        fake_device(), VK_OBJECT_TYPE_PIPELINE, 0x1234u, "luisa_kernel_abc_0000000000001234");
    lc::vk::detail::record_debug_object_name(
        fake_device(), VK_OBJECT_TYPE_SHADER_MODULE, 0x5678u, "luisa_kernel_abc_0000000000001234");
    expect(g_object_names.size() == 2u);
    if (g_object_names.size() == 2u) {
        expect(g_object_names[0].type == VK_OBJECT_TYPE_PIPELINE);
        expect(g_object_names[0].handle == 0x1234u);
        expect(g_object_names[0].name == "luisa_kernel_abc_0000000000001234");
        expect(g_object_names[1].type == VK_OBJECT_TYPE_SHADER_MODULE);
        expect(g_object_names[1].handle == 0x5678u);
    }
    // Empty names and null handles are no-ops.
    lc::vk::detail::record_debug_object_name(fake_device(), VK_OBJECT_TYPE_PIPELINE, 1u, "");
    lc::vk::detail::record_debug_object_name(fake_device(), VK_OBJECT_TYPE_PIPELINE, 0u, "x");
    expect(g_object_names.size() == 2u);
}

void test_command_labels() {
    g_events.clear();
    lc::vk::detail::record_debug_label_begin(fake_cmd(), "elementwise_256");
    lc::vk::detail::record_debug_label_insert(fake_cmd(), "marker");
    lc::vk::detail::record_debug_label_end(fake_cmd());
    expect(g_events.size() == 3u);
    if (g_events.size() == 3u) {
        expect(g_events[0] == "begin:elementwise_256");
        expect(g_events[1] == "insert:marker");
        expect(g_events[2] == "end");
    }
    // Empty label is not recorded.
    g_events.clear();
    lc::vk::detail::record_debug_label_begin(fake_cmd(), "");
    lc::vk::detail::record_debug_label_end(fake_cmd());
    expect(g_events.size() == 1u && g_events[0] == "end");
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    StubInstall install;
    "vk_debug_labels_object_names"_test = test_object_names;
    "vk_debug_labels_command_ranges"_test = test_command_labels;
    return 0;
}