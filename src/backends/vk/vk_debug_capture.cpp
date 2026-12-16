#include "vk_debug_capture.h"

#include <atomic>
#include <cstdlib>
#include <new>
#include <string>

#if defined(_WIN32)
#include <Windows.h>
#else
#include <dlfcn.h>
#endif

#include "../common/profile_markers.h"
#include "../common/renderdoc_app.h"
#include "device.h"
#include <luisa/core/logging.h>

namespace lc::vk {

namespace {

std::atomic_bool g_renderdoc_probed{false};
std::atomic_bool g_renderdoc_available{false};
RENDERDOC_API_1_1_2 *g_renderdoc_api{nullptr};

[[nodiscard]] bool load_renderdoc_module(void *&module_out) noexcept {
#if defined(_WIN32)
    void *module = GetModuleHandleW(L"renderdoc.dll");
    if (module == nullptr) {
        wchar_t env_dir[MAX_PATH]{};
        if (GetEnvironmentVariableW(L"RENDERDOC_DIR", env_dir, MAX_PATH) != 0u) {
            std::wstring path = std::wstring{env_dir} + L"\\renderdoc.dll";
            module = LoadLibraryW(path.c_str());
        }
    }
    if (module == nullptr) {
        module = LoadLibraryW(L"renderdoc.dll");
    }
    if (module == nullptr) {
        wchar_t program_files[MAX_PATH]{};
        if (GetEnvironmentVariableW(L"ProgramFiles", program_files, MAX_PATH) != 0u) {
            std::wstring path = std::wstring{program_files} + L"\\RenderDoc\\renderdoc.dll";
            module = LoadLibraryW(path.c_str());
        }
    }
    if (module == nullptr) { return false; }
    auto get_api = reinterpret_cast<pRENDERDOC_GetAPI>(
        GetProcAddress(static_cast<HMODULE>(module), "RENDERDOC_GetAPI"));
#else
    void *module = dlopen("librenderdoc.so", RTLD_NOW | RTLD_LOCAL);
    if (module == nullptr) {
        auto dir = std::getenv("RENDERDOC_DIR");
        if (dir != nullptr && dir[0] != '\0') {
            std::string path = std::string{dir} + "/lib/renderdoc.so";
            module = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (module == nullptr) {
                path = std::string{dir} + "/librenderdoc.so";
                module = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
            }
        }
    }
    if (module == nullptr) { return false; }
    auto get_api = reinterpret_cast<pRENDERDOC_GetAPI>(dlsym(module, "RENDERDOC_GetAPI"));
#endif
    if (get_api == nullptr) { return false; }
    void *api = nullptr;
    if (get_api(eRENDERDOC_API_Version_1_1_2, &api) != 1 || api == nullptr) {
        return false;
    }
    g_renderdoc_api = static_cast<RENDERDOC_API_1_1_2 *>(api);
    module_out = module;
    return true;
}

[[nodiscard]] bool ensure_renderdoc_api() noexcept {
    if (g_renderdoc_probed.exchange(true, std::memory_order_acq_rel)) {
        return g_renderdoc_available.load(std::memory_order_acquire);
    }
    void *module = nullptr;
    auto available = load_renderdoc_module(module) && g_renderdoc_api != nullptr;
    g_renderdoc_available.store(available, std::memory_order_release);
    return available;
}

struct VkDebugCaptureScope {
    luisa::compute::detail::ProfileMarkerForce marker_force;
    luisa::string label;
    luisa::compute::DebugCaptureOption option;
    bool marker_only{false};
};

[[nodiscard]] bool is_marker_only_tool(luisa::compute::DebugCaptureOption::Tool tool) noexcept {
    using Tool = luisa::compute::DebugCaptureOption::Tool;
    return tool == Tool::NVTX || tool == Tool::CUPTI || tool == Tool::RGP ||
           tool == Tool::PIX;
}

}// namespace

VkDebugCaptureExt::VkDebugCaptureExt(Device *device) noexcept
    : _device{device} {}

VkDebugCaptureExt::~VkDebugCaptureExt() noexcept = default;

uint64_t VkDebugCaptureExt::create_device_capture_scope(
    luisa::string_view label, const Option &option) const noexcept {
    auto *scope = new (std::nothrow) VkDebugCaptureScope{
        .label = label.empty() ? luisa::string{"luisa capture scope"} :
                                 luisa::string{label},
        .option = option,
        .marker_only = is_marker_only_tool(option.tool)};
    if (scope == nullptr) { return 0u; }
    _active_stream_handle = 0u;
    return reinterpret_cast<uint64_t>(scope);
}

uint64_t VkDebugCaptureExt::create_stream_capture_scope(
    uint64_t stream_handle, luisa::string_view label,
    const Option &option) const noexcept {
    auto handle = create_device_capture_scope(label, option);
    if (handle != 0u) { _active_stream_handle = stream_handle; }
    return handle;
}

void VkDebugCaptureExt::destroy_capture_scope(uint64_t handle) const noexcept {
    delete reinterpret_cast<VkDebugCaptureScope *>(handle);
}

void VkDebugCaptureExt::start_debug_capture(uint64_t handle) const noexcept {
    auto *scope = reinterpret_cast<VkDebugCaptureScope *>(handle);
    if (scope == nullptr) { return; }
    _device->set_capture_marker_label(scope->label);
    if (_device->frame_boundary_enabled()) {
        static_cast<void>(_device->request_frame_boundary());
    }
    using Tool = DebugCaptureOption::Tool;
    auto wants_renderdoc = scope->option.tool == Tool::AUTO ||
                           scope->option.tool == Tool::RENDERDOC;
    if (wants_renderdoc && !scope->marker_only) {
        if (ensure_renderdoc_api() && g_renderdoc_api != nullptr) {
            if (!_renderdoc_active.exchange(true, std::memory_order_acq_rel)) {
                if (!scope->option.file_name.empty()) {
                    g_renderdoc_api->SetCaptureFilePathTemplate(scope->option.file_name.c_str());
                }
                g_renderdoc_api->StartFrameCapture(nullptr, nullptr);
            }
        } else if (!_warned.exchange(true, std::memory_order_acq_rel)) {
            LUISA_WARNING(
                "RenderDoc runtime (renderdoc.dll) was not found; the capture "
                "scope will only emit Vulkan debug labels and a frame boundary.");
        }
    }
}

void VkDebugCaptureExt::stop_debug_capture() const noexcept {
    if (_renderdoc_active.exchange(false, std::memory_order_acq_rel) &&
        g_renderdoc_api != nullptr) {
        g_renderdoc_api->EndFrameCapture(nullptr, nullptr);
    }
    _device->set_capture_marker_label({});
    // A swapchain-less compute workload has no present to delimit a frame. The
    // boundary armed at scope start is consumed by the submission that carries
    // the profiled dispatch batch; if no submission happened inside the scope,
    // submit a boundary-only submission so the delimiter is still emitted
    // (profiling plan A3/A4).
    if (_device->frame_boundary_enabled()) {
        uint64_t pending_frame_id = 0u;
        if (_device->consume_pending_frame_boundary(pending_frame_id)) {
            static_cast<void>(_device->submit_frame_boundary_submission(pending_frame_id));
        }
    }
}

void VkDebugCaptureExt::mark_scope_begin(uint64_t handle) const noexcept {
    auto *scope = reinterpret_cast<VkDebugCaptureScope *>(handle);
    if (scope == nullptr) { return; }
    _device->set_capture_marker_label(scope->label);
}

void VkDebugCaptureExt::mark_scope_end(uint64_t handle) const noexcept {
    auto *scope = reinterpret_cast<VkDebugCaptureScope *>(handle);
    if (scope == nullptr) { return; }
    _device->set_capture_marker_label({});
}

}// namespace lc::vk