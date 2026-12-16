#include <atomic>
#include <new>
#include <string>

// Backend-local d3dx12.h pulls the Agility SDK headers (same include guard as
// the Windows SDK d3d12.h, so it must come first).
#include <d3dx12.h>
#if __has_include(<DXProgrammableCapture.h>)
#include <DXProgrammableCapture.h>
#else
struct DECLSPEC_UUID("9f251514-9d4d-4902-9d60-18988ab7d4b5") DECLSPEC_NOVTABLE
    IDXGraphicsAnalysis : public IUnknown {
    STDMETHOD_(void, BeginCapture)() PURE;
    STDMETHOD_(void, EndCapture)() PURE;
};
#endif

#include <luisa/core/logging.h>
#include "../../common/profile_markers.h"
#include "../../common/renderdoc_app.h"

#include "dx_debug_capture.h"
#include "LCDevice.h"

namespace lc::dx {

namespace {

std::atomic_bool g_pix_library_probed{false};
std::atomic_bool g_pix_library_available{false};
std::atomic_bool g_renderdoc_probed{false};
std::atomic_bool g_renderdoc_available{false};
RENDERDOC_API_1_1_2 *g_renderdoc_api{nullptr};

[[nodiscard]] bool try_load_capture_dll(const wchar_t *path) noexcept {
    if (path == nullptr || path[0] == L'\0') { return false; }
    auto module = LoadLibraryW(path);
    return module != nullptr;
}

[[nodiscard]] bool search_pix_install(std::wstring &out) noexcept {
    wchar_t program_files[MAX_PATH]{};
    if (GetEnvironmentVariableW(L"ProgramFiles", program_files, MAX_PATH) == 0u) {
        return false;
    }
    // Enumerate version directories under `Program Files\Microsoft PIX` and
    // pick the lexicographically last one that contains WinPixGpuCapturer.dll.
    std::wstring best;
    std::wstring pix_root = std::wstring{program_files} + L"\\Microsoft PIX\\*";
    WIN32_FIND_DATAW dir_data{};
    auto dir_find = FindFirstFileW(pix_root.c_str(), &dir_data);
    if (dir_find == INVALID_HANDLE_VALUE) { return false; }
    do {
        if ((dir_data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0u ||
            wcscmp(dir_data.cFileName, L".") == 0 ||
            wcscmp(dir_data.cFileName, L"..") == 0) {
            continue;
        }
        std::wstring candidate = std::wstring{program_files} +
                                 L"\\Microsoft PIX\\" + dir_data.cFileName +
                                 L"\\WinPixGpuCapturer.dll";
        if (GetFileAttributesW(candidate.c_str()) != INVALID_FILE_ATTRIBUTES &&
            (best.empty() || candidate > best)) {
            best = std::move(candidate);
        }
    } while (FindNextFileW(dir_find, &dir_data));
    FindClose(dir_find);
    if (best.empty()) { return false; }
    out = std::move(best);
    return true;
}

[[nodiscard]] bool load_pix_library_once() noexcept {
    if (g_pix_library_probed.exchange(true, std::memory_order_acq_rel)) {
        return g_pix_library_available.load(std::memory_order_acquire);
    }
    auto available = GetModuleHandleW(L"WinPixGpuCapturer.dll") != nullptr;
    if (!available) {
        wchar_t env_path[MAX_PATH]{};
        if (GetEnvironmentVariableW(L"PIX_GPU_CAPTURER_DLL", env_path, MAX_PATH) != 0u &&
            try_load_capture_dll(env_path)) {
            available = true;
        }
    }
    if (!available) {
        // PATH lookup and the default PIX installation.
        available = try_load_capture_dll(L"WinPixGpuCapturer.dll");
    }
    if (!available) {
        std::wstring install_path;
        if (search_pix_install(install_path)) {
            available = try_load_capture_dll(install_path.c_str());
        }
    }
    g_pix_library_available.store(available, std::memory_order_release);
    return available;
}

struct DxDebugCaptureScope {
    luisa::compute::detail::ProfileMarkerForce marker_force;
    luisa::string label;
    luisa::compute::DebugCaptureOption option;
};

}// namespace

[[nodiscard]] bool load_renderdoc_once() noexcept {
    if (g_renderdoc_probed.exchange(true, std::memory_order_acq_rel)) {
        return g_renderdoc_available.load(std::memory_order_acquire);
    }
    void *module = GetModuleHandleW(L"renderdoc.dll");
    if (module == nullptr) {
        wchar_t env_dir[MAX_PATH]{};
        if (GetEnvironmentVariableW(L"RENDERDOC_DIR", env_dir, MAX_PATH) != 0u) {
            std::wstring path = std::wstring{env_dir} + L"\\renderdoc.dll";
            module = LoadLibraryW(path.c_str());
        }
    }
    if (module == nullptr) { module = LoadLibraryW(L"renderdoc.dll"); }
    if (module == nullptr) {
        wchar_t program_files[MAX_PATH]{};
        if (GetEnvironmentVariableW(L"ProgramFiles", program_files, MAX_PATH) != 0u) {
            std::wstring path = std::wstring{program_files} + L"\\RenderDoc\\renderdoc.dll";
            module = LoadLibraryW(path.c_str());
        }
    }
    bool available = false;
    if (module != nullptr) {
        auto get_api = reinterpret_cast<pRENDERDOC_GetAPI>(
            GetProcAddress(static_cast<HMODULE>(module), "RENDERDOC_GetAPI"));
        void *api = nullptr;
        if (get_api != nullptr &&
            get_api(eRENDERDOC_API_Version_1_1_2, &api) == 1 && api != nullptr) {
            g_renderdoc_api = static_cast<RENDERDOC_API_1_1_2 *>(api);
            available = true;
        }
    }
    g_renderdoc_available.store(available, std::memory_order_release);
    return available;
}

bool ensure_pix_capture_library() noexcept {
    return load_pix_library_once();
}

DxDebugCaptureExt::DxDebugCaptureExt(LCDevice *device) noexcept
    : _device{device} {}

DxDebugCaptureExt::~DxDebugCaptureExt() noexcept {
    if (_analysis != nullptr) {
        static_cast<IDXGraphicsAnalysis *>(_analysis)->Release();
        _analysis = nullptr;
    }
}

uint64_t DxDebugCaptureExt::create_device_capture_scope(
    luisa::string_view label, const Option &option) const noexcept {
    auto *scope = new (std::nothrow) DxDebugCaptureScope{
        .label = label.empty() ? luisa::string{"luisa capture scope"} :
                                 luisa::string{label},
        .option = option};
    return reinterpret_cast<uint64_t>(scope);
}

uint64_t DxDebugCaptureExt::create_stream_capture_scope(
    uint64_t stream_handle, luisa::string_view label,
    const Option &option) const noexcept {
    static_cast<void>(stream_handle);
    return create_device_capture_scope(label, option);
}

void DxDebugCaptureExt::destroy_capture_scope(uint64_t handle) const noexcept {
    delete reinterpret_cast<DxDebugCaptureScope *>(handle);
}

void DxDebugCaptureExt::start_debug_capture(uint64_t handle) const noexcept {
    auto *scope = reinterpret_cast<DxDebugCaptureScope *>(handle);
    _device->set_capture_scope_label(
        scope != nullptr ? luisa::string_view{scope->label.data(), scope->label.size()} :
                           luisa::string_view{});
    using Tool = DebugCaptureOption::Tool;
    auto tool = scope != nullptr ? scope->option.tool : Tool::AUTO;
    auto renderdoc_loaded = GetModuleHandleW(L"renderdoc.dll") != nullptr;
    auto try_renderdoc = [&]() noexcept -> bool {
        if (!load_renderdoc_once() || g_renderdoc_api == nullptr) { return false; }
        if (scope != nullptr && !scope->option.file_name.empty()) {
            g_renderdoc_api->SetCaptureFilePathTemplate(scope->option.file_name.c_str());
        }
        if (_renderdoc_active.exchange(true, std::memory_order_acq_rel)) { return true; }
        auto *native = _device->native_device.device.Get();
        g_renderdoc_api->StartFrameCapture(static_cast<void *>(native), nullptr);
        return true;
    };
    // Prefer RenderDoc whenever it is already injected (renderdoccmd capture) or
    // explicitly requested; otherwise use PIX's IDXGraphicsAnalysis.
    auto wants_renderdoc = tool == Tool::RENDERDOC ||
                           (tool == Tool::AUTO && renderdoc_loaded);
    if (wants_renderdoc && try_renderdoc()) { return; }
    auto wants_pix = tool == Tool::PIX || tool == Tool::AUTO;
    if (wants_pix) {
        auto loaded = ensure_pix_capture_library();
        if (!loaded) {
            if (tool == Tool::PIX && !_warned.exchange(true, std::memory_order_acq_rel)) {
                LUISA_WARNING(
                    "WinPixGpuCapturer.dll was not found; PIX programmatic capture "
                    "is unavailable. Install Microsoft PIX or set PIX_GPU_CAPTURER_DLL.");
            }
        } else {
            if (_analysis == nullptr) {
                IDXGraphicsAnalysis *analysis = nullptr;
                HRESULT hr = D3D12GetDebugInterface(IID_PPV_ARGS(&analysis));
                if (FAILED(hr) || analysis == nullptr) {
                    // PIX 2507's WinPixGpuCapturer.dll hooks DXGIGetDebugInterface1
                    // rather than D3D12GetDebugInterface, matching the documented
                    // DXProgrammableCapture.h entry point. Try both so older PIX
                    // builds and the current one both work.
                    using DXGIGetDebugInterface1Fn = HRESULT(WINAPI *)(UINT, REFIID, void **);
                    auto dxgi = GetModuleHandleW(L"dxgi.dll");
                    auto get_interface = dxgi == nullptr ?
                                             nullptr :
                                             reinterpret_cast<DXGIGetDebugInterface1Fn>(
                                                 GetProcAddress(dxgi, "DXGIGetDebugInterface1"));
                    if (get_interface != nullptr) {
                        analysis = nullptr;
                        hr = get_interface(0u, IID_PPV_ARGS(&analysis));
                    }
                }
                if (SUCCEEDED(hr) && analysis != nullptr) { _analysis = analysis; }
            }
            if (_analysis != nullptr) {
                if (!_capture_active.exchange(true, std::memory_order_acq_rel)) {
                    static_cast<IDXGraphicsAnalysis *>(_analysis)->BeginCapture();
                }
                return;
            }
        }
    }
    if ((tool == Tool::AUTO || tool == Tool::RENDERDOC) && try_renderdoc()) { return; }
    if (!_warned.exchange(true, std::memory_order_acq_rel)) {
        LUISA_WARNING("No usable DX12 programmatic capture backend (PIX nor RenderDoc) is available.");
    }
}

void DxDebugCaptureExt::stop_debug_capture() const noexcept {
    _device->set_capture_scope_label({});
    if (_analysis != nullptr &&
        _capture_active.exchange(false, std::memory_order_acq_rel)) {
        static_cast<IDXGraphicsAnalysis *>(_analysis)->EndCapture();
    }
    if (_renderdoc_active.exchange(false, std::memory_order_acq_rel) &&
        g_renderdoc_api != nullptr) {
        auto *native = _device->native_device.device.Get();
        g_renderdoc_api->EndFrameCapture(static_cast<void *>(native), nullptr);
    }
}

void DxDebugCaptureExt::mark_scope_begin(uint64_t handle) const noexcept {
    auto *scope = reinterpret_cast<DxDebugCaptureScope *>(handle);
    if (scope == nullptr) { return; }
    _device->set_capture_scope_label(
        luisa::string_view{scope->label.data(), scope->label.size()});
}

void DxDebugCaptureExt::mark_scope_end(uint64_t handle) const noexcept {
    static_cast<void>(handle);
    _device->set_capture_scope_label({});
}

}// namespace lc::dx