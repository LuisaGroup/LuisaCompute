#pragma once

#if defined(_WIN32)

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <algorithm>
#include <bit>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <luisa/runtime/rhi/device_memory_info.h>
#include <Windows.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

namespace luisa::compute::detail {

// The DX backend already owns its adapter. Other backends look it up by
// device LUID below. Never use the enumeration index or the busiest adapter.
inline bool query_dxgi_memory(DeviceMemoryInfo &out, uint64_t luid,
                              IDXGIAdapter1 *adapter, DXGI_ADAPTER_DESC1 &desc) noexcept {
    if (!luid || (out.adapter_luid && *out.adapter_luid != luid) || !adapter ||
        FAILED(adapter->GetDesc1(&desc)) ||
        std::bit_cast<uint64_t>(desc.AdapterLuid) != luid ||
        (desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE | DXGI_ADAPTER_FLAG_REMOTE))) {
        return false;
    }
    out.adapter_luid = luid;
    // These are per-process WDDM snapshots, not free space. A zero budget
    // or usage greater than the budget is a valid result under pressure.
    Microsoft::WRL::ComPtr<IDXGIAdapter3> accounting;
    if (SUCCEEDED(adapter->QueryInterface(IID_PPV_ARGS(accounting.GetAddressOf()))) && accounting) {
        DXGI_QUERY_VIDEO_MEMORY_INFO memory{};
        if (SUCCEEDED(accounting->QueryVideoMemoryInfo(0u, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memory))) {
            out.local_budget_bytes = memory.Budget;
            out.local_usage_bytes = memory.CurrentUsage;
        }
        if (SUCCEEDED(accounting->QueryVideoMemoryInfo(0u, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &memory))) {
            out.nonlocal_budget_bytes = memory.Budget;
            out.nonlocal_usage_bytes = memory.CurrentUsage;
        }
    }
    MEMORYSTATUSEX ram{};
    ram.dwLength = sizeof(ram);
    if (GlobalMemoryStatusEx(&ram)) {
        out.system_available_bytes = (std::min)({ram.ullAvailPhys, ram.ullAvailPageFile, ram.ullAvailVirtual});
    }
    return true;
}

inline bool query_dxgi_memory(DeviceMemoryInfo &out, uint64_t luid) noexcept {
    if (!luid || (out.adapter_luid && *out.adapter_luid != luid)) { return false; }
    // Keep COM and driver lifetime inside the query. A function-static
    // factory in a backend DLL would release its adapter under loader lock
    // during module detach, after other driver components may have unloaded.
    std::unique_ptr<std::remove_pointer_t<HMODULE>, decltype(&FreeLibrary)> module{
        LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32), &FreeLibrary};
    if (!module) { return false; }
    auto create = reinterpret_cast<decltype(&CreateDXGIFactory1)>(
        GetProcAddress(module.get(), "CreateDXGIFactory1"));
    Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    if (!create || FAILED(create(IID_PPV_ARGS(factory.GetAddressOf()))) || !factory ||
        FAILED(factory->EnumAdapterByLuid(std::bit_cast<LUID>(luid),
                                         IID_PPV_ARGS(adapter.GetAddressOf())))) {
        return false;
    }
    DXGI_ADAPTER_DESC1 desc{};
    return query_dxgi_memory(out, luid, adapter.Get(), desc);
}

}// namespace luisa::compute::detail

#endif
