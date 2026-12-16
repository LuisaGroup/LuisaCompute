#include <new>

#include <nvtx3/nvToolsExt.h>

#include <luisa/core/logging.h>

#include "cuda_debug_capture.h"
#include "cuda_device.h"
#include "cuda_error.h"
#include "../common/profile_markers.h"

namespace luisa::compute::cuda {

namespace {

using ProfilerControlFn = CUresult(CUDAAPI *)(void);

// CUDA 13 dropped the driver-API profiler wrapper from cuda.h; resolve it
// dynamically so the extension works on every driver that still exports it and
// fails closed (warning once) otherwise.
[[nodiscard]] ProfilerControlFn resolve_profiler_control(const char *symbol) noexcept {
    void *pfn = nullptr;
#if defined(CUDA_VERSION) && CUDA_VERSION >= 11030
    if (cuGetProcAddress(symbol, &pfn, 12000, CU_GET_PROC_ADDRESS_DEFAULT, nullptr) == CUDA_SUCCESS &&
        pfn != nullptr) {
        return reinterpret_cast<ProfilerControlFn>(pfn);
    }
#else
    static_cast<void>(symbol);
#endif
    return nullptr;
}

struct CUDADebugCaptureScope {
    luisa::compute::detail::ProfileMarkerForce marker_force;
    luisa::string label;
    DebugCaptureOption option;
    bool nvtx_pushed{false};
};

[[nodiscard]] luisa::string scope_label(luisa::string_view label) noexcept {
    return label.empty() ? luisa::string{"luisa capture scope"} : luisa::string{label};
}

}// namespace

CUDADebugCaptureExt::CUDADebugCaptureExt(CUDADevice *device) noexcept
    : _device{device} {}

CUDADebugCaptureExt::~CUDADebugCaptureExt() noexcept = default;

uint64_t CUDADebugCaptureExt::create_device_capture_scope(
    luisa::string_view label, const Option &option) const noexcept {
    auto *scope = new (std::nothrow) CUDADebugCaptureScope{
        .label = scope_label(label), .option = option};
    return reinterpret_cast<uint64_t>(scope);
}

uint64_t CUDADebugCaptureExt::create_stream_capture_scope(
    uint64_t stream_handle, luisa::string_view label,
    const Option &option) const noexcept {
    static_cast<void>(stream_handle);
    return create_device_capture_scope(label, option);
}

void CUDADebugCaptureExt::destroy_capture_scope(uint64_t handle) const noexcept {
    auto *scope = reinterpret_cast<CUDADebugCaptureScope *>(handle);
    if (scope == nullptr) { return; }
    if (scope->nvtx_pushed) {
        nvtxRangePop();
        scope->nvtx_pushed = false;
    }
    delete scope;
}

void CUDADebugCaptureExt::start_debug_capture(uint64_t handle) const noexcept {
    static_cast<void>(handle);
    if (_profiler_active.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    auto result = _device->with_handle([] {
        auto fn = resolve_profiler_control("cuProfilerStart");
        return fn != nullptr ? fn() : CUDA_ERROR_NOT_FOUND;
    });
    if (result != CUDA_SUCCESS) {
        _profiler_active.store(false, std::memory_order_release);
        if (!_profiler_warned.exchange(true, std::memory_order_acq_rel)) {
            LUISA_WARNING(
                "cuProfilerStart failed ({}); capture scope will only emit NVTX ranges.",
                static_cast<int>(result));
        }
    }
}

void CUDADebugCaptureExt::stop_debug_capture() const noexcept {
    if (!_profiler_active.exchange(false, std::memory_order_acq_rel)) {
        return;
    }
    auto result = _device->with_handle([] {
        auto fn = resolve_profiler_control("cuProfilerStop");
        return fn != nullptr ? fn() : CUDA_ERROR_NOT_FOUND;
    });
    if (result != CUDA_SUCCESS) {
        if (!_profiler_warned.exchange(true, std::memory_order_acq_rel)) {
            LUISA_WARNING(
                "cuProfilerStop failed ({}).", static_cast<int>(result));
        }
    }
}

void CUDADebugCaptureExt::mark_scope_begin(uint64_t handle) const noexcept {
    auto *scope = reinterpret_cast<CUDADebugCaptureScope *>(handle);
    if (scope == nullptr || scope->nvtx_pushed) { return; }
    nvtxRangePushA(scope->label.c_str());
    scope->nvtx_pushed = true;
}

void CUDADebugCaptureExt::mark_scope_end(uint64_t handle) const noexcept {
    auto *scope = reinterpret_cast<CUDADebugCaptureScope *>(handle);
    if (scope == nullptr || !scope->nvtx_pushed) { return; }
    nvtxRangePop();
    scope->nvtx_pushed = false;
}

}// namespace luisa::compute::cuda