#include <DXRuntime/Device.h>
#include <Resource/DescriptorHeap.h>
#include <Resource/DefaultBuffer.h>
#include <DXRuntime/GlobalSamplers.h>
#include <Resource/GpuAllocator.h>
#include <Shader/BuiltinKernel.h>
#ifndef LUISA_ENABLE_XIR
#include "../../common/hlsl/shader_compiler.h"
#endif
#include <Shader/ComputeShader.h>
#include "../DXApi/dx_debug_capture.h"
#include "../../common/profile_markers.h"
#include <luisa/core/intrin.h>
#include <luisa/core/logging.h>
#include <luisa/runtime/context.h>
#include <luisa/core/stl/algorithm.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#ifdef LUISA_DX_SDK
extern "C" extern const uint32_t D3D12SDKVersion = D3D12_PREVIEW_SDK_VERSION;

extern "C" extern LPCSTR D3D12SDKPath = ".\\D3D12\\";
#endif

namespace lc::dx {
static ID3D12Device *last_device_handle = nullptr;

DirectXHeap DXAllocatorImpl::allocate_buffer_heap(
    luisa::string_view name,
    uint64_t target_size_in_bytes,
    D3D12_HEAP_TYPE heap_type,
    D3D12_HEAP_FLAGS extra_flags) const noexcept {
    DirectXHeap heap{};
    heap.handle = device->default_allocator->AllocateBufferHeap(device, name, target_size_in_bytes, heap_type, &heap.heap, &heap.offset, extra_flags);
    return heap;
}
DirectXHeap DXAllocatorImpl::allocate_texture_heap(
    vstd::string_view name,
    size_t size_bytes,
    bool is_render_texture,
    D3D12_HEAP_FLAGS extra_flags) const noexcept {
    DirectXHeap heap{};
    heap.handle = device->default_allocator->AllocateTextureHeap(device, name, size_bytes, &heap.heap, &heap.offset, extra_flags);
    return heap;
}
void DXAllocatorImpl::deallocate_heap(uint64_t handle) const noexcept {
    device->default_allocator->Release(handle);
}
#ifndef LUISA_ENABLE_XIR
static luisa::spin_mutex g_dxc_mutex;
static vstd::StackObject<hlsl::ShaderCompiler, false> g_dxc_compiler;
static int32 g_dxc_ref_count = 0;
#endif

Device::LazyLoadShader::~LazyLoadShader() {}
namespace {
struct AdapterCandidate {
    ComPtr<IDXGIAdapter1> adapter;
    DXGI_ADAPTER_DESC1 desc;
    size_t index;
    [[nodiscard]] luisa::string name() const {
        auto n = WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, nullptr, 0, nullptr, nullptr);
        if (n <= 0) { return {}; }
        luisa::string result(static_cast<size_t>(n), '\0');
        WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, result.data(), n, nullptr, nullptr);
        result.pop_back();
        return result;
    }
};

// Keep the public indices in DXGI order. Ranking is only applied to the
// private copy used for automatic selection.
[[nodiscard]] auto enumerate_adapters(IDXGIFactory2 *factory) {
    luisa::vector<AdapterCandidate> candidates;
    for (auto i = 0u;; ++i) {
        ComPtr<IDXGIAdapter1> adapter;
        auto hr = factory->EnumAdapters1(i, adapter.GetAddressOf());
        if (hr == DXGI_ERROR_NOT_FOUND) { break; }
        ThrowIfFailed(hr);
        DXGI_ADAPTER_DESC1 desc{};
        ThrowIfFailed(adapter->GetDesc1(&desc));
        if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0) {
            candidates.emplace_back(AdapterCandidate{std::move(adapter), desc, candidates.size()});
        }
    }
    return candidates;
}
}// namespace

Device::LazyLoadShader::LazyLoadShader(LoadFunc load_func) : _load_func(load_func) {}
Device::~Device() {
    //lcmdSig.destroy();
#ifndef LUISA_ENABLE_XIR
#ifndef LC_NO_HLSL_BUILTIN
    std::lock_guard lck(g_dxc_mutex);
    if (--g_dxc_ref_count == 0) {
        g_dxc_compiler.destroy();
    }
#endif
#endif
}

namespace {

[[nodiscard]] uint32_t dx_sync_spin_us() noexcept {
    static auto const spin_us = [] {
        if (const char *raw = std::getenv("LUISA_DX_SYNC_SPIN_US");
            raw != nullptr && raw[0] != '\0') {
            char *end = nullptr;
            const auto parsed = std::strtoul(raw, &end, 10);
            if (end != raw && *end == '\0') {
                return static_cast<uint32_t>(parsed);
            }
        }
        return 500u;
    }();
    return spin_us;
}

struct ThreadLocalWaitEvent {
    HANDLE handle{nullptr};
    ~ThreadLocalWaitEvent() noexcept {
        if (handle != nullptr) {
            CloseHandle(handle);
        }
    }
    [[nodiscard]] HANDLE get() noexcept {
        if (handle == nullptr) {
            handle = CreateEventEx(nullptr, nullptr, 0, EVENT_ALL_ACCESS);
        }
        return handle;
    }
};

}// namespace

void Device::wait_fence(ID3D12Fence *fence, uint64 fenceIndex) {
    if (fenceIndex <= 0) return;
    if (device_settings && device_settings->SyncFence(fence, fenceIndex)) return;
    if (fence->GetCompletedValue() >= fenceIndex) return;
    if (const auto spin_us = dx_sync_spin_us(); spin_us > 0u) {
        const auto spin_start = std::chrono::steady_clock::now();
        for (;;) {
            for (uint32_t i = 0u; i < 64u; ++i) {
                if (fence->GetCompletedValue() >= fenceIndex) return;
                for (uint32_t p = 0u; p < 8u; ++p) {
                    LUISA_INTRIN_PAUSE();
                }
            }
            const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                        std::chrono::steady_clock::now() - spin_start)
                                        .count();
            if (elapsed_us >= static_cast<int64_t>(spin_us)) {
                break;
            }
        }
    }
    thread_local ThreadLocalWaitEvent tl_event;
    HANDLE eventHandle = tl_event.get();
    if (fence->GetCompletedValue() < fenceIndex) {
        ThrowIfFailed(fence->SetEventOnCompletion(fenceIndex, eventHandle));
        WaitForSingleObject(eventHandle, INFINITE);
    }
}
ComputeShader *Device::LazyLoadShader::get(Device *self) {
    if (!_shader) {
        _shader = vstd::create_unique(_load_func(self));
    }
    return _shader.get();
}
bool Device::LazyLoadShader::check(Device *self) {
    if (_shader) return true;
    _shader = vstd::create_unique(_load_func(self));
    return static_cast<bool>(_shader);
}

#ifndef LUISA_ENABLE_XIR
hlsl::ShaderCompiler *Device::compiler() {
    return g_dxc_compiler ? g_dxc_compiler.ptr() : nullptr;
}
#endif
Device::Device(Context &&ctx, DeviceConfig const *settings)
    : set_bindless_kernel(BuiltinKernel::load_bindless_set_kernel),
      set_accel_kernel(BuiltinKernel::load_accel_set_kernel),
      cluster_build_info_kernel(BuiltinKernel::load_cluster_build_info_kernel),
      bc6_try_mode_g10(BuiltinKernel::load_bc6_try_mode_g10cs_kernel),
      bc6_try_mode_le10(BuiltinKernel::load_bc6_try_mode_le10cs_kernel),
      bc6_encode_block(BuiltinKernel::load_bc6_encode_block_cs_kernel),
      bc7_try_mode_456(BuiltinKernel::load_bc7_try_mode_456cs_kernel),
      bc7_try_mode_137(BuiltinKernel::load_bc7_try_mode_137cs_kernel),
      bc7_try_mode_02(BuiltinKernel::load_bc7_try_mode_02cs_kernel),
      bc7_encode_block(BuiltinKernel::load_bc7_encode_block_cs_kernel) {
    using Microsoft::WRL::ComPtr;
    // Load PIX's capture hook before D3D12 device creation only when profiling
    // is opted in. A normal (non-profiled) device creation never probes or loads
    // PIX; PIX_GPU_CAPTURER_DLL explicitly requests the same preload.
    if (luisa::compute::detail::profile_markers_enabled() ||
        std::getenv("PIX_GPU_CAPTURER_DLL") != nullptr) [[unlikely]] {
        static_cast<void>(ensure_pix_capture_library());
    }
    size_t index{std::numeric_limits<size_t>::max()};
    bool use_runtime = true;
    bool headless = false;
    bool use_lmdb = false;
    bool use_experimental = false;
    if (settings) {
        index = settings->device_index;
        // The DX backend always needs a real D3D12 device for compute and
        // shader AOT compilation, even when the caller requests headless mode.
        // Headless only affects surface/swapchain-less operation and the
        // file-IO layer, not device creation.
        headless = settings->headless;
        use_lmdb = settings->use_lmdb;
        max_allocator_count = settings->inqueue_buffer_limit ? 2 : std::numeric_limits<size_t>::max();
        file_io = settings->binary_io;
        profiler = settings->profiler;
        if (settings->extension) {
            device_settings = luisa::unique_ptr<DirectXDeviceConfigExt>{
                static_cast<DirectXDeviceConfigExt *>(settings->extension.release())};
            use_experimental = device_settings->UseExperimental();
        }
    }
    // The settings extension seeds the runtime command-reorder switch. It can
    // still be flipped later through CommandReorderExt, and
    // LUISA_DISABLE_COMMAND_REORDER=1 wins over both.
    _command_reorder.seed(device_settings ? device_settings->EnableCommandReorder() : true);
#ifndef LUISA_ENABLE_XIR
#ifndef LC_NO_HLSL_BUILTIN
    if (!device_settings || device_settings->LoadDXC()) {
        std::lock_guard lck(g_dxc_mutex);
        if (g_dxc_ref_count == 0) {
            g_dxc_compiler.create(ctx.runtime_directory(), false);
        }
        g_dxc_ref_count++;
    }
#endif
#endif
    if (file_io == nullptr) {
        ser_visitor = vstd::make_unique<DefaultBinaryIO>(std::move(ctx), headless, use_lmdb);
        file_io = ser_visitor.get();
    }
    if (use_runtime) {
        bool use_dred = false;
        luisa::optional<DirectXDeviceConfigExt::ExternalDevice> ext_device;
        luisa::optional<DirectXDeviceConfigExt::GPUAllocatorSettings> alloc_settings;
        if (device_settings) {
            ext_device = device_settings->CreateExternalDevice();
            alloc_settings = device_settings->GetGPUAllocatorSettings();
            use_dred = device_settings->UseDRED();
        }
        auto backend_owned_device = !ext_device || !ext_device->device;
        auto raytracing_preview_requested = backend_owned_device && device_settings &&
                                            device_settings->UseRaytracingPreview();
        auto experimental_shader_models_requested = use_experimental && backend_owned_device;
        bool raytracing_preview_enabled = false;
        bool experimental_features_enabled = false;
        // Experimental-feature enablement is process-global and replaces the
        // complete feature set, so request preview ray tracing and shader models
        // together. Only change it by explicit request, and never behind an
        // imported device's back.
        if (raytracing_preview_requested || experimental_shader_models_requested) {
            std::array<UUID, 2u> requested_features{};
            uint32_t requested_feature_count = 0u;
            if (raytracing_preview_requested) {
                requested_features[requested_feature_count++] = D3D12RaytracingPreview;
            }
            if (experimental_shader_models_requested) {
                requested_features[requested_feature_count++] = D3D12ExperimentalShaderModels;
            }
            auto hr = D3D12EnableExperimentalFeatures(
                requested_feature_count, requested_features.data(), nullptr, nullptr);
            raytracing_preview_enabled = raytracing_preview_requested && SUCCEEDED(hr);
            experimental_features_enabled = experimental_shader_models_requested && SUCCEEDED(hr);
            if (FAILED(hr)) {
                LUISA_WARNING(
                    "Failed to enable the requested D3D12 experimental features: 0x{:08x}. "
                    "Continuing without experimental features.",
                    static_cast<uint32_t>(hr));
                if (raytracing_preview_requested) {
                    LUISA_VERBOSE(
                        "D3D12RaytracingPreview was not enabled; cluster support "
                        "depends on the runtime's retail capability.");
                }
            }
        }
        if (device_settings) {
            device_settings->SetExperimentalFeaturesEnabled(experimental_features_enabled);
        }
        auto gen_adapter_guid = [](DXGI_ADAPTER_DESC1 const &desc) {
            struct AdapterInfo {
                WCHAR Description[128];
                UINT VendorId;
                UINT DeviceId;
                UINT SubSysId;
                UINT Revision;
            };
            AdapterInfo info;
            std::memcpy(info.Description, desc.Description, sizeof(WCHAR) * 128);
            info.VendorId = desc.VendorId;
            info.DeviceId = desc.DeviceId;
            info.SubSysId = desc.SubSysId;
            info.Revision = desc.Revision;
            return vstd::MD5{vstd::span<uint8_t const>{reinterpret_cast<uint8_t const *>(&info), sizeof(AdapterInfo)}};
        };
        if (ext_device && ext_device->device) {
            device = {static_cast<ID3D12Device5 *>(ext_device->device), false};
            if (ext_device->factory) {
                dxgi_factory = {ext_device->factory, false};
            } else {
                ThrowIfFailed(CreateDXGIFactory2(0, IID_PPV_ARGS(dxgi_factory.GetAddressOf())));
                // IDXGIFactory *pDxgiFactory;
                // ThrowIfFailed(adapter->GetParent(IID_PPV_ARGS(&pDxgiFactory)));
                // dxgi_factory = {static_cast<IDXGIFactory2 *>(pDxgiFactory), true};
            }
            if (ext_device->adapter) {
                adapter = {ext_device->adapter, false};
            } else {
                DxPtr<IDXGIAdapter1> local_adapter;
                auto device_id = device->GetAdapterLuid();
                for (auto adapter_index = 0u; dxgi_factory->EnumAdapters1(adapter_index, local_adapter.GetAddressOf()) != DXGI_ERROR_NOT_FOUND; adapter_index++) {
                    DXGI_ADAPTER_DESC1 desc;
                    local_adapter->GetDesc1(&desc);
                    if (std::memcmp(&desc.AdapterLuid, &device_id, sizeof(LUID)) == 0) {
                        adapter = std::move(local_adapter);
                        break;
                    }
                }
                if (!adapter) {
                    LUISA_ERROR("Adapter not found.");
                }
                // IDXGIDevice *pDXGIDevice = nullptr;
                // auto dispose_pDXGIDevice = vstd::scope_exit([&] {
                //     if (pDXGIDevice)
                //         pDXGIDevice->Release();
                // });
                // ThrowIfFailed(device->QueryInterface(IID_PPV_ARGS(&pDXGIDevice)));
                // // Query for IDXGIAdapter from IDXGIDevice
                // IDXGIAdapter *pAdapter = nullptr;
                // ThrowIfFailed(pDXGIDevice->GetAdapter(&pAdapter));
                // adapter = {static_cast<IDXGIAdapter1 *>(pAdapter), true};
            }
            DXGI_ADAPTER_DESC1 desc;
            adapter->GetDesc1(&desc);
            adapter_id = gen_adapter_guid(desc);
        } else {
            uint32_t dxgi_factory_flags = 0;
#ifndef NDEBUG
            // Enable the debug layer (requires the Graphics Tools "optional feature").
            // NOTE: Enabling the debug layer after device creation will invalidate the active device.
            {
                ComPtr<ID3D12Debug> debugController;
                if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debugController)))) {
                    debugController->EnableDebugLayer();

                    // Enable additional debug layers.
                    dxgi_factory_flags |= DXGI_CREATE_FACTORY_DEBUG;
                }
            }
            ComPtr<ID3D12DeviceRemovedExtendedDataSettings> pDredSettings;
            if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&pDredSettings)))) {
                // Turn on AutoBreadcrumbs and Page Fault reporting
                pDredSettings->SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                pDredSettings->SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
#ifdef __ID3D12DeviceRemovedExtendedDataSettings1_INTERFACE_DEFINED__
                ComPtr<ID3D12DeviceRemovedExtendedDataSettings1> pDredSettings1;
                if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&pDredSettings1)))) {
                    pDredSettings1->SetBreadcrumbContextEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                }
#endif
                LUISA_WARNING("DRED settings enable");
            } else {
                LUISA_WARNING("DRED settings disable");
            }
#endif
            if (use_dred) {
#ifdef __ID3D12DeviceRemovedExtendedDataSettings2_INTERFACE_DEFINED__
                ComPtr<ID3D12DeviceRemovedExtendedDataSettings2> pDredSettings2;
                if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&pDredSettings2)))) {
                    pDredSettings2->SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                    pDredSettings2->SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                    pDredSettings2->UseMarkersOnlyAutoBreadcrumbs(true);// LightweightDRED
                    LUISA_WARNING("LightweightDRED settings enable");
                } else {
                    LUISA_WARNING("LightweightDRED settings disable");
                }
#endif
            }
            ThrowIfFailed(CreateDXGIFactory2(dxgi_factory_flags, IID_PPV_ARGS(dxgi_factory.GetAddressOf())));
            auto candidates = enumerate_adapters(dxgi_factory.Get());
            auto automatic = index == std::numeric_limits<size_t>::max();
            LUISA_ASSERT(!candidates.empty(), "No hardware DXGI adapters are visible.");
            LUISA_ASSERT(automatic || index < candidates.size(),
                         "DX adapter index out of range (required = {}, count = {}).",
                         index, candidates.size());
            if (automatic) {
                std::stable_sort(candidates.begin(), candidates.end(), [](auto &&a, auto &&b) {
                    return a.desc.DedicatedVideoMemory > b.desc.DedicatedVideoMemory;
                });
            }
            DxPtr<ID3D12Device5> fallback;
            size_t selected = candidates.size();
            auto create_d3d12_device = [this, &fallback, raytracing_preview_enabled,
                                        experimental_features_enabled](IDXGIAdapter1 *selected_adapter) {
                auto hr = D3D12CreateDevice(
                    selected_adapter, D3D_FEATURE_LEVEL_12_1, IID_PPV_ARGS(device.GetAddressOf()));
                if (SUCCEEDED(hr) || !raytracing_preview_enabled || fallback.Get()) { return hr; }

                // RaytracingPreview is process-global. The failed attempt did not
                // create this device, so replace the feature set and retry once on
                // the same adapter. Preserve experimental shader models when they
                // were successfully requested alongside the preview.
                LUISA_WARNING(
                    "D3D12CreateDevice with D3D12RaytracingPreview failed: 0x{:08x}. "
                    "Attempting to retry without the preview; cluster acceleration "
                    "structures will be unavailable on the fallback device.",
                    static_cast<uint32_t>(hr));
                device.Clear();
                auto fallback_feature_count = experimental_features_enabled ? 1u : 0u;
                auto fallback_features = experimental_features_enabled ? &D3D12ExperimentalShaderModels : nullptr;
                auto fallback_hr = D3D12EnableExperimentalFeatures(
                    fallback_feature_count, fallback_features, nullptr, nullptr);
                if (FAILED(fallback_hr)) {
                    LUISA_WARNING(
                        "Failed to disable D3D12RaytracingPreview after device creation "
                        "failed: 0x{:08x}.",
                        static_cast<uint32_t>(fallback_hr));
                    return hr;
                }
                return D3D12CreateDevice(
                    selected_adapter, D3D_FEATURE_LEVEL_12_1, IID_PPV_ARGS(device.GetAddressOf()));
            };

            // An explicit index is authoritative. Otherwise prefer inline
            // ray queries, retaining the first usable compute-only device
            // if none of the adapters support DXR 1.1.
            for (size_t i = 0; i < candidates.size(); ++i) {
                auto &candidate = candidates[i];
                if (!automatic && candidate.index != index) { continue; }
                auto hr = create_d3d12_device(candidate.adapter.Get());
                if (FAILED(hr)) {
                    if (!automatic) { ThrowIfFailed(hr); }
                    LUISA_WARNING("Cannot create DX device {}: 0x{:08x}.", candidate.name(), static_cast<uint32_t>(hr));
                    continue;
                }
                D3D12_FEATURE_DATA_D3D12_OPTIONS5 options{};
                if (!automatic ||
                    (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &options, sizeof(options))) &&
                     options.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1)) {
                    selected = i;
                    break;
                }
                if (!fallback.Get()) {
                    fallback = std::move(device);
                    selected = i;
                } else {
                    device.Clear();
                }
            }
            if (!device.Get()) { device = std::move(fallback); }
            LUISA_ASSERT(device.Get() && selected < candidates.size(), "No usable D3D12 device was found.");
            auto &choice = candidates[selected];
            adapter = {choice.adapter.Detach(), true};
            adapter_id = gen_adapter_guid(choice.desc);
            LUISA_INFO("Select device: {} (DXGI index {})", choice.name(), choice.index);
            switch (choice.desc.VendorId) {
                case 0x10de: gpu_type = GpuType::NVIDIA; break;
                case 0x1002: gpu_type = GpuType::AMD; break;
                case 0x8086: gpu_type = GpuType::INTEL; break;
                default: break;
            }
        }
        {
            auto adapter_id_stream = file_io->read_shader_cache("dx_adapterid");
            bool same_adapter = false;
            if (adapter_id_stream) {
                auto blob = adapter_id_stream->read(~0ull);
                same_adapter = blob.size() == sizeof(vstd::MD5) && std::memcmp(blob.data(), &adapter_id, sizeof(vstd::MD5)) == 0;
            }
            adapter_id_stream.reset();
            if (!same_adapter) {
                LUISA_INFO("Adapter mismatch, shader cache cleared.");
                file_io->clear_shader_cache();
            }
        }
        static_cast<void>(file_io->write_shader_cache("dx_adapterid", {reinterpret_cast<std::byte const *>(&adapter_id), sizeof(vstd::MD5)}));
        if (alloc_settings)
            default_allocator = vstd::make_unique<GpuAllocator>(
                this,
                profiler,
                alloc_settings->preferred_block_size,
                alloc_settings->sparse_buffer_block_size,
                alloc_settings->sparse_image_block_size);
        else
            default_allocator = vstd::make_unique<GpuAllocator>(this, profiler, 0, 0, 0);
        if (device_settings) {
            device_settings->GetDefragmentFunction([ptr = default_allocator.get()] {
                ptr->Defragment();
            });
        }
        allocator_interface.device = this;
        global_heap = vstd::create_unique(
            new DescriptorHeap(
                this,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                1000000ull,// Max allowed in Tier 3
                true));
        sampler_heap = vstd::create_unique(
            new DescriptorHeap(
                this,
                D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                16,
                true));
        auto samplers = GlobalSamplers::GetSamplers();
        for (auto i : vstd::range(samplers.size())) {
            sampler_heap->CreateSampler(
                samplers[i], i);
        }
        if (device_settings) {
#ifdef LUISA_ENABLE_XIR
            // Native profile: the device owns no DXC instance, so the callback
            // receives the file-IO and descriptor-heap handles only.
            device_settings->ReadbackDX12Device(
                device,
                adapter,
                dxgi_factory,
                &allocator_interface,
                file_io,
                global_heap->GetHeap(),
                sampler_heap->GetHeap());
#else
            device_settings->ReadbackDX12Device(
                device,
                adapter,
                dxgi_factory,
                &allocator_interface,
                file_io,
                g_dxc_compiler->compiler(),
                g_dxc_compiler->library(),
                g_dxc_compiler->utils(),
                global_heap->GetHeap(),
                sampler_heap->GetHeap());
#endif
        }
        feature_check.check(this);
        if (feature_check.cluster_acceleration_structure_supported()) {
            if (FAILED(device->QueryInterface(IID_PPV_ARGS(raytracing2.GetAddressOf())))) {
                LUISA_WARNING("DirectX reports cluster acceleration-structure support, "
                              "but ID3D12DeviceRaytracing2 is unavailable. Cluster builds "
                              "will be disabled.");
            }
        }
        {
            feature_check.flags().enhanced_barriers_supported = (device_settings && device_settings->UseEnhancedBarrier()) && feature_check.flags().enhanced_barriers_supported;
        }
    } else {
        if (device_settings) {
#ifdef LUISA_ENABLE_XIR
            // Native profile: no DXC instance exists, so only the two native
            // descriptor heaps are reported (always null on this path).
            device_settings->ReadbackDX12Device(
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                file_io,
                nullptr,
                nullptr);
#else
            if (g_dxc_compiler) {
                device_settings->ReadbackDX12Device(
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr,
                    file_io,
                    g_dxc_compiler->compiler(),
                    g_dxc_compiler->library(),
                    g_dxc_compiler->utils(),
                    nullptr,
                    nullptr);
            } else {
                device_settings->ReadbackDX12Device(
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr,
                    file_io,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr);
            }
#endif
        }
    }
    last_device_handle = device.Get();
}
bool Device::support_mesh_shader() const {
    D3D12_FEATURE_DATA_D3D12_OPTIONS7 feature_data = {};
    device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS7, &feature_data, sizeof(feature_data));
    return (feature_data.MeshShaderTier >= D3D12_MESH_SHADER_TIER_1);
}

LUISA_EXPORT_API void backend_device_names(luisa::vector<luisa::string> &r) {
    r.clear();
    ComPtr<IDXGIFactory2> dxgi_factory;
    ThrowIfFailed(CreateDXGIFactory2(0, IID_PPV_ARGS(dxgi_factory.GetAddressOf())));
    for (auto &&candidate : enumerate_adapters(dxgi_factory.Get())) {
        r.emplace_back(candidate.name());
    }
}
uint Device::wave_size() const {
    if (prefers_default_wave32()) {
        return 32u;
    }
    auto const max_lanes = feature_check.wave_lane_count_max();
    // Keep the RHI warp-width query non-zero: a runtime that does not report
    // wave-op capabilities (WaveLaneCountMax == 0) falls back to the D3D12
    // baseline 32-lane warp instead of returning 0 to callers that divide by it.
    return max_lanes != 0u ? max_lanes : 32u;
}
void process_dxgi_error(HRESULT hr) {
    // Should match all values from D3D12_AUTO_BREADCRUMB_OP
    static const wchar_t *kOpNames[]{
        L"SetMarker",
        L"BeginEvent",
        L"EndEvent",
        L"DrawInstanced",
        L"DrawIndexedInstanced",
        L"ExecuteIndirect",
        L"Dispatch",
        L"CopyBufferRegion",
        L"CopyTextureRegion",
        L"CopyResource",
        L"CopyTiles",
        L"ResolveSubresource",
        L"ClearRenderTargetView",
        L"ClearUnorderedAccessView",
        L"ClearDepthStencilView",
        L"ResourceBarrier",
        L"ExecuteBundle",
        L"Present",
        L"ResolveQueryData",
        L"BeginSubmission",
        L"EndSubmission",
        L"DecodeFrame",
        L"ProcessFrames",
        L"AtomicCopyBufferUint",
        L"AtomicCopyBufferUint64",
        L"ResolveSubresourceRegion",
        L"WriteBufferImmediate",
        L"DecodeFrame1",
        L"SetProtectedResourceSession",
        L"DecodeFrame2",
        L"ProcessFrames1",
        L"BuildRaytracingAccelerationStructure",
        L"EmitRaytracingAccelerationStructurePostBuildInfo",
        L"CopyRaytracingAccelerationStructure",
        L"DispatchRays",
        L"InitializeMetaCommand",
        L"ExecuteMetaCommand",
        L"EstimateMotion",
        L"ResolveMotionVectorHeap",
        L"SetPipelineState1",
        L"InitializeExtensionCommand",
        L"ExecuteExtensionCommand",
        L"DispatchMesh",
        L"EncodeFrame",
        L"ResolveEncoderOutputMetadata"};
    static_assert(std::size(kOpNames) == D3D12_AUTO_BREADCRUMB_OP_RESOLVEENCODEROUTPUTMETADATA + 1, "kOpNames array length mismatch");
    // Should match all valid values from D3D12_DRED_ALLOCATION_TYPE
    static const wchar_t *kAllocTypesNames[]{
        L"CommandQueue",
        L"CommandAllocator",
        L"PipelineState",
        L"CommandList",
        L"Fence",
        L"DescriptorHeap",
        L"Heap",
        L"Unknown",// Unknown type - missing enum value in D3D12_DRED_ALLOCATION_TYPE
        L"QueryHeap",
        L"CommandSignature",
        L"PipelineLibrary",
        L"VideoDecoder",
        L"Unknown",// Unknown type - missing enum value in D3D12_DRED_ALLOCATION_TYPE
        L"VideoProcessor",
        L"Unknown",// Unknown type - missing enum value in D3D12_DRED_ALLOCATION_TYPE
        L"Resource",
        L"Pass",
        L"CryptoSession",
        L"CryptoSessionPolicy",
        L"ProtectedResourceSession",
        L"VideoDecoderHeap",
        L"CommandPool",
        L"CommandRecorder",
        L"StateObjectr",
        L"MetaCommand",
        L"SchedulingGroup",
        L"VideoMotionEstimator",
        L"VideoMotionVectorHeap",
        L"VideoExtensionCommand",
    };
    static_assert(std::size(kAllocTypesNames) == D3D12_DRED_ALLOCATION_TYPE_VIDEO_EXTENSION_COMMAND - D3D12_DRED_ALLOCATION_TYPE_COMMAND_QUEUE + 1, "kAllocTypesNames array length mismatch");
    auto get_breadcrumb_contexts = [](const D3D12_AUTO_BREADCRUMB_NODE1 *Node) {
        return luisa::span<D3D12_DRED_BREADCRUMB_CONTEXT>{Node->pBreadcrumbContexts, Node->BreadcrumbContextsCount};
    };

    //if (hr != DXGI_ERROR_DEVICE_REMOVED && hr != DXGI_ERROR_DEVICE_HUNG && hr != DXGI_ERROR_DEVICE_RESET) {
    //    return;
    //}
    if (!last_device_handle) {
        return;
    }
    auto pDevice = last_device_handle;
    last_device_handle = nullptr;
    ComPtr<ID3D12DeviceRemovedExtendedData1> dred;
    if (FAILED(pDevice->QueryInterface(IID_PPV_ARGS(&dred)))) {
        return;
    }

    D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT1 dred_auto_breadcrumbs_output;
    D3D12_DRED_PAGE_FAULT_OUTPUT dred_page_fault_output;
    if (FAILED(dred->GetAutoBreadcrumbsOutput1(&dred_auto_breadcrumbs_output))) {
        return;
    }
    if (FAILED(dred->GetPageFaultAllocationOutput(&dred_page_fault_output))) {
        return;
    }
    luisa::wstring result;
    result += L"DRED: Last tracked GPU operations:\n";

    luisa::wstring context_str;
    luisa::unordered_map<int32, const wchar_t *> context_strings;
    int traced_command_lists = 0;
    auto node = dred_auto_breadcrumbs_output.pHeadAutoBreadcrumbNode;
    while (node && node->pLastBreadcrumbValue) {
        int32 last_completed_op = *node->pLastBreadcrumbValue;
        if (last_completed_op != node->BreadcrumbCount && last_completed_op != 0) {
            if (node->pCommandListDebugNameW) {
                luisa::format_to(std::back_inserter(result), L"Command list debug name: {}\n", node->pCommandListDebugNameW);
            }
            if (node->pCommandQueueDebugNameW) {
                luisa::format_to(std::back_inserter(result), L"Command queue debug name: {}\n", node->pCommandQueueDebugNameW);
            }
            luisa::format_to(std::back_inserter(result), L"DRED: {} completed of {}\n", last_completed_op, node->BreadcrumbCount);
            traced_command_lists++;
            int32 first_op = std::max(last_completed_op - 100, 0);
            int32 last_op = std::min(last_completed_op + 20, int32(node->BreadcrumbCount) - 1);
            context_strings.clear();
            for (const D3D12_DRED_BREADCRUMB_CONTEXT &Context : get_breadcrumb_contexts(node)) {
                context_strings.emplace(Context.BreadcrumbIndex, Context.pContextString);
            }
            for (int32 op = first_op; op <= last_op; ++op) {
                D3D12_AUTO_BREADCRUMB_OP breadcrumb_op = node->pCommandHistory[op];
                auto op_context_str = context_strings.find(op);
                if (op_context_str != context_strings.end()) {
                    context_str += op_context_str->second;
                } else {
                    context_str.clear();
                }
                luisa::wstring_view op_name = (breadcrumb_op < std::size(kOpNames)) ? kOpNames[breadcrumb_op] : L"Unknown Op";
                luisa::wstring_view state = op < last_completed_op ? L"[ok]" : (op == last_completed_op ? L"[Active]" : L"[ ]");
                luisa::format_to(std::back_inserter(result), L"\t{} Op: {}, {} {} {}\n", state, op, op_name, context_str, (op + 1 == last_completed_op) ? L" - LAST COMPLETED" : L"");
            }
        }
        node = node->pNext;
    }
    if (traced_command_lists == 0) {
        result += L"DRED: No command list found with active outstanding operations (all finished or not started yet)\n";
    }
    luisa::format_to(std::back_inserter(result), L"page fault VA: {}\n", dred_page_fault_output.PageFaultVA);

    for (auto node = dred_page_fault_output.pHeadExistingAllocationNode; node != nullptr; node = node->pNext) {
        if (node->ObjectNameW) {
            luisa::format_to(std::back_inserter(result), L"Exists object name {}\n", node->ObjectNameW);
        }
    }
    for (auto node = dred_page_fault_output.pHeadRecentFreedAllocationNode; node != nullptr; node = node->pNext) {
        if (node->ObjectNameW) {
            luisa::format_to(std::back_inserter(result), L"Freed object name {}\n", node->ObjectNameW);
        }
    }
    LUISA_WARNING(luisa::string(result.begin(), result.end()));
}

}// namespace lc::dx
