// Shared helpers for the NVIDIA driver bug repro tests in src/tests/repro/.
//
// The bugs under test are worked around *inside* LuisaCompute's own shader
// compiler (src/ext/dxil_builder) and dx backend (src/backends/dx), so a
// faithful repro must bypass every Luisa layer and drive the raw D3D12 driver
// with shaders produced by the *unpatched* DirectX Shader Compiler that ships
// in the repo's SDKs/ folder (dxcompiler.dll + dxil.dll).
//
// Everything here is Windows-only; the test translation units provide a
// trivial main() elsewhere. No C++ exceptions are used: helpers report
// failure through std::optional / HRESULT / bool and log via LUISA_* macros.
#pragma once

#include <luisa/core/logging.h>

#if defined(_WIN32)

#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <dxcapi.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace luisa::test::nvrepro {

using Microsoft::WRL::ComPtr;

inline constexpr uint32_t kNvidiaVendorId = 0x10DEu;
inline constexpr uint64_t kAsAlignment = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT;

[[nodiscard]] inline const char *hr_str(HRESULT hr) noexcept {
    switch (hr) {
        case S_OK: return "S_OK";
        case E_OUTOFMEMORY: return "E_OUTOFMEMORY";
        case E_INVALIDARG: return "E_INVALIDARG";
        case E_FAIL: return "E_FAIL";
        case DXGI_ERROR_DEVICE_REMOVED: return "DXGI_ERROR_DEVICE_REMOVED";
        case DXGI_ERROR_DEVICE_HUNG: return "DXGI_ERROR_DEVICE_HUNG";
        case DXGI_ERROR_DEVICE_RESET: return "DXGI_ERROR_DEVICE_RESET";
        case DXGI_ERROR_DRIVER_INTERNAL_ERROR: return "DXGI_ERROR_DRIVER_INTERNAL_ERROR";
        default: return "<other>";
    }
}

// ---------------------------------------------------------------------------
// NVIDIA adapter + device
// ---------------------------------------------------------------------------

struct DeviceContext {
    ComPtr<ID3D12Device> device;
    ComPtr<IDXGIAdapter1> adapter;
    DXGI_ADAPTER_DESC1 adapter_desc{};
};

// Enumerates DXGI adapters and creates a D3D12 device on the first NVIDIA
// adapter that supports the requested feature level. Returns std::nullopt
// (after logging) when no NVIDIA GPU is present.
[[nodiscard]] inline std::optional<DeviceContext> create_nvidia_device() {
    ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) {
        LUISA_WARNING("nvrepro: CreateDXGIFactory1 failed");
        return std::nullopt;
    }
    ComPtr<IDXGIAdapter1> adapter;
    for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 desc{};
        adapter->GetDesc1(&desc);
        std::string name;
        for (const wchar_t *c = desc.Description; *c != L'\0'; ++c) {
            name.push_back(*c < 0x80 ? static_cast<char>(*c) : '?');
        }
        LUISA_INFO("nvrepro: adapter [{}] {} (vendor {:04x})", i,
                   name.c_str(), desc.VendorId);
        if (desc.VendorId != kNvidiaVendorId) { continue; }
        ComPtr<ID3D12Device> device;
        if (SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0,
                                        IID_PPV_ARGS(&device)))) {
            DeviceContext ctx;
            ctx.device = std::move(device);
            ctx.adapter = adapter;
            ctx.adapter_desc = desc;
            return ctx;
        }
    }
    LUISA_WARNING("nvrepro: no NVIDIA D3D12 adapter found; test not applicable");
    return std::nullopt;
}

[[nodiscard]] inline bool supports_raytracing(ID3D12Device *device,
                                              D3D12_RAYTRACING_TIER tier) {
    // D3D12_FEATURE_DATA_RAYTRACING_TIER was removed from recent Windows SDKs;
    // D3D12_FEATURE_DATA_D3D12_OPTIONS5 carries the same information.
    D3D12_FEATURE_DATA_D3D12_OPTIONS5 data{};
    if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5,
                                           &data, sizeof(data)))) {
        return false;
    }
    return data.RaytracingTier >= tier;
}

// Probes the highest supported shader model the way the dx backend does
// (src/backends/dx/Resource/FeatureCheck.cpp): this driver fails
// CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL) with E_INVALIDARG for any
// request other than the highest supported one, so probe high-to-low.
[[nodiscard]] inline uint32_t highest_shader_model(ID3D12Device *device) {
    constexpr uint32_t kCandidates[] = {0x69u, 0x68u, 0x67u, 0x66u, 0x65u,
                                        0x64u, 0x63u, 0x62u, 0x61u, 0x60u};
    for (uint32_t candidate : kCandidates) {
        D3D12_FEATURE_DATA_SHADER_MODEL data{
            static_cast<D3D_SHADER_MODEL>(candidate)};
        if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL,
                                                  &data, sizeof(data)))) {
            return static_cast<uint32_t>(data.HighestShaderModel);
        }
    }
    return 0u;
}

[[nodiscard]] inline bool supports_shader_model(ID3D12Device *device,
                                                uint32_t major, uint32_t minor) {
    uint32_t highest = highest_shader_model(device);
    LUISA_INFO("nvrepro: highest shader model: {:#x}", highest);
    // Two encodings are in the wild: the documented D3D_SHADER_MODEL enum
    // (6.5 == 0x605) and the compact 0x6m form (6.5 == 0x65) that current
    // NVIDIA drivers report and that src/backends/dx probes with. Normalize
    // the probed value to (major, minor) before comparing.
    uint32_t highest_major = 0, highest_minor = 0;
    if (highest >= 0x100u) {
        highest_major = highest >> 8u;
        highest_minor = highest & 0xFFu;
    } else {
        highest_major = highest >> 4u;
        highest_minor = highest & 0xFu;
    }
    return highest_major > major ||
           (highest_major == major && highest_minor >= minor);
}

[[nodiscard]] inline bool device_alive(ID3D12Device *device) {
    HRESULT reason = device->GetDeviceRemovedReason();
    if (reason != S_OK) {
        LUISA_WARNING("nvrepro: device removed, reason = {} ({:#010x})",
                      hr_str(reason), static_cast<uint32_t>(reason));
        return false;
    }
    return true;
}

// Best-effort debug layer enable; must be called before device creation.
// Absence of the Graphics Tools optional feature is not an error.
inline void try_enable_debug_layer() {
    ComPtr<ID3D12Debug> debug;
    if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)))) {
        debug->EnableDebugLayer();
        LUISA_INFO("nvrepro: D3D12 debug layer enabled");
    } else {
        LUISA_INFO("nvrepro: D3D12 debug layer not available");
    }
}

// Enables GPU-based validation when the debug layer is present; harmless
// otherwise. Must be called before device creation.
inline void try_enable_gpu_based_validation() {
    ComPtr<ID3D12Debug1> debug1;
    if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug1)))) {
        debug1->SetEnableGPUBasedValidation(TRUE);
        LUISA_INFO("nvrepro: GPU-based validation enabled");
    }
}

// Dumps any error/corruption messages recorded by the info queue (only
// populated while the debug layer is active).
inline void log_info_queue_errors(ID3D12Device *device, const char *tag) {
    ComPtr<ID3D12InfoQueue> queue;
    if (FAILED(device->QueryInterface(IID_PPV_ARGS(&queue)))) { return; }
    auto count = queue->GetNumStoredMessages();
    for (uint64_t i = 0; i < count; ++i) {
        SIZE_T size = 0;
        if (FAILED(queue->GetMessage(i, nullptr, &size))) { continue; }
        std::vector<char> buffer(size);
        auto *msg = reinterpret_cast<D3D12_MESSAGE *>(buffer.data());
        if (FAILED(queue->GetMessage(i, msg, &size))) { continue; }
        if (msg->Severity == D3D12_MESSAGE_SEVERITY_ERROR ||
            msg->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION) {
            LUISA_WARNING("nvrepro: [{}] D3D12 {}: {}", tag,
                          msg->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION ? "CORRUPTION" : "ERROR",
                          msg->pDescription);
        }
    }
    queue->ClearStoredMessages();
}

// ---------------------------------------------------------------------------
// Command submission
// ---------------------------------------------------------------------------

struct CommandContext {
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    HANDLE fence_event = nullptr;
    uint64_t fence_value = 0;

    [[nodiscard]] bool init(ID3D12Device *device) {
        D3D12_COMMAND_QUEUE_DESC queue_desc{};
        queue_desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        if (FAILED(device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue)))) {
            LUISA_WARNING("nvrepro: CreateCommandQueue failed");
            return false;
        }
        if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                  IID_PPV_ARGS(&allocator)))) {
            LUISA_WARNING("nvrepro: CreateCommandAllocator failed");
            return false;
        }
        if (FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                             allocator.Get(), nullptr,
                                             IID_PPV_ARGS(&list)))) {
            LUISA_WARNING("nvrepro: CreateCommandList failed");
            return false;
        }
        // A freshly created command list is born open; close it so the first
        // begin() can Reset allocator + list without validation errors.
        if (FAILED(list->Close())) {
            LUISA_WARNING("nvrepro: initial command list close failed");
            return false;
        }
        if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)))) {
            LUISA_WARNING("nvrepro: CreateFence failed");
            return false;
        }
        fence_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (fence_event == nullptr) {
            LUISA_WARNING("nvrepro: CreateEvent failed");
            return false;
        }
        return true;
    }

    void begin() {
        allocator->Reset();
        list->Reset(allocator.Get(), nullptr);
    }

    // Closes, submits and blocks until the GPU finished. Returns false when
    // the device was removed while executing.
    [[nodiscard]] bool submit_and_wait(ID3D12Device *device) {
        if (FAILED(list->Close())) {
            LUISA_WARNING("nvrepro: command list close failed");
            return false;
        }
        ID3D12CommandList *lists[] = {list.Get()};
        queue->ExecuteCommandLists(1, lists);
        uint64_t value = ++fence_value;
        queue->Signal(fence.Get(), value);
        if (fence->GetCompletedValue() < value) {
            fence->SetEventOnCompletion(value, fence_event);
            WaitForSingleObject(fence_event, INFINITE);
        }
        return device_alive(device);
    }

    void shutdown() {
        if (fence_event != nullptr) {
            CloseHandle(fence_event);
            fence_event = nullptr;
        }
    }
};

// ---------------------------------------------------------------------------
// Buffers
// ---------------------------------------------------------------------------

[[nodiscard]] inline ComPtr<ID3D12Resource>
create_committed_buffer(ID3D12Device *device, uint64_t size,
                        D3D12_HEAP_TYPE heap_type,
                        D3D12_RESOURCE_STATES initial_state,
                        D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = heap_type;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = size;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = DXGI_FORMAT_UNKNOWN;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = flags;
    ComPtr<ID3D12Resource> buffer;
    if (FAILED(device->CreateCommittedResource(
            &heap, D3D12_HEAP_FLAG_NONE, &desc, initial_state,
            nullptr, IID_PPV_ARGS(&buffer)))) {
        LUISA_WARNING("nvrepro: CreateCommittedResource({} bytes) failed", size);
        return nullptr;
    }
    return buffer;
}

inline void transition(ID3D12GraphicsCommandList *list, ID3D12Resource *resource,
                       D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = resource;
    barrier.Transition.StateBefore = before;
    barrier.Transition.StateAfter = after;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    list->ResourceBarrier(1, &barrier);
}

// Orders an acceleration-structure write (build/compact copy) before later
// reads of the same buffer (postbuild info, compact copy, TLAS build).
inline void uav_barrier(ID3D12GraphicsCommandList *list, ID3D12Resource *resource) {
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    barrier.UAV.pResource = resource;
    list->ResourceBarrier(1, &barrier);
}

// Copies `size` bytes from CPU memory into a DEFAULT-heap buffer, leaving it
// in `final_state`. The temporary upload buffer is appended to keep_alive.
[[nodiscard]] inline ComPtr<ID3D12Resource>
upload_buffer(ID3D12Device *device, CommandContext &cmd,
              const void *data, uint64_t size,
              D3D12_RESOURCE_STATES final_state,
              std::vector<ComPtr<ID3D12Resource>> &keep_alive) {
    auto upload = create_committed_buffer(device, size, D3D12_HEAP_TYPE_UPLOAD,
                                          D3D12_RESOURCE_STATE_GENERIC_READ);
    auto buffer = create_committed_buffer(device, size, D3D12_HEAP_TYPE_DEFAULT,
                                          D3D12_RESOURCE_STATE_COPY_DEST);
    if (!upload || !buffer) { return nullptr; }
    void *mapped = nullptr;
    if (FAILED(upload->Map(0, nullptr, &mapped))) { return nullptr; }
    std::memcpy(mapped, data, size);
    upload->Unmap(0, nullptr);
    cmd.begin();
    cmd.list->CopyBufferRegion(buffer.Get(), 0, upload.Get(), 0, size);
    transition(cmd.list.Get(), buffer.Get(), D3D12_RESOURCE_STATE_COPY_DEST, final_state);
    if (!cmd.submit_and_wait(device)) { return nullptr; }
    keep_alive.push_back(std::move(upload));
    return buffer;
}

// Copies `size` bytes out of a GPU buffer into freshly mapped readback
// memory. Submits and waits internally.
[[nodiscard]] inline std::vector<std::byte>
readback_buffer(ID3D12Device *device, CommandContext &cmd,
                ID3D12Resource *source, uint64_t size,
                D3D12_RESOURCE_STATES source_state) {
    std::vector<std::byte> result(size);
    auto readback = create_committed_buffer(device, size, D3D12_HEAP_TYPE_READBACK,
                                            D3D12_RESOURCE_STATE_COPY_DEST);
    if (!readback) { return result; }
    cmd.begin();
    transition(cmd.list.Get(), source, source_state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmd.list->CopyBufferRegion(readback.Get(), 0, source, 0, size);
    transition(cmd.list.Get(), source, D3D12_RESOURCE_STATE_COPY_SOURCE, source_state);
    if (!cmd.submit_and_wait(device)) { return result; }
    void *mapped = nullptr;
    if (FAILED(readback->Map(0, nullptr, &mapped))) { return result; }
    std::memcpy(result.data(), mapped, size);
    readback->Unmap(0, nullptr);
    return result;
}

// ---------------------------------------------------------------------------
// Root signatures / PSOs
// ---------------------------------------------------------------------------

[[nodiscard]] inline ComPtr<ID3D12RootSignature>
create_root_signature(ID3D12Device *device,
                      const D3D12_ROOT_PARAMETER *params, UINT count) {
    D3D12_ROOT_SIGNATURE_DESC desc{};
    desc.NumParameters = count;
    desc.pParameters = params;
    desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
    ComPtr<ID3DBlob> blob;
    ComPtr<ID3DBlob> error;
    if (FAILED(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1,
                                           &blob, &error))) {
        if (error) {
            LUISA_WARNING("nvrepro: root signature serialize failed: {}",
                          static_cast<const char *>(error->GetBufferPointer()));
        }
        return nullptr;
    }
    ComPtr<ID3D12RootSignature> root;
    if (FAILED(device->CreateRootSignature(0, blob->GetBufferPointer(),
                                           blob->GetBufferSize(), IID_PPV_ARGS(&root)))) {
        LUISA_WARNING("nvrepro: CreateRootSignature failed");
        return nullptr;
    }
    return root;
}

// Creates a compute PSO; returns nullptr and reports the HRESULT on failure
// (that failure is exactly what some of the repro tests look for).
[[nodiscard]] inline ComPtr<ID3D12PipelineState>
create_compute_pso(ID3D12Device *device, ID3D12RootSignature *root,
                   const void *bytecode, size_t bytecode_size, HRESULT &hr_out) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = root;
    desc.CS.pShaderBytecode = bytecode;
    desc.CS.BytecodeLength = bytecode_size;
    ComPtr<ID3D12PipelineState> pso;
    hr_out = device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso));
    if (FAILED(hr_out)) {
        LUISA_WARNING("nvrepro: CreateComputePipelineState failed: {} ({:#010x})",
                      hr_str(hr_out), static_cast<uint32_t>(hr_out));
        return nullptr;
    }
    return pso;
}

// ---------------------------------------------------------------------------
// SDK DXC (unpatched) loading and HLSL compilation
// ---------------------------------------------------------------------------

struct CompileOutput {
    HRESULT status = E_FAIL;
    std::string errors;
    std::vector<std::byte> container;
    std::string disassembly;

    [[nodiscard]] bool ok() const noexcept {
        return status == S_OK && !container.empty();
    }
};

class DxcSession {
public:
    DxcSession() = default;
    DxcSession(const DxcSession &) = delete;
    DxcSession &operator=(const DxcSession &) = delete;
    ~DxcSession() {
        if (_compiler != nullptr) { _compiler->Release(); }
        if (_library != nullptr) { _library->Release(); }
        if (_dxcompiler != nullptr) { FreeLibrary(_dxcompiler); }
        if (_dxil != nullptr) { FreeLibrary(_dxil); }
    }

    // Locates the newest SDKs/dx_sdk_* directory (or LUISA_DX_SDK_DIR) and
    // loads dxil.dll + dxcompiler.dll from it.
    [[nodiscard]] bool load() {
        std::wstring dir = find_sdk_dir();
        if (dir.empty()) {
            LUISA_WARNING("nvrepro: no DX SDK with dxcompiler.dll found "
                          "(set LUISA_DX_SDK_DIR or run from the repo root)");
            return false;
        }
        LUISA_INFO("nvrepro: using DX SDK at {}", narrow(dir));
        // dxcompiler.dll resolves dxil.dll through the DLL search order, so
        // load both with full paths; dxil first mirrors the backend loader.
        _dxil = LoadLibraryW((dir + L"\\dxil.dll").c_str());
        _dxcompiler = LoadLibraryW((dir + L"\\dxcompiler.dll").c_str());
        if (_dxcompiler == nullptr) {
            LUISA_WARNING("nvrepro: failed to load dxcompiler.dll from {}", narrow(dir));
            return false;
        }
        auto create = reinterpret_cast<DxcCreateInstanceProc>(
            GetProcAddress(_dxcompiler, "DxcCreateInstance"));
        if (create == nullptr) {
            LUISA_WARNING("nvrepro: DxcCreateInstance not found");
            return false;
        }
        if (FAILED(create(CLSID_DxcCompiler, IID_PPV_ARGS(&_compiler))) ||
            FAILED(create(CLSID_DxcLibrary, IID_PPV_ARGS(&_library)))) {
            LUISA_WARNING("nvrepro: failed to create DXC COM objects");
            return false;
        }
        return true;
    }

    // Compiles HLSL (default /O3) and also produces the disassembly so tests
    // can verify the driver-hostile pattern actually survived into the DXIL.
    [[nodiscard]] CompileOutput compile(const char *source,
                                        const wchar_t *entry,
                                        const wchar_t *target,
                                        const wchar_t *opt = L"-O3") const {
        CompileOutput out;
        if (_compiler == nullptr || _library == nullptr) { return out; }
        ComPtr<IDxcBlobEncoding> source_blob;
        if (FAILED(_library->CreateBlobWithEncodingOnHeapCopy(
                source, static_cast<UINT32>(std::strlen(source)), CP_UTF8,
                &source_blob))) {
            return out;
        }
        ComPtr<IDxcOperationResult> result;
        LPCWSTR args[] = {opt};
        HRESULT hr = _compiler->Compile(source_blob.Get(), L"repro.hlsl", entry,
                                        target, args, 1, nullptr, 0, nullptr,
                                        &result);
        if (FAILED(hr) || result == nullptr) {
            out.status = FAILED(hr) ? hr : E_FAIL;
            return out;
        }
        result->GetStatus(&out.status);
        ComPtr<IDxcBlobEncoding> error_blob;
        result->GetErrorBuffer(&error_blob);
        if (error_blob != nullptr && error_blob->GetBufferSize() > 0) {
            out.errors.assign(
                static_cast<const char *>(error_blob->GetBufferPointer()),
                error_blob->GetBufferSize());
        }
        ComPtr<IDxcBlob> container_blob;
        result->GetResult(&container_blob);
        if (container_blob != nullptr) {
            auto *begin = static_cast<const std::byte *>(container_blob->GetBufferPointer());
            out.container.assign(begin, begin + container_blob->GetBufferSize());
        }
        if (out.ok()) {
            // This dxcapi.h vintage returns the disassembly as a UTF-8
            // IDxcBlobEncoding (the IDxcCompiler3 wide-blob form is newer).
            ComPtr<IDxcBlobEncoding> disasm;
            if (SUCCEEDED(_compiler->Disassemble(container_blob.Get(), &disasm)) &&
                disasm != nullptr) {
                auto *text = static_cast<const char *>(disasm->GetBufferPointer());
                out.disassembly.assign(text, disasm->GetBufferSize());
                // Strip a UTF-8 BOM if present.
                if (out.disassembly.size() >= 3 &&
                    out.disassembly.compare(0, 3, "\xef\xbb\xbf") == 0) {
                    out.disassembly.erase(0, 3);
                }
            }
        }
        return out;
    }

private:
    [[nodiscard]] static std::string narrow(const std::wstring &w) {
        std::string s;
        s.reserve(w.size());
        for (wchar_t c : w) { s.push_back(c < 0x80 ? static_cast<char>(c) : '?'); }
        return s;
    }

    [[nodiscard]] static bool has_dxcompiler(const std::wstring &dir) {
        DWORD attr = GetFileAttributesW((dir + L"\\dxcompiler.dll").c_str());
        return attr != INVALID_FILE_ATTRIBUTES &&
               (attr & FILE_ATTRIBUTE_DIRECTORY) == 0;
    }

    // Newest dx_sdk_* child of `root` that contains dxcompiler.dll.
    [[nodiscard]] static std::wstring newest_sdk_child(const std::wstring &root) {
        std::wstring best;
        WIN32_FIND_DATAW find{};
        HANDLE h = FindFirstFileW((root + L"\\dx_sdk_*").c_str(), &find);
        if (h == INVALID_HANDLE_VALUE) { return best; }
        do {
            if ((find.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0) { continue; }
            std::wstring candidate = root + L"\\" + find.cFileName;
            if (has_dxcompiler(candidate) && candidate > best) { best = candidate; }
        } while (FindNextFileW(h, &find));
        FindClose(h);
        return best;
    }

    [[nodiscard]] static std::wstring find_sdk_dir() {
        wchar_t env[1024];
        DWORD len = GetEnvironmentVariableW(L"LUISA_DX_SDK_DIR", env, 1024);
        if (len > 0 && len < 1024 && has_dxcompiler(env)) { return env; }
        // Candidate roots: CWD, the executable directory, and up to four of
        // its parents (covers bin/<mode>/ layouts and out-of-tree builds).
        std::vector<std::wstring> roots;
        roots.emplace_back(L".");
        wchar_t exe_path[MAX_PATH];
        DWORD n = GetModuleFileNameW(nullptr, exe_path, MAX_PATH);
        if (n > 0) {
            std::wstring exe_dir(exe_path, n);
            for (int up = 0; up < 5 && !exe_dir.empty(); ++up) {
                auto pos = exe_dir.find_last_of(L"\\/");
                if (pos == std::wstring::npos) { break; }
                exe_dir.erase(pos);
                roots.push_back(exe_dir);
            }
        }
        for (const auto &root : roots) {
            std::wstring sdks = root + L"\\SDKs";
            DWORD attr = GetFileAttributesW(sdks.c_str());
            if (attr == INVALID_FILE_ATTRIBUTES ||
                (attr & FILE_ATTRIBUTE_DIRECTORY) == 0) {
                continue;
            }
            std::wstring child = newest_sdk_child(sdks);
            if (!child.empty()) { return child; }
        }
        return {};
    }

    HMODULE _dxil = nullptr;
    HMODULE _dxcompiler = nullptr;
    IDxcCompiler *_compiler = nullptr;
    IDxcLibrary *_library = nullptr;
};

// ---------------------------------------------------------------------------
// Raytracing helpers (shared by the RayQuery and BLAS-compaction repros)
// ---------------------------------------------------------------------------

// DXR entry points live on ID3D12Device5 / ID3D12GraphicsCommandList4.
[[nodiscard]] inline ComPtr<ID3D12Device5> as_device5(ID3D12Device *device) {
    ComPtr<ID3D12Device5> device5;
    if (FAILED(device->QueryInterface(IID_PPV_ARGS(&device5)))) {
        LUISA_WARNING("nvrepro: ID3D12Device5 unavailable");
    }
    return device5;
}

[[nodiscard]] inline ComPtr<ID3D12GraphicsCommandList4>
as_list4(ID3D12GraphicsCommandList *list) {
    ComPtr<ID3D12GraphicsCommandList4> list4;
    if (FAILED(list->QueryInterface(IID_PPV_ARGS(&list4)))) {
        LUISA_WARNING("nvrepro: ID3D12GraphicsCommandList4 unavailable");
    }
    return list4;
}

// Grid of `quads_x` x `quads_y` unit quads (2 triangles each) on the z=0
// plane; a ray from (0.25, 0.25, -1) along +Z always hits the first quad.
struct TriangleMesh {
    std::vector<float> vertices;// xyz, tightly packed
    std::vector<uint32_t> indices;
};

[[nodiscard]] inline TriangleMesh make_plane_mesh(uint32_t quads_x, uint32_t quads_y) {
    TriangleMesh mesh;
    mesh.vertices.reserve(static_cast<size_t>(quads_x + 1) * (quads_y + 1) * 3);
    mesh.indices.reserve(static_cast<size_t>(quads_x) * quads_y * 6);
    for (uint32_t y = 0; y <= quads_y; ++y) {
        for (uint32_t x = 0; x <= quads_x; ++x) {
            mesh.vertices.push_back(static_cast<float>(x));
            mesh.vertices.push_back(static_cast<float>(y));
            mesh.vertices.push_back(0.0f);
        }
    }
    for (uint32_t y = 0; y < quads_y; ++y) {
        for (uint32_t x = 0; x < quads_x; ++x) {
            uint32_t v00 = y * (quads_x + 1) + x;
            uint32_t v10 = v00 + 1;
            uint32_t v01 = v00 + (quads_x + 1);
            uint32_t v11 = v01 + 1;
            mesh.indices.insert(mesh.indices.end(), {v00, v10, v11, v00, v11, v01});
        }
    }
    return mesh;
}

struct BlasBuildResult {
    ComPtr<ID3D12Resource> as;
    ComPtr<ID3D12Resource> scratch;
    uint64_t prebuild_size = 0;
    uint64_t prebuild_size_no_compaction = 0;
    uint64_t scratch_size = 0;
    uint64_t compacted_size = 0;
    bool built = false;
};

// Builds a bottom-level AS with the given flags into a result buffer of
// exactly `size_override != 0 ? size_override : ResultDataMaxSizeInBytes`
// bytes -- i.e. *without* the +64KiB slack that
// src/backends/dx/Resource/BottomAccel.cpp adds for NVIDIA. Emits and reads
// back the compacted size when ALLOW_COMPACTION is set. Submits internally.
[[nodiscard]] inline BlasBuildResult
build_blas(ID3D12Device *device, CommandContext &cmd, const TriangleMesh &mesh,
           D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS flags,
           uint64_t size_override,
           std::vector<ComPtr<ID3D12Resource>> &keep_alive) {
    BlasBuildResult result;
    auto device5 = as_device5(device);
    auto list4 = as_list4(cmd.list.Get());
    if (!device5 || !list4) { return result; }
    auto vb = upload_buffer(device, cmd, mesh.vertices.data(),
                            mesh.vertices.size() * sizeof(float),
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            keep_alive);
    auto ib = upload_buffer(device, cmd, mesh.indices.data(),
                            mesh.indices.size() * sizeof(uint32_t),
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            keep_alive);
    if (!vb || !ib) { return result; }

    D3D12_RAYTRACING_GEOMETRY_DESC geom{};
    geom.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
    geom.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
    geom.Triangles.IndexFormat = DXGI_FORMAT_R32_UINT;
    geom.Triangles.IndexCount = static_cast<UINT>(mesh.indices.size());
    geom.Triangles.IndexBuffer = ib->GetGPUVirtualAddress();
    geom.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
    geom.Triangles.VertexCount = static_cast<UINT>(mesh.vertices.size() / 3);
    geom.Triangles.VertexBuffer.StartAddress = vb->GetGPUVirtualAddress();
    geom.Triangles.VertexBuffer.StrideInBytes = 3 * sizeof(float);
    geom.Triangles.Transform3x4 = 0;

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs{};
    inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    inputs.Flags = flags;
    inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    inputs.NumDescs = 1;
    inputs.pGeometryDescs = &geom;

    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO prebuild{};
    device5->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &prebuild);
    result.prebuild_size = prebuild.ResultDataMaxSizeInBytes;
    result.scratch_size = prebuild.ScratchDataSizeInBytes;

    auto flags_no_compact = static_cast<D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS>(
        static_cast<uint32_t>(flags) &
        ~static_cast<uint32_t>(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION));
    inputs.Flags = flags_no_compact;
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO prebuild_nc{};
    device5->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &prebuild_nc);
    result.prebuild_size_no_compaction = prebuild_nc.ResultDataMaxSizeInBytes;
    inputs.Flags = flags;

    uint64_t result_size = size_override != 0 ? size_override : result.prebuild_size;
    result.as = create_committed_buffer(
        device, result_size, D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    result.scratch = create_committed_buffer(
        device, result.scratch_size, D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (!result.as || !result.scratch) { return result; }

    ComPtr<ID3D12Resource> compacted_size_buffer;
    if ((flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION) != 0) {
        compacted_size_buffer = create_committed_buffer(
            device, sizeof(uint64_t), D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (!compacted_size_buffer) { return result; }
    }

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC build{};
    build.DestAccelerationStructureData = result.as->GetGPUVirtualAddress();
    build.ScratchAccelerationStructureData = result.scratch->GetGPUVirtualAddress();
    build.Inputs = inputs;

    cmd.begin();
    list4->BuildRaytracingAccelerationStructure(&build, 0, nullptr);
    uav_barrier(cmd.list.Get(), result.as.Get());
    if (compacted_size_buffer) {
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC postbuild{};
        postbuild.DestBuffer = compacted_size_buffer->GetGPUVirtualAddress();
        postbuild.InfoType = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE;
        D3D12_GPU_VIRTUAL_ADDRESS as_va = result.as->GetGPUVirtualAddress();
        list4->EmitRaytracingAccelerationStructurePostbuildInfo(&postbuild, 1, &as_va);
        transition(cmd.list.Get(), compacted_size_buffer.Get(),
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_COPY_SOURCE);
        auto readback = create_committed_buffer(device, sizeof(uint64_t),
                                                D3D12_HEAP_TYPE_READBACK,
                                                D3D12_RESOURCE_STATE_COPY_DEST);
        if (!readback) { return result; }
        cmd.list->CopyBufferRegion(readback.Get(), 0, compacted_size_buffer.Get(), 0,
                                   sizeof(uint64_t));
        if (!cmd.submit_and_wait(device)) { return result; }
        void *mapped = nullptr;
        if (SUCCEEDED(readback->Map(0, nullptr, &mapped))) {
            std::memcpy(&result.compacted_size, mapped, sizeof(uint64_t));
            readback->Unmap(0, nullptr);
        }
    } else if (!cmd.submit_and_wait(device)) {
        return result;
    }
    result.built = true;
    return result;
}

struct TlasBuildResult {
    ComPtr<ID3D12Resource> as;
    ComPtr<ID3D12Resource> scratch;
    ComPtr<ID3D12Resource> instances;
    bool built = false;
};

// Builds a single-instance top-level AS referencing `blas_va`.
[[nodiscard]] inline TlasBuildResult
build_tlas(ID3D12Device *device, CommandContext &cmd, D3D12_GPU_VIRTUAL_ADDRESS blas_va) {
    TlasBuildResult result;
    auto device5 = as_device5(device);
    auto list4 = as_list4(cmd.list.Get());
    if (!device5 || !list4) { return result; }
    D3D12_RAYTRACING_INSTANCE_DESC instance{};
    const float identity[3][4] = {
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1.0f, 0.0f}};
    std::memcpy(instance.Transform, identity, sizeof(identity));
    instance.InstanceID = 0;
    instance.InstanceMask = 0xFF;
    instance.InstanceContributionToHitGroupIndex = 0;
    instance.Flags = D3D12_RAYTRACING_INSTANCE_FLAG_NONE;
    instance.AccelerationStructure = blas_va;

    result.instances = create_committed_buffer(
        device, sizeof(instance), D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_STATE_GENERIC_READ);
    if (!result.instances) { return result; }
    void *mapped = nullptr;
    if (FAILED(result.instances->Map(0, nullptr, &mapped))) { return result; }
    std::memcpy(mapped, &instance, sizeof(instance));
    result.instances->Unmap(0, nullptr);

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs{};
    inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_NONE;
    inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    inputs.NumDescs = 1;
    inputs.InstanceDescs = result.instances->GetGPUVirtualAddress();

    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO prebuild{};
    device5->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &prebuild);

    result.as = create_committed_buffer(
        device, prebuild.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    result.scratch = create_committed_buffer(
        device, prebuild.ScratchDataSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (!result.as || !result.scratch) { return result; }

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC build{};
    build.DestAccelerationStructureData = result.as->GetGPUVirtualAddress();
    build.ScratchAccelerationStructureData = result.scratch->GetGPUVirtualAddress();
    build.Inputs = inputs;

    cmd.begin();
    list4->BuildRaytracingAccelerationStructure(&build, 0, nullptr);
    if (!cmd.submit_and_wait(device)) { return result; }
    result.built = true;
    return result;
}

}// namespace luisa::test::nvrepro

#endif// _WIN32
