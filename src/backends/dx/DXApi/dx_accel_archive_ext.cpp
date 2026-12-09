#include <DXApi/dx_accel_archive_ext.h>

#ifdef LUISA_ENABLE_XIR
// Strict native profile: the archive checksum kernel is produced by the native
// XIR -> DXIL producer, so this translation unit includes no HLSL codegen, no DXC
// compiler wrapper and never calls `Device::compiler()`.
#include <Shader/BuiltinKernel.h>
#include <dxil_codegen/builtins.h>
#include <dxil_codegen/target.h>
#else
#include "../../common/hlsl/shader_compiler.h"
#endif
#include <DXApi/LCCmdBuffer.h>
#include <DXApi/LCDevice.h>
#include <DXApi/ext.h>
#include <DXRuntime/CommandAllocator.h>
#include <DXRuntime/CommandBuffer.h>
#include <DXRuntime/CommandQueue.h>
#include <DXRuntime/Device.h>
#include <Resource/BottomAccel.h>
#include <Resource/DefaultBuffer.h>
#include <Resource/ExternalBuffer.h>
#include <dstorage/dstorage.h>

#include <luisa/backends/ext/dstorage_cmd.h>
#include <luisa/core/dynamic_module.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/hash.h>
#include <luisa/vstl/common.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>

namespace lc::dx {

namespace {

using namespace luisa::compute;

constexpr uint32_t kDxCompatMagic = 0x41415844u;// "DXAA"
constexpr uint32_t kDxCompatVersion = 1u;
constexpr luisa::string_view kDxLayoutTag = "dxr_serialized_raytracing_as_v1";
constexpr size_t kDxMaxPoolSlotsPerKind = 32u;
constexpr size_t kDxMaxPoolBytesPerKind = 2ull << 30u;// 2 GiB cap per pool
constexpr size_t kDxDStorageChunkBytes = 16ull << 20u;// 16 MiB chunks (<= default 32 MiB staging)
constexpr size_t kDxBatchSuperSlabBytes = 64ull << 20u;
constexpr size_t kDxBatchMaxDsRequests = 1024u;
constexpr size_t kDxMaxCachedDsFiles = 64u;

static_assert(sizeof(D3D12_SERIALIZED_RAYTRACING_ACCELERATION_STRUCTURE_HEADER) == 56u,
              "Unexpected D3D12 serialized AS header size");

[[nodiscard]] size_t round_up_pool_size(size_t needed) noexcept {
    size_t const min_sz = std::max<size_t>(needed, 65536u);
    if (min_sz <= (4ull << 20u)) {
        return CalcAlign(min_sz, 65536ull);
    }
    if (min_sz <= (64ull << 20u)) {
        return CalcAlign(min_sz, 1ull << 20u);
    }
    return CalcAlign(min_sz, 4ull << 20u);
}

enum class DxPoolKind : uint8_t {
    GpuUploadOrUpload,
    PinnedCachedHost,
    VramStagingDefault,
    ExportSerUav,
    ExportReadback
};

struct DxPoolSlot {
    Microsoft::WRL::ComPtr<ID3D12Resource> resource;
    D3D12_GPU_VIRTUAL_ADDRESS gpu_va{0u};
    std::byte *mapped_ptr{nullptr};
    size_t capacity{0u};
    uint64_t lru_tick{0u};
    uint64_t token{0u};
    uint32_t gpu_leases{0u};
    bool caller_owned{false};
    bool is_gpu_upload{false};
    bool is_write_back{false};
};

class DxBufferPool {
public:
    DxBufferPool(Device *dev, DxPoolKind kind, bool gpu_upload_supported) noexcept
        : _device{dev}, _kind{kind}, _gpu_upload_supported{gpu_upload_supported} {}

    ~DxBufferPool() noexcept {
        std::lock_guard lck{_mtx};
        for (auto &slot : _slots) {
            if (slot.resource && slot.mapped_ptr != nullptr && _kind != DxPoolKind::ExportReadback) {
                D3D12_RANGE write_range{0, 0};
                slot.resource->Unmap(0, &write_range);
                slot.mapped_ptr = nullptr;
            }
            slot.resource.Reset();
        }
        _slots.clear();
        _total_bytes = 0u;
    }

    struct Acquisition {
        size_t slot_index{0u};
        ID3D12Resource *resource{nullptr};
        D3D12_GPU_VIRTUAL_ADDRESS gpu_va{0u};
        std::byte *mapped_ptr{nullptr};
        size_t capacity{0u};
        uint64_t token{0u};
        bool is_gpu_upload{false};
        bool is_write_back{false};
    };

    [[nodiscard]] bool acquire(size_t min_bytes, bool for_caller, Acquisition &out) noexcept {
        std::lock_guard lck{_mtx};
        size_t const req_bytes = CalcAlign(std::max<size_t>(min_bytes, 256u), 256u);

        // Best-fit free slot >= req_bytes.
        size_t best_idx = _slots.size();
        for (size_t i = 0u; i < _slots.size(); ++i) {
            auto const &s = _slots[i];
            if (!s.caller_owned && s.gpu_leases == 0u && s.capacity >= req_bytes) {
                if (best_idx == _slots.size() || s.capacity < _slots[best_idx].capacity) {
                    best_idx = i;
                }
            }
        }
        if (best_idx < _slots.size()) {
            auto &s = _slots[best_idx];
            s.lru_tick = ++_tick;
            if (for_caller) {
                s.caller_owned = true;
            } else {
                ++s.gpu_leases;
            }
            out = Acquisition{
                .slot_index = best_idx,
                .resource = s.resource.Get(),
                .gpu_va = s.gpu_va,
                .mapped_ptr = s.mapped_ptr,
                .capacity = s.capacity,
                .token = s.token,
                .is_gpu_upload = s.is_gpu_upload,
                .is_write_back = s.is_write_back};
            return true;
        }

        size_t const alloc_bytes = round_up_pool_size(req_bytes);
        // Evict oldest idle slots if slot count or budget exceeded.
        auto evict_oldest_idle = [&]() noexcept -> bool {
            size_t victim = _slots.size();
            for (size_t i = 0u; i < _slots.size(); ++i) {
                if (!_slots[i].caller_owned && _slots[i].gpu_leases == 0u) {
                    if (victim == _slots.size() || _slots[i].lru_tick < _slots[victim].lru_tick) {
                        victim = i;
                    }
                }
            }
            if (victim == _slots.size()) return false;
            auto &v = _slots[victim];
            if (v.resource && v.mapped_ptr != nullptr && _kind != DxPoolKind::ExportReadback) {
                D3D12_RANGE write_range{0, 0};
                v.resource->Unmap(0, &write_range);
                v.mapped_ptr = nullptr;
            }
            _total_bytes -= v.capacity;
            if (victim + 1u < _slots.size()) {
                _slots[victim] = std::move(_slots.back());
            }
            _slots.pop_back();
            return true;
        };

        while (_slots.size() >= kDxMaxPoolSlotsPerKind ||
               (_total_bytes + alloc_bytes > kDxMaxPoolBytesPerKind && !_slots.empty())) {
            if (!evict_oldest_idle()) break;
        }

        DxPoolSlot created{};
        if (!_create_slot(alloc_bytes, created)) {
            return false;
        }
        created.lru_tick = ++_tick;
        created.token = (++_next_token) | (static_cast<uint64_t>(static_cast<uint8_t>(_kind) + 1u) << 56u);
        if (for_caller) {
            created.caller_owned = true;
        } else {
            created.gpu_leases = 1u;
        }
        _total_bytes += created.capacity;
        size_t const idx = _slots.size();
        _slots.push_back(std::move(created));
        auto const &s = _slots[idx];
        out = Acquisition{
            .slot_index = idx,
            .resource = s.resource.Get(),
            .gpu_va = s.gpu_va,
            .mapped_ptr = s.mapped_ptr,
            .capacity = s.capacity,
            .token = s.token,
            .is_gpu_upload = s.is_gpu_upload,
            .is_write_back = s.is_write_back};
        return true;
    }

    [[nodiscard]] bool match_caller_buffer_and_lease_gpu(
        const std::byte *ptr,
        size_t size,
        Acquisition &out,
        size_t &out_offset) noexcept {
        if (ptr == nullptr) return false;
        std::lock_guard lck{_mtx};
        for (size_t i = 0u; i < _slots.size(); ++i) {
            auto &s = _slots[i];
            if ((s.caller_owned || s.gpu_leases > 0u) && s.mapped_ptr != nullptr) {
                auto const *begin = s.mapped_ptr;
                auto const *end = begin + s.capacity;
                if (ptr >= begin && ptr <= end) {
                    size_t const off = static_cast<size_t>(ptr - begin);
                    if (off <= s.capacity && size <= s.capacity - off) {
                        ++s.gpu_leases;
                        s.lru_tick = ++_tick;
                        out = Acquisition{
                            .slot_index = i,
                            .resource = s.resource.Get(),
                            .gpu_va = s.gpu_va,
                            .mapped_ptr = s.mapped_ptr,
                            .capacity = s.capacity,
                            .token = s.token,
                            .is_gpu_upload = s.is_gpu_upload,
                            .is_write_back = s.is_write_back};
                        out_offset = off;
                        return true;
                    }
                }
            }
        }
        return false;
    }

    void release_caller(uint64_t token, const std::byte *mapped_data) noexcept {
        std::lock_guard lck{_mtx};
        for (auto &s : _slots) {
            if ((token != 0u && s.token == token) ||
                (mapped_data != nullptr && s.mapped_ptr == mapped_data)) {
                s.caller_owned = false;
                s.lru_tick = ++_tick;
                return;
            }
        }
    }

    void release_gpu_by_token(uint64_t token) noexcept {
        if (token == 0u) return;
        std::lock_guard lck{_mtx};
        for (auto &s : _slots) {
            if (s.token == token) {
                if (s.gpu_leases > 0u) {
                    --s.gpu_leases;
                }
                s.lru_tick = ++_tick;
                return;
            }
        }
    }

private:
    [[nodiscard]] bool _create_slot(size_t bytes, DxPoolSlot &out) noexcept {
        if (_device == nullptr || _device->device == nullptr) return false;
        auto *d3d_dev = _device->device.Get();
        bool const enhanced = _device->feature_check.enhanced_barriers_supported();
        D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE;
        if (_kind == DxPoolKind::VramStagingDefault || _kind == DxPoolKind::ExportSerUav) {
            flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        }
        auto const desc = CD3DX12_RESOURCE_DESC::Buffer(bytes, flags);

        auto try_create = [&](D3D12_HEAP_PROPERTIES const &hp, D3D12_RESOURCE_STATES init_state) noexcept {
            out.resource.Reset();
            return SUCCEEDED(d3d_dev->CreateCommittedResource(
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                init_state,
                nullptr,
                IID_PPV_ARGS(&out.resource)));
        };

        if (_kind == DxPoolKind::GpuUploadOrUpload) {
            if (_gpu_upload_supported) {
                auto const hp = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_GPU_UPLOAD);
                if (try_create(hp, D3D12_RESOURCE_STATE_GENERIC_READ)) {
                    out.is_gpu_upload = true;
                }
            }
            if (!out.resource) {
                auto const hp = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_UPLOAD);
                if (!try_create(hp, D3D12_RESOURCE_STATE_GENERIC_READ)) return false;
                out.is_gpu_upload = false;
            }
            D3D12_RANGE empty_read{0, 0};
            void *ptr = nullptr;
            if (FAILED(out.resource->Map(0, &empty_read, &ptr)) || ptr == nullptr) {
                out.resource.Reset();
                return false;
            }
            out.mapped_ptr = static_cast<std::byte *>(ptr);
        } else if (_kind == DxPoolKind::PinnedCachedHost) {
            D3D12_HEAP_PROPERTIES wb_hp{
                D3D12_HEAP_TYPE_CUSTOM,
                D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                D3D12_MEMORY_POOL_L0,
                0u,
                0u};
            if (try_create(wb_hp, D3D12_RESOURCE_STATE_GENERIC_READ)) {
                out.is_write_back = true;
            } else {
                auto const up_hp = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_UPLOAD);
                if (!try_create(up_hp, D3D12_RESOURCE_STATE_GENERIC_READ)) return false;
                out.is_write_back = false;
            }
            D3D12_RANGE empty_read{0, 0};
            void *ptr = nullptr;
            HRESULT map_hr = out.resource->Map(0, out.is_write_back ? nullptr : &empty_read, &ptr);
            if (FAILED(map_hr) || ptr == nullptr) {
                out.resource.Reset();
                return false;
            }
            out.mapped_ptr = static_cast<std::byte *>(ptr);
        } else if (_kind == DxPoolKind::VramStagingDefault) {
            auto const hp = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_DEFAULT);
            if (!try_create(hp, D3D12_RESOURCE_STATE_COMMON)) return false;
        } else if (_kind == DxPoolKind::ExportSerUav) {
            auto const hp = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_DEFAULT);
            auto const init_state = enhanced ? D3D12_RESOURCE_STATE_COMMON : D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            if (!try_create(hp, init_state)) return false;
        } else if (_kind == DxPoolKind::ExportReadback) {
            auto const hp = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_READBACK);
            if (!try_create(hp, D3D12_RESOURCE_STATE_COPY_DEST)) return false;
        }

        out.capacity = bytes;
        out.gpu_va = out.resource->GetGPUVirtualAddress();
        return true;
    }

    Device *_device{nullptr};
    DxPoolKind _kind;
    bool _gpu_upload_supported{false};
    std::mutex _mtx;
    luisa::vector<DxPoolSlot> _slots;
    size_t _total_bytes{0u};
    uint64_t _tick{0u};
    uint64_t _next_token{0u};
};

void emit_resource_barrier(
    Device const *dev,
    CommandBufferBuilder &builder,
    ID3D12Resource *resource,
    D3D12_BARRIER_SYNC sync_before,
    D3D12_BARRIER_SYNC sync_after,
    D3D12_BARRIER_ACCESS access_before,
    D3D12_BARRIER_ACCESS access_after,
    D3D12_RESOURCE_STATES legacy_before,
    D3D12_RESOURCE_STATES legacy_after) {
    auto *cmdlist = builder.get_cb()->cmd_list();
    if (dev->feature_check.enhanced_barriers_supported()) {
        if (access_before == D3D12_BARRIER_ACCESS_COMMON && sync_before == D3D12_BARRIER_SYNC_NONE) {
            sync_before = D3D12_BARRIER_SYNC_ALL;
        }
        if (access_after == D3D12_BARRIER_ACCESS_COMMON && sync_after == D3D12_BARRIER_SYNC_NONE) {
            sync_after = D3D12_BARRIER_SYNC_ALL;
        }
        ComPtr<ID3D12GraphicsCommandList7> cmd7;
        ThrowIfFailed(cmdlist->QueryInterface(IID_PPV_ARGS(&cmd7)));
        D3D12_BUFFER_BARRIER barrier{
            .SyncBefore = sync_before,
            .SyncAfter = sync_after,
            .AccessBefore = access_before,
            .AccessAfter = access_after,
            .pResource = resource,
            .Offset = 0,
            .Size = UINT64_MAX};
        D3D12_BARRIER_GROUP group{
            .Type = D3D12_BARRIER_TYPE_BUFFER,
            .NumBarriers = 1,
            .pBufferBarriers = &barrier};
        cmd7->Barrier(1, &group);
    } else if (legacy_before != legacy_after) {
        auto barrier = CD3DX12_RESOURCE_BARRIER::Transition(
            resource,
            legacy_before,
            legacy_after);
        cmdlist->ResourceBarrier(1, &barrier);
    }
}

[[nodiscard]] luisa::string wide_to_ascii(WCHAR const *wstr) {
    if (!wstr) return {};
    luisa::string out;
    for (size_t i = 0; wstr[i] != L'\0'; ++i) {
        wchar_t wc = wstr[i];
        out.push_back((wc >= 0x20 && wc < 0x7f) ? static_cast<char>(wc) : '?');
    }
    return out;
}

[[nodiscard]] bool utf8_to_wide(luisa::string_view utf8, luisa::vector<wchar_t> &out) noexcept {
    if (utf8.empty()) return false;
    int needed = MultiByteToWideChar(
        CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
    if (needed <= 0) return false;
    out.resize(static_cast<size_t>(needed) + 1u);
    int written = MultiByteToWideChar(
        CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), out.data(), needed);
    if (written != needed) return false;
    out[static_cast<size_t>(needed)] = L'\0';
    return true;
}

[[nodiscard]] AccelArchiveResult check_stream_and_blas(
    LCDevice *device,
    uint64_t stream_handle,
    uint64_t mesh_handle,
    LCCmdBuffer *&out_cmd_buf,
    BottomAccel *&out_blas) noexcept {
    if (device == nullptr || device->use_fallback_rtx() || !device->hardware_raytracing_available()) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::UNSUPPORTED_BACKEND,
            "DX12 hardware DXR acceleration structure archiving is unavailable on this device.");
    }
    if (stream_handle == invalid_resource_handle || mesh_handle == invalid_resource_handle) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::INVALID_ARGUMENT,
            "Invalid stream or mesh handle passed to DxAccelArchiveExt.");
    }
    if (device->owns_fallback_blas(mesh_handle)) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::UNSUPPORTED_FEATURE,
            "DX12 software fallback RTX BLAS cannot be archived via DXR serialization.");
    }
    auto *base = reinterpret_cast<CmdQueueBase *>(stream_handle);
    if (base->tag() != CmdQueueTag::MainCmd) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::INVALID_ARGUMENT,
            "stream_handle is not a main DX12 compute/graphics stream.");
    }
    auto *cmd_buf = static_cast<LCCmdBuffer *>(base);
    if (cmd_buf->queue.Type() == D3D12_COMMAND_LIST_TYPE_COPY) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::INVALID_ARGUMENT,
            "DXR AS serialize/deserialize requires a compute or direct queue.");
    }
    auto *blas = reinterpret_cast<BottomAccel *>(mesh_handle);
    if (blas->Option().allow_update) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::UNSUPPORTED_FEATURE,
            "AccelArchiveExt v1 supports static non-updateable triangle BLAS only.");
    }
    out_cmd_buf = cmd_buf;
    out_blas = blas;
    return {};
}

[[nodiscard]] bool options_match(AccelOption const &a, AccelOption const &b) noexcept {
    return a.hint == b.hint &&
           a.allow_compaction == b.allow_compaction &&
           a.allow_update == b.allow_update &&
           a.motion.keyframe_count == b.motion.keyframe_count;
}

[[nodiscard]] bool dx_accel_archive_use_dstorage_ext_enabled() noexcept {
    const char *env = std::getenv("LUISA_ACCEL_ARCHIVE_USE_DSTORAGE_EXT");
    if (env == nullptr || *env == '\0') {
        return true;
    }
    auto eq_ci = [](const char *a, const char *b) noexcept {
        while (*a != '\0' && *b != '\0') {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return !(eq_ci(env, "0") || eq_ci(env, "false") || eq_ci(env, "off") || eq_ci(env, "no"));
}

}// namespace

struct DxAccelArchiveExt::Impl {
    // Declare DynamicModules BEFORE COM objects so COM refs drop first in ~Impl().
    luisa::DynamicModule dstorage_core_module;
    luisa::DynamicModule dstorage_module;
    std::mutex ds_mtx;
    bool ds_attempted{false};
    bool ds_available{false};
    Microsoft::WRL::ComPtr<IDStorageFactory> ds_factory;
    Microsoft::WRL::ComPtr<IDStorageQueue2> ds_queue;
    Microsoft::WRL::ComPtr<ID3D12Fence> ds_fence;
    uint64_t ds_fence_value{0u};
    std::unordered_map<std::string, std::shared_ptr<Microsoft::WRL::ComPtr<IDStorageFile>>> ds_file_cache;

    DStorageExtImpl *lc_ds_ext{nullptr};
    uint64_t lc_ds_stream_handle{luisa::compute::invalid_resource_handle};
    uint64_t lc_ds_event_handle{luisa::compute::invalid_resource_handle};
    uint64_t lc_ds_fence_value{0u};
    bool lc_ds_attempted{false};
    std::unordered_map<std::string, std::pair<uint64_t, size_t>> lc_ds_file_cache;

    std::mutex export_info_mtx;
    Microsoft::WRL::ComPtr<ID3D12Resource> export_info_uav;
    Microsoft::WRL::ComPtr<ID3D12Resource> export_info_rb;

    std::mutex csum_init_mtx;
    std::mutex csum_mtx;
    bool csum_attempted{false};
    bool csum_ready{false};
    Microsoft::WRL::ComPtr<ID3D12RootSignature> csum_rs;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> csum_pso;
    Microsoft::WRL::ComPtr<ID3D12Resource> csum_zero_up;
    Microsoft::WRL::ComPtr<ID3D12Resource> csum_uav;
    Microsoft::WRL::ComPtr<ID3D12Resource> csum_rb;

    std::shared_ptr<DxBufferPool> gpu_upload_pool;
    std::shared_ptr<DxBufferPool> pinned_cached_pool;
    std::shared_ptr<DxBufferPool> vram_staging_pool;
    std::shared_ptr<DxBufferPool> export_ser_uav_pool;
    std::shared_ptr<DxBufferPool> export_rb_pool;

    Impl(Device *native_dev, bool gpu_upload_supported) noexcept
        : gpu_upload_pool{std::make_shared<DxBufferPool>(native_dev, DxPoolKind::GpuUploadOrUpload, gpu_upload_supported)},
          pinned_cached_pool{std::make_shared<DxBufferPool>(native_dev, DxPoolKind::PinnedCachedHost, gpu_upload_supported)},
          vram_staging_pool{std::make_shared<DxBufferPool>(native_dev, DxPoolKind::VramStagingDefault, gpu_upload_supported)},
          export_ser_uav_pool{std::make_shared<DxBufferPool>(native_dev, DxPoolKind::ExportSerUav, gpu_upload_supported)},
          export_rb_pool{std::make_shared<DxBufferPool>(native_dev, DxPoolKind::ExportReadback, gpu_upload_supported)} {}

    ~Impl() noexcept {
        csum_rb.Reset();
        csum_uav.Reset();
        csum_zero_up.Reset();
        csum_pso.Reset();
        csum_rs.Reset();
        export_info_rb.Reset();
        export_info_uav.Reset();
        gpu_upload_pool.reset();
        pinned_cached_pool.reset();
        vram_staging_pool.reset();
        export_ser_uav_pool.reset();
        export_rb_pool.reset();
        {
            std::lock_guard lck{ds_mtx};
            ds_file_cache.clear();
        }
        ds_queue.Reset();
        ds_fence.Reset();
        ds_factory.Reset();
    }

    [[nodiscard]] bool get_or_open_ds_file_locked(
        luisa::string_view path_utf8,
        std::shared_ptr<Microsoft::WRL::ComPtr<IDStorageFile>> &out_file) noexcept {
        if (!ds_available || !ds_factory || path_utf8.empty()) {
            return false;
        }
        std::string key{path_utf8};
        if (auto it = ds_file_cache.find(key); it != ds_file_cache.end() && it->second && *it->second) {
            out_file = it->second;
            return true;
        }
        luisa::vector<wchar_t> wpath;
        if (!utf8_to_wide(path_utf8, wpath)) {
            return false;
        }
        Microsoft::WRL::ComPtr<IDStorageFile> file;
        if (FAILED(ds_factory->OpenFile(wpath.data(), IID_PPV_ARGS(file.GetAddressOf()))) || !file) {
            return false;
        }
        if (ds_file_cache.size() >= kDxMaxCachedDsFiles) {
            ds_file_cache.clear();
        }
        auto sp = std::make_shared<Microsoft::WRL::ComPtr<IDStorageFile>>(std::move(file));
        ds_file_cache.emplace(std::move(key), sp);
        out_file = std::move(sp);
        return true;
    }

    [[nodiscard]] bool ensure_checksum_kernel(Device *dev) noexcept {
        std::lock_guard init_lck{csum_init_mtx};
        if (csum_attempted) return csum_ready;
        csum_attempted = true;
        if (dev == nullptr || dev->device == nullptr) {
            return false;
        }
        // The DXIL container of `main` (numthreads(256,1,1), the 5-word constant
        // block, the raw source SRV and the raw hash UAV). Only the producer
        // differs between the two profiles; the root signature, the PSO and the
        // buffers below are identical.
        void const *code = nullptr;
        SIZE_T code_size = 0u;
#ifdef LUISA_ENABLE_XIR
        auto target = detail::native_dxil_target(dev);
        auto built = lc::dxil::build_native_builtin_accel_archive_checksum(target);
        if (!built.succeeded() || built.dxil_bytes.empty()) {
            return false;
        }
        code = built.dxil_bytes.data();
        code_size = built.dxil_bytes.size();
#else
        auto *comp = Device::compiler();
        if (comp == nullptr) {
            return false;
        }
        static constexpr vstd::string_view kHlsl = R"(
cbuffer Params : register(b0) {
    uint total_words;
    uint tail_mask;
    uint base_byte_offset;
    uint start_word;
    uint grid_stride;
};
ByteAddressBuffer src_buf : register(t0);
RWByteAddressBuffer out_hash : register(u0);
groupshared uint s0[256];
groupshared uint s1[256];
groupshared uint s2[256];
groupshared uint s3[256];

[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    uint a0 = 0u;
    uint a1 = 0u;
    uint a2 = 0u;
    uint a3 = 0u;
    for (uint idx = start_word + dtid.x; idx < total_words; idx += grid_stride) {
        uint w = src_buf.Load(base_byte_offset + idx * 4u);
        if (idx + 1u == total_words) {
            w &= tail_mask;
        }
        uint x = w ^ (idx * 0x9E3779B1u + 0x85EBCA6Bu);
        x ^= (x >> 16u);
        x *= 0x7FEB352Du;
        x ^= (x >> 15u);
        x *= 0x846CA68Bu;
        x ^= (x >> 16u);

        uint y = (w + 0x27D4EB2Du) ^ ((idx ^ 0xA5A55A5Au) * 0xC2B2AE35u);
        y ^= (y >> 16u);
        y *= 0x85EBCA6Bu;
        y ^= (y >> 13u);
        y *= 0xC2B2AE35u;
        y ^= (y >> 16u);

        a0 += x;
        a1 ^= x;
        a2 += y;
        a3 ^= y;
    }
    uint tid = gtid.x;
    s0[tid] = a0;
    s1[tid] = a1;
    s2[tid] = a2;
    s3[tid] = a3;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            s0[tid] += s0[tid + stride];
            s1[tid] ^= s1[tid + stride];
            s2[tid] += s2[tid + stride];
            s3[tid] ^= s3[tid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u) {
        uint unused_val = 0u;
        out_hash.InterlockedAdd(0u, s0[0], unused_val);
        out_hash.InterlockedXor(4u, s1[0], unused_val);
        out_hash.InterlockedAdd(8u, s2[0], unused_val);
        out_hash.InterlockedXor(12u, s3[0], unused_val);
    }
}
)";
        auto comp_res = comp->compile_compute(
            kHlsl,
            /*optimize=*/true,
            /*shaderModel=*/60u,
            /*enableUnsafeMath=*/false,
            /*spirv=*/false,
            /*debug=*/false);
        hlsl::ComUniquePtr<IDxcBlob> dxil_blob;
        bool compile_ok = false;
        comp_res.visit([&](auto &&arg) {
            using T = std::decay_t<decltype(arg)>;
            if constexpr (std::is_same_v<T, hlsl::ComUniquePtr<IDxcBlob>>) {
                dxil_blob = std::move(arg);
                compile_ok = static_cast<bool>(dxil_blob);
            }
        });
        if (!compile_ok || !dxil_blob) {
            return false;
        }
        code = dxil_blob->GetBufferPointer();
        code_size = dxil_blob->GetBufferSize();
#endif// LUISA_ENABLE_XIR

        D3D12_ROOT_PARAMETER root_params[3]{};
        root_params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        root_params[0].Constants.ShaderRegister = 0u;
        root_params[0].Constants.RegisterSpace = 0u;
        root_params[0].Constants.Num32BitValues = 5u;
        root_params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        root_params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        root_params[1].Descriptor.ShaderRegister = 0u;
        root_params[1].Descriptor.RegisterSpace = 0u;
        root_params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        root_params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        root_params[2].Descriptor.ShaderRegister = 0u;
        root_params[2].Descriptor.RegisterSpace = 0u;
        root_params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        D3D12_ROOT_SIGNATURE_DESC rs_desc{};
        rs_desc.NumParameters = 3u;
        rs_desc.pParameters = root_params;
        rs_desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;

        ComPtr<ID3DBlob> sig_blob;
        ComPtr<ID3DBlob> err_blob;
        if (FAILED(D3D12SerializeRootSignature(
                &rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &sig_blob, &err_blob)) ||
            !sig_blob) {
            return false;
        }
        if (FAILED(dev->device->CreateRootSignature(
                0u, sig_blob->GetBufferPointer(), sig_blob->GetBufferSize(),
                IID_PPV_ARGS(&csum_rs))) ||
            !csum_rs) {
            return false;
        }

        D3D12_COMPUTE_PIPELINE_STATE_DESC pso_desc{};
        pso_desc.pRootSignature = csum_rs.Get();
        pso_desc.CS.pShaderBytecode = code;
        pso_desc.CS.BytecodeLength = code_size;
        if (FAILED(dev->device->CreateComputePipelineState(&pso_desc, IID_PPV_ARGS(&csum_pso))) ||
            !csum_pso) {
            csum_rs.Reset();
            return false;
        }

        bool const enhanced = dev->feature_check.enhanced_barriers_supported();
        auto const init_uav = enhanced ? D3D12_RESOURCE_STATE_COMMON : D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        auto const desc_plain = CD3DX12_RESOURCE_DESC::Buffer(256u, D3D12_RESOURCE_FLAG_NONE);
        auto const desc_uav = CD3DX12_RESOURCE_DESC::Buffer(256u, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto const hp_up = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_UPLOAD);
        auto const hp_def = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_DEFAULT);
        auto const hp_rb = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_READBACK);
        if (FAILED(dev->device->CreateCommittedResource(
                &hp_up, D3D12_HEAP_FLAG_NONE, &desc_plain,
                D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&csum_zero_up))) ||
            FAILED(dev->device->CreateCommittedResource(
                &hp_def, D3D12_HEAP_FLAG_NONE, &desc_uav,
                init_uav, nullptr, IID_PPV_ARGS(&csum_uav))) ||
            FAILED(dev->device->CreateCommittedResource(
                &hp_rb, D3D12_HEAP_FLAG_NONE, &desc_plain,
                D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&csum_rb)))) {
            csum_zero_up.Reset();
            csum_uav.Reset();
            csum_rb.Reset();
            csum_pso.Reset();
            csum_rs.Reset();
            return false;
        }
        void *zero_mapped = nullptr;
        D3D12_RANGE empty_read{0, 0};
        if (FAILED(csum_zero_up->Map(0, &empty_read, &zero_mapped)) || zero_mapped == nullptr) {
            csum_zero_up.Reset();
            csum_uav.Reset();
            csum_rb.Reset();
            csum_pso.Reset();
            csum_rs.Reset();
            return false;
        }
        std::memset(zero_mapped, 0, 256u);
        D3D12_RANGE wrote_range{0, 256u};
        csum_zero_up->Unmap(0, &wrote_range);

        csum_ready = true;
        return true;
    }

    // Caller must hold csum_mtx and guarantee src_gpu_va is in SHADER_RESOURCE state.
    void record_checksum_dispatch(
        Device *dev,
        CommandBufferBuilder &builder,
        ID3D12GraphicsCommandList *cmdlist,
        D3D12_GPU_VIRTUAL_ADDRESS src_gpu_va,
        uint32_t base_byte_offset,
        uint64_t byte_size,
        uint32_t start_word) const {
        bool const enhanced = dev->feature_check.enhanced_barriers_supported();
        auto const post_state = enhanced ? D3D12_RESOURCE_STATE_COMMON : D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        emit_resource_barrier(
            dev, builder, csum_uav.Get(),
            D3D12_BARRIER_SYNC_NONE,
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS_COMMON,
            D3D12_BARRIER_ACCESS_COPY_DEST,
            post_state,
            D3D12_RESOURCE_STATE_COPY_DEST);
        cmdlist->CopyBufferRegion(csum_uav.Get(), 0u, csum_zero_up.Get(), 0u, 16u);

        uint64_t const total_words_u64 = (byte_size + 3ull) / 4ull;
        if (total_words_u64 > start_word) {
            uint32_t const total_words = static_cast<uint32_t>(total_words_u64);
            uint32_t const words_todo = total_words - start_word;
            uint32_t const groups = std::min<uint32_t>(2048u, (words_todo + 255u) / 256u);
            uint32_t const rem = static_cast<uint32_t>(byte_size & 3ull);
            uint32_t const tail_mask = (rem != 0u) ? ((1u << (rem * 8u)) - 1u) : 0xffffffffu;
            uint32_t const root_consts[5]{
                total_words,
                tail_mask,
                base_byte_offset,
                start_word,
                groups * 256u};

            emit_resource_barrier(
                dev, builder, csum_uav.Get(),
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_ACCESS_COPY_DEST,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            cmdlist->SetComputeRootSignature(csum_rs.Get());
            cmdlist->SetPipelineState(csum_pso.Get());
            cmdlist->SetComputeRoot32BitConstants(0u, 5u, root_consts, 0u);
            cmdlist->SetComputeRootShaderResourceView(1u, src_gpu_va);
            cmdlist->SetComputeRootUnorderedAccessView(2u, csum_uav->GetGPUVirtualAddress());
            cmdlist->Dispatch(groups, 1u, 1u);
            builder.reset_pipeline_state();
            emit_resource_barrier(
                dev, builder, csum_uav.Get(),
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                D3D12_BARRIER_ACCESS_COPY_SOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE);
        } else {
            emit_resource_barrier(
                dev, builder, csum_uav.Get(),
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_COPY_DEST,
                D3D12_BARRIER_ACCESS_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE);
        }

        cmdlist->CopyBufferRegion(csum_rb.Get(), 0u, csum_uav.Get(), 0u, 16u);
        emit_resource_barrier(
            dev, builder, csum_uav.Get(),
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_SYNC_NONE,
            D3D12_BARRIER_ACCESS_COPY_SOURCE,
            D3D12_BARRIER_ACCESS_COMMON,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            post_state);
    }

    [[nodiscard]] bool read_checksum_lanes(uint32_t (&out_lanes)[4]) noexcept {
        void *mapped = nullptr;
        D3D12_RANGE rr{0, 16};
        if (FAILED(csum_rb->Map(0, &rr, &mapped)) || mapped == nullptr) {
            return false;
        }
        std::memcpy(out_lanes, mapped, 16u);
        D3D12_RANGE empty_write{0, 0};
        csum_rb->Unmap(0, &empty_write);
        return true;
    }

    [[nodiscard]] bool ensure_export_info_buffers(Device *dev) noexcept {
        if (export_info_uav && export_info_rb) return true;
        bool const enhanced = dev->feature_check.enhanced_barriers_supported();
        auto const init_uav = enhanced ? D3D12_RESOURCE_STATE_COMMON : D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        auto const desc_uav = CD3DX12_RESOURCE_DESC::Buffer(256u, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        auto const desc_rb = CD3DX12_RESOURCE_DESC::Buffer(256u, D3D12_RESOURCE_FLAG_NONE);
        auto const hp_def = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_DEFAULT);
        auto const hp_rb = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_READBACK);
        if (FAILED(dev->device->CreateCommittedResource(
                &hp_def, D3D12_HEAP_FLAG_NONE, &desc_uav, init_uav, nullptr,
                IID_PPV_ARGS(&export_info_uav)))) {
            return false;
        }
        if (FAILED(dev->device->CreateCommittedResource(
                &hp_rb, D3D12_HEAP_FLAG_NONE, &desc_rb, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                IID_PPV_ARGS(&export_info_rb)))) {
            export_info_uav.Reset();
            return false;
        }
        return true;
    }

    [[nodiscard]] bool ensure_dstorage(LCDevice *lc_dev) noexcept {
        std::lock_guard lck{ds_mtx};
        if (ds_attempted) return ds_available;
        ds_attempted = true;
        auto const &rt_dir = lc_dev->context().runtime_directory();
        dstorage_core_module = DynamicModule::load(rt_dir, "dstoragecore");
        dstorage_module = DynamicModule::load(rt_dir, "dstorage");
        if (!dstorage_module) return false;
        using DStorageGetFactoryFn = std::remove_pointer_t<decltype(&DStorageGetFactory)>;
        auto get_factory = dstorage_module.function<DStorageGetFactoryFn>("DStorageGetFactory");
        if (get_factory == nullptr) return false;
        if (FAILED(get_factory(IID_PPV_ARGS(ds_factory.GetAddressOf()))) || !ds_factory) {
            return false;
        }
        DSTORAGE_QUEUE_DESC qdesc{
            .SourceType = DSTORAGE_REQUEST_SOURCE_FILE,
            .Capacity = DSTORAGE_MAX_QUEUE_CAPACITY,
            .Priority = DSTORAGE_PRIORITY_NORMAL,
            .Name = "lc_accel_archive_ds",
            .Device = lc_dev->native_device.device.Get()};
        if (FAILED(ds_factory->CreateQueue(&qdesc, IID_PPV_ARGS(ds_queue.GetAddressOf()))) || !ds_queue) {
            ds_factory.Reset();
            return false;
        }
        if (FAILED(lc_dev->native_device.device->CreateFence(
                0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(ds_fence.GetAddressOf()))) ||
            !ds_fence) {
            ds_queue.Reset();
            ds_factory.Reset();
            return false;
        }
        ds_available = true;
        return true;
    }

    [[nodiscard]] bool ensure_lc_dstorage(LCDevice *lc_dev) noexcept {
        std::lock_guard lck{ds_mtx};
        if (lc_ds_attempted) {
            return lc_ds_ext != nullptr &&
                   lc_ds_stream_handle != luisa::compute::invalid_resource_handle &&
                   lc_ds_event_handle != luisa::compute::invalid_resource_handle;
        }
        lc_ds_attempted = true;
        if (lc_dev == nullptr) {
            return false;
        }
        auto *ext = static_cast<DStorageExtImpl *>(
            lc_dev->extension(luisa::compute::DStorageExt::name));
        if (ext == nullptr) {
            return false;
        }
        luisa::compute::DStorageStreamOption opt{};
        opt.source = luisa::compute::DStorageStreamSource::FileSource;
        auto sinfo = ext->create_stream_handle(opt);
        if (!sinfo.valid()) {
            return false;
        }
        auto einfo = lc_dev->create_event();
        if (!einfo.valid()) {
            lc_dev->destroy_stream(sinfo.handle);
            return false;
        }
        lc_ds_ext = ext;
        lc_ds_stream_handle = sinfo.handle;
        lc_ds_event_handle = einfo.handle;
        return true;
    }

    [[nodiscard]] bool get_or_open_lc_ds_file(
        luisa::string_view path_utf8,
        bool bypass_os_cache,
        bool cache_open_files,
        std::unordered_map<std::string, std::pair<uint64_t, size_t>> &local_temp_files,
        uint64_t &out_handle,
        size_t &out_size) noexcept {
        out_handle = luisa::compute::invalid_resource_handle;
        out_size = 0u;
        if (path_utf8.empty()) {
            return false;
        }
        std::string key;
        key.reserve(path_utf8.size() + 2u);
        key.append(bypass_os_cache ? "1:" : "0:");
        key.append(path_utf8.data(), path_utf8.size());
        if (!cache_open_files) {
            if (auto it = local_temp_files.find(key); it != local_temp_files.end()) {
                out_handle = it->second.first;
                out_size = it->second.second;
                return true;
            }
        }
        std::lock_guard lck{ds_mtx};
        if (lc_ds_ext == nullptr) {
            return false;
        }
        if (cache_open_files) {
            if (auto it = lc_ds_file_cache.find(key); it != lc_ds_file_cache.end()) {
                out_handle = it->second.first;
                out_size = it->second.second;
                return true;
            }
        }
        luisa::compute::DStorageFileOpenOption open_opt{};
        open_opt.sequential_access = true;
        open_opt.bypass_os_cache = bypass_os_cache;
        open_opt.allow_full_mmap = !bypass_os_cache;
        auto finfo = lc_ds_ext->open_file_handle(path_utf8, open_opt);
        if (!finfo.valid() || finfo.size_bytes == 0u) {
            if (finfo.valid()) {
                lc_ds_ext->close_file_handle(finfo.handle);
            }
            return false;
        }
        if (cache_open_files) {
            if (lc_ds_file_cache.size() >= kDxMaxCachedDsFiles) {
                for (const auto &kv : lc_ds_file_cache) {
                    if (kv.second.first != luisa::compute::invalid_resource_handle) {
                        lc_ds_ext->close_file_handle(kv.second.first);
                    }
                }
                lc_ds_file_cache.clear();
            }
            lc_ds_file_cache.emplace(std::move(key), std::make_pair(finfo.handle, finfo.size_bytes));
        } else {
            local_temp_files.emplace(std::move(key), std::make_pair(finfo.handle, finfo.size_bytes));
        }
        out_handle = finfo.handle;
        out_size = finfo.size_bytes;
        return true;
    }
};

DxAccelArchiveExt::DxAccelArchiveExt(LCDevice *device) noexcept
    : _device{device} {
    _supported = _device != nullptr &&
                 !_device->use_fallback_rtx() &&
                 _device->hardware_raytracing_available() &&
                 _device->native_device.adapter != nullptr &&
                 _device->native_device.device != nullptr;
    if (_supported) {
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(_device->native_device.adapter->GetDesc1(&desc))) {
            LARGE_INTEGER umd_version{};
            bool const has_umd = SUCCEEDED(_device->native_device.adapter->CheckInterfaceSupport(
                __uuidof(IDXGIDevice), &umd_version));
            auto adapter_name = wide_to_ascii(desc.Description);
            auto const rt_tier = static_cast<uint32_t>(_device->native_device.feature_check.raytracing_tier());
            auto const eb = _device->native_device.feature_check.enhanced_barriers_supported() ? 1u : 0u;

            D3D12_FEATURE_DATA_D3D12_OPTIONS16 options16{};
            if (SUCCEEDED(_device->native_device.device->CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS16, &options16, sizeof(options16)))) {
                _gpu_upload_supported = options16.GPUUploadHeapSupported != FALSE;
            }

            _compat = CompatInfo{
                .vendor_id = desc.VendorId,
                .device_id = desc.DeviceId,
                .subsys_id = desc.SubSysId,
                .revision = desc.Revision,
                .magic = kDxCompatMagic,
                .version = kDxCompatVersion,
                .umd_version = has_umd ? static_cast<uint64_t>(umd_version.QuadPart) : 0ull,
                .raytracing_tier = rt_tier,
                .enhanced_barriers = eb,
                .deserialized_size = 0ull};
            _device_fingerprint = luisa::format("{}:0x{:04x}:0x{:04x}:rev{}",
                                                adapter_name, desc.VendorId, desc.DeviceId, desc.Revision);
            uint32_t const hi0 = static_cast<uint32_t>((_compat.umd_version >> 48u) & 0xffffu);
            uint32_t const hi1 = static_cast<uint32_t>((_compat.umd_version >> 32u) & 0xffffu);
            uint32_t const lo0 = static_cast<uint32_t>((_compat.umd_version >> 16u) & 0xffffu);
            uint32_t const lo1 = static_cast<uint32_t>(_compat.umd_version & 0xffffu);
            _driver_fingerprint = luisa::format("umd={}.{}.{}.{};rt_tier=0x{:x};eb={};gpu_up={}",
                                                hi0, hi1, lo0, lo1, rt_tier, eb, _gpu_upload_supported ? 1u : 0u);
            _impl = std::make_shared<Impl>(&_device->native_device, _gpu_upload_supported);
        } else {
            _supported = false;
        }
    } else if (_device != nullptr) {
        _device_fingerprint = "dx-fallback-or-no-dxr";
        _driver_fingerprint = "unsupported";
    }
}

DxAccelArchiveExt::~DxAccelArchiveExt() noexcept {
    if (_impl) {
        luisa::vector<uint64_t> handles_to_close;
        DStorageExtImpl *ds_ext = nullptr;
        uint64_t ds_stream = luisa::compute::invalid_resource_handle;
        uint64_t ds_event = luisa::compute::invalid_resource_handle;
        {
            std::lock_guard lck{_impl->ds_mtx};
            handles_to_close.reserve(_impl->lc_ds_file_cache.size());
            for (const auto &kv : _impl->lc_ds_file_cache) {
                if (kv.second.first != luisa::compute::invalid_resource_handle) {
                    handles_to_close.push_back(kv.second.first);
                }
            }
            _impl->lc_ds_file_cache.clear();
            ds_ext = _impl->lc_ds_ext;
            ds_stream = _impl->lc_ds_stream_handle;
            ds_event = _impl->lc_ds_event_handle;
            _impl->lc_ds_ext = nullptr;
            _impl->lc_ds_stream_handle = luisa::compute::invalid_resource_handle;
            _impl->lc_ds_event_handle = luisa::compute::invalid_resource_handle;
        }
        if (_device != nullptr && ds_stream != luisa::compute::invalid_resource_handle) {
            _device->synchronize_stream(ds_stream);
        }
        if (ds_ext != nullptr) {
            for (const uint64_t h : handles_to_close) {
                ds_ext->close_file_handle(h);
            }
        }
        if (_device != nullptr) {
            if (ds_stream != luisa::compute::invalid_resource_handle) {
                _device->destroy_stream(ds_stream);
            }
            if (ds_event != luisa::compute::invalid_resource_handle) {
                _device->destroy_event(ds_event);
            }
        }
    }
    _impl.reset();
}

AccelArchiveCapabilities DxAccelArchiveExt::capabilities() const noexcept {
    AccelArchiveCapabilities caps{};
    caps.backend_kind = AccelArchiveBackendKind::DX;
    caps.envelope_version = accel_archive::kEnvelopeVersion;
    caps.device_fingerprint = _device_fingerprint;
    caps.driver_fingerprint = _driver_fingerprint;
    caps.supported = _supported;
    caps.static_triangle_blas = _supported;
    caps.supports_compacted_export = _supported;
    caps.requires_geometry_rebind = false;
    caps.import_is_async_on_stream = _supported;
    caps.supports_pinned_staging = _supported;
    caps.supports_direct_file_import = _supported;
    caps.layout_info = _supported ?
                           luisa::string{kDxLayoutTag} :
                           (_device != nullptr && _device->use_fallback_rtx() ?
                                "dx_fallback_rtx_disabled" :
                                "dxr_unavailable");
    return caps;
}

AccelArchiveStagingBuffer DxAccelArchiveExt::acquire_staging_buffer(size_t min_bytes) noexcept {
    if (!_supported || !_impl || min_bytes == 0u) {
        return AccelArchiveExt::acquire_staging_buffer(min_bytes);
    }
    DxBufferPool::Acquisition acq{};
    if (!_impl->pinned_cached_pool->acquire(min_bytes, true, acq)) {
        return AccelArchiveExt::acquire_staging_buffer(min_bytes);
    }
    AccelArchiveStagingBuffer out{};
    out.handle = acq.token;
    out.mapped_data = acq.mapped_ptr;
    out.capacity = acq.capacity;
    out.alignment = 4096u;
    out.is_device_local = false;
    out.is_pinned_host = true;
    return out;
}

void DxAccelArchiveExt::release_staging_buffer(AccelArchiveStagingBuffer &&buffer) noexcept {
    if (_impl && buffer.handle != invalid_resource_handle && (buffer.handle >> 56u) != 0u) {
        _impl->pinned_cached_pool->release_caller(buffer.handle, buffer.mapped_data);
        buffer = {};
        return;
    }
    AccelArchiveExt::release_staging_buffer(std::move(buffer));
}

AccelArchiveResult DxAccelArchiveExt::_check_compat_and_header(
    luisa::span<const std::byte> compat_blob,
    luisa::span<const std::byte> payload_prefix,
    uint64_t expected_payload_size,
    uint64_t meta_unpacked_size,
    uint64_t &out_deserialized_size) const noexcept {
    if (compat_blob.size() != sizeof(CompatInfo)) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::CORRUPT_HEADER,
            "DX12 AS archive compat blob has unexpected byte size.");
    }
    CompatInfo info{};
    std::memcpy(&info, compat_blob.data(), sizeof(CompatInfo));
    if (info.vendor_id != _compat.vendor_id ||
        info.device_id != _compat.device_id ||
        info.subsys_id != _compat.subsys_id ||
        info.revision != _compat.revision ||
        info.magic != kDxCompatMagic ||
        info.version != kDxCompatVersion ||
        info.raytracing_tier != _compat.raytracing_tier ||
        info.enhanced_barriers != _compat.enhanced_barriers) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::DEVICE_INCOMPATIBLE,
            luisa::format(
                "DX12 AS archive targets vendor=0x{:04x}:0x{:04x}, current is 0x{:04x}:0x{:04x}.",
                info.vendor_id, info.device_id, _compat.vendor_id, _compat.device_id));
    }
    if (info.umd_version != _compat.umd_version) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::DRIVER_INCOMPATIBLE,
            "DX12 display driver UMD version does not match active device.");
    }
    if (expected_payload_size < sizeof(D3D12_SERIALIZED_RAYTRACING_ACCELERATION_STRUCTURE_HEADER) ||
        payload_prefix.size() < sizeof(D3D12_SERIALIZED_RAYTRACING_ACCELERATION_STRUCTURE_HEADER)) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::CORRUPT_PAYLOAD,
            "DXR serialized BLAS payload is smaller than 56-byte header.");
    }
    D3D12_SERIALIZED_RAYTRACING_ACCELERATION_STRUCTURE_HEADER hdr{};
    std::memcpy(&hdr, payload_prefix.data(), sizeof(hdr));
    if (hdr.SerializedSizeInBytesIncludingHeader != expected_payload_size ||
        hdr.DeserializedSizeInBytes == 0u ||
        hdr.DeserializedSizeInBytes != meta_unpacked_size ||
        hdr.DeserializedSizeInBytes != info.deserialized_size ||
        hdr.NumBottomLevelAccelerationStructurePointersAfterHeader != 0u) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::CORRUPT_PAYLOAD,
            "DXR serialized BLAS header size or pointer count mismatch.");
    }
    auto const match_status = _device->native_device.device->CheckDriverMatchingIdentifier(
        D3D12_SERIALIZED_DATA_RAYTRACING_ACCELERATION_STRUCTURE,
        &hdr.DriverMatchingIdentifier);
    if (match_status != D3D12_DRIVER_MATCHING_IDENTIFIER_COMPATIBLE_WITH_DEVICE) {
        auto const err_status =
            (match_status == D3D12_DRIVER_MATCHING_IDENTIFIER_INCOMPATIBLE_VERSION) ?
                AccelArchiveStatus::DRIVER_INCOMPATIBLE :
                AccelArchiveStatus::DEVICE_INCOMPATIBLE;
        return accel_archive::make_archive_error(
            err_status,
            luisa::format(
                "D3D12 CheckDriverMatchingIdentifier failed (status={}).",
                static_cast<uint32_t>(match_status)));
    }
    out_deserialized_size = hdr.DeserializedSizeInBytes;
    return {};
}

AccelArchiveResult DxAccelArchiveExt::validate_mesh_archive(
    luisa::span<const std::byte> archive_bytes,
    const AccelArchiveMeshDesc &expected_desc,
    AccelArchiveMetadata *out_meta) const noexcept {
    if (!capabilities().supported) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::UNSUPPORTED_BACKEND,
            "DX12 DXR AS archive extension is not supported on this device.");
    }

    accel_archive::AccelArchiveEnvelopeView view{};
    auto env_res = accel_archive::decode_and_validate_envelope(
        archive_bytes,
        AccelArchiveBackendKind::DX,
        expected_desc,
        view);
    if (!env_res) {
        return env_res;
    }

    uint64_t deserialized_size = 0u;
    auto check_res = _check_compat_and_header(
        view.compat_blob,
        view.payload,
        view.payload.size(),
        view.meta.unpacked_as_size,
        deserialized_size);
    if (!check_res) {
        return check_res;
    }

    if (out_meta != nullptr) {
        *out_meta = view.meta;
    }
    AccelArchiveResult res{};
    res.status = AccelArchiveStatus::OK;
    res.readiness = AccelArchiveReadiness::NONE;
    res.unpacked_as_size = deserialized_size;
    res.serialized_payload_size = view.payload.size();
    res.is_compacted = view.meta.is_compacted;
    res.message = "validated";
    return res;
}

AccelArchiveResult DxAccelArchiveExt::export_mesh_archive(
    uint64_t stream_handle,
    uint64_t mesh_handle,
    const AccelArchiveMeshDesc &desc,
    luisa::vector<std::byte> &out_archive) noexcept {
    out_archive.clear();
    if (!capabilities().supported || !_impl) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::UNSUPPORTED_BACKEND,
            "DX12 DXR AS archive extension is not supported on this device.");
    }
    auto desc_res = accel_archive::validate_v1_static_triangle_desc(desc);
    if (!desc_res) {
        return desc_res;
    }

    LCCmdBuffer *cmd_buf = nullptr;
    BottomAccel *blas = nullptr;
    auto handle_res = check_stream_and_blas(_device, stream_handle, mesh_handle, cmd_buf, blas);
    if (!handle_res) {
        return handle_res;
    }
    if (!options_match(blas->Option(), desc.option)) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::OPTIONS_MISMATCH,
            "DX12 BLAS AccelOption does not match AccelArchiveMeshDesc::option.");
    }

    // Drain any in-flight build and CheckAccel compaction on the caller stream first.
    cmd_buf->Sync();

    if (!blas->IsBuilt() || !blas->HasAccelBuffer()) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::MESH_NOT_BUILT,
            "DX12 BLAS has not been built yet.");
    }
    if (!blas->IsTriangleMesh()) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::UNSUPPORTED_FEATURE,
            "AccelArchiveExt v1 supports static triangle BLAS only.");
    }
    if (blas->LastTriangleCount() != desc.triangle_count) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::KEY_MISMATCH,
            luisa::format(
                "DX12 BLAS primitive count ({}) does not match expected triangle_count ({}).",
                blas->LastTriangleCount(), desc.triangle_count));
    }

    auto &native_dev = _device->native_device;
    bool const enhanced = native_dev.feature_check.enhanced_barriers_supported();
    auto const blas_va = blas->GetAccelBuffer()->GetAddress();

    // Pass 1: Query serialized byte size via persistent info UAV + Readback buffers.
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION_DESC ser_desc{};
    {
        std::lock_guard info_lck{_impl->export_info_mtx};
        if (!_impl->ensure_export_info_buffers(&native_dev)) {
            return accel_archive::make_archive_error(
                AccelArchiveStatus::BACKEND_ERROR,
                "Failed to allocate DX12 AS serialization size query buffer.");
        }
        auto *info_uav = _impl->export_info_uav.Get();
        auto *info_rb = _impl->export_info_rb.Get();
        {
            auto allocator = cmd_buf->queue.create_allocator(0);
            auto *cmd_buffer = allocator->get_buffer();
            {
                auto builder = cmd_buffer->build();
                auto *cmdlist = builder.get_cb()->cmd_list();
                emit_resource_barrier(
                    &native_dev, builder, info_uav,
                    D3D12_BARRIER_SYNC_NONE,
                    D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO,
                    D3D12_BARRIER_ACCESS_COMMON,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC post_info{
                    .DestBuffer = info_uav->GetGPUVirtualAddress(),
                    .InfoType = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION};
                cmdlist->EmitRaytracingAccelerationStructurePostbuildInfo(&post_info, 1u, &blas_va);
                emit_resource_barrier(
                    &native_dev, builder, info_uav,
                    D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE);
                cmdlist->CopyBufferRegion(info_rb, 0u, info_uav, 0u, sizeof(ser_desc));
                emit_resource_barrier(
                    &native_dev, builder, info_uav,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_SYNC_NONE,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    D3D12_BARRIER_ACCESS_COMMON,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    enhanced ? D3D12_RESOURCE_STATE_COMMON : D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
            cmd_buf->queue.execute(std::move(allocator), {}, {}, false);
            cmd_buf->queue.complete();
        }
        void *mapped = nullptr;
        D3D12_RANGE read_range{0, sizeof(ser_desc)};
        if (FAILED(info_rb->Map(0, &read_range, &mapped)) || mapped == nullptr) {
            return accel_archive::make_archive_error(
                AccelArchiveStatus::BACKEND_ERROR,
                "Failed to map DX12 serialization size query readback buffer.");
        }
        std::memcpy(&ser_desc, mapped, sizeof(ser_desc));
        D3D12_RANGE empty_write{0, 0};
        info_rb->Unmap(0, &empty_write);
    }

    if (ser_desc.SerializedSizeInBytes < sizeof(D3D12_SERIALIZED_RAYTRACING_ACCELERATION_STRUCTURE_HEADER) ||
        ser_desc.NumBottomLevelAccelerationStructurePointers != 0u) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::BACKEND_ERROR,
            luisa::format(
                "Invalid DXR serialized size query (size={}, blas_ptrs={}).",
                ser_desc.SerializedSizeInBytes, ser_desc.NumBottomLevelAccelerationStructurePointers));
    }

    // Pass 2: Serialize BLAS into pooled GPU UAV buffer -> GPU checksum + pooled Readback buffer.
    auto const aligned_ser_size = CalcAlign(ser_desc.SerializedSizeInBytes, 256u);
    DxBufferPool::Acquisition ser_uav_acq{};
    DxBufferPool::Acquisition ser_rb_acq{};
    if (!_impl->export_ser_uav_pool->acquire(aligned_ser_size, false, ser_uav_acq)) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::BACKEND_ERROR,
            "Failed to acquire DX12 AS serialization UAV buffer.");
    }
    if (!_impl->export_rb_pool->acquire(ser_desc.SerializedSizeInBytes, false, ser_rb_acq)) {
        _impl->export_ser_uav_pool->release_gpu_by_token(ser_uav_acq.token);
        return accel_archive::make_archive_error(
            AccelArchiveStatus::BACKEND_ERROR,
            "Failed to acquire DX12 AS serialization readback buffer.");
    }

    auto release_export_slots = vstd::scope_exit([&]() noexcept {
        _impl->export_ser_uav_pool->release_gpu_by_token(ser_uav_acq.token);
        _impl->export_rb_pool->release_gpu_by_token(ser_rb_acq.token);
    });

    bool const use_gpu_checksum =
        ser_desc.SerializedSizeInBytes <= 0xffff0000ull &&
        _impl->ensure_checksum_kernel(&native_dev);
    uint8_t gpu_payload_csum[16]{};
    bool gpu_csum_valid = false;

    {
        std::unique_lock csum_lck{_impl->csum_mtx, std::defer_lock};
        if (use_gpu_checksum) {
            csum_lck.lock();
        }
        auto allocator = cmd_buf->queue.create_allocator(0);
        auto *cmd_buffer = allocator->get_buffer();
        {
            auto builder = cmd_buffer->build();
            auto *cmdlist = builder.get_cb()->cmd_list();
            emit_resource_barrier(
                &native_dev, builder, ser_uav_acq.resource,
                D3D12_BARRIER_SYNC_NONE,
                D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                D3D12_BARRIER_ACCESS_COMMON,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            cmdlist->CopyRaytracingAccelerationStructure(
                ser_uav_acq.gpu_va,
                blas_va,
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_SERIALIZE);
            if (use_gpu_checksum) {
                emit_resource_barrier(
                    &native_dev, builder, ser_uav_acq.resource,
                    D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_SYNC_COPY | D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE | D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                cmdlist->CopyBufferRegion(
                    ser_rb_acq.resource, 0u,
                    ser_uav_acq.resource, 0u,
                    ser_desc.SerializedSizeInBytes);
                _impl->record_checksum_dispatch(
                    &native_dev, builder, cmdlist,
                    ser_uav_acq.gpu_va, 0u, ser_desc.SerializedSizeInBytes, 0u);
                emit_resource_barrier(
                    &native_dev, builder, ser_uav_acq.resource,
                    D3D12_BARRIER_SYNC_COPY | D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_SYNC_NONE,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE | D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    D3D12_BARRIER_ACCESS_COMMON,
                    D3D12_RESOURCE_STATE_COPY_SOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    enhanced ? D3D12_RESOURCE_STATE_COMMON : D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            } else {
                emit_resource_barrier(
                    &native_dev, builder, ser_uav_acq.resource,
                    D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE);
                cmdlist->CopyBufferRegion(
                    ser_rb_acq.resource, 0u,
                    ser_uav_acq.resource, 0u,
                    ser_desc.SerializedSizeInBytes);
                emit_resource_barrier(
                    &native_dev, builder, ser_uav_acq.resource,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_SYNC_NONE,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    D3D12_BARRIER_ACCESS_COMMON,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    enhanced ? D3D12_RESOURCE_STATE_COMMON : D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
        }
        cmd_buf->queue.execute(std::move(allocator), {}, {}, false);
        cmd_buf->queue.complete();

        if (use_gpu_checksum) {
            uint32_t lanes[4]{};
            if (_impl->read_checksum_lanes(lanes)) {
                accel_archive::finalize_payload_checksum(lanes, ser_desc.SerializedSizeInBytes, gpu_payload_csum);
                gpu_csum_valid = true;
            }
        }
    }

    void *rb_mapped = nullptr;
    D3D12_RANGE rb_read_range{0, ser_desc.SerializedSizeInBytes};
    if (FAILED(ser_rb_acq.resource->Map(0, &rb_read_range, &rb_mapped)) || rb_mapped == nullptr) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::BACKEND_ERROR,
            "Failed to map DX12 serialization readback buffer.");
    }
    auto unmap_rb = vstd::scope_exit([&]() noexcept {
        D3D12_RANGE empty_write{0, 0};
        ser_rb_acq.resource->Unmap(0, &empty_write);
    });

    D3D12_SERIALIZED_RAYTRACING_ACCELERATION_STRUCTURE_HEADER hdr{};
    std::memcpy(&hdr, rb_mapped, sizeof(hdr));
    if (hdr.SerializedSizeInBytesIncludingHeader != ser_desc.SerializedSizeInBytes ||
        hdr.DeserializedSizeInBytes == 0u ||
        hdr.NumBottomLevelAccelerationStructurePointersAfterHeader != 0u) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::BACKEND_ERROR,
            "DXR serialized BLAS header failed post-readback sanity checks.");
    }

    CompatInfo compat_to_write = _compat;
    compat_to_write.deserialized_size = hdr.DeserializedSizeInBytes;

    bool const is_compacted = blas->IsCompacted();
    luisa::span<const std::byte> payload_span{
        static_cast<const std::byte *>(rb_mapped),
        ser_desc.SerializedSizeInBytes};
    auto encode_res = gpu_csum_valid ?
                          accel_archive::encode_envelope_with_payload_checksum(
                              AccelArchiveBackendKind::DX,
                              desc,
                              is_compacted,
                              hdr.DeserializedSizeInBytes,
                              luisa::span<const std::byte>{
                                  reinterpret_cast<const std::byte *>(&compat_to_write),
                                  sizeof(compat_to_write)},
                              payload_span,
                              gpu_payload_csum,
                              out_archive) :
                          accel_archive::encode_envelope(
                              AccelArchiveBackendKind::DX,
                              desc,
                              is_compacted,
                              hdr.DeserializedSizeInBytes,
                              luisa::span<const std::byte>{
                                  reinterpret_cast<const std::byte *>(&compat_to_write),
                                  sizeof(compat_to_write)},
                              payload_span,
                              out_archive);
    if (!encode_res) {
        return encode_res;
    }

    encode_res.readiness = AccelArchiveReadiness::READY_IMMEDIATELY;
    encode_res.unpacked_as_size = hdr.DeserializedSizeInBytes;
    encode_res.serialized_payload_size = payload_span.size();
    encode_res.is_compacted = is_compacted;
    encode_res.message = "exported";
    return encode_res;
}

AccelArchiveResult DxAccelArchiveExt::import_mesh_archive(
    uint64_t stream_handle,
    uint64_t mesh_handle,
    const AccelArchiveMeshDesc &expected_desc,
    const AccelArchiveGeometryBinding &geometry_binding,
    luisa::span<const std::byte> archive_bytes) noexcept {
    AccelArchiveImportOptions default_opts{};
    return import_mesh_archive_with_options(
        stream_handle,
        mesh_handle,
        expected_desc,
        geometry_binding,
        archive_bytes,
        default_opts);
}

AccelArchiveResult DxAccelArchiveExt::import_mesh_archive_with_options(
    uint64_t stream_handle,
    uint64_t mesh_handle,
    const AccelArchiveMeshDesc &expected_desc,
    const AccelArchiveGeometryBinding &,
    luisa::span<const std::byte> archive_bytes,
    const AccelArchiveImportOptions &options) noexcept {
    if (!capabilities().supported || !_impl) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::UNSUPPORTED_BACKEND,
            "DX12 DXR AS archive extension is not supported on this device.");
    }

    accel_archive::AccelArchiveEnvelopeView view{};
    uint8_t expected_payload_checksum[16]{};
    auto env_res = accel_archive::decode_envelope_header_and_compat(
        archive_bytes,
        AccelArchiveBackendKind::DX,
        expected_desc,
        view,
        expected_payload_checksum);
    if (!env_res) {
        return env_res;
    }

    uint64_t deserialized_size = 0u;
    auto check_res = _check_compat_and_header(
        view.compat_blob,
        view.payload,
        view.payload.size(),
        view.meta.unpacked_as_size,
        deserialized_size);
    if (!check_res) {
        return check_res;
    }

    LCCmdBuffer *cmd_buf = nullptr;
    BottomAccel *blas = nullptr;
    auto handle_res = check_stream_and_blas(_device, stream_handle, mesh_handle, cmd_buf, blas);
    if (!handle_res) {
        return handle_res;
    }
    if (!options_match(blas->Option(), expected_desc.option)) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::OPTIONS_MISMATCH,
            "Target DX12 Mesh AccelOption does not match archive AccelOption.");
    }

    auto &native_dev = _device->native_device;
    auto const payload_size = view.payload.size();

    // Check if caller filled one of our persistently pinned staging buffers (zero CPU copy!).
    DxBufferPool::Acquisition caller_pinned{};
    size_t caller_offset = 0u;
    bool const is_pinned_zero_copy = _impl->pinned_cached_pool->match_caller_buffer_and_lease_gpu(
        view.payload.data(), payload_size, caller_pinned, caller_offset);

    if (is_pinned_zero_copy) {
        bool const use_gpu_verify =
            options.verify_payload_checksum &&
            payload_size <= 0xffff0000ull &&
            _impl->ensure_checksum_kernel(&native_dev);
        if (options.verify_payload_checksum && !use_gpu_verify) {
            auto csum_res = accel_archive::verify_payload_checksum(view.payload, expected_payload_checksum);
            if (!csum_res) {
                _impl->pinned_cached_pool->release_gpu_by_token(caller_pinned.token);
                return csum_res;
            }
        }

        // CopyBufferRegion SDMA from pinned L0 -> VRAM DEFAULT staging -> (optional GPU verify) -> DESERIALIZE.
        DxBufferPool::Acquisition vram_acq{};
        if (!_impl->vram_staging_pool->acquire(payload_size, false, vram_acq)) {
            _impl->pinned_cached_pool->release_gpu_by_token(caller_pinned.token);
            return accel_archive::make_archive_error(
                AccelArchiveStatus::BACKEND_ERROR,
                "Failed to acquire DX12 VRAM staging buffer for pinned import.");
        }

        if (use_gpu_verify) {
            bool csum_ok = false;
            {
                std::lock_guard csum_lck{_impl->csum_mtx};
                auto verify_alloc = cmd_buf->queue.create_allocator(native_dev.max_allocator_count);
                {
                    auto *cmd_buffer = verify_alloc->get_buffer();
                    auto builder = cmd_buffer->build();
                    auto *cmdlist = builder.get_cb()->cmd_list();
                    emit_resource_barrier(
                        &native_dev, builder, vram_acq.resource,
                        D3D12_BARRIER_SYNC_NONE,
                        D3D12_BARRIER_SYNC_COPY,
                        D3D12_BARRIER_ACCESS_COMMON,
                        D3D12_BARRIER_ACCESS_COPY_DEST,
                        D3D12_RESOURCE_STATE_COMMON,
                        D3D12_RESOURCE_STATE_COPY_DEST);
                    cmdlist->CopyBufferRegion(
                        vram_acq.resource, 0u,
                        caller_pinned.resource, caller_offset,
                        payload_size);
                    emit_resource_barrier(
                        &native_dev, builder, vram_acq.resource,
                        D3D12_BARRIER_SYNC_COPY,
                        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        D3D12_BARRIER_ACCESS_COPY_DEST,
                        D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    _impl->record_checksum_dispatch(
                        &native_dev, builder, cmdlist,
                        vram_acq.gpu_va, 0u, payload_size, 0u);
                    emit_resource_barrier(
                        &native_dev, builder, vram_acq.resource,
                        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        D3D12_BARRIER_SYNC_ALL,
                        D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                        D3D12_BARRIER_ACCESS_COMMON,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_COMMON);
                }
                cmd_buf->queue.execute(std::move(verify_alloc), {}, {}, false);
                cmd_buf->queue.complete();
                uint32_t lanes[4]{};
                if (_impl->read_checksum_lanes(lanes)) {
                    uint8_t computed[16]{};
                    accel_archive::finalize_payload_checksum(lanes, payload_size, computed);
                    csum_ok = std::memcmp(computed, expected_payload_checksum, 16u) == 0;
                }
            }
            _impl->pinned_cached_pool->release_gpu_by_token(caller_pinned.token);
            if (!csum_ok) {
                _impl->vram_staging_pool->release_gpu_by_token(vram_acq.token);
                return accel_archive::make_archive_error(
                    AccelArchiveStatus::CORRUPT_PAYLOAD,
                    "DX12 GPU verification kernel detected corrupt native AS payload.");
            }

            auto allocator = cmd_buf->queue.create_allocator(native_dev.max_allocator_count);
            auto new_accel_buf = vstd::create_unique(new DefaultBuffer(
                &native_dev,
                CalcAlign(deserialized_size, 65536u),
                native_dev.default_allocator.get(),
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                false,
                "blas-accel-buffer"));
            {
                auto *cmd_buffer = allocator->get_buffer();
                auto builder = cmd_buffer->build();
                auto *cmdlist = builder.get_cb()->cmd_list();
                emit_resource_barrier(
                    &native_dev, builder, vram_acq.resource,
                    D3D12_BARRIER_SYNC_ALL,
                    D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_ACCESS_COMMON,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                cmdlist->CopyRaytracingAccelerationStructure(
                    new_accel_buf->GetAddress(),
                    vram_acq.gpu_va,
                    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_DESERIALIZE);
                BottomAccel::EmitPostCopyBarrier(builder, new_accel_buf.get());
                emit_resource_barrier(
                    &native_dev, builder, vram_acq.resource,
                    D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_SYNC_ALL,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    D3D12_BARRIER_ACCESS_COMMON,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COMMON);
            }
            blas->ReplaceFromArchive(
                allocator.get(),
                std::move(new_accel_buf),
                deserialized_size,
                view.meta.is_compacted,
                expected_desc.triangle_count);
            allocator->execute_after_complete([
                                                  vram_pool = _impl->vram_staging_pool,
                                                  vram_tok = vram_acq.token]() noexcept {
                vram_pool->release_gpu_by_token(vram_tok);
            });
            cmd_buf->queue.execute(std::move(allocator), {}, {}, false);
        } else {
            auto allocator = cmd_buf->queue.create_allocator(native_dev.max_allocator_count);
            auto new_accel_buf = vstd::create_unique(new DefaultBuffer(
                &native_dev,
                CalcAlign(deserialized_size, 65536u),
                native_dev.default_allocator.get(),
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                false,
                "blas-accel-buffer"));

            {
                auto *cmd_buffer = allocator->get_buffer();
                auto builder = cmd_buffer->build();
                auto *cmdlist = builder.get_cb()->cmd_list();
                emit_resource_barrier(
                    &native_dev, builder, vram_acq.resource,
                    D3D12_BARRIER_SYNC_NONE,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_ACCESS_COMMON,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COPY_DEST);
                cmdlist->CopyBufferRegion(
                    vram_acq.resource, 0u,
                    caller_pinned.resource, caller_offset,
                    payload_size);
                emit_resource_barrier(
                    &native_dev, builder, vram_acq.resource,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                cmdlist->CopyRaytracingAccelerationStructure(
                    new_accel_buf->GetAddress(),
                    vram_acq.gpu_va,
                    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_DESERIALIZE);
                BottomAccel::EmitPostCopyBarrier(builder, new_accel_buf.get());
                emit_resource_barrier(
                    &native_dev, builder, vram_acq.resource,
                    D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_SYNC_ALL,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    D3D12_BARRIER_ACCESS_COMMON,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COMMON);
            }

            blas->ReplaceFromArchive(
                allocator.get(),
                std::move(new_accel_buf),
                deserialized_size,
                view.meta.is_compacted,
                expected_desc.triangle_count);

            allocator->execute_after_complete([
                                                  pinned_pool = _impl->pinned_cached_pool,
                                                  vram_pool = _impl->vram_staging_pool,
                                                  pinned_tok = caller_pinned.token,
                                                  vram_tok = vram_acq.token]() noexcept {
                pinned_pool->release_gpu_by_token(pinned_tok);
                vram_pool->release_gpu_by_token(vram_tok);
            });
            cmd_buf->queue.execute(std::move(allocator), {}, {}, false);
        }
    } else {
        // Pageable host memory: blast into persistent GPU_UPLOAD (ReBAR VRAM) or UPLOAD pool
        // in parallel while concurrently hashing the payload in cached RAM.
        DxBufferPool::Acquisition up_acq{};
        if (!_impl->gpu_upload_pool->acquire(payload_size, false, up_acq)) {
            return accel_archive::make_archive_error(
                AccelArchiveStatus::BACKEND_ERROR,
                "Failed to acquire DX12 GPU upload staging buffer.");
        }

        if (!accel_archive::copy_payload_optimized(
                up_acq.mapped_ptr,
                view.payload,
                options.verify_payload_checksum,
                expected_payload_checksum)) {
            _impl->gpu_upload_pool->release_gpu_by_token(up_acq.token);
            return accel_archive::make_archive_error(
                AccelArchiveStatus::CORRUPT_PAYLOAD,
                "DX12 AS archive payload checksum mismatch.");
        }

        auto allocator = cmd_buf->queue.create_allocator(native_dev.max_allocator_count);
        auto new_accel_buf = vstd::create_unique(new DefaultBuffer(
            &native_dev,
            CalcAlign(deserialized_size, 65536u),
            native_dev.default_allocator.get(),
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            false,
            "blas-accel-buffer"));

        DxBufferPool::Acquisition vram_acq{};
        if (up_acq.is_gpu_upload) {
            // ReBAR GPU_UPLOAD lives directly in VRAM — deserialize directly with zero intermediate copy!
            auto *cmd_buffer = allocator->get_buffer();
            auto builder = cmd_buffer->build();
            builder.get_cb()->cmd_list()->CopyRaytracingAccelerationStructure(
                new_accel_buf->GetAddress(),
                up_acq.gpu_va,
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_DESERIALIZE);
            BottomAccel::EmitPostCopyBarrier(builder, new_accel_buf.get());
        } else {
            // Non-ReBAR UPLOAD fallback: DMA CopyBufferRegion -> DEFAULT VRAM -> DESERIALIZE.
            if (!_impl->vram_staging_pool->acquire(payload_size, false, vram_acq)) {
                _impl->gpu_upload_pool->release_gpu_by_token(up_acq.token);
                return accel_archive::make_archive_error(
                    AccelArchiveStatus::BACKEND_ERROR,
                    "Failed to acquire DX12 VRAM staging buffer.");
            }
            auto *cmd_buffer = allocator->get_buffer();
            auto builder = cmd_buffer->build();
            auto *cmdlist = builder.get_cb()->cmd_list();
            emit_resource_barrier(
                &native_dev, builder, vram_acq.resource,
                D3D12_BARRIER_SYNC_NONE,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_COMMON,
                D3D12_BARRIER_ACCESS_COPY_DEST,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST);
            cmdlist->CopyBufferRegion(
                vram_acq.resource, 0u,
                up_acq.resource, 0u,
                payload_size);
            emit_resource_barrier(
                &native_dev, builder, vram_acq.resource,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                D3D12_BARRIER_ACCESS_COPY_DEST,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            cmdlist->CopyRaytracingAccelerationStructure(
                new_accel_buf->GetAddress(),
                vram_acq.gpu_va,
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_DESERIALIZE);
            BottomAccel::EmitPostCopyBarrier(builder, new_accel_buf.get());
            emit_resource_barrier(
                &native_dev, builder, vram_acq.resource,
                D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                D3D12_BARRIER_SYNC_ALL,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                D3D12_BARRIER_ACCESS_COMMON,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COMMON);
        }

        blas->ReplaceFromArchive(
            allocator.get(),
            std::move(new_accel_buf),
            deserialized_size,
            view.meta.is_compacted,
            expected_desc.triangle_count);

        allocator->execute_after_complete([
                                              up_pool = _impl->gpu_upload_pool,
                                              vram_pool = _impl->vram_staging_pool,
                                              up_tok = up_acq.token,
                                              vram_tok = vram_acq.token]() noexcept {
            up_pool->release_gpu_by_token(up_tok);
            vram_pool->release_gpu_by_token(vram_tok);
        });
        cmd_buf->queue.execute(std::move(allocator), {}, {}, false);
    }

    AccelArchiveResult res{};
    res.status = AccelArchiveStatus::OK;
    res.readiness = AccelArchiveReadiness::READY_ON_STREAM;
    res.unpacked_as_size = deserialized_size;
    res.serialized_payload_size = payload_size;
    res.is_compacted = view.meta.is_compacted;
    res.message = is_pinned_zero_copy ? "imported_pinned_on_stream" : "imported_on_stream";
    return res;
}

AccelArchiveResult DxAccelArchiveExt::import_mesh_archive_file(
    uint64_t stream_handle,
    uint64_t mesh_handle,
    const AccelArchiveMeshDesc &expected_desc,
    const AccelArchiveGeometryBinding &geometry_binding,
    luisa::string_view file_path,
    const AccelArchiveImportOptions &options) noexcept {
    if (!capabilities().supported || !_impl) {
        return accel_archive::make_archive_error(
            AccelArchiveStatus::UNSUPPORTED_BACKEND,
            "DX12 DXR AS archive extension is not supported on this device.");
    }
    if (!options.verify_payload_checksum && dx_accel_archive_use_dstorage_ext_enabled()) {
        AccelArchiveBatchImportItem item{};
        item.mesh_handle = mesh_handle;
        item.expected_desc = expected_desc;
        item.geometry_binding = geometry_binding;
        item.file_path = file_path;
        AccelArchiveResult result{};
        _import_mesh_archive_batch_impl(
            stream_handle,
            luisa::span<const AccelArchiveBatchImportItem>{&item, 1u},
            options,
            luisa::span<AccelArchiveResult>{&result, 1u},
            /*cache_open_files=*/false);
        return result;
    }

    // Combine DirectStorage NVMe -> DEFAULT VRAM directly with our GPU verification kernel
    // when verify_payload_checksum is requested so verified file import never touches host payload RAM!
    bool const can_verify_with_gpu =
        !options.verify_payload_checksum ||
        _impl->ensure_checksum_kernel(&_device->native_device);
    if (can_verify_with_gpu && _impl->ensure_dstorage(_device)) {
        LCCmdBuffer *cmd_buf = nullptr;
        BottomAccel *blas = nullptr;
        auto handle_res = check_stream_and_blas(_device, stream_handle, mesh_handle, cmd_buf, blas);
        if (!handle_res) {
            return handle_res;
        }
        if (!options_match(blas->Option(), expected_desc.option)) {
            return accel_archive::make_archive_error(
                AccelArchiveStatus::OPTIONS_MISMATCH,
                "Target DX12 Mesh AccelOption does not match archive AccelOption.");
        }

        luisa::vector<wchar_t> wpath;
        if (!utf8_to_wide(file_path, wpath)) {
            return accel_archive::make_archive_error(
                AccelArchiveStatus::INVALID_ARGUMENT,
                "Invalid UTF-8 file path passed to DxAccelArchiveExt::import_mesh_archive_file.");
        }

        HANDLE hfile = CreateFileW(
            wpath.data(),
            GENERIC_READ,
            FILE_SHARE_READ,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
            nullptr);
        if (hfile == INVALID_HANDLE_VALUE) {
            return accel_archive::make_archive_error(
                AccelArchiveStatus::BACKEND_ERROR,
                luisa::format("Failed to open archive file: {}", file_path));
        }

        LARGE_INTEGER li_size{};
        if (!GetFileSizeEx(hfile, &li_size) || li_size.QuadPart <= 0) {
            CloseHandle(hfile);
            return accel_archive::make_archive_error(
                AccelArchiveStatus::CORRUPT_HEADER,
                "Archive file is empty or size query failed.");
        }
        uint64_t const total_file_size = static_cast<uint64_t>(li_size.QuadPart);
        size_t prefix_cap = static_cast<size_t>(std::min<uint64_t>(total_file_size, 4096ull));
        luisa::vector<std::byte> prefix(prefix_cap);
        DWORD bytes_read = 0u;
        if (!ReadFile(hfile, prefix.data(), static_cast<DWORD>(prefix_cap), &bytes_read, nullptr) ||
            bytes_read < sizeof(accel_archive::AccelArchiveEnvelopeHeader)) {
            CloseHandle(hfile);
            return accel_archive::make_archive_error(
                AccelArchiveStatus::CORRUPT_HEADER,
                "Failed to read archive envelope header.");
        }
        prefix.resize(bytes_read);

        accel_archive::AccelArchiveEnvelopeHeader hdr_preview{};
        std::memcpy(&hdr_preview, prefix.data(), sizeof(hdr_preview));
        size_t const min_prefix_needed =
            static_cast<size_t>(hdr_preview.header_size) +
            static_cast<size_t>(hdr_preview.compat_blob_size) +
            sizeof(D3D12_SERIALIZED_RAYTRACING_ACCELERATION_STRUCTURE_HEADER);
        if (min_prefix_needed > prefix.size() && min_prefix_needed <= total_file_size && min_prefix_needed <= (1ull << 20u)) {
            LARGE_INTEGER zero{};
            SetFilePointerEx(hfile, zero, nullptr, FILE_BEGIN);
            prefix.resize(min_prefix_needed);
            DWORD extra_read = 0u;
            if (!ReadFile(hfile, prefix.data(), static_cast<DWORD>(min_prefix_needed), &extra_read, nullptr)) {
                CloseHandle(hfile);
                return accel_archive::make_archive_error(
                    AccelArchiveStatus::CORRUPT_HEADER,
                    "Failed to read extended archive envelope prefix.");
            }
            prefix.resize(extra_read);
        }
        CloseHandle(hfile);

        AccelArchiveMetadata meta{};
        uint64_t payload_offset = 0u;
        luisa::span<const std::byte> compat_blob;
        uint8_t expected_payload_checksum[16]{};
        auto pre_res = accel_archive::decode_envelope_prefix(
            prefix,
            total_file_size,
            AccelArchiveBackendKind::DX,
            expected_desc,
            meta,
            payload_offset,
            compat_blob,
            expected_payload_checksum);
        if (!pre_res) {
            return pre_res;
        }
        if (prefix.size() < payload_offset + sizeof(D3D12_SERIALIZED_RAYTRACING_ACCELERATION_STRUCTURE_HEADER)) {
            return accel_archive::make_archive_error(
                AccelArchiveStatus::CORRUPT_PAYLOAD,
                "Archive file prefix does not cover DXR serialized header.");
        }
        luisa::span<const std::byte> payload_hdr_span{
            prefix.data() + payload_offset,
            prefix.size() - static_cast<size_t>(payload_offset)};

        uint64_t deserialized_size = 0u;
        auto check_res = _check_compat_and_header(
            compat_blob,
            payload_hdr_span,
            meta.payload_size,
            meta.unpacked_as_size,
            deserialized_size);
        if (!check_res) {
            return check_res;
        }

        bool const ds_can_verify =
            !options.verify_payload_checksum ||
            (meta.payload_size <= 0xffff0000ull &&
             _impl->ensure_checksum_kernel(&_device->native_device));
        if (ds_can_verify) {
            Microsoft::WRL::ComPtr<IDStorageFile> ds_file;
            if (SUCCEEDED(_impl->ds_factory->OpenFile(wpath.data(), IID_PPV_ARGS(ds_file.GetAddressOf()))) &&
                ds_file) {
                DxBufferPool::Acquisition vram_acq{};
                if (_impl->vram_staging_pool->acquire(meta.payload_size, false, vram_acq)) {
                    uint64_t sig_val = 0u;
                    {
                        std::lock_guard lck{_impl->ds_mtx};
                        size_t consumed = 0u;
                        while (consumed < meta.payload_size) {
                            size_t const chunk = std::min<size_t>(meta.payload_size - consumed, kDxDStorageChunkBytes);
                            DSTORAGE_REQUEST req{};
                            req.Options.CompressionFormat = DSTORAGE_COMPRESSION_FORMAT_NONE;
                            req.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
                            req.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_BUFFER;
                            req.Source.File.Source = ds_file.Get();
                            req.Source.File.Offset = payload_offset + consumed;
                            req.Source.File.Size = static_cast<UINT32>(chunk);
                            req.Destination.Buffer.Resource = vram_acq.resource;
                            req.Destination.Buffer.Offset = consumed;
                            req.Destination.Buffer.Size = static_cast<UINT32>(chunk);
                            req.UncompressedSize = static_cast<UINT32>(chunk);
                            _impl->ds_queue->EnqueueRequest(&req);
                            consumed += chunk;
                        }
                        sig_val = ++_impl->ds_fence_value;
                        _impl->ds_queue->EnqueueSignal(_impl->ds_fence.Get(), sig_val);
                        _impl->ds_queue->Submit();
                    }

                    // Queue GPU fence wait BEFORE checksum / DESERIALIZE command list on cmd_buf's queue.
                    auto &native_dev = _device->native_device;
                    cmd_buf->queue.queue()->Wait(_impl->ds_fence.Get(), sig_val);

                    if (options.verify_payload_checksum) {
                        bool csum_ok = false;
                        {
                            std::lock_guard csum_lck{_impl->csum_mtx};
                            auto verify_alloc = cmd_buf->queue.create_allocator(native_dev.max_allocator_count);
                            {
                                auto *cmd_buffer = verify_alloc->get_buffer();
                                auto builder = cmd_buffer->build();
                                auto *cmdlist = builder.get_cb()->cmd_list();
                                emit_resource_barrier(
                                    &native_dev, builder, vram_acq.resource,
                                    D3D12_BARRIER_SYNC_ALL,
                                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                    D3D12_BARRIER_ACCESS_COMMON,
                                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                                    D3D12_RESOURCE_STATE_COMMON,
                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                                _impl->record_checksum_dispatch(
                                    &native_dev, builder, cmdlist,
                                    vram_acq.gpu_va, 0u, meta.payload_size, 0u);
                                emit_resource_barrier(
                                    &native_dev, builder, vram_acq.resource,
                                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                    D3D12_BARRIER_SYNC_ALL,
                                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                                    D3D12_BARRIER_ACCESS_COMMON,
                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                    D3D12_RESOURCE_STATE_COMMON);
                            }
                            cmd_buf->queue.execute(std::move(verify_alloc), {}, {}, false);
                            cmd_buf->queue.complete();
                            uint32_t lanes[4]{};
                            if (_impl->read_checksum_lanes(lanes)) {
                                uint8_t computed[16]{};
                                accel_archive::finalize_payload_checksum(lanes, meta.payload_size, computed);
                                csum_ok = std::memcmp(computed, expected_payload_checksum, 16u) == 0;
                            }
                        }
                        if (!csum_ok) {
                            ds_file.Reset();
                            _impl->vram_staging_pool->release_gpu_by_token(vram_acq.token);
                            return accel_archive::make_archive_error(
                                AccelArchiveStatus::CORRUPT_PAYLOAD,
                                "DirectStorage GPU verification kernel detected corrupt AS payload.");
                        }
                    }

                    auto allocator = cmd_buf->queue.create_allocator(native_dev.max_allocator_count);
                    auto new_accel_buf = vstd::create_unique(new DefaultBuffer(
                        &native_dev,
                        CalcAlign(deserialized_size, 65536u),
                        native_dev.default_allocator.get(),
                        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                        false,
                        "blas-accel-buffer"));

                    {
                        auto *cmd_buffer = allocator->get_buffer();
                        auto builder = cmd_buffer->build();
                        auto *cmdlist = builder.get_cb()->cmd_list();
                        emit_resource_barrier(
                            &native_dev, builder, vram_acq.resource,
                            D3D12_BARRIER_SYNC_ALL,
                            D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                            D3D12_BARRIER_ACCESS_COMMON,
                            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                            D3D12_RESOURCE_STATE_COMMON,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                        cmdlist->CopyRaytracingAccelerationStructure(
                            new_accel_buf->GetAddress(),
                            vram_acq.gpu_va,
                            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_DESERIALIZE);
                        BottomAccel::EmitPostCopyBarrier(builder, new_accel_buf.get());
                        emit_resource_barrier(
                            &native_dev, builder, vram_acq.resource,
                            D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                            D3D12_BARRIER_SYNC_ALL,
                            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                            D3D12_BARRIER_ACCESS_COMMON,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            D3D12_RESOURCE_STATE_COMMON);
                    }

                    blas->ReplaceFromArchive(
                        allocator.get(),
                        std::move(new_accel_buf),
                        deserialized_size,
                        meta.is_compacted,
                        expected_desc.triangle_count);

                    auto file_holder = std::make_shared<Microsoft::WRL::ComPtr<IDStorageFile>>(std::move(ds_file));
                    allocator->execute_after_complete([
                                                          vram_pool = _impl->vram_staging_pool,
                                                          vram_tok = vram_acq.token,
                                                          file_holder]() noexcept {
                        file_holder->Reset();
                        vram_pool->release_gpu_by_token(vram_tok);
                    });
                    cmd_buf->queue.execute(std::move(allocator), {}, {}, false);

                    AccelArchiveResult res{};
                    res.status = AccelArchiveStatus::OK;
                    res.readiness = AccelArchiveReadiness::READY_ON_STREAM;
                    res.unpacked_as_size = deserialized_size;
                    res.serialized_payload_size = meta.payload_size;
                    res.is_compacted = meta.is_compacted;
                    res.message = options.verify_payload_checksum ?
                                      "imported_dstorage_verified_on_stream" :
                                      "imported_dstorage_on_stream";
                    return res;
                }
            }
        }
    }

    // Verified path (or DirectStorage unavailable fallback): base class reads unbuffered
    // directly into our WRITE_BACK L0 pinned pool and calls import_mesh_archive_with_options().
    return AccelArchiveExt::import_mesh_archive_file(
        stream_handle,
        mesh_handle,
        expected_desc,
        geometry_binding,
        file_path,
        options);
}

void DxAccelArchiveExt::invalidate_cached_file(luisa::string_view file_path) noexcept {
    if (!_impl) {
        return;
    }
    luisa::vector<uint64_t> lc_to_close;
    DStorageExtImpl *lc_ds_ext = nullptr;
    uint64_t lc_ds_stream = luisa::compute::invalid_resource_handle;
    {
        std::lock_guard lck{_impl->ds_mtx};
        lc_ds_ext = _impl->lc_ds_ext;
        lc_ds_stream = _impl->lc_ds_stream_handle;
        if (file_path.empty()) {
            _impl->ds_file_cache.clear();
            lc_to_close.reserve(_impl->lc_ds_file_cache.size());
            for (const auto &kv : _impl->lc_ds_file_cache) {
                if (kv.second.first != luisa::compute::invalid_resource_handle) {
                    lc_to_close.push_back(kv.second.first);
                }
            }
            _impl->lc_ds_file_cache.clear();
        } else {
            _impl->ds_file_cache.erase(std::string{file_path});
            for (const char *prefix : {"0:", "1:"}) {
                std::string key{prefix};
                key.append(file_path.data(), file_path.size());
                if (auto it = _impl->lc_ds_file_cache.find(key); it != _impl->lc_ds_file_cache.end()) {
                    if (it->second.first != luisa::compute::invalid_resource_handle) {
                        lc_to_close.push_back(it->second.first);
                    }
                    _impl->lc_ds_file_cache.erase(it);
                }
            }
        }
    }
    if (!lc_to_close.empty()) {
        if (lc_ds_ext != nullptr) {
            for (const uint64_t h : lc_to_close) {
                lc_ds_ext->close_file_handle(h);
            }
        }
        if (_device != nullptr && lc_ds_stream != luisa::compute::invalid_resource_handle) {
            _device->synchronize_stream(lc_ds_stream);
        }
    }
}

void DxAccelArchiveExt::import_mesh_archive_batch(
    uint64_t stream_handle,
    luisa::span<const AccelArchiveBatchImportItem> items,
    const AccelArchiveImportOptions &options,
    luisa::span<AccelArchiveResult> out_results) noexcept {
    _import_mesh_archive_batch_impl(
        stream_handle, items, options, out_results, /*cache_open_files=*/true);
}

void DxAccelArchiveExt::_import_mesh_archive_batch_impl(
    uint64_t stream_handle,
    luisa::span<const AccelArchiveBatchImportItem> items,
    const AccelArchiveImportOptions &options,
    luisa::span<AccelArchiveResult> out_results,
    bool cache_open_files) noexcept {
    const size_t count = std::min(items.size(), out_results.size());
    for (size_t i = 0u; i < count; ++i) {
        out_results[i] = {};
    }
    if (count == 0u) {
        return;
    }
    if (!capabilities().supported || !_impl) {
        const auto err = accel_archive::make_archive_error(
            AccelArchiveStatus::UNSUPPORTED_BACKEND,
            "DX12 DXR AS archive extension is not supported on this device.");
        for (size_t i = 0u; i < count; ++i) {
            out_results[i] = err;
        }
        return;
    }
    if (stream_handle == invalid_resource_handle) {
        const auto err = accel_archive::make_archive_error(
            AccelArchiveStatus::INVALID_ARGUMENT,
            "Invalid stream handle passed to DxAccelArchiveExt::import_mesh_archive_batch.");
        for (size_t i = 0u; i < count; ++i) {
            out_results[i] = err;
        }
        return;
    }
    auto *base = reinterpret_cast<CmdQueueBase *>(stream_handle);
    if (base->tag() != CmdQueueTag::MainCmd) {
        const auto err = accel_archive::make_archive_error(
            AccelArchiveStatus::INVALID_ARGUMENT,
            "stream_handle is not a main DX12 compute/graphics stream.");
        for (size_t i = 0u; i < count; ++i) {
            out_results[i] = err;
        }
        return;
    }
    auto *cmd_buf = static_cast<LCCmdBuffer *>(base);
    if (cmd_buf->queue.Type() == D3D12_COMMAND_LIST_TYPE_COPY) {
        const auto err = accel_archive::make_archive_error(
            AccelArchiveStatus::INVALID_ARGUMENT,
            "DXR AS serialize/deserialize requires a compute or direct queue.");
        for (size_t i = 0u; i < count; ++i) {
            out_results[i] = err;
        }
        return;
    }

    auto &native_dev = _device->native_device;

    struct DsBatchEntry {
        size_t item_index{0u};
        BottomAccel *blas{nullptr};
        uint64_t triangle_count{0u};
        bool is_compacted{false};
        uint64_t deserialized_size{0u};
        uint64_t file_payload_offset{0u};
        uint64_t payload_size{0u};
        size_t slab_offset{0u};
        std::shared_ptr<Microsoft::WRL::ComPtr<IDStorageFile>> ds_file;
        uint64_t lc_ds_file_handle{invalid_resource_handle};
    };

    struct MemBatchEntry {
        size_t item_index{0u};
        BottomAccel *blas{nullptr};
        uint64_t triangle_count{0u};
        bool is_compacted{false};
        uint64_t deserialized_size{0u};
        luisa::span<const std::byte> payload;
        uint8_t expected_checksum[16]{};
        size_t slab_offset{0u};
        luisa::vector<std::byte> owned_slice_bytes;
    };

    std::unordered_map<std::string, HANDLE> open_handles;
    auto close_open_handles = vstd::scope_exit([&]() noexcept {
        for (auto &kv : open_handles) {
            if (kv.second != INVALID_HANDLE_VALUE) {
                CloseHandle(kv.second);
            }
        }
        open_handles.clear();
    });

    auto get_win32_handle = [&](luisa::string_view file_path, HANDLE &out_handle) noexcept -> AccelArchiveResult {
        std::string key{file_path};
        if (auto it = open_handles.find(key); it != open_handles.end()) {
            out_handle = it->second;
            return {};
        }
        luisa::vector<wchar_t> wpath;
        if (!utf8_to_wide(file_path, wpath)) {
            return accel_archive::make_archive_error(
                AccelArchiveStatus::INVALID_ARGUMENT,
                "Invalid UTF-8 file path passed to DxAccelArchiveExt::import_mesh_archive_batch.");
        }
        HANDLE h = CreateFileW(
            wpath.data(),
            GENERIC_READ,
            FILE_SHARE_READ,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
            nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            return accel_archive::make_archive_error(
                AccelArchiveStatus::BACKEND_ERROR,
                luisa::format("Failed to open archive file: {}", file_path));
        }
        open_handles.emplace(std::move(key), h);
        out_handle = h;
        return {};
    };

    auto read_win32_range = [](HANDLE h, uint64_t offset, std::byte *dst, size_t bytes) noexcept -> size_t {
        size_t total = 0u;
        while (total < bytes) {
            uint64_t const pos = offset + total;
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(pos & 0xffffffffull);
            ov.OffsetHigh = static_cast<DWORD>((pos >> 32u) & 0xffffffffull);
            DWORD const chunk = static_cast<DWORD>(std::min<size_t>(bytes - total, 32ull << 20u));
            DWORD got = 0u;
            if (!ReadFile(h, dst + total, chunk, &got, &ov) || got == 0u) {
                break;
            }
            total += got;
        }
        return total;
    };

    std::unordered_map<std::string, std::pair<uint64_t, size_t>> local_lc_ds_files;
    auto close_local_lc_ds_files = vstd::scope_exit([&]() noexcept {
        if (local_lc_ds_files.empty()) {
            return;
        }
        DStorageExtImpl *ds_ext = nullptr;
        {
            std::lock_guard lck{_impl->ds_mtx};
            ds_ext = _impl->lc_ds_ext;
        }
        if (ds_ext != nullptr) {
            for (const auto &kv : local_lc_ds_files) {
                if (kv.second.first != invalid_resource_handle) {
                    ds_ext->close_file_handle(kv.second.first);
                }
            }
        }
        local_lc_ds_files.clear();
    });

    const bool use_lc_ds = !options.verify_payload_checksum &&
                           dx_accel_archive_use_dstorage_ext_enabled() &&
                           _impl->ensure_lc_dstorage(_device);
    const bool can_ds = !options.verify_payload_checksum &&
                        (use_lc_ds || _impl->ensure_dstorage(_device));
    luisa::vector<DsBatchEntry> ds_entries;
    luisa::vector<MemBatchEntry> mem_entries;
    ds_entries.reserve(count);

    for (size_t i = 0u; i < count; ++i) {
        const auto &item = items[i];
        LCCmdBuffer *ignored_cb = nullptr;
        BottomAccel *blas = nullptr;
        auto handle_res = check_stream_and_blas(_device, stream_handle, item.mesh_handle, ignored_cb, blas);
        if (!handle_res) {
            out_results[i] = std::move(handle_res);
            continue;
        }
        if (!options_match(blas->Option(), item.expected_desc.option)) {
            out_results[i] = accel_archive::make_archive_error(
                AccelArchiveStatus::OPTIONS_MISMATCH,
                "Target DX12 Mesh AccelOption does not match archive AccelOption.");
            continue;
        }

        if (!item.archive_bytes.empty()) {
            // Preserve zero-copy pinned caller staging path if this slice points into our pinned pool.
            DxBufferPool::Acquisition pinned_probe{};
            size_t pinned_off = 0u;
            if (_impl->pinned_cached_pool->match_caller_buffer_and_lease_gpu(
                    item.archive_bytes.data(), item.archive_bytes.size(), pinned_probe, pinned_off)) {
                _impl->pinned_cached_pool->release_gpu_by_token(pinned_probe.token);
                out_results[i] = import_mesh_archive_with_options(
                    stream_handle, item.mesh_handle, item.expected_desc, item.geometry_binding, item.archive_bytes, options);
                continue;
            }

            accel_archive::AccelArchiveEnvelopeView view{};
            uint8_t csum[16]{};
            auto env_res = accel_archive::decode_envelope_header_and_compat(
                item.archive_bytes,
                AccelArchiveBackendKind::DX,
                item.expected_desc,
                view,
                csum);
            if (!env_res) {
                out_results[i] = std::move(env_res);
                continue;
            }
            uint64_t deserialized_size = 0u;
            auto check_res = _check_compat_and_header(
                view.compat_blob, view.payload, view.payload.size(), view.meta.unpacked_as_size, deserialized_size);
            if (!check_res) {
                out_results[i] = std::move(check_res);
                continue;
            }
            if (view.payload.size() > kDxBatchSuperSlabBytes) {
                out_results[i] = import_mesh_archive_with_options(
                    stream_handle, item.mesh_handle, item.expected_desc, item.geometry_binding, item.archive_bytes, options);
                continue;
            }
            MemBatchEntry entry{};
            entry.item_index = i;
            entry.blas = blas;
            entry.triangle_count = item.expected_desc.triangle_count;
            entry.is_compacted = view.meta.is_compacted;
            entry.deserialized_size = deserialized_size;
            entry.payload = view.payload;
            std::memcpy(entry.expected_checksum, csum, 16u);
            mem_entries.push_back(std::move(entry));
            continue;
        }

        if (item.file_path.empty()) {
            out_results[i] = accel_archive::make_archive_error(
                AccelArchiveStatus::INVALID_ARGUMENT,
                "Batch import item has neither archive_bytes nor file_path.");
            continue;
        }

        if (can_ds) {
            uint64_t file_payload_offset = 0u;
            uint64_t payload_size = 0u;
            uint64_t deserialized_size = 0u;
            bool is_compacted = false;

            if (item.has_prevalidated_meta) {
                if (item.known_payload_size < sizeof(D3D12_SERIALIZED_RAYTRACING_ACCELERATION_STRUCTURE_HEADER) ||
                    item.known_unpacked_size == 0u ||
                    (item.file_size > 0u &&
                     (item.known_payload_offset < item.file_offset ||
                      item.known_payload_size > (item.file_offset + item.file_size - item.known_payload_offset)))) {
                    out_results[i] = accel_archive::make_archive_error(
                        AccelArchiveStatus::CORRUPT_HEADER,
                        "Prevalidated DX12 archive slice bounds are invalid.");
                    continue;
                }
                file_payload_offset = item.known_payload_offset;
                payload_size = item.known_payload_size;
                deserialized_size = item.known_unpacked_size;
                is_compacted = item.known_is_compacted;
            } else {
                HANDLE h = INVALID_HANDLE_VALUE;
                auto h_res = get_win32_handle(item.file_path, h);
                if (!h_res) {
                    out_results[i] = std::move(h_res);
                    continue;
                }
                uint64_t slice_size = item.file_size;
                if (slice_size == 0u) {
                    LARGE_INTEGER li{};
                    if (!GetFileSizeEx(h, &li) || li.QuadPart <= 0) {
                        out_results[i] = accel_archive::make_archive_error(
                            AccelArchiveStatus::CORRUPT_HEADER,
                            "Archive file is empty or size query failed.");
                        continue;
                    }
                    if (item.file_offset >= static_cast<uint64_t>(li.QuadPart)) {
                        out_results[i] = accel_archive::make_archive_error(
                            AccelArchiveStatus::TRUNCATED,
                            "Archive file offset exceeds file size.");
                        continue;
                    }
                    slice_size = static_cast<uint64_t>(li.QuadPart) - item.file_offset;
                }
                size_t const prefix_cap = static_cast<size_t>(std::min<uint64_t>(slice_size, 4096ull));
                luisa::vector<std::byte> prefix(prefix_cap);
                size_t const got = read_win32_range(h, item.file_offset, prefix.data(), prefix_cap);
                if (got < sizeof(accel_archive::AccelArchiveEnvelopeHeader)) {
                    out_results[i] = accel_archive::make_archive_error(
                        AccelArchiveStatus::CORRUPT_HEADER,
                        "Failed to read archive envelope header.");
                    continue;
                }
                prefix.resize(got);
                accel_archive::AccelArchiveEnvelopeHeader hdr_preview{};
                std::memcpy(&hdr_preview, prefix.data(), sizeof(hdr_preview));
                size_t const min_prefix_needed =
                    static_cast<size_t>(hdr_preview.header_size) +
                    static_cast<size_t>(hdr_preview.compat_blob_size) +
                    sizeof(D3D12_SERIALIZED_RAYTRACING_ACCELERATION_STRUCTURE_HEADER);
                if (min_prefix_needed > prefix.size() && min_prefix_needed <= slice_size && min_prefix_needed <= (1ull << 20u)) {
                    prefix.resize(min_prefix_needed);
                    size_t const extra = read_win32_range(h, item.file_offset, prefix.data(), min_prefix_needed);
                    prefix.resize(extra);
                }

                AccelArchiveMetadata meta{};
                uint64_t rel_payload_off = 0u;
                luisa::span<const std::byte> compat_blob;
                uint8_t ignored_csum[16]{};
                auto pre_res = accel_archive::decode_envelope_prefix(
                    prefix, slice_size, AccelArchiveBackendKind::DX, item.expected_desc, meta, rel_payload_off, compat_blob, ignored_csum);
                if (!pre_res) {
                    out_results[i] = std::move(pre_res);
                    continue;
                }
                if (prefix.size() < rel_payload_off + sizeof(D3D12_SERIALIZED_RAYTRACING_ACCELERATION_STRUCTURE_HEADER)) {
                    out_results[i] = accel_archive::make_archive_error(
                        AccelArchiveStatus::CORRUPT_PAYLOAD,
                        "Archive slice prefix does not cover DXR serialized header.");
                    continue;
                }
                luisa::span<const std::byte> payload_hdr_span{
                    prefix.data() + rel_payload_off,
                    prefix.size() - static_cast<size_t>(rel_payload_off)};
                auto check_res = _check_compat_and_header(
                    compat_blob, payload_hdr_span, meta.payload_size, meta.unpacked_as_size, deserialized_size);
                if (!check_res) {
                    out_results[i] = std::move(check_res);
                    continue;
                }
                file_payload_offset = item.file_offset + rel_payload_off;
                payload_size = meta.payload_size;
                is_compacted = meta.is_compacted;
            }

            if (use_lc_ds) {
                uint64_t lc_ds_handle = invalid_resource_handle;
                size_t lc_ds_size = 0u;
                if (_impl->get_or_open_lc_ds_file(
                        item.file_path,
                        options.bypass_os_file_cache,
                        cache_open_files,
                        local_lc_ds_files,
                        lc_ds_handle,
                        lc_ds_size) &&
                    payload_size > 0u &&
                    file_payload_offset <= static_cast<uint64_t>(lc_ds_size) &&
                    payload_size <= static_cast<uint64_t>(lc_ds_size) - file_payload_offset) {
                    DsBatchEntry entry{};
                    entry.item_index = i;
                    entry.blas = blas;
                    entry.triangle_count = item.expected_desc.triangle_count;
                    entry.is_compacted = is_compacted;
                    entry.deserialized_size = deserialized_size;
                    entry.file_payload_offset = file_payload_offset;
                    entry.payload_size = payload_size;
                    entry.lc_ds_file_handle = lc_ds_handle;
                    ds_entries.push_back(std::move(entry));
                    continue;
                }
            } else {
                std::shared_ptr<Microsoft::WRL::ComPtr<IDStorageFile>> ds_file;
                {
                    std::lock_guard lck{_impl->ds_mtx};
                    if (!_impl->get_or_open_ds_file_locked(item.file_path, ds_file)) {
                        ds_file.reset();
                    }
                }
                size_t const ds_reqs = (payload_size + kDxDStorageChunkBytes - 1u) / kDxDStorageChunkBytes;
                if (ds_file && ds_reqs > 0u && ds_reqs <= kDxBatchMaxDsRequests) {
                    DsBatchEntry entry{};
                    entry.item_index = i;
                    entry.blas = blas;
                    entry.triangle_count = item.expected_desc.triangle_count;
                    entry.is_compacted = is_compacted;
                    entry.deserialized_size = deserialized_size;
                    entry.file_payload_offset = file_payload_offset;
                    entry.payload_size = payload_size;
                    entry.ds_file = std::move(ds_file);
                    ds_entries.push_back(std::move(entry));
                    continue;
                }
            }
        }

        // DirectStorage unavailable or verify_payload_checksum requested for file item.
        if (item.file_size == 0u && item.file_offset == 0u) {
            out_results[i] = import_mesh_archive_file(
                stream_handle, item.mesh_handle, item.expected_desc, item.geometry_binding, item.file_path, options);
            continue;
        }
        HANDLE h = INVALID_HANDLE_VALUE;
        auto h_res = get_win32_handle(item.file_path, h);
        if (!h_res) {
            out_results[i] = std::move(h_res);
            continue;
        }
        MemBatchEntry slice_entry{};
        slice_entry.owned_slice_bytes.resize(static_cast<size_t>(item.file_size));
        if (read_win32_range(h, item.file_offset, slice_entry.owned_slice_bytes.data(), slice_entry.owned_slice_bytes.size()) !=
            slice_entry.owned_slice_bytes.size()) {
            out_results[i] = accel_archive::make_archive_error(
                AccelArchiveStatus::BACKEND_ERROR,
                "Failed to read archive slice from pack file.");
            continue;
        }
        accel_archive::AccelArchiveEnvelopeView view{};
        uint8_t csum[16]{};
        auto env_res = accel_archive::decode_envelope_header_and_compat(
            slice_entry.owned_slice_bytes, AccelArchiveBackendKind::DX, item.expected_desc, view, csum);
        if (!env_res) {
            out_results[i] = std::move(env_res);
            continue;
        }
        uint64_t deserialized_size = 0u;
        auto check_res = _check_compat_and_header(
            view.compat_blob, view.payload, view.payload.size(), view.meta.unpacked_as_size, deserialized_size);
        if (!check_res) {
            out_results[i] = std::move(check_res);
            continue;
        }
        if (view.payload.size() > kDxBatchSuperSlabBytes) {
            out_results[i] = import_mesh_archive_with_options(
                stream_handle, item.mesh_handle, item.expected_desc, item.geometry_binding, slice_entry.owned_slice_bytes, options);
            continue;
        }
        slice_entry.item_index = i;
        slice_entry.blas = blas;
        slice_entry.triangle_count = item.expected_desc.triangle_count;
        slice_entry.is_compacted = view.meta.is_compacted;
        slice_entry.deserialized_size = deserialized_size;
        slice_entry.payload = view.payload;
        std::memcpy(slice_entry.expected_checksum, csum, 16u);
        mem_entries.push_back(std::move(slice_entry));
    }

    // Dispatch batched DirectStorage 64 MiB super-slabs (sorted sequentially by file/offset).
    std::sort(ds_entries.begin(), ds_entries.end(), [use_lc_ds](const DsBatchEntry &a, const DsBatchEntry &b) noexcept {
        if (use_lc_ds) {
            if (a.lc_ds_file_handle != b.lc_ds_file_handle) {
                return a.lc_ds_file_handle < b.lc_ds_file_handle;
            }
        } else if (a.ds_file.get() != b.ds_file.get()) {
            return a.ds_file.get() < b.ds_file.get();
        }
        return a.file_payload_offset < b.file_payload_offset;
    });
    size_t ds_idx = 0u;
    while (ds_idx < ds_entries.size()) {
        size_t slab_begin = ds_idx;
        size_t slab_bytes = 0u;
        size_t slab_reqs = 0u;
        while (ds_idx < ds_entries.size()) {
            auto &e = ds_entries[ds_idx];
            size_t const aligned_off = CalcAlign(slab_bytes, 256ull);
            size_t const next_bytes = aligned_off + static_cast<size_t>(e.payload_size);
            size_t const item_reqs = use_lc_ds ?
                                         0u :
                                         static_cast<size_t>((e.payload_size + kDxDStorageChunkBytes - 1u) / kDxDStorageChunkBytes);
            if (ds_idx > slab_begin &&
                (next_bytes > kDxBatchSuperSlabBytes ||
                 (!use_lc_ds && slab_reqs + item_reqs > kDxBatchMaxDsRequests))) {
                break;
            }
            e.slab_offset = aligned_off;
            slab_bytes = next_bytes;
            slab_reqs += item_reqs;
            ++ds_idx;
        }

        DxBufferPool::Acquisition vram_acq{};
        if (!_impl->vram_staging_pool->acquire(slab_bytes, false, vram_acq)) {
            const auto err = accel_archive::make_archive_error(
                AccelArchiveStatus::BACKEND_ERROR,
                "Failed to acquire DX12 VRAM super-slab staging buffer for DirectStorage batch.");
            for (size_t k = slab_begin; k < ds_idx; ++k) {
                out_results[ds_entries[k].item_index] = err;
            }
            continue;
        }

        std::shared_ptr<ExternalBuffer> lc_ext_buf;
        if (use_lc_ds) {
            lc_ext_buf = std::make_shared<ExternalBuffer>(
                &native_dev, vram_acq.resource, D3D12_RESOURCE_STATE_COMMON);
            luisa::vector<DStorageReadDesc> descs;
            descs.reserve(ds_idx - slab_begin);
            const uint64_t dst_handle = reinterpret_cast<uint64_t>(lc_ext_buf.get());
            for (size_t k = slab_begin; k < ds_idx; ++k) {
                const auto &e = ds_entries[k];
                DStorageReadDesc desc{};
                desc.source = DStorageReadCommand::FileSource{
                    .handle = e.lc_ds_file_handle,
                    .offset_bytes = static_cast<size_t>(e.file_payload_offset),
                    .size_bytes = static_cast<size_t>(e.payload_size)};
                desc.request = DStorageReadCommand::BufferRequest{
                    .handle = dst_handle,
                    .offset_bytes = e.slab_offset,
                    .size_bytes = static_cast<size_t>(e.payload_size)};
                desc.compression = DStorageCompression::None;
                descs.push_back(std::move(desc));
            }
            CommandList ds_cmds;
            ds_cmds << luisa::make_unique<DStorageReadBatchCommand>(
                std::move(descs),
                DStorageBatchFlags::UnorderedDestinations);
            uint64_t sig_val = 0u;
            {
                std::lock_guard lck{_impl->ds_mtx};
                _device->dispatch(_impl->lc_ds_stream_handle, ds_cmds.commit().command_list());
                sig_val = ++_impl->lc_ds_fence_value;
                _device->signal_event(_impl->lc_ds_event_handle, _impl->lc_ds_stream_handle, sig_val);
            }
            _device->wait_event(_impl->lc_ds_event_handle, stream_handle, sig_val);
        } else {
            uint64_t sig_val = 0u;
            {
                std::lock_guard lck{_impl->ds_mtx};
                for (size_t k = slab_begin; k < ds_idx; ++k) {
                    const auto &e = ds_entries[k];
                    size_t consumed = 0u;
                    while (consumed < e.payload_size) {
                        size_t const chunk = std::min<size_t>(e.payload_size - consumed, kDxDStorageChunkBytes);
                        DSTORAGE_REQUEST req{};
                        req.Options.CompressionFormat = DSTORAGE_COMPRESSION_FORMAT_NONE;
                        req.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
                        req.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_BUFFER;
                        req.Source.File.Source = e.ds_file->Get();
                        req.Source.File.Offset = e.file_payload_offset + consumed;
                        req.Source.File.Size = static_cast<UINT32>(chunk);
                        req.Destination.Buffer.Resource = vram_acq.resource;
                        req.Destination.Buffer.Offset = e.slab_offset + consumed;
                        req.Destination.Buffer.Size = static_cast<UINT32>(chunk);
                        req.UncompressedSize = static_cast<UINT32>(chunk);
                        _impl->ds_queue->EnqueueRequest(&req);
                        consumed += chunk;
                    }
                }
                sig_val = ++_impl->ds_fence_value;
                _impl->ds_queue->EnqueueSignal(_impl->ds_fence.Get(), sig_val);
                _impl->ds_queue->Submit();
            }

            cmd_buf->queue.queue()->Wait(_impl->ds_fence.Get(), sig_val);
        }

        auto allocator = cmd_buf->queue.create_allocator(native_dev.max_allocator_count);
        luisa::vector<vstd::unique_ptr<DefaultBuffer>> new_accel_bufs;
        new_accel_bufs.reserve(ds_idx - slab_begin);
        for (size_t k = slab_begin; k < ds_idx; ++k) {
            new_accel_bufs.push_back(vstd::create_unique(new DefaultBuffer(
                &native_dev,
                CalcAlign(ds_entries[k].deserialized_size, 65536u),
                native_dev.default_allocator.get(),
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                false,
                "blas-accel-buffer")));
        }

        {
            auto *cmd_buffer = allocator->get_buffer();
            auto builder = cmd_buffer->build();
            auto *cmdlist = builder.get_cb()->cmd_list();
            emit_resource_barrier(
                &native_dev, builder, vram_acq.resource,
                D3D12_BARRIER_SYNC_ALL,
                D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                D3D12_BARRIER_ACCESS_COMMON,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            for (size_t k = slab_begin; k < ds_idx; ++k) {
                const auto &e = ds_entries[k];
                auto *dst_buf = new_accel_bufs[k - slab_begin].get();
                cmdlist->CopyRaytracingAccelerationStructure(
                    dst_buf->GetAddress(),
                    vram_acq.gpu_va + e.slab_offset,
                    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_DESERIALIZE);
                BottomAccel::EmitPostCopyBarrier(builder, dst_buf);
            }
            emit_resource_barrier(
                &native_dev, builder, vram_acq.resource,
                D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                D3D12_BARRIER_SYNC_ALL,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                D3D12_BARRIER_ACCESS_COMMON,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COMMON);
        }

        auto retained_files = std::make_shared<luisa::vector<std::shared_ptr<Microsoft::WRL::ComPtr<IDStorageFile>>>>();
        retained_files->reserve(ds_idx - slab_begin);
        for (size_t k = slab_begin; k < ds_idx; ++k) {
            auto &e = ds_entries[k];
            e.blas->ReplaceFromArchive(
                allocator.get(),
                std::move(new_accel_bufs[k - slab_begin]),
                e.deserialized_size,
                e.is_compacted,
                e.triangle_count);
            retained_files->push_back(std::move(e.ds_file));
        }

        allocator->execute_after_complete([
                                              vram_pool = _impl->vram_staging_pool,
                                              vram_tok = vram_acq.token,
                                              retained_files,
                                              lc_ext_buf]() noexcept {
            retained_files->clear();
            vram_pool->release_gpu_by_token(vram_tok);
        });
        cmd_buf->queue.execute(std::move(allocator), {}, {}, false);

        for (size_t k = slab_begin; k < ds_idx; ++k) {
            const auto &e = ds_entries[k];
            AccelArchiveResult res{};
            res.status = AccelArchiveStatus::OK;
            res.readiness = AccelArchiveReadiness::READY_ON_STREAM;
            res.unpacked_as_size = e.deserialized_size;
            res.serialized_payload_size = e.payload_size;
            res.is_compacted = e.is_compacted;
            res.message = "imported_dstorage_batch_on_stream";
            out_results[e.item_index] = std::move(res);
        }
    }

    // Dispatch batched in-memory / fallback-slice 64 MiB super-slabs.
    size_t mem_idx = 0u;
    while (mem_idx < mem_entries.size()) {
        size_t slab_begin = mem_idx;
        size_t slab_bytes = 0u;
        while (mem_idx < mem_entries.size()) {
            auto &e = mem_entries[mem_idx];
            size_t const aligned_off = CalcAlign(slab_bytes, 256ull);
            size_t const next_bytes = aligned_off + e.payload.size();
            if (mem_idx > slab_begin && next_bytes > kDxBatchSuperSlabBytes) {
                break;
            }
            e.slab_offset = aligned_off;
            slab_bytes = next_bytes;
            ++mem_idx;
        }

        DxBufferPool::Acquisition up_acq{};
        if (!_impl->gpu_upload_pool->acquire(slab_bytes, false, up_acq)) {
            const auto err = accel_archive::make_archive_error(
                AccelArchiveStatus::BACKEND_ERROR,
                "Failed to acquire DX12 GPU upload super-slab staging buffer.");
            for (size_t k = slab_begin; k < mem_idx; ++k) {
                out_results[mem_entries[k].item_index] = err;
            }
            continue;
        }

        luisa::vector<size_t> valid_indices;
        valid_indices.reserve(mem_idx - slab_begin);
        for (size_t k = slab_begin; k < mem_idx; ++k) {
            auto &e = mem_entries[k];
            if (!accel_archive::copy_payload_optimized(
                    up_acq.mapped_ptr + e.slab_offset,
                    e.payload,
                    options.verify_payload_checksum,
                    e.expected_checksum)) {
                out_results[e.item_index] = accel_archive::make_archive_error(
                    AccelArchiveStatus::CORRUPT_PAYLOAD,
                    "DX12 AS archive payload checksum mismatch.");
                continue;
            }
            valid_indices.push_back(k);
        }

        if (valid_indices.empty()) {
            _impl->gpu_upload_pool->release_gpu_by_token(up_acq.token);
            continue;
        }

        DxBufferPool::Acquisition vram_acq{};
        if (!up_acq.is_gpu_upload && !_impl->vram_staging_pool->acquire(slab_bytes, false, vram_acq)) {
            _impl->gpu_upload_pool->release_gpu_by_token(up_acq.token);
            const auto err = accel_archive::make_archive_error(
                AccelArchiveStatus::BACKEND_ERROR,
                "Failed to acquire DX12 VRAM staging buffer for batch.");
            for (size_t k : valid_indices) {
                out_results[mem_entries[k].item_index] = err;
            }
            continue;
        }

        auto allocator = cmd_buf->queue.create_allocator(native_dev.max_allocator_count);
        luisa::vector<vstd::unique_ptr<DefaultBuffer>> new_accel_bufs;
        new_accel_bufs.reserve(valid_indices.size());
        for (size_t k : valid_indices) {
            new_accel_bufs.push_back(vstd::create_unique(new DefaultBuffer(
                &native_dev,
                CalcAlign(mem_entries[k].deserialized_size, 65536u),
                native_dev.default_allocator.get(),
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                false,
                "blas-accel-buffer")));
        }

        {
            auto *cmd_buffer = allocator->get_buffer();
            auto builder = cmd_buffer->build();
            auto *cmdlist = builder.get_cb()->cmd_list();
            if (up_acq.is_gpu_upload) {
                for (size_t vi = 0u; vi < valid_indices.size(); ++vi) {
                    const auto &e = mem_entries[valid_indices[vi]];
                    auto *dst_buf = new_accel_bufs[vi].get();
                    cmdlist->CopyRaytracingAccelerationStructure(
                        dst_buf->GetAddress(),
                        up_acq.gpu_va + e.slab_offset,
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_DESERIALIZE);
                    BottomAccel::EmitPostCopyBarrier(builder, dst_buf);
                }
            } else {
                emit_resource_barrier(
                    &native_dev, builder, vram_acq.resource,
                    D3D12_BARRIER_SYNC_NONE,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_ACCESS_COMMON,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COPY_DEST);
                cmdlist->CopyBufferRegion(
                    vram_acq.resource, 0u,
                    up_acq.resource, 0u,
                    slab_bytes);
                emit_resource_barrier(
                    &native_dev, builder, vram_acq.resource,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                for (size_t vi = 0u; vi < valid_indices.size(); ++vi) {
                    const auto &e = mem_entries[valid_indices[vi]];
                    auto *dst_buf = new_accel_bufs[vi].get();
                    cmdlist->CopyRaytracingAccelerationStructure(
                        dst_buf->GetAddress(),
                        vram_acq.gpu_va + e.slab_offset,
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_DESERIALIZE);
                    BottomAccel::EmitPostCopyBarrier(builder, dst_buf);
                }
                emit_resource_barrier(
                    &native_dev, builder, vram_acq.resource,
                    D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_SYNC_ALL,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    D3D12_BARRIER_ACCESS_COMMON,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COMMON);
            }
        }

        for (size_t vi = 0u; vi < valid_indices.size(); ++vi) {
            const auto &e = mem_entries[valid_indices[vi]];
            e.blas->ReplaceFromArchive(
                allocator.get(),
                std::move(new_accel_bufs[vi]),
                e.deserialized_size,
                e.is_compacted,
                e.triangle_count);
        }

        allocator->execute_after_complete([
                                              up_pool = _impl->gpu_upload_pool,
                                              vram_pool = _impl->vram_staging_pool,
                                              up_tok = up_acq.token,
                                              vram_tok = vram_acq.token]() noexcept {
            up_pool->release_gpu_by_token(up_tok);
            vram_pool->release_gpu_by_token(vram_tok);
        });
        cmd_buf->queue.execute(std::move(allocator), {}, {}, false);

        for (size_t k : valid_indices) {
            const auto &e = mem_entries[k];
            AccelArchiveResult res{};
            res.status = AccelArchiveStatus::OK;
            res.readiness = AccelArchiveReadiness::READY_ON_STREAM;
            res.unpacked_as_size = e.deserialized_size;
            res.serialized_payload_size = e.payload.size();
            res.is_compacted = e.is_compacted;
            res.message = "imported_batch_on_stream";
            out_results[e.item_index] = std::move(res);
        }
    }
}

}// namespace lc::dx
