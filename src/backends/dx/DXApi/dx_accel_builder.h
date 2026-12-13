#pragma once

#include <cstring>
#include <DXApi/LCDevice.h>
#include <DXApi/LCCmdBuffer.h>
#include <Resource/BottomAccel.h>
#include <Resource/TopAccel.h>
#include "../../../runtime/rtx/accel_build_interface.h"
#include <luisa/runtime/rtx/aabb.h>

namespace lc::dx {

// A traversal-only DXR TLAS references the caller's immutable BLAS addresses.
// A single synchronous build consumes the upload buffer. No per-instance
// bindings, address-refresh lists or full-size instance buffer survive it.
class DxAccelBuilder final : public luisa::compute::AccelBuildInterface {
private:
    using Inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS;
    using Instance = D3D12_RAYTRACING_INSTANCE_DESC;
    using NativeBuffer = Microsoft::WRL::ComPtr<ID3D12Resource>;
    static constexpr uint64_t alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    static constexpr auto as_state = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
    LCDevice *_owner;
    bool _supported{};

    [[nodiscard]] static uint64_t aligned(uint64_t size) noexcept {
        return (size + alignment - 1u) & ~(alignment - 1u);
    }

    [[nodiscard]] static Inputs tlas_inputs(uint32_t count, bool fast_trace) noexcept {
        Inputs inputs{};
        inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
        inputs.Flags = fast_trace ? D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE :
                                   D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD;
        inputs.NumDescs = count;
        inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        return inputs;
    }

    // A custom, GPU-only L0 heap permits UAV writes, unlike an upload heap.
    // Use the same resource flags and initial AS state as DefaultBuffer.
    [[nodiscard]] NativeBuffer allocate(uint64_t size, D3D12_HEAP_TYPE type,
                                        D3D12_RESOURCE_STATES state) const noexcept {
        auto &native = _owner->native_device;
        CD3DX12_HEAP_PROPERTIES props{type};
        if (type == D3D12_HEAP_TYPE_CUSTOM) {
            props.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE;
            props.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
        }
        auto flags = type == D3D12_HEAP_TYPE_UPLOAD ?
                         D3D12_RESOURCE_FLAG_NONE : D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        if (state == as_state && native.feature_check.enhanced_barriers_supported()) {
            flags |= D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE;
        }
        auto desc = CD3DX12_RESOURCE_DESC::Buffer(size, flags);
        NativeBuffer result;
        auto hr = native.device->CreateCommittedResource(
            &props, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, IID_PPV_ARGS(result.GetAddressOf()));
        if (FAILED(hr) || !result || !result->GetGPUVirtualAddress()) {
            LUISA_WARNING("DX static TLAS allocation failed: heap={}, bytes={}, state={}, HRESULT={:#x}.",
                          static_cast<uint32_t>(type), size, static_cast<uint32_t>(state), static_cast<uint32_t>(hr));
            return {};
        }
        if (type == D3D12_HEAP_TYPE_CUSTOM) {
            D3D12_HEAP_PROPERTIES actual{};
            if (FAILED(result->GetHeapProperties(&actual, nullptr)) ||
                actual.MemoryPoolPreference != D3D12_MEMORY_POOL_L0) { return {}; }
        }
        return result;
    }

    [[nodiscard]] bool supported() const noexcept {
        auto *device = _owner->native_device.device.Get();
        if (_owner->use_fallback_rtx() || !_owner->hardware_raytracing_available() ||
            device->GetNodeCount() != 1u) { return false; }
        D3D12_FEATURE_DATA_ARCHITECTURE arch{};
        if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE, &arch, sizeof(arch))) ||
            arch.UMA) { return false; }
        // Probe both resource classes on this driver before advertising them.
        return allocate(alignment, D3D12_HEAP_TYPE_CUSTOM, as_state) &&
               allocate(alignment, D3D12_HEAP_TYPE_CUSTOM, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    [[nodiscard]] bool upload(ID3D12Resource *input,
                              std::span<const Accel::Modification> instances) const noexcept {
        D3D12_RANGE no_read{};
        void *data{};
        if (FAILED(input->Map(0, &no_read, &data))) { return false; }
        auto dst = static_cast<std::byte *>(data);
        size_t written = 0;
        for (auto &&src : instances) {
            if (!src.primitive || src.primitive == invalid_resource_handle ||
                src.vis_mask > 0xffu || src.user_id > 0xffffffu) { break; }
            auto *resource = reinterpret_cast<Resource *>(src.primitive);
            if (resource->GetDevice() != &_owner->native_device ||
                resource->get_tag() != Resource::Tag::Mesh) { break; }
            auto *mesh = static_cast<BottomAccel *>(resource);
            if (!mesh->IsBuilt() || !mesh->IsTriangleMesh() || !mesh->HasAccelBuffer()) { break; }
            // Construct the packed fields in cached memory. Reading the
            // write-combined upload mapping to modify bitfields is expensive.
            Instance desc{};
            std::memcpy(desc.Transform, src.affine, sizeof(desc.Transform));
            desc.InstanceID = src.user_id;
            desc.InstanceMask = src.vis_mask;
            desc.Flags = (src.flags & Accel::Modification::flag_opaque_on) ?
                             D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE :
                             D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_NON_OPAQUE;
            desc.AccelerationStructure = mesh->GetAccelBuffer()->GetAddress();
            if (!desc.AccelerationStructure) { break; }
            std::memcpy(dst + written, &desc, sizeof(desc));
            written += sizeof(desc);
        }
        D3D12_RANGE range{0u, written};
        input->Unmap(0, &range);
        return written == instances.size() * sizeof(Instance);
    }

public:
    explicit DxAccelBuilder(LCDevice *device) noexcept : _owner{device}, _supported{supported()} {}

    [[nodiscard]] DynamicAccelSizes query_dynamic_sizes(
        uint32_t count, bool aabbs, bool fast_trace, bool allow_update) noexcept override {
        if (!_supported || !count ||
            count > (aabbs ? D3D12_RAYTRACING_MAX_PRIMITIVES_PER_BOTTOM_LEVEL_ACCELERATION_STRUCTURE :
                             D3D12_RAYTRACING_MAX_INSTANCES_PER_TOP_LEVEL_ACCELERATION_STRUCTURE)) { return {}; }
        auto inputs = tlas_inputs(count, fast_trace);
        D3D12_RAYTRACING_GEOMETRY_DESC geometry{};
        if (aabbs) {
            geometry.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS;
            geometry.AABBs.AABBCount = count;
            geometry.AABBs.AABBs.StrideInBytes = sizeof(luisa::compute::AABB);
            inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
            inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION;
            inputs.NumDescs = 1u;
            inputs.pGeometryDescs = &geometry;
        }
        if (allow_update) { inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE; }
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info{};
        _owner->native_device.device->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &info);
        return {aligned(info.ResultDataMaxSizeInBytes), info.ScratchDataSizeInBytes,
                info.UpdateScratchDataSizeInBytes};
    }

    [[nodiscard]] StaticAccelSizes query_sizes(uint32_t count) noexcept override {
        auto sizes = query_dynamic_sizes(count, false, true, false);
        if (!sizes.storage_bytes) { return {}; }
        // The DX shader ABI always pairs the TLAS with an instance SRV. A
        // traversal-only shader never reads it, but the binding must exist.
        return {.host_bytes = sizes.storage_bytes,
                .local_bytes = alignment,
                .scratch_bytes = aligned(sizes.build_scratch_bytes),
                .input_bytes = aligned(sizeof(Instance) * uint64_t{count}),
                .temporary_local_bytes = 0u};
    }

    [[nodiscard]] StaticAccelBuild build(
        uint64_t stream, uint64_t accel, std::span<const Accel::Modification> instances,
        uint64_t local_cap) noexcept override {
        if (!_supported || !stream || stream == invalid_resource_handle ||
            !accel || accel == invalid_resource_handle || instances.empty() ||
            instances.size() > D3D12_RAYTRACING_MAX_INSTANCES_PER_TOP_LEVEL_ACCELERATION_STRUCTURE) { return {}; }
        auto &native = _owner->native_device;
        auto *q = reinterpret_cast<Resource *>(stream);
        auto *a = reinterpret_cast<Resource *>(accel);
        if (q->GetDevice() != &native || q->get_tag() != Resource::Tag::CommandQueue ||
            static_cast<CmdQueueBase *>(q)->tag() != CmdQueueTag::MainCmd ||
            a->GetDevice() != &native || a->get_tag() != Resource::Tag::Accel) { return {}; }
        auto &queue = static_cast<LCCmdBuffer *>(q)->queue;
        auto *target = static_cast<TopAccel *>(a);
        if ((queue.Type() != D3D12_COMMAND_LIST_TYPE_DIRECT && queue.Type() != D3D12_COMMAND_LIST_TYPE_COMPUTE) ||
            target->Length() || target->GetAccelBuffer() || target->GetInstBuffer()) { return {}; }
        auto count = static_cast<uint32_t>(instances.size());
        auto sizes = query_sizes(count);
        if (!sizes.host_bytes) { return {}; }
        NativeBuffer storage;
        if (local_cap >= sizes.host_bytes) {
            storage = allocate(sizes.host_bytes, D3D12_HEAP_TYPE_DEFAULT, as_state);
        }
        bool local = storage.Get() != nullptr;
        if (!local) { storage = allocate(sizes.host_bytes, D3D12_HEAP_TYPE_CUSTOM, as_state); }
        if (!storage) { return {}; }
        auto binding = allocate(sizes.local_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
        if (!binding) { return {}; }
        auto input = allocate(sizes.input_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        if (!input || !upload(input.Get(), instances)) { return {}; }
        NativeBuffer scratch;
        if (sizes.scratch_bytes) {
            scratch = allocate(sizes.scratch_bytes, D3D12_HEAP_TYPE_CUSTOM, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            if (!scratch) { return {}; }
        }

        auto result = vstd::create_unique(new DefaultBuffer(&native, sizes.host_bytes, storage.Get(), as_state));
        auto placeholder = vstd::create_unique(new DefaultBuffer(&native, sizes.local_bytes, binding.Get()));
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC build{};
        build.Inputs = tlas_inputs(count, true);
        build.Inputs.InstanceDescs = input->GetGPUVirtualAddress();
        build.DestAccelerationStructureData = result->GetAddress();
        build.ScratchAccelerationStructureData = scratch ? scratch->GetGPUVirtualAddress() : 0u;
        auto allocator = queue.create_allocator(0);
        {
            auto builder = allocator->get_buffer()->build();
            builder.get_cb()->cmd_list()->BuildRaytracingAccelerationStructure(&build, 0u, nullptr);
            EmitBuildToReadBarrier(builder, result.get());
        }
        // The fence covers every transient and precedes publication to the
        // existing TopAccel. Allocation failures leave the caller's TLAS fresh.
        auto fence = queue.execute(std::move(allocator), {}, {}, false);
        queue.complete(fence);
        if (FAILED(native.device->GetDeviceRemovedReason())) { return {}; }
        target->accelBuffer = std::move(result);
        target->instBuffer = std::move(placeholder);
        target->topLevelBuildDesc.Inputs = tlas_inputs(count, true);
        target->traversalOnly = true;
        return {local ? 0u : sizes.host_bytes, sizes.local_bytes + (local ? sizes.host_bytes : 0u)};
    }
};

}// namespace lc::dx
