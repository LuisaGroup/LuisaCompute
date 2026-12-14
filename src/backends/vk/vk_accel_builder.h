#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <unordered_map>
#include <utility>
#include "../../runtime/rtx/accel_build_interface.h"
#include <luisa/vstl/functional.h>
#include "blas.h"
#include "device.h"
#include "stream.h"
#include "tlas.h"

namespace lc::vk {

class VkAccelBuilder final : public luisa::compute::AccelBuildInterface {
private:
    using Instance = VkAccelerationStructureInstanceKHR;
    static_assert(sizeof(Instance) == 64u && sizeof(VkTransformMatrixKHR) == 48u);
    Device *_device;
    bool _memory_budget;

    struct Geometry {
        VkAccelerationStructureGeometryKHR geometry{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        VkAccelerationStructureBuildGeometryInfoKHR info{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};

        Geometry(bool aabbs, bool fast_trace, bool allow_update) noexcept {
            info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            info.flags = fast_trace ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR :
                                      VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
            if (allow_update) { info.flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR; }
            if (aabbs) {
                info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
                info.flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
                geometry.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
                geometry.geometry.aabbs = {
                    .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR,
                    .stride = sizeof(VkAabbPositionsKHR)};
            } else {
                info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
                geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
                geometry.geometry.instances = {
                    .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
            }
            info.geometryCount = 1u;
            info.pGeometries = &geometry;
        }
    };

    // A dry run creates unbound buffers to account for the driver's actual
    // memory type mask, alignment and allocation size. No heap is allocated.
    struct Block {
        VkDevice device;
        VkBuffer buffer{};
        VkDeviceMemory memory{};
        VkDeviceSize size{};
        VkMemoryRequirements requirements{};
        uint32_t host_type{~0u};
        uint32_t local_type{~0u};
        bool coherent{};

        explicit Block(VkDevice d) noexcept : device{d} {}
        Block(const Block &) = delete;
        Block &operator=(const Block &) = delete;
        ~Block() noexcept {
            if (buffer) { vkDestroyBuffer(device, buffer, Device::alloc_callbacks()); }
            if (memory) { vkFreeMemory(device, memory, Device::alloc_callbacks()); }
        }
        bool bind(uint32_t type) noexcept {
            VkMemoryDedicatedAllocateInfo dedicated{
                .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, .buffer = buffer};
            VkMemoryAllocateFlagsInfo flags{
                .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .pNext = &dedicated,
                .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
            VkMemoryAllocateInfo allocation{
                .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &flags,
                .allocationSize = requirements.size, .memoryTypeIndex = type};
            VkDeviceMemory m{};
            if (vkAllocateMemory(device, &allocation, Device::alloc_callbacks(), &m) != VK_SUCCESS) { return false; }
            memory = m;
            return vkBindBufferMemory(device, buffer, memory, 0u) == VK_SUCCESS;
        }
        [[nodiscard]] VkDeviceAddress address() const noexcept {
            VkBufferDeviceAddressInfo desc{.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
                                           .buffer = buffer};
            return vkGetBufferDeviceAddress(device, &desc);
        }
    };

    struct Plan {
        Block input, scratch, storage;
        VkDeviceSize alignment{};
        explicit Plan(VkDevice d) noexcept : input{d}, scratch{d}, storage{d} {}
    };

    bool prepare(Plan &plan, uint32_t count, uint64_t local_cap) const noexcept {
        // Traversal can bind a companion storage buffer with one 64-byte hit record per instance.
        if (VkDeviceSize{count} * sizeof(Instance) > _device->properties().limits.maxStorageBufferRange) { return false; }
        if (!_memory_budget || _device->properties().deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
            !_device->enable_device_address() || !vkGetBufferDeviceAddress ||
            !vkCmdBuildAccelerationStructuresKHR || !vkCreateAccelerationStructureKHR) { return false; }
        auto bytes = build_sizes(count, Geometry{false, true, false});
        auto alignment = _device->acceleration_structure_properties().minAccelerationStructureScratchOffsetAlignment;
        if (!bytes.storage_bytes || !alignment || !bytes.build_scratch_bytes ||
            bytes.build_scratch_bytes > UINT64_MAX - (alignment - 1u)) { return false; }
        plan.alignment = alignment;
        VkPhysicalDeviceMaintenance4Properties m4{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES};
        VkPhysicalDeviceMaintenance3Properties m3{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES,
            .pNext = _device->properties().apiVersion >= VK_API_VERSION_1_3 ? &m4 : nullptr};
        VkPhysicalDeviceProperties2 properties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                                .pNext = &m3};
        vkGetPhysicalDeviceProperties2(_device->physical_device(), &properties);
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 mem{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, .pNext = &budget};
        vkGetPhysicalDeviceMemoryProperties2(_device->physical_device(), &mem);
        const auto &props = mem.memoryProperties;
        std::array<VkDeviceSize, VK_MAX_MEMORY_HEAPS> available{};
        for (uint32_t h = 0; h < props.memoryHeapCount; ++h) {
            const auto &heap = props.memoryHeaps[h];
            auto limit = std::min(heap.size, budget.heapBudget[h]);
            auto free = limit - std::min(limit, budget.heapUsage[h]);
            if (!(heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) {
                free -= std::min({free, heap.size / 20u, VkDeviceSize{512} << 20u});
            }
            available[h] = free;
        }
        auto reserve = [&](Block &block, VkDeviceSize size, VkBufferUsageFlags usage, bool mapped) noexcept {
            if (!size || size > m3.maxMemoryAllocationSize || (m4.maxBufferSize && size > m4.maxBufferSize)) {
                return false;
            }
            VkBufferCreateInfo desc{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
                                    .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                    .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
            if (&block == &plan.storage) { _device->allocator().apply_queue_sharing(desc); }
            VkBuffer buffer{};
            if (vkCreateBuffer(block.device, &desc, Device::alloc_callbacks(), &buffer) != VK_SUCCESS) { return false; }
            block.buffer = buffer;
            block.size = size;
            auto &req = block.requirements;
            vkGetBufferMemoryRequirements(block.device, buffer, &req);
            if (!req.size || req.size > m3.maxMemoryAllocationSize) { return false; }
            for (uint32_t i = 0u; i < props.memoryTypeCount; ++i) {
                if (!(req.memoryTypeBits & (1u << i))) { continue; }
                const auto &type = props.memoryTypes[i];
                const auto flags = type.propertyFlags;
                const auto h = type.heapIndex;
                if (flags & (VK_MEMORY_PROPERTY_PROTECTED_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT |
                             VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD)) {
                    continue;
                }
                if (props.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                    if (&block == &plan.storage && (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                        req.size <= local_cap && req.size <= available[h] / 4u &&
                        (block.local_type == ~0u || !(flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))) {
                        block.local_type = i;
                    }
                } else if (!(flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && req.size <= available[h] &&
                           (!mapped || (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))) {
                    if (block.host_type == ~0u || (mapped && (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))) {
                        block.host_type = i;
                        block.coherent = (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0u;
                    }
                }
            }
            if (block.host_type == ~0u) { return false; }
            available[props.memoryTypes[block.host_type].heapIndex] -= req.size;
            return true;
        };
        return reserve(plan.input, VkDeviceSize{count} * sizeof(Instance),
                       VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, true) &&
               reserve(plan.scratch, bytes.build_scratch_bytes + alignment - 1u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false) &&
               reserve(plan.storage, bytes.storage_bytes, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, false);
    }

    bool populate(const Block &input, std::span<const Accel::Modification> instances) const noexcept {
        void *mapped{};
        if (vkMapMemory(input.device, input.memory, 0u, VK_WHOLE_SIZE, 0u, &mapped) != VK_SUCCESS) { return false; }
        auto unmap = vstd::scope_exit([&] { vkUnmapMemory(input.device, input.memory); });
        std::unordered_map<uint64_t, VkDeviceAddress> addresses;
        auto dst = static_cast<std::byte *>(mapped);
        for (const auto &row : instances) {
            if (!row.primitive || row.primitive == invalid_resource_handle ||
                row.user_id > 0xffffffu || row.vis_mask > 0xffu) { return false; }
            auto [it, first] = addresses.try_emplace(row.primitive);
            if (first) {
                auto *prim = reinterpret_cast<PrimitiveBase *>(row.primitive);
                if (prim->device() != _device || prim->prim_tag() != PrimitiveBase::PrimTag::BLAS) { return false; }
                auto *mesh = static_cast<Blas *>(prim);
                if (!mesh->accel() || !mesh->is_triangle_geometry() || mesh->has_motion() ||
                    mesh->opacity_micromap()) { return false; }
                it->second = mesh->get_accel_device_address();
                if (!it->second) { return false; }
            }
            Instance instance{};
            std::memcpy(&instance.transform, row.affine, sizeof(instance.transform));
            instance.instanceCustomIndex = row.user_id;
            instance.mask = row.vis_mask;
            instance.flags = (row.flags & Accel::Modification::flag_opaque_on) ?
                                 VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR :
                                 VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR;
            instance.accelerationStructureReference = it->second;
            std::memcpy(dst, &instance, sizeof(instance));
            dst += sizeof(instance);
        }
        if (!input.coherent) {
            VkMappedMemoryRange range{.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
                                      .memory = input.memory, .size = VK_WHOLE_SIZE};
            if (vkFlushMappedMemoryRanges(input.device, 1u, &range) != VK_SUCCESS) { return false; }
        }
        return true;
    }

    [[nodiscard]] DynamicAccelSizes build_sizes(uint32_t count, const Geometry &g) const noexcept {
        const auto &limits = _device->acceleration_structure_properties();
        const auto aabbs = g.geometry.geometryType == VK_GEOMETRY_TYPE_AABBS_KHR;
        if (!count || !_device->enable_raytracing() || _device->use_fallback_rtx() ||
            !vkGetAccelerationStructureBuildSizesKHR ||
            count > (aabbs ? limits.maxPrimitiveCount : limits.maxInstanceCount)) { return {}; }
        VkAccelerationStructureBuildSizesInfoKHR bytes{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        vkGetAccelerationStructureBuildSizesKHR(_device->logic_device(),
            VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &g.info, &count, &bytes);
        return {bytes.accelerationStructureSize, bytes.buildScratchSize, bytes.updateScratchSize};
    }

public:
    VkAccelBuilder(Device *device, bool memory_budget) noexcept
        : _device{device}, _memory_budget{memory_budget} {}

    [[nodiscard]] PrimitiveStorageInfo query_primitive_storage(uint64_t handle) noexcept override {
        if (_device->use_fallback_rtx() || !handle || handle == invalid_resource_handle) { return {}; }
        auto *blas = reinterpret_cast<const Blas *>(handle);
        if (blas->device() != _device || !blas->accel_buffer()) { return {}; }
        return {blas->last_primitive_count(), blas->accel_buffer()->byte_size(), blas->is_compacted()};
    }
    [[nodiscard]] DynamicAccelSizes query_dynamic_sizes(
        uint32_t count, bool aabbs, bool fast_trace, bool allow_update) noexcept override {
        Geometry g{aabbs, fast_trace, allow_update};
        // Match Tlas::pre_build for conventional dynamic traversal.
        if (!aabbs) { g.geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR; }
        return build_sizes(count, g);
    }
    [[nodiscard]] StaticAccelSizes query_sizes(uint32_t count) noexcept override {
        Plan plan{_device->logic_device()};
        if (!prepare(plan, count, 0u)) { return {}; }
        return {.host_bytes = plan.storage.requirements.size,
                .scratch_bytes = plan.scratch.requirements.size,
                .input_bytes = plan.input.requirements.size};
    }

    [[nodiscard]] StaticAccelBuild build(
        uint64_t stream, uint64_t accel, std::span<const Accel::Modification> instances,
        uint64_t local_cap) noexcept override {
        if (!accel || accel == invalid_resource_handle || instances.empty() ||
            instances.size() > UINT32_MAX || _device->use_fallback_rtx()) { return {}; }
        auto *queue = _device->find_stream(stream);
        if (!queue || queue->stream_tag() == StreamTag::COPY) { return {}; }
        auto *target = reinterpret_cast<Tlas *>(accel);
        if (target->device() != _device || target->_accel || target->_accel_buffer ||
            target->_instance_buffer || target->_last_instance_count) { return {}; }
        auto count = static_cast<uint32_t>(instances.size());
        for (;;) {
            Plan plan{_device->logic_device()};
            if (!prepare(plan, count, local_cap)) { return {}; }
            auto &storage = plan.storage;
            const bool local = storage.local_type != ~0u;
            VkAccelerationStructureCreateInfoKHR desc{
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
                .buffer = storage.buffer, .size = storage.size,
                .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR};
            if (!plan.input.bind(plan.input.host_type) || !plan.scratch.bind(plan.scratch.host_type) ||
                !populate(plan.input, instances)) { return {}; }
            auto input = plan.input.address();
            auto scratch = plan.scratch.address();
            if (!input || (input & 15u) || !scratch) { return {}; }
            scratch += (plan.alignment - scratch % plan.alignment) % plan.alignment;
            VkAccelerationStructureKHR native{};
            if (!storage.bind(local ? storage.local_type : storage.host_type) ||
                vkCreateAccelerationStructureKHR(storage.device, &desc, Device::alloc_callbacks(), &native) != VK_SUCCESS) {
                if (!local) { return {}; }
                // Retry with fresh, unbound resources on the preflighted host heap.
                local_cap = 0u;
                continue;
            }
            Geometry g{false, true, false};
            g.geometry.geometry.instances.data.deviceAddress = input;
            g.info.dstAccelerationStructure = native;
            g.info.scratchData.deviceAddress = scratch;
            queue->execute_immediate([&](CommandBuffer &cb) {
                // Cover host writes and prior BLAS builds/imports. The transient
                // buffers are private to this command and die after its fence.
                auto cmd = cb.cmdbuffer();
                constexpr auto stage = VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
                constexpr auto read = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
                constexpr auto write = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
                VkMemoryBarrier barrier{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | write,
                    .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | read | write};
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | stage,
                                     stage, 0u, 1u, &barrier, 0u, nullptr, 0u, nullptr);
                VkAccelerationStructureBuildRangeInfoKHR range{count, 0u, 0u, 0u};
                const auto *ranges = &range;
                vkCmdBuildAccelerationStructuresKHR(cmd, 1u, &g.info, &ranges);
                barrier.srcAccessMask = write;
                barrier.dstAccessMask = read | VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(cmd, stage, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     0u, 1u, &barrier, 0u, nullptr, 0u, nullptr);
            }, true);
            // Transfer both native objects to the normal Tlas lifetime. Its
            // traversal descriptor and hazard tracking use the actual storage.
            target->_accel_buffer = vstd::make_unique<DefaultBuffer>(
                _device, std::exchange(storage.buffer, VK_NULL_HANDLE),
                std::exchange(storage.memory, VK_NULL_HANDLE), storage.size, true);
            target->_accel = native;
            target->_last_instance_count = count;
            const auto charge = storage.requirements.size;
            return {local ? 0u : charge, local ? charge : 0u};
        }
    }
};

}// namespace lc::vk
