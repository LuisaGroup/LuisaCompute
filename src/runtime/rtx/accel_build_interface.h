#pragma once

#include <atomic>
#include <span>
#include <luisa/runtime/rhi/device_interface.h>
#include <luisa/runtime/rtx/accel.h>
#include <luisa/runtime/rtx/procedural_primitive.h>

namespace luisa::compute {

namespace detail {
struct AccelPlacement {
    // Accel copies stage independent edits but refer to one native target.
    struct Result {
        AccelStorageInfo info{};
        std::atomic_bool submitted{false};
    };
    luisa::shared_ptr<Result> result{luisa::make_shared<Result>()};
    AccelOption::Storage storage;
    DeviceInterface *owner{};
    luisa::vector<Accel::Modification> instances;
};
}// namespace detail

using StaticAccelBuild = AccelStorageInfo;

// Private plugin dispatch for optional Accel build modes. Older backends
// return nullptr for this key. No change to the DeviceInterface vtable.
class AccelBuildInterface : public DeviceExtension {
protected:
    ~AccelBuildInterface() noexcept = default;

public:
    static constexpr luisa::string_view name = "luisa.accel.build.v2";
    // Return {} when the device or count cannot support nonlocal storage.
    [[nodiscard]] virtual StaticAccelSizes query_sizes(uint32_t count) noexcept = 0;

    [[nodiscard]] virtual PrimitiveStorageInfo query_primitive_storage(uint64_t) noexcept { return {}; }

    // Optional sizes for comparison against an existing dynamic allocation.
    // AABBs describe a compactable procedural BLAS, otherwise query a TLAS.
    // An unknown result must not be used as a zero-cost allocation.
    [[nodiscard]] virtual DynamicAccelSizes query_dynamic_sizes(
        uint32_t count, bool aabbs, bool fast_trace, bool allow_update) noexcept { return {}; }

    // Build into a fresh, unbuilt accel owned by the caller. The backend owns
    // its allocations until destroy_accel. Caller synchronizes before entry.
    // Return only after completion. Handles are Luisa handles on this device.
    // local_cap is an optional allowance for additional local storage above
    // query_sizes().local_bytes, zero requests host placement. On failure
    // return {} and leave the destination safe to destroy. A successful
    // target supports ray queries only, never updates or instance-buffer I/O.
    [[nodiscard]] virtual StaticAccelBuild build(
        uint64_t stream, uint64_t accel, std::span<const Accel::Modification> instances,
        uint64_t local_cap) noexcept = 0;
};

}// namespace luisa::compute
