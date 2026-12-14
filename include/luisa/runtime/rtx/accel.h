#pragma once

#include <luisa/core/dll_export.h>
#include <luisa/core/spin_mutex.h>
#include <luisa/core/basic_types.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/runtime/rhi/resource.h>
#include <luisa/runtime/rhi/command.h>

namespace luisa::compute {

class Device;
class Mesh;
class Curve;
class ProceduralPrimitive;
class MotionInstance;

namespace detail {
// for DSL
class AccelExprProxy;
}// namespace detail

struct StaticAccelSizes {
    // Upper bounds in bytes for host placement. Temporary storage is reused
    // between synchronous builds. Include all device-visible driver inputs.
    uint64_t host_bytes{};          // persistent, nonlocal
    uint64_t local_bytes{};         // persistent, mandatory local
    uint64_t scratch_bytes{};       // temporary, all heaps
    uint64_t input_bytes{};         // temporary, all heaps, excluding command storage
    uint64_t temporary_local_bytes{}; // local subset of scratch + input
};

struct AccelStorageInfo {
    uint64_t host_bytes{}; // actual persistent storage charged to host
    uint64_t local_bytes{}; // includes optional local promotion
};

struct DynamicAccelSizes {
    uint64_t storage_bytes{};
    uint64_t build_scratch_bytes{};
    uint64_t update_scratch_bytes{};
};

// Accel is top-level acceleration structure(TLAS) for ray-tracing
class LUISA_RUNTIME_API Accel final : public Resource {
    friend class ManagedAccel;

public:
    using BuildRequest = AccelBuildRequest;
    using Modification = AccelBuildCommand::Modification;

private:
    luisa::unordered_map<size_t, Modification> _modifications;
    mutable luisa::spin_mutex _mtx;
    size_t _instance_count{};
    luisa::shared_ptr<detail::AccelPlacement> _placement;

private:
    friend class Device;
    friend class Mesh;
    explicit Accel(DeviceInterface *device, const AccelOption &option) noexcept;
    luisa::unique_ptr<Command> _build(Accel::BuildRequest request,
                                      bool update_instance_buffer_only) noexcept;

public:
    Accel() noexcept = default;
    ~Accel() noexcept override { _release(); }
    Accel(Accel &&) noexcept;
    Accel(Accel const &) noexcept;
    Accel &operator=(Accel &&rhs) noexcept;
    Accel &operator=(Accel const &rhs) noexcept;
    using Resource::operator bool;
    using Resource::release;

    // Preflight an immutable TLAS before selecting AccelOption::storage.
    // Zero indicates unavailable or unsupported. Keep the meshes alive at
    // fixed BLAS addresses. Instance IDs are input offsets, user IDs 24 bits.
    [[nodiscard]] static StaticAccelSizes query_static_sizes(
        const Device &device, uint32_t count) noexcept;
    [[nodiscard]] static DynamicAccelSizes query_dynamic_sizes(
        const Device &device, uint32_t count, bool aabbs,
        bool fast_trace, bool allow_update) noexcept;
    // Check after submitting build() and synchronizing, before using an
    // explicitly placed TLAS. An empty result means discard this target.
    [[nodiscard]] AccelStorageInfo storage_info() const noexcept;

    // number of instances
    [[nodiscard]] size_t size() const noexcept;

    // whether there are any stashed updates
    [[nodiscard]] bool dirty() const noexcept;

    // low-level interfaces
    void emplace_back_handle(uint64_t mesh_handle,
                             float4x4 const &transform,
                             uint8_t visibility_mask,
                             bool opaque,
                             uint user_id) noexcept;

    void set_handle(size_t index, uint64_t mesh_handle,
                    float4x4 const &transform,
                    uint8_t visibility_mask, bool opaque, uint user_id) noexcept;

    void set_prim_handle(size_t index, uint64_t prim_handle) noexcept;

    // host interfaces
    // operations is committed by update_instance() or build()
    void emplace_back(const Mesh &mesh,
                      float4x4 transform = make_float4x4(1.f),
                      uint8_t visibility_mask = 0xffu,
                      bool opaque = true,
                      uint user_id = 0) noexcept;

    void emplace_back(const Curve &curve,
                      float4x4 transform = make_float4x4(1.f),
                      uint8_t visibility_mask = 0xffu,
                      bool opaque = true,
                      uint user_id = 0) noexcept;

    void emplace_back(const ProceduralPrimitive &prim,
                      float4x4 transform = make_float4x4(1.f),
                      uint8_t visibility_mask = 0xffu,
                      uint user_id = 0) noexcept;

    void emplace_back(const MotionInstance &instance,
                      float4x4 transform = make_float4x4(1.f),
                      uint8_t visibility_mask = 0xffu,
                      bool opaque = true,
                      uint user_id = 0) noexcept;

    void set(size_t index, const Mesh &mesh,
             float4x4 transform = make_float4x4(1.f),
             uint8_t visibility_mask = 0xffu,
             bool opaque = true,
             uint user_id = 0) noexcept;

    void set(size_t index, const Curve &curve,
             float4x4 transform = make_float4x4(1.f),
             uint8_t visibility_mask = 0xffu,
             bool opaque = true,
             uint user_id = 0) noexcept;

    void set(size_t index, const ProceduralPrimitive &prim,
             float4x4 transform = make_float4x4(1.f),
             uint8_t visibility_mask = 0xffu,
             uint user_id = 0) noexcept;

    void set(size_t index, const MotionInstance &instance,
             float4x4 transform = make_float4x4(1.f),
             uint8_t visibility_mask = 0xffu,
             bool opaque = true,
             uint user_id = 0) noexcept;

    void set_mesh(size_t index, const Mesh &mesh) noexcept;
    void set_curve(size_t index, const Curve &curve) noexcept;
    void set_procedural_primitive(size_t index, const ProceduralPrimitive &prim) noexcept;
    void set_motion_instance(size_t index, const MotionInstance &instance) noexcept;

    void pop_back() noexcept;
    void set_transform_on_update(size_t index, float4x4 transform) noexcept;
    void set_visibility_on_update(size_t index, uint8_t visibility_mask) noexcept;
    void set_opaque_on_update(size_t index, bool opaque) noexcept;
    void set_instance_user_id_on_update(size_t index, uint user_id) noexcept;

    // update top-level acceleration structure's instance data without build
    [[nodiscard]] luisa::unique_ptr<Command> update_instance_buffer() noexcept;
    // update top-level acceleration structure's instance data and build
    [[nodiscard]] luisa::unique_ptr<Command> build(BuildRequest request = BuildRequest::PREFER_UPDATE) noexcept;

    // DSL interface
    [[nodiscard]] const detail::AccelExprProxy *operator->() const noexcept;

protected:
    void destroy() noexcept override;
};

}// namespace luisa::compute
