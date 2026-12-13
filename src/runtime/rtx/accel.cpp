#include <luisa/core/stl/algorithm.h>
#include <luisa/ast/function_builder.h>
#include <luisa/runtime/shader.h>
#include <luisa/core/logging.h>
#include <luisa/runtime/rtx/mesh.h>
#include <luisa/runtime/rtx/curve.h>
#include <luisa/runtime/rtx/procedural_primitive.h>
#include <luisa/runtime/rtx/motion_instance.h>
#include <luisa/runtime/rtx/accel.h>
#include <luisa/runtime/device.h>
#include "accel_build_interface.h"

namespace luisa::compute {

namespace detail {

void ShaderInvokeBase::encode(ShaderDispatchCmdEncoder &encoder, const Accel &accel) noexcept {
    accel._check_is_valid();
#ifndef NDEBUG
    if (accel.dirty()) [[unlikely]] {
        LUISA_WARNING("Dispatching shader with a dirty accel.");
    }
#endif
    encoder.encode_accel(accel.handle());
}

static Accel::Modification &edit_instance(
    const luisa::shared_ptr<AccelPlacement> &placement,
    luisa::unordered_map<size_t, Accel::Modification> &edits, size_t index) noexcept {
    if (placement) {
        LUISA_ASSERT(index < placement->instances.size(), "Cannot update a built immutable TLAS.");
        return placement->instances[index];
    }
    return edits.try_emplace(index, Accel::Modification{static_cast<uint>(index)}).first->second;
}

}// namespace detail

Accel Device::create_accel(const AccelOption &option) noexcept {
    return _create<Accel>(option);
}

Accel::Accel(DeviceInterface *device, const AccelOption &option) noexcept
    : Resource{device, Resource::Tag::ACCEL, [&] {
                   auto info = device->create_accel(option);
#ifdef LUISA_ENABLE_SAFE_MODE
                   if (!info.valid()) {
                       LUISA_ERROR("Failed to create acceleration structure.");
                   }
#endif
                   return info;
               }()} {
    if (option.storage != AccelOption::Storage::DEFAULT) {
        LUISA_ASSERT(!option.allow_update && !option.motion && !option.allow_compaction,
                     "Explicit TLAS placement requires fixed, non-compacted geometry.");
        _placement = luisa::make_shared<detail::AccelPlacement>();
        _placement->storage = option.storage;
        _placement->owner = device;
    }
}

Accel::Accel(Accel &&rhs) noexcept
    : Resource{std::move(rhs)},
      _modifications{std::move(rhs._modifications)},
      _instance_count{rhs._instance_count},
      _placement{std::move(rhs._placement)} {
    rhs._instance_count = 0;
}

Accel::Accel(Accel const &rhs) noexcept
    : Resource{rhs},
      _modifications{rhs._modifications},
      _instance_count{rhs._instance_count},
      _placement{rhs._placement ? luisa::make_shared<detail::AccelPlacement>(*rhs._placement) : nullptr} {}

Accel &Accel::operator=(Accel &&rhs) noexcept {
    if (this != &rhs) [[likely]] {
        Resource::operator=(std::move(rhs));
        _modifications = std::move(rhs._modifications);
        _instance_count = rhs._instance_count;
        _placement = std::move(rhs._placement);
        rhs._instance_count = 0;
    }
    return *this;
}

Accel &Accel::operator=(Accel const &rhs) noexcept {
    if (this != &rhs) [[likely]] {
        Resource::operator=(rhs);
        _modifications = rhs._modifications;
        _instance_count = rhs._instance_count;
        _placement = rhs._placement ? luisa::make_shared<detail::AccelPlacement>(*rhs._placement) : nullptr;
    }
    return *this;
}

StaticAccelSizes Accel::query_static_sizes(const Device &device, uint32_t count) noexcept {
    if (count && count < (1u << 24u)) {
        if (auto *builder = device.extension<AccelBuildInterface>()) {
            return builder->query_sizes(count);
        }
    }
    return {};
}

DynamicAccelSizes Accel::query_dynamic_sizes(
    const Device &device, uint32_t count, bool aabbs,
    bool fast_trace, bool allow_update) noexcept {
    if (count) {
        if (auto *builder = device.extension<AccelBuildInterface>()) {
            return builder->query_dynamic_sizes(count, aabbs, fast_trace, allow_update);
        }
    }
    return {};
}

AccelStorageInfo Accel::storage_info() const noexcept {
    _check_is_valid();
    return _placement ? _placement->result->info : AccelStorageInfo{};
}

size_t Accel::size() const noexcept {
    _check_is_valid();
    std::lock_guard lock{_mtx};
    return _instance_count;
}

bool Accel::dirty() const noexcept {
    _check_is_valid();
    std::lock_guard lck{_mtx};
    return _placement ? !_placement->instances.empty() : !_modifications.empty();
}

void Accel::destroy() noexcept {
    if (*this) {
        auto pending = _placement ? _placement->instances.size() : _modifications.size();
        if (pending) {
            LUISA_WARNING_WITH_LOCATION(
                "Accel #{} destroyed with {} uncommitted modifications. "
                "Did you forget to call build()?",
                this->handle(), pending);
        }
        device()->destroy_accel(handle());
    }
}

luisa::unique_ptr<Command> Accel::_build(Accel::BuildRequest request,
                                         bool update_instance_buffer_only) noexcept {
    _check_is_valid();
    std::lock_guard lock{_mtx};
    if (_instance_count == 0) { LUISA_ERROR_WITH_LOCATION(
        "Building acceleration structure without instances."); }
    // collect modifications
    luisa::vector<Accel::Modification> modifications;
    if (_placement) {
        // A complete build has dense, ordered indices. Move its command data
        // directly instead of staging millions of entries in a sparse map.
        auto submitted = _placement->result->submitted.exchange(true);
        LUISA_ASSERT(!update_instance_buffer_only && _instance_count == _placement->instances.size() &&
                         !submitted,
                     "An explicitly placed TLAS requires one complete build.");
        modifications.swap(_placement->instances);
    } else {
        luisa::enlarge_by(modifications, _modifications.size());
        luisa::transform(_modifications.cbegin(), _modifications.cend(), modifications.begin(),
                         [](auto &&pair) noexcept -> auto && { return pair.second; });
        _modifications.clear();
    }
    return luisa::make_unique<AccelBuildCommand>(handle(), static_cast<uint>(_instance_count),
                                                 request, std::move(modifications),
                                                 update_instance_buffer_only, _placement);
}

void Accel::emplace_back_handle(uint64_t mesh, float4x4 const &transform, uint8_t visibility_mask, bool opaque, uint user_id) noexcept {
    _check_is_valid();
    std::lock_guard lock{_mtx};
    auto index = static_cast<uint>(_instance_count);
    Modification modification{index};
    modification.set_primitive(mesh);
    modification.set_transform(transform);
    modification.set_visibility(visibility_mask);
    modification.set_opaque(opaque);
    modification.set_user_id(user_id);
    if (_placement) {
        LUISA_ASSERT(_instance_count == _placement->instances.size(), "Cannot append to a built immutable TLAS.");
        _placement->instances.emplace_back(modification);
    } else {
        _modifications[index] = modification;
    }
    _instance_count += 1;
}

void Accel::pop_back() noexcept {
    _check_is_valid();
    std::lock_guard lock{_mtx};
    if (_instance_count > 0) {
        _instance_count -= 1;
        if (_placement) {
            LUISA_ASSERT(!_placement->instances.empty(), "Cannot shrink a built immutable TLAS.");
            _placement->instances.pop_back();
        } else {
            _modifications.erase(_instance_count);
        }
    } else {
        LUISA_WARNING_WITH_LOCATION(
            "Ignoring pop-back operation on empty accel.");
    }
}

void Accel::set_handle(size_t index, uint64_t mesh, float4x4 const &transform, uint8_t visibility_mask, bool opaque, uint user_id) noexcept {
    _check_is_valid();
    std::lock_guard lock{_mtx};
    if (index >= _instance_count) [[unlikely]] {
        LUISA_WARNING_WITH_LOCATION(
            "Invalid index {} in accel #{}.",
            index, handle());
    } else {
        Modification modification{static_cast<uint>(index)};
        modification.set_transform(transform);
        modification.set_visibility(visibility_mask);
        modification.set_opaque(opaque);
        modification.set_primitive(mesh);
        modification.set_user_id(user_id);
        detail::edit_instance(_placement, _modifications, index) = modification;
    }
}

void Accel::set_prim_handle(size_t index, uint64_t prim_handle) noexcept {
    _check_is_valid();
    std::lock_guard lock{_mtx};
    if (index >= _instance_count) [[unlikely]] {
        LUISA_WARNING_WITH_LOCATION(
            "Invalid index {} in accel #{}.",
            index, handle());
    } else {
        detail::edit_instance(_placement, _modifications, index).set_primitive(prim_handle);
    }
}

void Accel::emplace_back(const Mesh &mesh, float4x4 transform, uint8_t visibility_mask, bool opaque, uint user_id) noexcept {
    // A mesh with a hardware opacity micromap decides its own opacity per micro
    // triangle, and the instance-level FORCE_OPAQUE bit overrides both the geometry
    // flag *and* the micromap ("OpaqueKHR overrides all non-opaque geometries to
    // behave as if they are opaque"). Forcing such a mesh opaque would therefore
    // silently nullify the cut-out, so it is never requested for one.
    emplace_back_handle(mesh.handle(), transform, visibility_mask,
                        opaque && !mesh.has_cutout_mask(), user_id);
}

void Accel::emplace_back(const Curve &curve, float4x4 transform, uint8_t visibility_mask, bool opaque, uint user_id) noexcept {
    emplace_back_handle(curve.handle(), transform, visibility_mask, opaque, user_id);
}

void Accel::emplace_back(const ProceduralPrimitive &prim, float4x4 transform, uint8_t visibility_mask, uint user_id) noexcept {
    emplace_back_handle(prim.handle(), transform, visibility_mask,
                        false /* procedural geometry is always non-opaque */, user_id);
}

void Accel::emplace_back(const MotionInstance &instance, float4x4 transform, uint8_t visibility_mask, bool opaque, uint user_id) noexcept {
    emplace_back_handle(instance.handle(), transform, visibility_mask, opaque, user_id);
}

void Accel::set(size_t index, const Mesh &mesh, float4x4 transform, uint8_t visibility_mask, bool opaque, uint user_id) noexcept {
    set_handle(index, mesh.handle(), transform, visibility_mask, opaque, user_id);
}

void Accel::set(size_t index, const Curve &curve, float4x4 transform, uint8_t visibility_mask, bool opaque, uint user_id) noexcept {
    set_handle(index, curve.handle(), transform, visibility_mask, opaque, user_id);
}

void Accel::set(size_t index, const ProceduralPrimitive &prim, float4x4 transform, uint8_t visibility_mask, uint user_id) noexcept {
    set_handle(index, prim.handle(), transform, visibility_mask, false, user_id);
}

void Accel::set(size_t index, const MotionInstance &instance, float4x4 transform, uint8_t visibility_mask, bool opaque, uint user_id) noexcept {
    set_handle(index, instance.handle(), transform, visibility_mask, opaque, user_id);
}

void Accel::set_mesh(size_t index, const Mesh &mesh) noexcept {
    set_prim_handle(index, mesh.handle());
}

void Accel::set_curve(size_t index, const Curve &curve) noexcept {
    set_prim_handle(index, curve.handle());
}

void Accel::set_procedural_primitive(size_t index, const ProceduralPrimitive &prim) noexcept {
    set_prim_handle(index, prim.handle());
}

void Accel::set_motion_instance(size_t index, const MotionInstance &instance) noexcept {
    set_prim_handle(index, instance.handle());
}

void Accel::set_transform_on_update(size_t index, float4x4 transform) noexcept {
    _check_is_valid();
    std::lock_guard lock{_mtx};
    if (index >= _instance_count) [[unlikely]] {
        LUISA_WARNING_WITH_LOCATION(
            "Invalid index {} in accel #{}.",
            index, handle());
    } else {
        detail::edit_instance(_placement, _modifications, index).set_transform(transform);
    }
}

void Accel::set_opaque_on_update(size_t index, bool opaque) noexcept {
    _check_is_valid();
    std::lock_guard lock{_mtx};
    if (index >= _instance_count) [[unlikely]] {
        LUISA_WARNING_WITH_LOCATION(
            "Invalid index {} in accel #{}.",
            index, handle());
    } else {
        detail::edit_instance(_placement, _modifications, index).set_opaque(opaque);
    }
}

void Accel::set_visibility_on_update(size_t index, uint8_t visibility_mask) noexcept {
    _check_is_valid();
    std::lock_guard lock{_mtx};
    if (index >= _instance_count) [[unlikely]] {
        LUISA_WARNING_WITH_LOCATION(
            "Invalid index {} in accel #{}.",
            index, handle());
    } else {
        detail::edit_instance(_placement, _modifications, index).set_visibility(visibility_mask);
    }
}

void Accel::set_instance_user_id_on_update(size_t index, uint user_id) noexcept {
    _check_is_valid();
    std::lock_guard lock{_mtx};
    if (index >= _instance_count) [[unlikely]] {
        LUISA_WARNING_WITH_LOCATION(
            "Invalid index {} in accel #{}.",
            index, handle());
    } else {
        detail::edit_instance(_placement, _modifications, index).set_user_id(user_id);
    }
}

luisa::unique_ptr<Command> Accel::update_instance_buffer() noexcept {
    return _build(Accel::BuildRequest::PREFER_UPDATE, true);
}

luisa::unique_ptr<Command> Accel::build(BuildRequest request) noexcept {
    return _build(request, false);
}

const detail::AccelExprProxy *Accel::operator->() const noexcept {
    _check_is_valid();
    return reinterpret_cast<const detail::AccelExprProxy *>(this);
}

}// namespace luisa::compute
