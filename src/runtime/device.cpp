#include <luisa/core/logging.h>
#include <luisa/core/stl/format.h>
#include <luisa/runtime/device.h>

namespace luisa::compute {

void Device::_check_no_implicit_binding(Function func, luisa::string_view shader_path) noexcept {
#ifndef NDEBUG
    for (auto &&b : func.bound_arguments()) {
        if (!holds_alternative<monostate>(b)) {
            LUISA_ERROR("Kernel {} with resource "
                        "bindings cannot be saved!",
                        shader_path);
        }
    }
#endif
}

SubgroupCapabilities Device::query_subgroup_capabilities() const noexcept {
    return _impl->query_subgroup_capabilities();
}

luisa::string Device::query(luisa::string_view property) const noexcept {
    if (property == "subgroup_min_size" ||
        property == "subgroup_max_size" ||
        property == "subgroup_features" ||
        property == "subgroup_size_control" ||
        property == "subgroup_full_subgroups") {
        auto caps = _impl->query_subgroup_capabilities();
        if (property == "subgroup_min_size") {
            return luisa::format("{}", caps.min_size);
        }
        if (property == "subgroup_max_size") {
            return luisa::format("{}", caps.max_size);
        }
        if (property == "subgroup_features") {
            return luisa::format("{}", static_cast<uint32_t>(caps.features));
        }
        if (property == "subgroup_size_control") {
            return has_subgroup_feature(caps.features, SubgroupFeatureFlags::SizeControl) ? "true" : "false";
        }
        return has_subgroup_feature(caps.features, SubgroupFeatureFlags::FullSubgroups) ? "true" : "false";
    }
    return _impl->query(property);
}

}// namespace luisa::compute
