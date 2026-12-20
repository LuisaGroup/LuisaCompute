#if defined(LC_NO_HLSL_BUILTIN) && !defined(LUISA_XIR_TO_SPIRV)

#include "vk_raster_ext.h"

#include <luisa/core/logging.h>

namespace lc::vk {

namespace {

[[noreturn]] void unsupported_dsl_raster() noexcept {
    LUISA_ERROR(
        "Vulkan DSL raster shaders are unavailable in this profile; "
        "use NativeShaderExt raster shaders.");
}

}// namespace

ResourceCreationInfo VkRasterExt::create_raster_shader(
    const MeshFormat &, Function, Function, const ShaderOption &) noexcept {
    unsupported_dsl_raster();
}

ResourceCreationInfo VkRasterExt::load_raster_shader(
    luisa::span<Type const *const>, luisa::string_view) noexcept {
    unsupported_dsl_raster();
}

void VkRasterExt::destroy_raster_shader(uint64_t handle) noexcept {
    if (handle != 0u) { unsupported_dsl_raster(); }
}

}// namespace lc::vk

#endif
