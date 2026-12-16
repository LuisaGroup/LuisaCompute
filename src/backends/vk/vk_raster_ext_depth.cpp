#include "vk_raster_ext.h"

#include "texture.h"

namespace lc::vk {

VkRasterExt::VkRasterExt(Device *device) {
    _device = device;
}

ResourceCreationInfo VkRasterExt::create_depth_buffer(
    DepthFormat format, uint width, uint height) noexcept {
    ResourceCreationInfo result{};
    auto texture = new Texture(_device, format, uint2(width, height));
    result.handle = reinterpret_cast<uint64_t>(texture);
    result.native_handle = texture->vk_image();
    return result;
}

void VkRasterExt::destroy_depth_buffer(uint64_t handle) noexcept {
    delete reinterpret_cast<Texture *>(handle);
}

}// namespace lc::vk
