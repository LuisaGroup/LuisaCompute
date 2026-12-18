#pragma once

#include <cstring>
#include "texture_transfer.h"

namespace luisa::compute::transfer {

// The fallback and SIMD runtimes share linear mip storage. Copy the block
// rows directly so a partial update neither decodes BC nor writes a neighbour.
template<typename Command, typename Texture>
inline void copy_to_host_texture(const Command &cmd, const void *src, size_t bytes,
                                 Texture &texture) noexcept {
    const auto base = texture.view(0u);
    visit_upload(cmd, bytes, texture.mip_levels(), base.storage(), base.size3d(),
                 [&](const BufferToTextureCopyRegion &r, const CopyLayout &l) noexcept {
        auto mip = texture.view(r.mip_level);
        const auto s = mip.size3d();
        if (l.row_pitch == l.row_bytes && l.image_rows == l.rows && all(r.texture_extent == s)) {
            mip.copy_from(static_cast<const std::byte *>(src) + r.buffer_offset);
            return;
        }
        const auto pitch = pixel_storage_size(cmd.storage(), make_uint3(s.x, 1u, 1u));
        const auto slice = pixel_storage_size(cmd.storage(), make_uint3(s.xy(), 1u));
        for (uint32_t z = 0u; z < r.texture_extent.z; ++z) {
            const auto from = static_cast<const std::byte *>(src) + r.buffer_offset +
                              z * l.image_rows * l.row_pitch;
            const auto to = mip.data() + (r.texture_offset.z + z) * slice +
                            l.dst_y * pitch + l.dst_x_bytes;
            for (uint64_t y = 0u; y < l.rows; ++y) {
                std::memcpy(to + y * pitch, from + y * l.row_pitch, l.row_bytes);
            }
        }
    });
}

}// namespace luisa::compute::transfer
