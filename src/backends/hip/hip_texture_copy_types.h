#pragma once

#include <cstdint>

namespace luisa::compute::hip {

// Shared host/device ABI. Coordinates are physical array elements (blocks for BC).
struct alignas(16) TextureCopyTile {
    const unsigned char *source;
    uint32_t x;
    uint32_t y;
};

static_assert(sizeof(TextureCopyTile) == 16u);

}// namespace luisa::compute::hip
