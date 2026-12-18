#include <hip/hip_runtime.h>
#include "hip_texture_copy_types.h"

// HIP may bundle targets without image instructions in the same fat binary.
// Omit the entry points entirely so those targets take the native copy path.
#if !defined(__HIP_NO_IMAGE_SUPPORT) || !__HIP_NO_IMAGE_SUPPORT
using luisa::compute::hip::TextureCopyTile;

namespace {

template<typename T>
__device__ void copy_tile(const TextureCopyTile *tiles, hipSurfaceObject_t dst,
                          uint64_t pitch, uint32_t width, uint32_t height) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width * height) { return; }
    const auto tile = tiles[blockIdx.y];
    const auto y = i / width;
    const auto x = i % width;
    const auto row = reinterpret_cast<const T *>(tile.source + y * pitch);
    // The surface exposes raw integer channels, including compressed payloads.
    // No filtering, unpacking or color conversion is permitted during upload.
    surf2Dwrite(row[x], dst, (tile.x + x) * sizeof(T), tile.y + y);
}

}// namespace

extern "C" __global__ void copy_byte4(const TextureCopyTile *tiles, hipSurfaceObject_t dst,
                                     uint64_t pitch, uint32_t width, uint32_t height) {
    copy_tile<uchar4>(tiles, dst, pitch, width, height);
}

extern "C" __global__ void copy_block8(const TextureCopyTile *tiles, hipSurfaceObject_t dst,
                                      uint64_t pitch, uint32_t width, uint32_t height) {
    copy_tile<uint2>(tiles, dst, pitch, width, height);
}

extern "C" __global__ void copy_block16(const TextureCopyTile *tiles, hipSurfaceObject_t dst,
                                       uint64_t pitch, uint32_t width, uint32_t height) {
    copy_tile<uint4>(tiles, dst, pitch, width, height);
}
#endif
