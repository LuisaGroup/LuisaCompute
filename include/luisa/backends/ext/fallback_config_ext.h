#pragma once

#include <luisa/backends/ext/simd_config_ext.h>

namespace luisa::compute {

// Canonical configuration extension for the unified fallback CPU packet
// backend. It configures the device produced by create_device("fallback"):
//
//   * warp_width:   packet width, one of 0 (platform default), 1, 2, 4, 8, 16.
//                   The platform default is 8 on x86-64 and 1 on AArch64.
//                   A kernel that pins set_warp_size(1) still compiles at W1 on
//                   a wider device; any other pinned width must match the
//                   device width.
//   * worker_count: CPU task-pool workers, 0 selects the platform default.
//                   LUISA_SINGLE_THREADING=1 forces a single inline worker
//                   unless this field is explicitly non-zero.
//
// LUISA_FALLBACK_WARP_WIDTH and LUISA_FALLBACK_WORKER_COUNT are the canonical
// environment overrides; the pre-merge LUISA_SIMD_WARP_WIDTH /
// LUISA_SIMD_WORKER_COUNT spellings remain readable for one release.
//
// SIMDDeviceConfigExt is retained as the underlying type so existing sources
// keep compiling; a DeviceConfigExt belonging to another backend must not be
// passed to the fallback device.
using FallbackDeviceConfigExt = SIMDDeviceConfigExt;

}// namespace luisa::compute
