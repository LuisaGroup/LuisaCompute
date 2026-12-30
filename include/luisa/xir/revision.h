#pragma once

#include <cstdint>

namespace luisa::compute::xir {

// Bump before reusing compiler caches after changing the meaning or
// lowering of XIR. This is independent of the on-disk format version.
inline constexpr uint32_t pipeline_revision = 18u;

}// namespace luisa::compute::xir
