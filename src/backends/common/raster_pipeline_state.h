#pragma once

#include <luisa/runtime/raster/raster_state.h>

namespace lc::raster {
using luisa::compute::RasterState;

// Canonicalize fields that do not affect pipeline creation. Stencil reference
// is dynamic and must be set at draw time, even after a pipeline cache hit.
[[nodiscard]] inline RasterState pipeline_state(RasterState state, uint32_t color_count) noexcept {
    if (!state.blend_state.enable_blend || !color_count) { state.blend_state = {}; }
    if (!state.depth_state.enable_depth) { state.depth_state = {}; }
    if (!state.stencil_state.enable_stencil) { state.stencil_state = {}; }
    if (state.topology == luisa::compute::TopologyType::Line) {
        state.fill_mode = luisa::compute::FillMode::Solid;
    }
    state.stencil_state.reference = 0u;
    return state;
}

}// namespace lc::raster
