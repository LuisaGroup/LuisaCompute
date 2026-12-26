#pragma once

#include "../common/shader_abi/raster_plan.h"
#include "../common/spirv/spirv_codegen/target_feature_mask.h"

namespace lc::vk {

inline constexpr uint32_t kRasterCodegenRevision = 14u;

struct RasterStageABI {
    raster::Interface layout{};
    uint32_t captures{};
    spirv::SpirvRasterFeatureMask required_features{};

    [[nodiscard]] bool valid(size_t root_count) const noexcept {
        return layout.valid() && captures <= root_count && (required_features & ~spirv::raster_feature::kKnownMask) == 0u;
    }
};
static_assert(sizeof(RasterStageABI) == 64u && std::is_trivially_copyable_v<RasterStageABI>);

}// namespace lc::vk
