#pragma once

#include "entry.h"
#include "resource_plan.h"
#include "../../xir/raster_stage.h"

namespace lc::dxil {

struct DxilNormalizeResult;
struct DxilRasterStage {
    raster::StageInfo info;
    uint32_t printer_offset{};
    luisa::fixed_vector<uint32_t, 8u> outputs;
    uint32_t depth_signature{};
    luisa::dxil::ValueId depth_address{};
};

void build_raster_stage(DxilResult &result, DxilRasterStage &stage, const xir::Module *module,
                        const luisa::compute::ShaderOption &option, const DxilTarget &target,
                        const DxilUniformPlan &uniforms, DxilResourcePlan &resources, const DxilNormalizeResult *normalized) noexcept;

struct DxilRasterResult {
    DxilResult vertex;
    DxilResult fragment;
    raster::Depth depth{};
    bool barycentrics{};
    // The combined runtime layout and printer table are owned by vertex.
    [[nodiscard]] bool succeeded() const noexcept {
        return vertex.succeeded() && fragment.succeeded();
    }
};

[[nodiscard]] DxilRasterResult compile_dxil_raster(
    const raster::Plan &plan, const luisa::compute::ShaderOption &option,
    const DxilTarget &target, const raster::StageModules *modules = nullptr) noexcept;

}// namespace lc::dxil
