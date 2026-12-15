#pragma once

#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/pass_pipeline.h>

#include "shader_cost_types.h"

namespace lc::cost {

[[nodiscard]] StageCostReport make_xir_stage_report(
    luisa::string_view stage_name,
    const luisa::compute::xir::Module *module,
    TargetArchProfile profile,
    bool enable_fast_math) noexcept;

[[nodiscard]] luisa::compute::xir::PassPipeline::Observer make_xir_pass_observer(
    luisa::vector<PassDeltaEntry> &pass_trace,
    TargetArchProfile profile,
    bool enable_fast_math) noexcept;

}// namespace lc::cost
